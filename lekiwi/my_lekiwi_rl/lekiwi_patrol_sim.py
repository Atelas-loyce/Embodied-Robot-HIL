"""阶段 2: LeKiwi 复杂 3 房间巡检 + SLAM/Nav2 + OpenCV 视觉 + 你的 PPO Pick & Place 完整闭环!

4 状态自动状态机:
  1. NAVIGATE (巡航): 机械臂收拢，响应 RViz2 Nav2 Goal 或方向键移动，OpenCV 实时扫视黄色方块；
  2. GRASP    (抓取): 已知回收区且靠近黄方块 (<0.62m) 且 OpenCV 锁定后 (或按 G 键)，自动切入你训好的 PPO 策略抓起举高!
  3. CARRY    (搬运): 确认稳稳举起 (>7cm) 后，机械臂锁死举高夹紧姿态，底盘交回 Nav2/键盘运往绿色回收区!
  4. DROP     (放下): 到达绿色回收区 (或按 R 键)，自动放低松爪放下，继续去下个房间找方块!

快捷键:
  ↑↓←→ / J,L : 手动移动 / 旋转 (同时支持 RViz2 Nav2 Goal 自动巡航)
  G          : 手动强制触发 PPO 视觉抓取
  R          : 手动松爪放下当前方块
  Space      : 急停 / 切回 NAVIGATE 模式
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import socket
import time
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import torch

from my_rl_framework.algo import ActorCritic
from .base_controller import BaseWheelController, STM32SerialHILController, SoftwarePIDWheelController
from .env import ARM_HOME, ARM_JOINTS, CUBE_HALF_SIZE, FLOOR_Z, LEKIWI_ASSETS_DIR, _quat_to_yaw, _world_to_base

CKPT_PATH = Path(__file__).resolve().parent / "checkpoints" / "lekiwi_pick_best.pt"
NUM_LIDAR_RAYS = 360
LIDAR_MAX_RANGE = 8.0
LIDAR_Z_OFFSET = 0.42
from .collection import Mission
from . import perf_trace as trace
from .patrol_drive import PatrolDrive, DT
from .scene_randomizer import sample, apply_layout
from .semantic_memory import Memory, detect
IMG_W, IMG_H = 320, 240


def load_patrol_model(scene_xml: str | None = None) -> mujoco.MjModel:
    xml_name = scene_xml or os.getenv("LEKIWI_SCENE", "lekiwi_patrol_scene.xml")
    prev_cwd = os.getcwd()
    try:
        os.chdir(LEKIWI_ASSETS_DIR)
        model = mujoco.MjModel.from_xml_path(xml_name)
    finally:
        os.chdir(prev_cwd)

    for name in ("base_left_wheel", "base_right_wheel", "base_back_wheel"):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        model.actuator_ctrlrange[aid] = [-6.0, 6.0]

    jaw_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")
    jaw_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "Jaw")
    model.jnt_range[jaw_jid] = [0.0, 1.3]
    model.actuator_ctrlrange[jaw_aid] = [0.0, 1.3]

    for prefix in ("fixed_jaw_pad_", "moving_jaw_pad_"):
        for k in (1, 2, 3, 4):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}{k}")
            model.geom_friction[gid] = [2.5, 0.05, 0.01]
            model.geom_solimp[gid][:3] = [0.95, 0.99, 0.001]
            model.geom_condim[gid] = 4
    return model


def compute_2d_lidar(model: mujoco.MjModel, data: mujoco.MjData, base_body_id: int) -> list[float]:
    base_pos = data.xpos[base_body_id]
    yaw = _quat_to_yaw(data.xquat[base_body_id])
    origin = np.array([base_pos[0], base_pos[1], base_pos[2] + LIDAR_Z_OFFSET], dtype=np.float64)
    geomgroup = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
    geomid = np.zeros(1, dtype=np.int32)
    ranges: list[float] = []
    for i in range(NUM_LIDAR_RAYS):
        angle = yaw - math.pi + (2.0 * math.pi * i / NUM_LIDAR_RAYS)
        direction = np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float64)
        dist = mujoco.mj_ray(model, data, origin, direction, geomgroup, 1, base_body_id, geomid)
        ranges.append(float("inf") if (dist < 0.12 or dist > LIDAR_MAX_RANGE) else round(float(dist), 3))
    return ranges


def lidar_clearance(ranges: list[float]) -> dict[str, float]:
    """Summarize 360-deg LiDAR into 4-sector min clearance (meters) in robot frame."""
    n = len(ranges)
    if n == 0:
        return {"front": 0.0, "left": 0.0, "back": 0.0, "right": 0.0}
    sectors = {"front": [], "left": [], "back": [], "right": []}
    for i, r in enumerate(ranges):
        if not math.isfinite(r) or r <= 0.0:
            val = 5.0
        else:
            val = min(float(r), 5.0)
        deg = -180.0 + 360.0 * i / n
        if -30.0 <= deg <= 30.0:
            sectors["front"].append(val)
        elif 60.0 <= deg <= 120.0:
            sectors["left"].append(val)
        elif -120.0 <= deg <= -60.0:
            sectors["right"].append(val)
        elif deg >= 150.0 or deg <= -150.0:
            sectors["back"].append(val)
    return {k: round(min(v), 2) if v else 5.0 for k, v in sectors.items()}


def render_hits(model, data, renderer, camera):
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    depth = renderer.render()
    return detect(rgb, depth, model.cam_fovy[camera], data.cam_xpos[camera],
                  data.cam_xmat[camera].reshape(3,3)), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


detect = trace.timed("detect", detect)
render_hits = trace.timed("render", render_hits)

def survey_hits(model, data, renderer, camera):
    """Extra simulated RGB-D view, 30 degrees down. Restore the grasp camera."""
    base = data.body("base_plate_layer_1_link")
    rot = base.xmat.reshape(3, 3)
    eye, axes = data.cam_xpos[camera], data.cam_xmat[camera]
    old = eye.copy(), axes.copy()
    try:
        eye[:] = base.xpos + rot @ [.14, 0, .17]
        axes[:] = (rot @ np.array([[0, .5, -.8660254], [-1, 0, 0],
                                   [0, .8660254, .5]])).ravel()
        return render_hits(model, data, renderer, camera)
    finally:
        eye[:], axes[:] = old


def _save_camera_jpg(bgr, dst_path: str) -> None:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return
    dst = Path(dst_path)
    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(buf.tobytes())
        for delay in (.005, .01, .02, .04):
            try:
                os.replace(tmp, dst)
                return
            except PermissionError:
                time.sleep(delay)
        os.replace(tmp, dst)
    except OSError:
        tmp.unlink(missing_ok=True)


def _vision_worker(conn, layout, camera_path=None) -> None:
    model = load_patrol_model()
    data = mujoco.MjData(model)
    apply_layout(model, data, layout)
    renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    front_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    wrist_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")

    gui = not os.getenv('LEKIWI_TEST_NO_GUI')
    if gui:
        cv2.namedWindow("LeKiwi Patrol OpenCV Vision", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("LeKiwi Patrol OpenCV Vision", 520, 390)

    next_survey = 0.0
    next_cam_save = 0.0
    while True:
        cmd, payload = conn.recv()
        if cmd == "close":
            break
        qpos, state_label = payload
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)

        cam_name = "front"
        hits, bgr = render_hits(model, data, renderer, front_cam)
        if camera_path and time.monotonic() >= next_cam_save:
            _save_camera_jpg(bgr, camera_path)
            next_cam_save = time.monotonic() + 0.4
        visible = list(hits)
        if not any(h[0] == "cube" for h in hits):
            wrist, image = render_hits(model, data, renderer, wrist_cam)
            if any(h[0] == "cube" for h in wrist):
                bgr, cam_name = image, "wrist"
            hits.extend(wrist)
            if cam_name == "wrist":
                visible = wrist
        if time.monotonic() >= next_survey:
            extra, _ = survey_hits(model, data, renderer, front_cam)
            hits.extend((h[0], h[1], None, *h[3:]) for h in extra)
            next_survey = time.monotonic() + .2
        for h in visible:
            kind, pos, (x, y, w, h_px) = h[0], h[1], h[2]
            tag = f"{h[3]} {kind}" if len(h) > 3 else kind
            color = (0, 255, 0) if kind in ("cube", "zone") else (255, 180, 0)
            cv2.rectangle(bgr, (x, y), (x + w, y + h_px), color, 1)
            cv2.putText(bgr, f"{tag} {pos[0]:.2f},{pos[1]:.2f}", (x, max(12, y - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1)
        cv2.putText(
            bgr,
            f"STATE: {state_label}",
            (8, IMG_H - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 230, 255),
            1,
        )
        if gui:
            cv2.imshow("LeKiwi Patrol OpenCV Vision", bgr)
            cv2.waitKey(1)
        conn.send((hits, cam_name))

    renderer.close()
    cv2.destroyAllWindows()
    conn.close()


class Ros2TcpClient:
    """自动重连 WSL2 ros2_mujoco_bridge.py (TCP 127.0.0.1:15000)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 15000):
        self.host = host
        self.port = port
        self.sock: socket.socket | None = None
        self.buf = ""
        self.last_try = 0.0
        self.arrival = None
        self.nav_cmd = np.zeros(3, dtype=np.float64)
        self.last_cmd_time = 0.0

    def _ensure_connected(self) -> bool:
        if self.sock is not None:
            return True
        now = time.time()
        if now - self.last_try < 1.5:
            return False
        self.last_try = now
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.2)
            s.connect((self.host, self.port))
            s.setblocking(False)
            self.sock = s
            self.buf = ""
            print(f"[ROS2 TCP] 已连上 WSL2 桥接服务端 ({self.host}:{self.port})！")
            return True
        except Exception:
            return False

    def send_sensor(
        self, pos: np.ndarray, quat_wxyz: np.ndarray, vel: np.ndarray, ranges: list[float], state: str = "NAVIGATE", memory=None
    ) -> None:
        if not self._ensure_connected():
            return
        w, x, y, z = quat_wxyz
        payload = {
            "pos": [round(float(pos[0]), 4), round(float(pos[1]), 4), 0.0],
            "quat": [round(float(x), 5), round(float(y), 5), round(float(z), 5), round(float(w), 5)],
            "vel": [round(float(vel[0]), 3), round(float(vel[1]), 3), round(float(vel[2]), 3)],
            "ranges": [r if math.isfinite(r) else 99.0 for r in ranges],
            "state": state, "memory": memory,
        }
        try:
            self.sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        except Exception:
            self._drop()

    def poll_cmd(self) -> tuple[np.ndarray, bool]:
        if self.sock is None:
            return np.zeros(3), False
        try:
            chunk = self.sock.recv(8192)
            if not chunk:
                self._drop()
                return np.zeros(3), False
            self.buf += chunk.decode("utf-8", errors="ignore")
        except BlockingIOError:
            pass
        except Exception:
            self._drop()
            return np.zeros(3), False

        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
                if "arrival" in msg:
                    self.arrival = msg["arrival"]
                if "vx" in msg:
                    self.nav_cmd[:] = [float(msg["vx"]), float(msg.get("vy", 0.0)), float(msg.get("wz", 0.0))]
                    self.last_cmd_time = time.time()
            except Exception:
                pass
        active = (time.time() - self.last_cmd_time) < 0.6
        return (self.nav_cmd if active else np.zeros(3)), active

    def _drop(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
            print("[ROS2 TCP] 连接已断开，等待自动重连...")


def main() -> None:
    parser = argparse.ArgumentParser(description="LeKiwi 3 房间巡检 + SLAM/Nav2 + OpenCV/PPO + STM32 HIL")
    parser.add_argument("--stm32", type=str, default="", help="启用 STM32 硬件在环串口 (例如 --stm32 COM5)")
    parser.add_argument("--baud", type=int, default=115200, help="STM32 串口波特率 (默认 115200)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fixed-scene", action="store_true", help="Legacy XML and waypoints")
    modes.add_argument("--seed", type=int, help="Reproduce random patrol layout")
    tasks=parser.add_mutually_exclusive_group()
    tasks.add_argument("--collect", action="store_true", help="Collect as soon as zone and cube are known")
    tasks.add_argument("--survey-collect", action="store_true", help="Find zone and all three cubes before collecting")
    parser.add_argument("--port", type=int, default=15000)
    tasks.add_argument("--explore", action="store_true", help="Frontier exploration only; Space pauses, P resumes")
    parser.add_argument("--legacy-drive", action="store_true", help="Original wheel mapping and 2 ms physics")
    tasks.add_argument("--agent", action="store_true", help="Local Ollama mission (SIL)")
    tasks.add_argument("--react", action="store_true", help="MCP ReAct, SIL only")
    tasks.add_argument("--chat", action="store_true", help="Conversational multi-turn MCP Agent, SIL only")
    parser.add_argument("--instruction", help="Chinese collection task for --agent")
    parser.add_argument("--chat-script", help="JSON/text script file of user turns for --chat")
    parser.add_argument("--mcp-state", action="store_true", help="Publish local read-only SIL telemetry")
    parser.add_argument("--scene", choices=["patrol", "unseen"], default="patrol",
                        help="Scene layout: patrol (default 3-room) or unseen (L-corridor generalization)")
    args = parser.parse_args()
    if args.scene == "unseen":
        os.environ["LEKIWI_SCENE"] = "lekiwi_unseen_scene.xml"
    else:
        os.environ.setdefault("LEKIWI_SCENE", "lekiwi_patrol_scene.xml")
    if args.react:
        args.agent = args.mcp_state = True
    if args.chat:
        args.mcp_state = True
    if args.mcp_state and (args.stm32 or not (args.agent or args.chat or args.collect or args.survey_collect)):
        parser.error("--mcp-state requires a SIL collection mission")
    if args.instruction is not None and not args.agent:
        parser.error("--instruction requires --agent")
    if args.chat_script is not None and not args.chat:
        parser.error("--chat-script requires --chat")
    mission=Mission(args.survey_collect) if args.collect or args.survey_collect else None
    if args.chat:
        if args.fixed_scene or args.stm32:
            parser.error("--chat requires random SIL simulation")
        from .action_mission import ActionMission
        mission = ActionMission("对话模式", dict(count=3, order="any", survey=False),
                                conversational=True, script=args.chat_script)
    if args.agent:
        if args.fixed_scene or args.stm32:
            parser.error("--agent requires random SIL simulation")
        from .agent import AgentMission, plan
        text = args.instruction if args.instruction is not None else input("请输入回收任务 > ")
        try:
            if args.react:
                from .action_mission import ActionMission
                mission = ActionMission(text, plan(text))
            else:
                mission = AgentMission(text,plan(text))
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"Agent 启动失败，请检查任务或 Ollama 服务: {exc}")
    auto=args.explore or mission is not None
    mode="SURVEY_COLLECT" if args.survey_collect else "COLLECT" if mission else "EXPLORE"
    if auto and args.fixed_scene:
        parser.error("Autonomous modes require a random scene")

    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"找不到训练好的 PPO 权重 {CKPT_PATH}！")

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    policy = ActorCritic(ckpt["obs_dim"], ckpt["act_dim"], tuple(ckpt["hidden_dims"]))
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    if trace.root:
        policy.act_deterministic = trace.timed("ppo",policy.act_deterministic)

    model = load_patrol_model()
    data = mujoco.MjData(model)

    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")
    layout = None if args.fixed_scene else sample(model, seed)
    apply_layout(model, data, layout)
    memory = Memory()
    drop_xy = model.geom("drop_zone_mat").pos[:2].copy() if args.fixed_scene else None
    if layout:
        print(f"[Random scene] seed={seed}. Do not run legacy ros2_auto_patrol.")
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")
    wheel_aids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ("base_left_wheel", "base_right_wheel", "base_back_wheel")],
        dtype=np.int32,
    )
    wheel_jids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ("base_left_wheel_joint", "base_right_wheel_joint", "base_back_wheel_joint")],
        dtype=np.int32,
    )
    wheel_qvel_adr = np.array([model.jnt_dofadr[i] for i in wheel_jids], dtype=np.int32)

    arm_aids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINTS], dtype=np.int32)
    arm_jids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS], dtype=np.int32)
    arm_qpos_adr = np.array([model.jnt_qposadr[i] for i in arm_jids], dtype=np.int32)
    arm_qvel_adr = np.array([model.jnt_dofadr[i] for i in arm_jids], dtype=np.int32)
    arm_q_min = np.array([model.jnt_range[i, 0] for i in arm_jids], dtype=np.float64)
    arm_q_max = np.array([model.jnt_range[i, 1] for i in arm_jids], dtype=np.float64)

    jaw_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")
    jaw_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "Jaw")
    jaw_qpos_adr = int(model.jnt_qposadr[jaw_jid])
    jaw_qvel_adr = int(model.jnt_dofadr[jaw_jid])

    fixed_pad_center = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_2")
    moving_pad_center = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad_2")
    fixed_pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"fixed_jaw_pad_{k}") for k in (1, 2, 3, 4)}
    moving_pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"moving_jaw_pad_{k}") for k in (1, 2, 3, 4)}
    cube_gids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"yellow_cube_{k}_geom") for k in (1, 2, 3)}

    # 初始化 LeKiwi
    data.qpos[0:3] = [0.0, 0.0, -0.065]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[arm_qpos_adr] = ARM_HOME
    data.qpos[jaw_qpos_adr] = 0.8
    data.ctrl[arm_aids] = ARM_HOME
    data.ctrl[jaw_aid] = 0.8
    mujoco.mj_forward(model, data)

    # 启动独立 OpenCV 视觉子进程
    camera_path = None
    if args.mcp_state:
        from .robot_snapshot import DEFAULT as _SNAP_DEFAULT
        cam_dir = mission.dir if (args.react or args.chat) else _SNAP_DEFAULT.parent
        camera_path = str(cam_dir / "camera_front.jpg")
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    vision_proc = ctx.Process(target=_vision_worker, args=(child_conn, layout, camera_path), daemon=True)
    vision_proc.start()
    child_conn.close()

    if args.stm32:
        controller: BaseWheelController = STM32SerialHILController(port=args.stm32, baudrate=args.baud)
    else:
        controller = SoftwarePIDWheelController()
        print("[SIL 模式] 使用本地软件三轮 PID 控制器 (如需硬件在环，请加参数 --stm32 COM5)")
    ros_client = Ros2TcpClient(port=args.port)

    state = "NAVIGATE"  # NAVIGATE -> GRASP -> CARRY -> DROP
    carry_arm_q = ARM_HOME.copy()
    lift_hold_steps = 0
    carry_lost_steps = 0
    grasp_start_t = 0.0
    drop_steps = 0
    drop_cooldown_until = 0.0
    last_status_log = 0.0
    est_cube_pos = np.array([0.4, 0.0, FLOOR_Z + CUBE_HALF_SIZE], dtype=np.float64)
    prev_est_pos = est_cube_pos.copy()
    est_cube_vel = np.zeros(3, dtype=np.float64)
    manual_cmd = np.zeros(3, dtype=np.float64)
    manual_until = 0.0

    def check_any_cube_pinched() -> bool:
        hit_f, hit_m = False, False
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in cube_gids:
                other = g2
            elif g2 in cube_gids:
                other = g1
            else:
                continue
            if other in fixed_pads:
                hit_f = True
            elif other in moving_pads:
                hit_m = True
        return hit_f and hit_m

    paused = False
    stop_until = 0.

    def key_callback(keycode: int) -> None:
        nonlocal manual_until, state, drop_steps, grasp_origin, paused, stop_until, grasp_start_t, lift_hold_steps
        if auto:
            if keycode in (32, 80):
                paused = keycode == 32
                print("[Explore]", "PAUSED (P to resume)" if paused else "RESUMED")
            return
        if keycode == 265:
            manual_cmd[:] = [0.28, 0.0, 0.0]
            manual_until = time.time() + 0.4
        elif keycode == 264:
            manual_cmd[:] = [-0.28, 0.0, 0.0]
            manual_until = time.time() + 0.4
        elif keycode == 263:
            manual_cmd[:] = [0.0, 0.24, 0.0]
            manual_until = time.time() + 0.4
        elif keycode == 262:
            manual_cmd[:] = [0.0, -0.24, 0.0]
            manual_until = time.time() + 0.4
        elif keycode == 74:
            manual_cmd[:] = [0.0, 0.0, 0.9]
            manual_until = time.time() + 0.4
        elif keycode == 76:
            manual_cmd[:] = [0.0, 0.0, -0.9]
            manual_until = time.time() + 0.4
        elif keycode == 71:  # G 手动触发抓取
            state = "GRASP"
            grasp_start_t = time.time()
            lift_hold_steps = 0
            print("[状态切换] 手动触发 -> GRASP (PPO 视觉抓取模式)")
        elif keycode == 82:  # R 手动放下
            state = "DROP"
            drop_steps = 0
            print("[状态切换] 手动触发 -> DROP (松爪放下)")
        elif keycode == 32:  # Space 急停并切回巡航
            manual_cmd[:] = 0.0
            manual_until = 0.0
            stop_until = time.time()+.6
            state = "NAVIGATE"
            print("[状态切换] Space -> NAVIGATE (巡航模式)")

    print("=" * 76)
    print("阶段 2: 3 房间巡检 + SLAM/Nav2 + OpenCV 视觉 + 你的 PPO Pick & Place 闭环!")
    print("  1. 用 RViz2 [Nav2 Goal] 或 方向键 开进任意房间找黄方块")
    print("  2. 靠近黄方块 (<0.60m) 自动切入【GRASP】用你训好的 PPO 夹起举高")
    print("  3. 举起后自动切入【CARRY】锁死机械臂，用 Nav2 或方向键开回绿色回收区自动【DROP】放下!")
    print("=" * 76)

    drive = PatrolDrive(model, data, controller, args.legacy_drive)
    control_dt = DT
    print(f"[Drive] legacy={args.legacy_drive} physics={model.opt.timestep*1000:g}ms control={DT*1000:g}ms")
    last_wall, last_sim = time.perf_counter(), data.time
    last_ros_pub = 0.0
    grasp_origin = None
    if args.explore:
        print("[Explore] Nav2 only. Space pauses, P resumes. Grasp disabled.")
    if mission:
        print("[Mission]","AGENT" if args.agent else mode,"Space pauses / P resumes")
    last_vision = 0.0
    held_id = None
    confirmed_frames = 0
    ranges = [0.]*NUM_LIDAR_RAYS
    verified = set()
    def pinched_id():
        contacts=[set(),set()]
        for c in data.contact:
            for a,b in (c.geom,c.geom[::-1]):
                if a in cube_gids:
                    if b in fixed_pads: contacts[0].add(int(a))
                    if b in moving_pads: contacts[1].add(int(a))
        return next(iter(contacts[0]&contacts[1]),None)


    telemetry = None
    if args.mcp_state:
        from .robot_snapshot import Publisher
        if args.react or args.chat:
            mission.start()
            telemetry = Publisher(mission.dir / "state.json")
        else:
            telemetry = Publisher()
    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
            viewer.cam.lookat[:] = [1.2, 0.0, 0.1]
            viewer.cam.distance = 5.4
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -42

            probe = trace.Trace(model) if trace.root else None
            while viewer.is_running():
                t0 = time.perf_counter()
                if probe:
                    phase0, retry0 = mission.phase, mission.attempt
                now = time.time()
                if telemetry:
                    telemetry.publish(mission, memory, data.xpos[base_bid], paused,
                                      yaw=_quat_to_yaw(data.xquat[base_bid]),
                                      clearance=lidar_clearance(ranges))
                if paused and mission:
                    ros_client.poll_cmd()
                    ros_client.send_sensor(data.xpos[base_bid],data.xquat[base_bid],np.zeros(3),
                        compute_2d_lidar(model,data,base_bid),state="PAUSED",memory=dict(memory.snapshot(),task=mission.snapshot()))
                    viewer.sync()
                    time.sleep(.1)
                    continue
                base_pos = data.xpos[base_bid]
                yaw = _quat_to_yaw(data.xquat[base_bid])
                pinch_center = 0.5 * (data.geom_xpos[fixed_pad_center] + data.geom_xpos[moving_pad_center])

                # ---- 1. OpenCV 视觉前端 (25Hz) ----
                det_pos = None
                if now - last_vision >= 0.04:
                    last_vision = now
                    parent_conn.send(("detect", (data.qpos.copy(), state)))
                    hits, _cam = parent_conn.recv()
                    old_count = len(memory.cubes)
                    if state == "CARRY" and memory.target:
                        memory.target["xyz"] = pinch_center.tolist()
                    if state == "NAVIGATE" and memory.target:
                        memory.release(pinch_center, "lost")
                    mark = time.perf_counter()
                    memory.observe(hits, now, state)
                    if probe:
                        trace.write("memory",mark,time.perf_counter()-mark)
                    if (drop_xy is None and memory.zone) or old_count != len(memory.cubes):
                        print("[Memory]",len(memory.cubes),"tracks, zone:",bool(memory.zone))
                    if memory.zone and not args.fixed_scene:
                        drop_xy = np.array(memory.zone["xyz"][:2])
                    cubes = [p for k,p,box in hits if box is not None and k == "cube" and not memory.inside(p)]
                    if mission and mission.phase=='ALIGN':
                        cubes=[p for p in cubes if np.linalg.norm(p[:2]-mission.goal)<.12]
                    if state == "GRASP" and grasp_origin is not None:
                        cubes = [p for p in cubes if np.linalg.norm(p-est_cube_pos) < .18]
                    det_pos = next(iter(cubes), None)
                    if det_pos is not None:
                        raw_v = (det_pos - prev_est_pos) / 0.04
                        est_cube_vel = 0.6 * est_cube_vel + 0.4 * raw_v
                        prev_est_pos = est_cube_pos.copy()
                        est_cube_pos = det_pos
                    elif state == "GRASP" and check_any_cube_pinched():
                        # 只有真正双指夹住方块导致遮挡时，才让估计位置跟随虎口；
                        # 没夹住时若短暂丢失视野，保持上一帧真实世界坐标，绝不误报“已在手里”!
                        est_cube_vel[:] = 0.0
                        est_cube_pos = pinch_center.copy()

                # ---- 2. 4 状态 Pick & Place 状态机 ----
                nav_cmd, nav_active = ros_client.poll_cmd()
                if mission:
                    if args.react or args.chat:
                        mission.tick(memory, base_pos, data.time)
                    mission.reply(ros_client.arrival,data.time)
                    ros_client.arrival=None
                    if mission.phase=='WAIT' and data.time>=mission.return_retry:
                        mission.set('RETURN',mission.goal)
                    if mission.phase=='SEARCH':
                        mission.search(memory,base_pos,data.time)
                    if mission.phase=='CLEAR':
                        if data.time>=mission.until or min(ranges)>.455:
                            mission.set('RETURN',mission.goal)
                            nav_active=False
                        else:
                            nav_cmd=mission.clearance(ranges)
                            nav_active=True
                    elif mission.phase in ('ALIGN','PLACE'):
                        nav_cmd=mission.align(base_pos,yaw,pinch_center,data.time)
                        nav_active=True
                        if data.time>mission.until:
                            if mission.phase=='ALIGN':
                                mission.failure(data.time)
                            else:
                                mission.attempt+=1
                                mission.set('RETURN',drop_xy)
                            nav_active=False
                    elif mission.phase not in ('SEARCH','PICK','RETURN','SCAN','GOTO'):
                        nav_active=False
                command_state = state
                if paused:
                    nav_active = False
                arm_cmd = ARM_HOME.copy()
                jaw_cmd = 0.8

                if state == "NAVIGATE":
                    vx, vy, wz = manual_cmd if now < manual_until else (nav_cmd if nav_active else (0.0, 0.0, 0.0))
                    # 靠近非回收区的黄方块 (<0.62m) 且不在刚放下冷却期 -> 自动接管进入 PPO 抓取!
                    if (det_pos is not None) and (now > drop_cooldown_until):
                        dist_to_cube = float(np.hypot(det_pos[0] - base_pos[0], det_pos[1] - base_pos[1]))
                        dist_to_drop = np.linalg.norm(det_pos[:2]-drop_xy) if drop_xy is not None else (
                            math.inf if (mission and getattr(mission, "conversational", False)) else 0.)
                        allow = not auto or (mission and mission.phase=='ALIGN' and mission.stationary>=8)
                        if allow and dist_to_cube < 0.62 and dist_to_drop > 0.40:
                            if mission:
                                mission.set('GRASP')
                                prev_est_pos=det_pos.copy()
                                est_cube_vel[:]=0.
                            grasp_origin = det_pos.copy()
                            state = "GRASP"
                            lift_hold_steps = 0
                            grasp_start_t = now
                            print(f"[自动触发] OpenCV 在 {dist_to_cube:.2f}m 处发现黄方块 -> 切入 PPO 抓举模式！")

                elif state == "GRASP":
                    # 构造 29 维纯视觉 obs，调用你训好的 94.4% 成功率 PPO 策略!
                    v_body = _world_to_base(data.qvel[0:3], yaw)
                    base_vel = np.array([v_body[0], v_body[1], data.qvel[5]], dtype=np.float64)
                    cube_in_base = _world_to_base(est_cube_pos - base_pos, yaw)
                    cube_vel_base = _world_to_base(est_cube_vel, yaw)
                    ee_in_base = _world_to_base(pinch_center - base_pos, yaw)
                    rel_ee_cube = _world_to_base(est_cube_pos - pinch_center, yaw)
                    cube_h = max(0.0, float(est_cube_pos[2] - (FLOOR_Z + CUBE_HALF_SIZE)))
                    obs = np.concatenate([
                        data.qpos[arm_qpos_adr],
                        data.qvel[arm_qvel_adr] / 5.0,
                        [float(data.qpos[jaw_qpos_adr]), float(data.qvel[jaw_qvel_adr]) / 5.0],
                        base_vel,
                        cube_in_base,
                        cube_vel_base,
                        ee_in_base,
                        rel_ee_cube,
                        [cube_h, 1.0],
                    ]).astype(np.float32)

                    with torch.no_grad():
                        act = np.clip(policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy(), -1.0, 1.0)

                    vx, vy, wz = act[0] * 0.28, act[1] * 0.24, act[2] * 1.2
                    # 若方块贴到车头底下 (<18cm) 超出机械臂舒适区，轻退一步让出抓取空间
                    if (not check_any_cube_pinched()) and cube_in_base[0] < 0.18 and abs(cube_in_base[1]) < 0.15:
                        vx = -0.16
                    # 允许用户随时按方向键手动接管微调，绝不“粘住”
                    if now < manual_until:
                        vx, vy, wz = manual_cmd
                    arm_scale = np.array([1.2, 1.2, 1.2, 1.2, 0.4], dtype=np.float64)
                    arm_cmd = np.clip(ARM_HOME + act[3:8] * arm_scale, arm_q_min, arm_q_max)
                    jaw_cmd = float(np.clip((act[8] + 1.0) * 0.65, 0.0, 1.3))

                    # 检查是否已稳稳夹起超过 7cm -> 锁死机械臂进入 CARRY 搬运模式!
                    pinched = check_any_cube_pinched()
                    ee_h = float(pinch_center[2] - (FLOOR_Z + CUBE_HALF_SIZE))
                    if pinched and ee_h >= 0.07 and (not mission or pinched_id() is not None):
                        lift_hold_steps += 1
                    else:
                        lift_hold_steps = 0

                    if lift_hold_steps >= 15:
                        carry_arm_q = data.qpos[arm_qpos_adr].copy()
                        carry_lost_steps = 0
                        if mission:
                            held_id=pinched_id()
                            mission.attempt=0
                            mission.until=data.time+6.
                            mission.set('CLEAR',drop_xy)
                        if mission:
                            memory.target=mission.target
                            memory.target["status"]="held"
                        else:
                            memory.held(grasp_origin if grasp_origin is not None else est_cube_pos)
                        grasp_origin = None
                        state = "CARRY"
                        print("[抓取成功!] 方块已稳稳举高 -> 锁死机械臂进入【CARRY】模式，自动运回绿色回收区！")
                    elif ((now - grasp_start_t) > 12.0 and not pinched) or (mission and now-grasp_start_t>18.):
                        state = "NAVIGATE"
                        if mission: mission.failure(data.time)
                        drop_cooldown_until = now + 2.5
                        print("[抓取超时自救] 12秒未夹稳 -> 切回【NAVIGATE】重新调整姿势后再试！")

                elif state == "CARRY":
                    # 机械臂死死夹紧举高不动，底盘控制权交回 Nav2 / 方向键!
                    vx, vy, wz = manual_cmd if now < manual_until else (nav_cmd if nav_active else (0.0, 0.0, 0.0))
                    arm_cmd = carry_arm_q
                    jaw_cmd = 0.0

                    # 滑落检测自救: 如果搬运中途方块掉出来了 (>0.7秒未夹住)，自动切回 NAVIGATE 重新捡起!
                    if (pinched_id()!=held_id if mission else not check_any_cube_pinched()):
                        carry_lost_steps += 1
                        if carry_lost_steps >= 35:
                            state = "NAVIGATE"
                            memory.release(pinch_center, "lost")
                            if mission: mission.failure(data.time)
                            drop_cooldown_until = now + 1.5
                            print("[滑落自救!] 检测到方块中途滑落 -> 释放机械臂，切回【NAVIGATE】重新抓取！")
                    else:
                        carry_lost_steps = 0

                    # 进入绿色回收区范围 (<0.55m，兼容 Nav2 0.25m 到点容差) -> 自动进入 DROP 放下!
                    ready_to_drop = not mission or (mission.phase=='PLACE' and mission.stationary>=10)
                    if ready_to_drop and state == "CARRY" and drop_xy is not None and (np.linalg.norm(base_pos[:2]-drop_xy) < .55 if args.fixed_scene else max(abs(pinch_center[:2]-drop_xy)) < .21):
                        if mission:
                            confirmed_frames=0
                            mission.set('DROP')
                        state = "DROP"
                        drop_steps = 0
                        print("[到达绿色回收区!] 自动进入【DROP】模式，松爪放下黄方块！")

                elif state == "DROP":
                    vx, vy, wz = 0.0, 0.0, 0.0
                    arm_cmd = carry_arm_q if mission and drop_steps<25 else ARM_HOME.copy()
                    jaw_cmd = 1.15  # 大张嘴松开方块
                    drop_steps += 1
                    if mission and drop_steps>=60:
                        # Scoring only. Never expose simulator target coordinates to navigation.
                        landed = held_id is not None and not check_any_cube_pinched() and (
                            max(abs(data.geom_xpos[held_id,:2]-data.geom("drop_zone_mat").xpos[:2]))<.26
                            and abs(data.geom_xpos[held_id,2]-(FLOOR_Z+CUBE_HALF_SIZE))<.02)
                        confirmed_frames = confirmed_frames+1 if landed else 0
                        if confirmed_frames>=8 or drop_steps>=100:
                            landed=confirmed_frames>=8
                            state="NAVIGATE"
                            memory.release(pinch_center,"in_zone" if landed else "lost")
                            if landed:
                                verified.add(held_id)
                                verified={i for i in verified if max(abs(data.geom_xpos[i,:2]-data.geom("drop_zone_mat").xpos[:2]))<.26
                                          and abs(data.geom_xpos[i,2]-(FLOOR_Z+CUBE_HALF_SIZE))<.02}
                                mission.delivered=verified.copy()
                                mission.until=data.time+.6
                                mission.set('DONE' if len(verified)>=mission.limit else 'SEARCH')
                            else:
                                mission.failure(data.time)
                            drop_cooldown_until=now+.5
                    elif not mission and drop_steps >= 45:
                        state = "NAVIGATE"
                        memory.release(pinch_center, "released")
                        drop_cooldown_until = now + 4.0
                        print("[回收完成!] 已切回【NAVIGATE】模式，可以去下一个房间抓下一个黄方块啦！")

                # ---- 3. 底层底盘控制器 (SIL 软件 PID，阶段 3 一键换 STM32 COM5 HIL) ----
                meas_w = data.qvel[wheel_qvel_adr]
                source = "manual" if now < manual_until else "nav" if nav_active else "stop"
                if source == "stop" and drive.source == "manual":
                    source = "manual"  # normal key release ramps down
                if command_state == "GRASP":
                    source = "ppo"
                if paused or now < stop_until or command_state == "DROP" or state != command_state:
                    source = "stop"
                    vx = vy = wz = 0.
                data.ctrl[wheel_aids] = drive.compute((vx, vy, wz), meas_w, source)
                data.ctrl[arm_aids] = arm_cmd
                data.ctrl[jaw_aid] = jaw_cmd

                if mission:
                    # Stiffen tangential constraints during transport to limit gradual contact drift.
                    model.opt.impratio = 100. if state=='CARRY' else 10.
                mujoco.mj_step(model, data, nstep=drive.substeps)

                # ---- 4. 10Hz 发 /odom + 360束 /scan + 当前状态机 state 给 WSL2 ROS 2 ----
                if now - last_ros_pub >= 0.10:
                    last_ros_pub = now
                    quat = data.xquat[base_bid]
                    vel_body = _world_to_base(data.qvel[0:3], yaw)
                    ranges=compute_2d_lidar(model,data,base_bid)
                    ros_client.send_sensor(
                        base_pos,
                        quat,
                        np.array([vel_body[0], vel_body[1], data.qvel[5]]),
                        ranges,
                        state=("PAUSED" if paused else mode) if auto else state,
                        memory=dict(memory.snapshot(),task=mission.snapshot()) if mission else memory.snapshot(),
                    )

                # 每 3 秒打印一次当前状态摘要，杜绝“黑盒发呆”
                if now - last_status_log >= 3.0:
                    last_status_log = now
                    wall = time.perf_counter()
                    rtf = (data.time-last_sim)/max(wall-last_wall, 1e-6)
                    last_wall, last_sim = wall, data.time
                    velocity = _world_to_base(data.qvel[:3], _quat_to_yaw(data.xquat[base_bid]))
                    print(f"[Drive] {source} cmd=({vx:.3f},{vy:.3f},{wz:.3f}) "
                          f"actual=({velocity[0]:.3f},{velocity[1]:.3f},{data.qvel[5]:.3f}) RTF={rtf:.2f}")
                    print(
                        f"[状态心跳] {state:8s} | pos=({base_pos[0]:+.2f},{base_pos[1]:+.2f}) | "
                        f"pinched={int(check_any_cube_pinched())} | nav_active={int(nav_active)}"
                    )

                if probe:
                    probe.step(data,mission,memory,phase0,yaw,t0,retry0)
                viewer.sync()
                dt = time.perf_counter() - t0
                if dt < control_dt:
                    time.sleep(control_dt - dt)
    finally:
        controller.close()
        if telemetry:
            telemetry.publish(mission, memory, data.xpos[base_bid], paused, final=True)
            telemetry.close()
            if args.react or args.chat:
                mission.stop()
        try:
            parent_conn.send(("close", None))
            parent_conn.close()
        except Exception:
            pass
        vision_proc.join(timeout=2.0)


if __name__ == "__main__":
    main()
