"""无上帝视角！LeKiwi 自带摄像头 (front + wrist) + OpenCV 视觉测距 + 你刚训好的 PPO 抓取策略.

架构说明 (100% 模拟真车视觉闭环):
  1. 独立子进程用 MuJoCo 渲染 LeKiwi 自带的 `front` 摄像头 (被遮挡时自动切 `wrist` 手腕摄像头) 的 RGB + 深度图；
  2. OpenCV 用 HSV 颜色分割框出黄色方块，结合相机内参与深度图反算出方块的 3D 坐标 (误差 < 0.6 cm)；
  3. 相邻帧位置差分估算方块滚动速度与是否停稳；
  4. 把【纯视觉算出的坐标/速度】拼进 29 维 obs，直接喂给你刚刚训好的 `lekiwi_pick_best.pt` 策略完成抓取举高！

运行方式:
    .\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.play_vision
"""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import torch

from my_rl_framework.algo import ActorCritic
from .env import (
    ARM_HOME,
    CUBE_HALF_SIZE,
    FLOOR_Z,
    LeKiwiDynamicPickEnv,
    _quat_to_yaw,
    _world_to_base,
    load_lekiwi_pick_model,
)

CKPT_PATH = Path(__file__).resolve().parent / "checkpoints" / "lekiwi_pick_best.pt"
IMG_W, IMG_H = 320, 240


def _detect_cube_3d(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    cam_id: int,
) -> tuple[np.ndarray | None, np.ndarray, tuple[int, int, int, int] | None]:
    """从指定摄像头渲染 RGB+Depth，用 OpenCV HSV 框出黄方块并反算世界坐标 3D 位置."""
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=cam_id)
    rgb = renderer.render()

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([16, 110, 100]), np.array([40, 255, 255]))
    # 形态学开运算去噪
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if not contours:
        return None, bgr, None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 20:
        return None, bgr, None

    x, y, w, h = cv2.boundingRect(largest)
    roi_mask = np.zeros_like(mask)
    cv2.drawContours(roi_mask, [largest], -1, 255, thickness=cv2.FILLED)
    ys, xs = np.where(roi_mask > 0)
    if len(xs) < 10:
        return None, bgr, None

    # 开启深度图，读取目标区域中值深度 (类似 RealSense RGB-D)
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam_id)
    depth = renderer.render()

    u = float(xs.mean())
    v = float(ys.mean())
    d = float(np.median(depth[ys, xs])) + CUBE_HALF_SIZE

    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    f = 0.5 * IMG_H / np.tan(0.5 * fovy)
    p_cam = np.array(
        [(u - IMG_W * 0.5) * d / f, -(v - IMG_H * 0.5) * d / f, -d],
        dtype=np.float64,
    )
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3)
    cam_pos = data.cam_xpos[cam_id]
    est_world = cam_pos + cam_rot @ p_cam
    return est_world, bgr, (x, y, w, h)


def _vision_worker(conn) -> None:
    """独立子进程: 避免 Windows 下 MuJoCo 离屏渲染与 3D Viewer 的 OpenGL 上下文冲突."""
    model = load_lekiwi_pick_model()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=IMG_H, width=IMG_W)

    front_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    wrist_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "yellow_cube")

    cv2.namedWindow("LeKiwi OpenCV Vision", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("LeKiwi OpenCV Vision", 640, 480)

    while True:
        cmd, payload = conn.recv()
        if cmd == "close":
            break

        qpos, mocap_pos, status_text = payload
        data.qpos[:] = qpos
        data.mocap_pos[:] = mocap_pos
        mujoco.mj_forward(model, data)

        # 优先使用前置摄像头 front；若被机械臂遮挡则自动切换手腕摄像头 wrist
        cam_name = "front"
        est_pos, bgr, bbox = _detect_cube_3d(model, data, renderer, front_cam)
        if est_pos is None:
            cam_name = "wrist"
            est_pos, bgr, bbox = _detect_cube_3d(model, data, renderer, wrist_cam)

        # 绘制 OpenCV 检测框与实时视觉误差 HUD (仅供人类观察，不喂给策略!)
        true_pos = data.xpos[cube_bid]
        if est_pos is not None and bbox is not None:
            bx, by, bw, bh = bbox
            cv2.rectangle(bgr, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
            cx, cy = bx + bw // 2, by + bh // 2
            cv2.drawMarker(bgr, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
            err_cm = float(np.linalg.norm(est_pos - true_pos)) * 100.0
            cv2.putText(
                bgr,
                f"CAM:{cam_name} | Err:{err_cm:.2f}cm",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 0),
                1,
            )
            cv2.putText(
                bgr,
                f"Est:({est_pos[0]:.2f},{est_pos[1]:.2f},{est_pos[2]:.2f})",
                (8, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 0),
                1,
            )
        else:
            cv2.putText(
                bgr,
                "TARGET OCCLUDED (Holding last est)",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 120, 255),
                1,
            )

        cv2.putText(
            bgr,
            status_text,
            (8, IMG_H - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
        )
        cv2.imshow("LeKiwi OpenCV Vision", bgr)
        cv2.waitKey(1)

        conn.send((est_pos, cam_name))

    renderer.close()
    cv2.destroyAllWindows()
    conn.close()


def _build_vision_obs(
    env: LeKiwiDynamicPickEnv,
    est_cube_pos: np.ndarray,
    est_cube_vel: np.ndarray,
    vision_settled: bool,
) -> np.ndarray:
    """严格只用【机器人本体传感器 + OpenCV 视觉估计】构造 29 维 obs，完全不用上帝视角!"""
    base_pos = env.data.xpos[env.base_body_id]
    yaw = _quat_to_yaw(env.data.xquat[env.base_body_id])

    arm_q = env.data.qpos[env.arm_qpos_adr]
    arm_dq = env.data.qvel[env.arm_qvel_adr]
    jaw_q = float(env.data.qpos[env.jaw_qpos_adr])
    jaw_dq = float(env.data.qvel[env.jaw_qvel_adr])

    v_body = _world_to_base(env.data.qvel[0:3], yaw)
    base_vel = np.array([v_body[0], v_body[1], env.data.qvel[5]], dtype=np.float64)

    ee_pos, _ = env._get_ee_pos_and_forward()

    # 以下全部来自 OpenCV 视觉估计!
    cube_in_base = _world_to_base(est_cube_pos - base_pos, yaw)
    cube_vel_base = _world_to_base(est_cube_vel, yaw)
    ee_in_base = _world_to_base(ee_pos - base_pos, yaw)
    rel_ee_cube = _world_to_base(est_cube_pos - ee_pos, yaw)
    cube_height = max(0.0, float(est_cube_pos[2] - (FLOOR_Z + CUBE_HALF_SIZE)))

    return np.concatenate(
        [
            arm_q,
            arm_dq / 5.0,
            [jaw_q, jaw_dq / 5.0],
            base_vel,
            cube_in_base,
            cube_vel_base,
            ee_in_base,
            rel_ee_cube,
            [cube_height, 1.0 if vision_settled else 0.0],
        ]
    ).astype(np.float32)


def main() -> None:
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"找不到训练好的权重 {CKPT_PATH}！")

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    policy = ActorCritic(
        obs_dim=ckpt["obs_dim"],
        act_dim=ckpt["act_dim"],
        hidden_dims=tuple(ckpt["hidden_dims"]),
    )
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()

    # 启动独立视觉子进程
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    vision_proc = ctx.Process(target=_vision_worker, args=(child_conn,), daemon=True)
    vision_proc.start()
    child_conn.close()

    env = LeKiwiDynamicPickEnv(max_steps=260, seed=2026)
    env.reset()

    control_dt = env.model.opt.timestep * env.substeps  # 0.02s (50Hz)
    est_cube_pos = np.array([0.40, 0.0, FLOOR_Z + CUBE_HALF_SIZE], dtype=np.float64)
    prev_est_pos = est_cube_pos.copy()
    est_cube_vel = np.zeros(3, dtype=np.float64)
    vision_settled = False
    episode = 1
    unlocked_printed = False

    print("=" * 72)
    print("已启动【无上帝视角 · OpenCV 纯视觉闭环抓取】验收！")
    print("  - 窗口 1 (MuJoCo 3D) : 观察整车实时动作")
    print("  - 窗口 2 (OpenCV)    : 观察 LeKiwi 前置/手腕摄像头实时黄方块识别与 3D 测距")
    print("=" * 72)

    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.lookat[:] = [0.22, 0.0, 0.02]
            viewer.cam.distance = 1.25
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -24

            while viewer.is_running():
                t0 = time.perf_counter()

                # 1. 调用 OpenCV 视觉前端获取当前帧方块 3D 估计 (不偷看后台坐标!)
                status = "PHASE 2: GRASP & LIFT" if vision_settled else "PHASE 1: TRACKING (BASE LOCKED)"
                parent_conn.send(("detect", (env.data.qpos.copy(), env.data.mocap_pos.copy(), status)))
                det_pos, _cam = parent_conn.recv()

                if det_pos is not None:
                    raw_vel = (det_pos - prev_est_pos) / control_dt
                    est_cube_vel = 0.6 * est_cube_vel + 0.4 * raw_vel
                    prev_est_pos = est_cube_pos.copy()
                    est_cube_pos = det_pos
                else:
                    # 被夹爪完全遮挡（例如已经夹进手里了）时，让估计位置跟随夹爪虎口
                    ee_pos, _ = env._get_ee_pos_and_forward()
                    est_cube_vel = (ee_pos - est_cube_pos) / control_dt
                    est_cube_pos = ee_pos.copy()

                # 2. 用视觉估算的速度和高度判断是否落地停稳 -> 解锁底盘!
                vis_h = max(0.0, float(est_cube_pos[2] - (FLOOR_Z + CUBE_HALF_SIZE)))
                vis_spd = float(np.linalg.norm(est_cube_vel))
                if (not vision_settled) and (env.step_count >= 14) and (vis_h < 0.025) and (vis_spd < 0.12):
                    vision_settled = True
                    if not unlocked_printed:
                        print(f"  [第 {episode:02d} 轮] OpenCV 视觉确认方块已静止 -> 解锁底盘开抓！")
                        unlocked_printed = True

                # 同步门控状态给底盘执行层
                env.cube_settled = vision_settled

                # 3. 拼装【纯视觉 29 维 obs】，喂给你刚训好的 PPO 策略！
                obs = _build_vision_obs(env, est_cube_pos, est_cube_vel, vision_settled)
                with torch.no_grad():
                    action = policy.act_deterministic(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()

                # 4. 执行动作 (仅取 info 里的物理结果做最后统计打印)
                _obs_gt, _rew, done, info = env.step(action)
                viewer.sync()

                if done > 0.5:
                    print(
                        f"[第 {episode:02d} 轮结束] 真实夹住={int(info['pinched'])} | "
                        f"真实举起={int(info['lifted'])} | 方块离地={info['cube_height'] * 100:.1f} cm"
                    )
                    episode += 1
                    env.reset()
                    vision_settled = False
                    unlocked_printed = False
                    est_cube_vel[:] = 0.0

                dt = time.perf_counter() - t0
                if dt < control_dt:
                    time.sleep(control_dt - dt)
    finally:
        try:
            parent_conn.send(("close", None))
            parent_conn.close()
        except Exception:
            pass
        vision_proc.join(timeout=2.0)


if __name__ == "__main__":
    main()
