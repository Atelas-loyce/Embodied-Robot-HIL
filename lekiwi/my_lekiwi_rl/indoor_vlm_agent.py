r"""Dual-System Conversational Indoor Embodied Agent for LeKiwi (V0.6.1).

System 2 (Slow VLM Brain):
    Basalt `Qwen4-35B-A3B` or Ollama `qwen2.5vl:7b` via `my_lekiwi_rl/llm_backend.py`.
    Sees live front RGB camera image + robot pose + holding state + tool history.
    Handles free multi-turn conversation, visual QA ("告诉我你面前有什么"), and
    autonomous multi-step planning ("把矿泉水瓶和易拉罐放到绿色回收区，水果别动").

System 1 (Fast Zero-Shot Manipulation & Mobility):
    `GroundingDINO-tiny` (D:\huggingface) + MuJoCo RGB-D 3D localization + Jacobian IK
    + omni-wheel control in `lekiwi_indoor_scene.xml`.

Usage:
    .\run_indoor_agent.ps1                  # Basalt Qwen4-35B-A3B (default)
    .\run_indoor_agent.ps1 -Backend ollama  # Ollama qwen2.5vl:7b
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import threading
import time

os.environ.setdefault("HF_HOME", r"D:\huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import mujoco
import mujoco.viewer
import numpy as np
import torch

from .env import ARM_HOME, ARM_JOINTS, FLOOR_Z, _quat_to_yaw, _world_to_base
from .grasp_ik import _omni_wheel_ctrl, solve_arm_ik
from .llm_backend import detect_backend, react_step
from .open_vocab_detector import OpenVocabDetector, localize_box_in_3d
from .play_open_vocab_grasp import (
    CAM_H,
    CAM_W,
    INDOOR_OBJECTS,
    RECYCLE_XY,
    _rgbd_worker,
    _save_detection_preview,
    load_indoor_model,
    reset_indoor_scene,
)


LIVE_CAM_PATH = Path(r"D:\lekiwi_vla\outputs\indoor_live_cam.jpg")


SYSTEM_PROMPT = """你是 LeKiwi 室内具身移动操作机器人（三轮全向底盘 + SO-ARM 5自由度机械臂与夹爪 + 双目 RGB-D 摄像头[底盘前置 FRONT + 机械臂腕部俯视 WRIST] + 360° 虚拟激光雷达）。
你运行在一个逼真的室内客厅仿真环境中，地毯上可能有矿泉水瓶、橘子、红苹果、易拉罐等日常物体。

你的核心能力（基于通用物理原语组合泛化）：
1. **双视角看图说话与自由交流**：每轮你看到的图片是左右拼接的双摄像头实时画面——**左半边是底盘前置视角 (`FRONT`)**，**右半边是机械臂腕部俯视视角 (`WRIST`，高出 14cm 矮茶几桌面，可直接俯视桌面与夹爪！)**，同时附带 360° 激光雷达净空和场景地标。用户问“你是谁”“你面前有什么”“茶几上有什么”时，结合双视角直接用简洁中文自然回答，**不要调用任何动作工具**。
2. **任务拆解与通用物理原语调用**：当用户下达任意新任务（放矮茶几、放水果旁边、放回收垫、分拣多个物体等），请自主拆解为以下通用原语逐步执行，并在每步根据最新画面和结果动态纠偏：
   - `scan_objects(query)`: 用开放词汇视觉检测同时扫描底盘前置 + 腕部俯视双摄像头，返回精确 3D 坐标 `(x, y)`、离地高度 `height_cm` 与来源摄像头（query 用简洁英文名词短语，如 `"water bottle. orange. red apple. red soda can."`）。
   - `pick_object(query)`: 双摄像头（前置 + 腕部俯视）零样本定位并抓起指定物体，抓起后会**保持夹持**（query 用简洁英文）。如果当前手里已经拿着东西，必须先用 `place_at` 放下再抓下一个。
   - `place_at(x, y, z_above_floor)`: **通用 3D 放置原语！** 将当前夹持的物体安全运送到客厅任意可达坐标 `(x, y)`，举升越过障碍边缘后轻放到离地高度 `z_above_floor`（单位米，范围 `0.02 ~ 0.22`）处松手并平稳撤回：
     * 放到地面/回收垫：`z_above_floor = 0.03`（例如绿色回收垫 `x=-0.35, y=-0.55, z_above_floor=0.03`）
     * 放到 14cm 木质矮茶几上：`x=0.52, y=-0.42, z_above_floor=0.15`（茶几边缘靠内处，确保在机械臂 0.24m 物理可达高度内！）
     * 放到某个物体旁边：先 `scan_objects` 查该物体坐标 `(ox, oy)`，再 `place_at(ox, oy + 0.08, 0.03)` 或 `(ox, oy - 0.08, 0.03)`！
   - `move_to(x, y, yaw_deg)`: 全向底盘带激光雷达防撞移动到指定坐标 `(x, y)` 并对准朝向 `yaw_deg`（如回客厅观察位 `move_to(0.0, 0.0, 0.0)`）。
   - `move_relative(direction, amount)`: 控制全向底盘做相对平移或旋转。
   - `recover_to_open_space()`: 卡住时根据 360° 激光雷达自动脱离障碍退回开阔区。
   - `reset_scene()`: 重置机器人和客厅地毯上的所有物体位置。

重要规则：
- **严格基于真实工具返回结果汇报**：绝对不要编造自己已经抓起、放置或移动。
- **尊重物理工作空间边界**：SO-ARM 机械臂最大举高为离地 **0.24m**。放到 **14cm 矮茶几** 完全可行；如果用户明确要求放到 45cm 高的远端玄关桌，请如实说明超出臂长并建议改放到 14cm 矮茶几。
- **遇到卡死/碰撞时必须自主反思绕行**：你会实时看到 **360° 激光雷达四向净空** 与障碍物名称。若移动受阻，**禁止盲目重复同一被挡动作**，应先向开阔方向移动或调用 `recover_to_open_space()`。
- 如果用户说“先拿着别放”，调用 `pick_object` 抓稳后直接回复即可，不要调用 `place_at`。
"""


INDOOR_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "scan_objects",
            "description": "使用零样本开放词汇检测器扫描当前画面中的指定物体，返回置信度、3D 坐标与离地高度(cm)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "英文物体查询词，多个物体用句号分隔，如 'water bottle. orange. red apple. red soda can.'",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pick_object",
            "description": "双摄像头零样本定位并抓起画面中的指定物体（如 'water bottle', 'orange', 'red apple', 'red soda can'），抓起后保持夹持。若已知目标大概坐标（例如在矮茶几上 [0.52, -0.40]），可传入可选参数 target_xy 以防误抓地毯上其他相似物体。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "要抓取的目标物体英文名称，如 'water bottle', 'orange', 'red apple', 'red soda can'",
                    },
                    "target_xy": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "可选：目标物体的大概 2D 坐标 [x, y]（米），用于从多个候选目标中精准锁定该位置附近的物体",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place_at",
            "description": "通用 3D 放置原语：将当前夹持的物体运送到任意可达位置 (x, y) 并放到离地高度 z_above_floor (米, 0.02~0.22) 处轻轻松手撤回。可用于放矮茶几、放回收垫、放其他物体旁边等任意放置任务。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "目标世界坐标 X (米)"},
                    "y": {"type": "number", "description": "目标世界坐标 Y (米)"},
                    "z_above_floor": {"type": "number", "description": "目标放置离地高度 (米)：地面/回收垫用 0.03，14cm矮茶几桌面用 0.15"},
                },
                "required": ["x", "y", "z_above_floor"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_to",
            "description": "全向底盘移动到指定客厅坐标 (x, y) 并对准朝向 yaw_deg (度)，内置 360° 激光雷达碰撞看门狗。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "目标 X 坐标 (米)"},
                    "y": {"type": "number", "description": "目标 Y 坐标 (米)"},
                    "yaw_deg": {"type": "number", "description": "目标朝向角度 (度，0°朝向客厅前方物体)"},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_relative",
            "description": "控制全向底盘做相对平移或原地旋转。",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["forward", "backward", "left", "right", "turn_left", "turn_right"],
                    },
                    "amount": {
                        "type": "number",
                        "description": "平移距离(米, 0.05~0.50)或旋转角度(度, 10~180)",
                    },
                },
                "required": ["direction", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recover_to_open_space",
            "description": "当机器人被家具/墙角卡住时，根据 360° 激光雷达自动向最开阔方向脱离障碍并退回安全空地。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reset_scene",
            "description": "重置机器人回到原点并重新随机摆放客厅地毯上的物体。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class InterruptedByUser(Exception):
    """Raised inside physical control ticks when the user types a barge-in command."""


STOP_COMMANDS = {"停", "停下", "停止", "别动", "取消", "算了", "stop", "cancel", "halt"}


class IndoorSkillExecutor:
    """Stateful System-1 skill executor wrapping MuJoCo + GroundingDINO + Jacobian IK."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        detector: OpenVocabDetector,
        rgbd_conn=None,
        renderer: mujoco.Renderer | None = None,
        viewer=None,
        rng: np.random.Generator | None = None,
    ):
        self.model = model
        self.data = data
        self.ik_data = mujoco.MjData(model)
        self.detector = detector
        self.rgbd_conn = rgbd_conn
        self.renderer = renderer
        self.viewer = viewer
        self.rng = rng or np.random.default_rng(2026)

        self.base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")
        self.front_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        self.wrist_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        self.wheel_aids = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            for n in ("base_left_wheel", "base_right_wheel", "base_back_wheel")
        ], dtype=np.int32)
        self.arm_aids = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINTS
        ], dtype=np.int32)
        arm_jids = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS
        ], dtype=np.int32)
        self.arm_qpos_adr = np.array([model.jnt_qposadr[i] for i in arm_jids], dtype=np.int32)
        self.arm_dof_adr = np.array([model.jnt_dofadr[i] for i in arm_jids], dtype=np.int32)
        self.arm_q_min = np.array([model.jnt_range[i, 0] for i in arm_jids], dtype=np.float64)
        self.arm_q_max = np.array([model.jnt_range[i, 1] for i in arm_jids], dtype=np.float64)
        self.jaw_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "Jaw")
        self.pad1_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_2")
        self.pad2_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad_2")
        self.fixed_pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"fixed_jaw_pad_{k}") for k in (1, 2, 3, 4)}
        self.moving_pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"moving_jaw_pad_{k}") for k in (1, 2, 3, 4)}
        self.obj_gids = {
            name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_geom")
            for name, _, _ in INDOOR_OBJECTS
        }
        self.obj_bids = {
            name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name, _, _ in INDOOR_OBJECTS
        }
        self.obj_half_h = {name: hh for name, _, hh in INDOOR_OBJECTS}

        # Map all static furniture / wall geoms for instant collision diagnosis
        obstacle_bodies = {"room_walls", "sofa", "console_table", "potted_plant", "bookshelf", "low_table"}
        self.obstacle_geoms: dict[int, str] = {}
        for gid in range(model.ngeom):
            bid = int(model.geom_bodyid[gid])
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if bname in obstacle_bodies:
                self.obstacle_geoms[gid] = bname

        # Collect all robot body IDs (chassis + wheels + arm) to distinguish robot-vs-obstacle contacts
        robot_bids = {self.base_bid}
        changed = True
        while changed:
            changed = False
            for bid in range(model.nbody):
                if bid not in robot_bids and int(model.body_parentid[bid]) in robot_bids:
                    robot_bids.add(bid)
                    changed = True
        self.robot_geoms = {gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) in robot_bids}

        self.holding: str | None = None
        self.delivered_items: list[str] = []
        self.hold_arm_target = ARM_HOME.copy()
        self.hold_jaw_target = 0.90
        self.interrupt_event = threading.Event()

    def capture_dual_rgbd(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        if self.rgbd_conn is not None:
            self.rgbd_conn.send(("render_dual", self.data.qpos.copy()))
            res = self.rgbd_conn.recv()
            if len(res) == 4:
                f_rgb, f_depth, w_rgb, w_depth = res
            else:
                f_rgb, f_depth = res
                w_rgb, w_depth = None, None
        else:
            assert self.renderer is not None
            self.renderer.disable_depth_rendering()
            self.renderer.update_scene(self.data, camera=self.front_cam)
            f_rgb = self.renderer.render().copy()
            self.renderer.enable_depth_rendering()
            self.renderer.update_scene(self.data, camera=self.front_cam)
            f_depth = self.renderer.render().copy()
            if self.wrist_cam >= 0:
                self.renderer.disable_depth_rendering()
                self.renderer.update_scene(self.data, camera=self.wrist_cam)
                w_rgb = self.renderer.render().copy()
                self.renderer.enable_depth_rendering()
                self.renderer.update_scene(self.data, camera=self.wrist_cam)
                w_depth = self.renderer.render().copy()
            else:
                w_rgb, w_depth = None, None

        # Save compact side-by-side labeled dual-camera view (FRONT | WRIST, 640x240) for fast low-VRAM VLM inference
        LIVE_CAM_PATH.parent.mkdir(parents=True, exist_ok=True)
        if w_rgb is not None:
            f_small = cv2.resize(f_rgb, (320, 240))
            w_small = cv2.resize(w_rgb, (320, 240))
            cv2.putText(f_small, "FRONT", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 120), 2)
            cv2.putText(w_small, "WRIST", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
            dual = np.hstack([f_small, w_small])
            cv2.imwrite(str(LIVE_CAM_PATH), cv2.cvtColor(dual, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        else:
            cv2.imwrite(str(LIVE_CAM_PATH), cv2.cvtColor(f_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        return f_rgb, f_depth, w_rgb, w_depth

    def capture_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        f_rgb, f_depth, _w_rgb, _w_depth = self.capture_dual_rgbd()
        return f_rgb, f_depth

    def _step_ctrl(self, vx: float, vy: float, wz: float, arm_target: np.ndarray, jaw_target: float) -> None:
        if self.interrupt_event.is_set():
            # Safe emergency brake: stop wheels immediately, hold current arm & jaw (never drop held item!)
            self.data.ctrl[self.wheel_aids] = 0.0
            self.data.ctrl[self.arm_aids] = np.clip(self.data.qpos[self.arm_qpos_adr], self.arm_q_min, self.arm_q_max)
            self.data.ctrl[self.jaw_aid] = 0.02 if self._pinched_object() else jaw_target
            for _ in range(4):
                mujoco.mj_step(self.model, self.data)
            if self.viewer is not None:
                self.viewer.sync()
            raise InterruptedByUser()
        t_tick = time.perf_counter()
        self.data.ctrl[self.wheel_aids] = _omni_wheel_ctrl(vx, vy, wz)
        cur_arm = self.data.qpos[self.arm_qpos_adr]
        blended = cur_arm + np.clip(arm_target - cur_arm, -0.14, 0.14)
        self.data.ctrl[self.arm_aids] = np.clip(blended, self.arm_q_min, self.arm_q_max)
        self.data.ctrl[self.jaw_aid] = jaw_target
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        if self.viewer is not None:
            self.viewer.sync()
            rem = 0.014 - (time.perf_counter() - t_tick)
            if rem > 0:
                time.sleep(rem)

    def _pinched_object(self) -> str | None:
        for name, gid in self.obj_gids.items():
            hf, hm = False, False
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                other = g2 if g1 == gid else (g1 if g2 == gid else -1)
                if other in self.fixed_pads:
                    hf = True
                elif other in self.moving_pads:
                    hm = True
            if hf and hm:
                return name
        return None

    def _detect_obstacle_contact(self) -> str | None:
        """Return furniture/wall body name if any robot geom is colliding with it."""
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.robot_geoms and g2 in self.obstacle_geoms:
                return self.obstacle_geoms[g2]
            if g2 in self.robot_geoms and g1 in self.obstacle_geoms:
                return self.obstacle_geoms[g1]
        return None

    def scan_lidar_clearance(self) -> dict:
        """Virtual 360-deg 36-beam LiDAR via mujoco.mj_ray (returns 4-sector clearance in meters)."""
        bp = self.data.xpos[self.base_bid]
        by = _quat_to_yaw(self.data.xquat[self.base_bid])
        z_ray = FLOOR_Z + 0.14  # chassis/table-leg/plant/sofa height
        start_r = 0.20          # outside robot chassis radius (~0.17m) to prevent self-hits
        sectors = {"front": 3.0, "left": 3.0, "back": 3.0, "right": 3.0}
        geomid_out = np.zeros(1, dtype=np.int32)

        for deg in range(0, 360, 10):
            rel_rad = math.radians(deg)
            world_rad = by + rel_rad
            dx, dy = math.cos(world_rad), math.sin(world_rad)
            pnt = np.array([bp[0] + start_r * dx, bp[1] + start_r * dy, z_ray], dtype=np.float64)
            vec = np.array([dx, dy, 0.0], dtype=np.float64)
            d = float(mujoco.mj_ray(self.model, self.data, pnt, vec, None, 1, self.base_bid, geomid_out))
            dist = 3.0 if d < 0.0 else min(3.0, d)
            # Map relative angle [0, 360) to front/left/back/right
            if deg <= 45 or deg >= 315:
                sec = "front"
            elif 45 < deg <= 135:
                sec = "left"
            elif 135 < deg <= 225:
                sec = "back"
            else:
                sec = "right"
            if dist < sectors[sec]:
                sectors[sec] = dist

        rounded = {k: round(v, 2) for k, v in sectors.items()}
        open_dir = max(rounded, key=lambda k: rounded[k])
        rounded["open_dir"] = open_dir
        return rounded

    def get_state_text(self) -> str:
        bp = self.data.xpos[self.base_bid]
        by = math.degrees(_quat_to_yaw(self.data.xquat[self.base_bid]))
        self.holding = self._pinched_object()
        lidar = self.scan_lidar_clearance()
        contact = self._detect_obstacle_contact()
        contact_str = f"警告：正碰撞障碍物 {contact}！" if contact else "无碰撞"
        return (
            f"[机器人实时状态]\n"
            f"- 位置: ({bp[0]:.2f}, {bp[1]:.2f}) m, 朝向: {by:.0f}°\n"
            f"- 360° 激光雷达净空: 前={lidar['front']:.2f}m, 后={lidar['back']:.2f}m, "
            f"左={lidar['left']:.2f}m, 右={lidar['right']:.2f}m (最开阔方向: {lidar['open_dir']})\n"
            f"- 碰撞传感器: {contact_str}\n"
            f"- 当前夹持物体: {self.holding or '空手(未夹持)'}\n"
            f"- 场景固定放置地标:\n"
            f"  * 绿色回收垫: 中心 ({RECYCLE_XY[0]:.2f}, {RECYCLE_XY[1]:.2f}), 高度 0.00m (推荐放置 z_above_floor=0.03)\n"
            f"  * 木质矮茶几(low_table): 中心 (0.52, -0.50), 范围 x∈[0.36,0.68] y∈[-0.70,-0.30], 桌面高度 0.14m (可达! 推荐放置 x=0.52, y=-0.42, z_above_floor=0.15)\n"
            f"  * 远端高玄关桌(console_table): 中心 (1.50, 0.00), 桌面高度 0.45m (超出机械臂 0.24m 上限)\n"
            f"- 机械臂物理可达放置高度上限: 0.24m"
        )

    def recover_to_open_space(self) -> dict:
        """System-1 reflex: use 360-deg LiDAR to move away from obstacles into open floor."""
        jaw_t = 0.02 if self._pinched_object() else 0.90
        lidar0 = self.scan_lidar_clearance()
        contact0 = self._detect_obstacle_contact()
        open_dir = lidar0["open_dir"]

        # Choose escape velocity along the widest open LiDAR direction
        dir_vel = {
            "front": (0.22, 0.0),
            "back": (-0.22, 0.0),
            "left": (0.0, 0.22),
            "right": (0.0, -0.22),
        }[open_dir]

        # Step smoothly out for ~30 ticks (~0.24m) or until safely clear
        for st in range(36):
            if self.viewer is not None and not self.viewer.is_running():
                break
            self._step_ctrl(dir_vel[0], dir_vel[1], 0.0, ARM_HOME, jaw_t)
            if st >= 14 and self._detect_obstacle_contact() is None:
                c_now = self.scan_lidar_clearance()
                if min(c_now["front"], c_now["back"], c_now["left"], c_now["right"]) >= 0.22:
                    break
        for _ in range(6):
            self._step_ctrl(0.0, 0.0, 0.0, ARM_HOME, jaw_t)

        bp = self.data.xpos[self.base_bid]
        lidar1 = self.scan_lidar_clearance()
        contact1 = self._detect_obstacle_contact()
        return {
            "success": contact1 is None,
            "escaped_from": contact0 or "tight_corner",
            "escape_direction": open_dir,
            "pose": [round(float(bp[0]), 2), round(float(bp[1]), 2)],
            "lidar_clearance_m": lidar1,
        }

    def _drive_to_xy(self, tx: float, ty: float, target_yaw: float | None = None,
                     arm_target: np.ndarray | None = None, jaw_target: float | None = None,
                     tol: float = 0.035, max_steps: int = 160,
                     auto_escape: bool = True) -> tuple[bool, list[float], dict]:
        arm_t = self.hold_arm_target if arm_target is None else arm_target
        jaw_t = self.hold_jaw_target if jaw_target is None else jaw_target
        ref_pos = self.data.xpos[self.base_bid][:2].copy()
        ref_yaw = _quat_to_yaw(self.data.xquat[self.base_bid])
        stall_ticks = 0
        contact_ticks = 0
        hit_obstacle: str | None = None

        for st in range(max_steps):
            if self.viewer is not None and not self.viewer.is_running():
                break
            bp = self.data.xpos[self.base_bid]
            by = _quat_to_yaw(self.data.xquat[self.base_bid])
            rel = _world_to_base(np.array([tx - bp[0], ty - bp[1], 0.0]), by)
            vx = float(np.clip(1.5 * rel[0], -0.26, 0.26))
            vy = float(np.clip(1.5 * rel[1], -0.24, 0.24))
            wz = 0.0
            yaw_err = 0.0
            if target_yaw is not None:
                yaw_err = math.atan2(math.sin(target_yaw - by), math.cos(target_yaw - by))
                # _omni_wheel_ctrl uses +r_base*wz which rotates clockwise (-yaw), so negate yaw_err
                wz = float(np.clip(-1.6 * yaw_err, -0.8, 0.8))
            self._step_ctrl(vx, vy, wz, arm_t, jaw_t)

            if math.hypot(rel[0], rel[1]) < tol and abs(yaw_err) < 0.08:
                for _ in range(6):
                    self._step_ctrl(0.0, 0.0, 0.0, arm_t, jaw_t)
                bp2 = self.data.xpos[self.base_bid]
                return True, [round(float(bp2[0]), 2), round(float(bp2[1]), 2)], {
                    "reason": "reached",
                    "lidar_clearance_m": self.scan_lidar_clearance(),
                }

            # Real-time collision & stall watchdog (stops grinding against furniture!)
            obs_hit = self._detect_obstacle_contact()
            if obs_hit is not None:
                hit_obstacle = obs_hit
                contact_ticks += 1
            else:
                contact_ticks = max(0, contact_ticks - 1)

            dp = float(np.linalg.norm(self.data.xpos[self.base_bid][:2] - ref_pos))
            dyaw = abs(math.atan2(math.sin(by - ref_yaw), math.cos(by - ref_yaw)))
            if dp > 0.015 or dyaw > 0.06:
                ref_pos = self.data.xpos[self.base_bid][:2].copy()
                ref_yaw = by
                stall_ticks = 0
            else:
                stall_ticks += 1

            if contact_ticks >= 10 or stall_ticks >= 28:
                # Immediately brake so heading doesn't drift wildly against table leg
                for _ in range(4):
                    self._step_ctrl(0.0, 0.0, 0.0, arm_t, jaw_t)
                reason = f"blocked_by:{hit_obstacle}" if hit_obstacle else "stalled_no_progress"
                escaped = False
                if auto_escape:
                    esc = self.recover_to_open_space()
                    escaped = bool(esc.get("success", False))
                bp2 = self.data.xpos[self.base_bid]
                return False, [round(float(bp2[0]), 2), round(float(bp2[1]), 2)], {
                    "reason": reason,
                    "auto_escaped": escaped,
                    "lidar_clearance_m": self.scan_lidar_clearance(),
                }

        bp2 = self.data.xpos[self.base_bid]
        return False, [round(float(bp2[0]), 2), round(float(bp2[1]), 2)], {
            "reason": f"timeout_blocked_by:{hit_obstacle}" if hit_obstacle else "timeout",
            "auto_escaped": False,
            "lidar_clearance_m": self.scan_lidar_clearance(),
        }

    def _detect_dual_candidates(
        self,
        query: str,
        box_threshold: float = 0.28,
        text_threshold: float = 0.22,
        graspable_only: bool = True,
    ) -> list[dict]:
        """Run GroundingDINO + RGB-D 3D localization on BOTH front and wrist cameras and merge."""
        f_rgb, f_depth, w_rgb, w_depth = self.capture_dual_rgbd()
        cams: list[tuple[str, int, np.ndarray, np.ndarray]] = [("front", self.front_cam, f_rgb, f_depth)]
        if w_rgb is not None and w_depth is not None and self.wrist_cam >= 0:
            cams.append(("wrist", self.wrist_cam, w_rgb, w_depth))

        raw_cands: list[dict] = []
        # Disambiguation: when searching for a single target (e.g. "red soda can"), include competing
        # scene classes in the GroundingDINO prompt so a red apple is classified as "red apple" instead
        # of matching "red soda" by color alone!
        q_clean = query.strip().rstrip(".")
        single_target = ("." not in q_clean) and bool(q_clean)
        if single_target:
            distractors = [c for c in ("water bottle", "orange", "red apple", "red soda can") if c.lower() != q_clean.lower()]
            prompt_query = ". ".join([q_clean] + distractors) + "."
            q_tokens = {w for w in q_clean.lower().split() if w not in {"the", "a", "an", "red", "blue", "yellow", "green"}}
            if not q_tokens:
                q_tokens = set(q_clean.lower().split())
        else:
            prompt_query = query
            q_tokens = set()

        for cname, cid, rgb, depth in cams:
            ih, iw = rgb.shape[:2]
            cam_box_thr = max(box_threshold, 0.38) if cname == "wrist" else box_threshold
            dets = self.detector.detect(rgb, prompt_query, box_threshold=cam_box_thr, text_threshold=text_threshold)
            # Cross-class NMS: keep only the highest-scoring label at each spatial box so a red apple
            # (red apple=0.85) never also emits a weak secondary "red soda=0.31" box at the same pixels!
            kept_dets: list[dict] = []
            for d in dets:
                bx1, by1, bx2, by2 = d["box_xyxy"]
                ba = max(1.0, (bx2 - bx1) * (by2 - by1))
                suppressed = False
                for prev in kept_dets:
                    px1, py1, px2, py2 = prev["box_xyxy"]
                    inter = max(0.0, min(bx2, px2) - max(bx1, px1)) * max(0.0, min(by2, py2) - max(by1, py1))
                    pa = max(1.0, (px2 - px1) * (py2 - py1))
                    if inter / max(1.0, ba + pa - inter) > 0.50:
                        suppressed = True
                        break
                if not suppressed:
                    kept_dets.append(d)
            for d in kept_dets[:8]:
                if single_target:
                    lbl_tokens = set(str(d["label"]).lower().split())
                    if not (lbl_tokens & q_tokens):
                        continue
                x1, y1, x2, y2 = d["box_xyxy"]
                box_area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / float(iw * ih)
                if graspable_only and box_area_ratio > 0.28:
                    continue
                loc = localize_box_in_3d(self.model, self.data, depth, cid, d["box_xyxy"], floor_z=FLOOR_Z)
                if loc is None:
                    continue
                span = loc["span_m"]
                if graspable_only and (max(float(span[0]), float(span[1])) > 0.14 or float(span[2]) > 0.16):
                    continue
                # Reject bare wooden tabletop surface false positives (tabletop is at FLOOR_Z + 0.142 = +0.042;
                # any real object sitting ON the table protrudes above FLOOR_Z + 0.155 = +0.055!)
                h_cm = float((loc["z_max"] - FLOOR_Z) * 100.0)
                if 10.5 <= h_cm <= 15.2:
                    continue
                raw_cands.append({
                    "camera": cname,
                    "cam_id": cid,
                    "rgb": rgb,
                    "det": d,
                    "loc": loc,
                    "score": float(d["score"]),
                    "label": d["label"],
                    "center_world": loc["center_world"].copy(),
                    "height_cm": h_cm,
                })

        # Sort by score descending, and deduplicate detections within 8cm in 3D
        raw_cands.sort(key=lambda c: c["score"], reverse=True)
        merged: list[dict] = []
        for cand in raw_cands:
            dup = False
            for prev in merged:
                if float(np.linalg.norm(cand["center_world"] - prev["center_world"])) < 0.08:
                    dup = True
                    break
            if not dup:
                merged.append(cand)
        return merged

    def scan_objects(self, query: str) -> dict:
        cands = self._detect_dual_candidates(query, box_threshold=0.25, text_threshold=0.20, graspable_only=False)
        items = []
        for c in cands[:8]:
            pc = c["center_world"]
            items.append({
                "label": c["label"],
                "score": round(c["score"], 2),
                "camera": c["camera"],
                "pos_3d": [round(float(pc[0]), 3), round(float(pc[1]), 3), round(float(pc[2]), 3)],
                "height_cm": round(c["height_cm"], 1),
            })
        return {"query": query, "count": len(items), "objects": items}

    def pick_object(self, query: str, target_xy: list[float] | None = None) -> dict:
        if self._pinched_object() is not None:
            return {"success": False, "reason": f"already_holding:{self._pinched_object()}"}

        def _select_best(cands_list: list[dict]) -> dict | None:
            if not cands_list:
                return None
            if target_xy is not None and len(target_xy) >= 2:
                tx, ty = float(target_xy[0]), float(target_xy[1])
                near = sorted(
                    cands_list,
                    key=lambda c: math.hypot(float(c["center_world"][0]) - tx, float(c["center_world"][1]) - ty),
                )
                if math.hypot(float(near[0]["center_world"][0]) - tx, float(near[0]["center_world"][1]) - ty) < 0.22:
                    return near[0]
                return None
            return cands_list[0]

        cands = self._detect_dual_candidates(query, box_threshold=0.28, text_threshold=0.22, graspable_only=True)
        chosen = _select_best(cands)

        # Active Vision: if target not yet seen (e.g. sitting on 14cm tabletop right in front of us),
        # lean the arm forward/up so the wrist camera peeks directly over the tabletop and re-scan!
        if chosen is None:
            peek_arm = np.array([0.0, -0.55, 0.50, 0.65, 1.57], dtype=np.float64)
            for _ in range(24):
                self._step_ctrl(0.0, 0.0, 0.0, peek_arm, 0.90)
            cands = self._detect_dual_candidates(query, box_threshold=0.28, text_threshold=0.22, graspable_only=True)
            chosen = _select_best(cands)
            if chosen is None:
                for _ in range(18):
                    self._step_ctrl(0.0, 0.0, 0.0, ARM_HOME, 0.90)
                return {
                    "success": False,
                    "detected": False,
                    "query": query,
                    "reason": "no_graspable_target_visible",
                    "hint": "前置与腕部主动俯视均未在该位置看到目标，请先移动到目标正前方约 0.35m 再调用 scan_objects 确认真实坐标",
                }
        best = chosen["det"]
        pred_world = chosen["center_world"].copy()
        _save_detection_preview(chosen["rgb"], best, f"{query}[{chosen['camera']}]", pred_world)

        # Elevated object (e.g. on 14cm coffee table): keep arm raised during approach so it clears the table edge!
        is_elevated = bool(pred_world[2] > FLOOR_Z + 0.08)
        approach_arm = np.array([0.0, -0.45, 0.10, 0.70, 1.57], dtype=np.float64) if is_elevated else ARM_HOME.copy()
        target_x_rel = 0.27 if is_elevated else 0.255

        # 1. Approach sweet spot (x_rel ~ 0.255-0.27, y_rel ~ 0) with furniture collision watchdog
        contact_ticks = 0
        hit_obs = None
        for st in range(130):
            bp = self.data.xpos[self.base_bid]
            by = _quat_to_yaw(self.data.xquat[self.base_bid])
            rel = _world_to_base(pred_world - bp, by)
            ex, ey = rel[0] - target_x_rel, rel[1]
            vx = float(np.clip(1.6 * ex, -0.25, 0.25))
            vy = float(np.clip(1.6 * ey, -0.20, 0.20))
            self._step_ctrl(vx, vy, 0.0, approach_arm, 0.95)
            obs = self._detect_obstacle_contact()
            if obs:
                contact_ticks += 1
                hit_obs = obs
                # For elevated tabletop objects, lightly touching the table edge right in front of the target
                # means we are already at the closest reachable standoff — stop driving and grasp!
                if is_elevated and obs == "low_table" and abs(ex) < 0.09 and abs(ey) < 0.07 and contact_ticks >= 4:
                    break
                if contact_ticks >= 8:
                    # Stop immediately and back clear instead of ramming through the table!
                    for _ in range(18):
                        self._step_ctrl(-0.18, 0.0, 0.0, approach_arm, 0.95)
                    for _ in range(15):
                        self._step_ctrl(0.0, 0.0, 0.0, ARM_HOME, 0.90)
                    return {
                        "success": False,
                        "detected": True,
                        "query": query,
                        "score": round(best["score"], 2),
                        "reason": f"blocked_by:{hit_obs}_during_approach",
                        "hint": f"靠近目标时被 {hit_obs} 挡住，请先绕开或后退再重新定位抓取",
                        "lidar_clearance_m": self.scan_lidar_clearance(),
                    }
            else:
                contact_ticks = 0
            if abs(ex) < 0.020 and abs(ey) < 0.020 and st >= 10:
                # Close-up re-verification
                rgb2, depth2 = self.capture_rgbd()
                dets2 = self.detector.detect(rgb2, query, box_threshold=0.24, text_threshold=0.18)
                if dets2:
                    loc2 = localize_box_in_3d(self.model, self.data, depth2, self.front_cam, dets2[0]["box_xyxy"], floor_z=FLOOR_Z)
                    if loc2 is not None and float(np.linalg.norm(loc2["center_world"][:2] - pred_world[:2])) < 0.08:
                        pred_world = loc2["center_world"].copy()
                        _save_detection_preview(rgb2, dets2[0], query, pred_world)
                break

        # 2. Pregrasp -> Descend -> Close -> Lift
        pre_z = 0.065 if is_elevated else 0.075
        arm_t = approach_arm.copy()
        for target_off, jaw, max_st, tol in (
            (np.array([0.0, 0.0, pre_z]), 0.98, 45, 0.022),
            (np.array([0.0, 0.0, 0.000]), 0.98, 40, 0.016),
        ):
            tgt = pred_world + target_off
            for _ in range(max_st):
                arm_t = solve_arm_ik(
                    self.model, self.ik_data, self.data, tgt,
                    self.arm_qpos_adr, self.arm_dof_adr, self.arm_q_min, self.arm_q_max,
                    self.pad1_gid, self.pad2_gid, wrist_roll_target=1.57,
                )
                self._step_ctrl(0.0, 0.0, 0.0, arm_t, jaw)
                cur = 0.5 * (self.data.geom_xpos[self.pad1_gid] + self.data.geom_xpos[self.pad2_gid])
                if float(np.linalg.norm(cur - tgt)) < tol:
                    break

        # Smooth gradual pinch so light cylindrical objects on tabletops never get kicked sideways
        for j_val in np.linspace(0.95, 0.02, 16):
            self._step_ctrl(0.0, 0.0, 0.0, arm_t, float(j_val))
        for _ in range(14):
            self._step_ctrl(0.0, 0.0, 0.0, arm_t, 0.02)

        lift_dz = 0.085 if is_elevated else 0.135
        lift_tgt = pred_world + np.array([0.0, 0.0, lift_dz])
        for _ in range(40):
            arm_t = solve_arm_ik(
                self.model, self.ik_data, self.data, lift_tgt,
                self.arm_qpos_adr, self.arm_dof_adr, self.arm_q_min, self.arm_q_max,
                self.pad1_gid, self.pad2_gid, wrist_roll_target=1.57,
            )
            self._step_ctrl(0.0, 0.0, 0.0, arm_t, 0.02)

        self.holding = self._pinched_object()
        self.hold_jaw_target = 0.02 if self.holding else 0.90
        # ALWAYS lift to high clearance and back away from the table edge BEFORE tucking arm
        # (even if the grasp failed!), so the gripper never hooks the table corner and flips the robot.
        if is_elevated:
            for _ in range(18):
                self._step_ctrl(0.0, 0.0, 0.0, approach_arm, self.hold_jaw_target)
            for _ in range(32):
                self._step_ctrl(-0.20, 0.0, 0.0, approach_arm, self.hold_jaw_target)
            self.holding = self._pinched_object()
            self.hold_jaw_target = 0.02 if self.holding else 0.90
            self.hold_arm_target = approach_arm.copy() if self.holding else ARM_HOME.copy()
            if not self.holding:
                for _ in range(20):
                    self._step_ctrl(0.0, 0.0, 0.0, ARM_HOME, 0.90)
        else:
            self.hold_arm_target = ARM_HOME.copy()
            for _ in range(25):
                self._step_ctrl(0.0, 0.0, 0.0, ARM_HOME, self.hold_jaw_target)
            self.holding = self._pinched_object()

        return {
            "success": self.holding is not None,
            "detected": True,
            "query": query,
            "score": round(best["score"], 2),
            "holding": self.holding,
        }

    def place_at(self, x: float, y: float, z_above_floor: float) -> dict:
        """Universal 3D placement primitive: deliver held object to ANY reachable (x, y, z_above_floor)."""
        held = self._pinched_object()
        if held is None:
            return {"success": False, "reason": "not_holding_anything"}

        if z_above_floor > 0.24:
            return {
                "success": False,
                "reason": f"target_height_{z_above_floor:.2f}m_exceeds_arm_max_reach_0.24m",
                "hint": "SO-ARM100 最大举高约 0.24m，可放到 0.14m 矮茶几或地面",
            }
        z_surface = FLOOR_Z + float(np.clip(z_above_floor, 0.01, 0.22))
        half_h = self.obj_half_h.get(held, 0.025)

        # Compute clean approach direction from current robot position toward target (x, y)
        bp = self.data.xpos[self.base_bid][:2].copy()
        vec = np.array([x - bp[0], y - bp[1]], dtype=np.float64)
        dist = float(np.linalg.norm(vec))
        if dist < 0.08:
            by = _quat_to_yaw(self.data.xquat[self.base_bid])
            u = np.array([math.cos(by), math.sin(by)], dtype=np.float64)
        else:
            u = vec / dist
        face_yaw = math.atan2(float(u[1]), float(u[0]))

        # For elevated surfaces (e.g. 14cm low table), approach from ~0.27m outside the placement point
        standoff = 0.27 if z_above_floor >= 0.08 else 0.25
        sx = float(np.clip(x - standoff * u[0], -0.95, 1.30))
        sy = float(np.clip(y - standoff * u[1], -1.20, 1.10))

        # High carry posture (keeps held object well above 14cm tabletop during approach)
        carry_arm = np.array([0.0, -0.45, 0.10, 0.70, 1.57], dtype=np.float64) if z_above_floor >= 0.08 else ARM_HOME.copy()
        for _ in range(20):
            self._step_ctrl(0.0, 0.0, 0.0, carry_arm, 0.02)

        # 1. Drive smoothly to standoff pose facing target
        _ok, _pos, diag = self._drive_to_xy(
            sx, sy, target_yaw=face_yaw,
            arm_target=carry_arm, jaw_target=0.02,
            tol=0.04, max_steps=180, auto_escape=False,
        )

        # 2. Pre-place (hover above surface) -> Soft touchdown (1mm above surface, zero free-fall)
        pre_tgt = np.array([x, y, z_surface + half_h + 0.055], dtype=np.float64)
        place_tgt = np.array([x, y, z_surface + half_h + 0.001], dtype=np.float64)
        arm_t = carry_arm.copy()
        for tgt, max_st, tol in ((pre_tgt, 45, 0.020), (place_tgt, 50, 0.012)):
            for _ in range(max_st):
                arm_t = solve_arm_ik(
                    self.model, self.ik_data, self.data, tgt,
                    self.arm_qpos_adr, self.arm_dof_adr, self.arm_q_min, self.arm_q_max,
                    self.pad1_gid, self.pad2_gid, wrist_roll_target=1.57,
                )
                self._step_ctrl(0.0, 0.0, 0.0, arm_t, 0.02)
                cur = 0.5 * (self.data.geom_xpos[self.pad1_gid] + self.data.geom_xpos[self.pad2_gid])
                if float(np.linalg.norm(cur - tgt)) < tol:
                    break

        # 3. Soft-Placement: (a) Settle in place 0.3s -> (b) Gradually open jaw 0.02->0.95 over 0.5s -> (c) Vertical lift -> Back away
        for _ in range(15):
            self._step_ctrl(0.0, 0.0, 0.0, arm_t, 0.02)
        for j_val in np.linspace(0.02, 0.95, 25):
            self._step_ctrl(0.0, 0.0, 0.0, arm_t, float(j_val))
        for _ in range(8):
            self._step_ctrl(0.0, 0.0, 0.0, arm_t, 0.95)
        retract_tgt = place_tgt + np.array([0.0, 0.0, 0.085], dtype=np.float64)
        for _ in range(30):
            arm_t = solve_arm_ik(
                self.model, self.ik_data, self.data, retract_tgt,
                self.arm_qpos_adr, self.arm_dof_adr, self.arm_q_min, self.arm_q_max,
                self.pad1_gid, self.pad2_gid, wrist_roll_target=1.57,
            )
            self._step_ctrl(0.0, 0.0, 0.0, arm_t, 0.95)
        # Back away cleanly so the arm clears the table edge while wrist camera still overlooks the tabletop!
        if z_above_floor >= 0.08:
            for st in range(70):
                arm_bk = carry_arm if st < 24 else ARM_HOME
                self._step_ctrl(-0.22, 0.0, 0.0, arm_bk, 0.90)
                if st >= 26 and st % 4 == 0:
                    clr = self.scan_lidar_clearance()
                    if clr["front"] >= 0.22 or clr["back"] < 0.25:
                        break
        else:
            for _ in range(24):
                self._step_ctrl(-0.18, 0.0, 0.0, ARM_HOME, 0.90)
        for _ in range(18):
            self._step_ctrl(0.0, 0.0, 0.0, ARM_HOME, 0.90)

        self.holding = None
        self.hold_jaw_target = 0.90

        opos = self.data.xpos[self.obj_bids[held]]
        landed_h_cm = round(float((opos[2] - FLOOR_Z) * 100.0), 1)
        xy_err_cm = round(float(math.hypot(opos[0] - x, opos[1] - y) * 100.0), 1)
        on_surface = (xy_err_cm < 16.0) and (landed_h_cm >= max(0.0, z_above_floor * 100.0 - 4.0))
        return {
            "success": bool(on_surface),
            "placed_object": held,
            "target_xyz_above_floor": [round(x, 2), round(y, 2), round(z_above_floor, 2)],
            "landed_xy": [round(float(opos[0]), 2), round(float(opos[1]), 2)],
            "landed_height_cm": landed_h_cm,
            "xy_err_cm": xy_err_cm,
            "lidar_clearance_m": self.scan_lidar_clearance(),
        }

    def move_to(self, x: float, y: float, yaw_deg: float | None = None) -> dict:
        jaw_t = 0.02 if self._pinched_object() else 0.90
        tx = float(np.clip(x, -0.95, 1.30))
        ty = float(np.clip(y, -1.20, 1.10))
        tgt_yaw = math.radians(yaw_deg) if yaw_deg is not None else None
        ok, pos, diag = self._drive_to_xy(tx, ty, target_yaw=tgt_yaw,
                                          arm_target=ARM_HOME, jaw_target=jaw_t, tol=0.04, max_steps=180)
        return {"success": ok, "target_xy": [round(tx, 2), round(ty, 2)], "pose": pos, **diag}

    def move_relative(self, direction: str, amount: float) -> dict:
        bp = self.data.xpos[self.base_bid].copy()
        by = _quat_to_yaw(self.data.xquat[self.base_bid])
        jaw_t = 0.02 if self._pinched_object() else 0.90
        if direction in ("turn_left", "turn_right"):
            deg = float(np.clip(amount, 5.0, 180.0))
            sign = 1.0 if direction == "turn_left" else -1.0
            tgt_yaw = by + sign * math.radians(deg)
            ok, pos, diag = self._drive_to_xy(bp[0], bp[1], target_yaw=tgt_yaw,
                                              arm_target=ARM_HOME, jaw_target=jaw_t, tol=0.05, max_steps=120)
            return {"success": ok, "direction": direction, "deg": deg, "pose": pos, **diag}

        dist = float(np.clip(amount, 0.05, 0.55))
        local = {
            "forward": np.array([dist, 0.0]),
            "backward": np.array([-dist, 0.0]),
            "left": np.array([0.0, dist]),
            "right": np.array([0.0, -dist]),
        }[direction]
        c, s = math.cos(by), math.sin(by)
        tx = float(np.clip(bp[0] + c * local[0] - s * local[1], -0.95, 1.35))
        ty = float(np.clip(bp[1] + s * local[0] + c * local[1], -1.25, 1.15))
        ok, pos, diag = self._drive_to_xy(tx, ty, target_yaw=by, arm_target=ARM_HOME, jaw_target=jaw_t, tol=0.03, max_steps=120)
        return {"success": ok, "direction": direction, "dist_m": dist, "pose": pos, **diag}

    def reset_scene(self) -> dict:
        reset_indoor_scene(self.model, self.data, rng=self.rng)
        self.holding = None
        self.delivered_items.clear()
        self.hold_jaw_target = 0.90
        if self.viewer is not None:
            self.viewer.sync()
        return {"success": True, "message": "Scene and objects reset."}

    def dispatch(self, name: str, args: dict) -> dict:
        if name == "scan_objects":
            return self.scan_objects(str(args.get("query", "water bottle. orange. red apple. red soda can.")))
        if name == "pick_object":
            return self.pick_object(str(args.get("query", "")), target_xy=args.get("target_xy"))
        if name == "place_at":
            return self.place_at(
                float(args.get("x", 0.35)),
                float(args.get("y", 0.0)),
                float(args.get("z_above_floor", 0.03)),
            )
        if name == "move_to":
            yaw = args.get("yaw_deg")
            return self.move_to(
                float(args.get("x", 0.0)),
                float(args.get("y", 0.0)),
                float(yaw) if yaw is not None else None,
            )
        if name == "move_relative":
            return self.move_relative(str(args.get("direction", "forward")), float(args.get("amount", 0.2)))
        if name == "recover_to_open_space":
            return self.recover_to_open_space()
        if name == "reset_scene":
            return self.reset_scene()
        return {"success": False, "error": f"unknown_tool:{name}"}


def _choose_gdino_device(backend: str) -> str:
    # Keep 100% of 12GB VRAM free for Basalt 35B; GroundingDINO-tiny is fast (~0.35s) on CPU too!
    if backend == "basalt":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    try:
        free_b, _total_b = torch.cuda.mem_get_info()
        return "cuda" if (free_b / (1024 ** 3)) >= 2.2 else "cpu"
    except Exception:
        return "cpu"


def _trim_history(history: list[dict], max_tail: int = 10) -> None:
    """Keep system prompt + pinned latest user instruction + recent turns without breaking tool pairs."""
    if len(history) <= 2 + max_tail:
        return
    # Find the latest user instruction message so the agent NEVER forgets the current goal mid-turn!
    last_user_idx = -1
    for i in range(len(history) - 1, 0, -1):
        if history[i].get("role") == "user":
            last_user_idx = i
            break
    tail = history[-max_tail:]
    while tail and tail[0].get("role") == "tool":
        tail.pop(0)
    if last_user_idx > 0 and (len(history) - len(tail)) > last_user_idx:
        history[:] = [history[0], history[last_user_idx]] + tail
    else:
        history[:] = [history[0]] + tail


def run_agent_turn(
    user_text: str,
    history: list[dict],
    executor: IndoorSkillExecutor,
    backend: str,
    model_name: str,
    max_steps: int = 20,
    inbox: queue.Queue[str] | None = None,
) -> tuple[str, bool]:
    """Execute one multi-step ReAct turn with live dual-camera observation and real-time user barge-in."""
    def _has_barge_in() -> bool:
        return executor.interrupt_event.is_set() or (inbox is not None and not inbox.empty())

    executor.capture_rgbd()
    state_txt = executor.get_state_text()
    history.append({"role": "user", "content": f"{state_txt}\n\n[用户指令]: {user_text}"})

    final_reply = ""
    for step in range(1, max_steps + 1):
        if _has_barge_in():
            history.append({"role": "assistant", "content": "已收到用户中途打断，立即停止当前规划。"})
            return "已收到你的新指令，立即中断当前任务。", True

        # Keep prompt safely within 8K context window on EVERY step (faster + zero HTTP 400 overflow)
        _trim_history(history, max_tail=10)

        res = None
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                res = react_step(
                    messages=history,
                    tools=INDOOR_TOOLS,
                    backend=backend,
                    model=model_name,
                    image_path=LIVE_CAM_PATH,
                    temperature=0.15,
                    max_tokens=512,
                )
                break
            except Exception as exc:
                last_err = exc
                detail = str(exc)
                if hasattr(exc, "read"):
                    try:
                        body = exc.read().decode("utf-8", errors="replace").strip()
                        if body:
                            detail = f"{detail} | {body[:240]}"
                    except Exception:
                        pass
                print(f"[Agent][WARN] VLM 请求失败 (第 {attempt + 1}/2 次): {type(exc).__name__}: {detail}", flush=True)
                if attempt == 0 and not _has_barge_in():
                    time.sleep(1.5)
        if res is None:
            err_msg = f"模型服务暂时返回异常（{type(last_err).__name__}: {last_err}），已保留仿真窗口，请稍后重试或重新发送指令。"
            history.append({"role": "assistant", "content": err_msg})
            return err_msg, False
        if _has_barge_in():
            history.append({"role": "assistant", "content": "推理期间收到用户打断，取消即将执行的动作。"})
            return "已收到你的新指令，取消刚才的计划。", True

        thought = res.get("thought", "")
        content = res.get("content", "")
        tool_calls = res.get("tool_calls") or []
        print(
            f"[Agent] step={step} | tools={[tc['name'] for tc in tool_calls]} | "
            f"thought={thought[:90]!r}",
            flush=True,
        )

        if not tool_calls:
            final_reply = content or "已完成。"
            history.append({"role": "assistant", "content": final_reply})
            return final_reply, False

        # Record assistant tool call turn cleanly (compatible with both Basalt & Ollama fallback)
        raw_msg = res.get("raw_message")
        if isinstance(raw_msg, dict) and raw_msg.get("role") == "assistant":
            history.append(raw_msg)
        else:
            history.append({
                "role": "assistant",
                "content": content or f"调用工具: {[tc['name'] for tc in tool_calls]}",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                        },
                    }
                    for tc in tool_calls
                ],
            })

        interrupted_mid_tool = False
        for idx, tc in enumerate(tool_calls):
            t_name = tc["name"]
            t_args = tc.get("arguments") or {}
            if interrupted_mid_tool or _has_barge_in():
                interrupted_mid_tool = True
                t_out = {"success": False, "interrupted": True, "reason": "interrupted_by_user"}
            else:
                print(f"  -> [Tool] {t_name}({json.dumps(t_args, ensure_ascii=False)})", flush=True)
                try:
                    t_out = executor.dispatch(t_name, t_args)
                except InterruptedByUser:
                    interrupted_mid_tool = True
                    executor.holding = executor._pinched_object()
                    t_out = {
                        "success": False,
                        "interrupted": True,
                        "reason": "emergency_brake_by_user_barge_in",
                        "holding": executor.holding,
                    }
                print(f"  <- [Result] {json.dumps(t_out, ensure_ascii=False)}", flush=True)
            # Refresh camera + compact 1-line state after every physical action (saves ~60% context tokens)
            executor.capture_rgbd()
            bp = executor.data.xpos[executor.base_bid]
            by_deg = round(math.degrees(_quat_to_yaw(executor.data.xquat[executor.base_bid])), 1)
            clr = executor.scan_lidar_clearance()
            t_out["state"] = (
                f"pos=({bp[0]:.2f},{bp[1]:.2f}), yaw={by_deg}°, "
                f"holding={executor._pinched_object() or 'none'}, "
                f"lidar=F:{clr['front']}/L:{clr['left']}/B:{clr['back']}/R:{clr['right']}m"
            )
            history.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": t_name,
                "content": json.dumps(t_out, ensure_ascii=False),
            })

        if interrupted_mid_tool:
            history.append({"role": "assistant", "content": "已在执行过程中安全急停，准备响应用户新指令。"})
            return "已安全中止当前动作，马上按你的新指令执行。", True
    else:
        final_reply = "已执行完本轮步骤，等待你的下一条指令。"
        history.append({"role": "assistant", "content": final_reply})

    return final_reply, False


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-System Indoor VLM + GroundingDINO + IK Agent")
    parser.add_argument("--backend", choices=["auto", "basalt", "ollama"], default="auto")
    parser.add_argument("--headless-test", action="store_true", help="Run automated 3-turn VLM+GroundingDINO smoke test")
    args = parser.parse_args()

    backend, model_name = detect_backend(args.backend)
    gd_dev = _choose_gdino_device(backend)
    print(f"[IndoorAgent] System 2 VLM : {backend} ({model_name})", flush=True)
    print(f"[IndoorAgent] System 1 Det : GroundingDINO-tiny on {gd_dev}", flush=True)

    detector = OpenVocabDetector(device=gd_dev)
    mj_model = load_indoor_model()
    mj_data = mujoco.MjData(mj_model)
    reset_indoor_scene(mj_model, mj_data, rng=None)

    history = [{"role": "system", "content": SYSTEM_PROMPT}]

    if args.headless_test:
        with mujoco.Renderer(mj_model, height=CAM_H, width=CAM_W) as renderer:
            ex = IndoorSkillExecutor(mj_model, mj_data, detector, renderer=renderer)
            for q in (
                "告诉我你面前有什么东西？",
                "把矿泉水瓶放到绿色回收区，其他水果别动",
                "把橘子拿起来，先拿着别放",
            ):
                print(f"\n用户 > {q}", flush=True)
                reply, _interrupted = run_agent_turn(q, history, ex, backend, model_name)
                print(f"机器人 > {reply}", flush=True)
            print(f"\n[Headless Summary] holding={ex.holding} | delivered={ex.delivered_items}", flush=True)
        return

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    worker = ctx.Process(target=_rgbd_worker, args=(child_conn,), daemon=True)
    worker.start()
    parent_conn.recv()

    try:
        print("=" * 76)
        print(f"LeKiwi 双系统逼真室内具身 Agent [{backend}: {model_name} + 双目 GroundingDINO + IK]")
        print("支持自由中文/英文多轮对话、双视角看图问答、通用空间放置，以及【随时输入打断/急停】！")
        print("提示：机器人运行期间随时可直接输入新指令回车打断（输入 '停下'/'stop' 急停，输入 exit/quit 退出）。")
        print("=" * 76)
        with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
            viewer.cam.lookat[:] = [0.32, 0.0, 0.08]
            viewer.cam.distance = 1.45
            viewer.cam.elevation = -26.0
            viewer.cam.azimuth = 142.0
            viewer.sync()

            ex = IndoorSkillExecutor(mj_model, mj_data, detector, rgbd_conn=parent_conn, viewer=viewer)
            inbox: queue.Queue[str] = queue.Queue()
            is_busy = threading.Event()
            eof_event = threading.Event()

            def _stdin_reader() -> None:
                while not eof_event.is_set():
                    line = sys.stdin.readline()
                    if not line:
                        eof_event.set()
                        break
                    txt = line.strip()
                    if not txt:
                        continue
                    inbox.put(txt)
                    if is_busy.is_set():
                        ex.interrupt_event.set()
                        print(f"\n[打断] 收到新指令: {txt!r}，正在安全中止当前动作...", flush=True)

            reader_thread = threading.Thread(target=_stdin_reader, daemon=True)
            reader_thread.start()

            need_prompt = True
            while viewer.is_running() and not eof_event.is_set():
                if need_prompt:
                    print("\n用户 > ", end="", flush=True)
                    need_prompt = False
                try:
                    raw = inbox.get(timeout=0.05)
                except queue.Empty:
                    viewer.sync()
                    continue

                # Drain any queued burst lines, keeping the latest instruction
                while True:
                    try:
                        raw = inbox.get_nowait()
                    except queue.Empty:
                        break

                if raw.lower() in {"exit", "quit", "q"}:
                    break
                if raw.lower() in STOP_COMMANDS:
                    ex.interrupt_event.clear()
                    print("机器人 > 已紧急停止，等待你的下一条指令。", flush=True)
                    need_prompt = True
                    continue

                ex.interrupt_event.clear()
                is_busy.set()
                try:
                    reply, was_interrupted = run_agent_turn(
                        raw, history, ex, backend, model_name, max_steps=20, inbox=inbox
                    )
                finally:
                    is_busy.clear()
                print(f"机器人 > {reply}", flush=True)
                # If interrupted with a follow-up instruction already in inbox, process it immediately without re-prompting
                need_prompt = inbox.empty()
    finally:
        try:
            parent_conn.send(("close", None))
        except Exception:
            pass
        worker.join(timeout=3.0)


if __name__ == "__main__":
    main()
