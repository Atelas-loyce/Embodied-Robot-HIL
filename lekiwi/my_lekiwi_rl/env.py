"""属于你自己的 LeKiwi 动态掉落滚动方块抓取 (3 阶段门控版) 环境.

完全按你的设计实现 3 个阶段:
  - 阶段 1 (方块掉落/滚动中, is_settled=False):
      底盘速度 [vx, vy, omega] 硬锁死为 0，小车原地待命；
      奖励只鼓励机械臂转动，让夹爪朝向实时指向滚动中的方块！
  - 阶段 2 (方块完全停稳, is_settled=True):
      解锁底盘移动！奖励切换为“夹爪与方块的距离 + 底盘靠近 + 双指夹紧方块”。
  - 阶段 3 (双指夹住方块):
      按方块离地高度发放举高奖励，超过 8cm 发成功大奖！
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

LEKIWI_ASSETS_DIR = (
    Path(__file__).resolve().parents[1]
    / "lekiwi_repo"
    / "packages"
    / "lekiwi_sim"
    / "lekiwi_sim"
    / "assets"
)

ARM_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
# 关键物理发现: Wrist_Roll = 1.57 (90°) 时两根手指才是水平一左一右张开，不顶地板!
ARM_HOME = np.array([0.0, -0.25, 0.35, 0.75, 1.57], dtype=np.float64)
FLOOR_Z = -0.10
CUBE_HALF_SIZE = 0.014


@dataclass
class PickRewardConfig:
    """你的 3 阶段奖励权重配置 (V2: 补齐夹爪开合引导 + 单指/双指阶梯奖励)."""

    # 阶段 1 (方块未停稳、底盘锁定): 夹爪朝向对准方块
    w_aim: float = 1.5

    # 阶段 2 (方块停稳、底盘解锁): 靠近 -> 张嘴 -> 贴近闭嘴 -> 单指/双指夹紧
    w_dist: float = 2.5          # -w_dist * 夹爪到方块距离
    w_close: float = 2.5         # +w_close * exp(-6 * 距离) (贴近 3cm 内拉高梯度)
    w_base_guide: float = 1.0    # 引导底盘开到方块前方 ~0.22m
    w_jaw_open: float = 0.4      # 距离 > 4cm 时鼓励张开夹爪
    w_jaw_close: float = 1.0     # 距离 <= 4cm 时鼓励闭合夹爪
    w_touch_one: float = 0.6     # 单指碰到方块先给小甜头 (破除 0 梯度死区)
    w_grasp: float = 4.0         # 双指同时夹住方块给大甜头

    # 阶段 3 (夹正中心 + 猛拉举起奖励):
    w_center: float = 3.0        # 夹住时，虎口越正对正方体中心越加分 (夹得更稳!)
    w_lift: float = 250.0        # 夹住并离地时的强力高度奖励 (8cm 处每步 +20 分，远超趴地躺平!)
    w_lift_vel: float = 2.0      # 夹住后只要方块在往上提 (vz > 0.02)，立刻给正向速度引导
    w_lift_success: float = 25.0 # 举高超过目标高度 (8cm) 每步发超级大奖!
    lift_target_h: float = 0.08  # 目标举起高度 (8cm)

    # 全局平滑惩罚
    w_action_rate: float = 0.02
    settle_speed_thresh: float = 0.05  # 速度小于 5cm/s 且已落地 -> 判定方块静止


class OmniKinematics:
    """LeKiwi 三轮 120° 全向轮逆运动学: [vx, vy, omega] -> [left, right, back] 轮速."""

    def __init__(self, wheel_radius: float = 0.05, base_radius: float = 0.125):
        r, L = wheel_radius, base_radius
        f_mat = r * np.array(
            [
                [np.sqrt(3.0) / 2.0, -np.sqrt(3.0) / 2.0, 0.0],
                [-0.5, -0.5, 1.0],
                [-1.0 / (3.0 * L), -1.0 / (3.0 * L), -1.0 / (3.0 * L)],
            ],
            dtype=np.float64,
        )
        self.f_inv = np.linalg.inv(f_mat)

    def body_vel_to_wheels(self, vx: float, vy: float, omega: float) -> np.ndarray:
        return self.f_inv @ np.array([vx, vy, omega], dtype=np.float64)


def load_lekiwi_pick_model() -> mujoco.MjModel:
    prev_cwd = os.getcwd()
    try:
        os.chdir(LEKIWI_ASSETS_DIR)
        model = mujoco.MjModel.from_xml_path("lekiwi_pick_scene.xml")
    finally:
        os.chdir(prev_cwd)

    # 放宽三轮伺服转速上限到 ±6 rad/s
    for name in ("base_left_wheel", "base_right_wheel", "base_back_wheel"):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        model.actuator_ctrlrange[aid] = [-6.0, 6.0]

    # 放宽夹爪张开限位到 1.3 rad (开口从 5.0cm 扩大到 9.25cm)
    jaw_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")
    jaw_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "Jaw")
    model.jnt_range[jaw_jid] = [0.0, 1.3]
    model.actuator_ctrlrange[jaw_aid] = [0.0, 1.3]

    # 修正开源 so_arm100.xml 手指垫片 solimp 参数并提升抗滑摩擦力 (已实测可稳稳举起 12.3cm)
    for prefix in ("fixed_jaw_pad_", "moving_jaw_pad_"):
        for k in (1, 2, 3, 4):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}{k}")
            model.geom_friction[gid] = [2.5, 0.05, 0.01]
            model.geom_solimp[gid][:3] = [0.95, 0.99, 0.001]
            model.geom_condim[gid] = 4
    return model


def _quat_to_yaw(quat: np.ndarray) -> float:
    w, x, y, z = quat
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _world_to_base(vec_world: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(-yaw), np.sin(-yaw)
    return np.array(
        [
            c * vec_world[0] - s * vec_world[1],
            s * vec_world[0] + c * vec_world[1],
            vec_world[2],
        ],
        dtype=np.float64,
    )


class LeKiwiDynamicPickEnv:
    """LeKiwi 动态掉落滚动方块抓取环境 (3 阶段门控版).

    观测空间 (obs_dim = 29，全部转到车体自身坐标系):
      - arm_q (5), arm_dq / 5 (5) : 5 个机械臂关节角与速度
      - jaw_q (1), jaw_dq / 5 (1) : 夹爪开合角与速度
      - base_vel (3)              : 底盘本体速度 [vx, vy, wz]
      - cube_in_base (3)          : 黄方块相对底盘的 3D 位置
      - cube_vel_in_base (3)      : 黄方块当前的 3D 滚动速度
      - ee_in_base (3)            : 夹爪尖端相对底盘的 3D 位置
      - cube_minus_ee (3)         : 黄方块相对夹爪尖端的 3D 向量
      - cube_height (1)           : 黄方块底面离地高度
      - is_settled (1)            : 阶段门控标志 (0.0=方块还在滚/底盘锁定, 1.0=已静止/底盘解锁)

    动作空间 (act_dim = 9):
      - action[0:3] : 底盘速度 [vx, vy, omega] (阶段 1 时强制门控为 0)
      - action[3:8] : 5 个臂关节围绕 ARM_HOME 的偏置
      - action[8]   : 夹爪目标开合 [-1, 1] -> [0.0 (闭合), 0.6 (张开)]
    """

    def __init__(
        self,
        model: mujoco.MjModel | None = None,
        reward_cfg: PickRewardConfig | None = None,
        max_steps: int = 200,
        substeps: int = 10,
        seed: int = 42,
    ):
        self.model = model if model is not None else load_lekiwi_pick_model()
        self.data = mujoco.MjData(self.model)
        self.reward_cfg = reward_cfg if reward_cfg is not None else PickRewardConfig()
        self.max_steps = max_steps
        self.substeps = substeps  # 500Hz / 10 = 50Hz
        self.rng = np.random.default_rng(seed)
        self.kin = OmniKinematics()

        self.obs_dim = 29
        self.act_dim = 9

        # 刚体 / 几何体 ID
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
        self.ee_local_offset = np.array([0.0, -0.085, 0.0], dtype=np.float64)
        self.ee_local_forward = np.array([0.0, -1.0, 0.0], dtype=np.float64)

        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "yellow_cube")
        self.cube_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "yellow_cube_geom")
        cube_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        self.cube_qpos_adr = int(self.model.jnt_qposadr[cube_jnt_id])
        self.cube_qvel_adr = int(self.model.jnt_dofadr[cube_jnt_id])

        goal_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "lift_goal_marker")
        self.goal_mocap_id = int(self.model.body_mocapid[goal_body_id])

        self.fixed_pad_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"fixed_jaw_pad_{k}")
            for k in (1, 2, 3, 4)
        }
        self.moving_pad_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"moving_jaw_pad_{k}")
            for k in (1, 2, 3, 4)
        }
        # 用左右手指垫片正中点作为“虎口中心”，防止用固定指指尖去戳方块导致夹空!
        self.fixed_pad_center_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_2")
        self.moving_pad_center_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad_2")

        self.wheel_act_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                for n in ("base_left_wheel", "base_right_wheel", "base_back_wheel")
            ],
            dtype=np.int32,
        )
        self.arm_act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINTS],
            dtype=np.int32,
        )
        self.jaw_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "Jaw")

        self.arm_jnt_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS],
            dtype=np.int32,
        )
        self.jaw_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")

        self.arm_qpos_adr = np.array([self.model.jnt_qposadr[i] for i in self.arm_jnt_ids], dtype=np.int32)
        self.arm_qvel_adr = np.array([self.model.jnt_dofadr[i] for i in self.arm_jnt_ids], dtype=np.int32)
        self.jaw_qpos_adr = int(self.model.jnt_qposadr[self.jaw_jnt_id])
        self.jaw_qvel_adr = int(self.model.jnt_dofadr[self.jaw_jnt_id])

        self.arm_q_min = np.array([self.model.jnt_range[i, 0] for i in self.arm_jnt_ids], dtype=np.float64)
        self.arm_q_max = np.array([self.model.jnt_range[i, 1] for i in self.arm_jnt_ids], dtype=np.float64)

        self.cube_settled = False  # 一旦方块落地静止，就锁存为 True，解锁底盘并切入阶段 2
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self.step_count = 0

    def _get_ee_pos_and_forward(self) -> tuple[np.ndarray, np.ndarray]:
        """返回两根手指正中点(虎口中心)坐标与夹爪朝向，确保方块直接套进两指之间不夹空."""
        rot = self.data.xmat[self.ee_body_id].reshape(3, 3)
        pinch_center = 0.5 * (
            self.data.geom_xpos[self.fixed_pad_center_id]
            + self.data.geom_xpos[self.moving_pad_center_id]
        )
        fwd = rot @ self.ee_local_forward
        return pinch_center, fwd

    def _check_pinch_contact(self) -> tuple[bool, bool]:
        hit_fixed = False
        hit_moving = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == self.cube_geom_id:
                other = g2
            elif g2 == self.cube_geom_id:
                other = g1
            else:
                continue
            if other in self.fixed_pad_ids:
                hit_fixed = True
            elif other in self.moving_pad_ids:
                hit_moving = True
        return hit_fixed, hit_moving

    def _get_obs(self) -> np.ndarray:
        base_pos = self.data.xpos[self.base_body_id]
        yaw = _quat_to_yaw(self.data.xquat[self.base_body_id])

        arm_q = self.data.qpos[self.arm_qpos_adr]
        arm_dq = self.data.qvel[self.arm_qvel_adr]
        jaw_q = float(self.data.qpos[self.jaw_qpos_adr])
        jaw_dq = float(self.data.qvel[self.jaw_qvel_adr])

        v_body = _world_to_base(self.data.qvel[0:3], yaw)
        base_vel = np.array([v_body[0], v_body[1], self.data.qvel[5]], dtype=np.float64)

        cube_pos = self.data.xpos[self.cube_body_id]
        cube_vel_world = self.data.qvel[self.cube_qvel_adr : self.cube_qvel_adr + 3]
        cube_vel_base = _world_to_base(cube_vel_world, yaw)
        ee_pos, _ = self._get_ee_pos_and_forward()

        cube_in_base = _world_to_base(cube_pos - base_pos, yaw)
        ee_in_base = _world_to_base(ee_pos - base_pos, yaw)
        rel_ee_cube = _world_to_base(cube_pos - ee_pos, yaw)
        cube_height = max(0.0, float(cube_pos[2] - (FLOOR_Z + CUBE_HALF_SIZE)))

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
                [cube_height, 1.0 if self.cube_settled else 0.0],
            ]
        ).astype(np.float32)

    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, -0.065]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

        init_arm = np.clip(ARM_HOME + self.rng.uniform(-0.08, 0.08, size=5), self.arm_q_min, self.arm_q_max)
        self.data.qpos[self.arm_qpos_adr] = init_arm
        self.data.qpos[self.jaw_qpos_adr] = 1.1  # 初始大张嘴准备套方块
        self.data.ctrl[self.arm_act_ids] = init_arm
        self.data.ctrl[self.jaw_act_id] = 1.1
        self.data.ctrl[self.wheel_act_ids] = 0.0

        # 黄方块从半空掉落 + 带随机水平初速度和旋转，落地后弹跳滚动约 0.5~0.8 秒停稳
        drop_x = self.rng.uniform(0.32, 0.48)
        drop_y = self.rng.uniform(-0.18, 0.18)
        drop_z = FLOOR_Z + self.rng.uniform(0.18, 0.28)
        rand_quat = self.rng.normal(size=4)
        rand_quat /= np.linalg.norm(rand_quat) + 1e-8

        self.data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3] = [drop_x, drop_y, drop_z]
        self.data.qpos[self.cube_qpos_adr + 3 : self.cube_qpos_adr + 7] = rand_quat

        vx_c = self.rng.uniform(-0.22, 0.22)
        vy_c = self.rng.uniform(-0.28, 0.28)
        ang_c = self.rng.uniform(-8.0, 8.0, size=3)
        self.data.qvel[self.cube_qvel_adr : self.cube_qvel_adr + 3] = [vx_c, vy_c, 0.0]
        self.data.qvel[self.cube_qvel_adr + 3 : self.cube_qvel_adr + 6] = ang_c

        self.data.mocap_pos[self.goal_mocap_id] = [
            drop_x,
            drop_y,
            FLOOR_Z + CUBE_HALF_SIZE + self.reward_cfg.lift_target_h,
        ]
        mujoco.mj_forward(self.model, self.data)

        self.cube_settled = False
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self.step_count = 0
        return self._get_obs()

    def _compute_reward(self, act: np.ndarray) -> tuple[float, dict[str, float]]:
        """【你的 3 阶段分阶段奖励函数】."""
        cfg = self.reward_cfg
        base_pos = self.data.xpos[self.base_body_id]
        yaw = _quat_to_yaw(self.data.xquat[self.base_body_id])
        cube_pos = self.data.xpos[self.cube_body_id]
        cube_vel = self.data.qvel[self.cube_qvel_adr : self.cube_qvel_adr + 3]
        ee_pos, ee_fwd = self._get_ee_pos_and_forward()

        ee_dist = float(np.linalg.norm(cube_pos - ee_pos))
        cube_speed = float(np.linalg.norm(cube_vel))
        cube_height = max(0.0, float(cube_pos[2] - (FLOOR_Z + CUBE_HALF_SIZE)))

        # 夹爪朝向指向方块的余弦相似度 [-1, +1] (+1 表示正正对准方块!)
        to_cube_dir = (cube_pos - ee_pos) / (ee_dist + 1e-6)
        aim_cos = float(np.dot(ee_fwd, to_cube_dir))

        hit_fixed, hit_moving = self._check_pinch_contact()
        is_pinched = hit_fixed and hit_moving
        jaw_q = float(self.data.qpos[self.jaw_qpos_adr])
        r_smooth = -cfg.w_action_rate * float(np.sum((act - self.prev_action) ** 2))

        if not self.cube_settled:
            # -------- 阶段 1: 方块还在掉落/滚动，底盘锁死，夹爪瞄准方块并大张嘴 --------
            r_aim = cfg.w_aim * aim_cos + 0.4 * (jaw_q / 1.3)
            r_approach = 0.0
            r_grasp = 0.0
            r_lift = 0.0
            lifted_success = False
            total_reward = r_aim + r_smooth
        else:
            # -------- 阶段 2 & 3: 方块停稳、底盘解锁 -> 张大嘴把虎口套到方块上 -> 闭合夹紧 -> 举高 --------
            cube_in_base = _world_to_base(cube_pos - base_pos, yaw)
            base_err = float(np.hypot(cube_in_base[0] - 0.22, cube_in_base[1]))

            r_aim = 0.3 * aim_cos
            r_approach = (
                -cfg.w_dist * ee_dist
                + cfg.w_close * float(np.exp(-8.0 * ee_dist))
                - cfg.w_base_guide * base_err
            )
            # 夹爪开合门控 (防空闭嘴蹭分):
            # - 远离方块且未碰到: 轻轻鼓励张开准备套入
            # - 虎口真正套进 <= 3.5cm 或任意手指已碰到方块: 强力奖励收缩闭合夹紧!
            if ee_dist <= 0.035 or hit_fixed or hit_moving:
                r_jaw = cfg.w_jaw_close * (1.0 - jaw_q / 1.3)
            else:
                r_jaw = cfg.w_jaw_open * (jaw_q / 1.3)

            # 阶梯接触奖励 + 你的“夹正中心奖励”: 越正对正方体中心，举起来越稳!
            if is_pinched:
                r_center = cfg.w_center * float(np.exp(-40.0 * ee_dist))
                r_grasp = cfg.w_grasp + r_center
            elif hit_fixed or hit_moving:
                r_grasp = cfg.w_touch_one
            else:
                r_grasp = 0.0

            # 阶段 3 强力举起奖励: 打破“趴地按住不动”的局部最优!
            if is_pinched:
                ee_lift = max(0.0, float(ee_pos[2] - (FLOOR_Z + CUBE_HALF_SIZE)))
                up_vel_bonus = cfg.w_lift_vel if float(cube_vel[2]) > 0.02 else 0.0
                r_lift = (
                    20.0 * min(ee_lift, cfg.lift_target_h)
                    + cfg.w_lift * min(cube_height, cfg.lift_target_h)
                    + up_vel_bonus
                )
            else:
                r_lift = 0.0
            lifted_success = is_pinched and (cube_height >= cfg.lift_target_h)
            r_success = cfg.w_lift_success if lifted_success else 0.0

            total_reward = r_aim + r_approach + r_jaw + r_grasp + r_lift + r_success + r_smooth

        info = {
            "ee_dist": ee_dist,
            "aim_cos": aim_cos,
            "cube_speed": cube_speed,
            "cube_height": cube_height,
            "settled": 1.0 if self.cube_settled else 0.0,
            "pinched": 1.0 if is_pinched else 0.0,
            "lifted": 1.0 if lifted_success else 0.0,
            "r_aim": r_aim,
            "r_approach": r_approach,
            "r_grasp": r_grasp,
            "r_lift": r_lift,
        }
        return float(total_reward), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, float, dict[str, float]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        # ---- 你的核心门控设计: 方块未静止时底盘速度强制为 0，静止后立即解锁! ----
        if self.cube_settled:
            wheel_vels = np.clip(
                self.kin.body_vel_to_wheels(act[0] * 0.28, act[1] * 0.24, act[2] * 1.2), -6.0, 6.0
            )
        else:
            wheel_vels = np.zeros(3, dtype=np.float64)
        self.data.ctrl[self.wheel_act_ids] = wheel_vels

        # 机械臂 5 关节 (Wrist_Roll 限制在水平开口 1.57±0.4 附近防翻成上下顶地板) + 第 9 维夹爪开合
        arm_scale = np.array([1.2, 1.2, 1.2, 1.2, 0.4], dtype=np.float64)
        arm_target = np.clip(ARM_HOME + act[3:8] * arm_scale, self.arm_q_min, self.arm_q_max)
        self.data.ctrl[self.arm_act_ids] = arm_target
        self.data.ctrl[self.jaw_act_id] = np.clip((act[8] + 1.0) * 0.65, 0.0, 1.3)

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1

        # 检测方块是否已落地并完全停稳 (一旦停稳就锁存为 True，防止被夹起来移动时又误判成未停稳)
        cube_pos = self.data.xpos[self.cube_body_id]
        cube_speed = float(np.linalg.norm(self.data.qvel[self.cube_qvel_adr : self.cube_qvel_adr + 3]))
        cube_height = max(0.0, float(cube_pos[2] - (FLOOR_Z + CUBE_HALF_SIZE)))
        if (not self.cube_settled) and (self.step_count >= 12) and (cube_height < 0.015) and (cube_speed < self.reward_cfg.settle_speed_thresh):
            self.cube_settled = True

        self.data.mocap_pos[self.goal_mocap_id] = [
            cube_pos[0],
            cube_pos[1],
            FLOOR_Z + CUBE_HALF_SIZE + self.reward_cfg.lift_target_h,
        ]

        reward, info = self._compute_reward(act)
        self.prev_action = act
        done = 1.0 if self.step_count >= self.max_steps else 0.0
        return self._get_obs(), reward, done, info


class VecLeKiwiPickEnv:
    """多考场并行包装器."""

    def __init__(
        self,
        num_envs: int = 16,
        reward_cfg: PickRewardConfig | None = None,
        max_steps: int = 200,
        device: str = "cpu",
        seed: int = 42,
    ):
        self.num_envs = num_envs
        self.device = device
        self.shared_model = load_lekiwi_pick_model()
        self.envs = [
            LeKiwiDynamicPickEnv(
                model=self.shared_model,
                reward_cfg=reward_cfg,
                max_steps=max_steps,
                seed=seed + i,
            )
            for i in range(num_envs)
        ]
        self.obs_dim = self.envs[0].obs_dim
        self.act_dim = self.envs[0].act_dim

    def reset(self) -> torch.Tensor:
        return torch.tensor(
            np.stack([e.reset() for e in self.envs]), dtype=torch.float32, device=self.device
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        act_np = actions.detach().cpu().numpy()
        obs_list, rew_list, done_list = [], [], []
        dists, aims, heights, pincheds, lifteds = [], [], [], [], []

        for i, env in enumerate(self.envs):
            obs, rew, done, info = env.step(act_np[i])
            if done > 0.5:
                obs = env.reset()
            obs_list.append(obs)
            rew_list.append(rew)
            done_list.append(done)
            dists.append(info["ee_dist"])
            aims.append(info["aim_cos"])
            heights.append(info["cube_height"])
            pincheds.append(info["pinched"])
            lifteds.append(info["lifted"])

        return (
            torch.tensor(np.stack(obs_list), dtype=torch.float32, device=self.device),
            torch.tensor(rew_list, dtype=torch.float32, device=self.device),
            torch.tensor(done_list, dtype=torch.float32, device=self.device),
            {
                "mean_dist": float(np.mean(dists)),
                "mean_aim": float(np.mean(aims)),
                "mean_height": float(np.mean(heights)),
                "pinch_rate": float(np.mean(pincheds)),
                "lift_rate": float(np.mean(lifteds)),
            },
        )


def _worker_loop(
    conn,
    num_local_envs: int,
    reward_cfg: PickRewardConfig,
    max_steps: int,
    base_seed: int,
    send_render_state: bool,
) -> None:
    """多进程子进程: 每个 CPU 核心独立推进一组 MuJoCo 考场，真正多核并行!"""
    shared_model = load_lekiwi_pick_model()
    envs = [
        LeKiwiDynamicPickEnv(
            model=shared_model,
            reward_cfg=reward_cfg,
            max_steps=max_steps,
            seed=base_seed + i,
        )
        for i in range(num_local_envs)
    ]
    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            obs = np.stack([e.reset() for e in envs])
            render_state = (envs[0].data.qpos.copy(), envs[0].data.mocap_pos.copy()) if send_render_state else None
            conn.send((obs, render_state))
        elif cmd == "step":
            obs_l, rew_l, done_l = [], [], []
            dists, aims, heights, pincheds, lifteds = [], [], [], [], []
            for i, e in enumerate(envs):
                o, r, d, info = e.step(payload[i])
                if d > 0.5:
                    o = e.reset()
                obs_l.append(o)
                rew_l.append(r)
                done_l.append(d)
                dists.append(info["ee_dist"])
                aims.append(info["aim_cos"])
                heights.append(info["cube_height"])
                pincheds.append(info["pinched"])
                lifteds.append(info["lifted"])
            render_state = (envs[0].data.qpos.copy(), envs[0].data.mocap_pos.copy()) if send_render_state else None
            conn.send(
                (
                    np.stack(obs_l),
                    np.asarray(rew_l, dtype=np.float32),
                    np.asarray(done_l, dtype=np.float32),
                    (dists, aims, heights, pincheds, lifteds),
                    render_state,
                )
            )
        elif cmd == "close":
            conn.close()
            break


class ParallelLeKiwiPickEnv:
    """真正的多核多进程并行 LeKiwi 抓取环境 (支持 32 考场同时跑 + 主进程无损 3D 直播)."""

    def __init__(
        self,
        num_envs: int = 32,
        num_workers: int = 8,
        reward_cfg: PickRewardConfig | None = None,
        max_steps: int = 200,
        device: str = "cpu",
        seed: int = 42,
        enable_render: bool = False,
    ):
        assert num_envs % num_workers == 0, "num_envs 必须是 num_workers 的整数倍"
        self.num_envs = num_envs
        self.num_workers = num_workers
        self.envs_per_worker = num_envs // num_workers
        self.device = device
        self.enable_render = enable_render
        self.obs_dim = 29
        self.act_dim = 9

        cfg = reward_cfg if reward_cfg is not None else PickRewardConfig()
        self.render_model = load_lekiwi_pick_model() if enable_render else None
        self.render_data = mujoco.MjData(self.render_model) if enable_render else None

        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for w in range(num_workers):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker_loop,
                args=(
                    child_conn,
                    self.envs_per_worker,
                    cfg,
                    max_steps,
                    seed + w * self.envs_per_worker,
                    enable_render and (w == 0),
                ),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.procs.append(p)

    def _sync_render_data(self, render_state) -> None:
        if self.enable_render and render_state is not None:
            qpos, mocap_pos = render_state
            self.render_data.qpos[:] = qpos
            self.render_data.mocap_pos[:] = mocap_pos
            mujoco.mj_forward(self.render_model, self.render_data)

    def reset(self) -> torch.Tensor:
        for c in self.conns:
            c.send(("reset", None))
        obs_chunks = []
        for w, c in enumerate(self.conns):
            obs_w, render_state = c.recv()
            obs_chunks.append(obs_w)
            if w == 0:
                self._sync_render_data(render_state)
        return torch.tensor(np.concatenate(obs_chunks, axis=0), dtype=torch.float32, device=self.device)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        act_np = actions.detach().cpu().numpy()
        k = self.envs_per_worker
        for w, c in enumerate(self.conns):
            c.send(("step", act_np[w * k : (w + 1) * k]))

        obs_chunks, rew_chunks, done_chunks = [], [], []
        dists, aims, heights, pincheds, lifteds = [], [], [], [], []
        for w, c in enumerate(self.conns):
            o_w, r_w, d_w, metrics, render_state = c.recv()
            obs_chunks.append(o_w)
            rew_chunks.append(r_w)
            done_chunks.append(d_w)
            dists.extend(metrics[0])
            aims.extend(metrics[1])
            heights.extend(metrics[2])
            pincheds.extend(metrics[3])
            lifteds.extend(metrics[4])
            if w == 0:
                self._sync_render_data(render_state)

        return (
            torch.tensor(np.concatenate(obs_chunks, axis=0), dtype=torch.float32, device=self.device),
            torch.tensor(np.concatenate(rew_chunks, axis=0), dtype=torch.float32, device=self.device),
            torch.tensor(np.concatenate(done_chunks, axis=0), dtype=torch.float32, device=self.device),
            {
                "mean_dist": float(np.mean(dists)),
                "mean_aim": float(np.mean(aims)),
                "mean_height": float(np.mean(heights)),
                "pinch_rate": float(np.mean(pincheds)),
                "lift_rate": float(np.mean(lifteds)),
            },
        )

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
                c.close()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)
