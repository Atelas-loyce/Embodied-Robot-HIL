"""Damped Least-Squares Jacobian IK + 4-stage grasp controller for LeKiwi SO-ARM.

Executes a grasp pose predicted by GraspPointNet without any RL policy:
    1. APPROACH : omni-wheel base aligns object into the SO-ARM sweet spot (x~0.26m, y~0)
    2. PREGRASP : Jacobian IK positions open gripper 5.5cm above predicted grasp center
    3. DESCEND  : Jacobian IK lowers pinch center onto (gx, gy, gz) & closes jaw
    4. LIFT     : Jacobian IK lifts 11cm and checks physical pinch + lift height >= 7cm
"""
from __future__ import annotations

import math
import time
import mujoco
import numpy as np

from .env import (
    ARM_HOME,
    ARM_JOINTS,
    FLOOR_Z,
    _quat_to_yaw,
    _world_to_base,
)
from .grasp_pointnet import GraspPointNet, extract_object_pointcloud, predict_grasp


def base_to_world(p_base: np.ndarray, base_pos: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    wx = base_pos[0] + c * p_base[0] - s * p_base[1]
    wy = base_pos[1] + s * p_base[0] + c * p_base[1]
    wz = base_pos[2] + p_base[2]
    return np.array([wx, wy, wz], dtype=np.float64)


def solve_arm_ik(
    model: mujoco.MjModel,
    ik_data: mujoco.MjData,
    live_data: mujoco.MjData,
    target_world: np.ndarray,
    arm_qpos_adr: np.ndarray,
    arm_dof_adr: np.ndarray,
    arm_q_min: np.ndarray,
    arm_q_max: np.ndarray,
    pad1_gid: int,
    pad2_gid: int,
    wrist_roll_target: float = 1.57,
    iters: int = 24,
    damping: float = 0.04,
) -> np.ndarray:
    """Solve 4-DOF position IK (Rotation, Pitch, Elbow, Wrist_Pitch) + explicit Wrist_Roll."""
    ik_data.qpos[:] = live_data.qpos
    # Seed Wrist_Roll to desired grasp orientation (1.57 = fingers horizontal left-right)
    ik_data.qpos[arm_qpos_adr[4]] = float(np.clip(wrist_roll_target, arm_q_min[4], arm_q_max[4]))
    mujoco.mj_forward(model, ik_data)

    pos_dofs = arm_dof_adr[:4]
    pos_qadr = arm_qpos_adr[:4]
    jacp1 = np.zeros((3, model.nv), dtype=np.float64)
    jacp2 = np.zeros((3, model.nv), dtype=np.float64)

    for _ in range(iters):
        cur = 0.5 * (ik_data.geom_xpos[pad1_gid] + ik_data.geom_xpos[pad2_gid])
        err = target_world - cur
        if float(np.linalg.norm(err)) < 0.002:
            break
        mujoco.mj_jacGeom(model, ik_data, jacp1, None, pad1_gid)
        mujoco.mj_jacGeom(model, ik_data, jacp2, None, pad2_gid)
        J = 0.5 * (jacp1[:, pos_dofs] + jacp2[:, pos_dofs])  # (3, 4)
        # Damped least-squares: dq = J^T (J J^T + lambda^2 I)^-1 err
        jjt = J @ J.T + (damping ** 2) * np.eye(3)
        dq = J.T @ np.linalg.solve(jjt, err)
        dq = np.clip(dq, -0.20, 0.20)
        q_new = np.clip(ik_data.qpos[pos_qadr] + 0.65 * dq, arm_q_min[:4], arm_q_max[:4])
        ik_data.qpos[pos_qadr] = q_new
        mujoco.mj_forward(model, ik_data)

    return ik_data.qpos[arm_qpos_adr].copy()


def _omni_wheel_ctrl(vx: float, vy: float, wz: float) -> np.ndarray:
    """Convert base velocity (vx, vy, wz) to 3 omni-wheel actuator commands (matching env.py)."""
    # Same kinematic mapping as LeKiwiDynamicPickEnv
    r_wheel = 0.05
    r_base = 0.125
    angles = np.deg2rad([240.0, 120.0, 0.0])  # left, right, back
    w = np.array([
        (-math.sin(a) * vx + math.cos(a) * vy + r_base * wz) / r_wheel
        for a in angles
    ], dtype=np.float64)
    return np.clip(w, -6.0, 6.0)


def run_sl_ik_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    grasp_net: GraspPointNet,
    device,
    max_steps: int = 320,
    rng: np.random.Generator | None = None,
) -> dict:
    """Execute one complete Supervised PointNet + Jacobian IK grasp episode (50 Hz control)."""
    t0 = time.perf_counter()
    ik_data = mujoco.MjData(model)

    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "yellow_cube")
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "yellow_cube_geom")
    front_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")

    wheel_aids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in ("base_left_wheel", "base_right_wheel", "base_back_wheel")
    ], dtype=np.int32)
    arm_aids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINTS
    ], dtype=np.int32)
    arm_jids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS
    ], dtype=np.int32)
    arm_qpos_adr = np.array([model.jnt_qposadr[i] for i in arm_jids], dtype=np.int32)
    arm_dof_adr = np.array([model.jnt_dofadr[i] for i in arm_jids], dtype=np.int32)
    arm_q_min = np.array([model.jnt_range[i, 0] for i in arm_jids], dtype=np.float64)
    arm_q_max = np.array([model.jnt_range[i, 1] for i in arm_jids], dtype=np.float64)
    jaw_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "Jaw")

    pad1_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_2")
    pad2_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad_2")
    fixed_pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"fixed_jaw_pad_{k}") for k in (1, 2, 3, 4)}
    moving_pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"moving_jaw_pad_{k}") for k in (1, 2, 3, 4)}

    def is_pinched() -> bool:
        hf, hm = False, False
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == cube_gid:
                other = g2
            elif g2 == cube_gid:
                other = g1
            else:
                continue
            if other in fixed_pads:
                hf = True
            elif other in moving_pads:
                hm = True
        return hf and hm

    stage = "APPROACH"
    stage_steps = 0
    pred_world = None
    pred_yaw_rel = 0.0
    pred_width = 0.028
    arm_target = ARM_HOME.copy()
    jaw_target = 0.85
    pinched_ever = False
    max_lift_cm = 0.0
    lifted = False

    # 10 physics substeps of 2ms = 20ms (50 Hz control)
    n_sub = 10
    for step in range(max_steps):
        stage_steps += 1
        base_pos = data.xpos[base_bid].copy()
        base_yaw = _quat_to_yaw(data.xquat[base_bid])

        # Refresh PointNet prediction during APPROACH and start of PREGRASP
        if stage == "APPROACH" and (step % 5 == 0 or pred_world is None):
            pts = extract_object_pointcloud(model, data, renderer, front_cam, base_bid, rng=rng)
            if pts is not None:
                p_base, g_yaw, g_w = predict_grasp(grasp_net, pts, device)
                pred_world = base_to_world(p_base, base_pos, base_yaw)
                pred_yaw_rel = g_yaw
                pred_width = g_w

        vx, vy, wz = 0.0, 0.0, 0.0
        if stage == "APPROACH":
            arm_target = ARM_HOME.copy()
            jaw_target = 0.90
            if pred_world is not None:
                rel = _world_to_base(pred_world - base_pos, base_yaw)
                # Sweet spot for SO-ARM100 on LeKiwi: x ~ 0.255m, y ~ 0.0m
                ex = rel[0] - 0.255
                ey = rel[1]
                vx = float(np.clip(1.6 * ex, -0.25, 0.25))
                vy = float(np.clip(1.6 * ey, -0.20, 0.20))
                if abs(ex) < 0.022 and abs(ey) < 0.022 and stage_steps >= 10:
                    # Final clean PointNet snapshot right before IK
                    pts = extract_object_pointcloud(model, data, renderer, front_cam, base_bid, rng=rng)
                    if pts is not None:
                        p_base, g_yaw, g_w = predict_grasp(grasp_net, pts, device)
                        pred_world = base_to_world(p_base, base_pos, base_yaw)
                        pred_yaw_rel = g_yaw
                        pred_width = g_w
                    stage = "PREGRASP"
                    stage_steps = 0
            elif stage_steps > 40:
                break

        elif stage == "PREGRASP":
            pre_target = pred_world + np.array([0.0, 0.0, 0.058])
            # Align Wrist_Roll around 1.57 (horizontal fingers) +/- predicted grasp yaw
            w_roll = float(np.clip(1.57 + pred_yaw_rel, arm_q_min[4], arm_q_max[4]))
            arm_target = solve_arm_ik(
                model, ik_data, data, pre_target,
                arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                pad1_gid, pad2_gid, wrist_roll_target=w_roll,
            )
            jaw_target = 0.95
            cur_pinch = 0.5 * (data.geom_xpos[pad1_gid] + data.geom_xpos[pad2_gid])
            if float(np.linalg.norm(cur_pinch - pre_target)) < 0.025 or stage_steps >= 45:
                stage = "DESCEND"
                stage_steps = 0

        elif stage == "DESCEND":
            grasp_target = pred_world + np.array([0.0, 0.0, 0.002])
            w_roll = float(np.clip(1.57 + pred_yaw_rel, arm_q_min[4], arm_q_max[4]))
            arm_target = solve_arm_ik(
                model, ik_data, data, grasp_target,
                arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                pad1_gid, pad2_gid, wrist_roll_target=w_roll,
            )
            jaw_target = 0.95
            cur_pinch = 0.5 * (data.geom_xpos[pad1_gid] + data.geom_xpos[pad2_gid])
            if float(np.linalg.norm(cur_pinch - grasp_target)) < 0.018 or stage_steps >= 40:
                stage = "CLOSE"
                stage_steps = 0

        elif stage == "CLOSE":
            jaw_target = 0.02
            if is_pinched():
                pinched_ever = True
            if stage_steps >= 28:
                stage = "LIFT"
                stage_steps = 0

        elif stage == "LIFT":
            lift_target = pred_world + np.array([0.0, 0.0, 0.125])
            w_roll = float(np.clip(1.57 + pred_yaw_rel, arm_q_min[4], arm_q_max[4]))
            arm_target = solve_arm_ik(
                model, ik_data, data, lift_target,
                arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                pad1_gid, pad2_gid, wrist_roll_target=w_roll,
            )
            jaw_target = 0.02
            if is_pinched():
                pinched_ever = True
            cube_z = float(data.xpos[cube_bid][2])
            half_h = float(model.geom_size[cube_gid][2] if model.geom_type[cube_gid] == mujoco.mjtGeom.mjGEOM_BOX else model.geom_size[cube_gid][1])
            lift_cm = max(0.0, (cube_z - (FLOOR_Z + half_h)) * 100.0)
            max_lift_cm = max(max_lift_cm, lift_cm)
            if lift_cm >= 7.0 and is_pinched():
                lifted = True
                if stage_steps >= 35:
                    break
            elif stage_steps >= 65:
                break

        data.ctrl[wheel_aids] = _omni_wheel_ctrl(vx, vy, wz)
        # Smooth arm joint slew
        cur_arm = data.qpos[arm_qpos_adr]
        data.ctrl[arm_aids] = np.clip(
            cur_arm + np.clip(arm_target - cur_arm, -0.14, 0.14), arm_q_min, arm_q_max
        )
        data.ctrl[jaw_aid] = jaw_target

        for _ in range(n_sub):
            mujoco.mj_step(model, data)

    return {
        "pinched": bool(pinched_ever),
        "lifted": bool(lifted),
        "max_lift_cm": round(max_lift_cm, 2),
        "steps": step + 1,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
