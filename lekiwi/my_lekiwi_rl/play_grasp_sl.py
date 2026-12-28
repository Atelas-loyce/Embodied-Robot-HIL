"""Interactive 3D MuJoCo viewer for Supervised 3D PointNet + Jacobian IK grasping.

Uses a separate `spawn` subprocess for offscreen depth rendering so Windows
OpenGL contexts never conflict with `mujoco.viewer.launch_passive`.

Usage:
    .\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.play_grasp_sl
"""
from __future__ import annotations

import math
import multiprocessing as mp
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from .env import ARM_HOME, ARM_JOINTS, FLOOR_Z, _quat_to_yaw, _world_to_base, load_lekiwi_pick_model
from .grasp_ik import _omni_wheel_ctrl, base_to_world, solve_arm_ik
from .grasp_pointnet import GraspPointNet, IMG_H, IMG_W, extract_object_pointcloud, predict_grasp


SL_CKPT = Path(__file__).resolve().parent / "checkpoints" / "grasp_pointnet.pt"
PALETTE = [
    ("红", [0.92, 0.18, 0.18, 1.0]),
    ("蓝", [0.18, 0.42, 0.92, 1.0]),
    ("黄", [1.00, 0.85, 0.10, 1.0]),
    ("白", [0.88, 0.88, 0.88, 1.0]),
]
SUITES = [
    ("标准正方体", "standard_cube"),
    ("旋转长方体", "rotated_bar"),
    ("小圆柱/杯子", "small_cylinder"),
]


def _yaw_to_quat_wxyz(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]


def _apply_shape(model: mujoco.MjModel, cube_gid: int, suite: str, rgba: list[float]) -> float:
    if suite == "standard_cube":
        model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_BOX
        model.geom_size[cube_gid] = [0.014, 0.014, 0.014]
        half_h = 0.014
    elif suite == "rotated_bar":
        model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_BOX
        model.geom_size[cube_gid] = [0.027, 0.013, 0.014]
        half_h = 0.014
    else:
        model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_CYLINDER
        model.geom_size[cube_gid] = [0.014, 0.020, 0.0]
        half_h = 0.020
    model.geom_rgba[cube_gid] = rgba
    return half_h


def _pc_worker(conn) -> None:
    """Isolated spawn worker for offscreen MuJoCo depth -> 3D point cloud."""
    model = load_lekiwi_pick_model()
    data = mujoco.MjData(model)
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "yellow_cube_geom")
    front_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    rng = np.random.default_rng(42)

    with mujoco.Renderer(model, height=IMG_H, width=IMG_W) as renderer:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            qpos, suite, rgba = payload
            _apply_shape(model, cube_gid, suite, rgba)
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            pts = extract_object_pointcloud(model, data, renderer, front_cam, base_bid, rng=rng)
            conn.send(pts)
    conn.close()


def main() -> None:
    if not SL_CKPT.exists():
        raise FileNotFoundError(f"请先运行 train_grasp_sl 生成权重: {SL_CKPT}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(SL_CKPT, map_location=device, weights_only=False)
    grasp_net = GraspPointNet().to(device)
    grasp_net.load_state_dict(ckpt["model_state"])
    grasp_net.eval()

    model = load_lekiwi_pick_model()
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "yellow_cube")
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "yellow_cube_geom")
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    cube_qadr = int(model.jnt_qposadr[cube_jid])

    wheel_aids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in ("base_left_wheel", "base_right_wheel", "base_back_wheel")
    ], dtype=np.int32)
    arm_aids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINTS], dtype=np.int32)
    arm_jids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS], dtype=np.int32)
    arm_qpos_adr = np.array([model.jnt_qposadr[i] for i in arm_jids], dtype=np.int32)
    arm_dof_adr = np.array([model.jnt_dofadr[i] for i in arm_jids], dtype=np.int32)
    arm_q_min = np.array([model.jnt_range[i, 0] for i in arm_jids], dtype=np.float64)
    arm_q_max = np.array([model.jnt_range[i, 1] for i in arm_jids], dtype=np.float64)
    jaw_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "Jaw")
    jaw_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")])

    pad1_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_2")
    pad2_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad_2")
    fixed_pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"fixed_jaw_pad_{k}") for k in (1, 2, 3, 4)}
    moving_pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"moving_jaw_pad_{k}") for k in (1, 2, 3, 4)}

    def is_pinched() -> bool:
        hf, hm = False, False
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 == cube_gid else (g1 if g2 == cube_gid else -1)
            if other in fixed_pads:
                hf = True
            elif other in moving_pads:
                hm = True
        return hf and hm

    ctx = mp.get_context("spawn")
    p_conn, c_conn = ctx.Pipe()
    worker = ctx.Process(target=_pc_worker, args=(c_conn,), daemon=True)
    worker.start()
    c_conn.close()

    rng = np.random.default_rng(2026)
    print("=" * 72)
    print("已打开 MuJoCo 3D 实时窗口：监督学习 PointNet + 雅可比 IK 多形状抓取演示！")
    print("将循环演示：标准正方体 → 旋转长方体 → 小圆柱/杯子（随机红/蓝/黄/白）")
    print("关闭 MuJoCo 窗口即可退出。")
    print("=" * 72)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.25, 0.0, 0.0]
            viewer.cam.distance = 1.25
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -26

            ep = 0
            while viewer.is_running():
                ep += 1
                suite_cn, suite = SUITES[(ep - 1) % len(SUITES)]
                col_cn, rgba = PALETTE[(ep - 1) % len(PALETTE)]
                ox = float(rng.uniform(0.32, 0.48))
                oy = float(rng.uniform(-0.12, 0.12))
                obj_yaw = float(rng.uniform(-math.pi, math.pi))

                mujoco.mj_resetData(model, data)
                half_h = _apply_shape(model, cube_gid, suite, rgba)
                data.qpos[0:3] = [0.0, 0.0, -0.065]
                data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                data.qpos[arm_qpos_adr] = ARM_HOME
                data.qpos[jaw_qadr] = 0.85
                data.qpos[cube_qadr:cube_qadr + 3] = [ox, oy, FLOOR_Z + half_h]
                data.qpos[cube_qadr + 3:cube_qadr + 7] = _yaw_to_quat_wxyz(obj_yaw)
                mujoco.mj_forward(model, data)

                print(f"\n[第 {ep:02d} 轮] {col_cn}色 {suite_cn} | 位置=({ox:.2f}, {oy:.2f}) | 偏航={math.degrees(obj_yaw):.0f}°", flush=True)

                stage = "APPROACH"
                stage_steps = 0
                pred_world = None
                pred_yaw_rel = 0.0
                arm_target = ARM_HOME.copy()
                jaw_target = 0.90
                max_lift_cm = 0.0

                for step in range(280):
                    if not viewer.is_running():
                        break
                    t0 = time.perf_counter()
                    stage_steps += 1
                    base_pos = data.xpos[base_bid].copy()
                    base_yaw = _quat_to_yaw(data.xquat[base_bid])

                    if stage == "APPROACH" and (step % 5 == 0 or pred_world is None):
                        p_conn.send(("pc", (data.qpos.copy(), suite, rgba)))
                        pts = p_conn.recv()
                        if pts is not None:
                            p_base, g_yaw, _gw = predict_grasp(grasp_net, pts, device)
                            pred_world = base_to_world(p_base, base_pos, base_yaw)
                            pred_yaw_rel = g_yaw
                            # Place translucent green reference sphere 10 cm above predicted grasp center
                            data.mocap_pos[0] = pred_world + np.array([0.0, 0.0, 0.10])

                    vx, vy, wz = 0.0, 0.0, 0.0
                    if stage == "APPROACH":
                        arm_target = ARM_HOME.copy()
                        jaw_target = 0.90
                        if pred_world is not None:
                            rel = _world_to_base(pred_world - base_pos, base_yaw)
                            ex, ey = rel[0] - 0.255, rel[1]
                            vx = float(np.clip(1.6 * ex, -0.25, 0.25))
                            vy = float(np.clip(1.6 * ey, -0.20, 0.20))
                            if abs(ex) < 0.022 and abs(ey) < 0.022 and stage_steps >= 10:
                                p_conn.send(("pc", (data.qpos.copy(), suite, rgba)))
                                pts = p_conn.recv()
                                if pts is not None:
                                    p_base, g_yaw, _gw = predict_grasp(grasp_net, pts, device)
                                    pred_world = base_to_world(p_base, base_pos, base_yaw)
                                    pred_yaw_rel = g_yaw
                                stage, stage_steps = "PREGRASP", 0
                    elif stage == "PREGRASP":
                        pre_target = pred_world + np.array([0.0, 0.0, 0.058])
                        w_roll = float(np.clip(1.57 + pred_yaw_rel, arm_q_min[4], arm_q_max[4]))
                        arm_target = solve_arm_ik(
                            model, ik_data, data, pre_target,
                            arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                            pad1_gid, pad2_gid, wrist_roll_target=w_roll,
                        )
                        jaw_target = 0.95
                        cur_pinch = 0.5 * (data.geom_xpos[pad1_gid] + data.geom_xpos[pad2_gid])
                        if float(np.linalg.norm(cur_pinch - pre_target)) < 0.025 or stage_steps >= 45:
                            stage, stage_steps = "DESCEND", 0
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
                            stage, stage_steps = "CLOSE", 0
                    elif stage == "CLOSE":
                        jaw_target = 0.02
                        if stage_steps >= 28:
                            stage, stage_steps = "LIFT", 0
                    elif stage == "LIFT":
                        lift_target = pred_world + np.array([0.0, 0.0, 0.125])
                        w_roll = float(np.clip(1.57 + pred_yaw_rel, arm_q_min[4], arm_q_max[4]))
                        arm_target = solve_arm_ik(
                            model, ik_data, data, lift_target,
                            arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                            pad1_gid, pad2_gid, wrist_roll_target=w_roll,
                        )
                        jaw_target = 0.02
                        lift_cm = max(0.0, (float(data.xpos[cube_bid][2]) - (FLOOR_Z + half_h)) * 100.0)
                        max_lift_cm = max(max_lift_cm, lift_cm)
                        if stage_steps >= 65:
                            break

                    data.ctrl[wheel_aids] = _omni_wheel_ctrl(vx, vy, wz)
                    cur_arm = data.qpos[arm_qpos_adr]
                    data.ctrl[arm_aids] = np.clip(
                        cur_arm + np.clip(arm_target - cur_arm, -0.14, 0.14), arm_q_min, arm_q_max
                    )
                    data.ctrl[jaw_aid] = jaw_target

                    for _ in range(10):
                        mujoco.mj_step(model, data)
                    viewer.sync()
                    rem = 0.02 - (time.perf_counter() - t0)
                    if rem > 0:
                        time.sleep(rem)

                print(f"  -> 结果: 夹住={int(is_pinched())} | 最高举高={max_lift_cm:.1f} cm", flush=True)
    finally:
        try:
            p_conn.send(("close", None))
        except Exception:
            pass
        worker.join(timeout=3)


if __name__ == "__main__":
    main()
