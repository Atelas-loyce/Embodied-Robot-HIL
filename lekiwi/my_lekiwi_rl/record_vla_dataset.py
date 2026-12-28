r"""Auto-record a LeRobot-format VLA grasping dataset in MuJoCo using PointNet + IK.

Uses our V0.5.4 GraspPointNet + Jacobian IK controller (97.8% success, smooth trajectories)
as an automated expert to collect multi-color, multi-shape grasping episodes with
front RGB camera frames, 9-D proprioceptive state, 9-D continuous actions, and
natural-language task prompts.

Default output is strictly on D: (never C:):
    D:\lekiwi_vla\datasets\lekiwi_grasp_v1

Usage (inside D:\lekiwi_vla\.venv):
    $env:HF_HOME = "D:\huggingface"
    D:\lekiwi_vla\.venv\Scripts\python.exe -m my_lekiwi_rl.record_vla_dataset --episodes 60
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from .env import (
    ARM_HOME,
    ARM_JOINTS,
    FLOOR_Z,
    _quat_to_yaw,
    _world_to_base,
    load_lekiwi_pick_model,
)
from .grasp_ik import _omni_wheel_ctrl, base_to_world, solve_arm_ik
from .grasp_pointnet import GraspPointNet, IMG_H, IMG_W, extract_object_pointcloud, predict_grasp


SL_CKPT = Path(__file__).resolve().parent / "checkpoints" / "grasp_pointnet.pt"

COLORS = [
    ("yellow", [1.00, 0.85, 0.10, 1.0]),
    ("red", [0.92, 0.18, 0.18, 1.0]),
    ("blue", [0.18, 0.42, 0.92, 1.0]),
    ("white", [0.88, 0.88, 0.88, 1.0]),
]

SHAPES = [
    ("cube", "standard_cube"),
    ("bar", "rotated_bar"),
    ("cylinder", "small_cylinder"),
]

STATE_NAMES = [
    "base_x", "base_y", "base_yaw",
    "arm_rotation", "arm_pitch", "arm_elbow", "arm_wrist_pitch", "arm_wrist_roll",
    "arm_jaw",
]

ACTION_NAMES = [
    "base_vx", "base_vy", "base_wz",
    "arm_rotation", "arm_pitch", "arm_elbow", "arm_wrist_pitch", "arm_wrist_roll",
    "arm_jaw",
]


def _yaw_to_quat_wxyz(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]


def configure_episode_object(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    suite: str,
    ox: float,
    oy: float,
    obj_yaw: float,
    rgba: list[float],
) -> float:
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "yellow_cube_geom")
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    cube_qadr = int(model.jnt_qposadr[cube_jid])
    arm_qadr = np.array([
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in ARM_JOINTS
    ], dtype=np.int32)
    jaw_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")])

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, -0.065]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[arm_qadr] = ARM_HOME
    data.qpos[jaw_qadr] = 0.85
    data.ctrl[:] = 0.0

    if suite == "standard_cube":
        model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_BOX
        model.geom_size[cube_gid] = [0.014, 0.014, 0.014]
        half_h = 0.014
    elif suite == "rotated_bar":
        model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_BOX
        model.geom_size[cube_gid] = [0.027, 0.013, 0.014]
        half_h = 0.014
    else:  # small_cylinder
        model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_CYLINDER
        model.geom_size[cube_gid] = [0.014, 0.020, 0.0]
        half_h = 0.020

    model.geom_rgba[cube_gid] = rgba
    data.qpos[cube_qadr:cube_qadr + 3] = [ox, oy, FLOOR_Z + half_h]
    data.qpos[cube_qadr + 3:cube_qadr + 7] = _yaw_to_quat_wxyz(obj_yaw)
    mujoco.mj_forward(model, data)
    return half_h


def collect_expert_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    grasp_net: GraspPointNet,
    device: torch.device,
    task_text: str,
    rng: np.random.Generator,
    max_steps: int = 260,
    record_stride: int = 2,
) -> tuple[bool, list[dict]]:
    """Run PointNet + IK and capture (RGB, 9-D state, 9-D action, task) frames."""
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

    stage = "APPROACH"
    stage_steps = 0
    pred_world = None
    pred_yaw_rel = 0.0
    arm_target = ARM_HOME.copy()
    jaw_target = 0.85
    lifted = False
    hold_after_lift = 0
    frames: list[dict] = []

    n_sub = 10  # 20ms per control step (50 Hz)
    for step in range(max_steps):
        stage_steps += 1
        base_pos = data.xpos[base_bid].copy()
        base_yaw = _quat_to_yaw(data.xquat[base_bid])

        if stage == "APPROACH" and (step % 5 == 0 or pred_world is None):
            pts = extract_object_pointcloud(model, data, renderer, front_cam, base_bid, rng=rng)
            if pts is not None:
                p_base, g_yaw, _g_w = predict_grasp(grasp_net, pts, device)
                pred_world = base_to_world(p_base, base_pos, base_yaw)
                pred_yaw_rel = g_yaw

        vx, vy, wz = 0.0, 0.0, 0.0
        if stage == "APPROACH":
            arm_target = ARM_HOME.copy()
            jaw_target = 0.90
            if pred_world is not None:
                rel = _world_to_base(pred_world - base_pos, base_yaw)
                ex = rel[0] - 0.255
                ey = rel[1]
                vx = float(np.clip(1.6 * ex, -0.25, 0.25))
                vy = float(np.clip(1.6 * ey, -0.20, 0.20))
                if abs(ex) < 0.022 and abs(ey) < 0.022 and stage_steps >= 10:
                    pts = extract_object_pointcloud(model, data, renderer, front_cam, base_bid, rng=rng)
                    if pts is not None:
                        p_base, g_yaw, _g_w = predict_grasp(grasp_net, pts, device)
                        pred_world = base_to_world(p_base, base_pos, base_yaw)
                        pred_yaw_rel = g_yaw
                    stage = "PREGRASP"
                    stage_steps = 0
            elif stage_steps > 40:
                break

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

        # Record frame at 25 Hz (every `record_stride` control steps) BEFORE stepping physics
        if step % record_stride == 0:
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=front_cam)
            rgb = renderer.render().copy()  # (IMG_H, IMG_W, 3) uint8

            state = np.array([
                float(base_pos[0]), float(base_pos[1]), float(base_yaw),
                *[float(data.qpos[a]) for a in arm_qpos_adr],
                float(data.qpos[jaw_qadr]),
            ], dtype=np.float32)

            action = np.array([
                float(vx), float(vy), float(wz),
                *[float(x) for x in arm_target],
                float(jaw_target),
            ], dtype=np.float32)

            frames.append({
                "observation.images.camera1": rgb,
                "observation.state": state,
                "action": action,
                "task": task_text,
            })

        # Apply control and step MuJoCo
        data.ctrl[wheel_aids] = _omni_wheel_ctrl(vx, vy, wz)
        cur_arm = data.qpos[arm_qpos_adr]
        blended = cur_arm + np.clip(arm_target - cur_arm, -0.14, 0.14)
        data.ctrl[arm_aids] = np.clip(blended, arm_q_min, arm_q_max)
        data.ctrl[jaw_aid] = jaw_target

        for _ in range(n_sub):
            mujoco.mj_step(model, data)

        if stage == "LIFT":
            cube_z = float(data.xpos[cube_bid][2])
            half_h = float(
                model.geom_size[cube_gid][2]
                if model.geom_type[cube_gid] == mujoco.mjtGeom.mjGEOM_BOX
                else model.geom_size[cube_gid][1]
            )
            lift_cm = max(0.0, (cube_z - (FLOOR_Z + half_h)) * 100.0)
            if lift_cm >= 7.5 and is_pinched():
                lifted = True
                hold_after_lift += 1
                if hold_after_lift >= 12:
                    break

    return lifted, frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-record LeRobot dataset for SmolVLA SFT on LeKiwi")
    parser.add_argument("--episodes", type=int, default=60, help="Number of successful episodes to record")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--fps", type=int, default=25, help="Recording FPS (50 Hz / stride 2 = 25 Hz)")
    parser.add_argument("--repo-id", type=str, default="local/lekiwi_grasp_v1")
    parser.add_argument("--root", type=str, default=r"D:\lekiwi_vla\datasets\lekiwi_grasp_v1")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing dataset dir before recording")
    args = parser.parse_args()

    if not SL_CKPT.exists():
        raise FileNotFoundError(f"PointNet checkpoint not found: {SL_CKPT}")

    root_path = Path(args.root)
    if root_path.exists():
        if args.overwrite:
            shutil.rmtree(root_path)
        else:
            raise FileExistsError(f"Dataset dir already exists: {root_path} (pass --overwrite to replace)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(SL_CKPT, map_location=device, weights_only=False)
    grasp_net = GraspPointNet().to(device)
    grasp_net.load_state_dict(ckpt["model_state"])
    grasp_net.eval()

    features = {
        "observation.images.camera1": {
            "dtype": "image",
            "shape": (IMG_H, IMG_W, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (9,),
            "names": STATE_NAMES,
        },
        "action": {
            "dtype": "float32",
            "shape": (9,),
            "names": ACTION_NAMES,
        },
    }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=features,
        root=root_path,
        robot_type="lekiwi",
        use_videos=False,
    )

    model = load_lekiwi_pick_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)

    t0 = time.perf_counter()
    saved = 0
    attempts = 0
    total_frames = 0

    with mujoco.Renderer(model, height=IMG_H, width=IMG_W) as renderer:
        while saved < args.episodes and attempts < args.episodes * 2:
            shape_name, suite = SHAPES[saved % len(SHAPES)]
            color_name, rgba = COLORS[(saved // len(SHAPES)) % len(COLORS)]
            task_text = f"pick up the {color_name} {shape_name}"

            ox = float(rng.uniform(0.30, 0.48))
            oy = float(rng.uniform(-0.13, 0.13))
            yaw = float(rng.uniform(-math.pi, math.pi))

            configure_episode_object(model, data, suite, ox, oy, yaw, rgba)
            attempts += 1

            ok, frames = collect_expert_episode(
                model, data, renderer, grasp_net, device,
                task_text=task_text,
                rng=rng,
                record_stride=max(1, 50 // args.fps),
            )
            if not ok or len(frames) < 20:
                print(f"[Skip] attempt={attempts} ({task_text}) lifted={ok} frames={len(frames)}")
                continue

            for fr in frames:
                dataset.add_frame(fr)
            dataset.save_episode()
            saved += 1
            total_frames += len(frames)
            if saved % 10 == 0 or saved == 1 or saved == args.episodes:
                dt = time.perf_counter() - t0
                print(
                    f"[Record] {saved:3d}/{args.episodes} eps | attempts={attempts} | "
                    f"frames={total_frames} | last='{task_text}' ({len(frames)}f) | {dt:.1f}s",
                    flush=True,
                )

    dataset.finalize()
    dt = time.perf_counter() - t0
    print(f"[Done] Saved {saved} episodes ({total_frames} frames) to {root_path} in {dt:.1f}s")


if __name__ == "__main__":
    main()
