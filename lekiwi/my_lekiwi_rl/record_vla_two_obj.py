r"""Auto-record a 2-object Language-Action Grounding dataset in MuJoCo for SmolVLA.

Places TWO distinctly colored cubes side-by-side (left & right) in front of LeKiwi
with ZERO visual target hints. The robot MUST read the language prompt `L` to decide:
  - "pick up the red cube"    -> grasp ONLY the red cube (left or right)
  - "pick up the blue cube"   -> grasp ONLY the blue cube (left or right)
  - "pick up the yellow cube" -> grasp ONLY the yellow cube (left or right)
  - "do nothing" / absent-color prompt -> stay still (negative grounding!)

Default output is strictly on D: (never C:):
    D:\lekiwi_vla\datasets\lekiwi_two_obj_v1
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset

from .env import ARM_HOME, ARM_JOINTS, FLOOR_Z, LEKIWI_ASSETS_DIR, _quat_to_yaw, _world_to_base
from .grasp_ik import _omni_wheel_ctrl, solve_arm_ik
from .grasp_pointnet import IMG_H, IMG_W
from .record_vla_dataset import ACTION_NAMES, STATE_NAMES


TWO_OBJ_COLORS = [
    ("red", [0.95, 0.12, 0.12, 1.0]),
    ("blue", [0.10, 0.35, 0.98, 1.0]),
]

ABSENT_COLOR_PROMPTS = [
    "do nothing",
    "stay still",
    "pick up the green cube",
    "pick up the purple cube",
]


def load_two_obj_model() -> mujoco.MjModel:
    prev_cwd = os.getcwd()
    try:
        os.chdir(LEKIWI_ASSETS_DIR)
        model = mujoco.MjModel.from_xml_path("lekiwi_two_obj_scene.xml")
    finally:
        os.chdir(prev_cwd)

    for wname in ("base_left_wheel", "base_right_wheel", "base_back_wheel"):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, wname)
        if aid >= 0:
            model.actuator_ctrlrange[aid] = [-6.0, 6.0]
    return model


def _yaw_to_quat_wxyz(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]


def configure_two_objects(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pos_a: tuple[float, float, float],
    rgba_a: list[float],
    pos_b: tuple[float, float, float],
    rgba_b: list[float],
) -> None:
    """Reset robot & place two cubes at (xa, ya, yaw_a) and (xb, yb, yaw_b)."""
    ga = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_a_geom")
    gb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_b_geom")
    ja = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "obj_a_free")
    jb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "obj_b_free")
    qa = int(model.jnt_qposadr[ja])
    qb = int(model.jnt_qposadr[jb])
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

    half_h = 0.016
    model.geom_rgba[ga] = rgba_a
    model.geom_rgba[gb] = rgba_b
    data.qpos[qa:qa + 3] = [pos_a[0], pos_a[1], FLOOR_Z + half_h]
    data.qpos[qa + 3:qa + 7] = _yaw_to_quat_wxyz(pos_a[2])
    data.qpos[qb:qb + 3] = [pos_b[0], pos_b[1], FLOOR_Z + half_h]
    data.qpos[qb + 3:qb + 7] = _yaw_to_quat_wxyz(pos_b[2])
    mujoco.mj_forward(model, data)


def collect_two_obj_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    target_name: str | None,
    task_text: str,
    record_stride: int = 2,
    max_steps: int = 240,
) -> tuple[bool, list[dict]]:
    """Run Jacobian IK expert targeting `target_name` ('obj_a', 'obj_b', or None=stay still)."""
    ik_data = mujoco.MjData(model)

    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")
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

    frames: list[dict] = []

    # Negative (stay-still) episode: robot holds home pose cleanly for 45 recorded frames
    if target_name is None:
        for step in range(90):
            if step % record_stride == 0:
                base_pos = data.xpos[base_bid]
                base_yaw = _quat_to_yaw(data.xquat[base_bid])
                renderer.disable_depth_rendering()
                renderer.update_scene(data, camera=front_cam)
                rgb = renderer.render().copy()
                state = np.array([
                    float(base_pos[0]), float(base_pos[1]), float(base_yaw),
                    *[float(data.qpos[a]) for a in arm_qpos_adr],
                    float(data.qpos[jaw_qadr]),
                ], dtype=np.float32)
                action = np.array([0.0, 0.0, 0.0, *[float(x) for x in ARM_HOME], 0.85], dtype=np.float32)
                frames.append({
                    "observation.images.camera1": rgb,
                    "observation.state": state,
                    "action": action,
                    "task": task_text,
                })
            data.ctrl[wheel_aids] = 0.0
            data.ctrl[arm_aids] = ARM_HOME
            data.ctrl[jaw_aid] = 0.85
            for _ in range(10):
                mujoco.mj_step(model, data)
        return True, frames

    target_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_name)
    target_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{target_name}_geom")

    def is_pinched_target() -> bool:
        hf, hm = False, False
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 == target_gid else (g1 if g2 == target_gid else -1)
            if other in fixed_pads:
                hf = True
            elif other in moving_pads:
                hm = True
        return hf and hm

    stage = "APPROACH"
    stage_steps = 0
    target_world = data.xpos[target_bid].copy()
    arm_target = ARM_HOME.copy()
    jaw_target = 0.85
    lifted = False
    hold_after_lift = 0

    for step in range(max_steps):
        stage_steps += 1
        base_pos = data.xpos[base_bid].copy()
        base_yaw = _quat_to_yaw(data.xquat[base_bid])
        if stage in ("APPROACH", "PREGRASP"):
            target_world = data.xpos[target_bid].copy()

        vx, vy, wz = 0.0, 0.0, 0.0
        if stage == "APPROACH":
            arm_target = ARM_HOME.copy()
            jaw_target = 0.90
            rel = _world_to_base(target_world - base_pos, base_yaw)
            ex = rel[0] - 0.255
            ey = rel[1]
            vx = float(np.clip(1.6 * ex, -0.25, 0.25))
            vy = float(np.clip(1.6 * ey, -0.20, 0.20))
            if abs(ex) < 0.020 and abs(ey) < 0.020 and stage_steps >= 10:
                stage = "PREGRASP"
                stage_steps = 0

        elif stage == "PREGRASP":
            pre_target = target_world + np.array([0.0, 0.0, 0.058])
            arm_target = solve_arm_ik(
                model, ik_data, data, pre_target,
                arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                pad1_gid, pad2_gid, wrist_roll_target=1.57,
            )
            jaw_target = 0.95
            cur_pinch = 0.5 * (data.geom_xpos[pad1_gid] + data.geom_xpos[pad2_gid])
            if float(np.linalg.norm(cur_pinch - pre_target)) < 0.022 or stage_steps >= 42:
                stage = "DESCEND"
                stage_steps = 0

        elif stage == "DESCEND":
            grasp_target = target_world + np.array([0.0, 0.0, 0.002])
            arm_target = solve_arm_ik(
                model, ik_data, data, grasp_target,
                arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                pad1_gid, pad2_gid, wrist_roll_target=1.57,
            )
            jaw_target = 0.95
            cur_pinch = 0.5 * (data.geom_xpos[pad1_gid] + data.geom_xpos[pad2_gid])
            if float(np.linalg.norm(cur_pinch - grasp_target)) < 0.016 or stage_steps >= 38:
                stage = "CLOSE"
                stage_steps = 0

        elif stage == "CLOSE":
            jaw_target = 0.02
            if stage_steps >= 26:
                stage = "LIFT"
                stage_steps = 0

        elif stage == "LIFT":
            lift_target = target_world + np.array([0.0, 0.0, 0.125])
            arm_target = solve_arm_ik(
                model, ik_data, data, lift_target,
                arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                pad1_gid, pad2_gid, wrist_roll_target=1.57,
            )
            jaw_target = 0.02

        if step % record_stride == 0:
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=front_cam)
            rgb = renderer.render().copy()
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

        data.ctrl[wheel_aids] = _omni_wheel_ctrl(vx, vy, wz)
        cur_arm = data.qpos[arm_qpos_adr]
        blended = cur_arm + np.clip(arm_target - cur_arm, -0.14, 0.14)
        data.ctrl[arm_aids] = np.clip(blended, arm_q_min, arm_q_max)
        data.ctrl[jaw_aid] = jaw_target
        for _ in range(10):
            mujoco.mj_step(model, data)

        if stage == "LIFT":
            lift_cm = max(0.0, (float(data.xpos[target_bid][2]) - (FLOOR_Z + 0.016)) * 100.0)
            if lift_cm >= 7.5 and is_pinched_target():
                lifted = True
                hold_after_lift += 1
                if hold_after_lift >= 12:
                    break

    return lifted, frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Record 2-object L-A grounding dataset for SmolVLA")
    parser.add_argument("--episodes", type=int, default=120, help="Total episodes (approx 85% grasp + 15% stay-still)")
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--repo-id", type=str, default="local/lekiwi_two_obj_v1")
    parser.add_argument("--root", type=str, default=r"D:\lekiwi_vla\datasets\lekiwi_two_obj_v1")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root_path = Path(args.root)
    if root_path.exists():
        if args.overwrite:
            shutil.rmtree(root_path)
        else:
            raise FileExistsError(f"Dataset dir already exists: {root_path} (pass --overwrite)")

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

    model = load_two_obj_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)

    t0 = time.perf_counter()
    saved = 0
    attempts = 0
    total_frames = 0
    n_neg = 0

    with mujoco.Renderer(model, height=IMG_H, width=IMG_W) as renderer:
        while saved < args.episodes and attempts < args.episodes * 2:
            # Sample 2 distinct colors
            idxs = rng.choice(len(TWO_OBJ_COLORS), size=2, replace=False)
            (ca_name, rgba_a), (cb_name, rgba_b) = TWO_OBJ_COLORS[idxs[0]], TWO_OBJ_COLORS[idxs[1]]

            # Place obj_a on left (+y), obj_b on right (-y) with clear separation >= 13cm
            xa = float(rng.uniform(0.34, 0.44))
            ya = float(rng.uniform(0.065, 0.115))
            xb = float(rng.uniform(0.34, 0.44))
            yb = float(rng.uniform(-0.115, -0.065))
            configure_two_objects(model, data, (xa, ya, 0.0), rgba_a, (xb, yb, 0.0), rgba_b)
            attempts += 1

            # Every 7th episode (~14%): negative / stay-still grounding sample
            if saved % 7 == 6:
                target_name = None
                task_text = ABSENT_COLOR_PROMPTS[n_neg % len(ABSENT_COLOR_PROMPTS)]
            else:
                pick_left = (saved % 2 == 0)
                target_name = "obj_a" if pick_left else "obj_b"
                t_color = ca_name if pick_left else cb_name
                task_text = f"pick up the {t_color} cube"

            ok, frames = collect_two_obj_episode(
                model, data, renderer, target_name, task_text,
                record_stride=max(1, 50 // args.fps),
            )
            if not ok or len(frames) < 20:
                print(f"[Skip] attempt={attempts} ({task_text}) ok={ok} frames={len(frames)}")
                continue

            for fr in frames:
                dataset.add_frame(fr)
            dataset.save_episode()
            saved += 1
            if target_name is None:
                n_neg += 1
            total_frames += len(frames)
            if saved % 20 == 0 or saved == 1 or saved == args.episodes:
                dt = time.perf_counter() - t0
                print(
                    f"[TwoObj] {saved:3d}/{args.episodes} eps (neg={n_neg}) | "
                    f"frames={total_frames} | last='{task_text}' ({ca_name}/{cb_name}) | {dt:.1f}s",
                    flush=True,
                )

    dataset.finalize()
    dt = time.perf_counter() - t0
    print(f"[Done] Saved {saved} two-object episodes ({total_frames} frames, neg={n_neg}) to {root_path} in {dt:.1f}s")


if __name__ == "__main__":
    main()
