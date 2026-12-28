r"""Interactive 3D MuJoCo viewer & headless evaluator for fine-tuned SmolVLA on LeKiwi.

Uses a separate `spawn` subprocess for offscreen RGB rendering so Windows OpenGL
contexts never conflict with `mujoco.viewer.launch_passive`.

Usage (inside D:\lekiwi_vla\.venv):
    $env:HF_HOME = "D:\huggingface"
    D:\lekiwi_vla\.venv\Scripts\python.exe -m my_lekiwi_rl.play_smolvla
    D:\lekiwi_vla\.venv\Scripts\python.exe -m my_lekiwi_rl.play_smolvla --headless --episodes 12
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HOME", r"D:\huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import mujoco
import mujoco.viewer
import numpy as np
import torch

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from .env import ARM_JOINTS, FLOOR_Z, _quat_to_yaw, load_lekiwi_pick_model
from .grasp_ik import _omni_wheel_ctrl
from .grasp_pointnet import IMG_H, IMG_W
from .record_vla_dataset import COLORS, SHAPES, configure_episode_object


DEFAULT_CKPT = Path(r"D:\lekiwi_vla\outputs\smolvla_lekiwi_v2\checkpoints\last\pretrained_model")


def _apply_shape_only(model: mujoco.MjModel, cube_gid: int, suite: str, rgba: list[float]) -> None:
    if suite == "standard_cube":
        model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_BOX
        model.geom_size[cube_gid] = [0.014, 0.014, 0.014]
    elif suite == "rotated_bar":
        model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_BOX
        model.geom_size[cube_gid] = [0.027, 0.013, 0.014]
    else:
        model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_CYLINDER
        model.geom_size[cube_gid] = [0.014, 0.020, 0.0]
    model.geom_rgba[cube_gid] = rgba


def _rgb_worker(conn) -> None:
    """Isolated spawn worker for offscreen MuJoCo front-camera RGB rendering."""
    model = load_lekiwi_pick_model()
    data = mujoco.MjData(model)
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "yellow_cube_geom")
    front_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")

    with mujoco.Renderer(model, height=IMG_H, width=IMG_W) as renderer:
        conn.send("ready")
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            qpos, suite, rgba = payload
            _apply_shape_only(model, cube_gid, suite, rgba)
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=front_cam)
            rgb = renderer.render().copy()
            conn.send(rgb)
    conn.close()


def _parse_prompt_to_scene(prompt: str, rng: np.random.Generator) -> tuple[str, str, str, list[float]]:
    """Match color & shape keywords in a natural-language prompt, or sample randomly."""
    low = prompt.lower()
    color_map = {
        "yellow": ("yellow", COLORS[0][1]), "黄": ("yellow", COLORS[0][1]),
        "red": ("red", COLORS[1][1]), "红": ("red", COLORS[1][1]),
        "blue": ("blue", COLORS[2][1]), "蓝": ("blue", COLORS[2][1]),
        "white": ("white", COLORS[3][1]), "白": ("white", COLORS[3][1]),
    }
    shape_map = {
        "cube": ("cube", "standard_cube"), "方块": ("cube", "standard_cube"), "正方": ("cube", "standard_cube"),
        "bar": ("bar", "rotated_bar"), "长条": ("bar", "rotated_bar"), "长方": ("bar", "rotated_bar"),
        "cylinder": ("cylinder", "small_cylinder"), "圆柱": ("cylinder", "small_cylinder"), "杯": ("cylinder", "small_cylinder"),
    }
    c_name, rgba = COLORS[int(rng.integers(0, len(COLORS)))]
    for k, v in color_map.items():
        if k in low:
            c_name, rgba = v
            break
    s_name, suite = SHAPES[int(rng.integers(0, len(SHAPES)))]
    for k, v in shape_map.items():
        if k in low:
            s_name, suite = v
            break
    return c_name, s_name, suite, rgba


def load_smolvla(ckpt_dir: Path, device: str, n_action_steps: int = 10):
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"SmolVLA checkpoint not found: {ckpt_dir}")
    policy = SmolVLAPolicy.from_pretrained(str(ckpt_dir))
    # Shorten open-loop action chunk execution for closed-loop visual feedback (e.g. 10 steps = 0.4s @ 25Hz)
    if n_action_steps > 0:
        policy.config.n_action_steps = min(int(n_action_steps), int(policy.config.chunk_size))
    policy.to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(ckpt_dir),
    )
    return policy, preprocessor, postprocessor


def run_smolvla_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    policy: SmolVLAPolicy,
    preprocessor,
    postprocessor,
    suite: str,
    rgba: list[float],
    task_text: str,
    max_vla_steps: int = 120,
    rgb_conn=None,
    renderer: mujoco.Renderer | None = None,
    viewer=None,
    async_infer: bool = True,
) -> dict:
    """Execute one episode at 25 Hz (each VLA action drives 2 x 20ms = 40ms of physics).

    When `async_infer=True` and `rgb_conn is not None` (or `viewer is not None`),
    runs SmolVLA inference in a background worker thread with temporal-offset alignment
    (Real-Time Chunking style) so MuJoCo physics & viewer never stall waiting for GPU.
    """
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
    arm_q_min = np.array([model.jnt_range[i, 0] for i in arm_jids], dtype=np.float64)
    arm_q_max = np.array([model.jnt_range[i, 1] for i in arm_jids], dtype=np.float64)
    jaw_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "Jaw")
    jaw_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")])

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

    def read_state() -> np.ndarray:
        base_pos = data.xpos[base_bid]
        base_yaw = _quat_to_yaw(data.xquat[base_bid])
        return np.array([
            float(base_pos[0]), float(base_pos[1]), float(base_yaw),
            *[float(data.qpos[a]) for a in arm_qpos_adr],
            float(data.qpos[jaw_qadr]),
        ], dtype=np.float32)

    chunk_size = int(policy.config.chunk_size)
    replan_horizon = max(4, min(int(policy.config.n_action_steps), chunk_size))
    # Use async prefetch only when an isolated spawn rgb_conn is available (thread-safe!)
    use_async = bool(async_infer and rgb_conn is not None)
    # Keep a safety runway of >= 12 steps (~480ms) ahead of GPU inference (~250-350ms)
    prefetch_trigger = max(10, min(14, chunk_size - replan_horizon))
    buf_cap = min(chunk_size, replan_horizon + prefetch_trigger)

    def infer_chunk(qpos_snap: np.ndarray, state_snap: np.ndarray) -> list[np.ndarray]:
        if rgb_conn is not None:
            rgb_conn.send(("render", (qpos_snap, suite, rgba)))
            rgb = rgb_conn.recv()
        else:
            assert renderer is not None
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=front_cam)
            rgb = renderer.render().copy()

        obs = {
            "observation.images.camera1": torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(state_snap).float(),
            "task": task_text,
        }
        batch = preprocessor(obs)
        n_take = buf_cap if use_async else replan_horizon
        with torch.inference_mode():
            policy.config.n_action_steps = n_take
            policy.reset()
            out: list[np.ndarray] = []
            for _ in range(n_take):
                act_norm = policy.select_action(batch)
                act_np = postprocessor(act_norm).squeeze(0).cpu().numpy()
                out.append(act_np)
            return out

    policy.reset()
    pinched_ever = False
    lifted = False
    hold_after_lift = 0
    max_lift_cm = 0.0
    stalls = 0
    t0 = time.perf_counter()

    chunk_buf: deque[np.ndarray] = deque()
    executor = ThreadPoolExecutor(max_workers=1) if use_async else None
    pending_fut: Future | None = None
    pending_step = -1
    last_action: np.ndarray | None = None

    try:
        # Initial synchronous chunk at step 0 so episode starts immediately with fresh obs
        chunk_buf.extend(infer_chunk(data.qpos.copy(), read_state()))

        for step in range(max_vla_steps):
            if viewer is not None and not viewer.is_running():
                break

            # 1. Absorb completed async chunk with temporal-offset alignment + smooth 2-step blend
            if pending_fut is not None and pending_fut.done():
                new_chunk = pending_fut.result()
                elapsed = max(0, step - pending_step)
                skip_k = min(elapsed, max(0, len(new_chunk) - 4))
                aligned = new_chunk[skip_k:]
                if last_action is not None and len(aligned) >= 2:
                    aligned[0] = 0.35 * last_action + 0.65 * aligned[0]
                    aligned[1] = 0.15 * last_action + 0.85 * aligned[1]
                chunk_buf.clear()
                chunk_buf.extend(aligned)
                pending_fut = None

            # 2. Launch async background prefetch BEFORE buffer runs dry
            if use_async and executor is not None and pending_fut is None:
                if len(chunk_buf) <= prefetch_trigger:
                    pending_step = step
                    pending_fut = executor.submit(infer_chunk, data.qpos.copy(), read_state())

            # 3. Fallback if buffer ever emptied (sync mode or rare slow GPU spike)
            if not chunk_buf:
                stalls += 1
                if pending_fut is not None:
                    new_chunk = pending_fut.result()
                    elapsed = max(0, step - pending_step)
                    skip_k = min(elapsed, max(0, len(new_chunk) - 4))
                    chunk_buf.extend(new_chunk[skip_k:])
                    pending_fut = None
                else:
                    chunk_buf.extend(infer_chunk(data.qpos.copy(), read_state()))

            action = chunk_buf.popleft()
            last_action = action

            vx = float(np.clip(action[0], -0.25, 0.25))
            vy = float(np.clip(action[1], -0.20, 0.20))
            wz = float(np.clip(action[2], -0.60, 0.60))
            arm_target = np.clip(action[3:8], arm_q_min, arm_q_max)
            jaw_target = float(np.clip(action[8], 0.0, 1.0))

            # 2 x 20ms control ticks = 40ms (matching 25 Hz dataset FPS)
            for _ in range(2):
                t_tick = time.perf_counter()
                data.ctrl[wheel_aids] = _omni_wheel_ctrl(vx, vy, wz)
                cur_arm = data.qpos[arm_qpos_adr]
                blended = cur_arm + np.clip(arm_target - cur_arm, -0.14, 0.14)
                data.ctrl[arm_aids] = np.clip(blended, arm_q_min, arm_q_max)
                data.ctrl[jaw_aid] = jaw_target
                for _ in range(10):
                    mujoco.mj_step(model, data)
                if viewer is not None:
                    viewer.sync()
                    rem = 0.018 - (time.perf_counter() - t_tick)
                    if rem > 0:
                        time.sleep(rem)

            if is_pinched():
                pinched_ever = True
            cube_z = float(data.xpos[cube_bid][2])
            half_h = float(
                model.geom_size[cube_gid][2]
                if model.geom_type[cube_gid] == mujoco.mjtGeom.mjGEOM_BOX
                else model.geom_size[cube_gid][1]
            )
            lift_cm = max(0.0, (cube_z - (FLOOR_Z + half_h)) * 100.0)
            max_lift_cm = max(max_lift_cm, lift_cm)
            if lift_cm >= 7.0 and is_pinched():
                lifted = True
                hold_after_lift += 1
                if viewer is None or hold_after_lift >= 20:
                    break
    finally:
        if pending_fut is not None:
            try:
                pending_fut.result(timeout=5.0)
            except Exception:
                pass
        if executor is not None:
            executor.shutdown(wait=False)

    return {
        "pinched": bool(pinched_ever),
        "lifted": bool(lifted),
        "max_lift_cm": round(max_lift_cm, 2),
        "steps": step + 1,
        "stalls": int(stalls),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SmolVLA MuJoCo 3D live demo & headless evaluation")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--headless", action="store_true", help="Run automated headless evaluation")
    parser.add_argument("--episodes", type=int, default=12, help="Episodes in headless mode")
    parser.add_argument("--n-action-steps", type=int, default=10, help="Actions executed per replan (default 10 = 0.4s @ 25Hz)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"[SmolVLA] Loading checkpoint from {args.checkpoint} on {device} "
        f"(n_action_steps={args.n_action_steps}) ...",
        flush=True,
    )
    policy, preprocessor, postprocessor = load_smolvla(
        Path(args.checkpoint), device, n_action_steps=args.n_action_steps
    )
    print("[SmolVLA] Model ready!", flush=True)

    model = load_lekiwi_pick_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)

    if args.headless:
        ok_cnt = 0
        pinch_cnt = 0
        with mujoco.Renderer(model, height=IMG_H, width=IMG_W) as renderer:
            for ep in range(args.episodes):
                shape_name, suite = SHAPES[ep % len(SHAPES)]
                color_name, rgba = COLORS[(ep // len(SHAPES)) % len(COLORS)]
                task_text = f"pick up the {color_name} {shape_name}"
                ox = float(rng.uniform(0.30, 0.48))
                oy = float(rng.uniform(-0.13, 0.13))
                yaw = float(rng.uniform(-math.pi, math.pi))
                configure_episode_object(model, data, suite, ox, oy, yaw, rgba)
                res = run_smolvla_episode(
                    model, data, policy, preprocessor, postprocessor,
                    suite=suite, rgba=rgba, task_text=task_text,
                    renderer=renderer,
                )
                ok_cnt += int(res["lifted"])
                pinch_cnt += int(res["pinched"])
                print(
                    f"[Eval {ep + 1:2d}/{args.episodes}] '{task_text:28s}' | "
                    f"pinched={res['pinched']} | lifted={res['lifted']} | "
                    f"max_lift={res['max_lift_cm']:5.2f}cm | steps={res['steps']:3d} | {res['wall_s']:.1f}s",
                    flush=True,
                )
        print(
            f"\n[Summary] SmolVLA SFT: pinched={pinch_cnt}/{args.episodes} "
            f"({100 * pinch_cnt / args.episodes:.1f}%) | "
            f"lifted={ok_cnt}/{args.episodes} ({100 * ok_cnt / args.episodes:.1f}%)",
            flush=True,
        )
        return

    # Interactive 3D MuJoCo viewer with isolated spawn offscreen RGB worker
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    worker = ctx.Process(target=_rgb_worker, args=(child_conn,), daemon=True)
    worker.start()
    parent_conn.recv()  # wait for spawn worker startup logs before showing prompt

    try:
        print("=" * 68)
        print("LeKiwi SmolVLA 3D 实时交互演示")
        print("输入英文或中文指令（如: pick up the red bar / 抓起黄色方块），直接回车随机出题，输入 q 退出")
        print("=" * 68)
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.22, 0.0, 0.06]
            viewer.cam.distance = 1.05
            viewer.cam.elevation = -26.0
            viewer.cam.azimuth = 138.0

            ep = 0
            while viewer.is_running():
                try:
                    raw = input("\n自然语言指令 (回车随机 / q退出) > ").strip()
                except EOFError:
                    break
                if raw.lower() in {"q", "quit", "exit"}:
                    break

                ep += 1
                c_name, s_name, suite, rgba = _parse_prompt_to_scene(raw, rng)
                task_text = raw if (raw and raw.isascii()) else f"pick up the {c_name} {s_name}"
                ox = float(rng.uniform(0.32, 0.46))
                oy = float(rng.uniform(-0.11, 0.11))
                yaw = float(rng.uniform(-math.pi, math.pi))
                configure_episode_object(model, data, suite, ox, oy, yaw, rgba)
                viewer.sync()

                print(f"[Episode {ep}] prompt='{task_text}' | obj=({ox:.2f}, {oy:.2f}) | 执行中...", flush=True)
                res = run_smolvla_episode(
                    model, data, policy, preprocessor, postprocessor,
                    suite=suite, rgba=rgba, task_text=task_text,
                    rgb_conn=parent_conn, viewer=viewer,
                )
                print(
                    f"[Result] pinched={res['pinched']} | lifted={res['lifted']} | "
                    f"max_lift={res['max_lift_cm']:.2f}cm | steps={res['steps']} | "
                    f"stalls={res['stalls']} | {res['wall_s']:.1f}s",
                    flush=True,
                )
    finally:
        try:
            parent_conn.send(("close", None))
        except Exception:
            pass
        worker.join(timeout=3.0)


if __name__ == "__main__":
    main()
