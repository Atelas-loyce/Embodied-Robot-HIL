r"""Async-streaming 3D MuJoCo demo & L-A Grounding evaluator for 2-object SmolVLA.

Places TWO distinctly colored cubes side-by-side in front of LeKiwi (NO visual hints)
and runs fine-tuned SmolVLA with background-thread async prefetch (zero viewer stutter).

Tests TRUE Language-Action Grounding:
  - Target selection  : "pick up the red cube" vs "pick up the blue cube" on the SAME scene
  - Negative rejection: "do nothing" / "stay still" / absent-color prompt -> stays still!

Usage (inside D:\lekiwi_vla\.venv):
    $env:HF_HOME = "D:\huggingface"
    D:\lekiwi_vla\.venv\Scripts\python.exe -m my_lekiwi_rl.play_smolvla_two_obj
    D:\lekiwi_vla\.venv\Scripts\python.exe -m my_lekiwi_rl.play_smolvla_two_obj --headless --episodes 12
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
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

from .env import ARM_JOINTS, FLOOR_Z, _quat_to_yaw
from .grasp_ik import _omni_wheel_ctrl
from .grasp_pointnet import IMG_H, IMG_W
from .play_smolvla import load_smolvla
from .record_vla_two_obj import (
    ABSENT_COLOR_PROMPTS,
    TWO_OBJ_COLORS,
    configure_two_objects,
    load_two_obj_model,
)


DEFAULT_TWO_OBJ_CKPT = Path(r"D:\lekiwi_vla\outputs\smolvla_two_obj_v2\checkpoints\last\pretrained_model")


def _two_obj_rgb_worker(conn) -> None:
    """Isolated spawn worker for offscreen MuJoCo RGB rendering of 2-object scene."""
    model = load_two_obj_model()
    data = mujoco.MjData(model)
    ga = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_a_geom")
    gb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_b_geom")
    front_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")

    with mujoco.Renderer(model, height=IMG_H, width=IMG_W) as renderer:
        conn.send("ready")
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            qpos, rgba_a, rgba_b = payload
            model.geom_rgba[ga] = rgba_a
            model.geom_rgba[gb] = rgba_b
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=front_cam)
            conn.send(renderer.render().copy())
    conn.close()


def _translate_user_prompt(raw: str) -> str:
    """Pass English prompts verbatim; map simple Chinese commands honestly without hiding unknown text."""
    s = raw.strip()
    if not s:
        return ""
    if s.isascii():
        return s
    if any(k in s for k in ("不动", "别动", "停", "什么都不", "待着")):
        return "do nothing"
    for cn, en in (("红", "red"), ("蓝", "blue"), ("黄", "yellow"), ("绿", "green"), ("紫", "purple")):
        if cn in s and any(v in s for v in ("抓", "夹", "拿", "捡", "举")):
            return f"pick up the {en} cube"
    # Unknown non-action Chinese text (e.g. "你是谁"): pass directly as "who are you" / raw text
    # instead of secretly rewriting it to a valid cube prompt!
    return "who are you" if "谁" in s else s


def run_two_obj_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    policy,
    preprocessor,
    postprocessor,
    rgba_a: list[float],
    rgba_b: list[float],
    task_text: str,
    max_vla_steps: int = 110,
    rgb_conn=None,
    renderer: mujoco.Renderer | None = None,
    viewer=None,
    async_infer: bool = True,
) -> dict:
    """Run one 2-object episode with optional background-thread async prefetch."""
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")
    ba = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj_a")
    bb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj_b")
    ga = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_a_geom")
    gb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obj_b_geom")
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

    def is_pinched_geom(gid: int) -> bool:
        hf, hm = False, False
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 == gid else (g1 if g2 == gid else -1)
            if other in fixed_pads:
                hf = True
            elif other in moving_pads:
                hm = True
        return hf and hm

    def read_state() -> np.ndarray:
        bp = data.xpos[base_bid]
        by = _quat_to_yaw(data.xquat[base_bid])
        return np.array([
            float(bp[0]), float(bp[1]), float(by),
            *[float(data.qpos[a]) for a in arm_qpos_adr],
            float(data.qpos[jaw_qadr]),
        ], dtype=np.float32)

    chunk_size = int(policy.config.chunk_size)
    replan_horizon = max(4, min(int(policy.config.n_action_steps), chunk_size))
    use_async = bool(async_infer and rgb_conn is not None)
    # 18-step (~0.72s) runway ahead of GPU inference so 3D viewer never stalls
    prefetch_trigger = max(16, min(20, chunk_size - replan_horizon))
    buf_cap = min(chunk_size, replan_horizon + prefetch_trigger)

    def infer_chunk(qpos_snap: np.ndarray, state_snap: np.ndarray) -> list[np.ndarray]:
        if rgb_conn is not None:
            rgb_conn.send(("render", (qpos_snap, rgba_a, rgba_b)))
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
                out.append(postprocessor(act_norm).squeeze(0).cpu().numpy())
            return out

    start_base = data.xpos[base_bid][:2].copy()
    max_base_move_cm = 0.0
    max_lift_a = 0.0
    max_lift_b = 0.0
    lifted_obj: str | None = None
    hold_after_lift = 0
    stalls = 0
    t0 = time.perf_counter()

    chunk_buf: deque[np.ndarray] = deque()
    executor = ThreadPoolExecutor(max_workers=1) if use_async else None
    pending_fut: Future | None = None
    pending_step = -1
    last_action: np.ndarray | None = None

    try:
        chunk_buf.extend(infer_chunk(data.qpos.copy(), read_state()))

        for step in range(max_vla_steps):
            if viewer is not None and not viewer.is_running():
                break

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

            if use_async and executor is not None and pending_fut is None:
                if len(chunk_buf) <= prefetch_trigger:
                    pending_step = step
                    pending_fut = executor.submit(infer_chunk, data.qpos.copy(), read_state())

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

            move_cm = float(np.linalg.norm(data.xpos[base_bid][:2] - start_base) * 100.0)
            max_base_move_cm = max(max_base_move_cm, move_cm)

            la = max(0.0, (float(data.xpos[ba][2]) - (FLOOR_Z + 0.016)) * 100.0)
            lb = max(0.0, (float(data.xpos[bb][2]) - (FLOOR_Z + 0.016)) * 100.0)
            max_lift_a = max(max_lift_a, la)
            max_lift_b = max(max_lift_b, lb)

            if la >= 7.0 and is_pinched_geom(ga):
                lifted_obj = "obj_a"
                hold_after_lift += 1
                if viewer is None or hold_after_lift >= 20:
                    break
            elif lb >= 7.0 and is_pinched_geom(gb):
                lifted_obj = "obj_b"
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
        "lifted_obj": lifted_obj,
        "max_lift_a_cm": round(max_lift_a, 2),
        "max_lift_b_cm": round(max_lift_b, 2),
        "max_base_move_cm": round(max_base_move_cm, 2),
        "steps": step + 1,
        "stalls": int(stalls),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="2-object L-A Grounding SmolVLA 3D demo & evaluator")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_TWO_OBJ_CKPT))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--episodes", type=int, default=12, help="Total eval episodes (9 grasp + 3 stay-still)")
    parser.add_argument("--n-action-steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2029)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[TwoObj-SmolVLA] Loading {args.checkpoint} on {device} ...", flush=True)
    policy, preprocessor, postprocessor = load_smolvla(
        Path(args.checkpoint), device, n_action_steps=args.n_action_steps
    )
    print("[TwoObj-SmolVLA] Ready!", flush=True)

    model = load_two_obj_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)

    if args.headless:
        n_pos = 0
        pos_correct = 0
        pos_wrong = 0
        n_neg = 0
        neg_still = 0

        with mujoco.Renderer(model, height=IMG_H, width=IMG_W) as renderer:
            for ep in range(args.episodes):
                idxs = rng.choice(len(TWO_OBJ_COLORS), size=2, replace=False)
                (ca, rgba_a), (cb, rgba_b) = TWO_OBJ_COLORS[idxs[0]], TWO_OBJ_COLORS[idxs[1]]
                xa = float(rng.uniform(0.35, 0.43))
                ya = float(rng.uniform(0.07, 0.11))
                xb = float(rng.uniform(0.35, 0.43))
                yb = float(rng.uniform(-0.11, -0.07))
                configure_two_objects(model, data, (xa, ya, 0.0), rgba_a, (xb, yb, 0.0), rgba_b)

                if ep % 4 == 3:
                    expected = None
                    prompt = ABSENT_COLOR_PROMPTS[n_neg % len(ABSENT_COLOR_PROMPTS)]
                    n_neg += 1
                    res = run_two_obj_episode(
                        model, data, policy, preprocessor, postprocessor,
                        rgba_a, rgba_b, prompt, max_vla_steps=60,
                        renderer=renderer, async_infer=False,
                    )
                    stayed = (res["lifted_obj"] is None and res["max_base_move_cm"] < 4.0)
                    neg_still += int(stayed)
                    tag = "STILL_OK" if stayed else f"MOVED({res['max_base_move_cm']}cm,lifted={res['lifted_obj']})"
                else:
                    pick_left = (n_pos % 2 == 0)
                    expected = "obj_a" if pick_left else "obj_b"
                    prompt = f"pick up the {ca if pick_left else cb} cube"
                    n_pos += 1
                    res = run_two_obj_episode(
                        model, data, policy, preprocessor, postprocessor,
                        rgba_a, rgba_b, prompt, max_vla_steps=110,
                        renderer=renderer, async_infer=False,
                    )
                    if res["lifted_obj"] == expected:
                        pos_correct += 1
                        tag = "CORRECT"
                    elif res["lifted_obj"] is not None:
                        pos_wrong += 1
                        tag = "WRONG_OBJ"
                    else:
                        tag = "MISSED"

                print(
                    f"[Eval {ep + 1:2d}/{args.episodes}] L={ca:6s} R={cb:6s} | '{prompt:24s}' | "
                    f"{tag:10s} | liftA={res['max_lift_a_cm']:5.1f}cm liftB={res['max_lift_b_cm']:5.1f}cm | "
                    f"move={res['max_base_move_cm']:4.1f}cm | {res['wall_s']:.1f}s",
                    flush=True,
                )

        print(
            f"\n[L-A Grounding Summary]\n"
            f"  2-Object Selective Grasp : {pos_correct}/{n_pos} ({100 * pos_correct / max(1, n_pos):.1f}%) correct, "
            f"{pos_wrong}/{n_pos} wrong-object\n"
            f"  Negative Stay-Still      : {neg_still}/{n_neg} ({100 * neg_still / max(1, n_neg):.1f}%) stayed still",
            flush=True,
        )
        return

    # Interactive 3D viewer with isolated spawn RGB worker + async prefetch
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    worker = ctx.Process(target=_two_obj_rgb_worker, args=(child_conn,), daemon=True)
    worker.start()
    parent_conn.recv()

    try:
        print("=" * 72)
        print("LeKiwi 双物体同屏 L-A 语言对齐 SmolVLA 3D 异步流式演示")
        print("同一场景放两个不同颜色方块，输入指令测试它是否真正听懂 L：")
        print("  - '抓红色方块' / 'pick up the blue cube' -> 只抓对应颜色")
        print("  - '不要动' / 'do nothing' / 'pick up the green cube' -> 原地不动")
        print("  - 直接回车切换新双物体场景，输入 q 退出")
        print("=" * 72)
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.22, 0.0, 0.06]
            viewer.cam.distance = 1.05
            viewer.cam.elevation = -26.0
            viewer.cam.azimuth = 138.0

            def spawn_new_pair():
                idxs = rng.choice(len(TWO_OBJ_COLORS), size=2, replace=False)
                (ca, ra), (cb, rb) = TWO_OBJ_COLORS[idxs[0]], TWO_OBJ_COLORS[idxs[1]]
                xa, ya = float(rng.uniform(0.35, 0.43)), float(rng.uniform(0.07, 0.11))
                xb, yb = float(rng.uniform(0.35, 0.43)), float(rng.uniform(-0.11, -0.07))
                return ca, ra, (xa, ya, 0.0), cb, rb, (xb, yb, 0.0)

            ca, ra, pa, cb, rb, pb = spawn_new_pair()
            configure_two_objects(model, data, pa, ra, pb, rb)
            viewer.sync()

            while viewer.is_running():
                print(f"\n当前场上双物体: 左(obj_a) = {ca} cube | 右(obj_b) = {cb} cube")
                try:
                    raw = input("输入指令 (回车换新场景 / q退出) > ").strip()
                except EOFError:
                    break
                if raw.lower() in {"q", "quit", "exit"}:
                    break
                if not raw:
                    ca, ra, pa, cb, rb, pb = spawn_new_pair()
                    configure_two_objects(model, data, pa, ra, pb, rb)
                    viewer.sync()
                    continue

                prompt = _translate_user_prompt(raw)
                # Reset to the SAME pair so user can test "pick red" then "pick blue" on the exact same scene!
                configure_two_objects(model, data, pa, ra, pb, rb)
                viewer.sync()
                print(f"[Run] prompt='{prompt}' (L={ca}, R={cb}) | 异步流式执行中...", flush=True)
                res = run_two_obj_episode(
                    model, data, policy, preprocessor, postprocessor,
                    ra, rb, prompt,
                    rgb_conn=parent_conn, viewer=viewer, async_infer=True,
                )
                lifted_label = ca if res["lifted_obj"] == "obj_a" else (cb if res["lifted_obj"] == "obj_b" else "None")
                print(
                    f"[Result] lifted={lifted_label} | liftL={res['max_lift_a_cm']}cm "
                    f"liftR={res['max_lift_b_cm']}cm | base_move={res['max_base_move_cm']}cm | "
                    f"stalls={res['stalls']} | {res['wall_s']}s",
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
