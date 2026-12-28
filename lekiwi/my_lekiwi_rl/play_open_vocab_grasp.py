r"""Zero-Shot Open-Vocabulary Indoor 3D Grasping & Recycling Demo for LeKiwi.

Combines:
  1. Realistic indoor MuJoCo living-room scene (`lekiwi_indoor_scene.xml`) with
     everyday composite 3D objects: water bottle, orange, red apple, red soda can.
  2. Zero-shot `IDEA-Research/grounding-dino-tiny` (cached on D:\huggingface)
     for open-vocabulary 2D object grounding from Chinese or English commands.
  3. Exact in-box RGB-D depth back-projection -> sub-millimeter 3D grasp center.
  4. Smooth Damped-Least-Squares Jacobian IK grasping + optional carry & drop to
     the green recycling mat.

Windows-safe: uses an isolated `spawn` subprocess for offscreen RGB-D rendering
so OpenGL contexts never conflict with `mujoco.viewer.launch_passive`.

Usage (inside D:\lekiwi_vla\.venv):
    .\run_open_vocab_demo.ps1
    .\run_open_vocab_demo.ps1 -Headless
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HOME", r"D:\huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from .env import ARM_HOME, ARM_JOINTS, FLOOR_Z, LEKIWI_ASSETS_DIR, _quat_to_yaw, _world_to_base
from .grasp_ik import _omni_wheel_ctrl, solve_arm_ik
from .open_vocab_detector import OpenVocabDetector, localize_box_in_3d, parse_target_query


CAM_H, CAM_W = 480, 640
RECYCLE_XY = np.array([-0.35, -0.55], dtype=np.float64)

INDOOR_OBJECTS = [
    ("water_bottle", "water bottle", 0.030),
    ("orange", "orange", 0.017),
    ("apple", "red apple", 0.017),
    ("soda_can", "red soda can", 0.028),
]


def load_indoor_model() -> mujoco.MjModel:
    prev_cwd = os.getcwd()
    try:
        os.chdir(LEKIWI_ASSETS_DIR)
        model = mujoco.MjModel.from_xml_path("lekiwi_indoor_scene.xml")
    finally:
        os.chdir(prev_cwd)

    for wname in ("base_left_wheel", "base_right_wheel", "base_back_wheel"):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, wname)
        if aid >= 0:
            model.actuator_ctrlrange[aid] = [-6.0, 6.0]
    return model


def reset_indoor_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rng: np.random.Generator | None = None,
) -> None:
    """Reset robot to home pose and arrange the 4 everyday objects in front of it."""
    mujoco.mj_resetData(model, data)
    arm_qadr = np.array([
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
        for n in ARM_JOINTS
    ], dtype=np.int32)
    jaw_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")])

    data.qpos[0:3] = [0.0, 0.0, -0.065]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[arm_qadr] = ARM_HOME
    data.qpos[jaw_qadr] = 0.85
    data.ctrl[:] = 0.0

    # 4 well-separated slots on the living room rug (clear view from front camera)
    slots = [
        (0.45,  0.15),
        (0.43,  0.04),
        (0.43, -0.07),
        (0.46, -0.17),
    ]
    order = list(range(len(INDOOR_OBJECTS)))
    if rng is not None:
        rng.shuffle(order)

    for slot_idx, obj_idx in enumerate(order):
        body_name, _q, half_h = INDOOR_OBJECTS[obj_idx]
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{body_name}_free")
        qadr = int(model.jnt_qposadr[jid])
        sx, sy = slots[slot_idx]
        if rng is not None:
            sx += float(rng.uniform(-0.025, 0.035))
            sy += float(rng.uniform(-0.015, 0.015))
        data.qpos[qadr:qadr + 3] = [sx, sy, FLOOR_Z + half_h]
        data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]

    mujoco.mj_forward(model, data)


def _rgbd_worker(conn) -> None:
    """Isolated spawn worker for offscreen MuJoCo RGB + Depth rendering."""
    model = load_indoor_model()
    data = mujoco.MjData(model)
    front_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    wrist_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
    with mujoco.Renderer(model, height=CAM_H, width=CAM_W) as renderer:
        conn.send("ready")
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            data.qpos[:] = payload
            mujoco.mj_forward(model, data)
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=front_cam)
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=front_cam)
            depth = renderer.render().copy()
            if cmd == "render_dual" and wrist_cam >= 0:
                renderer.disable_depth_rendering()
                renderer.update_scene(data, camera=wrist_cam)
                w_rgb = renderer.render().copy()
                renderer.enable_depth_rendering()
                renderer.update_scene(data, camera=wrist_cam)
                w_depth = renderer.render().copy()
                conn.send((rgb, depth, w_rgb, w_depth))
            else:
                conn.send((rgb, depth))
    conn.close()


def _save_detection_preview(rgb: np.ndarray, det: dict, query: str, center_world: np.ndarray) -> None:
    out_path = Path(r"D:\lekiwi_vla\outputs\last_open_vocab_det.jpg")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = [int(round(v)) for v in det["box_xyxy"]]
    cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 230, 80), 2)
    label = f"{query} {det['score']:.2f} ({center_world[0]:.2f},{center_world[1]:.2f}m)"
    cv2.putText(bgr, label, (max(4, x1), max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 230, 80), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), bgr)


def execute_open_vocab_grasp(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    detector: OpenVocabDetector,
    query: str,
    deliver_to_zone: bool = False,
    rgbd_conn=None,
    renderer: mujoco.Renderer | None = None,
    viewer=None,
    box_threshold: float = 0.28,
) -> dict:
    """Detect `query` zero-shot with GroundingDINO, localize in 3D via RGB-D, and grasp via Jacobian IK."""
    t0 = time.perf_counter()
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

    pad1_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_2")
    pad2_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad_2")
    fixed_pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"fixed_jaw_pad_{k}") for k in (1, 2, 3, 4)}
    moving_pads = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"moving_jaw_pad_{k}") for k in (1, 2, 3, 4)}

    obj_gids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_geom")
        for name, _, _ in INDOOR_OBJECTS
    }
    obj_bids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name, _, _ in INDOOR_OBJECTS
    }
    obj_half_h = {name: hh for name, _, hh in INDOOR_OBJECTS}

    def capture_rgbd() -> tuple[np.ndarray, np.ndarray]:
        if rgbd_conn is not None:
            rgbd_conn.send(("render", data.qpos.copy()))
            return rgbd_conn.recv()
        assert renderer is not None
        renderer.disable_depth_rendering()
        renderer.update_scene(data, camera=front_cam)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=front_cam)
        depth = renderer.render().copy()
        return rgb, depth

    def pinched_object() -> str | None:
        for name, gid in obj_gids.items():
            hf, hm = False, False
            for i in range(data.ncon):
                c = data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                other = g2 if g1 == gid else (g1 if g2 == gid else -1)
                if other in fixed_pads:
                    hf = True
                elif other in moving_pads:
                    hm = True
            if hf and hm:
                return name
        return None

    # 1. Zero-shot GroundingDINO detection on live front RGB-D
    rgb, depth = capture_rgbd()
    dets = detector.detect(rgb, query, box_threshold=box_threshold, text_threshold=0.22)
    if not dets:
        return {
            "detected": False,
            "score": 0.0,
            "lifted_object": None,
            "delivered": False,
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    best = dets[0]
    loc = localize_box_in_3d(model, data, depth, front_cam, best["box_xyxy"], floor_z=FLOOR_Z)
    if loc is None:
        return {
            "detected": False,
            "score": round(best["score"], 3),
            "lifted_object": None,
            "delivered": False,
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    pred_world = loc["center_world"].copy()
    _save_detection_preview(rgb, best, query, pred_world)

    stage = "APPROACH"
    stage_steps = 0
    arm_target = ARM_HOME.copy()
    jaw_target = 0.92
    lifted_obj: str | None = None
    delivered = False
    max_steps = 460 if deliver_to_zone else 260

    for step in range(max_steps):
        if viewer is not None and not viewer.is_running():
            break
        stage_steps += 1
        base_pos = data.xpos[base_bid].copy()
        base_yaw = _quat_to_yaw(data.xquat[base_bid])
        vx, vy, wz = 0.0, 0.0, 0.0

        if stage == "APPROACH":
            arm_target = ARM_HOME.copy()
            jaw_target = 0.95
            rel = _world_to_base(pred_world - base_pos, base_yaw)
            ex = rel[0] - 0.255
            ey = rel[1]
            vx = float(np.clip(1.6 * ex, -0.25, 0.25))
            vy = float(np.clip(1.6 * ey, -0.20, 0.20))
            if abs(ex) < 0.018 and abs(ey) < 0.018 and stage_steps >= 10:
                # Re-detect close-up right before descending for millimeter accuracy!
                rgb2, depth2 = capture_rgbd()
                dets2 = detector.detect(rgb2, query, box_threshold=max(0.22, box_threshold - 0.04), text_threshold=0.18)
                if dets2:
                    loc2 = localize_box_in_3d(model, data, depth2, front_cam, dets2[0]["box_xyxy"], floor_z=FLOOR_Z)
                    if loc2 is not None and float(np.linalg.norm(loc2["center_world"][:2] - pred_world[:2])) < 0.08:
                        pred_world = loc2["center_world"].copy()
                        _save_detection_preview(rgb2, dets2[0], query, pred_world)
                stage = "PREGRASP"
                stage_steps = 0

        elif stage == "PREGRASP":
            pre_target = pred_world + np.array([0.0, 0.0, 0.075])
            arm_target = solve_arm_ik(
                model, ik_data, data, pre_target,
                arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                pad1_gid, pad2_gid, wrist_roll_target=1.57,
            )
            jaw_target = 0.98
            cur_pinch = 0.5 * (data.geom_xpos[pad1_gid] + data.geom_xpos[pad2_gid])
            if float(np.linalg.norm(cur_pinch - pre_target)) < 0.022 or stage_steps >= 45:
                stage = "DESCEND"
                stage_steps = 0

        elif stage == "DESCEND":
            grasp_target = pred_world.copy()
            arm_target = solve_arm_ik(
                model, ik_data, data, grasp_target,
                arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                pad1_gid, pad2_gid, wrist_roll_target=1.57,
            )
            jaw_target = 0.98
            cur_pinch = 0.5 * (data.geom_xpos[pad1_gid] + data.geom_xpos[pad2_gid])
            if float(np.linalg.norm(cur_pinch - grasp_target)) < 0.016 or stage_steps >= 40:
                stage = "CLOSE"
                stage_steps = 0

        elif stage == "CLOSE":
            jaw_target = 0.02
            if stage_steps >= 28:
                stage = "LIFT"
                stage_steps = 0

        elif stage == "LIFT":
            lift_target = pred_world + np.array([0.0, 0.0, 0.135])
            arm_target = solve_arm_ik(
                model, ik_data, data, lift_target,
                arm_qpos_adr, arm_dof_adr, arm_q_min, arm_q_max,
                pad1_gid, pad2_gid, wrist_roll_target=1.57,
            )
            jaw_target = 0.02
            p_obj = pinched_object()
            if p_obj is not None:
                z = float(data.xpos[obj_bids[p_obj]][2])
                if (z - (FLOOR_Z + obj_half_h[p_obj])) * 100.0 >= 6.5:
                    lifted_obj = p_obj
            if stage_steps >= 40:
                if deliver_to_zone and lifted_obj is not None:
                    stage = "CARRY"
                    stage_steps = 0
                else:
                    break

        elif stage == "CARRY":
            # Smooth omni-wheel carry to green recycling mat (-0.35, -0.55)
            arm_target = ARM_HOME.copy()
            jaw_target = 0.02
            rel_zone = _world_to_base(
                np.array([RECYCLE_XY[0] - base_pos[0], RECYCLE_XY[1] - base_pos[1], 0.0]),
                base_yaw,
            )
            ex = rel_zone[0] - 0.24
            ey = rel_zone[1]
            vx = float(np.clip(1.4 * ex, -0.26, 0.26))
            vy = float(np.clip(1.4 * ey, -0.24, 0.24))
            if math.hypot(ex, ey) < 0.04 or stage_steps >= 150:
                stage = "DROP"
                stage_steps = 0

        elif stage == "DROP":
            jaw_target = 0.95
            if stage_steps >= 25:
                if lifted_obj is not None:
                    ox, oy = float(data.xpos[obj_bids[lifted_obj]][0]), float(data.xpos[obj_bids[lifted_obj]][1])
                    if math.hypot(ox - RECYCLE_XY[0], oy - RECYCLE_XY[1]) < 0.28:
                        delivered = True
                break

        # Step MuJoCo 50 Hz (10 x 2ms)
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
            rem = 0.014 - (time.perf_counter() - t_tick)
            if rem > 0:
                time.sleep(rem)

    return {
        "detected": True,
        "score": round(best["score"], 3),
        "pred_world": [round(float(v), 3) for v in pred_world],
        "lifted_object": lifted_obj,
        "delivered": bool(delivered),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot Open-Vocab Indoor 3D Grasping Demo")
    parser.add_argument("--headless", action="store_true", help="Run 15-trial automated benchmark")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    print("[OpenVocab] Loading zero-shot GroundingDINO-tiny (D:\\huggingface) ...", flush=True)
    detector = OpenVocabDetector()
    print(f"[OpenVocab] Ready on {detector.device}!", flush=True)

    model = load_indoor_model()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(args.seed)

    if args.headless:
        pos_ok = 0
        pos_total = 0
        neg_ok = 0
        neg_total = 0
        with mujoco.Renderer(model, height=CAM_H, width=CAM_W) as renderer:
            # 3 random layouts x 4 everyday objects = 12 positive trials
            for trial in range(3):
                for expected_body, query, _hh in INDOOR_OBJECTS:
                    reset_indoor_scene(model, data, rng=rng)
                    res = execute_open_vocab_grasp(
                        model, data, detector, query,
                        deliver_to_zone=False, renderer=renderer,
                    )
                    pos_total += 1
                    ok = (res["lifted_object"] == expected_body)
                    pos_ok += int(ok)
                    print(
                        f"[Pos {pos_total:2d}/12] '{query:14s}' | det={res['detected']}({res['score']:.2f}) | "
                        f"lifted={str(res['lifted_object']):12s} | {'PASS' if ok else 'FAIL'} | {res['wall_s']:.1f}s",
                        flush=True,
                    )
            # 3 negative trials (objects not in scene)
            for neg_q in ("banana", "coffee mug", "laptop"):
                reset_indoor_scene(model, data, rng=rng)
                res = execute_open_vocab_grasp(
                    model, data, detector, neg_q,
                    deliver_to_zone=False, renderer=renderer,
                )
                neg_total += 1
                ok = (not res["detected"] and res["lifted_object"] is None)
                neg_ok += int(ok)
                print(
                    f"[Neg {neg_total:2d}/ 3] '{neg_q:14s}' | det={res['detected']}({res['score']:.2f}) | "
                    f"lifted={str(res['lifted_object']):12s} | {'PASS' if ok else 'FAIL'} | {res['wall_s']:.1f}s",
                    flush=True,
                )

        print(
            f"\n[Zero-Shot Open-Vocab Benchmark]\n"
            f"  Everyday Object Selective Grasp : {pos_ok}/{pos_total} ({100 * pos_ok / pos_total:.1f}%)\n"
            f"  Absent-Object Rejection         : {neg_ok}/{neg_total} ({100 * neg_ok / neg_total:.1f}%)",
            flush=True,
        )
        return

    # Interactive 3D viewer with isolated spawn RGB-D worker
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    worker = ctx.Process(target=_rgbd_worker, args=(child_conn,), daemon=True)
    worker.start()
    parent_conn.recv()

    try:
        reset_indoor_scene(model, data, rng=None)
        print("=" * 74)
        print("LeKiwi 逼真室内家居 — 零微调开放词汇 3D 抓取与回收演示 (GroundingDINO + RGB-D + IK)")
        print("当前地毯上放着：矿泉水瓶(water bottle) / 橘子(orange) / 红苹果(red apple) / 易拉罐(red soda can)")
        print("直接输入中文或英文指令，例如：")
        print("  - '把矿泉水瓶捡起来放到回收区' / '抓起橘子' / 'pick up the red apple'")
        print("  - '抓起香蕉' / '你是谁'  -> 测试零样本拒绝乱抓")
        print("  - 输入 r 重置全部物体位置，输入 q 退出")
        print("=" * 74)
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.32, 0.0, 0.08]
            viewer.cam.distance = 1.45
            viewer.cam.elevation = -26.0
            viewer.cam.azimuth = 142.0
            viewer.sync()

            while viewer.is_running():
                try:
                    raw = input("\n自然语言指令 (r重置 / q退出) > ").strip()
                except EOFError:
                    break
                if raw.lower() in {"q", "quit", "exit"}:
                    break
                if raw.lower() == "r" or not raw:
                    reset_indoor_scene(model, data, rng=rng)
                    viewer.sync()
                    print("[Scene] 已随机重置 4 件日常物体位置。")
                    continue

                query = parse_target_query(raw)
                if not query:
                    print("[Agent] 这不是抓取目标指令（未识别出物体名称），保持原地不动。")
                    continue

                deliver = any(k in raw.lower() for k in ("回收", "放", "区", "zone", "recycle", "drop", "bin"))
                print(f"[Detect] 零样本检索目标: '{query}' (回收投放={deliver}) ...", flush=True)
                res = execute_open_vocab_grasp(
                    model, data, detector, query,
                    deliver_to_zone=deliver,
                    rgbd_conn=parent_conn,
                    viewer=viewer,
                )
                if not res["detected"]:
                    print(f"[Result] 未在画面中检测到 '{query}'，保持原地不动（拒绝盲抓）。")
                else:
                    print(
                        f"[Result] score={res['score']:.2f} | 3D={res['pred_world']} | "
                        f"lifted={res['lifted_object']} | delivered={res['delivered']} | {res['wall_s']}s\n"
                        f"         检测框预览已保存至 D:\\lekiwi_vla\\outputs\\last_open_vocab_det.jpg",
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
