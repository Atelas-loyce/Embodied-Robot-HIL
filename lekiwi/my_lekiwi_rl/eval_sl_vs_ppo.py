"""Head-to-head benchmark: Supervised 3D PointNet + Jacobian IK vs. Existing PPO RL.

Evaluates BOTH methods on the exact same random seeds and 3 object suites:
    1. standard_cube : 2.8 cm cube (in-distribution for PPO, random colors)
    2. rotated_bar   : 2.6 x 5.4 x 2.8 cm elongated bar (unseen shape + orientation)
    3. small_cylinder: dia 2.8 cm x 4.0 cm cylinder / mini-cup (unseen shape)

Usage:
    .\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.eval_sl_vs_ppo --episodes 15
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from my_rl_framework.algo import ActorCritic
from .env import (
    ARM_HOME,
    ARM_JOINTS,
    FLOOR_Z,
    LeKiwiDynamicPickEnv,
    _quat_to_yaw,
    _world_to_base,
    load_lekiwi_pick_model,
)
from .grasp_ik import run_sl_ik_episode
from .grasp_pointnet import GraspPointNet, IMG_H, IMG_W


ROOT = Path(__file__).resolve().parents[1]
SL_CKPT = Path(__file__).resolve().parent / "checkpoints" / "grasp_pointnet.pt"
PPO_CKPT = Path(__file__).resolve().parent / "checkpoints" / "lekiwi_pick_best.pt"
PALETTE = [
    [1.0, 0.85, 0.10, 1.0],
    [0.92, 0.18, 0.18, 1.0],
    [0.18, 0.42, 0.92, 1.0],
    [0.88, 0.88, 0.88, 1.0],
]


def _yaw_to_quat_wxyz(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]


def _configure_object(model: mujoco.MjModel, data: mujoco.MjData, suite: str,
                      ox: float, oy: float, obj_yaw: float, rgba: list[float]) -> float:
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "yellow_cube_geom")
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    cube_qadr = int(model.jnt_qposadr[cube_jid])
    arm_qadr = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS])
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


def _run_ppo_episode(env: LeKiwiDynamicPickEnv, policy: ActorCritic, device,
                     suite: str, ox: float, oy: float, obj_yaw: float, rgba: list[float],
                     max_steps: int = 320) -> dict:
    t0 = time.perf_counter()
    env.reset()
    half_h = _configure_object(env.model, env.data, suite, ox, oy, obj_yaw, rgba)
    # Mark object as already settled so PPO can act immediately (fair comparison with SL+IK)
    env.is_settled = True
    env.settle_steps = 10
    obs = env._get_obs()

    pinched_ever = False
    lifted = False
    max_lift_cm = 0.0
    cube_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "yellow_cube")

    for step in range(max_steps):
        with torch.no_grad():
            o_t = torch.from_numpy(obs).float().unsqueeze(0).to(device)
            act = policy.act_deterministic(o_t)[0].cpu().numpy() if hasattr(policy, "act_deterministic") else policy.actor(o_t)[0].cpu().numpy()
        obs, _rew, done, info = env.step(act)
        if info.get("pinched", 0) > 0:
            pinched_ever = True
        cube_z = float(env.data.xpos[cube_bid][2])
        lift_cm = max(0.0, (cube_z - (FLOOR_Z + half_h)) * 100.0)
        max_lift_cm = max(max_lift_cm, lift_cm)
        if lift_cm >= 7.0 and info.get("pinched", 0) > 0:
            lifted = True
            break
        if done:
            break

    return {
        "pinched": bool(pinched_ever),
        "lifted": bool(lifted),
        "max_lift_cm": round(max_lift_cm, 2),
        "steps": step + 1,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Head-to-head SL (PointNet+IK) vs PPO RL benchmark")
    parser.add_argument("--episodes", type=int, default=15, help="Episodes per shape suite")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sl_ckpt = torch.load(SL_CKPT, map_location=device, weights_only=False)
    grasp_net = GraspPointNet().to(device)
    grasp_net.load_state_dict(sl_ckpt["model_state"])
    grasp_net.eval()

    ppo_ckpt = torch.load(PPO_CKPT, map_location=device, weights_only=True)
    ppo_policy = ActorCritic(
        obs_dim=ppo_ckpt["obs_dim"],
        act_dim=ppo_ckpt["act_dim"],
        hidden_dims=tuple(ppo_ckpt["hidden_dims"]),
    ).to(device)
    ppo_policy.load_state_dict(ppo_ckpt["state_dict"])
    ppo_policy.eval()

    suites = ["standard_cube", "rotated_bar", "small_cylinder"]
    rng = np.random.default_rng(args.seed)

    # Pre-sample identical test poses for both methods
    test_cases = {}
    for suite in suites:
        cases = []
        for i in range(args.episodes):
            ox = float(rng.uniform(0.30, 0.50))
            oy = float(rng.uniform(-0.14, 0.14))
            yaw = float(rng.uniform(-math.pi, math.pi))
            rgba = PALETTE[i % len(PALETTE)]
            cases.append((ox, oy, yaw, rgba))
        test_cases[suite] = cases

    rows = []

    # 1. Evaluate Supervised PointNet + Jacobian IK
    model_sl = load_lekiwi_pick_model()
    data_sl = mujoco.MjData(model_sl)
    with mujoco.Renderer(model_sl, height=IMG_H, width=IMG_W) as renderer:
        for suite in suites:
            for idx, (ox, oy, yaw, rgba) in enumerate(test_cases[suite]):
                _configure_object(model_sl, data_sl, suite, ox, oy, yaw, rgba)
                res = run_sl_ik_episode(
                    model_sl, data_sl, renderer, grasp_net, device,
                    rng=np.random.default_rng(args.seed + idx),
                )
                rows.append({"method": "SL_PointNet_IK", "suite": suite, "episode": idx + 1, **res})
            sub = [r for r in rows if r["method"] == "SL_PointNet_IK" and r["suite"] == suite]
            lifted = sum(r["lifted"] for r in sub)
            pinched = sum(r["pinched"] for r in sub)
            print(f"[SL+IK] {suite:15s} | pinched={pinched}/{len(sub)} | lifted={lifted}/{len(sub)} "
                  f"({100*lifted/len(sub):.1f}%) | avg_steps={np.mean([r['steps'] for r in sub]):.1f}")

    # 2. Evaluate Existing PPO RL (with oracle 3D object center, as trained)
    env_ppo = LeKiwiDynamicPickEnv(max_steps=320)
    for suite in suites:
        for idx, (ox, oy, yaw, rgba) in enumerate(test_cases[suite]):
            res = _run_ppo_episode(env_ppo, ppo_policy, device, suite, ox, oy, yaw, rgba)
            rows.append({"method": "RL_PPO_29_9", "suite": suite, "episode": idx + 1, **res})
        sub = [r for r in rows if r["method"] == "RL_PPO_29_9" and r["suite"] == suite]
        lifted = sum(r["lifted"] for r in sub)
        pinched = sum(r["pinched"] for r in sub)
        print(f"[PPO  ] {suite:15s} | pinched={pinched}/{len(sub)} | lifted={lifted}/{len(sub)} "
              f"({100*lifted/len(sub):.1f}%) | avg_steps={np.mean([r['steps'] for r in sub]):.1f}")

    # Write CSV & Markdown report
    out_csv = ROOT / "docs" / "evidence" / "sl_vs_ppo_summary.csv"
    out_md = ROOT / "docs" / "evidence" / "sl_vs_ppo_report.md"
    with out_csv.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "suite", "episode", "pinched", "lifted", "max_lift_cm", "steps", "wall_s"])
        w.writeheader()
        w.writerows(rows)

    md = [
        "# 监督学习（3D 点云 PointNet + 雅可比 IK）vs 强化学习（PPO 29/9）正面对照实验",
        "",
        f"- 测试环境：MuJoCo LeKiwi 移动抓取（同随机种子 `seed={args.seed}`，每组 `{args.episodes}` 轮，共 `{args.episodes * 3}` 轮/方法，随机红/黄/蓝/白四色）",
        f"- 监督学习训练成本：`{sl_ckpt['samples']}` 条 MuJoCo 合成点云样本，训练耗时 `{sl_ckpt['train_s']}s`（`{sl_ckpt['device']}`）",
        "- 成功判定：双指物理接触物体且举高 ≥ 7.0 cm（与 PPO 训练一致）",
        "",
        "| 测试物体组 | 方法 | 夹住率 | 举起成功率 | 平均最高举高 (cm) | 平均控制步数 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    suite_cn = {
        "standard_cube": "标准正方体 (2.8cm)",
        "rotated_bar": "未见形状：旋转长方体 (2.6×5.4cm)",
        "small_cylinder": "未见形状：小圆柱/小杯子 (Ø2.8×4.0cm)",
    }
    for suite in suites:
        for method in ("SL_PointNet_IK", "RL_PPO_29_9"):
            sub = [r for r in rows if r["method"] == method and r["suite"] == suite]
            n = len(sub)
            p_cnt = sum(r["pinched"] for r in sub)
            l_cnt = sum(r["lifted"] for r in sub)
            avg_h = float(np.mean([r["max_lift_cm"] for r in sub]))
            avg_s = float(np.mean([r["steps"] for r in sub]))
            md.append(
                f"| {suite_cn[suite]} | `{method}` | {100*p_cnt/n:.1f}% ({p_cnt}/{n}) "
                f"| **{100*l_cnt/n:.1f}% ({l_cnt}/{n})** | {avg_h:.2f} | {avg_s:.1f} |"
            )
    out_md.write_text("\n".join(md) + "\n", encoding="utf8")
    print(f"[Eval] Saved {out_csv} and {out_md}")


if __name__ == "__main__":
    main()
