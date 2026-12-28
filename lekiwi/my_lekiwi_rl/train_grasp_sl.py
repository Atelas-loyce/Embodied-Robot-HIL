"""Synthesize 3D point-cloud grasp dataset in MuJoCo and train GraspPointNet (Supervised Learning).

Usage:
    .\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.train_grasp_sl --samples 1800 --epochs 80
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .env import ARM_HOME, ARM_JOINTS, FLOOR_Z, _quat_to_yaw, _world_to_base, load_lekiwi_pick_model
from .grasp_pointnet import GraspPointNet, IMG_H, IMG_W, NUM_POINTS, extract_object_pointcloud


CKPT_OUT = Path(__file__).resolve().parent / "checkpoints" / "grasp_pointnet.pt"
PALETTE = [
    [1.0, 0.85, 0.10, 1.0],  # yellow
    [0.92, 0.18, 0.18, 1.0],  # red
    [0.18, 0.42, 0.92, 1.0],  # blue
    [0.20, 0.80, 0.35, 1.0],  # green
    [0.88, 0.88, 0.88, 1.0],  # white
]


def _yaw_to_quat_wxyz(yaw: float) -> list[float]:
    return [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]


def collect_dataset(num_samples: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate (X: [N, 128, 3], Y: [N, 6]) in MuJoCo across cubes, rotated bars, and cylinders."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    model = load_lekiwi_pick_model()
    data = mujoco.MjData(model)

    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate_layer_1_link")
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "yellow_cube_geom")
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    cube_qadr = int(model.jnt_qposadr[cube_jid])
    front_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    arm_qadr = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS])
    jaw_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Jaw")])

    xs, ys = [], []
    attempts = 0
    with mujoco.Renderer(model, height=IMG_H, width=IMG_W) as renderer:
        while len(xs) < num_samples and attempts < num_samples * 3:
            attempts += 1
            # Reset robot at origin with home arm pose
            data.qpos[0:3] = [0.0, 0.0, -0.065]
            data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            data.qpos[arm_qadr] = ARM_HOME
            data.qpos[jaw_qadr] = 0.85

            shape_kind = int(rng.integers(0, 3))  # 0=cube, 1=elongated bar, 2=cylinder
            obj_yaw = float(rng.uniform(-math.pi, math.pi))
            if shape_kind == 0:
                hs = float(rng.uniform(0.012, 0.016))
                model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_BOX
                model.geom_size[cube_gid] = [hs, hs, hs]
                half_h = hs
                grasp_width = 2.0 * hs
                grasp_yaw = 0.0  # isotropic cube -> prefer neutral 0
            elif shape_kind == 1:
                hw = float(rng.uniform(0.011, 0.014))  # short side (grasp across this)
                hl = float(rng.uniform(0.022, 0.032))  # long side
                hh = float(rng.uniform(0.012, 0.016))
                model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_BOX
                model.geom_size[cube_gid] = [hl, hw, hh]
                half_h = hh
                grasp_width = 2.0 * hw
                # Gripper fingers at Wrist_Roll=1.57 open left-right (robot Y);
                # to pinch across the bar's short axis (local Y), align bar local X with robot X -> grasp_yaw = obj_yaw
                grasp_yaw = obj_yaw
            else:
                rad = float(rng.uniform(0.012, 0.016))
                hh = float(rng.uniform(0.014, 0.024))
                model.geom_type[cube_gid] = mujoco.mjtGeom.mjGEOM_CYLINDER
                model.geom_size[cube_gid] = [rad, hh, 0.0]
                half_h = hh
                grasp_width = 2.0 * rad
                grasp_yaw = 0.0

            model.geom_rgba[cube_gid] = PALETTE[int(rng.integers(0, len(PALETTE)))]
            ox = float(rng.uniform(0.22, 0.56))
            oy = float(rng.uniform(-0.18, 0.18))
            oz = FLOOR_Z + half_h
            data.qpos[cube_qadr:cube_qadr + 3] = [ox, oy, oz]
            data.qpos[cube_qadr + 3:cube_qadr + 7] = _yaw_to_quat_wxyz(obj_yaw)
            mujoco.mj_forward(model, data)

            pts = extract_object_pointcloud(model, data, renderer, front_cam, base_bid, NUM_POINTS, rng=rng)
            if pts is None:
                continue

            base_pos = data.xpos[base_bid].copy()
            base_yaw = _quat_to_yaw(data.xquat[base_bid])
            gt_base = _world_to_base(np.array([ox, oy, oz], dtype=np.float64) - base_pos, base_yaw)
            rel_yaw = grasp_yaw - base_yaw
            label = np.array([
                gt_base[0], gt_base[1], gt_base[2],
                math.cos(2.0 * rel_yaw), math.sin(2.0 * rel_yaw),
                grasp_width,
            ], dtype=np.float32)
            xs.append(pts)
            ys.append(label)

    dt = time.perf_counter() - t0
    print(f"[Data] Synthesized {len(xs)} 3D point-cloud grasp samples in {dt:.1f}s (attempts={attempts})")
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def train(samples: int = 1800, epochs: int = 80, batch_size: int = 64, lr: float = 1e-3, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, Y = collect_dataset(samples, seed=seed)

    n_val = max(100, int(0.15 * len(X)))
    X_tr, Y_tr = X[:-n_val], Y[:-n_val]
    X_va, Y_va = X[-n_val:], Y[-n_val:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = GraspPointNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    l1 = nn.SmoothL1Loss()
    mse = nn.MSELoss()

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_va_t = torch.from_numpy(X_va).to(device)
    Y_va_t = torch.from_numpy(Y_va).to(device)

    t0 = time.perf_counter()
    best_val = float("inf")
    best_state = None

    for ep in range(1, epochs + 1):
        net.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            # Mild point-cloud Gaussian jitter (1.5 mm) for sim-to-real robustness
            bx = bx + torch.randn_like(bx) * 0.0015
            pred = net(bx)
            loss_pos = l1(pred[:, :3], by[:, :3]) * 50.0
            loss_rot = mse(pred[:, 3:5], by[:, 3:5]) * 0.5
            loss_w = l1(pred[:, 5:6], by[:, 5:6]) * 20.0
            loss = loss_pos + loss_rot + loss_w
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            vp = net(X_va_t)
            pos_err_mm = float(torch.norm(vp[:, :3] - Y_va_t[:, :3], dim=-1).mean().item() * 1000.0)
            w_err_mm = float(torch.abs(vp[:, 5] - Y_va_t[:, 5]).mean().item() * 1000.0)
            dot = torch.clamp((vp[:, 3:5] * Y_va_t[:, 3:5]).sum(dim=-1), -1.0, 1.0)
            yaw_err_deg = float((0.5 * torch.acos(dot) * 180.0 / math.pi).mean().item())
            val_score = pos_err_mm + 0.1 * yaw_err_deg + w_err_mm
            if val_score < best_val:
                best_val = val_score
                best_state = {k: v.cpu() for k, v in net.state_dict().items()}
        if ep in (1, 10, 20, 40, 60, epochs):
            print(f"Epoch {ep:3d}/{epochs} | val_pos_err={pos_err_mm:.2f} mm | "
                  f"val_yaw_err={yaw_err_deg:.1f} deg | val_width_err={w_err_mm:.2f} mm")

    train_s = time.perf_counter() - t0
    CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": best_state,
        "num_points": NUM_POINTS,
        "samples": len(X),
        "train_s": round(train_s, 2),
        "device": str(device),
    }, CKPT_OUT)
    print(f"[Train] Finished in {train_s:.1f}s on {device} -> saved {CKPT_OUT}")


def main():
    parser = argparse.ArgumentParser(description="Train Supervised 3D Point-Cloud GraspPointNet")
    parser.add_argument("--samples", type=int, default=1800)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.samples, args.epochs, args.batch_size, seed=args.seed)


if __name__ == "__main__":
    main()
