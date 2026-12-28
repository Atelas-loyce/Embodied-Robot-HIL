"""Supervised 3D Point-Cloud Grasp Pose Predictor (PointNet) for LeKiwi.

Takes a color-agnostic local 3D point cloud of any small floor object extracted
from the RGB-D depth map (in robot base frame) and predicts:
    - grasp center (gx, gy, gz) in robot base frame
    - grasp yaw as (cos 2*theta, sin 2*theta) (symmetric 2-finger gripper)
    - grasp width (meters)
"""
from __future__ import annotations

import math
import cv2
import mujoco
import numpy as np
import torch
import torch.nn as nn

from .env import FLOOR_Z, _quat_to_yaw, _world_to_base


IMG_W, IMG_H = 320, 240
NUM_POINTS = 128


def extract_object_pointcloud(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    cam_id: int,
    base_bid: int,
    num_points: int = NUM_POINTS,
    rng: np.random.Generator | None = None,
) -> np.ndarray | None:
    """Extract a fixed-size (num_points, 3) object point cloud in robot base frame.

    Purely geometry-based from the MuJoCo depth buffer (zero color filtering).
    """
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam_id)
    depth = renderer.render()

    h, w = depth.shape
    f = 0.5 * h / math.tan(math.radians(float(model.cam_fovy[cam_id])) * 0.5)
    eye = data.cam_xpos[cam_id].copy()
    rot = data.cam_xmat[cam_id].reshape(3, 3).copy()

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    valid = np.isfinite(depth) & (depth > 0.10) & (depth < 1.50)
    cam_x = (uu + 0.5 - w / 2.0) * depth / f
    cam_y = -(vv + 0.5 - h / 2.0) * depth / f
    cam_z = -depth
    wz = rot[2, 0] * cam_x + rot[2, 1] * cam_y + rot[2, 2] * cam_z + eye[2]

    # Floor is at FLOOR_Z (-0.10). Keep small foreground objects sticking up 0.6..8 cm.
    fg = (valid & (wz > FLOOR_Z + 0.006)).astype(np.uint8)
    d_safe = np.where(valid, depth, 0.0)
    jump_v = np.zeros_like(fg, dtype=bool)
    jump_h = np.zeros_like(fg, dtype=bool)
    jump_v[1:, :] = np.abs(d_safe[1:, :] - d_safe[:-1, :]) > 0.07
    jump_h[:, 1:] = np.abs(d_safe[:, 1:] - d_safe[:, :-1]) > 0.07
    fg[jump_v | jump_h] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=4)
    best_pts_world = None
    best_area = 0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 15 or area > 8000:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        a = int(stats[lbl, cv2.CC_STAT_WIDTH])
        b = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if y <= 1:
            continue
        comp = labels[y:y + b, x:x + a] == lbl
        wz_patch = wz[y:y + b, x:x + a][comp]
        # Reject robot arm / tall obstacles rising > 9 cm above floor
        if float(np.percentile(wz_patch, 98)) > FLOOR_Z + 0.095:
            continue
        v_rel, u_rel = np.where(comp)
        v, u = v_rel + y, u_rel + x
        d = depth[v, u]
        good = np.isfinite(d) & (d > 0.10) & (d < 1.50)
        if good.sum() < 12:
            continue
        d, u, v = d[good], u[good], v[good]
        p_cam = np.stack([(u + 0.5 - w / 2.0) * d / f, -(v + 0.5 - h / 2.0) * d / f, -d], axis=-1)
        pts_w = p_cam @ rot.T + eye
        span_xy = float(max(np.ptp(pts_w[:, 0]), np.ptp(pts_w[:, 1])))
        if span_xy < 0.008 or span_xy > 0.16:
            continue
        if area > best_area:
            best_area = area
            best_pts_world = pts_w

    if best_pts_world is None:
        return None

    # Convert to robot base frame
    base_pos = data.xpos[base_bid].copy()
    yaw = _quat_to_yaw(data.xquat[base_bid])
    c, s = math.cos(-yaw), math.sin(-yaw)
    rel = best_pts_world - base_pos
    bx = c * rel[:, 0] - s * rel[:, 1]
    by = s * rel[:, 0] + c * rel[:, 1]
    bz = rel[:, 2]
    pts_base = np.stack([bx, by, bz], axis=-1).astype(np.float32)

    gen = rng if rng is not None else np.random.default_rng(0)
    replace = len(pts_base) < num_points
    idx = gen.choice(len(pts_base), size=num_points, replace=replace)
    return pts_base[idx]


class GraspPointNet(nn.Module):
    """Lightweight PointNet predicting 3D grasp pose from a local object point cloud."""

    def __init__(self):
        super().__init__()
        self.point_enc = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(256 + 3, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 6),  # [delta_x, delta_y, delta_z, cos2yaw, sin2yaw, width]
        )

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        # pts: (B, N, 3)
        centroid = pts.mean(dim=1)  # (B, 3)
        local_pts = pts - centroid.unsqueeze(1)
        feat = self.point_enc(local_pts)  # (B, N, 256)
        global_feat = feat.max(dim=1).values  # (B, 256)
        out = self.head(torch.cat([global_feat, centroid], dim=-1))
        # Add centroid back to delta_xyz so network predicts residual offset
        pred_xyz = centroid + out[:, :3]
        rot = out[:, 3:5]
        rot_norm = torch.clamp(torch.norm(rot, dim=-1, keepdim=True), min=1e-6)
        rot_unit = rot / rot_norm
        width = torch.clamp(out[:, 5:6], min=0.015, max=0.065)
        return torch.cat([pred_xyz, rot_unit, width], dim=-1)


@torch.no_grad()
def predict_grasp(
    net: GraspPointNet, pts_base: np.ndarray, device: torch.device
) -> tuple[np.ndarray, float, float]:
    """Return (grasp_xyz_base, grasp_yaw_rad, grasp_width_m)."""
    t = torch.from_numpy(pts_base).unsqueeze(0).to(device)
    out = net(t)[0].cpu().numpy()
    xyz = out[:3].astype(np.float64)
    yaw = 0.5 * math.atan2(float(out[4]), float(out[3]))
    width = float(out[5])
    return xyz, yaw, width
