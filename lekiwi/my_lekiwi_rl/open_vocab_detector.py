r"""Zero-shot Open-Vocabulary 3D Object Detector (GroundingDINO + MuJoCo RGB-D).

Implements the modern hybrid zero-shot manipulation perception stack:
  1. 2D Foundation Model (`IDEA-Research/grounding-dino-tiny`, cached on D:\huggingface)
     locates ANY natural-language object ("water bottle", "orange", "red apple", "soda can")
     directly on RGB images with ZERO fine-tuning.
  2. Exact MuJoCo RGB-D depth back-projection inside the 2D bounding box extracts a clean
     foreground 3D point cloud and estimates metric 3D grasp center (x, y, z) & size.
"""
from __future__ import annotations

import math
import os
from typing import Any

os.environ.setdefault("HF_HOME", r"D:\huggingface")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import mujoco
import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


DEFAULT_GDINO_ID = "IDEA-Research/grounding-dino-tiny"

CN_TO_EN_HINTS = [
    ("矿泉水", "water bottle"),
    ("水瓶", "water bottle"),
    ("瓶子", "water bottle"),
    ("橘子", "orange"),
    ("橙子", "orange"),
    ("苹果", "red apple"),
    ("易拉罐", "red soda can"),
    ("可乐", "red soda can"),
    ("罐子", "red soda can"),
    ("香蕉", "banana"),
    ("杯子", "mug"),
    ("马克杯", "mug"),
    ("盆栽", "potted plant"),
    ("沙发", "sofa"),
]


def parse_target_query(user_text: str) -> str:
    """Convert Chinese/English user request into a clean GroundingDINO noun phrase."""
    s = user_text.strip()
    if not s:
        return ""
    low = s.lower()
    if low.isascii():
        # Strip common imperative prefixes so GroundingDINO gets crisp noun phrases
        for prefix in ("pick up the ", "pick up a ", "pick up ", "grab the ", "grab a ", "grab ",
                       "get the ", "get a ", "get ", "lift the ", "lift a ", "lift ", "find the ", "find "):
            if low.startswith(prefix):
                s = s[len(prefix):].strip()
                break
        return s.rstrip(".!?").lower()
    for cn, en in CN_TO_EN_HINTS:
        if cn in s:
            return en
    return ""


class OpenVocabDetector:
    """Zero-shot open-vocabulary 2D detector backed by GroundingDINO-tiny."""

    def __init__(self, model_id: str = DEFAULT_GDINO_ID, device: str | None = None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()

    def detect(
        self,
        rgb: np.ndarray,
        query: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> list[dict[str, Any]]:
        """Run zero-shot detection for a natural-language query on an HxWx3 uint8 RGB image."""
        q = query.strip().lower()
        if not q:
            return []
        if not q.endswith("."):
            q = q + "."

        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, text=q, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)

        # transformers 5.x post_process_grounded_object_detection signature
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(rgb.shape[0], rgb.shape[1])],
        )[0]

        dets: list[dict[str, Any]] = []
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        labels = results.get("text_labels", results.get("labels", []))
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = [float(v) for v in box]
            dets.append({
                "label": str(label),
                "score": float(score),
                "box_xyxy": [x1, y1, x2, y2],
            })
        dets.sort(key=lambda d: d["score"], reverse=True)
        return dets


def localize_box_in_3d(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    depth: np.ndarray,
    cam_id: int,
    box_xyxy: list[float],
    floor_z: float = -0.10,
    max_depth: float = 1.6,
) -> dict[str, Any] | None:
    """Back-project MuJoCo depth pixels inside a 2D GroundingDINO box into a metric 3D grasp target."""
    h, w = depth.shape
    x1, y1, x2, y2 = box_xyxy
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    # Trim 10% border to suppress background wall / floor bleeding at box edges
    ix1 = max(0, int(round(x1 + 0.10 * bw)))
    iy1 = max(0, int(round(y1 + 0.10 * bh)))
    ix2 = min(w, int(round(x2 - 0.10 * bw)))
    iy2 = min(h, int(round(y2 - 0.10 * bh)))
    if ix2 <= ix1 + 1 or iy2 <= iy1 + 1:
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(w, int(x2)), min(h, int(y2))
    if ix2 <= ix1 or iy2 <= iy1:
        return None

    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    fy = (h * 0.5) / math.tan(fovy_rad * 0.5)
    fx = fy
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5

    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()

    sub_d = depth[iy1:iy2, ix1:ix2]
    us, vs = np.meshgrid(np.arange(ix1, ix2), np.arange(iy1, iy2))
    valid = np.isfinite(sub_d) & (sub_d > 0.08) & (sub_d < max_depth)
    if int(np.count_nonzero(valid)) < 8:
        return None

    z_c = sub_d[valid].astype(np.float64)
    u_v = us[valid].astype(np.float64)
    v_v = vs[valid].astype(np.float64)

    # MuJoCo camera frame: +X right, +Y up, -Z forward
    x_c = (u_v - cx) * z_c / fx
    y_c = -(v_v - cy) * z_c / fy
    pts_cam = np.stack([x_c, y_c, -z_c], axis=-1)
    pts_world = pts_cam @ cam_mat.T + cam_pos[None, :]

    # Keep pixels strictly above the floor plane
    above_floor = pts_world[:, 2] > (floor_z + 0.004)
    if int(np.count_nonzero(above_floor)) < 6:
        return None
    pts_fg = pts_world[above_floor]
    d_fg = z_c[above_floor]

    # Isolate the foreground object cluster from background walls / tabletop
    d_near = float(np.percentile(d_fg, 20))
    is_top_down = bool((cam_pos[2] - float(np.percentile(pts_fg[:, 2], 90))) > 0.08)
    depth_band = 0.028 if is_top_down else 0.065
    cluster_mask = (d_fg >= d_near - 0.02) & (d_fg <= d_near + depth_band)
    pts_obj = pts_fg[cluster_mask]
    if len(pts_obj) < 6:
        return None

    # Front-surface radius compensation along horizontal camera view ray (~1.4cm half-thickness,
    # scaled down when viewing top-down from wrist camera where ray is mostly vertical)
    p_med = np.median(pts_obj, axis=0)
    ray3 = p_med - cam_pos
    ray_xy = ray3[:2]
    ray_xy_norm = float(np.linalg.norm(ray_xy))
    ray3_norm = float(np.linalg.norm(ray3))
    p_center = p_med.copy()
    if ray_xy_norm > 1e-4 and ray3_norm > 1e-4:
        horiz_ratio = ray_xy_norm / ray3_norm
        p_center[:2] += (ray_xy / ray_xy_norm) * (0.014 * horiz_ratio)

    z_min = float(np.percentile(pts_obj[:, 2], 10))
    z_max = float(np.percentile(pts_obj[:, 2], 95))
    z_med = float(np.median(pts_obj[:, 2]))
    # 1) Low front camera seeing elevated tabletop object (thin visible top band): shift 2.2cm below top rim.
    # 2) Top-down wrist camera looking down at an object: shift 1.5cm below top surface onto graspable body center.
    if z_max > (floor_z + 0.12) and (z_max - z_min) < 0.025 and not is_top_down:
        z_target = z_max - 0.022
    elif is_top_down:
        z_target = z_max - 0.015
    else:
        z_target = z_med
    p_center[2] = float(np.clip(z_target, floor_z + 0.014, floor_z + 0.24))

    span = np.percentile(pts_obj, 95, axis=0) - np.percentile(pts_obj, 5, axis=0)
    return {
        "center_world": p_center,
        "z_min": z_min,
        "z_max": z_max,
        "span_m": span,
        "n_points": int(len(pts_obj)),
    }
