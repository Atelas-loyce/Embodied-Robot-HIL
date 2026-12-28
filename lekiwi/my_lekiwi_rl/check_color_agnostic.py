"""Verify color-agnostic 3D depth object detection across yellow, red, blue, and white cubes."""
import cv2
import mujoco
import numpy as np

from .lekiwi_patrol_sim import load_patrol_model, ARM_JOINTS, ARM_HOME, IMG_H, IMG_W
from .scene_randomizer import apply_layout
from .semantic_memory import _detect_floor_objects


def main():
    model = load_patrol_model()
    data = mujoco.MjData(model)
    layout = [(1.0, -0.14), (0.48, 0.19), (3.0, 1.0), (3.0, -1.0)]
    apply_layout(model, data, layout)
    data.qpos[:3] = [0.0, 0.0, -0.065]
    for j, v in zip(ARM_JOINTS, ARM_HOME):
        data.joint(j).qpos[0] = v
    data.joint("Jaw").qpos[0] = 0.8

    gid = model.geom("yellow_cube_1_geom").id
    cam = model.camera("front").id
    f = 0.5 * IMG_H / np.tan(np.deg2rad(model.cam_fovy[cam]) * 0.5)
    target_xy = np.array([0.48, 0.19])

    colors = [
        ("yellow", [1.0, 0.85, 0.10, 1.0]),
        ("red", [0.95, 0.12, 0.12, 1.0]),
        ("blue", [0.12, 0.35, 0.95, 1.0]),
        ("white", [0.90, 0.90, 0.90, 1.0]),
    ]
    with mujoco.Renderer(model, height=IMG_H, width=IMG_W) as renderer:
        for name, rgba in colors:
            model.geom_rgba[gid] = rgba
            mujoco.mj_forward(model, data)
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            renderer.enable_depth_rendering()
            depth = renderer.render()
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            hits = _detect_floor_objects(
                hsv, depth, f, IMG_W, IMG_H, data.cam_xpos[cam], data.cam_xmat[cam].reshape(3, 3)
            )
            err = float(np.linalg.norm(hits[0][1][:2] - target_xy)) if hits else 999.0
            print(f"{name:6s} -> count={len(hits)} pos={np.round(hits[0][1][:2], 3).tolist() if hits else None} "
                  f"err={err*100:.2f}cm tag={hits[0][3] if hits else None}")
            assert len(hits) == 1, f"Expected 1 hit for {name}, got {hits}"
            assert err < 0.025, f"Position error too large for {name}: {err}"
            assert hits[0][3] == name, f"Expected color tag {name}, got {hits[0][3]}"
    print("PASS color-agnostic depth 3D detection (front camera) for yellow/red/blue/white!")


if __name__ == "__main__":
    main()
