"""Run with python -m my_lekiwi_rl.check_memory in a separate process."""
import json
import multiprocessing as mp
import mujoco
import numpy as np
from .lekiwi_patrol_sim import (load_patrol_model, survey_hits, render_hits,
                                ARM_JOINTS, ARM_HOME, IMG_H, IMG_W)
from .scene_randomizer import sample, apply_layout
from .semantic_memory import Memory


def worker(layout, qpos, pipe):
    model = load_patrol_model()
    data = mujoco.MjData(model)
    apply_layout(model, data, layout)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    camera = model.camera("front").id
    with mujoco.Renderer(model, height=IMG_H, width=IMG_W) as renderer:
        original = data.cam_xpos.copy()
        hits, _ = survey_hits(model, data, renderer, camera)
        assert np.array_equal(original, data.cam_xpos)
        front, _ = render_hits(model, data, renderer, camera)
        pipe.send((data.geom("drop_zone_mat").xpos.copy(), hits, front))


def main():
    model = load_patrol_model()
    for seed in range(100):
        layout = sample(model, seed)
        assert layout == sample(model, seed)
        assert len(layout) == 4
    data = mujoco.MjData(model)
    data.qpos[:3] = [0,0,-.065]
    for j,v in zip(ARM_JOINTS,ARM_HOME):
        data.joint(j).qpos[0] = v
    data.joint("Jaw").qpos[0] = .8
    layout = [(1.,-.14),(.48,.19),(3,1),(3,-1)]
    apply_layout(model, data, layout)
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(False)
    proc = ctx.Process(target=worker, args=(layout, data.qpos.copy(), writer))
    proc.start()
    writer.close()
    assert reader.poll(45)
    zone, hits, front = reader.recv()
    proc.join(10)
    assert proc.exitcode == 0
    assert np.allclose(zone, data.geom("drop_zone_mat").xpos)
    print(hits, front)
    mem = Memory()
    assert mem.zone is None
    mem.observe(hits+front, 1., "NAVIGATE")
    mem.observe([], 2., "NAVIGATE")
    assert len(mem.cubes) == 1 and mem.zone
    for q, p in zip([mem.zone,mem.cubes[0]],layout):
        error = np.linalg.norm(np.array(q["xyz"][:2])-p)
        print("XY error (m)", error)
        assert error < .03
    json.dumps(mem.snapshot(), allow_nan=False)
    mem.held(np.array(layout[1]))
    assert mem.target and mem.target["status"] == "held"
    mem.release(np.array([1.,-.14,-.086]), "released")
    mem.observe([("cube",np.array([1.,-.14,-.086]),None)], 3., "NAVIGATE")
    assert mem.cubes[0]["status"] == "in_zone"
    print("PASS")


if __name__ == "__main__":
    main()
