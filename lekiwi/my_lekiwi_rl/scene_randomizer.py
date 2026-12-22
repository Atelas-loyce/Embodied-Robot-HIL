"""Sample the three patrol rooms. Only the simulator and renderer use these poses."""
import random
import math
import mujoco
import numpy as np

ROOMS = [(-1.25, .38, -1.82, 1.82), (1.52, 4.01, .59, 1.82),
         (1.52, 4.01, -1.82, -.59)]


def sample(model, seed):
    rng = random.Random(seed)
    obstacles = []
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.name.startswith(("wall_", "div", "roomA_", "obs_")):
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, g.quat)
            half = (abs(rot.reshape(3, 3)) @ g.size)[:2]
            obstacles.append((g.pos[:2], half))

    def clear(p):
        return all(np.linalg.norm(np.maximum(abs(p-c)-h, 0)) >= .49
                   for c, h in obstacles)

    spots = []
    for bounds in [rng.choice(ROOMS), *ROOMS]:
        x, X, y, Y = bounds
        for _ in range(5000):
            p = np.array([rng.uniform(x, X), rng.uniform(y, Y)])
            if (math.hypot(*p) > .82 and clear(p)
                    and all(math.dist(p, q) > .89 for q in spots)):
                spots.append(tuple(p))
                break
        else:
            raise RuntimeError(f"Cannot place target for seed {seed}")
    return spots


def apply_layout(model, data, spots):
    if spots is not None:
        model.geom("drop_zone_mat").pos[:2] = spots[0]
        for i, p in enumerate(spots[1:], 1):
            data.joint(f"cube{i}_free").qpos[:2] = p
    mujoco.mj_forward(model, data)
