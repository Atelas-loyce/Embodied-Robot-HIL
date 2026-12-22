"""Optional per-process telemetry for the SIL benchmark."""
import os
import time
from pathlib import Path

root = Path(os.environ['LEKIWI_TRACE']) if os.getenv('LEKIWI_TRACE') else None
files = {}


def write(name, *values):
    if name not in files:
        files[name] = (root / (name+'.csv')).open('w', encoding='ascii')
    f = files[name]
    print(*values, sep=',', file=f)
    if name != 'steps' or int(values[1]*50)%50==0:
        f.flush()


def timed(name, fn):
    if not root:
        return fn
    def call(*a, **kw):
        start = time.perf_counter()
        result = fn(*a, **kw)
        duration = time.perf_counter()-start
        write(name, start, duration)
        return result
    return call


class Trace:
    def __init__(self, model):
        self.obs = {i for i in range(model.ngeom)
                    if model.geom(i).name.startswith(('wall_', 'div','roomA_', 'obs_'))}
        self.robot = {i for i in range(model.ngeom)
                      if model.geom_bodyid[i] and not model.geom(i).name.startswith('yellow_cube')}
        self.dt = model.opt.timestep

    def step(self, data, mission, memory, phase, yaw, start, attempt):
        contact = any((c.geom1 in self.obs and c.geom2 in self.robot) or
                      (c.geom2 in self.obs and c.geom1 in self.robot) for c in data.contact)
        write('steps', start, data.time, phase, *data.qpos[:2], yaw, int(contact),
              len(memory.cubes), sum(q['seen'] for q in memory.cubes),
              len(mission.delivered), attempt, self.dt, mission.seq, mission.phase)
