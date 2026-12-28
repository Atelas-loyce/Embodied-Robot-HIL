"""Headless SIL integration runner. Use an isolated ROS graph and TCP port."""
import os
import sys
import contextlib
import types
import time
import numpy as np
from . import lekiwi_patrol_sim as sim


class Headless:
    def __init__(self, model, data, key_callback):
        self.cam=types.SimpleNamespace(lookat=np.zeros(3))
        self.data=data
        self.end=time.monotonic()+int(os.environ.get('TEST_SECONDS','600'))

    def is_running(self):
        return time.monotonic()<self.end and not finished

    def sync(self):
        pass


finished=False
def main():
    os.environ['LEKIWI_TEST_NO_GUI']='1'
    if '--port' not in sys.argv: sys.argv.extend(['--port','15944'])
    if '--compact' in sys.argv:
        sys.argv.remove('--compact')
        sim.sample=lambda m,seed:[(.92,.0),(.43,-.14),(.65,-.51),(.49,.21)]
    sim.mujoco.viewer.launch_passive=lambda *a,**kw:contextlib.nullcontext(Headless(*a,**kw))
    orig=sim.Mission.set
    active_mission = []
    def record(mission,*a,**kw):
        global finished
        if not active_mission:
            active_mission.append(mission)
        orig(mission,*a,**kw)
        finished=mission.phase=='DONE'
    sim.Mission.set=record
    from .action_mission import ActionMission
    orig_start = ActionMission.start
    def record_start(mission, *a, **kw):
        if not active_mission:
            active_mission.append(mission)
        return orig_start(mission, *a, **kw)
    ActionMission.start = record_start
    orig_running = Headless.is_running
    def is_running(self):
        global finished
        if active_mission:
            m = active_mission[0]
            if getattr(m, "conversational", False) and getattr(m, "child", None) is not None:
                rc = m.child.poll()
                if rc is not None:
                    finished = (rc == 0)
                    return False
        return orig_running(self)
    Headless.is_running = is_running
    sim.main()
    if not finished:
        raise SystemExit("Timeout before mission completion")


if __name__=='__main__':
    main()

