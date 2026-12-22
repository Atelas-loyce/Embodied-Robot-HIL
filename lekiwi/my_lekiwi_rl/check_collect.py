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
    def record(mission,*a,**kw):
        global finished
        orig(mission,*a,**kw)
        finished=mission.phase=='DONE'
    sim.Mission.set=record
    sim.main()
    if not finished:
        raise SystemExit("Timeout before mission completion")


if __name__=='__main__':
    main()
