"""Run with simulation Python. No network, viewer, or hardware."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import time
import json

from .action_mission import ActionMission


def main():
    mem = SimpleNamespace(cubes=[dict(id=i, seen=2, first_seen=i, xyz=[float(i),0,0],
        status="available") for i in (1,2)], zone=dict(seen=2, xyz=[3.,0,0]), inside=lambda p:False)
    def create():
        return ActionMission("测试", dict(count=1, order="nearest", survey=False))
    def send(m, tool, **params):
        return m.execute(dict(tool=tool, **params), mem, [0,0], 1.)
    for tool in ("scan_360", "explore_frontier", "navigate_to"):
        m = create()
        assert send(m,tool,x=1,y=0)
        assert not send(m,"grasp_object",object_id=1)
        assert send(m,"cancel_task") and m.phase == "CANCELLED"
    m = create()
    mem.cubes[1]["seen"] = 1
    assert send(m,"explore_frontier")
    with tempfile.TemporaryDirectory() as tmp:
        m.dir = Path(tmp)
        m.tick(mem, [0,0], 2)
        assert m.phase == "SEARCH"
        mem.cubes[1]["seen"] = 2
        m.tick(mem, [0,0], 3)
        assert m.phase == "IDLE" and m.result["status"] == "new_observation"
        mem.cubes[1]["seen"] = 2
    m = create()
    assert not send(m,"navigate_to",x=float("nan"),y=1)
    assert send(m,"navigate_to",x=0,y=1)
    m.reply(dict(session=m.session,seq=0,ok=True), 2)
    assert m.phase == "GOTO"
    m.reply(dict(session=m.session,seq=m.seq,ok=False), 2)
    assert m.result["status"] == "navigation_failed"
    assert not send(m,"recycle_object",object_id=2)
    assert send(m,"grasp_object",object_id=1)
    m.set("GRASP")
    assert not send(m,"cancel_task")
    m.set("CLEAR",[3,0])
    assert m.phase == "HOLD" and not send(m,"scan_360")
    assert send(m,"place_in_zone")
    m.set("DROP")
    m.delivered.add(22)
    m.target["status"]="in_zone"
    m.set("DONE")
    assert m.result["status"]=="delivered"
    with tempfile.TemporaryDirectory() as tmp:
        m = create()
        m.dir = Path(tmp)
        for session, sent in (("foreign",time.time()),(m.session,time.time()-10)):
            (m.dir/"0.json").write_text(json.dumps(dict(tool="scan_360",seq=0,session=session,sent=sent)))
            m.next_poll = 0
            m.tick(mem,[0,0],1)
            assert m.phase=="IDLE"
    print("PASS action gates, cancellation, stale feedback, hold and placement")


if __name__=="__main__":
    main()
