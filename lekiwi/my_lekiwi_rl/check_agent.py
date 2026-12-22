"""Agent contract tests. Pass --live for local model inference."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
from . import agent


def main():
    request = "先找齐三个黄色方块，再回收最远的两个"
    with patch.object(agent, "ask", return_value=dict(count=3, order="any", survey=True)):
        assert agent.plan(request)==dict(count=2,order="farthest",survey=True)
    mem=SimpleNamespace(zone={"seen":2},inside=lambda p:False, cubes=[
        dict(id=i,status="available",seen=3,xyz=[i,0,0]) for i in (1,2,3)])
    m=agent.AgentMission(request, dict(count=2,order="farthest",survey=True))

    def tick(t):
        m.next_query=0
        m.search(mem,[0,0],t)
        m.pool.submit(lambda:None).result()
        m.search(mem,[0,0],t)
    with patch.object(agent,"choose",side_effect=["recycle_99",TimeoutError()]):
        tick(0)
        assert m.target["id"]==3
        m.failure(1)
        tick(3)
        assert m.target["id"]==2 and not m.last["success"]
    m.pool.shutdown()
    print("PASS invalid ID, navigation failure, retry exclusion, timeout fallback")
    if "--live" in sys.argv:
        assert agent.plan(request)==dict(count=2,order="farthest",survey=True)
        assert agent.plan("只回收最近的一个黄色方块")==dict(count=1,order="nearest",survey=False)
        for order in ("nearest","farthest"):
            result=agent.choose(dict(order=order,zone_known=True,need_survey=False,
                candidates={"recycle_1":1.3,"recycle_2":0.4}))
            print(order,result)
        print("PASS live task parsing")


if __name__=="__main__":
    main()
