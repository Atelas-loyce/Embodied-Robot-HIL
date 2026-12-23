"""Deterministic perception fixture; --live also checks the local Ollama planner."""
import sys
from unittest.mock import patch

import numpy as np

from . import agent
from .agent_tools import list_discoveries
from .semantic_memory import Memory


def main():
    mem = Memory()
    mem.zone = dict(seen=2, xyz=[3., 3., 0.])
    for t, x in [(1, 1.3), (2, .4), (3, .4), (4, 1.3)]:
        mem.observe([("cube", np.array([x, 0., -.086]), None)], t, "SEARCH")
    mem.cubes.reverse()
    assert [q["first_seen"] for q in list_discoveries(mem.cubes)] == [1., 2.]
    text = "只回收一个黄色方块，选最先发现的那个"
    live = "--live" in sys.argv
    spec = agent.plan(text) if live else dict(count=1, order="first_seen", survey=False)
    assert spec["order"] == "first_seen" and spec["count"] == 1
    m = agent.AgentMission(text, spec)

    def tick(t):
        m.next_query = 0
        m.search(mem, [0., 0.], t)
        m.pool.submit(lambda: None).result()
        m.search(mem, [0., 0.], t)

    try:
        if live:
            tick(5)
        else:
            with patch.object(agent, "choose", return_value="recycle_2"):
                tick(5)
        assert m.phase == "PICK" and m.target["id"] == 1
        m.failure(6)
        with patch.object(agent, "choose", return_value="recycle_2"):
            tick(8)
            assert m.phase == "SEARCH"
            tick(19)
            assert m.phase == "PICK" and m.target["id"] == 1
    finally:
        m.pool.shutdown()
    print("PASS first 1.3m over nearest 0.4m, preserved across cooldown and wrong ID")


if __name__ == "__main__":
    main()
