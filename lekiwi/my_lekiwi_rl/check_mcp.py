"""Protocol tests over real child-process stdio. --watch observes a live SIL run."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

from .mcp_client import connect, route
from .robot_snapshot import DEFAULT, Publisher
from .robot_tools import TOOLS


async def call(session, name, args=None, error=False):
    reply = await session.call_tool(name, args or {})
    assert bool(reply.isError) == error, reply.content
    if not error:
        return json.loads(reply.content[0].text)


async def check(path):
    async with connect(path) as session:
        tools = (await session.list_tools()).tools
        assert {t.name for t in tools} == set(TOOLS)
        assert all(t.annotations.readOnlyHint and "view" not in t.inputSchema["properties"] for t in tools)
        if "--live" in sys.argv:
            for text, expected in [("现在已经回收了几个？", "get_task_progress"),
                                   ("2号方块在哪里？", "get_object_info"),
                                   ("你发现了哪些方块？", "list_discoveries")]:
                name, params = await asyncio.to_thread(route, text, tools)
                print(text, name, params)
                assert name == expected
                if name == "get_object_info":
                    assert params == {"object_id": 2}
        await call(session, "get_robot_state", error=True)
        pub = Publisher(path)
        mission = SimpleNamespace(session="fixture", phase="SEARCH", attempt=0,
                                  delivered=set(), limit=1, target=None)
        memory = SimpleNamespace(zone=None, cubes=[
            dict(id=i, first_seen=float(i), seen=2 if i < 3 else 1, status="available",
                 xyz=[i, 0, 0]) for i in (2, 1, 3)])
        pub.publish(mission, memory, [1., 2.], True)
        pub.close()
        assert (await call(session, "get_robot_state"))["paused"]
        assert (await call(session, "get_task_progress"))["verified"] == 0
        assert not (await call(session, "get_drop_zone"))["known"]
        assert [o["id"] for o in (await call(session, "list_discoveries"))["objects"]] == [1, 2]
        info = await call(session, "get_object_info", {"object_id": 2})
        assert info["object"]["xyz"][0] == 2
        for i in (3, 0, 99, "oops"):
            await call(session, "get_object_info", {"object_id": i}, error=True)
        state = json.loads(path.read_text())
        for change in ({"closed":True}, {"timestamp":time.time()-10}):
            path.write_text(json.dumps({**state, **change}))
            await call(session, "get_robot_state", error=True)
        print("PASS stdio discovery, five calls, track filtering, invalid IDs, missing/stale/closed")


async def watch():
    async with connect() as session:
        last = None
        start = time.monotonic()
        while time.monotonic() - start < 160:
            if DEFAULT.exists():
                data = json.loads(DEFAULT.read_text(encoding="utf8"))
                if data["closed"] and last:
                    await call(session, "get_task_progress", error=True)
                    assert data["phase"] == "DONE" and data["verified"] == data["limit"]
                    print("PASS closed session rejected; final SIL verified", data["verified"])
                    return
                if not data["closed"] and time.time() - data["timestamp"] < 2:
                    progress = await call(session, "get_task_progress")
                    if progress["phase"] != last:
                        last = progress["phase"]
                        print(last, progress["verified"], flush=True)
                        if last == "PICK":
                            for name in TOOLS:
                                args = {"object_id": progress["target_id"]} if name == "get_object_info" else {}
                                result = await call(session, name, args)
                                assert result["session"] == progress["session"]
                                print(name, result, flush=True)
            await asyncio.sleep(.25)
        raise TimeoutError("SIL watch")


if __name__ == "__main__":
    if "--watch" in sys.argv:
        asyncio.run(watch())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(check(Path(tmp) / "sample.json"))
