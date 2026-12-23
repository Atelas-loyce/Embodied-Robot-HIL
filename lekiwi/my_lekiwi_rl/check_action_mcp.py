"""Exercise real MCP tool calls against a disposable session directory."""
import asyncio
import json
from pathlib import Path
import tempfile
import time

from .check_mcp import call
from .mcp_client import connect


async def test(folder):
    path = folder / "state.json"
    async with connect(path, actions="fixture") as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}
        assert len(tools)==13
        for seq, (name, phase, args) in enumerate([
                ("scan_360","IDLE",{}), ("explore_frontier","IDLE",{}),
                ("navigate_to","IDLE",dict(x=0.,y=1.)),
                ("grasp_object","IDLE",dict(object_id=1)), ("place_in_zone","HOLD",{}),
                ("recycle_object","IDLE",dict(object_id=1)), ("cancel_task","PICK",{})]):
            state = dict(session="fixture",closed=False,paused=False,phase=phase,timestamp=time.time(),
                         react=dict(seq=seq,options={"1":[1.,0.]}))
            path.write_text(json.dumps(state))
            await call(client, name, dict(seq=seq-1, **args), error=True)
            result = await call(client,name,dict(seq=seq,**args))
            await call(client,name,dict(seq=seq,**args),error=True)
            command=json.loads((folder/f"{seq}.json").read_text())
            assert command["id"]==result["accepted_for_review"] and command["tool"]==name
        print("PASS seven action APIs, stale sequence, duplicate submission")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as temp:
        asyncio.run(test(Path(temp)))
