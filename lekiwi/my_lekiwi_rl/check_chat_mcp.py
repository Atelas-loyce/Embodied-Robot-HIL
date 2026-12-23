"""Protocol test for V0.4.4 ChatAgent over real stdio MCP with simulated state.json.

Run with MCP Python (.venv):
    .venv/Scripts/python.exe -m my_lekiwi_rl.check_chat_mcp
"""
import asyncio
import json
import threading
import time
import uuid

from .chat_agent import run_chat
from .robot_snapshot import DEFAULT


def main():
    session = uuid.uuid4().hex
    root = DEFAULT.parent / session
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "state.json"
    script_path = root / "turns.json"

    turns = [
        "去看看房间里有什么。",
        "第一次发现的那个在哪里？",
        "把它拿起来。",
        "先拿着，别放。",
        "现在把它放到绿色区域。",
    ]
    script_path.write_text(json.dumps(turns, ensure_ascii=False), encoding="utf8")

    # Fake SIL physics thread servicing state.json and <seq>.json over real MCP stdio
    stop = threading.Event()
    sim_state = dict(
        session=session,
        timestamp=time.time(),
        closed=False,
        phase="IDLE",
        paused=False,
        frame_id="odom",
        position_m=[0.0, 0.0],
        attempt=0,
        verified=0,
        limit=3,
        target_id=None,
        zone=None,
        cubes=[],
        react=dict(
            seq=0,
            instruction="对话模式",
            spec=dict(count=3, order="any", survey=False),
            conversational=True,
            held_object_id=None,
            options={},
            active=None,
            result=None,
        ),
    )

    def write_state():
        sim_state["timestamp"] = time.time()
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sim_state), encoding="utf8")
        for delay in (0.005, 0.01, 0.02, 0.04, 0.08):
            try:
                tmp.replace(state_path)
                return
            except PermissionError:
                time.sleep(delay)
        tmp.replace(state_path)

    def sim_loop():
        write_state()
        while not stop.is_set():
            seq = sim_state["react"]["seq"]
            cmd_file = root / f"{seq}.json"
            if cmd_file.exists():
                cmd = json.loads(cmd_file.read_text(encoding="utf8"))
                cmd_file.unlink()
                tool = cmd["tool"]
                sim_state["react"]["active"] = cmd
                write_state()
                time.sleep(0.15)
                if tool in ("explore_frontier", "scan_360"):
                    sim_state["cubes"] = [
                        dict(id=1, seen=4, first_seen=10.0, xyz=[0.92, 0.00, -0.086], status="available"),
                        dict(id=2, seen=3, first_seen=12.0, xyz=[0.43, -0.14, -0.086], status="available"),
                        dict(id=3, seen=3, first_seen=15.0, xyz=[0.65, -0.51, -0.086], status="available"),
                    ]
                    sim_state["zone"] = dict(seen=3, xyz=[0.49, 0.21, -0.096])
                    sim_state["react"]["options"] = {"1": [0.92, 0.0], "2": [0.43, -0.14], "3": [0.65, -0.51]}
                    sim_state["react"]["result"] = dict(command=cmd, status="completed", stage="SEARCH", verified=0)
                    sim_state["phase"] = "IDLE"
                elif tool == "grasp_object":
                    oid = cmd["object_id"]
                    for c in sim_state["cubes"]:
                        if c["id"] == oid:
                            c["status"] = "held"
                    sim_state["target_id"] = oid
                    sim_state["react"]["held_object_id"] = oid
                    sim_state["react"]["options"] = {}
                    sim_state["react"]["result"] = dict(command=cmd, status="grasped", stage="GRASP", verified=0)
                    sim_state["phase"] = "HOLD"
                elif tool == "place_in_zone":
                    oid = sim_state["target_id"]
                    for c in sim_state["cubes"]:
                        if c["id"] == oid:
                            c["status"] = "in_zone"
                    sim_state["target_id"] = None
                    sim_state["verified"] += 1
                    sim_state["react"]["held_object_id"] = None
                    sim_state["react"]["result"] = dict(command=cmd, status="delivered", stage="DROP", verified=sim_state["verified"])
                    sim_state["phase"] = "IDLE"
                elif tool == "cancel_task":
                    sim_state["react"]["result"] = dict(command=cmd, status="cancelled", stage=sim_state["phase"], verified=sim_state["verified"])
                    sim_state["phase"] = "IDLE"
                sim_state["react"]["active"] = None
                sim_state["react"]["seq"] = seq + 1
            write_state()
            time.sleep(0.1)

    t = threading.Thread(target=sim_loop, daemon=True)
    t.start()
    try:
        rc = asyncio.run(run_chat(session, str(script_path)))
        assert rc == 0
        assert sim_state["verified"] == 1
        assert sim_state["phase"] == "IDLE"
        print("PASS 5-turn ChatAgent over real stdio MCP + live qwen2.5vl:3b (verified=1)")
    finally:
        stop.set()
        t.join(timeout=2)
        for p in root.glob("*"):
            p.unlink(missing_ok=True)
        root.rmdir()


if __name__ == "__main__":
    main()
