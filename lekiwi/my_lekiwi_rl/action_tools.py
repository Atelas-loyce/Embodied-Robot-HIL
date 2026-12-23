"""Local stdio action tools. Commands expire and only the current SIL session consumes them."""
import json
import os
import time
import uuid

from mcp.types import ToolAnnotations
from .robot_snapshot import read_view


def register(server, path, session):
    def view():
        state = read_view(path)
        if state["session"] != session or "react" not in state:
            raise ValueError("wrong session or not action-enabled SIL")
        return state

    def submit(tool, seq, **kwargs):
        state = view()
        data = state["react"]
        if state["paused"] or data["seq"] != seq:
            raise ValueError("paused or stale decision")
        if tool == "cancel_task":
            allowed = ("SCAN", "GOTO", "SEARCH", "PICK", "ALIGN")
        elif tool == "place_in_zone":
            allowed = ("HOLD",)
        else:
            allowed = ("IDLE",)
        if state["phase"] not in allowed:
            raise ValueError("busy or invalid phase")
        if "object_id" in kwargs and str(kwargs["object_id"]) not in data["options"]:
            raise ValueError("target not eligible")
        cmd = dict(session=session, seq=seq, tool=tool, sent=time.time(),
                   id=uuid.uuid4().hex, **kwargs)
        tmp = path.parent / (cmd["id"] + ".tmp")
        tmp.write_text(json.dumps(cmd, allow_nan=False), encoding="utf8")
        try:
            # Windows rename refuses an existing destination. POSIX rename overwrites.
            install = os.rename if os.name == "nt" else os.link
            install(tmp, path.parent / f"{seq}.json")
        finally:
            tmp.unlink(missing_ok=True)
        return {"accepted_for_review": cmd["id"]}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def observe_scene():
        """Read latest SIL state, permitted targets and last action result."""
        state = view()
        cam = path.parent / "camera_front.jpg"
        return {**state["react"], **{k: state[k] for k in (
            "phase", "verified", "limit", "position_m", "paused", "session", "target_id", "cubes", "zone")},
            "yaw_rad": float(state.get("yaw_rad", 0.0)),
            "lidar_clearance_m": state.get("lidar_clearance_m"),
            "landmarks": state.get("landmarks") or [],
            "zone_known": bool(state["zone"] and state["zone"]["seen"] >= 2),
            "tracks": sum(q["seen"] >= 2 for q in state["cubes"]),
            "camera_path": str(cam) if cam.exists() else None}

    @server.tool()
    def explore_frontier(seq: int):
        """探索到发现新线索或本次探索时间用尽。"""
        return submit("explore_frontier", seq)

    @server.tool()
    def scan_360(seq: int):
        """检查旋转空间，允许时原地扫描一周。"""
        return submit("scan_360", seq)

    @server.tool()
    def navigate_to(seq: int, x: float, y: float):
        """导航到已知可达空地，odom 坐标单位米。"""
        return submit("navigate_to", seq, x=x, y=y)

    @server.tool()
    def grasp_object(seq: int, object_id: int):
        """接近、复核并抓稳指定方块，等待投放。"""
        return submit("grasp_object", seq, object_id=object_id)

    @server.tool()
    def place_in_zone(seq: int):
        """持物时返航、投放并核验。"""
        return submit("place_in_zone", seq)

    @server.tool()
    def recycle_object(seq: int, object_id: int):
        """完整回收一件：接近、抓取、返航、投放、验证。"""
        return submit("recycle_object", seq, object_id=object_id)

    @server.tool()
    def cancel_task(seq: int):
        """取消未开始抓取的当前行动。"""
        return submit("cancel_task", seq)
