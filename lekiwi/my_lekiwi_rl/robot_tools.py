"""Read-only skills shared by the local runtime and the MCP adapter."""
from .agent_tools import list_discoveries as confirmed


def get_robot_state(view):
    """查询机器人在 odom 坐标系的位置（米）、暂停状态和当前任务阶段。"""
    return {key: view[key] for key in ("position_m", "paused", "phase")}


def get_task_progress(view):
    """查询任务完成数量、目标总数、当前目标和尝试次数。"""
    return {key: view[key] for key in ("phase", "verified", "limit", "target_id", "attempt")}


def list_discoveries(view):
    """查询发现的方块，按首次观测时间排序，只列出至少观测两次的轨迹。"""
    return {"objects": confirmed(view["cubes"])}


def get_object_info(view, object_id: int):
    """按正整数轨迹编号查询方块的坐标、观测次数和状态。"""
    if type(object_id) is not int or object_id < 1:
        raise ValueError("invalid object_id")
    for cube in view["cubes"]:
        if cube["id"] == object_id and cube["seen"] >= 2:
            return {"object": cube}
    raise ValueError("unknown or unconfirmed object_id")


def get_drop_zone(view):
    """查询绿色回收区是否已确认及其 odom 坐标（米）。"""
    zone = view["zone"]
    known = bool(zone and zone["seen"] >= 2)
    return {"known": known, "xyz": zone["xyz"] if known else None}


TOOLS = {fn.__name__: fn for fn in (
    get_robot_state, get_task_progress, list_discoveries, get_object_info, get_drop_zone
)}
