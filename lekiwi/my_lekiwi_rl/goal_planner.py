"""V0.4.4 two-layer decision: semantic turn-goal parsing + state-driven tool policy.

Layer 1 (LLM): read the user's raw utterance and fill simple yes/no intent flags.
          Code deterministically maps the flags to a structured turn goal.
Layer 2 (code): given goal + live robot state, decide which tools are legal this step.
The LLM then only fills tool parameters or writes a fact-based reply.
"""
from .ollama_api import chat_json

GOAL_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "is_pure_question": {"type": "boolean"},
        "wants_see_camera": {"type": "boolean"},
        "wants_explore": {"type": "boolean"},
        "wants_pickup": {"type": "boolean"},
        "wants_place_in_green_zone": {"type": "boolean"},
        "wants_hold_or_stop": {"type": "boolean"},
        "wants_go_to_xy": {"type": "boolean"},
        "wants_move_relative": {"type": "boolean"},
        "wants_continue": {"type": "boolean"},
        "cube_count": {"type": "integer", "enum": [0, 1, 2, 3]},
        "mentioned_rank": {"type": "integer", "enum": [0, 1, 2, 3]},
    },
    "required": ["thought", "is_pure_question", "wants_see_camera", "wants_explore", "wants_pickup",
                 "wants_place_in_green_zone", "wants_hold_or_stop", "wants_go_to_xy",
                 "wants_move_relative", "wants_continue", "cube_count", "mentioned_rank"],
    "additionalProperties": False,
}

MOVE_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["forward", "backward", "left", "right"]},
                    "distance_m": {"type": "number"},
                },
                "required": ["direction", "distance_m"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["thought", "steps"],
    "additionalProperties": False,
}

MOVE_PLAN_PROMPT = (
    "把用户的相对移动指令拆解成按顺序执行的 steps 数组（每步包含 direction 和 distance_m）。\n"
    "规则：\n"
    "- direction 只能是 forward（前）、backward（后/退回）、left（左）、right（右）。\n"
    "- distance_m 单位为米，必须为正数：1步=0.25，2步=0.5，3步=0.75，半米=0.5；未说距离默认 0.4。\n"
    "- 如果用户说“往前往后各走一步”或“往左往右各走两步”，必须拆成两步！\n"
    "示例：\n"
    "- '往前往后各走一步' -> steps=[{direction:'forward',distance_m:0.25},{direction:'backward',distance_m:0.25}]\n"
    "- '往左往右各走两步' -> steps=[{direction:'left',distance_m:0.5},{direction:'right',distance_m:0.5}]\n"
    "- '往前走两步再退回来' -> steps=[{direction:'forward',distance_m:0.5},{direction:'backward',distance_m:0.5}]\n"
    "- '往右走半米' -> steps=[{direction:'right',distance_m:0.5}]"
)

GOAL_PROMPT = (
    "你负责理解用户本轮指令。先在 thought 里用一句话复述用户想达成的最终结果，再逐项填写是否题（只看用户真正要求机器人做的事）：\n"
    "- is_pure_question：用户只是在普通闲聊或核对记忆里的坐标/数量/进度（你是谁/能做什么/在哪里/几个/放进去了吗），不需要看摄像头也不需要移动。\n"
    "- wants_see_camera：仅当用户想通过摄像头看当前眼前/面前/画面里有什么（例如“你眼前有什么”“用摄像头看一下前面”“你现在看到了什么”）时填 true；问“第一次发现的那个在哪里”这类记忆位置查询必须填 false。\n"
    "- wants_explore：要求机器人去移动探索、扫描整个房间、环顾寻找未知区域的物品（例如“去看看房间里有什么”“去扫描一下整个房间”）。\n"
    "- wants_pickup：要求把物块拿起来/抓起来/夹住/捡起来。'不要捡/别碰东西'应填 false。\n"
    "- wants_place_in_green_zone：要求回收/收走/收集物块，或把物块放到绿色区域/放下。只要最终目的是把物块放进绿色区域就填 true（即使开头先说了去找）。\n"
    "- wants_hold_or_stop：要求先拿着别放、保持不动、等一下、停下或取消。\n"
    "- wants_go_to_xy：明确要求去某个数字坐标。\n"
    "- wants_move_relative：用户要求机器人相对当前位置向前后左右移动（例如“往前走两步”“往前往后各走一步”“往左往右各走两步”“后退半米”“移动一下”），且未给出数字坐标。\n"
    "- wants_continue：只说继续/接着来/然后呢，要求接着完成上一个未完成的任务。\n"
    "- cube_count：要抓或放的方块件数，一个填1，两个填2，全部/三个填3，没有则填0。\n"
    "- mentioned_rank：用户提到“第一次发现的/1号”填1，“第二次/2号”填2，“第三次/3号”填3，否则填0。\n"
    "示例（仅示意）：'巡视一下大厅，别动东西'→只有 wants_explore；'你现在手里拿的是什么？'/'第一次发现的那个在哪里？'→只有 is_pure_question（wants_see_camera=false，后者 mentioned_rank=1）；"
    "'你眼前有什么'/'用摄像头看一下前面'→wants_see_camera=true；"
    "'往前走两步再退回来'/'往左往右各走两步'→wants_move_relative=true；'你刚刚移动了么'→只有 is_pure_question（wants_move_relative=false）；"
    "'去找个方块，找到绿色垫子后把它放上去'→wants_explore+wants_pickup+wants_place_in_green_zone，件数1；"
    "'把最近的那个夹起来'→只有 wants_pickup，件数1；'三个都收到绿色区域里'→wants_pickup+wants_place_in_green_zone，件数3；"
    "'回收三个零件'/'把方块收走一个'→wants_pickup+wants_place_in_green_zone（回收=抓起并放进绿色区域），件数按说的数量。"
)

DECIDE_PROMPT = (
    "你是 LeKiwi 机器人的参数填写员。本步的工具范围已由系统根据任务目标与实时状态确定。\n"
    "1. 若 allowed_tools 非空，必须输出 intent=\"call_tool\" 并从中选 tool；"
    "抓取/回收类工具的 object_id 必须取自可用方块 id（用户指代'它/第一次发现的'时参照 focus 与 discovery_rank）；"
    "navigate_to 填用户给出的 x,y；其余参数填 0。\n"
    "2. 若 allowed_tools 为空，说明本步不需要再调用工具，直接输出 intent=\"reply\"（用户要求等待/保持时用 \"wait_for_user\"），"
    "根据事实用简洁中文回答用户的问题，只能依据事实中的内容，不得编造未发生的动作或结果，也不要提及工具或权限。\n"
    "3. 先在 thought 写一句判断，再填其他字段；focus_object_id 填涉及的方块 id（无则 0）。"
)


def derive_goal(flags, phase):
    """Deterministic mapping from the model's structured understanding to a turn goal."""
    count = int(flags["cube_count"])
    rank = int(flags.get("mentioned_rank") or 0)
    if flags["wants_hold_or_stop"]:
        gt = "hold_or_stop"
    elif flags["wants_continue"]:
        gt = "continue_previous"
    elif flags["wants_go_to_xy"]:
        gt = "navigate_xy"
    elif flags["wants_place_in_green_zone"] or (flags["wants_pickup"] and count >= 2):
        # The gripper holds one cube at a time: picking up 2+ cubes can only mean collecting them into the zone.
        gt = "place_held" if phase == "HOLD" else "recycle_to_zone"
        count = max(1, count)
    elif flags["wants_pickup"]:
        gt = "grasp_and_hold"
        count = 1
    elif flags["wants_see_camera"] and not flags["wants_explore"]:
        gt = "see_camera"
    elif flags["wants_explore"] and not flags["is_pure_question"]:
        gt = "explore_only"
    elif flags.get("wants_move_relative") and not flags["is_pure_question"]:
        gt = "move_relative"
    elif flags["wants_see_camera"]:
        gt = "see_camera"
    else:
        gt = "question_or_chat"
    return dict(goal_type=gt, target_count=count, mentioned_rank=rank, thought=flags.get("thought", ""))


def plan_relative_moves(user_text):
    """Ask LLM to decompose a relative movement utterance into ordered (direction, distance_m) steps."""
    raw = chat_json([{"role": "system", "content": MOVE_PLAN_PROMPT},
                     {"role": "user", "content": user_text}], MOVE_PLAN_SCHEMA)
    steps = []
    for item in (raw.get("steps") or [])[:6]:
        d = item.get("direction")
        dist = float(item.get("distance_m") or 0.4)
        if d in ("forward", "backward", "left", "right"):
            steps.append((d, round(max(0.15, min(1.2, abs(dist))), 2)))
    return steps or [("forward", 0.4)]


def parse_goal(user_text, phase, held_id, recent_dialogue, previous_goal):
    ctx = [f"当前机器人状态={phase}" + (f"，正夹持着{held_id}号方块" if held_id else "，空爪")]
    if previous_goal:
        ctx.append(f"上一轮任务目标={previous_goal['goal_type']}（件数{previous_goal['target_count']}）")
    for turn in recent_dialogue[-4:]:
        who = "用户" if turn["role"] == "user" else "机器人"
        ctx.append(f"{who}曾说: {turn['text'][:60]}")
    ctx.append(f"用户本轮指令：{user_text}")
    flags = chat_json([{"role": "system", "content": GOAL_PROMPT},
                       {"role": "user", "content": "\n".join(ctx)}], GOAL_SCHEMA)
    return derive_goal(flags, phase)


def pick_policy(goal, obs, cm, tools_available):
    """Return (allowed_tools, forced_call, done, reason)."""
    gt, need = goal["goal_type"], goal["target_count"]
    phase = obs["phase"]
    sp = cm.spatial
    avail = [q["id"] for q in sp["objects"] if q["status"] == "available"]
    zone = bool(sp["drop_zone"]["known"])
    delivered = int(sp["robot"]["verified_count"]) - int(cm.execution["turn_start_verified"])
    calls = [t for t, _ in cm.execution["turn_calls"]]
    if len(cm.execution["failed_tools_this_turn"]) >= 3:
        return [], False, True, "多次失败，如实汇报"

    def only(*names):
        legal = [n for n in names if n in tools_available]
        return legal, bool(legal), not legal, ""

    if gt in ("question_or_chat", "hold_or_stop"):
        return [], False, True, ""
    if gt == "explore_only":
        if sp["objects"] and zone and calls.count("explore_frontier") >= 1:
            return [], False, True, ""
        if len(sp["objects"]) >= 3 and zone:
            return [], False, True, ""
        return only("explore_frontier")
    if gt == "grasp_and_hold":
        if phase == "HOLD":
            return [], False, True, ""
        if phase == "IDLE" and avail:
            return only("grasp_object")
        return only("explore_frontier")
    if gt == "place_held":
        if phase == "HOLD":
            return only("place_in_zone")
        if delivered >= 1:
            return [], False, True, ""
        return [], False, True, "未持物或已放下"
    if gt == "navigate_xy":
        if "navigate_to" in calls:
            return [], False, True, ""
        return only("navigate_to")
    if gt == "recycle_to_zone":
        if delivered >= max(1, need):
            return [], False, True, ""
        if phase == "HOLD":
            return only("place_in_zone")
        if phase == "IDLE":
            if avail and zone and "recycle_object" in tools_available:
                return only("recycle_object")
            return only("explore_frontier")
    return [], False, True, ""


def resolve_object_id(oid, cm, obs):
    avail = [q["id"] for q in cm.spatial["objects"] if q["status"] == "available"]
    options = obs.get("options") or {}
    usable = [i for i in avail if str(i) in options] or avail
    if oid in usable:
        return oid
    for cand in (cm.focus.get("last_mentioned_id"), cm.focus.get("last_acted_id")):
        if cand in usable:
            return cand
    return usable[0] if usable else oid


def fact_report(cm, goal):
    """Deterministic fact-based reply for completed action goals (no LLM hallucination)."""
    r = cm.spatial["robot"]
    delivered = int(r["verified_count"]) - int(cm.execution["turn_start_verified"])
    gt = goal["goal_type"]
    if gt == "grasp_and_hold" and r["phase"] == "HOLD":
        return f"已抓稳{r['held_object_id']}号黄色方块并正夹持着，等你下一步指令。"
    if gt == "hold_or_stop" and r["phase"] == "HOLD":
        return f"好的，继续稳稳夹持着{r['held_object_id']}号方块，等你下一步指令。"
    if gt in ("recycle_to_zone", "place_held"):
        if delivered >= 1:
            return f"已完成：本轮共把{delivered}个黄色方块放入绿色区域并核验（累计{r['verified_count']}件）。"
        last = cm.execution.get("last_tool_result")
        detail = f"（最近动作 {last['tool']} 结果：{last['outcome']}）" if last else ""
        return f"尚未能把物块放入绿色区域{detail}，目前累计核验放入{r['verified_count']}件。"
    if gt == "grasp_and_hold":
        last = cm.execution.get("last_tool_result")
        detail = f"（最近动作 {last['tool']} 结果：{last['outcome']}）" if last else ""
        return f"尚未成功抓稳物块{detail}，当前机器人状态={r['phase']}。"
    if gt == "explore_only":
        objs = cm.spatial["objects"]
        dz = cm.spatial["drop_zone"]
        parts = [f"{q['id']}号({q['xyz'][0]:.2f},{q['xyz'][1]:.2f})距{q['distance_m']:.2f}m" for q in objs]
        found = f"发现{len(objs)}个黄色方块：" + "；".join(parts) if objs else "目前还没有发现黄色方块"
        zone = (f"绿色区域位于({dz['xyz'][0]:.2f},{dz['xyz'][1]:.2f})" if dz["known"] and dz["xyz"]
                else "绿色区域尚未找到")
        return f"探索汇报：{found}。{zone}。"
    return None
