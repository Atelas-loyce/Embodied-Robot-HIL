"""Context Manager for V0.4.4 Conversational Agentic Robot.

Maintains four memory layers (dialogue, spatial, episodic, execution) plus
coreference focus anchors so a local 3B model (qwen2.5vl:3b) can handle
multi-turn natural language dialogue, pronoun resolution, autonomous replanning,
and hold-and-wait interactions without per-sentence if/else rules.
"""
import json
import math
import time


SYSTEM_PROMPT = """你是 LeKiwi 移动抓取机器人的具身智能 ReAct 对话大脑，通过 MCP 工具在三房间仿真环境中自主感知、规划并完成任务。

请严格遵守以下通用原则：
1. 唯一事实来源：始终以 status_summary、turn_progress 与 spatial 中的实时传感器数据为唯一真相（优先于历史对话）。切勿在 verified_count 未增加时声称“已放入绿色回收区”。
2. 区分“纯提问”与“物理行动”：
   - 纯提问：当用户只是询问位置、距离、数量或状态（例如“第一次发现的那个在哪里？/ 发现了几个？/ 放进去了吗？”），且 spatial 中已有对应信息时，必须直接输出 intent="reply" 如实回答具体编号、坐标、距离或进度，绝对不要调用 explore_frontier 或其他动作工具！
   - 物理行动：当用户要求去探索、扫描、抓取、投放、回收或移动时，必须输出 intent="call_tool" 并填写对应 tool（reply 留空 ""），严禁只输出 intent="reply" 说“好的我将去探索/抓取”却不调用工具！
3. 多步任务与停止条件（核心 ReAct 闭环）：
   - 当用户仅要求“去看看房间里有什么/探索一下”（未要求抓取或投放）：先调用 explore_frontier；一旦 turn_progress.steps_taken_this_turn 中已执行过探索且 spatial 中已发现方块与绿色回收区（objects 非空且 drop_zone.known=true），任务即已完成，必须直接输出 intent="reply" 汇报发现的方块数量、坐标和绿色回收区位置！
   - 当用户下达复合回收指令（例如“找物块并找到绿色区域把物块放进去 / 回收物块”）：必须持续分步调用工具直到 turn_progress.delivered_this_turn >= 1：
     * 若 spatial.objects 中尚无 status="available" 的方块，或 spatial.drop_zone.known == false：持续调用 explore_frontier 深入其他房间（explored_25s_slice 属于正常分段推进，只要绿色回收区或方块还没找齐就继续调用 explore_frontier）；
     * 一旦 turn_progress.ready_to_recycle_ids 非空（方块和绿色回收区都已找到）：立即输出 intent="call_tool", tool="recycle_object" 并填入目标 object_id！
     * 当 turn_progress.delivered_this_turn >= 1 后，立即输出 intent="reply" 汇报完成！
4. 单步独立抓取与持物保持：
   - 若用户只要求“把它拿起来/抓起来”（未要求放到绿色区域）：调用 grasp_object(object_id)；当 status_summary 显示 phase="HOLD" 时立即输出 intent="reply" 如实汇报已抓稳，不要擅自调用 place_in_zone！
   - 当 phase="HOLD" 且用户说“先拿着/别放/等等”时：输出 intent="wait_for_user" 并回复确认继续保持夹持。
   - 当 phase="HOLD" 且用户要求“放到绿色区域/放下”时：调用 place_in_zone。
5. 工具边界与指代消解：
   - navigate_to(x,y) 仅在用户明确指定空地坐标时使用，严禁用于走向方块坐标。
   - “第一次发现的/最先看到的那个”对应 discovery_rank=1 的对象；“它/刚刚那个”结合最近对话与 focus 确定 object_id，并在 focus_object_id 中填入该正整数 id（无则填 0）。
6. 输出格式：先在 thought 用一句话写出判断；不使用 object_id 时填 0；不使用坐标时 x=0.0, y=0.0；intent="call_tool" 时 reply 留空 ""。"""


TOOL_HINTS = {
    "recycle_object": "把指定 object_id 的方块抓起并放到绿色区域（一步完成走过去抓取+运到绿色回收区+放下核验）",
    "grasp_object": "仅走过去把指定 object_id 的方块拿起来并保持夹持（HOLD），不放到绿色区域",
    "place_in_zone": "把当前爪子正拿着（HOLD）的方块运到绿色区域放下并核验",
    "explore_frontier": "在尚未找到方块或尚未找到绿色区域时，移动探索未知房间（每次推进25秒）",
    "scan_360": "仅在当前位置原地旋转360度环视四周",
    "navigate_to": "仅用于前往明确指定的空地坐标(x,y)，严禁用于走向方块",
    "cancel_task": "取消当前正在执行的移动/探索动作",
}


def decision_schema(allowed_tools, forced_call=False):
    if forced_call:
        intents = ["call_tool"]
    elif allowed_tools:
        intents = ["call_tool", "reply", "wait_for_user"]
    else:
        intents = ["reply", "wait_for_user"]
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "intent": {"type": "string", "enum": intents},
            "tool": {"type": "string", "enum": ["none", *allowed_tools]},
            "object_id": {"type": "integer"},
            "x": {"type": "number"},
            "y": {"type": "number"},
            "focus_object_id": {"type": "integer"},
            "reply": {"type": "string"},
        },
        "required": ["thought", "intent", "tool", "object_id", "x", "y", "focus_object_id", "reply"],
        "additionalProperties": False,
    }


class ContextManager:
    def __init__(self, max_dialogue_turns=10, max_episodes=12):
        self.max_dialogue_turns = max_dialogue_turns
        self.max_episodes = max_episodes
        # 1. Dialogue memory
        self.dialogue = []
        self.dialogue_summary = []
        # 2. Spatial memory
        self.spatial = {
            "robot": {"position_m": [0.0, 0.0], "yaw_rad": 0.0, "lidar_clearance_m": None,
                      "phase": "IDLE", "paused": False,
                      "held_object_id": None, "verified_count": 0},
            "objects": [],
            "landmarks": [],
            "drop_zone": {"known": False, "xyz": None, "distance_m": None},
        }
        # 3. Episodic memory + coreference focus anchors
        self.episodes = []
        self.focus = {
            "last_mentioned_id": None,
            "last_acted_id": None,
            "held_object_id": None,
        }
        # 4. Execution memory
        self.execution = {
            "current_user_utterance": "",
            "last_tool_result": None,
            "turn_calls": [],
            "turn_steps": [],
            "turn_trace": [],
            "failed_tools_this_turn": set(),
            "turn_start_verified": 0,
            "pending_user_interrupt": False,
        }
        self._known_ids = set()
        self._zone_seen = False

    def add_user_message(self, text, interrupt=False):
        clean = text.strip()
        if not clean:
            return
        self.dialogue.append({"role": "user", "text": clean})
        self._trim_dialogue()
        self.execution["current_user_utterance"] = clean
        self.execution["turn_calls"] = []
        self.execution["turn_steps"] = []
        self.execution["turn_trace"] = []
        self.execution["failed_tools_this_turn"] = set()
        self.execution["turn_start_verified"] = int(self.spatial["robot"].get("verified_count", 0))
        self.execution["pending_user_interrupt"] = bool(interrupt)
        if interrupt:
            self.add_episode("user_interrupt", f"用户中途插入指令：{clean}")

    def add_assistant_message(self, text, focus_object_id=None):
        clean = (text or "").strip()
        if clean:
            self.dialogue.append({"role": "assistant", "text": clean})
            self._trim_dialogue()
        if isinstance(focus_object_id, int) and focus_object_id > 0:
            self.focus["last_mentioned_id"] = focus_object_id
        self.execution["pending_user_interrupt"] = False

    def _trim_dialogue(self):
        while len(self.dialogue) > self.max_dialogue_turns:
            old = self.dialogue.pop(0)
            tag = "用户" if old["role"] == "user" else "机器人"
            self.dialogue_summary.append(f"{tag}:{old['text'][:40]}")
            if len(self.dialogue_summary) > 6:
                self.dialogue_summary.pop(0)

    def add_episode(self, kind, detail):
        self.episodes.append({"t": round(time.time(), 1), "event": kind, "detail": detail})
        if len(self.episodes) > self.max_episodes:
            self.episodes.pop(0)

    def update_observation(self, obs):
        pos = obs.get("position_m") or [0.0, 0.0]
        held_id = obs.get("held_object_id")
        if held_id is None and obs.get("phase") == "HOLD":
            held_id = obs.get("target_id")
        self.spatial["robot"] = {
            "position_m": [round(float(pos[0]), 2), round(float(pos[1]), 2)],
            "yaw_rad": round(float(obs.get("yaw_rad", 0.0)), 3),
            "lidar_clearance_m": obs.get("lidar_clearance_m"),
            "phase": obs.get("phase", "IDLE"),
            "paused": bool(obs.get("paused", False)),
            "held_object_id": held_id,
            "verified_count": int(obs.get("verified", 0)),
        }
        self.focus["held_object_id"] = held_id

        # Build ranked spatial objects sorted by (first_seen, id)
        raw_cubes = obs.get("cubes")
        if raw_cubes is not None:
            confirmed = [
                q for q in raw_cubes
                if q.get("seen", 0) >= 2 and q.get("status") != "duplicate"
            ]
            confirmed.sort(key=lambda q: (q.get("first_seen", float(q["id"])), q["id"]))
            ranked = []
            for rank, q in enumerate(confirmed, 1):
                xyz = q.get("xyz") or [0.0, 0.0, 0.0]
                dist = math.hypot(float(xyz[0]) - float(pos[0]), float(xyz[1]) - float(pos[1]))
                item = {
                    "discovery_rank": rank,
                    "id": int(q["id"]),
                    "color": q.get("color", "unknown"),
                    "status": q.get("status", "available"),
                    "xyz": [round(float(v), 2) for v in xyz[:3]],
                    "distance_m": round(dist, 2),
                }
                ranked.append(item)
                if item["id"] not in self._known_ids:
                    self._known_ids.add(item["id"])
                    self.add_episode(
                        "discovered_object",
                        f"第{rank}次发现黄色方块 id={item['id']} 位于({item['xyz'][0]:.2f},{item['xyz'][1]:.2f}) 距机器人{item['distance_m']:.2f}m",
                    )
            self.spatial["objects"] = ranked

        zone = obs.get("zone")
        if zone is not None:
            known = bool(zone.get("seen", 0) >= 2 and zone.get("xyz"))
            zxyz = [round(float(v), 2) for v in zone["xyz"][:3]] if known else None
            zdist = (round(math.hypot(zxyz[0] - float(pos[0]), zxyz[1] - float(pos[1])), 2)
                     if known else None)
            self.spatial["drop_zone"] = {"known": known, "xyz": zxyz, "distance_m": zdist}
            if known and not self._zone_seen:
                self._zone_seen = True
                self.add_episode("discovered_zone", f"确认绿色回收区位于({zxyz[0]:.2f},{zxyz[1]:.2f})")
        elif "zone_known" in obs:
            self.spatial["drop_zone"]["known"] = bool(obs["zone_known"])

        raw_lms = obs.get("landmarks")
        if raw_lms is not None:
            confirmed_lm = [lm for lm in raw_lms if lm.get("seen", 0) >= 3 and lm.get("xyz")]
            confirmed_lm.sort(key=lambda lm: (lm.get("category", ""), lm.get("first_seen", 0.0), lm.get("id", "")))
            lms = []
            for lm in confirmed_lm:
                xyz = lm["xyz"]
                dist = math.hypot(float(xyz[0]) - float(pos[0]), float(xyz[1]) - float(pos[1]))
                lms.append({
                    "id": lm["id"],
                    "category": lm["category"],
                    "xyz": [round(float(v), 2) for v in xyz[:3]],
                    "distance_m": round(dist, 2),
                    "seen": int(lm.get("seen", 0)),
                })
            self.spatial["landmarks"] = lms

    def record_tool_call(self, tool, params, outcome=None):
        key = (tool, json.dumps(params, sort_keys=True, ensure_ascii=False))
        self.execution["turn_calls"].append(key)
        if "object_id" in params and isinstance(params["object_id"], int) and params["object_id"] > 0:
            self.focus["last_acted_id"] = params["object_id"]
            self.focus["last_mentioned_id"] = params["object_id"]
        if outcome is not None:
            display_outcome = outcome
            if tool == "explore_frontier" and outcome == "time_budget":
                display_outcome = "explored_25s_slice"
            elif outcome in ("navigation_failed", "failed") or str(outcome).startswith("rejected"):
                self.execution["failed_tools_this_turn"].add(key)
                if tool == "navigate_to":
                    self.execution["failed_tools_this_turn"].add(("navigate_to", "*"))
            self.execution["last_tool_result"] = {"tool": tool, "params": params, "outcome": display_outcome}
            step_no = len(self.execution["turn_steps"]) + 1
            self.execution["turn_steps"].append(f"step {step_no}: {tool}({params}) -> {display_outcome}")
            avail = [q["id"] for q in self.spatial["objects"] if q["status"] == "available"]
            dz_ok = self.spatial["drop_zone"]["known"]
            v_now = int(self.spatial["robot"].get("verified_count", 0)) - int(self.execution.get("turn_start_verified", 0))
            self.execution["turn_trace"].append({
                "call": f"已调用工具 {tool}({json.dumps(params, ensure_ascii=False)})",
                "obs": (
                    f"[工具执行反馈] {tool} -> {display_outcome}。"
                    f"此刻最新进度：可用黄色方块id={avail}，绿色区域已找到={dz_ok}，"
                    f"当前状态phase={self.spatial['robot']['phase']}，本轮已放入绿色区域={max(0, v_now)}件。"
                ),
            })
            self.add_episode("tool_result", f"{tool}({params}) -> {display_outcome}")

    def is_duplicate_call(self, tool, params):
        if tool == "explore_frontier":
            return False
        key = (tool, json.dumps(params, sort_keys=True, ensure_ascii=False))
        if (tool, "*") in self.execution["failed_tools_this_turn"] or key in self.execution["failed_tools_this_turn"]:
            return True
        return key in self.execution["turn_calls"]

    def status_summary(self):
        r = self.spatial["robot"]
        phase = r["phase"]
        held = r["held_object_id"]
        avail = [q["id"] for q in self.spatial["objects"] if q["status"] == "available"]
        dz = self.spatial["drop_zone"]
        zone_str = f"已确认位于{dz['xyz'][:2]}" if dz["known"] else "尚未发现"
        if phase == "HOLD":
            state_str = f"HOLD（正稳稳夹持着{held}号黄色方块，尚未放入绿色回收区）"
        else:
            state_str = f"{phase}（空爪）"
        all_found = (len(self.spatial["objects"]) >= 3 and dz["known"])
        if all_found:
            ready_hint = "场景内全部3个黄色方块和绿色回收区均已找齐（无需再调用 explore_frontier 或 scan_360）！"
            if phase == "IDLE" and avail:
                ready_hint += f"若仅需汇报请直接 intent='reply'；若需放到绿色区域请调用 recycle_object！"
        elif phase == "IDLE" and avail and dz["known"]:
            ready_hint = f"方块(id={avail})与绿色回收区均已找到，若任务需放到绿色区域请立即调用 recycle_object！"
        else:
            ready_hint = ""
        return (f"实时状态：{state_str}，位置={r['position_m']}，已核验回收={r['verified_count']}件，"
                f"已发现总方块={len(self.spatial['objects'])}个(可用id={avail})，绿色回收区={zone_str}。{ready_hint}")

    def format_perception_state(self, obs=None):
        """Compact, grounded live perception snapshot for free Perception-Decision ReAct."""
        r = self.spatial["robot"]
        objs = self.spatial["objects"]
        dz = self.spatial["drop_zone"]
        clr = r.get("lidar_clearance_m")
        if isinstance(clr, dict):
            clr_str = (
                f"前={clr.get('front', 0):.2f}m, 左={clr.get('left', 0):.2f}m, "
                f"右={clr.get('right', 0):.2f}m, 后={clr.get('back', 0):.2f}m"
                "（<0.45m表示该方向有墙或柱子阻挡）"
            )
        else:
            clr_str = "暂无激光雷达数据"
        lines = [
            f"[实时感知] 阶段={r['phase']} | 位置=({r['position_m'][0]:.2f}, {r['position_m'][1]:.2f})m "
            f"| 朝向={math.degrees(r.get('yaw_rad', 0.0)):.0f}° "
            f"| 持物={'正夹持' + str(r['held_object_id']) + '号方块' if r['held_object_id'] else '空爪'} "
            f"| 累计核验放入绿色区域={r['verified_count']}件",
            f"[四向激光雷达净空] {clr_str}",
        ]
        if objs:
            col_cn = {"yellow": "黄色", "red": "红色", "blue": "蓝色", "green": "绿色",
                      "orange": "橙色", "purple": "紫色", "white": "白色", "gray": "灰色", "black": "黑色"}
            parts = [
                f"{q['id']}号({col_cn.get(q.get('color', ''), '未知颜色')}, 第{q['discovery_rank']}次发现, "
                f"坐标({q['xyz'][0]:.2f},{q['xyz'][1]:.2f}), 距{q['distance_m']:.2f}m, 状态={q['status']})"
                for q in objs
            ]
            lines.append("[语义记忆-可抓取物体(深度几何检测)] " + "；".join(parts))
        else:
            lines.append("[语义记忆-可抓取物体(深度几何检测)] 尚未发现")
        if dz["known"] and dz["xyz"]:
            lines.append(f"[语义记忆-绿色回收区] 已确认 坐标=({dz['xyz'][0]:.2f},{dz['xyz'][1]:.2f}) 距{dz['distance_m']:.2f}m")
        else:
            lines.append("[语义记忆-绿色回收区] 尚未发现")
        lms = self.spatial.get("landmarks") or []
        if lms:
            cat_cn = {"pillar": "棕色大圆柱", "crate": "蓝灰障碍箱", "bench": "棕色长台"}
            by_cat = {}
            for lm in lms:
                by_cat.setdefault(lm["category"], []).append(lm)
            lm_parts = []
            for cat, items in by_cat.items():
                desc = "、".join(
                    f"{x['id']}({x['xyz'][0]:.2f},{x['xyz'][1]:.2f})距{x['distance_m']:.2f}m"
                    for x in items
                )
                lm_parts.append(f"{cat_cn.get(cat, cat)}({len(items)}个): {desc}")
            lines.append("[3D场景图-环境地标(已去重)] " + "；".join(lm_parts))
        else:
            lines.append("[3D场景图-环境地标(已去重)] 暂未建图到柱子或障碍箱")
        if obs and obs.get("options"):
            lines.append(f"[当前可抓取候选id] {sorted(int(k) for k in obs['options'])}")
        if self.episodes:
            recent = " -> ".join(ep["detail"] for ep in self.episodes[-8:])
            lines.append(f"[近期真实执行轨迹] {recent}")
        else:
            lines.append("[近期真实执行轨迹] 尚未执行过任何移动或操作")
        return "\n".join(lines)

    def format_qa_context(self):
        r = self.spatial["robot"]
        objs = self.spatial["objects"]
        dz = self.spatial["drop_zone"]
        lines = [
            "【我的真实工具能力（MCP 技能）】",
            "- 探索与感知：explore_frontier（自主探索未知房间）、scan_360（原地360°环视）、前置摄像头实时视觉看图（回答眼前有什么）。",
            "- 移动与导航：navigate_to(x, y)（Nav2 避障导航到指定地图坐标，也支持按当前朝向换算相对前进/后退）。",
            "- 抓取与回收：grasp_object（抓取指定黄色方块并保持夹持）、place_in_zone（把手中方块放入绿色回收区）、recycle_object（抓取并放入绿色区域）、cancel_task（中途取消当前动作）。",
            "- 只读查询：get_robot_state、get_task_progress、list_discoveries、get_object_info、get_drop_zone、observe_scene。",
            "",
            "【当前实时状态与空间记忆】",
            f"- 阶段={r['phase']}，位置=({r['position_m'][0]:.2f}, {r['position_m'][1]:.2f})，"
            f"朝向={math.degrees(r.get('yaw_rad', 0.0)):.0f}°，"
            f"持物={'正在夹持' + str(r['held_object_id']) + '号方块' if r['held_object_id'] else '空爪'}，"
            f"累计已核验放入绿色区域={r['verified_count']}件。",
        ]
        if objs:
            obj_desc = "；".join(
                f"第{q['discovery_rank']}次发现的{q['id']}号黄色方块位于({q['xyz'][0]:.2f},{q['xyz'][1]:.2f})距{q['distance_m']:.2f}m[{q['status']}]"
                for q in objs
            )
            lines.append(f"- 已知黄色方块（共{len(objs)}个）：{obj_desc}。")
        else:
            lines.append("- 已知黄色方块：0个（尚未发现）。")
        if dz["known"] and dz["xyz"]:
            lines.append(f"- 绿色回收区：已确认位于({dz['xyz'][0]:.2f},{dz['xyz'][1]:.2f})，距{dz['distance_m']:.2f}m。")
        else:
            lines.append("- 绿色回收区：尚未发现。")
        lines.append("")
        lines.append("【真实执行时间线（唯一事实依据，按先后顺序）】")
        if not self.episodes:
            lines.append("- 目前尚未执行过任何移动、探索、抓取或投放动作。")
        else:
            for idx, ep in enumerate(self.episodes[-16:], 1):
                lines.append(f"{idx}. {ep['detail']}")
        return "\n".join(lines)

    def honest_progress_report(self):
        r = self.spatial["robot"]
        n_obj = len(self.spatial["objects"])
        zone_str = "已找到" if self.spatial["drop_zone"]["known"] else "尚未找到"
        delivered_now = int(r["verified_count"]) - int(self.execution["turn_start_verified"])
        return (f"本轮已连续执行多步但任务尚未全部完成：目前已发现 {n_obj} 个黄色方块，"
                f"绿色回收区{zone_str}，本轮已完成投放 {delivered_now} 件（总计 {r['verified_count']} 件）。"
                f"你可以输入“继续”让我接着完成剩余步骤。")

    def build_messages(self, allowed_tools, tool_descriptions=None):
        verified_now = int(self.spatial["robot"].get("verified_count", 0))
        start_v = int(self.execution.get("turn_start_verified", 0))
        avail_ids = [q["id"] for q in self.spatial["objects"] if q["status"] == "available"]
        zone_ok = bool(self.spatial["drop_zone"]["known"])
        ready_ids = avail_ids if zone_ok else []
        packet = {
            "status_summary": self.status_summary(),
            "green_zone_found": zone_ok,
            "available_cube_ids": avail_ids,
            "can_recycle_now": bool(ready_ids),
            "turn_progress": {
                "user_request": self.execution["current_user_utterance"],
                "available_object_ids": avail_ids,
                "drop_zone_known": zone_ok,
                "ready_to_recycle_ids": ready_ids,
                "verified_before_turn": start_v,
                "verified_now": verified_now,
                "delivered_this_turn": max(0, verified_now - start_v),
                "steps_taken_this_turn": self.execution["turn_steps"][-8:],
            },
            "spatial": self.spatial,
            "focus": self.focus,
            "dialogue": self.dialogue,
            "dialogue_summary": self.dialogue_summary,
            "execution": {
                "last_tool_result": self.execution["last_tool_result"],
                "pending_user_interrupt": self.execution["pending_user_interrupt"],
            },
            "episodes": self.episodes[-8:],
            "allowed_tools": allowed_tools,
            "tool_usage_guide": {t: TOOL_HINTS.get(t, "") for t in allowed_tools},
        }
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
        ]

    @staticmethod
    def validate_decision(raw, allowed_tools, obs):
        intent = raw["intent"]
        tool = raw["tool"]
        focus_id = int(raw["focus_object_id"]) if isinstance(raw.get("focus_object_id"), int) else 0
        reply = str(raw.get("reply", "")).strip()

        if intent != "call_tool":
            return dict(intent=intent, tool="none", params={},
                        focus_object_id=focus_id if focus_id > 0 else None,
                        reply=reply or ("好的，我先保持当前状态等待你的下一步指令。" if intent == "wait_for_user" else "好的。"))

        if tool not in allowed_tools:
            raise ValueError(f"tool {tool!r} not in allowed_tools {allowed_tools}")

        params = {}
        if tool in ("grasp_object", "recycle_object", "get_object_info"):
            oid = raw.get("object_id")
            if type(oid) is not int or oid < 1:
                raise ValueError(f"{tool} requires positive integer object_id")
            params["object_id"] = oid
            if focus_id <= 0:
                focus_id = oid
        elif tool == "navigate_to":
            x, y = float(raw.get("x", 0.0)), float(raw.get("y", 0.0))
            if not (math.isfinite(x) and math.isfinite(y) and abs(x) <= 10 and abs(y) <= 10):
                raise ValueError("navigate_to coordinates out of bounds")
            params["x"], params["y"] = x, y

        return dict(intent="call_tool", tool=tool, params=params,
                    focus_object_id=focus_id if focus_id > 0 else None, reply=reply)
