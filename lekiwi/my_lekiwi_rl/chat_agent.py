"""V0.5.0 True Perception-Decision Unified ReAct Agent (Basalt 35B / Ollama 7B + MCP).

No hardcoded intent classifier or state-machine router:
Every step gives the VLM/LLM live multimodal perception (front camera JPEG +
pose (x, y, yaw) + 4-sector LiDAR clearance + semantic memory + real tool results)
and lets the model itself reason, call tools, recover from failures, and converse.

Interactive:
    .venv/Scripts/python.exe -m my_lekiwi_rl.chat_agent --backend basalt
    .venv/Scripts/python.exe -m my_lekiwi_rl.chat_agent --backend ollama
Scripted SIL test:
    .venv/Scripts/python.exe -m my_lekiwi_rl.chat_agent --session <id> --script turns.json
"""
import argparse
import asyncio
import json
import math
from pathlib import Path
import sys
import threading
import time

from .context_manager import ContextManager
from .llm_backend import detect_backend, react_step
from .mcp_client import connect
from .robot_snapshot import DEFAULT


CANCELLABLE = ("SCAN", "GOTO", "SEARCH", "PICK", "ALIGN")

SYSTEM_PROMPT = """你是 LeKiwi 移动操作机器人（三轮全向底盘 + SO-ARM 机械臂 + 前置 RGB-D 摄像头 + 360° 激光雷达 + Nav2 导航 + PPO 抓取策略）。
你正在与用户进行持续多轮对话，并直接控制真实仿真机器人。

每一步你都会收到：
1. 最新的实时前置摄像头画面（如有）；
2. `[实时感知]`：当前阶段 phase、地图坐标 (x, y)、朝向 yaw、是否持物、累计核验放入绿色区域件数；
3. `[四向激光雷达净空]`：前/左/右/后四个方向的真实障碍物距离（<0.45m 表示该方向贴近墙或柱子）；
4. `[语义记忆]`与`[3D场景图-环境地标]`：已去重登记的黄色方块（含首次发现序号、id、坐标、距离、状态）、绿色回收区坐标，以及通过 RGB-D 建图并去重的环境地标（棕色大圆柱 `pillar`、蓝灰障碍箱 `crate`、棕色长台 `bench` 及其 3D 坐标和距离）；
5. 真实的工具执行历史与返回结果。

核心行为准则（请自主思考并遵守）：
1. **感知与决策一体化**：
   - 先结合当前画面、位姿、四向激光雷达净空和记忆，判断“要完成用户要求还缺什么信息/条件”。
   - 若某方向激光雷达净空明显小于要求移动的距离（例如左侧净空 0.35m 却要左移 0.5m），你可以先告知用户该方向被墙/柱子挡住，或先向空旷方向微调绕行，不要盲目撞墙。
   - 若用户问房间里有几个大圆柱/障碍箱、它们在哪，请依据 `[3D场景图-环境地标(已去重)]` 如实计数与报坐标（若尚未巡视完整个房间可先调用 `explore_frontier` 巡视建图）。
   - 若用户要求走到某根柱子或障碍箱前面，请根据地标的 `(x, y)` 坐标，计算**向机器人方向退后约 0.55~0.65 米的安全空地坐标**传给 `navigate_to`（不要把障碍物圆心直接传给 `navigate_to`，否则会撞障失败）。
   - 若用户问“你眼前有什么/用摄像头看看”，直接结合前置摄像头画面与传感器事实如实描述，不要回复“机器人空闲中”。
2. **完整执行多步任务，不要半途而废**：
   - 只要用户的任务尚未完成（例如要求“找一个物块放进绿色区域”，但方块或绿色区域还没找齐，或 `verified` 尚未增加），就继续调用工具推进，直到真正完成或确认受阻。
   - `explore_frontier` 每次探索一个约 25 秒的时间片，返回 `time_budget` 或 `new_observation` 表示本片探索结束但房间可能还没找完，如果仍缺少方块或绿色区域，请继续调用 `explore_frontier`。
   - 独立抓取（如“把它拿起来”）使用 `grasp_object(object_id)`，抓稳后会停在 `HOLD` 等待用户下一条指令；用户说“先拿着别放”时不要调用 `place_in_zone`，直接回复保持夹持；用户说“放到绿色区域”时调用 `place_in_zone`。
   - 需要“找并放进绿色区域”且方块与绿色区域都已知时，可直接调用 `recycle_object(object_id)`；若某方块失败，可换另一个可用方块或重新探索。
3. **绝对诚实，严禁编造**：
   - 没调用工具就绝不能说“我刚刚移动了/已经抓起来了/已经放进去了”。
   - 只能依据真实工具返回值（`outcome`、`verified`、实时坐标）汇报进度和回答历史回顾问题。
   - 回答简洁、自然，使用中文。"""


def build_tool_specs(obs: dict) -> list[dict]:
    """Build OpenAI/Ollama-compatible tool schemas filtered only by physical safety legality."""
    phase = obs.get("phase", "IDLE")
    tools = []

    def add(name: str, desc: str, props: dict | None = None, required: list[str] | None = None):
        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": props or {},
                    "required": required or [],
                },
            },
        })

    if phase == "HOLD":
        if obs.get("zone_known"):
            add("place_in_zone", "将当前夹持的黄色方块运回绿色回收区放下并核验。")
        return tools

    if phase == "IDLE":
        add("explore_frontier", "自主前沿探索未知房间（单次约25秒分片），用于寻找黄色方块和绿色回收区。")
        add("scan_360", "在周围有旋转空间时原地360度环视扫描。")
        add(
            "move_relative",
            "按机器人当前朝向相对移动一段距离（底层自动换算为2D地图坐标并由Nav2避障执行）。移动前请参考四向激光雷达净空。",
            props={
                "direction": {
                    "type": "string",
                    "enum": ["forward", "backward", "left", "right"],
                    "description": "相对机器人当前朝向的移动方向：forward(前)、backward(后)、left(左)、right(右)",
                },
                "distance_m": {
                    "type": "number",
                    "description": "移动距离（米，正数，范围0.15~1.2；约1步=0.25m，2步=0.5m）",
                },
            },
            required=["direction", "distance_m"],
        )
        add(
            "navigate_to",
            "使用Nav2避障导航到指定odom地图坐标(x, y)。仅在已知明确目标坐标时使用。",
            props={
                "x": {"type": "number", "description": "目标x坐标（米）"},
                "y": {"type": "number", "description": "目标y坐标（米）"},
            },
            required=["x", "y"],
        )
        opts = sorted(int(k) for k in (obs.get("options") or {}))
        if opts:
            add(
                "grasp_object",
                f"接近并抓取指定黄色方块，抓稳后进入HOLD状态保持夹持等待下一步指令。当前可选object_id={opts}。",
                props={"object_id": {"type": "integer", "enum": opts, "description": "目标黄色方块id"}},
                required=["object_id"],
            )
            if obs.get("zone_known"):
                add(
                    "recycle_object",
                    f"一体完成接近、抓取指定黄色方块、运回绿色回收区放下并核验。当前可选object_id={opts}。",
                    props={"object_id": {"type": "integer", "enum": opts, "description": "目标黄色方块id"}},
                    required=["object_id"],
                )
        return tools

    if phase in CANCELLABLE:
        add("cancel_task", "取消当前正在进行的导航或探索任务，回到IDLE状态。")
    return tools


def log(event, **data):
    print("[Chat]", json.dumps(dict(event=event, **data), ensure_ascii=False), flush=True)


async def call_mcp(client, name, params):
    reply = await client.call_tool(name, params)
    if reply.isError:
        raise ValueError(reply.content[0].text)
    return json.loads(reply.content[0].text)


async def observe_with_retry(client, retries=24, delay=0.5):
    last_exc = None
    for i in range(retries):
        try:
            return await call_mcp(client, "observe_scene", {})
        except ValueError as exc:
            last_exc = exc
            if i + 1 < retries:
                await asyncio.sleep(delay)
    raise last_exc


def start_stdin_reader(loop, queue):
    def worker():
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                loop.call_soon_threadsafe(queue.put_nowait, None)
                break
            text = line.strip()
            if text:
                loop.call_soon_threadsafe(queue.put_nowait, text)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return t


def load_script(path):
    raw = Path(path).read_text(encoding="utf8").strip()
    if raw.startswith("["):
        items = json.loads(raw)
        return [item if isinstance(item, dict) else {"text": str(item)} for item in items]
    return [{"text": line.strip()} for line in raw.splitlines() if line.strip()]


def _trim_history(history: list[dict], max_items: int = 28) -> list[dict]:
    if len(history) <= max_items:
        return history
    keep = history[-max_items:]
    # Avoid starting trimmed history with an orphan tool message
    while keep and keep[0].get("role") == "tool":
        keep.pop(0)
    return keep


async def run_chat(
    session,
    script_path=None,
    snapshot=None,
    max_steps_per_turn=20,
    backend="auto",
    model=None,
):
    snapshot = Path(snapshot) if snapshot else (DEFAULT.parent / session / "state.json")
    backend_name, detected_model = detect_backend(backend)
    model_name = model or detected_model

    cm = ContextManager()
    loop = asyncio.get_running_loop()
    inbox = asyncio.Queue()
    script_turns = load_script(script_path) if script_path else None
    script_idx = 0
    if script_turns is None:
        start_stdin_reader(loop, inbox)

    history: list[dict] = []

    async with connect(snapshot, session) as client:
        deadline = time.monotonic() + 20.0
        obs = None
        while time.monotonic() < deadline:
            try:
                obs = await call_mcp(client, "observe_scene", {})
                break
            except ValueError:
                await asyncio.sleep(0.25)
        if obs is None:
            log("unavailable", detail="observe_scene timeout")
            return 1

        # Wait briefly for first camera frame if simulation just started
        cam_wait = time.monotonic() + 2.5
        while not obs.get("camera_path") and time.monotonic() < cam_wait:
            await asyncio.sleep(0.25)
            try:
                obs = await observe_with_retry(client, retries=2)
            except ValueError:
                break

        cm.update_observation(obs)
        log("ready", session=session, phase=obs["phase"], backend=backend_name, model=model_name)
        if script_turns is None:
            print(
                f"已连接 LeKiwi 感知-决策一体化对话模式 [{backend_name}: {model_name}]！"
                "直接输入中文指令（输入 exit/quit 退出）。",
                flush=True,
            )

        pending_interrupt = None

        async def next_user_turn():
            nonlocal script_idx, pending_interrupt
            if pending_interrupt is not None:
                msg = pending_interrupt
                pending_interrupt = None
                return msg, True
            if script_turns is not None:
                if script_idx >= len(script_turns):
                    return None, False
                item = script_turns[script_idx]
                script_idx += 1
                return item["text"], False
            print("\n用户 > ", end="", flush=True)
            msg = await inbox.get()
            if msg is None or msg.lower() in ("exit", "quit", "退出"):
                return None, False
            return msg, False

        async def execute_mcp_action(tool_name: str, mcp_params: dict, obs_now: dict):
            nonlocal pending_interrupt, script_idx
            submit_params = dict(mcp_params, seq=obs_now["seq"])
            log("call", tool=tool_name, arguments=submit_params)
            try:
                ack = await call_mcp(client, tool_name, submit_params)
            except ValueError as exc:
                cm.record_tool_call(tool_name, mcp_params, outcome=f"rejected:{exc}")
                log("rejected", tool=tool_name, detail=str(exc))
                return obs_now, f"rejected:{exc}", False

            req_id = ack["accepted_for_review"]
            ack_until = time.monotonic() + 6.0
            next_script_interrupt = None
            if script_turns is not None and script_idx < len(script_turns):
                nxt = script_turns[script_idx]
                if "interrupt_after_s" in nxt:
                    next_script_interrupt = (time.monotonic() + float(nxt["interrupt_after_s"]), nxt["text"])

            outcome = None
            cur_obs = obs_now
            while True:
                await asyncio.sleep(0.25)
                try:
                    cur_obs = await observe_with_retry(client)
                except ValueError as exc:
                    log("closed_during_action", detail=str(exc))
                    return cur_obs, "session_closed", True
                cm.update_observation(cur_obs)

                interrupt_msg = None
                if script_turns is None and not inbox.empty():
                    interrupt_msg = inbox.get_nowait()
                elif next_script_interrupt and time.monotonic() >= next_script_interrupt[0]:
                    interrupt_msg = next_script_interrupt[1]
                    script_idx += 1
                    next_script_interrupt = None

                if interrupt_msg is not None:
                    if interrupt_msg.lower() in ("exit", "quit", "退出"):
                        if cur_obs["phase"] in CANCELLABLE:
                            try:
                                await call_mcp(client, "cancel_task", {"seq": cur_obs["seq"]})
                            except ValueError:
                                pass
                        log("session_end", verified=cur_obs["verified"])
                        return cur_obs, "exit", True
                    pending_interrupt = interrupt_msg
                    log("interrupt_received", text=interrupt_msg, phase=cur_obs["phase"])
                    if cur_obs["phase"] in CANCELLABLE:
                        try:
                            await call_mcp(client, "cancel_task", {"seq": cur_obs["seq"]})
                            log("cancel_sent", seq=cur_obs["seq"])
                        except ValueError as exc:
                            log("cancel_rejected", detail=str(exc))

                res = cur_obs.get("result")
                if res and res.get("command") and res["command"].get("id") == req_id:
                    outcome = res["status"]
                    break
                if not cur_obs.get("active") and cur_obs["phase"] in ("IDLE", "HOLD") and time.monotonic() >= ack_until:
                    outcome = "missing_ack"
                    break

            cm.record_tool_call(tool_name, mcp_params, outcome=outcome)
            log("result", tool=tool_name, params=mcp_params, outcome=outcome,
                phase=cur_obs["phase"], verified=cur_obs["verified"])
            return cur_obs, outcome, False

        while True:
            user_text, is_interrupt = await next_user_turn()
            if user_text is None:
                log("session_end", verified=cm.spatial["robot"]["verified_count"])
                return 0

            log("user", text=user_text, interrupt=is_interrupt)
            cm.add_user_message(user_text, interrupt=is_interrupt)

            try:
                obs = await observe_with_retry(client)
            except ValueError as exc:
                log("unavailable", detail=str(exc))
                return 0
            cm.update_observation(obs)

            turn_prefix = "【用户中途插话】" if is_interrupt else "【用户指令】"
            user_content = f"{turn_prefix}{user_text}\n\n{cm.format_perception_state(obs)}"
            history.append({"role": "user", "content": user_content})
            history = _trim_history(history)

            turn_yaw0 = float(obs.get("yaw_rad", 0.0))

            for step in range(max_steps_per_turn):
                try:
                    obs = await observe_with_retry(client)
                except ValueError as exc:
                    log("unavailable", detail=str(exc))
                    return 0
                cm.update_observation(obs)
                if obs["paused"]:
                    await asyncio.sleep(0.25)
                    continue

                tools = build_tool_specs(obs)
                cam_path = obs.get("camera_path")
                if cam_path and not Path(cam_path).exists():
                    cam_path = None
                msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + history

                try:
                    resp = await asyncio.to_thread(
                        react_step, msgs, tools, backend_name, model_name, cam_path
                    )
                except Exception as exc:
                    log("llm_error", backend=backend_name, detail=str(exc))
                    msg = f"模型推理出错（{exc}），请确认 {backend_name} 服务正常运行后再试。"
                    cm.add_assistant_message(msg)
                    print(f"机器人 > {msg}", flush=True)
                    break

                thought = resp["thought"]
                content = resp["content"]
                tool_calls = resp["tool_calls"]
                log(
                    "react",
                    step=step + 1,
                    thought=thought[:200],
                    tools=[tc["name"] for tc in tool_calls],
                    reply=content[:200],
                )

                if not tool_calls:
                    reply = content or cm.honest_progress_report()
                    history.append({"role": "assistant", "content": reply})
                    history = _trim_history(history)
                    cm.add_assistant_message(reply)
                    print(f"机器人 > {reply}", flush=True)
                    break

                # Record assistant tool_calls turn in conversation history
                oai_calls = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                    }
                    for tc in tool_calls
                ]
                history.append({"role": "assistant", "content": content or "", "tool_calls": oai_calls})

                should_exit = False
                for tc in tool_calls:
                    tname = tc["name"]
                    targs = dict(tc["arguments"] or {})
                    try:
                        obs = await observe_with_retry(client)
                    except ValueError as exc:
                        log("unavailable", detail=str(exc))
                        return 0
                    cm.update_observation(obs)

                    if tname == "move_relative":
                        direction = str(targs.get("direction") or "forward").lower()
                        if direction not in ("forward", "backward", "left", "right"):
                            outcome = f"rejected:invalid direction {direction}"
                            obs_after = obs
                        else:
                            dist = round(max(0.15, min(1.2, abs(float(targs.get("distance_m") or 0.4)))), 2)
                            cx, cy = float(obs["position_m"][0]), float(obs["position_m"][1])
                            if direction == "forward":
                                dx, dy = dist * math.cos(turn_yaw0), dist * math.sin(turn_yaw0)
                            elif direction == "backward":
                                dx, dy = -dist * math.cos(turn_yaw0), -dist * math.sin(turn_yaw0)
                            elif direction == "left":
                                dx, dy = -dist * math.sin(turn_yaw0), dist * math.cos(turn_yaw0)
                            else:
                                dx, dy = dist * math.sin(turn_yaw0), -dist * math.cos(turn_yaw0)
                            tx, ty = round(cx + dx, 2), round(cy + dy, 2)
                            obs_after, outcome, should_exit = await execute_mcp_action(
                                "navigate_to", {"x": tx, "y": ty}, obs
                            )
                    elif tname in ("explore_frontier", "scan_360", "place_in_zone", "cancel_task"):
                        obs_after, outcome, should_exit = await execute_mcp_action(tname, {}, obs)
                    elif tname == "navigate_to":
                        if "x" not in targs or "y" not in targs:
                            obs_after, outcome = obs, "rejected:missing x or y"
                        else:
                            obs_after, outcome, should_exit = await execute_mcp_action(
                                "navigate_to",
                                {"x": round(float(targs["x"]), 2), "y": round(float(targs["y"]), 2)},
                                obs,
                            )
                    elif tname in ("grasp_object", "recycle_object"):
                        oid = targs.get("object_id")
                        if not isinstance(oid, int):
                            try:
                                oid = int(oid)
                            except (TypeError, ValueError):
                                oid = None
                        if oid is None:
                            obs_after, outcome = obs, "rejected:missing object_id"
                        else:
                            obs_after, outcome, should_exit = await execute_mcp_action(
                                tname, {"object_id": oid}, obs
                            )
                    else:
                        obs_after, outcome = obs, f"rejected:unknown tool {tname}"

                    if should_exit:
                        return 0

                    obs = obs_after
                    cm.update_observation(obs)
                    tool_feedback = (
                        f"工具 {tname}({json.dumps(targs, ensure_ascii=False)}) 执行结果={outcome}\n"
                        f"{cm.format_perception_state(obs)}"
                    )
                    history.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tname,
                        "content": tool_feedback,
                    })
                    history = _trim_history(history)

                    if pending_interrupt is not None:
                        break
                if pending_interrupt is not None:
                    break
            else:
                summary = cm.honest_progress_report()
                history.append({"role": "assistant", "content": summary})
                cm.add_assistant_message(summary)
                print(f"机器人 > {summary}", flush=True)


def _latest_active_session():
    root = DEFAULT.parent
    if not root.exists():
        return None, None
    best = None
    for state_file in root.glob("*/state.json"):
        try:
            data = json.loads(state_file.read_text(encoding="utf8"))
            if data.get("closed"):
                continue
            age = time.time() - float(data.get("timestamp", 0.0))
            if 0 <= age <= 5 and "react" in data and data.get("session"):
                cand = (float(data["timestamp"]), data["session"], state_file)
                if best is None or cand[0] > best[0]:
                    best = cand
        except (OSError, ValueError, TypeError):
            continue
    return (best[1], best[2]) if best else (None, None)


def main():
    parser = argparse.ArgumentParser(description="LeKiwi V0.5.0 Perception-Decision Unified ReAct Client")
    parser.add_argument("--session", help="32-hex active SIL session id (auto-detects latest if omitted)")
    parser.add_argument("--snapshot", type=Path, help="Path to session state.json")
    parser.add_argument("--script", help="Optional JSON/text file of scripted turns for automated SIL")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--backend", choices=["auto", "basalt", "ollama"], default="auto",
                        help="LLM backend: auto (prefer Basalt if running, else Ollama), basalt, or ollama")
    parser.add_argument("--model", help="Override model name")
    args = parser.parse_args()
    session = args.session
    snap = args.snapshot
    if not session:
        wait_until = time.monotonic() + 25.0
        while time.monotonic() < wait_until:
            session, detected_snap = _latest_active_session()
            if session:
                break
            time.sleep(0.5)
        if not session:
            print("未找到运行中的 --chat 仿真会话！请先运行 .\\run_chat.ps1 或指定 --session。", file=sys.stderr)
            raise SystemExit(1)
        snap = snap or detected_snap
    snap = snap or (DEFAULT.parent / session / "state.json")
    raise SystemExit(
        asyncio.run(
            run_chat(session, args.script, snap, args.max_steps, args.backend, args.model)
        )
    )


if __name__ == "__main__":
    main()
