"""Bounded observe / act / observe loop. Runs in the MCP environment."""
import asyncio
import json
import sys
import time

from .mcp_client import connect
from .ollama_api import ask
from .robot_snapshot import DEFAULT


def log(event, **data):
    print("[ReAct]", json.dumps(dict(event=event, **data), ensure_ascii=False), flush=True)


async def call(client, name, params):
    reply = await client.call_tool(name, params)
    if reply.isError:
        raise ValueError(reply.content[0].text)
    return json.loads(reply.content[0].text)


def choices(obs, used):
    actions = {}
    if obs["phase"] == "HOLD":
        actions["place_in_zone"] = {}
    elif obs["phase"] == "IDLE":
        for i in obs["options"]:
            for name in ("recycle_object", "grasp_object"):
                actions[f"{name}_{i}"] = dict(object_id=int(i))
        if not obs["options"]:
            actions["explore_frontier"] = {}
            if not obs["result"] or obs["result"]["command"]["tool"] != "scan_360":
                actions["scan_360"] = {}
    for name in ("list_discoveries", "get_drop_zone", "get_robot_state", "get_task_progress"):
        if name not in used:
            actions[name] = {}
    return actions


def decide(obs, history, menu, descriptions):
    prompt = """你是移动回收机器人。根据原始任务、工具结果选择下一步，只选给定菜单中的一个。
有目标时优先执行动作。若要求分步抓取再放，先 grasp_object，持有后 place_in_zone；
一般回收优先 recycle_object。无候选时选择探索或扫描。不要重复无效操作。
菜单中的数字后缀代表可选目标编号。"""
    facts = {k:obs[k] for k in ("instruction","spec","verified","phase","tracks","zone_known","options")}
    prompt += json.dumps(dict(state=facts, history=history[-4:], tools=descriptions), ensure_ascii=False)
    return ask(prompt, {"tool": list(menu)})["tool"]


async def run(session):
    path = DEFAULT.parent / session / "state.json"
    async with connect(path, actions=session) as client:
        registry = {t.name:t for t in (await client.list_tools()).tools}
        history, used = [], set()
        request = None
        steps = 0
        last_signal = time.monotonic()
        while True:
            await asyncio.sleep(.25)
            try:
                obs = await call(client, "observe_scene", {})
            except ValueError as exc:
                if path.exists():
                    final = json.loads(path.read_text(encoding="utf8"))
                    if final.get("closed") and final["session"] == session:
                        log("closed", verified=final["verified"], phase=final["phase"])
                        return
                if time.monotonic() - last_signal < 30:
                    continue
                log("unavailable", detail=str(exc))
                return
            last_signal = time.monotonic()
            if obs["paused"]:
                continue
            if obs["phase"] == "CANCELLED":
                log("cancelled")
                return
            if request:
                result = obs["result"]
                if result and result["command"] and result["command"]["id"] == request:
                    history.append(dict(tool=result["command"]["tool"], outcome=result["status"],
                                        stage=result["stage"], verified=obs["verified"]))
                    log("result", **history[-1])
                    request = None
                    used.clear()
                elif obs["active"] or time.monotonic() < ack_until:
                    continue
                else:
                    log("missing_ack")
                    return
            if obs["phase"] == "DONE":
                log("done", verified=obs["verified"])
                return
            if obs["phase"] not in ("IDLE", "HOLD"):
                continue
            if steps >= 36 or (steps >= 32 and obs["phase"] != "HOLD"):
                log("step_limit")
                return
            menu = choices(obs, used)
            names = {key:key.rsplit("_",1)[0] if "object_id" in args else key for key,args in menu.items()}
            desc = {key:registry[name].description for key,name in names.items()}
            log("observation", phase=obs["phase"], verified=obs["verified"], available=list(menu))
            try:
                selected = await asyncio.to_thread(decide, obs, history, menu, desc)
            except (OSError, ValueError, KeyError) as exc:
                log("model_error", detail=str(exc))
                return
            steps += 1
            name, params = names[selected], menu[selected].copy()
            if not registry[name].annotations or not registry[name].annotations.readOnlyHint:
                params["seq"] = obs["seq"]
            log("call", tool=name, arguments=params, source="ollama")
            try:
                result = await call(client, name, params)
            except ValueError as exc:
                log("rejected", detail=str(exc))
                history.append(dict(tool=name, outcome="rejected"))
                continue
            if "accepted_for_review" in result:
                request = result["accepted_for_review"]
                ack_until = time.monotonic()+5
            else:
                used.add(name)
                history.append(dict(tool=name, observation=str(result)[:400]))
                log("read", **history[-1])


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))
