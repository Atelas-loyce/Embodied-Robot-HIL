"""Local Ollama planner. Only validated semantic IDs cross the skill boundary."""
import json
import math
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .collection import Mission

MODEL = "qwen2.5vl:3b"
PLAN = dict(count=[0, 1, 2, 3], order=["nearest", "farthest", "any"],
            survey=[False, True])


def ask(prompt, fields):
    props = {k: {"enum": values, "type": {str:"string", int:"integer", bool:"boolean"}[type(values[0])]}
             for k, values in fields.items()}
    schema = dict(type="object", properties=props, required=list(props), additionalProperties=False)
    payload = dict(model=MODEL, prompt=prompt, stream=False, format=schema,
                   options=dict(temperature=0, num_predict=96, num_ctx=2048))
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                 json.dumps(payload).encode(), {"Content-Type":"application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=30) as res:
        answer = json.loads(json.load(res)["response"])
    if not isinstance(answer, dict) or answer.keys() != fields.keys() or any(
            type(answer[k]) != type(v[0]) or answer[k] not in v for k,v in fields.items()):
        raise ValueError("invalid tool response")
    return answer


def plan(text):
    if not text.strip() or len(text)>500:
        raise ValueError("请输入 1 至 500 字的回收指令")
    if re.search(r"不要|禁止|别回收|停止|取消|不回收", text):
        raise ValueError("请提供肯定的回收任务")
    result = ask("""解析黄色方块回收任务。count 是回收数量，全部或没指定数量填3，
只取一个填1，两个填2。非回收任务、其他物品、否定回收、超出3个填0。
order 最近优先 nearest，最远优先 farthest，未指定 any。
survey 只有明确要求找齐全部目标再抓才为 true，否则 false。
指令：""" + text, PLAN)
    # Explicit delivery constraints take priority over a small model's reading of survey counts.
    match = re.search(r"(?:回收|捡起|收集|抓取|拿走)[^，。；,]{0,14}?([一二两三四五六七八九十]|[0-9]+)个",text)
    if match and result["count"]:
        digit = match[1]
        result["count"] = int(digit) if digit.isascii() else {"一":1,"二":2,"两":2,"三":3}.get(digit,0)
    if "找齐" in text or "全部找到" in text:
        result["survey"]=True
    if "最远" in text:
        result["order"]="farthest"
    elif "最近" in text:
        result["order"]="nearest"
    if result["count"] not in (1,2,3):
        raise ValueError("仅支持回收 1 至 3 个黄色方块")
    return result


def choose(state):
    ranked = sorted(state["candidates"],key=state["candidates"].get)
    tools = ["explore_frontier"] + ranked
    if ranked:
        state = dict(state, nearest=ranked[0], farthest=ranked[-1])
    return ask("""选择一个工具。地垫未知、还需勘察或无可用目标时选择 explore_frontier。
若 order 是 nearest，复制 nearest 字段的工具名；若是 farthest，复制 farthest 字段。any 时自行选择可用目标。
recycle 包含导航、复核、抓取、返航和投放。""" +
               json.dumps(state, ensure_ascii=False), {"tool":tools})["tool"]


class AgentMission(Mission):
    def __init__(self, instruction, spec):
        super().__init__(spec["survey"])
        self.spec = spec
        self.limit = spec["count"]
        self.instruction = instruction
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = self.key = None
        self.next_query = 0
        self.last = "start"
        self.log("plan", instruction=instruction, model=MODEL, **spec)

    def log(self, event, **fields):
        print("[Agent] "+json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)

    def set(self, phase, goal=None):
        if phase in ("SEARCH","DONE") and self.target:
            self.last = dict(target=self.target["id"], phase=self.phase,
                             success=self.phase=="DROP" and self.target["status"]=="in_zone")
            self.log("result", **self.last)
            self.key = None
        super().set(phase, goal)

    def search(self, mem, pos, t):
        if t < self.until:
            return
        zone = bool(mem.zone and mem.zone["seen"]>=2)
        tracks = [q for q in mem.cubes if q["status"]=="available" and q["seen"]>=2
                  and not mem.inside(np.asarray(q["xyz"]))]
        if len(tracks)+len(self.delivered)>=3:
            self.ready = True
        eligible = {f"recycle_{q['id']}":q for q in tracks
                    if zone and self.ready and self.retry.get(q["id"],0)<=t}
        distances = {k:round(math.dist(pos[:2], q["xyz"][:2]),3) for k,q in eligible.items()}
        key = (zone, self.ready, tuple(eligible), len(tracks), self.seq)
        now = time.monotonic()
        if self.pending is None:
            if self.key==key or now < self.next_query:
                return
            state = dict(instruction=self.instruction, order=self.spec["order"],
                         remaining=self.limit-len(self.delivered), zone_known=zone,
                         tracks=len(tracks), need_survey=not self.ready,
                         candidates=distances, last_result=self.last)
            self.log("observation", **state)
            self.key = key
            self.next_query = now+1
            self.pending = self.pool.submit(choose,state)
            return
        if not self.pending.done():
            return
        future, self.pending = self.pending, None
        if self.key != key:
            self.key = None
            self.log("discard_stale")
            return
        try:
            tool = future.result()
        except Exception as exc:
            tool = None
            self.log("error", detail=repr(exc))
        order = self.spec["order"]
        preferred = (max if order=="farthest" else min)(distances, key=distances.get,
                                                         default="explore_frontier")
        if not eligible or tool not in eligible or (order!="any" and tool!=preferred):
            selected = preferred
        else:
            selected = tool
        self.log("action", proposed=tool, executed=selected,
                 source="ollama" if tool==selected else "fallback")
        if eligible:
            self.target = eligible[selected]
            self.set("PICK",self.target["xyz"])
