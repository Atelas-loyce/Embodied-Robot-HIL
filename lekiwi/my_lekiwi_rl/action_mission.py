"""SIL-only skill executor. The physics thread owns mission transitions."""
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from .collection import Mission
from .agent_tools import list_discoveries
from .robot_snapshot import DEFAULT


class ActionMission(Mission):
    def __init__(self, instruction, spec, conversational=False, script=None):
        super().__init__(spec["survey"])
        self.spec, self.instruction = spec, instruction
        self.conversational = bool(conversational)
        self.script = script
        self.limit = spec["count"]
        self.phase = "IDLE"
        self.result = self.active = self.locked = None
        self.deadline = self.next_poll = 0
        self.options = {}
        self.dir = DEFAULT.parent / self.session
        self.child = None

    def start(self):
        root = Path(__file__).resolve().parents[1]
        self.dir.mkdir(parents=True, exist_ok=False)
        if self.conversational:
            print("[Chat] session", self.session, flush=True)
            if self.script:
                cmd = [str(root / ".venv/Scripts/python.exe"), "-u", "-m",
                       "my_lekiwi_rl.chat_agent", "--session", self.session, "--script", str(self.script)]
                backend = os.getenv("LEKIWI_CHAT_BACKEND")
                if backend:
                    cmd.extend(["--backend", backend])
                self.child = subprocess.Popen(cmd, cwd=root)
            else:
                print(f"[Chat] 请在另一个终端运行: .\\.venv\\Scripts\\python.exe -m my_lekiwi_rl.chat_agent --session {self.session}", flush=True)
            return
        print("[ReAct] session", self.session, flush=True)
        self.child = subprocess.Popen([str(root / ".venv/Scripts/python.exe"), "-u", "-m",
            "my_lekiwi_rl.react", self.session], cwd=root)

    def stop(self):
        if self.child:
            try:
                self.child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.child.terminate()
                self.child.wait()

    def telemetry(self):
        held = self.target["id"] if self.phase == "HOLD" and self.target else None
        return dict(seq=self.seq, instruction=self.instruction, spec=self.spec,
                    conversational=self.conversational, held_object_id=held,
                    options=self.options, active=self.active, result=self.result)

    def finish(self, status, phase="IDLE"):
        self.result = dict(command=self.active, status=status, stage=self.phase,
                           verified=len(self.delivered))
        print("[Skill]", json.dumps(self.result), flush=True)
        self.active = None
        self.options = {}
        if phase != "HOLD":
            self.target = None
        super().set(phase)

    def set(self, phase, goal=None):
        if phase in ("DONE", "SEARCH"):
            success = self.phase == "DROP" and self.target and self.target["status"] == "in_zone"
            next_phase = "IDLE" if self.conversational else ("DONE" if phase == "DONE" else "IDLE")
            self.finish("delivered" if success else "failed", next_phase)
        elif phase == "CLEAR" and self.active and self.active["tool"] == "grasp_object":
            self.finish("grasped", "HOLD")
        else:
            super().set(phase, goal)

    def reply(self, msg, t):
        if self.phase in ("SCAN", "GOTO"):
            if msg and msg.get("session") == self.session and msg.get("seq") == self.seq:
                self.finish("completed" if msg.get("ok") else "navigation_failed")
        else:
            super().reply(msg, t)

    def search(self, mem, pos, t):
        # SEARCH delegates frontier navigation to the ROS explorer only.
        pass

    def candidates(self, mem, pos, t):
        found = list_discoveries(mem.cubes)
        cubes = [q for q in mem.cubes if q["seen"] >= 2 and q["status"] == "available"
                 and not mem.inside(np.asarray(q["xyz"]))]
        if self.conversational:
            if t < self.until:
                return {}
            cubes = [q for q in cubes if self.retry.get(q["id"], 0) <= t]
            cubes.sort(key=lambda q: math.dist(pos[:2], q["xyz"][:2]))
            return {q["id"]: q for q in cubes}
        self.ready |= len(cubes) + len(self.delivered) >= 3
        if not self.ready or not mem.zone or mem.zone["seen"] < 2 or t < self.until:
            return {}
        order = self.spec["order"]
        if order == "first_seen" and found:
            self.locked = self.locked or found[0]["id"]
            cubes = [q for q in cubes if q["id"] == self.locked]
        cubes = [q for q in cubes if self.retry.get(q["id"], 0) <= t]
        cubes.sort(key=lambda q: math.dist(pos[:2], q["xyz"][:2]), reverse=order == "farthest")
        return {q["id"]: q for q in (cubes if order == "any" else cubes[:1])}

    def execute(self, cmd, mem, pos, t):
        name = cmd["tool"]
        if name == "cancel_task":
            if self.phase not in ("SCAN", "GOTO", "SEARCH", "PICK", "ALIGN"):
                return False
            self.finish("cancelled", "IDLE" if self.conversational else "CANCELLED")
            return True
        if self.phase == "HOLD":
            if name != "place_in_zone" or not mem.zone or mem.zone.get("seen", 0) < 2:
                return False
            self.active = cmd
            self.until = t + 6
            self.set("CLEAR", mem.zone["xyz"])
            return True
        if self.phase != "IDLE":
            return False
        if name in ("recycle_object", "grasp_object"):
            if self.conversational and name == "recycle_object" and (not mem.zone or mem.zone.get("seen", 0) < 2):
                return False
            key = cmd.get("object_id")
            eligible = self.candidates(mem, pos, t)
            if type(key) is not int or key not in eligible:
                return False
            self.target = eligible[key]
            phase, goal = "PICK", self.target["xyz"]
        elif name == "navigate_to":
            goal = [cmd.get("x"), cmd.get("y")]
            if not all(type(x) in (int, float) and abs(x) <= 10 for x in goal):
                return False
            phase = "GOTO"
        elif name in ("scan_360", "explore_frontier"):
            phase, goal = ("SCAN" if name == "scan_360" else "SEARCH"), None
            self.before = self.signature(mem)
        else:
            return False
        self.active = cmd
        self.deadline = t + {"SEARCH": 25, "SCAN": 60}.get(phase, 100)
        super().set(phase, goal)
        return True

    @staticmethod
    def signature(mem):
        return (len(list_discoveries(mem.cubes)), bool(mem.zone and mem.zone["seen"] >= 2))

    def tick(self, mem, pos, t):
        if self.phase == "SEARCH" and self.signature(mem) != self.before:
            self.finish("new_observation")
        if self.phase in ("SEARCH", "SCAN", "GOTO", "PICK") and t > self.deadline:
            if self.phase == "PICK":
                self.failure(t)
            else:
                self.finish("time_budget")
        if time.monotonic() < self.next_poll:
            return
        self.next_poll = time.monotonic() + .1
        self.options = {str(i): q["xyz"][:2] for i,q in self.candidates(mem,pos,t).items()} if self.phase == "IDLE" else {}
        file = self.dir / f"{self.seq}.json"
        if not file.exists():
            return
        try:
            cmd = json.loads(file.read_text(encoding="utf8"))
            file.unlink()
        except (OSError, ValueError):
            return
        if not isinstance(cmd, dict) or not isinstance(cmd.get("tool"), str) or type(cmd.get("sent")) not in (float, int):
            return
        if cmd.get("session") != self.session or cmd.get("seq") != self.seq or not 0 <= time.time()-cmd["sent"] < 4:
            return
        if not self.execute(cmd, mem, pos, t):
            self.result = dict(command=cmd, status="rejected", stage=self.phase)
            if self.phase == "IDLE":
                self.seq += 1
