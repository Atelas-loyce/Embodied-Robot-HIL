"""Opt-in telemetry. Never wait for disk I/O in the physics loop."""
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

DEFAULT = Path(__file__).resolve().parents[1] / ".robot" / "state.json"


class Publisher:
    def __init__(self, path=DEFAULT):
        self.path = path
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.next_time = 0
        self.warned = False

    def publish(self, mission, memory, pos, paused, final=False, yaw=0.0, clearance=None):
        now = time.monotonic()
        if not final and (now < self.next_time or (self.future and not self.future.done())):
            return
        self.next_time = now + .2
        state = dict(session=mission.session, timestamp=time.time(), closed=final,
                     phase=mission.phase, paused=bool(paused), frame_id="odom",
                     position_m=list(map(float, pos[:2])), yaw_rad=round(float(yaw), 4),
                     lidar_clearance_m=clearance,
                     attempt=mission.attempt,
                     verified=len(mission.delivered), limit=mission.limit,
                     target_id=mission.target["id"] if mission.target else None,
                     zone=memory.zone, cubes=memory.cubes,
                     landmarks=getattr(memory, "landmarks", []))
        if hasattr(mission, "telemetry"):
            state["react"] = mission.telemetry()
        try:
            payload = json.dumps(state, allow_nan=False)
        except (TypeError, ValueError) as exc:
            self.warn(exc)
            return
        self.future = self.pool.submit(self.write, payload)

    def warn(self, exc):
        if not self.warned:
            print("Telemetry unavailable:", exc, file=sys.stderr)
            self.warned = True

    def write(self, payload):
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(payload, encoding="utf8")
            # Windows may temporarily deny replacement while an MCP reader holds the file.
            for delay in (.005, .01, .02, .04, .08):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError:
                    time.sleep(delay)
            os.replace(tmp, self.path)
        except OSError as exc:
            self.warn(exc)

    def close(self):
        self.pool.shutdown()


def read_view(path=DEFAULT):
    last_exc = None
    for delay in (0.0, .005, .01, .02, .04, .08):
        if delay:
            time.sleep(delay)
        try:
            state = json.loads(path.read_text(encoding="utf8"))
            age = time.time() - state["timestamp"]
            if not 0 <= age <= 5 or state["closed"]:
                raise RuntimeError("session ended or snapshot stale")
            state["age_s"] = round(age, 3)
            return state
        except (PermissionError, FileNotFoundError, json.JSONDecodeError) as exc:
            last_exc = exc
            continue
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("no valid snapshot; start simulation with --mcp-state") from exc
    raise RuntimeError("no valid snapshot; start simulation with --mcp-state") from last_exc
