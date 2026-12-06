"""Route parsing and state transitions independent of the ROS executor."""

from dataclasses import dataclass, field
import math
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Waypoint:
    name: str
    x: float
    y: float
    yaw: float
    frame_id: str


def load_waypoints(path):
    try:
        document = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f'Cannot read route {path}: {exc}') from exc
    entries = document.get('waypoints') if isinstance(document, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError('Route must contain a nonempty waypoints list.')

    waypoints = []
    seen = set()
    for i, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            raise ValueError(f'Waypoint {i} must be a mapping.')
        name = entry.get('name')
        frame = entry.get('frame_id', 'map')
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f'Waypoint {i} has no valid name.')
        name = name.strip()
        if name in seen:
            raise ValueError(f'Duplicate waypoint name: {name}.')
        if not isinstance(frame, str) or not frame or frame.startswith('/') or any(
                char.isspace() for char in frame):
            raise ValueError(f'Waypoint {name} has an invalid TF frame_id.')
        values = []
        for key in ('x', 'y', 'yaw'):
            value = entry.get(key)
            try:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError()
                values.append(float(value))
            except (ValueError, OverflowError):
                raise ValueError(f'Waypoint {name}: {key} must be a finite number.') from None
        waypoints.append(Waypoint(name, *values, frame))
        seen.add(name)
    return tuple(waypoints)


def yaw_quaternion(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


@dataclass
class Mission:
    state: str = 'IDLE'
    waypoints: tuple[Waypoint, ...] = ()
    index: int = 0
    cancel_requested: bool = False
    feedback: dict = field(default_factory=dict)
    error: str = ''

    @property
    def current(self):
        return self.waypoints[self.index] if self.waypoints else None

    def start(self, waypoints):
        if self.state == 'RUNNING':
            raise ValueError('A patrol is already running.')
        if not waypoints:
            raise ValueError('No waypoints to execute.')
        self.state = 'RUNNING'
        self.waypoints = waypoints
        self.index = 0
        self.cancel_requested = False
        self.feedback = {}
        self.error = ''

    def request_cancel(self):
        if self.state != 'RUNNING':
            raise ValueError('No patrol is running.')
        if self.cancel_requested:
            raise ValueError('Cancellation is already pending.')
        self.cancel_requested = True

    def arrive(self):
        if self.cancel_requested:
            self.finish('CANCELED')
        elif self.index + 1 == len(self.waypoints):
            self.finish('SUCCEEDED')
        else:
            self.index += 1
            self.feedback = {}
            return True
        return False

    def finish(self, state, error=''):
        self.state = state
        self.error = error

    def snapshot(self):
        return {
            'state': self.state,
            'waypoint_name': self.current.name if self.current else None,
            'waypoint_index': self.index + 1 if self.current else None,
            'waypoint_count': len(self.waypoints),
            'cancel_requested': self.cancel_requested,
            'navigation_feedback': self.feedback,
            'error': self.error or None,
        }
