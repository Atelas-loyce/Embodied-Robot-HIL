"""Close two Gazebo wheel loops through the existing STM32 serial relay."""

import json
import math
from pathlib import Path
import socket
import struct
import time

from controller_manager_msgs.srv import ListControllers
import rclpy
from rclpy.clock import Clock as WallClock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
import yaml

from robot_hil_bridge.effort_watchdog import BRIDGE_EFFORT, CONTROLLER
from robot_hil_bridge.legacy_protocol import HEADER, StatusDecoder, crc
from robot_hil_bridge.motor import Motor, MotorParameters

WHEELS = ('left_wheel_joint', 'right_wheel_joint')
ZERO = (0.0, 0.0)
PERIOD = .04
LINK_LEASE = .10
SIM_LEASE = .18
TARGET_LEASE = .35


def encode_command(sequence, target, feedback):
    """Use the same wheel order, 50 counts per rad/s, and CRC as the bench."""
    left_target, right_target = target
    left_feedback, right_feedback = feedback
    body = struct.pack('<BBBhhhh', sequence, 1, 8, *(
        round(v * 50) for v in (left_target, right_target, left_feedback, right_feedback)
    ))
    return HEADER + body + struct.pack('<H', crc(body))


def wheel_feedback(message):
    indices = tuple(message.name.index(wheel) for wheel in WHEELS)
    return tuple(message.velocity[index] for index in indices)


def controllers_ready(controllers):
    active = {c.name: c for c in controllers if c.state == 'active'}
    if (not {'joint_state_broadcaster', CONTROLLER} <= active.keys()
            or 'diff_drive_controller' in active):
        return False
    return (
        set(active[CONTROLLER].claimed_interfaces) == {f'{wheel}/effort' for wheel in WHEELS}
        and all(interface.partition('/')[0] not in WHEELS
                for name, controller in active.items() if name != CONTROLLER
                for interface in controller.claimed_interfaces)
    )


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec / 1e9


class DualWheel(Node):
    def __init__(self):
        super().__init__('dual_wheel_hil')
        self.declare_parameter('port', 18766)
        self.declare_parameter('motor_config', '')
        config = Path(self.get_parameter('motor_config').value)
        parameters = MotorParameters(**yaml.safe_load(config.read_text()))
        self.motors = tuple(Motor(parameters) for _ in WHEELS)
        self.effort = self.create_publisher(
            Float64MultiArray, BRIDGE_EFFORT, 1)
        self.diagnostics = self.create_publisher(String, '/hil/dual/diagnostics', 10)
        self.create_subscription(Float64MultiArray, '/hil/dual/target_rad_s', self.on_target, 1)
        self.create_subscription(Clock, '/clock', self.on_clock, qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', self.on_joint, qos_profile_sensor_data)
        self.client = self.create_client(ListControllers, '/controller_manager/list_controllers')
        self.query = None
        self.query_at = self.checked_at = -math.inf
        self.controller_valid = False
        self.sim_time = self.last_step = None
        self.clock_at = self.joint_at = self.target_at = -math.inf
        self.joint_stamp = None
        self.speed = ZERO
        self.target = None
        self.sequence = 0
        self.tx = self.rx = self.unmatched = 0
        self.decoder = StatusDecoder()
        self.pending = {}
        self.reply = None
        self.last_reply_sent = -math.inf
        self.fault = None
        self.peer = None
        self.server = socket.socket()
        try:
            self.server.bind(('127.0.0.1', self.get_parameter('port').value))
            self.server.listen(1)
            self.server.setblocking(False)
        except OSError:
            self.server.close()
            raise
        steady = WallClock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(PERIOD, self.tick, clock=steady)
        self.create_timer(.005, self.receive, clock=steady)

    def on_target(self, message):
        if self.sensor_fault(time.monotonic()) or self.fault:
            self.target = None
            return
        pair = tuple(message.data)
        self.target = pair if len(pair) == 2 and all(
            math.isfinite(v) and abs(v) <= 4 for v in pair) else None
        self.target_at = time.monotonic()

    def on_clock(self, message):
        stamp = stamp_seconds(message.clock)
        if self.sim_time is not None and stamp < self.sim_time:
            self.joint_at = -math.inf
            self.inhibit()
        if stamp != self.sim_time:
            self.sim_time = stamp
            self.clock_at = time.monotonic()

    def on_joint(self, message):
        try:
            speed = wheel_feedback(message)
        except (ValueError, IndexError):
            self.joint_at = -math.inf
            return
        self.speed = speed
        self.joint_stamp = stamp_seconds(message.header.stamp)
        self.joint_at = time.monotonic()

    def poll(self, now):
        if self.query is not None and self.query.done():
            result = self.query.result()
            self.controller_valid = result is not None and controllers_ready(result.controller)
            self.checked_at = now
            self.query = None
        elif self.query is not None and now - self.query_at > 1:
            self.client.remove_pending_request(self.query)
            self.query = None
        if self.query is None and now - self.query_at >= .4 and self.client.service_is_ready():
            self.query = self.client.call_async(ListControllers.Request())
            self.query_at = now

    def inhibit(self):
        self.target = None
        self.pending.clear()
        self.reply = None

    def disconnect(self):
        self.peer.close()
        self.peer = None
        self.inhibit()

    def receive(self):
        now = time.monotonic()
        if self.peer is None:
            try:
                self.peer, _ = self.server.accept()
            except BlockingIOError:
                return
            self.peer.setblocking(False)
            self.decoder.buffer.clear()
            self.inhibit()
        try:
            stream = self.peer.recv(8192)
            if not stream:
                raise OSError('relay closed')
        except BlockingIOError:
            return
        except OSError:
            self.disconnect()
            return
        invalid = self.decoder.invalid_frames, self.decoder.crc_errors
        replies = self.decoder.feed(stream)
        if invalid != (self.decoder.invalid_frames, self.decoder.crc_errors):
            self.inhibit()
            return
        for status in replies:
            request = self.pending.pop(status.sequence, None)
            if request is None or not self.last_reply_sent < request[0] <= now:
                self.unmatched += 1
                continue
            sent, target = request
            if now - sent >= LINK_LEASE:
                self.unmatched += 1
                continue
            self.last_reply_sent = sent
            self.reply = status, target, now, (now - sent) * 1000
            self.rx += 1

    def sensor_fault(self, now):
        if self.peer is None:
            return 'relay_disconnected'
        if not self.controller_valid or now - self.checked_at > 1.25:
            return 'controller_ownership'
        if now - self.clock_at > SIM_LEASE:
            return 'clock_stale'
        if (now - self.joint_at > SIM_LEASE
                or abs(self.sim_time - self.joint_stamp) > SIM_LEASE):
            return 'joint_stale'
        if any(not math.isfinite(v) or abs(v) > 10 for v in self.speed):
            return 'wheel_speed_invalid'
        return None

    def send(self, now, target):
        self.pending = {k: v for k, v in self.pending.items() if now - v[0] < LINK_LEASE}
        try:
            self.peer.sendall(encode_command(self.sequence, target, self.speed))
        except OSError:
            self.disconnect()
            return False
        self.pending[self.sequence] = now, target
        self.sequence = (self.sequence + 1) % 256
        self.tx += 1
        return True

    def tick(self):
        now = time.monotonic()
        self.poll(now)
        fault = self.sensor_fault(now)
        fresh = self.reply is not None and now - self.reply[2] < LINK_LEASE
        if fault:
            self.inhibit()
        elif not fresh or not self.reply[0].active:
            fault = 'pwm_stale_or_inactive'
            self.target = None
        if now - self.target_at > TARGET_LEASE:
            self.target = None
        target = self.target
        if self.sensor_fault(now) is None and not self.send(now, target or ZERO):
            fault = 'relay_disconnected'
        elapsed = (self.sim_time - self.last_step
                   if self.sim_time is not None and self.last_step is not None else 0)
        self.last_step = self.sim_time
        enabled = (fault is None and target is not None and self.reply[1] == target
                   and 0 < elapsed <= .12)
        speed = tuple(v if math.isfinite(v) else 0.0 for v in self.speed)
        pwm = ([self.reply[0].pwm_left, self.reply[0].pwm_right]
               if fresh and self.reply is not None else None)
        duty = tuple(v / 1000 for v in pwm) if enabled else ZERO
        samples = tuple(motor.step(d, v, elapsed if enabled else PERIOD, enabled)
                        for motor, d, v in zip(self.motors, duty, speed))
        torque = [s.wheel_torque for s in samples]
        self.effort.publish(Float64MultiArray(data=[now, *torque]))
        if self.fault != fault:
            self.get_logger().info(f'Drive state: {fault or "ready"}')
            self.fault = fault
        self.diagnostics.publish(String(data=json.dumps({
            'wall_s': now, 'sim_s': self.sim_time, 'target_rad_s': self.target,
            'speed_rad_s': speed, 'pwm_counts': pwm, 'enabled': enabled,
            'current_a': [s.current for s in samples], 'torque_nm': torque,
            'rtt_ms': self.reply[3] if fresh and self.reply is not None else None,
            'tx': self.tx, 'rx': self.rx, 'unmatched': self.unmatched,
            'crc_errors': self.decoder.crc_errors,
            'invalid_frames': self.decoder.invalid_frames, 'fault': fault,
        }, allow_nan=False)))

    def close(self):
        if self.peer is not None:
            self.disconnect()
        self.server.close()


def main():
    rclpy.init()
    node = None
    try:
        node = DualWheel()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.effort.publish(Float64MultiArray(data=[time.monotonic(), *ZERO]))
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
