"""Connect real STM32 PI to the simulated left wheel through the legacy link."""

import json
import math
from pathlib import Path
import socket
import time

from controller_manager_msgs.srv import ListControllers
import rclpy
from rclpy.clock import Clock as RclClock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String
import yaml

from robot_hil_bridge.legacy_bench import wheel_command
from robot_hil_bridge.legacy_protocol import StatusDecoder
from robot_hil_bridge.motor import Motor, MotorParameters


class SingleWheel(Node):
    PERIOD = .04
    SERIAL_LEASE = .10
    SIM_LEASE = .18
    TARGET_LEASE = .35

    def __init__(self):
        super().__init__('single_wheel_hil')
        self.declare_parameter('port', 18765)
        self.declare_parameter('motor_config', '')
        config = Path(self.get_parameter('motor_config').value)
        self.motor = Motor(MotorParameters(**yaml.safe_load(config.read_text())))
        self.server = socket.socket()
        self.server.bind(('127.0.0.1', self.get_parameter('port').value))
        self.server.listen(1)
        self.server.setblocking(False)
        self.peer = None
        self.reset_link()
        self.tx = self.rx = self.unmatched = 0
        self.last_clock = self.last_joint = self.checked_at = -math.inf
        self.sim_s = self.previous_step_s = None
        self.target = None
        self.target_at = -math.inf
        self.speed = 0.0
        self.measured_effort = None
        self.joint_stamp = None
        self.controllers_ok = False
        self.query = None
        self.last_query = -math.inf
        self.fault = None
        self.publisher = self.create_publisher(
            Float64MultiArray, '/left_effort_controller/commands', 1)
        self.diagnostics = self.create_publisher(String, '/hil/diagnostics', 10)
        self.create_subscription(Float64, '/hil/left_target_rad_s', self.on_target, 1)
        self.create_subscription(Clock, '/clock', self.on_clock, qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', self.on_joint, qos_profile_sensor_data)
        self.client = self.create_client(ListControllers, '/controller_manager/list_controllers')
        steady = RclClock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(self.PERIOD, self.step, clock=steady)
        self.create_timer(.005, self.receive, clock=steady)
        self.get_logger().info('Waiting for Windows COM relay and safe controller state.')

    def reset_link(self):
        self.decoder = StatusDecoder()
        self.pending = {}
        self.sequence = 0
        self.reply = None
        self.reply_at = -math.inf
        self.latest_sent = -math.inf
        self.rtt = None
        self.serial_invalid = False

    def on_clock(self, message):
        stamp = message.clock.sec + message.clock.nanosec / 1e9
        if self.sim_s is not None and stamp < self.sim_s:
            self.last_joint = -math.inf
            self.target = None
        if stamp != self.sim_s:
            self.sim_s = stamp
            self.last_clock = time.monotonic()

    def on_joint(self, message):
        try:
            index = message.name.index('left_wheel_joint')
            speed = message.velocity[index]
        except (ValueError, IndexError):
            return
        self.measured_effort = (
            message.effort[index] if len(message.effort) > index
            and math.isfinite(message.effort[index]) else None
        )
        self.speed = speed
        self.joint_stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
        self.last_joint = time.monotonic()

    def on_target(self, message):
        self.target_at = time.monotonic()
        self.target = message.data if math.isfinite(message.data) and abs(message.data) <= 4 else None

    def poll_controllers(self, now):
        if self.query is not None and self.query.done():
            result = self.query.result()
            states = {c.name: c for c in result.controller} if result else {}
            active = {name for name, c in states.items() if c.state == 'active'}
            controller = states.get('left_effort_controller')
            self.controllers_ok = (
                {'joint_state_broadcaster', 'left_effort_controller'} <= active
                and 'diff_drive_controller' not in active
                and set(controller.claimed_interfaces) == {'left_wheel_joint/effort'}
                and all(not any(i.startswith(('left_wheel_joint/', 'right_wheel_joint/'))
                                for i in states[name].claimed_interfaces)
                        for name in active - {'left_effort_controller'})
            )
            self.checked_at = now
            self.query = None
        elif self.query is not None and now - self.last_query > 1:
            self.client.remove_pending_request(self.query)
            self.query = None
        if self.query is None and now - self.last_query >= .4 and self.client.service_is_ready():
            self.query = self.client.call_async(ListControllers.Request())
            self.last_query = now

    def receive(self):
        now = time.monotonic()
        if self.peer is None:
            try:
                self.peer, _ = self.server.accept()
            except BlockingIOError:
                return
            self.peer.setblocking(False)
            self.reset_link()
            self.target = None
        try:
            data = self.peer.recv(8192)
            if not data:
                raise OSError('relay disconnected')
        except BlockingIOError:
            return
        except OSError:
            self.disconnect()
            return
        invalid_count = self.decoder.invalid_frames
        replies = self.decoder.feed(data)
        if self.decoder.invalid_frames != invalid_count:
            self.serial_invalid = True
            self.reply_at = -math.inf
            self.target = None
            return
        for reply in replies:
            sent = self.pending.pop(reply.sequence, None)
            if sent is None or sent <= self.latest_sent or now - sent >= self.SERIAL_LEASE:
                self.unmatched += 1
                continue
            self.reply, self.reply_at, self.latest_sent = reply, now, sent
            self.serial_invalid = False
            self.rtt = (now - sent) * 1000
            self.rx += 1

    def disconnect(self):
        self.peer.close()
        self.peer = None
        self.reply_at = -math.inf
        self.target = None
        self.get_logger().warning('Serial relay disconnected; drive inhibited.')

    def data_fault(self, now):
        if self.peer is None:
            return 'relay_disconnected'
        if not self.controllers_ok or now - self.checked_at > 1.25:
            return 'controller_ownership'
        if self.sim_s is None or now - self.last_clock > self.SIM_LEASE:
            return 'clock_stale'
        if (self.joint_stamp is None or now - self.last_joint > self.SIM_LEASE
                or abs(self.sim_s - self.joint_stamp) > self.SIM_LEASE):
            return 'joint_stale'
        if not math.isfinite(self.speed) or abs(self.speed) > 10:
            return 'wheel_speed_invalid'
        return None

    def send(self, now, target):
        self.pending = {seq: when for seq, when in self.pending.items()
                        if now - when < self.SERIAL_LEASE}
        try:
            self.peer.sendall(wheel_command(self.sequence, target, self.speed))
        except (OSError, ValueError):
            self.disconnect()
            return
        self.pending[self.sequence] = now
        self.sequence = (self.sequence + 1) % 256
        self.tx += 1

    def step(self):
        now = time.monotonic()
        self.poll_controllers(now)
        fault = self.data_fault(now)
        if fault or now - self.target_at > self.TARGET_LEASE:
            self.target = None
        target = self.target
        if fault is None:
            # Neutral probes keep the legacy link measurable while waiting for a test command.
            self.send(now, target if target is not None else 0.0)
        if self.peer is None:
            fault = 'relay_disconnected'
        fresh = self.reply is not None and now - self.reply_at < self.SERIAL_LEASE
        if not fault and self.serial_invalid:
            fault = 'invalid_serial_frame'
        if not fault and not fresh:
            fault = 'pwm_stale'
        elif not fault and not self.reply.active:
            fault = 'mcu_inactive'
        if fault:
            self.target = None
        dt = (self.sim_s - self.previous_step_s
              if self.previous_step_s is not None and self.sim_s is not None else 0)
        self.previous_step_s = self.sim_s
        enabled = fault is None and target is not None and 0 < dt <= .12
        speed = self.speed if math.isfinite(self.speed) else 0.0
        duty = self.reply.pwm_left / 1000 if enabled else 0.0
        sample = self.motor.step(duty, speed, dt if enabled else self.PERIOD, enabled)
        self.publisher.publish(Float64MultiArray(data=[sample.wheel_torque]))
        if fault != self.fault:
            self.get_logger().info(f'Drive state: {fault or "ready"}')
            self.fault = fault
        report = {
            'wall_s': now, 'sim_s': self.sim_s, 'target_rad_s': self.target,
            'speed_rad_s': speed, 'duty': sample.duty, 'voltage_v': sample.voltage,
            'current_a': sample.current, 'torque_nm': sample.wheel_torque,
            'gazebo_effort_nm': self.measured_effort,
            'rtt_ms': self.rtt if fresh else None, 'tx': self.tx, 'rx': self.rx,
            'unmatched': self.unmatched, 'crc_errors': self.decoder.crc_errors,
            'invalid_frames': self.decoder.invalid_frames, 'fault': fault,
        }
        self.diagnostics.publish(String(data=json.dumps(report, allow_nan=False)))

    def close(self):
        if self.peer is not None:
            self.peer.close()
        self.server.close()


def main():
    rclpy.init()
    node = None
    try:
        node = SingleWheel()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.publisher.publish(Float64MultiArray(data=[0.0]))
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
