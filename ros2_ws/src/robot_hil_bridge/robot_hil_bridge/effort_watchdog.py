"""Own the Gazebo effort topic and revoke stale bridge commands on wall time."""

import math
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

CONTROLLER = 'dual_effort_controller'
BRIDGE_EFFORT = '/hil/dual/bridge_effort'
LEASE = .12
ZERO = (0., 0.)


def validated_effort(data, now):
    if len(data) != 3:
        return ZERO
    stamp, left, right = data
    if not 0 <= now - stamp < LEASE:
        return ZERO
    if any(not math.isfinite(value) or abs(value) > .75 for value in (left, right)):
        return ZERO
    return left, right


class EffortWatchdog(Node):
    def __init__(self):
        super().__init__('dual_effort_watchdog')
        self.command = ()
        self.publisher = self.create_publisher(
            Float64MultiArray, f'/{CONTROLLER}/commands', 1)
        self.create_subscription(Float64MultiArray, BRIDGE_EFFORT, self.receive, 1)
        self.create_timer(.02, self.publish, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def receive(self, message):
        self.command = tuple(message.data)

    def publish(self):
        torque = validated_effort(self.command, time.monotonic())
        self.publisher.publish(Float64MultiArray(data=torque))


def main():
    rclpy.init()
    node = EffortWatchdog()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.publisher.publish(Float64MultiArray(data=ZERO))
        node.destroy_node()
        rclpy.try_shutdown()
