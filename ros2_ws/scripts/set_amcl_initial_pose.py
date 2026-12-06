#!/usr/bin/env python3
"""Set an explicit map pose using a scan timestamp with a buffered odometry transform."""

import argparse
import math
import sys
import time

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


def timestamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def require_active_amcl(node):
    state = node.create_client(GetState, '/amcl/get_state')
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        if not state.wait_for_service(timeout_sec=0.5):
            continue
        request = state.call_async(GetState.Request())
        rclpy.spin_until_future_complete(node, request, timeout_sec=2.0)
        if request.done() and request.result() is not None:
            current = request.result().current_state
            if current.id == State.PRIMARY_STATE_ACTIVE:
                return
            raise RuntimeError(f'AMCL lifecycle state is {current.label}. Wait for localization startup.')
        state.remove_pending_request(request)
    raise RuntimeError('No lifecycle state response from /amcl/get_state within 12 seconds.')


def set_initial_pose(node, x, y, yaw):
    require_active_amcl(node)
    deadline = time.monotonic() + 12.0
    buffer = Buffer(node=node)
    listener = TransformListener(buffer, node)
    publisher = node.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
    pose_stamp = 0
    scan_stamp = None
    confirmation_stamp = None

    def on_pose(message):
        nonlocal pose_stamp
        pose_stamp = timestamp_ns(message.header.stamp)

    def on_scan(message):
        nonlocal scan_stamp
        scan_stamp = message.header.stamp

    node.create_subscription(
        PoseWithCovarianceStamped, '/amcl_pose', on_pose,
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if confirmation_stamp is not None:
            if (pose_stamp >= confirmation_stamp
                    and buffer.can_transform('map', 'base_link', Time())):
                print(f'AMCL initialized at a requested map pose of ({x:.3f}, {y:.3f}, {yaw:.3f} rad).')
                return
            continue
        if publisher.get_subscription_count() == 0 or scan_stamp is None:
            continue
        stamp = timestamp_ns(scan_stamp)
        age = node.get_clock().now().nanoseconds - stamp
        if stamp <= 0 or not 0 <= age <= 500_000_000:
            continue
        if not buffer.can_transform('odom', 'base_link', Time.from_msg(scan_stamp)):
            continue
        message = PoseWithCovarianceStamped()
        message.header.frame_id = 'map'
        message.header.stamp = scan_stamp
        message.pose.pose.position.x = x
        message.pose.pose.position.y = y
        message.pose.pose.orientation.z = math.sin(yaw / 2.0)
        message.pose.pose.orientation.w = math.cos(yaw / 2.0)
        message.pose.covariance[0] = message.pose.covariance[7] = 0.12 ** 2
        message.pose.covariance[35] = 0.10 ** 2
        confirmation_stamp = max(stamp, pose_stamp + 1)
        publisher.publish(message)

    if confirmation_stamp is None:
        raise RuntimeError('Could not obtain a recent scan with odom -> base_link TF and an /initialpose subscriber.')
    raise RuntimeError('No fresh /amcl_pose with a usable map -> base_link transform after initialization.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('x', type=float, help='Map x in meters')
    parser.add_argument('y', type=float, help='Map y in meters')
    parser.add_argument('yaw', type=float, help='Map yaw in radians')
    args = parser.parse_args()
    if not all(math.isfinite(value) for value in (args.x, args.y, args.yaw)):
        parser.error('Pose values must be finite.')
    rclpy.init(args=[])
    node = rclpy.create_node(
        'set_amcl_initial_pose',
        parameter_overrides=[Parameter('use_sim_time', value=True)],
    )
    try:
        set_initial_pose(node, args.x, args.y, args.yaw)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
