#!/usr/bin/env bash
# Run from any directory after sourcing the ROS 2 Jazzy environment.
set -uo pipefail

check_timeout=${ROBOT_CHECK_TIMEOUT:-5}
if ! [[ $check_timeout =~ ^[1-9][0-9]{0,2}$ ]]; then
    echo 'ROBOT_CHECK_TIMEOUT must be an integer from 1 to 999 seconds' >&2
    exit 2
fi
if ! command -v ros2 >/dev/null || ! command -v python3 >/dev/null; then
    echo 'Source /opt/ros/jazzy/setup.bash before running this script.' >&2
    exit 2
fi

run_check() {
    local label=$1 result
    shift
    printf '\n=== %s ===\n' "$label"
    timeout --kill-after=2s "${check_timeout}s" "$@"
    result=$?
    case $result in
        0) ;;
        124|137) printf 'Timed out after %s s: %s\n' "$check_timeout" "$label" ;;
        *) printf 'Unavailable or failed (exit %s): %s\n' "$result" "$label" ;;
    esac
}

run_check 'ROS 2 nodes' ros2 node list
for topic in /clock /scan /diff_drive_controller/odom; do
    run_check "$topic endpoints" ros2 topic info -v "$topic"
done

run_check 'Scan timestamp and simulation clock' python3 - "$check_timeout" <<'PY'
import sys
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan

rclpy.init()
node = rclpy.create_node('robot_status_scan_probe')
samples = {}
ages = []

def on_clock(message):
    samples['clock'] = (message.clock.sec * 10**9 + message.clock.nanosec,
                        time.monotonic())

def on_scan(message):
    stamp = message.header.stamp
    samples['scan'] = (stamp.sec * 10**9 + stamp.nanosec, message.header.frame_id)
    if 'clock' in samples:
        clock, received = samples['clock']
        if time.monotonic() - received < 0.5:
            ages.append((clock - samples['scan'][0]) / 10**9)

try:
    node.create_subscription(Clock, '/clock', on_clock, qos_profile_sensor_data)
    node.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    deadline = time.monotonic() + int(sys.argv[1]) * 0.65
    while time.monotonic() < deadline and len(ages) < 10:
        try:
            rclpy.spin_once(node, timeout_sec=0.1)
        except (ExternalShutdownException, KeyboardInterrupt):
            break
    for name in ('clock', 'scan'):
        if name not in samples:
            print(f'No /{name} message received in the sampling window.')
    if 'clock' in samples:
        print(f"Latest ROS simulation time (ns): {samples['clock'][0]}")
    if 'scan' in samples:
        stamp, frame = samples['scan']
        print(f'Latest scan timestamp (ns): {stamp}, frame: {frame}')
    if ages:
        print(f'/clock - scan stamp (s), paired at receipt: latest={ages[-1]:+.6f}, '
              f'min={min(ages):+.6f}, max={max(ages):+.6f}, samples={len(ages)}')
    else:
        print('No scan could be paired with a recently received /clock message.')
finally:
    node.destroy_node()
    rclpy.try_shutdown()
PY

run_check 'ros2_control controllers (including joint_state_broadcaster)' \
    ros2 control list_controllers -c /controller_manager
for node in map_server amcl planner_server controller_server smoother_server \
    behavior_server bt_navigator waypoint_follower velocity_smoother \
    collision_monitor route_server docking_server; do
    run_check "/$node lifecycle state" ros2 lifecycle get "/$node"
done

for frames in 'map odom' 'odom base_link' 'base_link lidar_link'; do
    read -r parent child <<< "$frames"
    printf '\n=== %s -> %s ===\n' "$parent" "$child"
    transform=$(timeout --kill-after=2s "${check_timeout}s" \
        ros2 run tf2_ros tf2_echo "$parent" "$child" 2>&1)
    printf '%s\n' "$transform"
    if ! [[ $transform == *"At time "* ]]; then
        printf 'Transform unavailable within %s s: %s -> %s\n' "$check_timeout" "$parent" "$child"
    fi
done

run_check 'Navigation actions' ros2 action list -t
for action in /navigate_to_pose /navigate_through_poses; do
    run_check "$action endpoints" ros2 action info "$action"
    run_check "$action goal status" ros2 topic echo --once "${action}/_action/status" \
        action_msgs/msg/GoalStatusArray --qos-durability transient_local \
        --qos-reliability reliable
done
for topic in /cmd_vel_nav /cmd_vel_smoothed /diff_drive_controller/cmd_vel; do
    run_check "$topic type and publishers/subscribers" ros2 topic info -v "$topic"
done
