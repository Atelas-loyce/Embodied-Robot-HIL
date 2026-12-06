#!/usr/bin/env bash
set -euo pipefail

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
report_root="$workspace/diagnostics"
mkdir -p -- "$report_root"
stamp=$(date +'%Y%m%dT%H%M%S%z')
report=$(mktemp -d -- "$report_root/${stamp}-XXXXXX")
ros_logs=${ROS_LOG_DIR:-${ROS_HOME:-$HOME/.ros}/log}

{
    date --iso-8601=seconds
    printf 'ROS_DISTRO=%s\nROS_DOMAIN_ID=%s\nROS_LOG_DIR=%s\n' \
        "${ROS_DISTRO:-unset}" "${ROS_DOMAIN_ID:-unset}" "$ros_logs"
    bash "$workspace/scripts/robot_status.sh" || printf 'Status script exited with %s\n' "$?"
} > "$report/status.txt" 2>&1

{
    if [[ -d $ros_logs ]]; then
        printf 'Recent ROS logs from %s (last 48 hours)\n' "$ros_logs"
        find "$ros_logs" -type f -name '*.log' -mmin -2880 -print0 |
            xargs -0 -r grep -nHiE '\[(ERROR|WARN|FATAL)\]|Failed to bring up|Failed to change state|Robot to stop|Ignoring the source|invalid source|resulting plan has 0 poses' |
            tail -n 2000 || true
    else
        printf 'ROS log directory not found: %s\n' "$ros_logs"
    fi
} > "$report/ros_warnings_and_errors.txt"

if [[ -d $ros_logs ]]; then
    find "$ros_logs" -type f -mmin -2880 \( -name 'collision_monitor*.log' \
        -o -name 'planner_server*.log' -o -name 'controller_server*.log' \) -print0 |
        xargs -0 -r grep -nHiE '\[(ERROR|WARN|FATAL)\]|stop|timeout|timed out|extrapolation|invalid source|plan has 0 poses' |
        tail -n 1000 > "$report/nav2_incidents.txt" || true
else
    printf 'ROS log directory not found: %s\n' "$ros_logs" > "$report/nav2_incidents.txt"
fi

printf 'Diagnostics saved to %s\n' "$report"
