#!/usr/bin/env bash
set -euo pipefail

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if ! command -v ros2 >/dev/null; then
    echo 'Source /opt/ros/jazzy/setup.bash before starting localization.' >&2
    exit 1
fi
map="$workspace/maps/inspection_map.yaml"
params="$workspace/config/nav2_params.yaml"
for file in "$map" "$params"; do
    if [[ ! -r $file ]]; then
        printf 'Localization resource is unavailable: %s\n' "$file" >&2
        exit 1
    fi
done
if ! nodes=$(timeout --kill-after=2s 8s ros2 node list --no-daemon --spin-time 2); then
    echo 'Could not check the ROS graph for existing localization publishers.' >&2
    exit 1
fi
if grep -Eq '/(slam_toolbox|amcl|map_server|lifecycle_manager_localization)$' <<< "$nodes"; then
    echo 'Stop the existing SLAM or localization process before starting AMCL.' >&2
    exit 1
fi
exec ros2 launch nav2_bringup localization_launch.py \
    "map:=$map" "params_file:=$params" use_sim_time:=true autostart:=true \
    use_composition:=False
