#!/usr/bin/env bash
set -e
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd "$(dirname "$0")"
pids=()
cleanup() {
    trap - EXIT INT TERM
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
NAV_PARAMS="$(python3 ./my_lekiwi_rl/patrol_shape.py)"
python3 ros2_mujoco_bridge.py & pids+=($!)
ros2 launch slam_toolbox online_async_launch.py use_sim_time:=false & pids+=($!)
ros2 launch nav2_bringup navigation_launch.py params_file:="$NAV_PARAMS" use_sim_time:=false & pids+=($!)
python3 -u my_lekiwi_rl/ros2_frontier_explorer.py & pids+=($!)
core=("${pids[@]}")
if [[ "${LEKIWI_NO_RVIZ:-0}" != 1 ]]; then
    rviz2 -d /opt/ros/jazzy/share/nav2_bringup/rviz/nav2_default_view.rviz & pids+=($!)
fi
wait -n "${core[@]}"
