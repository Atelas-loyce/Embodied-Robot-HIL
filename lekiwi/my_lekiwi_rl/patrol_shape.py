"""Conservative 2-D cruise envelope in base_link metres, +X forward."""
import math
import json
from pathlib import Path

# ARM_HOME and Jaw=0.8. Include wheels, jaw pads and forward wrist camera.
FOOTPRINT = [[.42,.09],[.15,.215],[-.09,.215],[-.215,.115],
             [-.215,-.115],[-.09,-.215],[.15,-.215],[.42,-.09]]
TRANSIT_RADIUS = .31  # global corridors only; local MPPI still checks the arm polygon
SWEEP_RADIUS = math.ceil(100*max(math.hypot(*p) for p in FOOTPRINT))/100


def build():
    import yaml
    from ament_index_python.packages import get_package_share_directory
    src = Path(get_package_share_directory("nav2_bringup"))/"params/nav2_params.yaml"
    config = yaml.safe_load(src.read_text())
    def costmap(key):
        return config[key][key]['ros__parameters']
    local = costmap('local_costmap')
    local.pop('robot_radius', None)
    local.update(footprint=json.dumps(FOOTPRINT), footprint_padding=0.0)
    # Do not clear observed obstacles inside the added safety margin.
    local['voxel_layer']['footprint_clearing_enabled'] = False
    global_map = costmap('global_costmap')
    global_map.update(robot_radius=TRANSIT_RADIUS, footprint_padding=0.0)
    global_map['obstacle_layer']['footprint_clearing_enabled'] = False
    ctrl = config['controller_server']['ros__parameters']
    ctrl['FollowPath']['CostCritic'].update(consider_footprint=True, trajectory_point_step=1)
    ctrl['general_goal_checker']['xy_goal_tolerance'] = .15
    config['collision_monitor']['ros__parameters']['FootprintApproach']['min_points'] = 2
    path = Path.home()/'.ros/lekiwi_patrol_nav2.yaml'
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(config,sort_keys=False))
    print(path)


if __name__ == '__main__':
    build()

