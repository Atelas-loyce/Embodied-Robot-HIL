from pathlib import Path
from xml.etree import ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, RegisterEventHandler
from launch.event_handlers import OnProcessStart
from launch import LaunchDescription
from launch.launch_description_sources.python_launch_file_utilities import (
    load_python_launch_file_as_module,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def effort_description(text):
    root = ET.fromstring(text)
    for name in ('left_wheel_joint', 'right_wheel_joint'):
        joint = root.find(f"./ros2_control/joint[@name='{name}']")
        joint.remove(joint.find("./command_interface[@name='velocity']"))
        effort = ET.SubElement(joint, 'command_interface', name='effort')
        ET.SubElement(effort, 'param', name='min').text = '-0.75'
        ET.SubElement(effort, 'param', name='max').text = '0.75'
        ET.SubElement(joint, 'state_interface', name='effort')
    return ET.tostring(root, encoding='unicode')


def generate_launch_description():
    bridge = Path(get_package_share_directory('robot_hil_bridge'))
    description = Path(get_package_share_directory('robot_description'))
    common = load_python_launch_file_as_module(
        str(description / 'launch' / 'simulation.launch.py'))
    node = Node(
        package='robot_hil_bridge', executable='dual_wheel', output='screen',
        parameters=[{
            'port': ParameterValue(LaunchConfiguration('relay_port'), value_type=int),
            'motor_config': str(bridge / 'config' / 'virtual_motor.yaml'),
            'use_sim_time': True,
        }],
    )
    watchdog = Node(package='robot_hil_bridge', executable='effort_watchdog', output='screen')
    start_bridge = RegisterEventHandler(OnProcessStart(target_action=watchdog, on_start=[node]))
    result = common.simulation_description(
        bridge / 'config' / 'dual_effort.yaml', controller='dual_effort_controller',
        edit_description=effort_description, after_controller=watchdog,
    )
    return LaunchDescription([DeclareLaunchArgument('relay_port', default_value='18766'), start_bridge, *result.entities])
