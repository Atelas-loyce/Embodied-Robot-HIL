from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    default_route = PathJoinSubstitution([
        FindPackageShare('inspection_manager'), 'config', 'patrol_waypoints.yaml',
    ])
    return LaunchDescription([
        DeclareLaunchArgument('waypoints_file', default_value=default_route),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='inspection_manager',
            executable='patrol_manager',
            output='screen',
            parameters=[{
                'waypoints_file': LaunchConfiguration('waypoints_file'),
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool),
            }],
        ),
    ])
