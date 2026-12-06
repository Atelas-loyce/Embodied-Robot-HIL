import shlex
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    EmitEvent,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit, OnShutdown
from launch.events import Shutdown
from launch.logging import get_logger
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


# Keep service discovery outside the launch event loop.
WAIT_FOR_CREATE_SERVICE = """
import subprocess
import sys
import time

service = sys.argv[1]
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    try:
        result = subprocess.run(
            ["gz", "service", "-l"], capture_output=True, text=True,
            timeout=min(3, max(0.1, deadline - time.monotonic())), check=True,
        )
    except subprocess.TimeoutExpired:
        continue
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Cannot list Gazebo services: {exc}", file=sys.stderr)
        sys.exit(1)
    if service in result.stdout.split():
        print(f"Gazebo service ready: {service}")
        sys.exit(0)
    time.sleep(0.25)
print(f"Timed out waiting for Gazebo service {service}", file=sys.stderr)
sys.exit(1)
"""


def require_success(action, step, next_action=None, *, persistent=False):
    def on_exit(event, context):
        if context.is_shutdown:
            return []
        if not persistent and event.returncode == 0:
            return [next_action] if next_action is not None else []
        reason = f"{step} exited (code {event.returncode})"
        if event.returncode == 124:
            reason += ": operation timed out"
        get_logger("robot_simulation").error(reason)
        return [EmitEvent(event=Shutdown(reason=reason))]

    return RegisterEventHandler(OnProcessExit(target_action=action, on_exit=on_exit))


def controller_spawner(controller):
    return Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            controller, "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "25",
            "--service-call-timeout", "10", "--switch-timeout", "10",
        ],
        prefix="timeout --kill-after=3s 45s",
        output="screen",
    )


def simulation_actions(
    context, pkg_share, controllers_path, controller='diff_drive_controller',
    edit_description=None, after_controller=None,
):
    # Jazzy controller_manager drops inherited arguments containing
    # "robot_description", which includes this package's installed YAML path.
    # Give Gazebo a per-launch alias while keeping the package resource authoritative.
    parameter_dir = TemporaryDirectory(prefix="robot-control-", dir="/tmp")
    parameter_alias = Path(parameter_dir.name) / "controllers.yaml"
    parameter_alias.symlink_to(controllers_path)

    def remove_parameter_alias(context):
        parameter_dir.cleanup()

    robot_description = (pkg_share / "urdf" / "differential_robot.urdf").read_text(
        encoding="utf-8"
    ).replace("@ROBOT_CONTROLLERS_YAML@", escape(str(parameter_alias)))

    if edit_description is not None:
        robot_description = edit_description(robot_description)

    clock_and_scan_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
        ],
        output="screen",
    )
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        parameters=[{"robot_description": robot_description, "use_sim_time": True}],
        output="screen",
    )
    gazebo_ready = ExecuteProcess(
        cmd=[sys.executable, "-c", WAIT_FOR_CREATE_SERVICE, "/world/empty/create"],
        name="wait_for_gazebo_create_service",
        output="screen",
    )
    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-world", "empty", "-topic", "robot_description",
            "-name", "differential_robot", "-x", "0.0", "-y", "0.0", "-z", "0.0",
        ],
        prefix="timeout --kill-after=3s 35s",
        output="screen",
    )
    joint_state_spawner = controller_spawner("joint_state_broadcaster")
    drive_spawner = controller_spawner(controller)
    followup_handlers = (
        [require_success(after_controller, "HIL bridge", persistent=True)]
        if after_controller is not None else []
    )

    return [
        RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=remove_parameter_alias)])),
        require_success(robot_state_publisher, "robot_state_publisher", persistent=True),
        require_success(clock_and_scan_bridge, "Gazebo bridge", persistent=True),
        require_success(gazebo_ready, "Gazebo readiness check", spawn_robot),
        require_success(spawn_robot, "Robot creation", joint_state_spawner),
        *followup_handlers,
        require_success(joint_state_spawner, "joint_state_broadcaster activation", drive_spawner),
        require_success(drive_spawner, f"{controller} activation", after_controller),
        clock_and_scan_bridge,
        robot_state_publisher,
        gazebo_ready,
    ]


def simulation_description(controllers_path=None, **options):
    pkg_share = Path(get_package_share_directory("robot_description"))
    gz_share = Path(get_package_share_directory("ros_gz_sim"))
    world_path = pkg_share / "worlds" / "empty.sdf"
    controllers_path = controllers_path or pkg_share / "config" / "controllers.yaml"
    if not controllers_path.is_file():
        raise FileNotFoundError(f"Installed controllers YAML missing: {controllers_path}")

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(gz_share / "launch" / "gz_sim.launch.py")),
        launch_arguments={
            "gz_args": f"-r -v 4 {shlex.quote(str(world_path))}",
            "on_exit_shutdown": "true",
        }.items(),
    )
    return LaunchDescription([
        gazebo,
        OpaqueFunction(function=simulation_actions, args=[pkg_share, controllers_path], kwargs=options),
    ])


def generate_launch_description():
    return simulation_description()
