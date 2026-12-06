from pathlib import Path
from xml.etree import ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch.launch_description_sources.python_launch_file_utilities import (
    load_python_launch_file_as_module,
)
import yaml


def test_single_wheel_exclusive_effort_and_sil_intact():
    share = Path(get_package_share_directory('robot_hil_bridge'))
    launch = load_python_launch_file_as_module(str(share / 'launch/hil_single_wheel.launch.py'))
    robot = Path(get_package_share_directory('robot_description'))
    path = robot / 'urdf/differential_robot.urdf'
    text = path.read_text()
    before = ET.fromstring(text)
    after = ET.fromstring(launch.effort_description(text))
    for name, commands in [('left_wheel_joint', ['effort']), ('right_wheel_joint', [])]:
        xpath = f"./ros2_control/joint[@name='{name}']"
        original_joint, hil_joint = before.find(xpath), after.find(xpath)
        assert [e.attrib['name'] for e in original_joint.findall('command_interface')] == ['velocity']
        assert [e.attrib['name'] for e in hil_joint.findall('command_interface')] == commands
        assert {'position', 'velocity'} <= {e.attrib['name'] for e in hil_joint.findall('state_interface')}
    assert path.read_text() == text
    cfg = yaml.safe_load((share / 'config/left_effort.yaml').read_text())
    cm = cfg['controller_manager']['ros__parameters']
    assert 'diff_drive_controller' not in cm
    assert cfg['left_effort_controller']['ros__parameters']['joints'] == ['left_wheel_joint']
