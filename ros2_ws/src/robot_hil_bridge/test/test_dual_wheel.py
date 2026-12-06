from types import SimpleNamespace

import pytest

from robot_hil_bridge.dual_wheel import controllers_ready, encode_command, wheel_feedback
from robot_hil_bridge.legacy_bench import wheel_command


def test_wire_compatible_left_only_frame():
    assert encode_command(23, (2., 0.), (-1., 0.)) == wheel_command(23, 2., -1.)


def test_wire_order_and_crc_for_distinct_channels():
    assert encode_command(42, (-2., 3.), (1., -4.)).hex() == (
        'a55a2a01089cff9600320038ff' + '095e'
    )


def test_feedback_uses_wheel_names():
    joints = SimpleNamespace(
        name=['right_wheel_joint', 'caster_joint', 'left_wheel_joint'],
        velocity=[3., 0., -2.],
    )
    assert wheel_feedback(joints) == (-2., 3.)
    joints.velocity.pop()
    with pytest.raises(IndexError):
        wheel_feedback(joints)


def test_controller_ownership():
    joint_state = SimpleNamespace(
        name='joint_state_broadcaster', state='active', claimed_interfaces=[])
    effort = SimpleNamespace(name='dual_effort_controller', state='active',
                             claimed_interfaces=['right_wheel_joint/effort',
                                                 'left_wheel_joint/effort'])
    assert controllers_ready([joint_state, effort])
    diff = SimpleNamespace(name='diff_drive_controller', state='active', claimed_interfaces=[])
    assert not controllers_ready([joint_state, effort, diff])
    effort.claimed_interfaces.pop()
    assert not controllers_ready([joint_state, effort])


def test_watchdog_expires_without_sim_time():
    from robot_hil_bridge.effort_watchdog import validated_effort

    assert validated_effort([10., .1, -.2], 10.11) == (.1, -.2)
    assert validated_effort([10., .1, -.2], 10.13) == (0., 0.)
    assert validated_effort([11., .1, -.2], 10.) == (0., 0.)
    assert validated_effort([10., .1, float('nan')], 10.) == (0., 0.)
    assert validated_effort([10., .76, .1], 10.) == (0., 0.)
