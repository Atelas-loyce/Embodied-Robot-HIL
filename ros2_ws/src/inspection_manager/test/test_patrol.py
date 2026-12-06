from concurrent.futures import Future
from math import pi, sqrt
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
import pytest
from std_srvs.srv import Trigger

from inspection_manager.mission import Mission, Waypoint, load_waypoints, yaw_quaternion
from inspection_manager.patrol_manager import PatrolManager


ROUTE = Path(__file__).resolve().parents[1] / 'config' / 'patrol_waypoints.yaml'


def test_installed_route_schema():
    route = load_waypoints(ROUTE)
    assert [p.name for p in route] == ['north_inspection', 'south_inspection']
    assert all(p.frame_id == 'map' for p in route)


def test_implicit_map_frame(tmp_path):
    route = tmp_path / 'route.yml'
    route.write_text('waypoints: [{name: a, x: 1, y: 2, yaw: 0}]')
    assert load_waypoints(route) == (Waypoint('a', 1.0, 2.0, 0.0, 'map'),)


@pytest.mark.parametrize('content', [
    'waypoints: [', '[]', 'waypoints: []', 'waypoints: [1]',
    'waypoints: [{name: a, x: true, y: 2, yaw: 0}]',
    'waypoints: [{name: a, x: .inf, y: 2, yaw: 0}]',
    'waypoints: [{name: a, x: 1, y: 2, yaw: .nan}]',
    'waypoints: [{name: a, x: 1, y: 2, yaw: 0, frame_id: /map}]',
    'waypoints: [{name: a, x: 1, y: 2, yaw: 0}, '
    '{name: a, x: 2, y: 2, yaw: 0}]',
])
def test_invalid_route(tmp_path, content):
    route = tmp_path / 'route.yml'
    route.write_text(content)
    with pytest.raises(ValueError):
        load_waypoints(route)


@pytest.mark.parametrize('angle, expected', [
    (0, (0, 0, 0, 1)),
    (pi / 2, (0, 0, sqrt(0.5), sqrt(0.5))),
    (-pi / 2, (0, 0, -sqrt(0.5), sqrt(0.5))),
    (pi, (0, 0, 1, 0)),
])
def test_yaw_quaternion(angle, expected):
    assert yaw_quaternion(angle) == pytest.approx(expected)


def manager():
    node = SimpleNamespace(
        mission=Mission(), _goal=None, _send_current=Mock(), _publish_state=Mock(),
        _nav=SimpleNamespace(server_is_ready=Mock(return_value=True)),
        get_parameter=lambda _: SimpleNamespace(value=str(ROUTE)),
        get_logger=lambda: Mock(),
    )
    for name in ('_start', '_cancel', '_goal_response', '_send_cancel',
                 '_cancel_response', '_record_cancel_error', '_feedback', '_result', '_finish'):
        setattr(node, name, MethodType(getattr(PatrolManager, name), node))
    return node


def start(node):
    return node._start(None, Trigger.Response())


def cancel(node):
    return node._cancel(None, Trigger.Response())


def done(value):
    future = Future()
    future.set_result(value)
    return future


def end(status, code=0, reason=''):
    return SimpleNamespace(status=status, result=SimpleNamespace(error_code=code, error_msg=reason))


def accepted():
    handle = Mock(accepted=True)
    handle.goal_id = SimpleNamespace(uuid=bytes(16))
    handle.get_result_async.return_value = Future()
    handle.cancel_goal_async.return_value = Future()
    return handle


def test_reject_invalid_start(tmp_path):
    node = manager()
    node._nav.server_is_ready.return_value = False
    assert 'unavailable' in start(node).message
    node._nav.server_is_ready.return_value = True
    node.get_parameter = lambda _: SimpleNamespace(value=str(tmp_path / 'missing.yaml'))
    assert not start(node).success
    assert node.mission.state == 'IDLE'
    node._send_current.assert_not_called()


def test_sequence_and_duplicate_start():
    node = manager()
    assert start(node).success
    assert not start(node).success
    assert node.mission.snapshot()['waypoint_index'] == 1
    node._result(done(end(GoalStatus.STATUS_SUCCEEDED)))
    assert node.mission.snapshot()['waypoint_index'] == 2
    node._result(done(end(GoalStatus.STATUS_SUCCEEDED)))
    assert node.mission.state == 'SUCCEEDED'
    assert node._send_current.call_count == 2
    assert start(node).success


def test_goal_rejection_and_failed_result():
    node = manager()
    start(node)
    node._goal_response(done(SimpleNamespace(accepted=False)))
    assert node.mission.state == 'FAILED'
    assert 'rejected' in node.mission.error

    start(node)
    node._result(done(end(GoalStatus.STATUS_ABORTED, 9, 'planner error')))
    assert node.mission.state == 'FAILED'
    assert 'planner error' in node.mission.error
    assert node._send_current.call_count == 2


def test_cancel_during_goal_acceptance_waits_for_terminal_result():
    node = manager()
    assert not cancel(node).success
    start(node)
    assert cancel(node).success
    assert not cancel(node).success
    assert node.mission.state == 'RUNNING'
    handle = accepted()
    node._goal_response(done(handle))
    handle.cancel_goal_async.assert_called_once()
    handle.cancel_goal_async.return_value.set_result(SimpleNamespace(
        goals_canceling=[SimpleNamespace(goal_id=handle.goal_id)]))
    assert node.mission.state == 'RUNNING'
    handle.get_result_async.return_value.set_result(end(GoalStatus.STATUS_CANCELED))
    assert node.mission.state == 'CANCELED'
    node._send_current.assert_called_once()


def test_active_cancel_and_success_race_never_dispatches_next():
    node = manager()
    start(node)
    handle = accepted()
    node._goal_response(done(handle))
    assert cancel(node).success
    handle.cancel_goal_async.assert_called_once()
    handle.get_result_async.return_value.set_result(end(GoalStatus.STATUS_SUCCEEDED))
    handle.cancel_goal_async.return_value.set_result(SimpleNamespace(
        goals_canceling=[], return_code=1))
    assert node.mission.state == 'CANCELED'
    assert not node.mission.error
    node._send_current.assert_called_once()


def test_cancel_rejection_is_reported_without_advancing():
    node = manager()
    start(node)
    handle = accepted()
    node._goal_response(done(handle))
    cancel(node)
    handle.cancel_goal_async.return_value.set_result(SimpleNamespace(
        goals_canceling=[], return_code=1))
    assert node.mission.state == 'RUNNING'
    assert 'did not accept' in node.mission.error
    handle.get_result_async.return_value.set_result(end(GoalStatus.STATUS_ABORTED))
    assert node.mission.state == 'FAILED'
    node._send_current.assert_called_once()

def test_feedback_uuid_uses_ros_fixed_size_arrays():
    node = manager()
    start(node)
    message = NavigateToPose.Impl.FeedbackMessage()
    message.goal_id.uuid = list(range(16))
    handle = accepted()
    handle.goal_id = NavigateToPose.Impl.SendGoalService.Request().goal_id
    handle.goal_id.uuid = list(range(16))
    node._goal_response(done(handle))
    message.feedback.distance_remaining = 0.75
    node._feedback(message)
    assert node.mission.feedback['distance_remaining_m'] == 0.75
    message.goal_id.uuid = list(reversed(range(16)))
    message.feedback.distance_remaining = 2.0
    node._feedback(message)
    assert node.mission.feedback['distance_remaining_m'] == 0.75
    cancel(node)
    handle.cancel_goal_async.return_value.set_result(SimpleNamespace(
        goals_canceling=[SimpleNamespace(goal_id=handle.goal_id)]))
    assert not node.mission.error
