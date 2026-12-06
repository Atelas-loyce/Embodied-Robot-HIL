"""Run a deterministic sequence of NavigateToPose goals."""

import json
import math
from pathlib import Path

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger

from inspection_manager.mission import load_waypoints, Mission, yaw_quaternion


class PatrolManager(Node):

    def __init__(self):
        super().__init__('patrol_manager')
        route = Path(get_package_share_directory('inspection_manager')) / 'config'
        self.declare_parameter('waypoints_file', str(route / 'patrol_waypoints.yaml'))

        self.mission = Mission()
        self._goal = None
        self._published = None
        callbacks = MutuallyExclusiveCallbackGroup()
        self._nav = ActionClient(
            self, NavigateToPose, '/navigate_to_pose', callback_group=callbacks)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._state_pub = self.create_publisher(String, '/inspection/mission_state', qos)
        self.create_service(
            Trigger, '/inspection/start_patrol', self._start, callback_group=callbacks)
        self.create_service(
            Trigger, '/inspection/cancel_patrol', self._cancel, callback_group=callbacks)
        self.create_timer(0.5, self._publish_state, callback_group=callbacks)
        self._publish_state()

    def _publish_state(self):
        encoded = json.dumps(self.mission.snapshot(), allow_nan=False)
        if self._published != encoded:
            self._state_pub.publish(String(data=encoded))
            self._published = encoded

    def _start(self, _request, response):
        if self.mission.state == 'RUNNING':
            response.message = 'A patrol is already running.'
            return response
        if not self._nav.server_is_ready():
            response.message = 'NavigateToPose server /navigate_to_pose is unavailable.'
            return response
        try:
            waypoints = load_waypoints(self.get_parameter('waypoints_file').value)
            self.mission.start(waypoints)
        except ValueError as exc:
            response.message = str(exc)
            return response

        self._publish_state()
        self._send_current()
        response.success = self.mission.state != 'FAILED'
        response.message = (
            f'Accepted patrol with {len(waypoints)} waypoint(s).'
            if response.success else self.mission.error
        )
        return response

    def _send_current(self):
        if not self._nav.server_is_ready():
            self._finish('FAILED', 'NavigateToPose server became unavailable.')
            return
        waypoint = self.mission.current
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = waypoint.frame_id
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = waypoint.x
        goal.pose.pose.position.y = waypoint.y
        quaternion = goal.pose.pose.orientation
        quaternion.x, quaternion.y, quaternion.z, quaternion.w = yaw_quaternion(waypoint.yaw)
        self.get_logger().info(f'Sending waypoint {self.mission.index + 1}: {waypoint.name}')
        try:
            pending = self._nav.send_goal_async(goal, feedback_callback=self._feedback)
            pending.add_done_callback(self._goal_response)
        except Exception as exc:
            self._finish('FAILED', f'Could not send goal: {exc}')

    def _goal_response(self, future):
        try:
            handle = future.result()
            if not handle.accepted:
                if self.mission.cancel_requested:
                    self._finish('CANCELED')
                else:
                    self._finish('FAILED', 'Nav2 rejected the goal.')
                return
            self._goal = handle
            handle.get_result_async().add_done_callback(self._result)
        except Exception as exc:
            self._finish('FAILED', f'Could not obtain goal response or result future: {exc}')
            return
        if self.mission.cancel_requested and self._goal is handle:
            self._send_cancel(handle)

    def _feedback(self, message):
        if self.mission.state != 'RUNNING' or self._goal is None:
            return
        if bytes(message.goal_id.uuid) != bytes(self._goal.goal_id.uuid):
            return
        feedback = message.feedback
        distance = feedback.distance_remaining
        self.mission.feedback = {
            'distance_remaining_m': distance if math.isfinite(distance) else None,
            'navigation_time_s': (
                feedback.navigation_time.sec + feedback.navigation_time.nanosec / 1e9),
            'estimated_time_remaining_s': (
                feedback.estimated_time_remaining.sec
                + feedback.estimated_time_remaining.nanosec / 1e9),
            'number_of_recoveries': feedback.number_of_recoveries,
        }

    def _cancel(self, _request, response):
        try:
            self.mission.request_cancel()
        except ValueError as exc:
            response.message = str(exc)
            return response
        self._publish_state()
        if self._goal is not None:
            self._send_cancel(self._goal)
        response.success = True
        response.message = 'Cancellation requested; waiting for the Nav2 result.'
        return response

    def _send_cancel(self, handle):
        try:
            pending = handle.cancel_goal_async()
            pending.add_done_callback(lambda future: self._cancel_response(handle, future))
        except Exception as exc:
            self._record_cancel_error(f'Could not send cancellation: {exc}')

    def _cancel_response(self, handle, future):
        if self.mission.state != 'RUNNING' or self._goal is not handle:
            return
        try:
            result = future.result()
            goal_id = bytes(handle.goal_id.uuid)
            if not any(bytes(goal.goal_id.uuid) == goal_id
                       for goal in result.goals_canceling):
                self._record_cancel_error(
                    f'Nav2 did not accept cancellation (return_code={result.return_code}).')
        except Exception as exc:
            self._record_cancel_error(f'Cancellation response failed: {exc}')

    def _record_cancel_error(self, message):
        self.mission.error = message
        self.get_logger().warning(f'{message} Waiting for the terminal goal result.')
        self._publish_state()

    def _result(self, future):
        self._goal = None
        try:
            outcome = future.result()
        except Exception as exc:
            self._finish('FAILED', f'Navigation result unavailable: {exc}')
            return
        result = outcome.result
        if outcome.status == GoalStatus.STATUS_CANCELED:
            self._finish('CANCELED')
        elif (outcome.status == GoalStatus.STATUS_SUCCEEDED
              and result.error_code == NavigateToPose.Result.NONE):
            if self.mission.arrive():
                self._publish_state()
                self._send_current()
            else:
                self._publish_state()
        else:
            reason = f'Navigation failed (status={outcome.status}, code={result.error_code}).'
            if result.error_msg:
                reason += f' {result.error_msg}'
            self._finish('FAILED', reason)

    def _finish(self, state, error=''):
        self._goal = None
        self.mission.finish(state, error)
        self._publish_state()
        if error:
            self.get_logger().error(error)


def main(args=None):
    rclpy.init(args=args)
    node = PatrolManager()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
