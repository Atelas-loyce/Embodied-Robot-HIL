#!/usr/bin/env python3
"""WSL2 ROS 2 全自动巡检回收调度节点 (Nav2 + 原地 360° 视觉环视扫描 + 自动切下个房间).

完整无人值守闭环:
  1. Nav2 导航到房间 A/B/C 巡检点；
  2. 到达航点后，自动原地慢速旋转 360° 视觉扫视 (最长 11 秒)：
       - 一旦 OpenCV 扫到黄方块 -> Windows 端立刻切入 GRASP，本节点立刻停转并让位给 PPO 抓举！
       - 若转满一圈没发现黄方块 (说明已清空) -> 自动推进到下一个房间！
  3. 抓举成功切入 CARRY -> 自动下发「绿色回收区」Nav2 目标，举着方块自主导航回家！
  4. 到达回收区进入 DROP -> 等待放下并切回 NAVIGATE -> 自动奔赴下一个房间！
"""

import math
import time
from pathlib import Path

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String


class LeKiwiAutoPatrol(Node):
    def __init__(self) -> None:
        super().__init__("lekiwi_auto_patrol")

        cfg_path = Path(__file__).resolve().parent / "waypoints.yaml"
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.drop_zone = cfg["drop_zone"]
        self.waypoints = cfg["patrol_waypoints"]
        self.wp_idx = 0

        self.robot_state = "UNKNOWN"
        self.prev_state = "UNKNOWN"
        self.state_received = False
        self.active_goal_handle = None
        self.active_goal_kind = None  # "PATROL" | "RETURN"
        self.next_retry_t = 0.0
        self.scanning_until = 0.0     # 到达房间后原地 360° 视觉扫视截止时间
        self.mission_done = False

        self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(String, "/lekiwi_state", self.on_state, 10)
        self.create_timer(0.20, self.tick)

        self.get_logger().info("============================================================")
        self.get_logger().info("LeKiwi 全自动巡检调度器已启动 (含到点 360° 视觉环视扫描)！")
        self.get_logger().info("============================================================")

    def on_state(self, msg: String) -> None:
        self.robot_state = msg.data
        if not self.state_received:
            self.state_received = True
            self.prev_state = msg.data
            self.get_logger().info(f"[通信就绪] 已收到 Windows 端 /lekiwi_state 实时状态: {msg.data}")

    def _make_goal(self, x: float, y: float, yaw: float) -> NavigateToPose.Goal:
        goal = NavigateToPose.Goal()
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.orientation.z = math.sin(yaw * 0.5)
        pose.pose.orientation.w = math.cos(yaw * 0.5)
        goal.pose = pose
        return goal

    def _cancel_active_goal(self) -> None:
        if self.active_goal_handle is not None:
            self.active_goal_handle.cancel_goal_async()
            self.active_goal_handle = None
            self.active_goal_kind = None

    def _send_nav_goal(self, name: str, x: float, y: float, yaw: float, kind: str) -> None:
        if not self.nav_client.server_is_ready():
            return
        now = time.time()
        if now < self.next_retry_t:
            return
        self.next_retry_t = now + 3.0
        self._cancel_active_goal()
        goal = self._make_goal(x, y, yaw)
        self.active_goal_kind = kind
        self.get_logger().info(f"[自动调度] 下发 Nav2 目标 -> {name} ({x:.2f}, {y:.2f})")
        future = self.nav_client.send_goal_async(goal)
        future.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future) -> None:
        handle = future.result()
        if not handle.accepted:
            self.get_logger().warn("[自动调度] Nav2 拒绝了目标，3秒后重试...")
            self.active_goal_handle = None
            self.active_goal_kind = None
            return
        self.active_goal_handle = handle
        res_future = handle.get_result_async()
        res_future.add_done_callback(self._on_goal_result)

    def _on_goal_result(self, future) -> None:
        res = future.result()
        status = res.status
        finished_kind = self.active_goal_kind
        self.active_goal_handle = None
        self.active_goal_kind = None

        if status == GoalStatus.STATUS_SUCCEEDED:
            if finished_kind == "PATROL" and self.robot_state == "NAVIGATE":
                self.scanning_until = time.time() + 11.0
                self.get_logger().info("[真正抵达!] Nav2 确认到达巡检点 -> 开始原地 360° 视觉环视...")
        elif status == GoalStatus.STATUS_CANCELED:
            self.get_logger().info("[自动调度] 当前导航已取消 (控制权已移交)")
        else:
            self.get_logger().warn(f"[导航未成功] Nav2 返回状态码={status} (目标不可达或 Nav2 未激活)，3 秒后重试...")

    def _advance_room(self) -> None:
        self.wp_idx += 1
        self.scanning_until = 0.0
        if self.wp_idx >= len(self.waypoints):
            self.mission_done = True
            self.get_logger().info("============================================================")
            self.get_logger().info("所有 3 个房间已全部自动巡检并回收完成！")
            self.get_logger().info("============================================================")

    def tick(self) -> None:
        if self.mission_done or not self.nav_client.server_is_ready():
            return
        if not self.state_received:
            return

        now = time.time()

        # 1. 状态切换事件处理
        if self.robot_state != self.prev_state:
            self.get_logger().info(f"[状态同步] LeKiwi: {self.prev_state} -> {self.robot_state}")
            if self.robot_state == "GRASP":
                self.scanning_until = 0.0
                self._cancel_active_goal()
            elif self.robot_state == "CARRY":
                self.scanning_until = 0.0
                self.next_retry_t = 0.0
                self._send_nav_goal(
                    self.drop_zone["name"],
                    self.drop_zone["x"],
                    self.drop_zone["y"],
                    self.drop_zone["yaw"],
                    kind="RETURN",
                )
            elif self.robot_state == "DROP":
                self.scanning_until = 0.0
                self._cancel_active_goal()
            elif self.prev_state == "DROP" and self.robot_state == "NAVIGATE":
                self._advance_room()
                if self.mission_done:
                    return
            self.prev_state = self.robot_state

        # 2. 如果正在原地 360° 视觉扫视
        if self.robot_state == "NAVIGATE" and self.scanning_until > 0.0:
            if now < self.scanning_until:
                tw = Twist()
                tw.angular.z = 0.60  # 慢速原地旋转，让 front 摄像头扫视一圈
                self.cmd_pub.publish(tw)
                return
            else:
                # 扫满一圈没看到黄方块 -> 停转，自动前往下一个房间!
                self.cmd_pub.publish(Twist())
                self.get_logger().info("[视觉环视结束] 当前房间未发现待回收方块 -> 自动前往下一个房间！")
                self._advance_room()
                if self.mission_done:
                    return

        # 3. 常规导航目标下发
        if self.robot_state == "NAVIGATE" and self.active_goal_kind is None and self.wp_idx < len(self.waypoints):
            wp = self.waypoints[self.wp_idx]
            self._send_nav_goal(wp["name"], wp["x"], wp["y"], wp["yaw"], kind="PATROL")
        elif self.robot_state == "CARRY" and self.active_goal_kind is None:
            self._send_nav_goal(
                self.drop_zone["name"],
                self.drop_zone["x"],
                self.drop_zone["y"],
                self.drop_zone["yaw"],
                kind="RETURN",
            )


def main() -> None:
    rclpy.init()
    node = LeKiwiAutoPatrol()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
