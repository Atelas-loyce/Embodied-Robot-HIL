#!/usr/bin/env python3
"""
WSL2 ROS 2 Jazzy <-> Windows MuJoCo 巡检机器狗 TCP 桥接节点
==========================================================
使用 TCP 127.0.0.1:15000 (WSL2 原生 100% 稳定转发)：
  - 接收 Windows MuJoCo 发来的 10Hz /scan (360束) 和 /odom
  - 发布 /scan, /odom, TF (odom -> base_footprint -> base_link -> laser_frame)
  - 转发 ROS 2 的 /cmd_vel 与 /trigger_vlm_inspect 回 Windows MuJoCo
"""

import json
import math
import socket
import os

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


class MujocoDogBridge(Node):
    def __init__(self):
        super().__init__("mujoco_dog_bridge")

        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port = int(os.environ.get("LEKIWI_PORT", "15000"))
        self.server.bind(("0.0.0.0", port))
        self.server.listen(1)
        self.server.setblocking(False)
        self.client = None
        self.buf = ""

        self.scan_pub = self.create_publisher(LaserScan, "/scan", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.memory_pub = self.create_publisher(String, "/lekiwi_memory", 10)
        self.state_pub = self.create_publisher(String, "/lekiwi_state", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)

        # 静态 TF: base_footprint -> base_link -> laser_frame
        now_st = self.get_clock().now().to_msg()
        st_fp = TransformStamped()
        st_fp.header.stamp = now_st
        st_fp.header.frame_id = "base_footprint"
        st_fp.child_frame_id = "base_link"
        st_fp.transform.rotation.w = 1.0

        st_laser = TransformStamped()
        st_laser.header.stamp = now_st
        st_laser.header.frame_id = "base_link"
        st_laser.child_frame_id = "laser_frame"
        st_laser.transform.translation.z = 0.14
        st_laser.transform.rotation.w = 1.0
        self.static_tf.sendTransform([st_fp, st_laser])

        self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10)
        self.create_subscription(String, "/lekiwi_arrival", self.arrival, 10)
        self.exploring = False
        self.create_subscription(Twist, "/cmd_vel_smoothed", self.on_smoothed, 10)
        self.create_subscription(Empty, "/trigger_vlm_inspect", self.on_inspect, 10)
        self.create_timer(0.01, self.poll_tcp)
        self.get_logger().info(f"TCP 桥接服务端已启动 (0.0.0.0:{port})，等待 Windows MuJoCo 连接...")

    def _send_json(self, obj: dict):
        if self.client is None:
            return
        try:
            self.client.sendall((json.dumps(obj) + "\n").encode("utf-8"))
        except Exception:
            self._drop_client()

    def _drop_client(self):
        if self.client is not None:
            try:
                self.client.close()
            except Exception:
                pass
            self.client = None
            self.buf = ""
            self.get_logger().warn("Windows MuJoCo 连接已断开，等待自动重连...")

    def arrival(self,msg):
        self._send_json({"arrival":json.loads(msg.data)})

    def on_smoothed(self, msg: Twist):
        if not self.exploring:
            self.on_cmd_vel(msg)

    def on_cmd_vel(self, msg: Twist):
        self._send_json({"vx": float(msg.linear.x), "vy": float(msg.linear.y), "wz": float(msg.angular.z)})

    def on_inspect(self, _msg: Empty):
        self._send_json({"inspect": True})
        self.get_logger().info("已向 Windows 端发送 VLM 巡检指令！")

    def poll_tcp(self):
        if self.client is None:
            try:
                conn, addr = self.server.accept()
                conn.setblocking(False)
                self.client = conn
                self.buf = ""
                self.get_logger().info(f"已连上 Windows MuJoCo ({addr[0]}:{addr[1]})！开始发布 /scan、/odom 与 TF")
            except BlockingIOError:
                return

        try:
            chunk = self.client.recv(65536)
            if not chunk:
                self._drop_client()
                return
            self.buf += chunk.decode("utf-8", errors="ignore")
        except BlockingIOError:
            return
        except Exception:
            self._drop_client()
            return

        latest_line = None
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                latest_line = line

        if latest_line is None:
            return

        msg = json.loads(latest_line)
        if "memory" in msg:
            self.memory_pub.publish(String(data=json.dumps(msg["memory"], allow_nan=False)))
        if "state" in msg:
            self.exploring = msg["state"] in ("EXPLORE", "PAUSED", "COLLECT", "SURVEY_COLLECT")
            st_msg = String()
            st_msg.data = str(msg["state"])
            self.state_pub.publish(st_msg)
        now = self.get_clock().now().to_msg()
        px, py, pz = msg["pos"]
        qx, qy, qz, qw = msg["quat"]
        vx, vy, wz = msg["vel"]
        raw_ranges = msg["ranges"]

        t = TransformStamped()
        t.header.stamp = now
        t.header.frame_id = "odom"
        t.child_frame_id = "base_footprint"
        t.transform.translation.x = float(px)
        t.transform.translation.y = float(py)
        t.transform.translation.z = float(pz)
        t.transform.rotation.x = float(qx)
        t.transform.rotation.y = float(qy)
        t.transform.rotation.z = float(qz)
        t.transform.rotation.w = float(qw)
        self.tf_broadcaster.sendTransform(t)

        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_footprint"
        odom.pose.pose.position.x = float(px)
        odom.pose.pose.position.y = float(py)
        odom.pose.pose.position.z = float(pz)
        odom.pose.pose.orientation.x = float(qx)
        odom.pose.pose.orientation.y = float(qy)
        odom.pose.pose.orientation.z = float(qz)
        odom.pose.pose.orientation.w = float(qw)
        odom.twist.twist.linear.x = float(vx)
        odom.twist.twist.linear.y = float(vy)
        odom.twist.twist.angular.z = float(wz)
        self.odom_pub.publish(odom)

        n = len(raw_ranges)
        scan = LaserScan()
        scan.header.stamp = now
        scan.header.frame_id = "laser_frame"
        scan.angle_min = -math.pi
        scan.angle_max = math.pi - (2.0 * math.pi / n)
        scan.angle_increment = 2.0 * math.pi / n
        scan.scan_time = 0.1
        scan.time_increment = 0.0
        scan.range_min = 0.12
        scan.range_max = 8.0
        scan.ranges = [float("inf") if r < 0 else float(r) for r in raw_ranges]
        self.scan_pub.publish(scan)


def main():
    rclpy.init()
    node = MujocoDogBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
