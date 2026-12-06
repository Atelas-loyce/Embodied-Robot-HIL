# ROS 2 Gazebo 仿真底层运行验收

2026-12-03，WSL2 Ubuntu 24.04、ROS 2 Jazzy、Gazebo Sim 8。验收在独立的 ROS 域 `81` 和 Gazebo Transport 分区 `robot_acceptance_461` 完成，未启动 Nav2、SLAM Toolbox 或 RViz。

**结果：仿真底层通过冷启动、双控制器激活、传感器和 TF 采样，以及低速直行、转向和停止。** Gazebo 世界位姿与轮式里程计都记录到运动。Gazebo 同时记录到明显的底盘俯仰和转向误差，详见下文。

## 启动命令与实际顺序

```bash
cd ~/robot_hil_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch robot_description simulation.launch.py
```

Launch 通过 `ros_gz_sim/gz_sim.launch.py` 执行 `gz sim -r -v 4 <robot_description share>/worlds/empty.sdf --force-version 8`，同时启动时钟与扫描桥接以及 `robot_state_publisher`。最终冷启动的日志及服务查询确认以下顺序：

| 阶段 | 证据 |
|---|---|
| Gazebo 创建服务 | 探针发现 `/world/empty/create`，独立的 `gz service -l` 再次列出该服务。 |
| 生成机器人 | `ros_gz_sim create` 从 `robot_description` 读取 URDF，在 `empty` 世界的原点生成 `differential_robot`，报告 `Entity creation successful`。`gz model` 可单独查询该模型。 |
| 关节状态广播器 | `controller_manager/spawner` 报告 `Configured and activated joint_state_broadcaster`。 |
| 差速控制器 | 随后报告 `Configured and activated diff_drive_controller`。ROS 服务 `/controller_manager/list_controllers` 独立确认二者均为 `active`。 |

## 首次冷启动故障与修复

第一次启动时 Gazebo 已生成机器人，关节状态广播器却在加载阶段失败。控制器日志显示 `--params-file` 后直接出现 `-p`，最终报 `Couldn't parse params file: '--params-file -p'`。Jazzy 的 controller manager 在构造子控制器节点参数时过滤含 `robot_description` 的继承参数。安装资源的绝对路径包含同名包目录，因而被过滤。差速控制器没有被误启动，原有失败门控生效。[Jazzy controller manager 实现](https://raw.githubusercontent.com/ros-controls/ros2_control/jazzy/controller_manager/src/controller_manager.cpp)

修复仅涉及 `src/robot_description/launch/simulation.launch.py`。Launch 从 ament 包目录定位原 YAML，运行时创建一个专用临时目录和符号链接，再将链接路径传给 Gazebo 插件。Launch 退出后清理临时目录。Gazebo 的嵌套 Launch 参数仍可用 `--show-args` 查看。最终启动日志的两个控制器节点参数都包含完整的 `--params-file /tmp/robot-control-…/controllers.yaml`，并成功激活。原参数文件、URDF、世界、地图和导航相关配置均未改动。

## 话题频率与时间戳

控制器激活后采样约 5 秒墙钟时间。频率为消息间隔数除以首末样本的时间跨度。时间戳采用消息本身的仿真时间。扫描和里程计年龄使用收到消息时最近收到的 `/clock` 减去该消息的时间戳，受消息到达顺序影响。

| 话题 | 类型 | 样本 | 墙钟频率 | 仿真时间频率 | 首末时间戳（仿真秒） | 最大相邻间隔 | 配对年龄 |
|---|---|---:|---:|---:|---|---:|---:|
| `/clock` | `rosgraph_msgs/msg/Clock` | 4,404 | 873.85 Hz | 999.32 Hz | 2.037 → 6.443 | 2 ms | — |
| `/scan` | `sensor_msgs/msg/LaserScan` | 45 | 8.75 Hz | 10.00 Hz | 2.000 → 6.400 | 100 ms | 34–44 ms |
| `/diff_drive_controller/odom` | `nav_msgs/msg/Odometry` | 220 | 43.73 Hz | 50.00 Hz | 2.047 → 6.427 | 29 ms | 0–2 ms |

三路时间戳在此窗口均无回退、无重复。扫描帧为 `lidar_link`。该窗口里仿真时钟以约 0.87 倍墙钟速度推进。

## TF 连续性

| 查询 | 成功次数 | 观察结果 |
|---|---:|---|
| `odom → base_link` | 50/50 | 最新动态变换时间戳从 2.107 s 推进至 6.427 s。 |
| `base_link → lidar_link` | 50/50 | 固定变换，Z 偏移 0.180 m。 |
| `odom → lidar_link` | 50/50 | 完整链路可查，最新动态时间戳同样推进至 6.427 s。 |

每约 100 ms 墙钟时间查询一次最新变换。上述结果涵盖本次采样窗口，逐条扫描时间戳的 TF 可用性留待更长时间验收。

## 指令与实际运动

ROS 图确认 `diff_drive_controller` 订阅 `/diff_drive_controller/cmd_vel`，类型为 `geometry_msgs/msg/TwistStamped`。探针使用仿真时钟填写消息时间戳，约每 50 ms 墙钟时间发送一条指令。测试链路从底盘指令入口开始。

| 操作 | 指令 | 轮式里程计 | Gazebo 世界位姿 |
|---|---|---|---|
| 直行 | `linear.x = 0.15 m/s`，持续 2.0 仿真秒 | 移动 0.3045 m，运动中线速度 0.1503 m/s。 | 模型 X 从约 0 移至 0.304208 m。 |
| 原地转向 | `angular.z = 0.50 rad/s`，持续 2.0 仿真秒 | 偏航变化 1.0100 rad，运动中角速度 0.4955 rad/s。 | 偏航变化 0.923532 rad，模型最终 XY 为 (0.313502, −0.016666) m。 |
| 停止 | 显式发布零速 | 最终线速度和角速度均接近零。 | 停稳后可查询模型位姿。 |

转向阶段 Gazebo 世界模型额外平移约 0.019 m，且世界偏航比轮式里程计少约 0.086 rad。直行后和转向后均测到约 0.305 rad（17.5°）的模型俯仰。运动链路已证实，俯仰来源、轮地接触和里程计误差未在本批次调整。

## 构建与证据

- `colcon build --symlink-install` 成功，1 个包完成构建。
- 两个 Python Launch 通过语法检查，当前 URDF 与 SDF 通过 XML 解析，`git diff --check` 通过。
- 最终探针返回 `0`。验收结束后停止本次仿真，Gazebo 的关闭日志记录了主动发送的 SIGINT。
- WSL 原始证据位于 `~/robot_hil_ws/diagnostics/acceptance-20261203T134320-ZM60tZ/`，包括 `launch.log`、`probe.log`、`gz-services.log`、`launch-args.txt`、`build.log` 和 `result.txt`。
