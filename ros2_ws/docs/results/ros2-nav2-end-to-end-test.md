# Nav2 Gazebo 端到端手动目标验收

2026-12-03，WSL2 Ubuntu 24.04、ROS 2 Jazzy、Gazebo Sim。工程位于 WSL 的 `~/robot_hil_ws`，分支 `dev/ros2-stabilization`，提交 `14f14d0`。测试前后工作树均干净，没有修改工程文件、地图、参数或安装依赖。

**结果：用户从 RViz 手动发送一个短距离目标，`/navigate_to_pose` 进入执行态并返回成功。** NavFn 生成路径，MPPI 持续下发速度，Collision Monitor 输出与平滑器速度逐条一致。Gazebo 模型实际移动，任务结束后三段指令链均归零。

## 启动与界面

1. `ros2 launch robot_description simulation.launch.py`。Gazebo 创建服务就绪，生成机器人，两个底盘控制器成功激活。端到端测试记录了时钟、扫描与里程计 TF；结束后的单套短时复核直接采样 `/clock`、`/scan` 和 `/diff_drive_controller/odom`，最后 12 个样本的仿真时间频率分别为 1000.00、10.00、47.83 Hz，时间戳严格递增。
2. `./scripts/start_localization.sh`。Map Server 加载 `inspection_map.yaml`，定位管理器自动激活 Map Server 与 AMCL。Gazebo 原生位姿确认机器人从世界原点生成后，执行 `./scripts/set_amcl_initial_pose.py 0.021 0.042 0.0`。收到 `/amcl_pose`，获得 `map → odom → base_link`。导航期间采集到 8 条 `nav2_msgs/msg/ParticleCloud` 消息。
3. `ros2 launch nav2_bringup navigation_launch.py params_file:="$PWD/config/nav2_params.yaml" use_sim_time:=true autostart:=true use_composition:=False`。管理器 `is_active` 返回 true；Planner、Controller、BT Navigator、Behavior、Smoother、Velocity Smoother、Collision Monitor 及全局和局部 Costmap 均由服务独立确认 `active`。
4. RViz 使用 Jazzy 默认导航视图，Fixed Frame 为 `map`。在进程内启用了 RobotModel，并将局部轨迹显示指向有发布者的 `/optimal_trajectory`。未保存或改写任何 RViz 配置文件。启动后核对了地图、模型、TF、扫描和代价地图的显示；全局计划与局部轨迹话题由监控独立记录。

首轮定位曾停在 Map Server 的 configure 阶段。地图读入成功，但 `/map_server/change_state` 的 RMW 服务响应超时。保留日志并退出后，以相同配置冷启动成功。本次还发现，新建的 TF 监听器需要等缓冲区含有共同时间窗，才可读取带时间补偿的全局 TF；重试只增加了监控端等待。

## 地图和实际目标

地图已知自由格共 1,378 个，默认起点所在四连通分量含 1,176 格，约 2.94 m²。建议发送点为 `(0.046, 0.542)`，朝向 `+Y`，距起点约 0.50 m，对应朝向下加边 footprint 距最近非自由格的估算净空为 11.5 cm。

从最后一条全局路径读出的实际点击目标约为 `(0.0262, 0.8285)`，距初始 AMCL 位置约 0.79 m。该目标中心仍是同一连通分量内的已知自由格，中心距最近非自由格约 0.21 m，净空小于建议点。本次结果按实际点击目标统计。

## 运行证据

| 项目 | 实际结果 |
|---|---|
| 导航动作 | 状态从执行中 2 变为成功 4，BT Navigator 同时记录 `Goal succeeded`，开始到完成约 8.10 秒墙钟。 |
| 路径 | `/plan` 8 条有效路径，`/transformed_global_plan` 与 `/optimal_trajectory` 各 161 条。 |
| 底盘指令 | `/cmd_vel_nav` 捕获 162 条 `TwistStamped`；平滑器和底盘入口各 190 条，记录逐条相同。底盘峰值线速度 0.30 m/s，峰值角速度 0.637 rad/s，最后三段均归零。 |
| 感知与 TF | 扫描年龄 29–56 ms；4 段 TF 在扫描时间戳上各 54/54 次查询成功。 |
| Gazebo 真值 | 从世界原点移动至约 `(-0.0334, 0.6456, 1.719 rad)`，起终点直线距离约 0.646 m。轨迹持续产生平移，无持续原地打转。用第四批地图配准换算，停稳点约 `(-0.0124, 0.6875)`，距实际目标约 0.146 m，接近当前 0.15 m 的位置容差。 |
| AMCL | 动作期间最后收到的估计为 `(0.0079, 0.5986, 1.7045 rad)`，时间戳 72.100 s。此估计早于 Gazebo 的停稳采样，不能直接用两条末值计算同时间误差。 |

本次速度链没有出现 Collision Monitor 异常停车证据，也没有对应停车日志。ROS 图同时观察到恢复行为在 `/cmd_vel_nav` 上发布 `Twist`，控制器和平滑链使用 `TwistStamped`。本次未触发恢复行为，这条分支的实际运动仍需单独验收。RViz 启动后曾有 GLSL 和旧消息丢弃日志，仍显示地图并成功发出目标；结束测试发 SIGINT 时 RViz 发生退出异常。测试结束后未发现本次 Gazebo、定位、导航及 RViz 残留进程。

原始数据位于 WSL 的 `~/robot_hil_ws/diagnostics/nav2-manual-20261203T150111-C945Q2/`，包含动作和话题 CSV、Gazebo 原生真值、全部启动日志与监控摘要。首轮定位超时日志在 `nav2-manual-20261203T145829-yKTAXZ/`。
