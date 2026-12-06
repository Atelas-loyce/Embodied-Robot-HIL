# AMCL 已有地图定位稳定化验收

2026-12-03，WSL2 Ubuntu 24.04、ROS 2 Jazzy、Gazebo Sim 8。基线为 `dev/ros2-stabilization` 上的 `fa96c19`，开始时工作树干净。验收从现有仿真入口启动底盘，随后只运行 Map Server、AMCL 和定位生命周期管理器。

**结果：完整冷启动、仅重启定位、重启全系统三轮均完成。** 每轮覆盖至少 61.29 秒仿真时间，定位组自动激活。初始化后全局 TF 无持续中断。在与 Gazebo 真值配对的 156 个样本中，平均和最大位置误差分别为 4.46 cm 和 9.18 cm，平均和最大绝对航向误差分别为 1.39° 和 4.93°。

## 只读审查

| 对象 | 结论 |
|---|---|
| 地图加载 | 工作空间 `nav2_params.yaml` 没有启用的 `map_server.yaml_filename`。Jazzy 的定位 Launch 通过显式 `map` 参数给 Map Server 注入正确路径。三轮日志均确认加载 `maps/inspection_map.yaml` 指向的 `inspection_map.pgm`。 |
| 地图数据 | PGM 为 113 × 157，分辨率 0.05 m/格，原点 `[-3.929, -3.933, 0]`，trinary 模式。79 个占用格、1,378 个自由格、16,284 个未知格，未知约占 92%。原点是栅格定义的一部分。 |
| AMCL 与 TF | `global_frame_id: map`、`odom_frame_id: odom`、`base_frame_id: base_link`、`scan_topic: /scan`、`tf_broadcast: true`。URDF 有 `base_link` 和 `lidar_link`，差速控制器发布 `odom → base_link`。 |
| 生命周期 | 本机 Jazzy `localization_launch.py` 由 `lifecycle_manager_localization` 管理 `map_server` 和 `amcl`。三轮查询均为两个节点 `active`，管理器 `/lifecycle_manager_localization/is_active` 返回 true。 |
| 仿真时间 | 上游定位 Launch 的 `use_sim_time` 默认 false。所有运行均显式传入 true，并读取参数确认 Map Server、AMCL、管理器、机器人状态发布器及差速控制器均使用仿真时间。 |
| 节点互斥 | 三轮 ROS 图均只有仿真和定位节点，未见 SLAM Toolbox 或 Nav2 Navigation。 |
| 历史日志 | 两个历史会话记录了 AMCL 已激活但缺少初始位姿，因而没有全局 TF。历史中也有初始化时的 TF 外推和运行中的旧扫描丢弃。 |

## 地图对齐与初始位姿

从 SDF 读取 `z=0.18 m` 雷达高度处的静态墙和障碍物碰撞边界，用地图占用格中心拟合二维刚体变换，并惩罚自由格进入碰撞体。局部和宽范围搜索得到一致的解，Gazebo 世界原点对应地图约 `(0.021, 0.042, 0)`。拟合前后占用格到最近世界边界的平均截断距离分别为 2.74 cm 和 0.73 cm，未发现自由格落入超过 3 cm 深的碰撞区。冷启动还用真实扫描交叉验证，360 个有限端点中有 216 个距已知占用格中心 10 cm 以内。第二轮在非原点重启定位，有 217 个端点满足同样条件。此变换用于验收和初始位姿换算。

初始化前，三个会话均无 `map → odom`，也未收到 `/amcl_pose`。在确认实际 Gazebo 位姿并使底盘静止后，每轮向 `/initialpose` 发送 `geometry_msgs/msg/PoseWithCovarianceStamped`，坐标系为 `map`，使用已在 TF 缓存中的里程计时间戳。初始位置标准差为 0.12 m，航向标准差为 0.10 rad。第二轮使用当时的地图位姿约 `(0.037, 0.039, −0.380 rad)`。每轮发布后 AMCL 日志均记录 `initialPoseReceived` 与 `Setting pose`，随后收到定位、粒子消息和全局 TF。

实际 Jazzy 图确认 `/particle_cloud` 的类型为 `nav2_msgs/msg/ParticleCloud`，元素包含位姿与权重。三轮均收到初始 501 个粒子，运动过程中粒子数量随滤波更新变化，`map → odom` 也出现多次可区分的定位修正。

## 三轮验收数据

每轮以受控低速短距离往返和双向旋转触发扫描更新。AMCL 现有运动门限为 0.25 m 或 0.20 rad，因此本报告按连续有更新的定位会话统计，停住时不会要求以固定频率输出新 `/amcl_pose`。

| 轮次 | 仿真 / 墙钟秒 | AMCL 位姿更新 | 粒子消息 / 粒子数范围 | 扫描年龄 | 端到端全局 TF 成功数 |
|---|---:|---:|---|---:|---:|
| 完整冷启动 | 61.296 / 71.291 | 53 | 54 / 501–1,852 | 32–44 ms | 354/354 |
| 保留 Gazebo，仅重启定位 | 61.293 / 73.937 | 53 | 54 / 501–1,524 | 31–46 ms | 366/367 |
| 重启仿真与定位 | 61.295 / 73.224 | 50 | 51 / 501–1,630 | 31–45 ms | 363/363 |

TF 以实时扫描时间戳逐项查询。三轮合计，`odom → base_link` 和 `base_link → lidar_link` 均为 1,084/1,084，`map → odom` 和 `map → base_link` 各为 1,083/1,084。第二轮全局 TF 有一个采样点未命中，下一采样点恢复，未出现连续丢失。各轮结束前也由 `tf2_echo` 独立取得四段变换。位姿更新的最大间隔分别为 4.5、4.4 和 4.6 仿真秒。

真值来自 Gazebo `/world/empty/dynamic_pose/info` 的模型世界位姿。按各条 `/amcl_pose` 的仿真时间戳插值真值，再应用上面的世界到地图变换。角误差为最短航向差的绝对值。

| 轮次 | 配对样本 | 位置平均 / 最大 | 航向平均 / 最大 |
|---|---:|---:|---:|
| 1 | 53 | 3.34 / 6.49 cm | 1.36° / 4.93° |
| 2 | 53 | 5.02 / 9.18 cm | 1.40° / 3.27° |
| 3 | 50 | 5.04 / 8.49 cm | 1.42° / 4.57° |
| 合计 | 156 | 4.46 / 9.18 cm | 1.39° / 4.93° |

## 交付与运行

新增 `scripts/start_localization.sh`。它解析工程内已有地图和参数文件，检查当前 ROS 图是否存在标准命名的 SLAM 或定位节点，然后用 Jazzy 原生定位 Launch 自动启动 Map Server 和 AMCL。新增 `scripts/set_amcl_initial_pose.py`，接收用户提供的地图坐标，在超时内确认 AMCL 已激活，然后以可查询到对应底盘 TF 的近期扫描时间戳发送初始位姿，并等待新定位与全局 TF。首轮短跑发现状态查询偶发无响应，后续短跑确认首帧 AMCL 位姿可能早于最新里程计 TF 时间戳，分别通过有界重试和按扫描时间戳确认处理。保持已有 Nav2/AMCL 参数、底盘、地图、仿真 Launch 和所有备份原样。

在第一个终端执行：

```bash
cd ~/robot_hil_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch robot_description simulation.launch.py
```

两个控制器激活后，在同一 ROS 域的第二个终端执行：

```bash
cd ~/robot_hil_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
./scripts/start_localization.sh
```

看到定位组激活后，在已加载 ROS 环境的第三个终端执行下方命令。示例仅适用于本报告验证的默认生成点，其他位置用机器人真实的地图位姿替换参数。设置初始位姿时先停车。

```bash
cd ~/robot_hil_ws
./scripts/set_amcl_initial_pose.py 0.021 0.042 0.0
```

如使用 RViz2，也可设固定帧为 `map`、启用仿真时间并用 **2D Pose Estimate** 设置地图位姿。

## 构建、限制与原始证据

- `colcon build --symlink-install` 成功，1 个包完成构建。Bash、Python 语法和 Git 空白检查通过。模拟 ROS 图中存在 `/slam_toolbox` 时，定位入口提前退出。两个交付脚本在额外一次真实 Gazebo 短跑中通过，初始化脚本退出码为 0，`tf2_echo map base_link` 独立确认全局位姿。记录在 `scripts-smoke-final/`。
- 仍有启动瞬态告警。三轮各出现一次初始化时间补偿外推，AMCL 内部用于补偿的 `now()` 比其最新底盘 TF 分别领先 9、16、11 ms。底盘静止，AMCL 随后接收位姿并正常定位。第三轮初始化前还丢弃过一帧旧扫描。60 秒以上的观测窗口没有持续的扫描丢弃、TF 外推或 `invalid source`。这项测试没有证明运动中重新播种位姿时的补偿精度。[Jazzy AMCL 初始化与扫描处理实现](https://raw.githubusercontent.com/ros-navigation/navigation2/jazzy/nav2_amcl/src/amcl_node.cpp)
- 地图覆盖有限。结果适用于已验收的局部区域及低速轨迹。未知区域、大幅偏离初始位姿后的重定位、运动中重新初始化、长时漂移和 Nav2 导航联动尚未验收。
- WSL 原始记录位于 `~/robot_hil_ws/diagnostics/amcl-20261203T143819-IFtNl7/`。其中有地图配准结果、三轮 `probe.log`、`localization.log`、真值与话题 CSV、四段 TF 的 CLI 输出、脚本冒烟记录和构建日志。
