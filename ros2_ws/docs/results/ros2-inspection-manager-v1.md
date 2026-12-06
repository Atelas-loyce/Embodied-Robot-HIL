# ROS 2 自主巡检任务管理系统 V1 开发验收

2026-12-03，WSL2 Ubuntu 24.04、ROS 2 Jazzy、Gazebo Sim、AMCL、Nav2。工作空间为 `~/robot_hil_ws`。从干净的 `dev/ros2-stabilization` 提交 `14f14d0` 建立 `feat/inspection-manager-v1`，交付提交为 `a761efd`。

**验收结论：真实 Gazebo 单点巡检、两点顺序巡检、运动中取消均通过。** 22 项单元测试通过，两个工作空间功能包构建成功。代码提交只包含新的 `inspection_manager` 包。仿真、URDF、地图、AMCL、Nav2、底盘控制和既有诊断文件保持原样。

## 架构与职责

```text
patrol_waypoints.yaml
  → patrol_manager
  → /navigate_to_pose（NavigateToPose Action）
  → Nav2 → 原速度链 → Gazebo 底盘
```

`patrol_manager` 负责读路线、按顺序管理 Goal、响应取消请求及发布任务状态。Nav2 继续负责规划、跟踪和底盘速度链。任务节点没有速度发布器，也不负责视觉、推理、定位或生命周期激活。

```text
src/inspection_manager/
├── package.xml、setup.py、setup.cfg
├── resource/inspection_manager
├── inspection_manager/
│   ├── __init__.py
│   ├── mission.py
│   └── patrol_manager.py
├── config/patrol_waypoints.yaml
├── launch/patrol_manager.launch.py
└── test/test_patrol.py
```

`mission.py` 负责 YAML 校验、Yaw 四元数和纯状态转换，`patrol_manager.py` 负责 ROS 接口和异步 Action 回调。包清单、Launch 和 YAML 安装到 package share，Python 模块和节点入口按 ament_python 安装。验收从包索引读取了已安装的默认路线及 Launch。

## 巡检路线

| 名称 | X（m） | Y（m） | Yaw（rad） | Frame |
|---|---:|---:|---:|---|
| `north_inspection` | 0.046 | 0.542 | +π/2 | map |
| `south_inspection` | 0.046 | −0.508 | −π/2 | map |

使用现有地图 PGM 的自由栅格和第四批配准后的默认起点 `(0.021, 0.042, 0)` 复核。两点与起点位于同一个已知自由连通分量。起点→北点的直线约 0.50 m，北点→南点约 1.05 m；两段沿采样路线的中心到最近非自由栅格中心最小距离约 0.43 m、0.35 m。端点按目标朝向及现有加边 footprint 复核，通过后再实跑。旧手动目标 `(0.026, 0.829)` 优先作为候选检查，其中心在自由格，但朝北的加边 footprint 与非自由格相交，因此不纳入路线。

## 接口及状态机

| 接口 | 类型 | 行为 |
|---|---|---|
| `/inspection/start_patrol` | `std_srvs/srv/Trigger` | 拒绝重复启动；检查 Action 是否可用，每次重新读 YAML，成功受理后派发首点。 |
| `/inspection/cancel_patrol` | `std_srvs/srv/Trigger` | 受理后异步取消当前 Goal；Goal 尚未接受时，等 Goal Handle 返回再取消。 |
| `/inspection/mission_state` | `std_msgs/msg/String` | Transient Local JSON，包含状态、点名、从 1 开始的序号、总点数、导航反馈、取消标记和错误原因。 |
| `/navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | 发送当前目标，读取反馈、取消响应和终态结果。 |

初始为 `IDLE`，受理后进入 `RUNNING`。每点成功后派发下一点，末点成功后进入 `SUCCEEDED`。Action 拒绝、导航失败或结果错误进入 `FAILED`。无服务、空路线、非法 YAML 和重复启动通过 Trigger 返回明确错误。取消确认前保持 `RUNNING` 并标记 `cancel_requested`，收到终态后进入 `CANCELED`；即使当前点成功与取消竞态到达，也不会派发后续点。取消被拒绝时发布原因并等待实际终态。ROS 回调不阻塞等待导航结果，单线程 Executor 串行处理状态变化。V1 无自动循环或无限重试。

## 构建与验收记录

- Python 语法、YAML 解析和数据校验、安装资源、Git 空白检查通过。`colcon build --symlink-install` 完成 `inspection_manager` 和 `robot_description`。最终 `colcon test` 为 **22 项通过，0 错误、0 失败、0 跳过**。
- 单测覆盖非法路线、空路线、不合法坐标、Yaw 四元数、Action 不可用、重复启动、拒绝、故障、状态推进、取消与成功竞态，以及真实 ROS 固定长度数组形式的 Goal UUID。
- 真实集成依次使用既有 Gazebo Launch、第四批独立定位和初始位姿脚本、Jazzy 原生 Nav2 导航 Launch。每次运行仅一套 Gazebo、AMCL 和 Nav2，无需人工点击 RViz。

| 真实场景 | 实测结果 |
|---|---|
| 单点及重复请求 | 从默认起点前往北点。检测到机器人世界坐标起终点直线距离 0.394 m；Nav2 与任务均 `SUCCEEDED`。运动中再次调用启动服务，返回已有巡检正在运行。 |
| 默认两点顺序 | 先用单点导航到南侧作为准备。启动已安装的路线后，北点、南点按序执行，两个 Goal 都返回 `SUCCEEDED`，任务最终 `SUCCEEDED`。用真值对齐换点时间窗，南侧→北侧和北侧→南侧的起终点直线距离分别约 0.876 m、0.863 m。 |
| 运动中取消 | 新冷启动，使用默认两点路线。确认机器人已平移约 5 cm 后发取消请求。Nav2 状态从执行中 2 到取消中 3，再到已取消 5；任务随后发布 `CANCELED`。只观察到北点 Goal，底盘线速和角速均归零；停稳后约 1.25 秒墙钟真值窗口内未测到位移或转角。 |

集成中发现首轮真实反馈的 UUID 是数组，直接比较使任务进程退出，尽管当时 Nav2 已到点。将 UUID 规范化为字节并新增回归测试后，单点和顺序任务均通过。两点任务第一次已真实完成，但验收探针把返回南侧后的净位移当作移动量而误报，依据两段原始真值复核纠正。下一次重跑在底盘控制器服务响应超时处由原启动门控终止，未进入巡检。最后单独干净冷启动完成了真实取消测试。没有更改导航或底盘参数来绕过这些情况。

## 运行

先用现有流程启动 Gazebo、AMCL 并完成初始化，然后启动 Nav2。新终端加载同一 ROS 环境和 ROS 域后执行：

```bash
cd ~/robot_hil_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch inspection_manager patrol_manager.launch.py use_sim_time:=true
```

另一个已加载 ROS 环境的终端可执行：

```bash
ros2 service call /inspection/start_patrol std_srvs/srv/Trigger '{}'
ros2 topic echo /inspection/mission_state --qos-durability transient_local
ros2 service call /inspection/cancel_patrol std_srvs/srv/Trigger '{}'
```

可用 Launch 参数 `waypoints_file:=/absolute/path.yaml` 使用其他已验过的路线。新路线在下一次成功受理时读取。若要停掉任务节点，先取消并等到终态。直接杀进程未验收为取消手段。

## 限制与后续

- YAML 校验验证结构、坐标合法性及 TF 帧名称。自定义点位需按实际地图与 footprint 另行复核。V1 没有自动地图通行校验，也没有巡检历史持久化。
- 本次实测覆盖同一地图局部区域的低速、单机器人顺序任务。运行中 Action Server 断连、机器人重启、复杂障碍和恢复行为分支尚未在 Gazebo 验收。当前取消响应只是受理通知，应以任务状态与 Action 终态确认。
- 后续可在保留现有任务接口的基础上，加入路线与地图版本绑定、Goal 结果超时提示和一次任务的持久记录。

原始数据位于 WSL 的 `~/robot_hil_ws/diagnostics/`：

- `inspection-v1-20261203T154722-ydno6d/` 保存单点、重复启动、两点顺序及真值 CSV。
- `inspection-v1-cancel-20261203T155028-9QK5A6/` 保存运动中取消、速度、任务状态、Action 状态、真值及最终构建测试日志。
- `inspection-v1-20261203T154446-0bvqSD/` 和 `inspection-v1-20261203T154905-ceoONj/` 分别保留初次反馈异常和底盘服务超时记录。

所有验收进程均已停止，提交后工作树干净。
