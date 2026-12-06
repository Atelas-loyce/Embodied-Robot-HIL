# STM32 Gazebo 单轮硬件在环仿真 V1 验收

2026-12-03。WSL2 Ubuntu 24.04、ROS 2 Jazzy、Gazebo Sim 8、真实 STM32F103RCT6、Windows CH340 COM5。分支 `feat/stm32-gazebo-hil-single-wheel`，提交 `f511dfb`。旧协议基线 `453e013`，此前巡检提交 `a761efd` 保留。新版协议草稿保存在 `stash@{0}`（`Preserve experimental firmware and V1 wire format`）。本次没有改动或烧录 MCU 固件，也没有使用 Fire Debugger。

**真实左轮闭环通过。** 连续 `0 → 2 → 4 → 0 rad/s` 的 Gazebo 末段实测均值分别约为 `0 → 1.944 → 3.873 → 0.008`。反向 `−2 rad/s` 实测 `−1.992 rad/s`。右轮没有受控接口，但可以被地面带动。

## 架构和节点关系

```text
/hil/left_target_rad_s + /joint_states（左轮实际角速度）
  → single_wheel_hil（WSL，25 Hz 墙钟发送）
  → Windows 本机 TCP 回环 → 串口转发独占 COM5
  → STM32 现有 FreeRTOS MotorTask 计算 PI
  → COM5 返回匹配序号的有符号 PWM
  → WSL 虚拟电机电气模型
  → /left_effort_controller/commands（Float64MultiArray，单个 N·m）
  → JointGroupEffortController → Gazebo 左轮
  → joint_state_broadcaster → /joint_states
```

HIL 入口复用 SIL 的 Gazebo 创建服务和进程退出门控，按服务可用、模型生成成功、关节状态广播器激活、effort 控制器激活的顺序推进。HIL 只在运行时转换机器人描述：左轮导出 effort 命令及位置、速度和 effort 状态，右轮只导出位置和速度状态。实测 `left_effort_controller` 唯一占用 `left_wheel_joint/effort`，`joint_state_broadcaster` 为 active，`diff_drive_controller` 未加载。ROS 桥同时核验控制器状态、串口回应、仿真时钟和关节反馈是否新鲜。

## 文件与启动方式

- `src/robot_hil_bridge/launch/hil_single_wheel.launch.py` 和 `config/left_effort.yaml` 提供独立入口与单关节控制器。
- `src/robot_hil_bridge/robot_hil_bridge/single_wheel.py` 调度真实通信、检查接口所有权与超时并发布 effort 和 `/hil/diagnostics`。
- `src/robot_hil_bridge/robot_hil_bridge/windows_relay.py` 在 Windows 独占打开 COM5，通过 localhost 转发原始字节。Windows 串口和 WSL 转发无需共享 COM 句柄。
- `src/robot_hil_bridge/test/test_effort_description.py` 验证单轮接口隔离和原 SIL 描述。构建元数据新增 Launch、配置和依赖。
- `src/robot_description/launch/simulation.launch.py` 将已有启动动作抽成可复用入口，同时保留原 SIL 默认参数。原模型 URDF、控制器 YAML、SDF、地图及导航配置未改动。

WSL 已加载 ROS 和工作空间后，以 `ros2 launch robot_hil_bridge hil_single_wheel.launch.py` 启动 HIL。看到桥等待 Windows relay 后，运行 Windows 上工作区中复制的 `windows_relay.py --com COM5`（使用已具备 pyserial 的 Python）。测试输入话题为 `/hil/left_target_rad_s`，类型 `std_msgs/msg/Float64`，允许 ±4 rad/s，需持续更新，超过 350 ms 停止施力。SIL 仍用 `ros2 launch robot_description simulation.launch.py`，两个入口分别运行。

## 历史协议与电机模型

115200、8N1，帧头 `A5 5A`，CRC-16/CCITT-FALSE，字段小端。15 字节命令帧发送递增的 8 位序号、左右目标、左右反馈，右侧两字段固定为 0。左轮速度采用台架已验证的 50 计数/(rad/s)。12 字节状态帧返回同序号、有符号 PWM（除以 1000 为占空比）、`active`。不会发送新版使能或故障字段。这一固件的计算任务名义 100 Hz、遥测名义 50 Hz，未独立测量 MCU 内部周期。

虚拟电机复用 `virtual_motor.yaml`。仿真假设为 12 V、2 Ω、0.012 H、反电动势及转矩常数各 0.04、减速比 8、效率 0.8。轴速等于轮速乘减速比。根据 PWM 得到平均电压，使用 R–L 方程闭式更新电流，转矩经减速比与效率换算到轮端。限制占空比 ±1、电流 ±4 A、轮端转矩 ±0.75 N·m。Gazebo 积分机械运动并处理地面接触。电机参数为假设值，未用作实物电机标定。

## 真实阶跃与延迟

| 左轮目标 rad/s | 阶段末段实测平均 rad/s | 左轮真实角位移 rad | 峰值绝对 PWM | 峰值绝对力矩指令 N·m |
|---:|---:|---:|---:|---:|
| 0 | 接近 0 | 接近 0 | 0.000 | 接近 0 |
| +2 | 1.944 | +3.040 | 0.210 | 0.322 |
| +4 | 3.873 | +4.843 | 0.408 | 0.545 |
| 0 | 0.008 | +1.244 | 0.378 | 0.420 |
| −2 | −1.992 | −5.759 | 0.208 | 0.311 |
| 0 | −0.013 | −0.648 | 0.198 | 0.223 |

阶段末段统计使用最后约 0.45 秒墙钟样本。连续正向阶跃期间峰值电流约 2.13 A，Gazebo 发布的关节 effort 状态峰值约 0.404 N·m。曲线同时保留施加指令和 Gazebo 状态。第一轮 4 rad/s 的长脉冲出现停止转动及力矩饱和，缩短步长后通过；首次长脉冲未直接测量接触力，不能确认其确切原因。

连续阶跃观察窗内发出 230 条，收到 229 条匹配应答，该窗口边界可能截断应答；后续全程统计为 526 送、526 匹配，CRC 错误 0。历史固件会重复发布最近序号，桥忽略已匹配及陈旧回包。观察 RTT 从 WSL 输出到 WSL 读取，包括 Windows 转发与接收调度，均值 26.52 ms，P95 35.22 ms，最大 35.99 ms。仿真时间/墙钟比例约 **0.861**。电气积分用仿真时间，串口发送与安全超时用墙钟。

[五项曲线](ros2-single-wheel-hil-response.png) · [原始样本 CSV](ros2-single-wheel-hil-samples.csv)

## 安全与回归

| 场景 | 结果 |
|---|---|
| Gazebo 暂停及恢复 | `clock_stale` 后不再向板发送正常帧，effort 清零。恢复且无新目标时 effort 保持为零。 |
| 超限目标 | 输入 7 rad/s 后，末段 effort 为零。 |
| 串口链路断开 | 运动中关闭本次专用 Windows 转发进程及 COM5 句柄。桥进入 `relay_disconnected` 并输出零力矩。4 秒观察末端左轮速度接近 0，Gazebo effort 状态也接近 0。这项操作没有物理拔线。 |
| 非法 PWM、过期关节与 STM32 无应答 | 代码有坏帧拒绝、反馈和回包的墙钟租约；历史解析器单测覆盖非法 PWM、CRC、粘包和半包。暂未在这次真实闭环独立注入每种故障。 |
| 节点异常退出 | 同一 Launch 退出处理器的 SIGKILL 注入测试确认兄弟进程被关闭。两次独立 Gazebo 崩溃试跑均在模型生成阶段因 robot_description 超时，未进入桥启动。 |
| SIL 回归 | 原入口两控制器 active，直行、原地转向和零速停止均通过。Gazebo 实测直行约 0.304 m、转向约 1.011 rad；`/scan` 10 Hz、里程计 50 Hz（仿真时间），三个 TF 查询各 50/50。 |

状态区分：三个功能包已构建，29 项测试已通过；已连接真实 STM32 并完成 Gazebo 左轮实际运动。未做带载桥进程崩溃、物理拔线、单独冻结关节反馈、单独让 MCU 无回包、双轮、Nav2 或巡检测试。标准 effort 控制器持有上次指令，因此进程崩溃策略是监督 Launch 联动停止 Gazebo；进程挂起而不退出的独立实时 watchdog 尚未验收。

原始 CSV、探针、HIL 与 SIL 日志位于 `~/robot_hil_ws/diagnostics/single-wheel-final-20261203T214917-pSE05X/`。之前长脉冲与短脉冲证据保存在同一工作空间的独立诊断目录。
