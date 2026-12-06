# 具身智能机器人系统 V0.2

《大模型原理与技术》2026 年方向 03。项目使用 ROS 2 Jazzy、Gazebo Sim 与 STM32F103RCT6 验证差速轮式机器人导航和硬件在环（HIL）控制。

## 仓库结构

- `firmware/` 为 STM32CubeIDE 应用源码及配置，包含 V0.1 后累计的双向协议和双通道 PI。HAL、CMSIS 和 FreeRTOS 依赖按固件工程配置生成。台架验收使用开发板已有固件。
- `host/` 为 Windows 端独立串口及电机模型实验。旧实验脚本的端口以实际设备为准。
- `ros2_ws/` 为从已验收 ROS 2 提交 `9ce58e0` 导出的完整工作空间源码，含仿真、AMCL、巡检、单轮与双轮 HIL。
- [验收报告与测量数据](ros2_ws/docs/results/) 包含 Nav2、巡检、单轮和双轮 HIL 记录、原始台架样本、对齐位姿 CSV 与响应曲线。

## 相比 V0.1 的累计进展

| 阶段 | 改动 |
| --- | --- |
| STM32 与主机 | 从单向 FreeRTOS 遥测扩展为双向命令和应答、CRC、双通道 PI、超时与虚拟电机台架 |
| 仿真 | Gazebo 启动门控、底盘控制器激活顺序、诊断工具与差速底盘校准 |
| 定位和导航 | 现有地图、AMCL 生命周期及初始位姿工具、Nav2 端到端运行 |
| 巡检 | YAML 巡检点、Nav2 Action 执行、取消与状态接口 |
| HIL | 真实 COM5 单轮闭环、双通道独立性台架、Gazebo 双轮 effort 闭环和独立墙钟看门狗 |

## ROS 2 运行

在 Ubuntu 24.04 或 WSL2 安装 ROS 2 Jazzy、Gazebo Harmonic、Nav2、ros_gz 和 gz_ros2_control 后，在工作空间运行：

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
ros2 launch robot_description simulation.launch.py
```

定位、导航和巡检命令见 [Nav2 验收](ros2_ws/docs/results/ros2-nav2-end-to-end-test.md) 与 [巡检验收](ros2_ws/docs/results/ros2-inspection-manager-v1.md)。

双轮 HIL 使用独立入口 `ros2 launch robot_hil_bridge hil_dual_wheel.launch.py`。从 Windows 启动 `py ros2_ws/src/robot_hil_bridge/robot_hil_bridge/windows_relay.py --com COM5 --port 18766`，需要已安装 pyserial，并以实际端口为准。详见 [双轮 HIL 验收](ros2_ws/docs/results/ros2-stm32-dual-wheel-gazebo-hil-acceptance.md)。单轮使用 `hil_single_wheel.launch.py` 和独立端口 18765。一次只运行一种仿真模式。

Nav2 和双轮 HIL 已分别验证。Nav2 与 HIL 联调、LLM 智能体和自然语言任务评估仍待完成。STM32 工作目录的源代码同步与已验收板载程序的实测是不同证据，本次发布没有重新烧录或确认二进制完全一致。
