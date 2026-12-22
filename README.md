# 基于大语言模型与软硬件联合仿真的具身智能机器人系统设计与实现

**贺俊元 · SZ2615045 · 2026《大模型原理与技术》方向 03 · V0.3 阶段进展**

给机器人一句“回收两个黄色方块，优先最近的”，它能否在第一次投放后，用新的观察结果选出第二个目标？在固定近距场景中，本地 Qwen2.5-VL 和执行程序完成了两次选择与投放。在更难的三房间任务里，规则调度五轮完成三轮，两个超时样本也保留在仓库里。

[双件回收视频](lekiwi/docs/evidence/compact.mp4) · [同次决策日志](lekiwi/docs/evidence/demo.txt) · [五轮测量表](lekiwi/docs/evidence/baseline/summary.csv) · [复现与数据说明](lekiwi/README.md)

![MuJoCo 近距测试中机器人夹起第一个方块后返航](lekiwi/docs/evidence/carry.png)

视频按实测仿真时间回放，画面来自本次软件在环（SIL）运行记录的关节和物体位姿。上图为返航帧。该测试使用固定近距布局，三房间任务另行评估。

## 从串口遥测到移动操作

| 阶段 | 研究问题 | 产出 |
|---|---|---|
| [V0.1](https://github.com/Atelas-loyce/Embodied-Robot-HIL/tree/2016d43) | 主机能否观察板载实时任务？ | STM32F103RCT6、FreeRTOS 与串口遥测 |
| [V0.2](https://github.com/Atelas-loyce/Embodied-Robot-HIL/tree/75183e9) | 仿真轮速能否经真实控制板闭环？ | Gazebo 差速底盘、Nav2、双轮 PI 硬件在环（HIL）与超时撤力 |
| V0.3 | 机器人能否根据中文任务和环境反馈连续回收？ | LeKiwi 三轮全向底盘、MuJoCo、PPO、ROS 2 自主探索及本地 Agent V1 |

## V0.3 系统架构

```mermaid
flowchart TD
  U["中文任务"] --> Q["Ollama · Qwen2.5-VL 3B"]
  Q --> G["技能白名单与数量、距离校验"]
  R["规则模式"] --> M["任务调度"]
  G --> M
  M --> N["前沿探索 / Nav2 接近与返航"]
  M --> P["视觉复核 / 对准 / PPO 抓取 / 放置"]
  N --> B["底盘控制 · 默认软件 PID"]
  P --> B
  P --> A["机械臂与夹爪"]
  A --> S["MuJoCo"]
  B --> S
  S --> V["RGB-D 与 OpenCV 语义记忆"]
  S --> L["360 束扫描 / 里程计 / TF"]
  L --> T["SLAM Toolbox"]
  T --> N
  V --> M
  V --> Q
  M -->|执行反馈| Q
```

Windows 执行物理仿真、离屏感知和策略推理，WSL2 通过 TCP 桥处理 ROS 2 地图和导航。前沿点来自占据栅格，在通行距离、已扫描位置与旋转空间之间取舍。全局巡航半径 0.31 m，局部规划检查含机械臂的八边形轮廓，原地旋转检查半径 0.43 m。

OpenCV 用 HSV 和深度识别黄块及绿垫，按相机位姿反投影到 odom，融合重复观测后通过 TF 转到 map。到点后重新观察并停车，抓起后退让、返航、对准、松爪、复查。目标未确认可返回搜索。仿真反馈用于夹持及落点判定，短程对准由局部控制器执行。

[PyTorch 训练框架](lekiwi/my_rl_framework/algo/)包含 Actor-Critic、RolloutBuffer、GAE 与 PPO Clip。[训练入口](lekiwi/my_lekiwi_rl/train.py)在多进程 MuJoCo 环境采集合成轨迹。策略输入 29 维车体相对观测，输出底盘三轴速度、五个臂关节与夹爪共 9 维动作。语言模型只接收文本和结构化记忆，程序检查其技能选择。距离优先级按机器人到目标的平面距离计算。

[控制接口](lekiwi/my_lekiwi_rl/base_controller.py)可选择软件 PID，或用串口把三轮目标和反馈发给 [STM32 三轮 PID 模块](lekiwi/my_lekiwi_rl/stm32_firmware/)。后者需要单独集成固件。Agent 模式限 SIL。V0.2 的双轮 HIL 记录不能替代 V0.3 的三轮 HIL 验收。

## 目录与运行

- `firmware/`、`host/`、`ros2_ws/` 保留 V0.2 差速机器人源码及 [台架证据](ros2_ws/docs/results/)。
- `lekiwi/` 是独立运行目录，包含训练、仿真、导航、控制代码及测试脚本。场景位于 `docs/scenes/`，实测材料在 `docs/evidence/`，性能采集在 `benchmarks/`，均相对于该目录。
- 环境为 Windows 11、Python 3.11、MuJoCo、PyTorch、OpenCV、WSL2 Ubuntu 24.04 和 ROS 2 Jazzy。开发机为 32 GB 内存、RTX 5070 Ti Laptop 12 GB。中文任务另需 Ollama。SIL 无需连接开发板。

按 [安装说明](lekiwi/README.md)准备场景与依赖后，在两个 PowerShell 窗口分别进入 `lekiwi/`，先运行 `wsl -d Ubuntu-24.04 --exec bash start_explore.sh`，再用项目虚拟环境运行以下任一任务。

```powershell
python -m my_lekiwi_rl.check_collect --compact --agent --seed 42 --port 15000 --instruction "回收两个黄色方块，优先最近的"
python -m my_lekiwi_rl.lekiwi_patrol_sim --survey-collect --seed 42
```

第一条为无窗口近距回归，第二条为可视化三房间规则任务。每轮重新启动两端。

## 实验与局限

| 测试 | 观察 | 能说明什么 |
|---|---|---|
| [近距中文任务](lekiwi/docs/evidence/demo.txt) | 按要求投放 2/2，模型先后选择目标 1 和 2 | 单次反馈闭环可运行，尚未衡量大模型的净增益 |
| [历史三房间单轮](lekiwi/docs/evidence/seed42-sil.txt) | 4 次接近、3 次抓取，最终 3/3 | 视觉复核失败后可重新搜索 |
| [规则调度五轮](lekiwi/docs/evidence/baseline/) | 完整任务 3/5，物体 12/15，成功轮均值 417.6 s | 同一地图内随机摆放，600 s 超时。种子 45、46 未完成 |
| [底盘台架](lekiwi/docs/evidence/chassis.csv) | fine 前进指令 0.25 m/s，实测约 0.247 m/s | 独立仿真轮速测试 |

近距任务与三房间结果不能合并统计。主要限制包括重复轨迹、窄道反复调整、搬运滑落和小模型指令解析偏差。下一阶段计划在同种子下比较规则与 Agent，测量回退率和步骤效率，验证三轮 HIL 完整流程，再评估真机部署。ACT、VLA 与持续多轮对话尚未接入。

## 早期版本使用说明

以下保留 V0.2 发布时的说明，进度以对应阶段为准。

## 具身智能机器人系统 V0.2

《大模型原理与技术》2026 年方向 03。项目使用 ROS 2 Jazzy、Gazebo Sim 与 STM32F103RCT6 验证差速轮式机器人导航和硬件在环（HIL）控制。

### 仓库结构

- `firmware/` 为 STM32CubeIDE 应用源码及配置，包含 V0.1 后累计的双向协议和双通道 PI。HAL、CMSIS 和 FreeRTOS 依赖按固件工程配置生成。台架验收使用开发板已有固件。
- `host/` 为 Windows 端独立串口及电机模型实验。旧实验脚本的端口以实际设备为准。
- `ros2_ws/` 为从已验收 ROS 2 提交 `9ce58e0` 导出的完整工作空间源码，含仿真、AMCL、巡检、单轮与双轮 HIL。
- [验收报告与测量数据](ros2_ws/docs/results/) 包含 Nav2、巡检、单轮和双轮 HIL 记录、原始台架样本、对齐位姿 CSV 与响应曲线。

### 相比 V0.1 的累计进展

| 阶段 | 改动 |
| --- | --- |
| STM32 与主机 | 从单向 FreeRTOS 遥测扩展为双向命令和应答、CRC、双通道 PI、超时与虚拟电机台架 |
| 仿真 | Gazebo 启动门控、底盘控制器激活顺序、诊断工具与差速底盘校准 |
| 定位和导航 | 现有地图、AMCL 生命周期及初始位姿工具、Nav2 端到端运行 |
| 巡检 | YAML 巡检点、Nav2 Action 执行、取消与状态接口 |
| HIL | 真实 COM5 单轮闭环、双通道独立性台架、Gazebo 双轮 effort 闭环和独立墙钟看门狗 |

### ROS 2 运行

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
