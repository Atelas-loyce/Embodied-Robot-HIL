# LeKiwi V0.3 复现说明

本目录由本地 Git 快照 `b938179a212af2b836320dda19bee425121ddb40` 选择性导出。保留 Agent V1、规则任务与性能采集。未带入后续导航改参。源码仅清理本机路径和示例命令。以下命令从本目录执行，建议用短英文路径的全新副本，原机虚拟环境含中文路径补丁，补丁没有随仓库发布。

## 依赖与安装

Windows PowerShell，Python 3.11。先安装适配主机的 PyTorch，CPU 可用。开发环境记录为 torch 2.14.1+cu130、MuJoCo 3.11.0、OpenCV 5.1.0.95、NumPy 2.4.6、Matplotlib 3.11.2、psutil 7.2.2、pyserial 3.5。下列依赖未做全新机器锁定验证。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
git clone https://github.com/Ekumen-OS/lekiwi.git lekiwi_repo
git -C lekiwi_repo checkout --detach 32cf6a69eb320cc22620cdaa529e35f20fc12b1f
Copy-Item docs/scenes/*.xml lekiwi_repo/packages/lekiwi_sim/lekiwi_sim/assets/
python -m my_lekiwi_rl.check_mission
python -m my_lekiwi_rl.check_agent
python -m my_lekiwi_rl.check_memory
python -m my_lekiwi_rl.check_drive
python -m my_lekiwi_rl.check_footprint
```

WSL2 Ubuntu 24.04 先按 [ROS 2 Jazzy 安装说明](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)配置软件源与桌面环境。在 Ubuntu 内补齐依赖。

```bash
sudo apt install ros-jazzy-nav2-bringup ros-jazzy-navigation2 ros-jazzy-slam-toolbox ros-jazzy-rmw-cyclonedds-cpp ros-jazzy-rviz2 python3-scipy python3-numpy python3-yaml
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

## 启动与检查

两个 PowerShell 窗口都在 lekiwi 目录。只在可信本机网络中运行。WSL 端桥接默认监听 0.0.0.0:15000，Windows 端通过 127.0.0.1 访问，不应对外开放。窗口一运行以下命令。

```powershell
wsl -d Ubuntu-24.04 --exec bash start_explore.sh
```

窗口二激活虚拟环境，每轮选择一条。请先停止旧进程，重新启动两端。

```powershell
.\.venv\Scripts\Activate.ps1
python -m my_lekiwi_rl.lekiwi_patrol_sim --explore --seed 42
python -m my_lekiwi_rl.lekiwi_patrol_sim --collect --seed 42
python -m my_lekiwi_rl.lekiwi_patrol_sim --survey-collect --seed 42
python -m my_lekiwi_rl.lekiwi_patrol_sim --agent --seed 42 --instruction "先找齐三个黄色方块，再回收全部三个，优先最近的"
python -m my_lekiwi_rl.check_collect --agent --compact --seed 42 --port 15000 --instruction "回收两个黄色方块，优先最近的"
```

前三条分别只探索、边发现边回收、确认地垫及三条目标轨迹后回收。第四条可视化 Agent 三房间任务尚无批量验收。省略指令会先等待输入，之后才打开 MuJoCo。最后一条复现视频对应的无窗口固定布局，启动消息虽显示随机种子，实际由 check_collect 的 compact 覆盖采样。Agent 需要本地 Ollama 已运行并可在 `ollama list` 中见到 `qwen2.5vl:3b`，请求发往 127.0.0.1:11434。权重另行取得，不上传大模型。模型输出和执行动作分别见 proposed、executed，来源见 source。

已发布自训抓取策略 `my_lekiwi_rl/checkpoints/lekiwi_pick_best.pt`，SHA-256 为 `de9a4895ff0c55669a449f0c982a2e3555e95bce0fa442c014e25b38c1acfab6`。在独立副本运行 `python -m my_lekiwi_rl.train --iters 300` 可训练并写入同名权重。无需重新训练即可测试。仅加载可信文件。

基线测试请先停止两个窗口的任务，使用独立 ROS 域和端口，运行 `python -m benchmarks.run_benchmark baseline 42 43 44 45 46`，再运行 `python -m benchmarks.metrics`。每轮约 600 秒超时，目录存在会拒绝覆盖。只有 baseline 对应本发布版本，其他标签仅是实验目录名。

## 测量与来源

- [五轮数据](docs/evidence/baseline/summary.csv) 从原始 steps.csv 按 benchmarks/metrics.py 汇总。wall 从控制首周期到末周期估计，sim 为仿真秒，距离单位米。每轮保留 meta.json、sim.txt 和每十周期及状态切换抽样的 trajectory.csv。完整高频轨迹与系统日志留在本地。
- 采集时 Git HEAD 依次为 abe70be、b938179、b938179、b938179、b21133c。42、44、45 存在本地差异，见各自 diff.txt，仅作为实验记录。不是五次完全相同的源码构建。未启用后续实验优化。重复轨迹会影响发现条件，最终按不同仿真物体验收。碰撞统计只涵盖采样时机器人与指定静态障碍物的接触。
- [近距演示](docs/evidence/compact.mp4)以 15 fps 按仿真时间离线重绘实际 qpos 轨迹，加注阶段名与仿真秒。位姿仅供展示，在线控制未使用录像。日志见 [demo.txt](docs/evidence/demo.txt)。[历史单件](docs/evidence/agent-one.txt)与[历史双件](docs/evidence/agent-two.txt)是另外两次近距回归。
- [LeKiwi](https://github.com/Ekumen-OS/lekiwi/tree/32cf6a69eb320cc22620cdaa529e35f20fc12b1f) 的根许可证和模型说明为 Apache-2.0，见 [许可文本](LEKIWI-LICENSE.txt) 和 [上游资产声明](https://github.com/Ekumen-OS/lekiwi/tree/32cf6a69eb320cc22620cdaa529e35f20fc12b1f/packages/lekiwi_sim/lekiwi_sim/assets)。SO-ARM100 描述来自 MuJoCo Menagerie。项目的三个 MJCF 场景通过 include 引用上游模型，不打包其网格。原机使用 [luwu_mjlab](https://github.com/LuwuDynamics/luwu_mjlab/tree/f2daae32e22e1c469edc2f1640170c783c97af2c) 下的虚拟环境，未发现统一根许可，模块不依赖其源码，未再分发。
- 三轮 HIL 为独立集成例程，通信为 USART1 115200 8N1。先在单独的 STM32CubeIDE 工程中验证串口和看门狗。未附 ST 自动生成 main、HAL 或 RTOS 源码，也未将三轮固件替换到旧双轮项目。
