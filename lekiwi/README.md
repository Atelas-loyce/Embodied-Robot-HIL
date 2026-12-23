# LeKiwi 移动抓取

Windows MuJoCo 负责物理仿真、RGB-D 感知和策略执行，WSL2 ROS 2 Jazzy 负责 SLAM、前沿探索和 Nav2 导航。两端通过 ros2_mujoco_bridge.py 通信。高层支持规则调度及本地 Ollama Agent，另有[只读 MCP 查询](docs/MCP.md)。

[开发日志](CHANGELOG.md) · [交接说明](docs/HANDOFF.md) · [模式和验收规则](my_lekiwi_rl/COLLECTION.md) · [验收原始输出](docs/evidence/seed42-sil.txt) · [底盘对照表](docs/evidence/chassis.csv)

## 在原机复现

结束上一轮仿真和 ROS 节点后，在两个 PowerShell 窗口依次执行。不要同时运行旧航点调度器。

窗口一

~~~powershell
Set-Location -LiteralPath 'C:\Users\Loyce Karina\Desktop\机器人强化学习感受一下'
wsl -d Ubuntu-24.04 --exec bash start_explore.sh
~~~

窗口二

~~~powershell
Set-Location -LiteralPath 'C:\Users\Loyce Karina\Desktop\机器人强化学习感受一下'
.\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.lekiwi_patrol_sim --survey-collect --seed 42
~~~

以 DONE verified=3/3 为通过依据。相同种子固定布局，异步导航和视觉时序仍可能改变结果。

## 仓库边界与恢复

标签 baseline-sil-seed42 保存首次归档时的源码和历史验收材料。用 git log --oneline 查看变更，用 git diff baseline-sil-seed42 -- my_lekiwi_rl 比较代码。根目录另有四足机器人实验，独立于本次验收。

以下仓库独立维护。新机器应先在根目录下按名称克隆并检出对应提交。

|目录|来源|基线提交|
|---|---|---|
|lekiwi_repo|https://github.com/Ekumen-OS/lekiwi.git|32cf6a69eb320cc22620cdaa529e35f20fc12b1f|
|luwu_mjlab|https://github.com/LuwuDynamics/luwu_mjlab.git|f2daae32e22e1c469edc2f1640170c783c97af2c|

新克隆后，将 docs/scenes 下的三个 XML 复制到 lekiwi_repo/packages/lekiwi_sim/lekiwi_sim/assets/。运行时读取后者。已有工程先比较差异，避免覆盖本地修改。

本仓库不包含虚拟环境、WSL 系统或 D 盘 CubeIDE 工程。需另配 Python 3.11、MuJoCo、PyTorch、OpenCV、pyserial、matplotlib 和 ROS 2 Jazzy 的 slam_toolbox、Nav2、RViz2、CycloneDDS。仓库内 stm32_firmware 为集成源码。未在空白机器验证重建。

## 新增本地 Agent

[中文任务与启动步骤](docs/AGENT.md)。以 --agent 替换原任务模式，输入一条黄色方块回收指令。限软件仿真。

## 本地 Agent

[ReAct 动作调用、启动说明及三组实测](docs/REACT.md)
