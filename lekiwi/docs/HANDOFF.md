# LeKiwi 交接

目前在 Windows 11 的 MuJoCo 与 WSL2 Ubuntu 24.04 的 ROS 2 Jazzy 之间打通了移动抓取闭环。固定三房间布局内随机放置三个黄色方块和绿色回收区。SLAM Toolbox 建图，前沿探索选点，Nav2 导航，OpenCV RGB-D 建立语义记忆。到达附近后重新确认目标、停车对准，再由已训练的 PPO 抓取、底盘搬运并投放。调度器支持 --explore 纯探索、--collect 边探索边回收和 --survey-collect 找齐目标及地垫后回收。后者不要求整张地图覆盖完毕。

已有一次 --survey-collect --seed 42 软件 PID 三房间验收，约 6 分 17 秒，4 次接近中有 1 次视觉复核失败并自动恢复，最终 DONE verified=3/3。计数按仿真中不同物体的实际落点，视觉轨迹可能重复。夹持与投放验证仍使用 MuJoCo 反馈。STM32 仅有早期台架联调记录。本轮没有实板闭环、多种子成功率或真机结果。当前使用规则调度，尚未接入 Ollama、VLA 或通用物体识别。

下一步建议先建立 20 个种子的独立回归，保留每轮种子、模式、代码版本、原始输出和失败阶段，再针对重复跟踪、近距碰撞和耗时做优化。先读 README.md、AGENTS.md、my_lekiwi_rl/COLLECTION.md，重点检查 my_lekiwi_rl 下的 check_collect.py、collection.py、semantic_memory.py、ros2_frontier_explorer.py 和 lekiwi_patrol_sim.py。保留三种模式、现有策略接口和 HIL 兼容性。

## 2026-12-22 更新

新增第四种模式 --agent，详见 [运行与验收](AGENT.md)。旧文中的尚未接入 Ollama 指基线。当前使用 qwen2.5vl:3b 解析文本、读取结构化记忆、选择复合技能。明确约束由程序复核。VLA、原始图像输入和 Agent 实板控制尚未接入。

## V0.4 工具与记忆

见 [运行与边界](AGENT-V04.md)。从 b938179 独立开发，使用原环境解释器，运行目录切至本副本。

## V0.4.2 只读查询

见 [MCP 操作说明](MCP.md)。仅在 SIL 任务显式启用 --mcp-state 时发布数据。

## V0.4.3 动作工具

见 [ReAct 双终端启动与验收](REACT.md)。默认只读接口不变。

## V0.4.4 对话 Agent

见 [多轮对话模式与验收](CHAT.md)。新增 `--chat` 常驻对话模式与 Context Manager，保留原有全部模式。
