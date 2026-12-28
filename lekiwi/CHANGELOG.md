# 开发日志

## 2026-12-21　首次归档

下列阶段按功能回顾，依据现有源码、运行日志及此前测试记录整理。归档日期不代表各功能的完成日期。此前缺少根仓库提交，无法按天还原每次修改。

|阶段|问题与处理|证据或限制|
|---|---|---|
|策略训练|实现 PyTorch PPO、GAE 和移动抓取环境，使用车体相对观测，固定 29 维输入和 9 维动作|历史视觉测试报告 17/18，仅针对抓取。基线保留最佳权重，未重新训练|
|底盘|针对移动缓慢和晃动，建立 chassis_bench，对照前后、横移、自旋、斜行、弧线和低速响应，接入 patrol_drive|[历史指标](docs/evidence/chassis.csv)。base_controller 保留软件 PID 与串口 HIL 两种路径，历史台架 RTT 约 7.74 ms|
|建图与感知|在固定三房间内随机放置方块和地垫。RGB-D 检测写入 odom 语义记忆，ROS 侧转到 map，按占据栅格生成前沿目标|同一物块可能生成多条轨迹，尚未覆盖自然物体|
|防碰撞|针对机械臂擦碰和窄路不可达，分开处理全局通行半径 0.31 m、局部八边形轮廓和旋转半径 0.43 m|巡航近似轮廓，携物和近距动作仍需验证|
|回收调度|保留三模式，增加视觉复核、失败重搜、抓后退让和投放复查。会话与序号过滤旧到点消息|搬运阶段 impratio 从 10 调至 100 以减少仿真滑移。夹持和落点依赖仿真反馈|
|验收|[seed 42](docs/evidence/seed42-sil.txt) 三房间 SIL，survey-collect，约 6 分 17 秒。4 次接近、1 次复核失败后重搜，3 件全部回收|原日志名 random100.log，100 为 ROS 域。仅一次完整成功记录，测试脚本默认超时从 300 调到 600 秒|
|版本管理|建立本地 main、基线标签、场景副本和交接说明，排除虚拟环境、缓存、备份和普通运行日志|未推送远程。后续按实际变更追加|

## 待验证

先做多种子回归，记录首次发现时间、回收数、阶段耗时、重复轨迹、重试、碰撞与超时。区分任务失败与 ROS 启动失败。随后比较两种回收模式并独立验收 HIL。

## 2026-12-22　接入中文任务 Agent

- my_lekiwi_rl/agent.py、collection.py、lekiwi_patrol_sim.py 增加独立 --agent 模式与动态目标数量。Ollama 按 JSON 约束解析任务和选择复合回收技能，校验候选集合、距离优先级和执行结果，保留既有控制路径。
- 发现模型混淆勘察与回收数量、偶发远近选反。补充数量校验和距离排名提示。check_collect.py 更新超时说明。操作见 [Agent 手册](docs/AGENT.md)。
- python -m my_lekiwi_rl.check_mission 与 python -m my_lekiwi_rl.check_agent --live 通过。模拟无效 ID、失败冷却和超时。两个固定距离 1.3 m、0.4 m 的本地推理返回最近 ID 2、最远 ID 1。
- python -m my_lekiwi_rl.check_collect --compact --agent 配合独立 ROS 域及端口。距离提示修订前 [单件](docs/evidence/agent-one.txt) 1/1，修订后 [双件](docs/evidence/agent-two.txt) 2/2。双件实测模型两次选择都直接采纳。未验收 Agent 随机三房间、实板或真实障碍恢复。

## 2026-12-22 V0.4 首次发现目标
- 问题：距离排序无法表示首次发现。semantic_memory.py 保留初次观测时间，agent_tools.py 提供轨迹查询与动作列表，agent.py 按单件意图锁定目标。新增 check_discoveries.py 和 docs/AGENT-V04.md。
- python -m my_lekiwi_rl.check_mission、check_memory、check_agent --live、check_discoveries 及 check_discoveries --live 通过。先远后近测试锁定远处目标，错误 ID 和重试测试使用模拟输入。
- check_collect --compact --agent --port 16091 --seed 42 通过 1/1，同帧按 ID 打破平局。未测随机三房间、硬件、持续对话。

## 2026-12-22 V0.4.2 MCP 只读技能
- 问题是外部 Agent 无法发现和查询运行中的机器人。新增 robot_tools.py、robot_snapshot.py、robot_mcp.py、mcp_client.py、check_mcp.py，agent.py 复用 ollama_api.py，lekiwi_patrol_sim.py 可选发布状态。独立环境 requirements-mcp.txt 固定 mcp 1.30.0。上游 lekiwi 32cf6a6 和 luwu_mjlab f2daae3 未修改。
- 原环境 python -m my_lekiwi_rl.check_mission、check_agent --live 通过。MCP 环境 python -m my_lekiwi_rl.check_mcp --live 三个中文路由及协议检查通过。check_mcp --watch 配合 check_collect --compact --agent --mcp-state 读取五工具，SIL 1/1，关闭后拒绝读取。详见 docs/MCP.md。
- 未验收随机长程任务、硬件和多轮对话。实时控制不经过 MCP。

## 2026-12-22 V0.4.3 ReAct 动作调用
- 解决只读 MCP 无法执行技能的问题。action_mission.py 负责 SIL 生命周期，action_tools.py 注册动作，react.py 负责观察和模型调用。接入 lekiwi_patrol_sim.py、ros2_frontier_explorer.py、robot_snapshot.py、robot_mcp.py、mcp_client.py。新增 check_actions.py、check_action_mcp.py。
- 发现冷启动的过期状态、Windows 快照替换冲突、探索被过早标记结束，分别加限时等待、后台重试、区分探索启动与回收结束。
- check_actions、check_mission、check_agent、check_discoveries、check_mcp、check_action_mcp、WSL check_frontier 通过。check_collect --compact --react 三次独立任务分步 1/1、双件 2/2、先调查 1/1，详见 docs/REACT.md。未跑长程随机、真实 HIL 或独立坐标导航和取消的完整 SIL。持物时有多余只读调用。

## 2026-12-22 V0.4.4 对话 Agent 与上下文工程
- 问题：V0.4.3 为一次性受限菜单任务，无法持续多轮对话、指代消解、独立抓稳后保持夹持、运行中插话取消，且存在多余只读工具调用。
- 改动文件：新增 `my_lekiwi_rl/context_manager.py`（四类记忆、发现序号、指代焦点与事实锚点）、`my_lekiwi_rl/chat_agent.py`（异步多轮对话客户端与运行中插话取消）、`my_lekiwi_rl/check_context.py`、`my_lekiwi_rl/check_chat_mcp.py`、`docs/CHAT.md`、`docs/evidence/chat-five-turn.txt`、`docs/evidence/chat-interrupt.txt`；增量修改 `my_lekiwi_rl/ollama_api.py`（新增 `chat_json`）、`action_mission.py`、`action_tools.py`、`lekiwi_patrol_sim.py`、`check_collect.py`、`docs/HANDOFF.md`、`CHANGELOG.md`。保留全部既有模式、PPO 29/9 接口、PID/Nav2 参数和 STM32 路径。
- 验证命令与结果：
  - 既有回归：`check_mission`、`check_actions`、`check_agent`、`check_discoveries`、`check_mcp`、`check_action_mcp` 全部 PASS。
  - 新增单测与协议测试：`check_context --live`（本地 `qwen2.5vl:3b` 5 轮推理）PASS；`check_chat_mcp`（真实 stdio MCP 5 轮联调）PASS（`verified=1`）。
  - 固定近距 SIL 联合仿真（`--compact --chat`，独立域 98/99）：
    - 5 轮完整交互（[chat-five-turn.txt](docs/evidence/chat-five-turn.txt)）：探索发现 3 轨迹与回收区 → 回答首次发现方块坐标 `(0.43, -0.15)` → 指代消解 `grasp_object(1)` 抓稳进入 `HOLD` → “先拿着，别放”保持夹持 → `place_in_zone` 返航投放核验 1/1（48.7s，零 `decision_error`）。
    - 运行中插话取消（[chat-interrupt.txt](docs/evidence/chat-interrupt.txt)）：`SEARCH` 途中自动 `cancel_task` 回到 `IDLE` 并继续多轮对话（20.6s）。
- 未验证事项：随机三房间长程多轮对话、STM32 实板 HIL、以及第 4 轮极短持物回复偶发 3B 口误表述（物理保持夹持状态正常）尚未进一步优化。

## 2026-12-23 V0.4.4 长程多步 ReAct 与两层语义决策升级
- 问题：在长程复合指令（如“先去探索找一个物块，再找绿色区域并放进去”）中，单步 3B 模型会把 25 秒 `explore_frontier` 时间片当成任务失败、反复重试无效的 `navigate_to`，或在 `max_steps` 耗尽后假汇报“已完成当前步骤”；同时第 4 轮“先拿着别放”偶发 3B 幻觉口误。
- 改动文件：新增 `my_lekiwi_rl/goal_planner.py`（两层语义目标解析 `parse_goal` + 状态驱动阶段门控 `pick_policy` + 实事汇报 `fact_report`）、`my_lekiwi_rl/check_goals.py`、`docs/evidence/chat-compound.txt`；修改 `my_lekiwi_rl/chat_agent.py`（接入两层规划、20 步长程循环与问答轮次 `【实时核验事实】` 注入）、`my_lekiwi_rl/context_manager.py`（`thought`-first Schema、本轮步骤/失败追踪与诚实进度汇报）、`my_lekiwi_rl/check_context.py`、`docs/CHAT.md`、`docs/evidence/chat-five-turn.txt`、`CHANGELOG.md`。
- 验证命令与结果：
  - 全量 9 项回归（`check_mission`、`check_actions`、`check_agent`、`check_discoveries`、`check_mcp`、`check_action_mcp`、`check_context`、`check_goals`、`check_chat_mcp`）：全部 PASS（`check_goals` 9/9 本地 `qwen2.5vl:3b` 语义解析通过；`check_chat_mcp` 真实 stdio MCP 5 轮联调 `verified=1`）。
  - 固定近距 SIL 联合仿真（`--compact --chat`，独立 ROS 域 96/97）：
    - 长程复合指令闭环（[chat-compound.txt](docs/evidence/chat-compound.txt)）：38.1s，`rc=0`，`verified=1`，追问“你把物块放到绿色区域了么？”准确回答真实核验结果且零多余调用。
    - 5 轮完整交互回归（[chat-five-turn.txt](docs/evidence/chat-five-turn.txt)）：47.4s，`rc=0`，`verified=1`，第 4 轮“先拿着，别放”零幻觉稳健保持夹持。
- 未验证事项：随机三房间长程多轮对话（需跨多个 25 秒探索分片跑完大地图）与 STM32 实板 HIL 尚未验收。

## 2026-12-23 V0.4.4 多模态前置摄像头视觉问答与快照并发容错
- 问题：1）Windows 下 `Publisher.write` 替换 `state.json` 与 `read_view` 读取并发时无读侧重试，且 `chat_agent` 遇到单次瞬态错误立即退出导致 `run_chat.ps1` 自动关闭 MuJoCo/ROS 2；2）询问“你眼前有什么 / 用摄像头看一下”时，模型未接收真实前置摄像头图像，只能机械回复“机器人空闲”。
- 改动文件：`my_lekiwi_rl/robot_snapshot.py`（`read_view` 增加 Windows 并发读重试并将有效期放宽至 5s）、`my_lekiwi_rl/lekiwi_patrol_sim.py`（视觉子进程每 0.4s 原子写出原始前置摄像头 `camera_front.jpg`）、`my_lekiwi_rl/action_tools.py`（`observe_scene` 暴露 `camera_path`）、`my_lekiwi_rl/ollama_api.py`（新增 `chat_vision` 多模态看图接口）、`my_lekiwi_rl/goal_planner.py`（新增 `wants_see_camera` 语义标志区分“看眼前画面”与“查记忆坐标”）、`my_lekiwi_rl/chat_agent.py`（新增 `observe_with_retry` 容错与 `see_camera` 实时多模态看图回答）、`my_lekiwi_rl/check_goals.py`、`docs/CHAT.md`、`docs/evidence/chat-vision-sil.txt`、`CHANGELOG.md`。
- 验证命令与结果：
  - `check_goals`（11/11 含 2 条摄像头视觉问句）、`check_mcp`、`check_action_mcp`、`check_chat_mcp`（5 轮真实 stdio MCP，`verified=1`）全部 PASS。
  - 真实 MuJoCo + ROS 2 联合仿真（[chat-vision-sil.txt](docs/evidence/chat-vision-sil.txt)，独立域 95，76.4s，`rc=0`，`verified=1`）：第 1 轮 `qwen2.5vl:3b` 实看 `camera_front.jpg` 回答“我看到面前有两个棕色的柱子，一个黄色的方块和一个绿色的区域”；第 2 轮 1 号方块 `DROP` 失败后自动 `explore_frontier` 重搜并改抓 3 号方块成功核验 1/1，全程零快照断开。
- 未验证事项：随机三房间长程多轮对话与 STM32 实板 HIL 尚未验收。

## 2026-12-23 V0.4.4 执行时间线问答层与基于位姿的相对移动（1 + 方案 A）
- 问题：1）纯问答轮次复用工具填写 JSON Schema 且缺少清晰的工具清单与时间线，导致模型在未动时谎称已移动或复读旧回复；2）缺少相对前移/后退支持，“往前走两步再退回来”无法触发底盘移动。
- 改动文件：`my_lekiwi_rl/ollama_api.py`（新增 `chat_text` 纯自然语言问答接口）、`my_lekiwi_rl/context_manager.py`（新增 `yaw_rad` 状态追踪与 `format_qa_context` 真实工具清单/执行时间线注入）、`my_lekiwi_rl/robot_snapshot.py` / `lekiwi_patrol_sim.py` / `action_tools.py`（快照与 `observe_scene` 暴露 `yaw_rad`）、`my_lekiwi_rl/goal_planner.py`（新增 `wants_move_relative` / `move_forward_m` / `move_return_back` / `mentioned_rank`）、`my_lekiwi_rl/chat_agent.py`（接入 `QA_PROMPT` 执行时间线问答与复用 `navigate_to` 的多段相对移动）、`my_lekiwi_rl/check_goals.py`、`docs/CHAT.md`、`docs/evidence/chat-move-qa-sil.txt`、`CHANGELOG.md`。
- 验证命令与结果：
  - `check_goals`（16 项语义目标 + 4 项四方向多步相对移动拆解 = 20/20 PASS，涵盖“往左往右各走两步”“往前往后各走一步”“往前走两步再退回来”“往右走半米”）、`check_context`、`check_mcp`、`check_action_mcp`、`check_chat_mcp`（5 轮真实 stdio MCP，`verified=1`）全部 PASS。
  - 真实 MuJoCo + ROS 2 联合仿真（[chat-move-qa-sil.txt](docs/evidence/chat-move-qa-sil.txt)，独立域 94，25.8s，`rc=0`）：移动前回答“目前尚未移动”，准确列举 MCP 工具，随后 Nav2 实走前进 0.50m 至 `(0.50, 0.00)` 并退回原位 `(0.00, 0.00)`，再追问时按真实时间线作答。
  - 后续补充：将相对移动从单轴前进参数升级为独立四方向多步规划器 `plan_relative_moves`（支持 `forward`/`backward`/`left`/`right` 任意步序组合，按初始朝向 `yaw0` 换算 2D 目标点并逐步调用 `navigate_to`）；并在 `chat_agent.py` 增加 `is_grounded_nav_target` 保护，当目标物体缺少 3D 语义坐标且用户未给数字坐标时拒绝盲填 `(0, 0)` 原地假导航并如实说明。
- 未验证事项：STM32 实板 HIL 与多种子大地图长程对话统计尚未验收。

## 2026-12-23 V0.5.0 感知—决策一体化自由 ReAct（Basalt 35B / Ollama 7B）
- 问题：此前面向 3B 模型的 `goal_planner` + `pick_policy` 架构退化为意图分类 + 规则状态机，决策层看不到四向激光雷达净空，也无法自主规划多步与失败自适应恢复。
- 改动文件：先将 V0.4.4 稳定基线打标签 `v0.4.4-chat-stable`（`5edb97b`）；新增 `my_lekiwi_rl/llm_backend.py`（统一 Basalt OpenAI API 与 Ollama 原生多模态 + Function Calling 后端）；修改 `my_lekiwi_rl/lekiwi_patrol_sim.py`、`robot_snapshot.py`、`action_tools.py`（遥测与 `observe_scene` 新增四向激光雷达净空 `lidar_clearance_m`）、`context_manager.py`（新增 `format_perception_state`）、`chat_agent.py`（彻底移除 `pick_policy` 硬编码状态机，重构为每步注入前置摄像头图像 + 位姿 + 四向净空 + 语义记忆的自由 ReAct 循环）、`run_chat.ps1`（支持 `-Backend basalt|ollama|auto`）、`docs/CHAT.md`、`docs/evidence/chat-basalt-35b-sil.txt`、`CHANGELOG.md`。模型环境同步：移除 `qwen2.5vl:3b`，拉取 `qwen2.5vl:7b` 至 `D:\Ollama\models`，并接入本地 `D:\Basalt\models\Qwen4-35B-A3B-NVFP4.basalt`。
- 验证命令与结果：
  - 真实 stdio MCP 5 轮自由 ReAct 联调（`check_chat_mcp`，Basalt `Qwen4-35B-A3B`）：PASS（`verified=1`）。
  - 真实 MuJoCo + ROS 2 联合仿真（[chat-basalt-35b-sil.txt](docs/evidence/chat-basalt-35b-sil.txt)，独立域 93，163.2s，`rc=0`，`verified=1`）：结合实时画面与语义记忆准确描述环境；“往左走两步”0.5m 受阻后**自主反思并自适应缩短为 0.3m 成功到达 `(0.00, 0.29)`**；自主择近回收 2 号方块核验 1/1；完整准确回顾全部 3 步真实执行轨迹。
  - 既有回归：`check_mission`、`check_actions`、`check_context`、`check_mcp`、`check_action_mcp` 全部 PASS。
- 未验证事项：Ollama `qwen2.5vl:7b` 同场景对照 SIL、随机三房间多种子统计与 STM32 实板 HIL 尚未验收。

## 2026-12-23 V0.5.1 轨迹去重、投放吸附与轻量 3D 场景图（Scene Graph）
- 问题：1）`semantic_memory.py` 固定 12cm 匹配阈值过紧且投放落地滚开后新建幽灵轨迹，导致 3 个黄方块被数成 4 个；2）系统未对柱子、障碍箱等环境地标建图，大模型跨房间无法准确计数或导航至地标前。
- 改动文件：`my_lekiwi_rl/semantic_memory.py`（最近邻匹配 + 22cm 容差 + 绿区 36cm 投放落点吸附 + 18cm 重复轨迹合并；新增 RGB-D 3D 场景图地标检测与 55cm 空间去重 `pillar`/`crate`/`bench`）、`robot_snapshot.py`、`action_tools.py`、`context_manager.py`（暴露并格式化 `[3D场景图-环境地标(已去重)]`）、`lekiwi_patrol_sim.py`（OpenCV 实时框选地标）、`chat_agent.py`（提示模型基于 3D 场景图计数并计算退后 0.6m 的安全停靠点）、`docs/CHAT.md`、`docs/evidence/chat-scenegraph-sil.txt`、`CHANGELOG.md`。
- 验证命令与结果：
  - `check_memory`（真实 MuJoCo RGB-D）：PASS，两根大棕柱子 3D 定位 `(1.855, ±0.863)`（误差仅 ~1.3cm），障碍箱精准识别且零墙面误报。
  - 去重/投放吸附/地标单测 + `check_mission`、`check_actions`、`check_context`、`check_mcp`、`check_action_mcp`：全部 PASS。
  - 真实 MuJoCo + ROS 2 + Basalt 35B 联合仿真（[chat-scenegraph-sil.txt](docs/evidence/chat-scenegraph-sil.txt)）：模型自主巡视建图并精准报出柱子坐标 `(1.86, -0.85)`、`(1.85, 0.88)` 与 3 个障碍箱坐标；随后自主用单位向量算出 `pillar_1` 前方 0.6m 安全点 `(1.32, -0.60)` 并尝试绕行。
- 未验证事项：跨房间未建图穿门导航至远端柱子、Ollama `qwen2.5vl:7b` 同场景对照与 STM32 实板 HIL 尚未验收。

## 2026-12-23 V0.5.2 未见泛化户型、配对对照评测与合成轨迹数据集
- 问题：此前所有实验均在单一三房间户型上进行，缺少未见新户型的跨布局泛化评测、规则基线 vs Ollama 7B vs Basalt 35B 的同种子量化对照表，以及标准 JSONL 合成轨迹数据集；同时发现 Ollama 版 `qwen2.5vl:7b` 不支持原生 `tools` 字段（返回 400）及冷启动快照超时问题。
- 改动文件：新增未见 L 型双绕廊泛化场景 `lekiwi_repo/packages/lekiwi_sim/lekiwi_sim/assets/lekiwi_unseen_scene.xml` 并镜像同步至 `docs/scenes/lekiwi_unseen_scene.xml`（3 根立柱 + 2 个障碍箱 + 错位门洞）；新增 `benchmarks/eval_agents.py`、`datasets/README.md`、`datasets/synthetic_trajectories.jsonl`、`docs/evidence/eval_v052_summary.csv`、`docs/evidence/eval_v052_report.md`；修改 `my_lekiwi_rl/lekiwi_patrol_sim.py`（新增 `--scene patrol|unseen`）、`action_mission.py`（支持 `LEKIWI_CHAT_BACKEND`）、`llm_backend.py`（Ollama 400 自动回退 JSON-Schema 多模态工具调用）、`chat_agent.py`（`observe_with_retry` 扩至 24 次兼容冷启动）、`check_collect.py`（记录 `ActionMission.start` 避免早退空等）、`run_chat.ps1`（新增 `-Scene patrol|unseen`）、`CHANGELOG.md`。
- 验证命令与结果：
  - 未见户型随机采样检验：`lekiwi_unseen_scene.xml` 通过 50 个随机种子（100–149）无碰撞采样。
  - 配对对照 SIL 评测（`patrol:42` 与未见 `unseen:102`，单轮预算 360s，[eval_v052_report.md](docs/evidence/eval_v052_report.md)）：
    - **Basalt `Qwen4-35B-A3B`**（16K ctx + 7.5GB 显存）：**2/2（100%）**，`patrol:42` 209.1s（5 次调用，0 失败，1/1），`unseen:102` 91.4s（3 次调用，0 失败，1/1）；
    - **Ollama `qwen2.5vl:7b`**（JSON-Schema 多模态回退）：**1/2（50%）**，`unseen:102` 190.1s（6 次调用，2 次失败后自主恢复 1 次，1/1），`patrol:42` 探索 2 片后提前结束（109.9s，0/1）；
    - **规则基线（`--survey-collect`，固定 3 件目标）**：360s 内两场景均完成 `2/3` 件核验回收，验证未见户型物理可通行。
  - 导出 6 回合完整事件流至 [datasets/synthetic_trajectories.jsonl](datasets/synthetic_trajectories.jsonl)。
- 未验证事项：更多随机种子（5–10 组）的大规模统计与 STM32 实板 HIL 完整闭环尚未验收。

## 2026-12-23 V0.5.3 去颜色筛子的深度 3D 几何物体检测（Color-Agnostic Depth Detection）
- 问题：此前 `semantic_memory.py` 通过写死的黄色 HSV 阈值筛出可抓取方块，若将目标换成红/蓝/白等其他颜色，机器人将完全无法检测与抓取。
- 改动文件：`my_lekiwi_rl/semantic_memory.py`（移除黄色 HSV 筛选，改为基于 RGB-D 深度图世界高度 `wz` + 8 cm 深度跳变断边 + 连通域整块高度过滤的纯 3D 几何小物体检测，颜色仅在检出后作为语义属性 `color` 标注）、`my_lekiwi_rl/lekiwi_patrol_sim.py`（兼容 4 元组并在 OpenCV 窗口实时标注检出物体颜色属性）、`my_lekiwi_rl/context_manager.py`（在 `[语义记忆-可抓取物体(深度几何检测)]` 中向大模型透传物体颜色属性）、新增 `my_lekiwi_rl/check_color_agnostic.py`、`CHANGELOG.md`。
- 验证命令与结果：
  - `check_memory`：PASS（`front` 与 `survey` 双视角定位误差 `0.41 cm`，零墙面/立柱误报）。
  - `check_color_agnostic`：PASS，无需任何颜色阈值改动，纯深度几何对 **黄 / 红 / 蓝 / 白** 四色方块定位误差均为 **`0.10 cm`**，颜色属性标注 4/4 全对。
  - 既有回归：`check_mission`、`check_actions`、`check_context`、`check_mcp`、`check_action_mcp` 全部 PASS。
- 未验证事项：多色混合场景下的端到端长程分拣 SIL 与 STM32 实板 HIL 尚未验收。

## 2026-12-24 V0.5.4 监督学习 3D 点云抓取（PointNet + 雅可比 IK）与 PPO 正面对照实验
- 目标：实现不依赖奖励试错的“路线 1（监督学习 3D 点云抓取位姿预测 + 经典雅可比逆运动学 IK）”，并与既有 29/9 PPO 强化学习策略在多形状物体上正面量化对照。
- 新增文件：`my_lekiwi_rl/grasp_pointnet.py`（无颜色深度图 3D 点云提取 + 轻量 `GraspPointNet`）、`my_lekiwi_rl/grasp_ik.py`（MuJoCo 阻尼最小二乘雅可比 IK 与四阶段抓举执行器）、`my_lekiwi_rl/train_grasp_sl.py`（合成 1,800 条方块/旋转长方体/小圆柱 3D 点云样本并监督训练）、`my_lekiwi_rl/eval_sl_vs_ppo.py`、`my_lekiwi_rl/checkpoints/grasp_pointnet.pt`、`docs/evidence/sl_vs_ppo_summary.csv`、`docs/evidence/sl_vs_ppo_report.md`、`CHANGELOG.md`。保留全部既有模式、PPO 权重、29/9 接口、PID/Nav2 参数和 STM32 路径。
- 验证命令与结果：
  - 监督训练（`python -m my_lekiwi_rl.train_grasp_sl --samples 1800 --epochs 80`）：9.0 s 合成 1,800 帧 3D 点云，20.4 s 完成 RTX 5070 Ti CUDA 训练，验证集 3D 位置误差 `6.04 mm`、偏航角误差 `13.2°`。
  - 90 轮正面对照（`python -m my_lekiwi_rl.eval_sl_vs_ppo --episodes 15`，[sl_vs_ppo_report.md](docs/evidence/sl_vs_ppo_report.md)）：
    - **标准正方体 (2.8 cm)**：`SL+IK` **100.0% (15/15, 155.4步)** vs `PPO` **100.0% (15/15, 83.7步)**（分布内 PPO 全身协同速度快约 1.85×）；
    - **旋转长方体 (2.6×5.4 cm)**：`SL+IK` **93.3% (14/15, 152.7步)** vs `PPO` **80.0% (12/15, 179.7步)**（`SL+IK` 成功率高 +13.3% 且更快）；
    - **小圆柱/小杯子 (Ø2.8×4.0 cm)**：`SL+IK` **100.0% (15/15, 156.9步)** vs `PPO` **93.3% (14/15, 88.3步)**；
    - **综合（45 轮/方法）**：`SL+IK` **97.8% (44/45)**（纯深度点云、总训练约 30 秒） vs `PPO` **91.1% (41/45)**。
- 未验证事项：`SL+IK` 尚未接入三房间长程巡检主循环（当前为独立对比基准，主巡检仍保留稳定 PPO 路径）。

## 2026-12-24 V0.5.5 本机 SmolVLA（LeRobot 0.7.1）数据录制与 SFT 微调全流程
- 目标：在本地 RTX 5070 Ti Laptop（12 GB 显存）上搭建完全隔离的 `D:\lekiwi_vla\.venv`（Python 3.12 + PyTorch 2.14.1+cu130 + `lerobot[smolvla,dataset] 0.7.1` + MuJoCo 4.2.0），复现“MuJoCo 自动录数据 → SmolVLA SFT 微调 → MuJoCo 3D 自然语言实时演示”完整 VLA 工程闭环，所有模型与数据均落盘至 D 盘（`HF_HOME=D:\huggingface`）。
- 新增文件：`my_lekiwi_rl/record_vla_dataset.py`（复用 V0.5.4 `PointNet + IK` 全自动录制 25 Hz LeRobot v3 数据集，含前置 RGB `observation.images.camera1`、9 维状态、9 维动作与 12 种颜色×形状自然语言指令）、`train_smolvla_sft.ps1`（自动拉取 `lerobot/smolvla_base` 至 `D:\huggingface\smolvla_base` 并冻结 VLM 主干、仅训练 Action Expert）、`my_lekiwi_rl/play_smolvla.py`（`spawn` 子进程离屏 RGB 渲染 + MuJoCo 3D 被动视窗自然语言交互与无头评测）、`run_smolvla_demo.ps1`、`CHANGELOG.md`。保留全部既有模式、PPO 29/9、PointNet+IK、VLM `--chat`、ROS 2 与 `--stm32 COM5` 路径。
- 验证命令与结果：
  - 数据录制（`record_vla_dataset.py --episodes 60 --overwrite`）：142.0 s 录制 **60 条成功轨迹（4,601 帧，60/63 = 95.2%，12 种指令）**至 `D:\lekiwi_vla\datasets\lekiwi_grasp_v1`。
  - 本机 SFT 微调（`.\train_smolvla_sft.ps1 -Steps 1200 -BatchSize 4 -SaveFreq 600 -Clean`）：耗时 **6 分 58 秒**，PyTorch 显存峰值仅 **1.85 GB**，训练 Loss 由 `1.222` 收敛至 **`0.131`**（`losses_after_rm_padding = 0.088`），权重保存至 `D:\lekiwi_vla\outputs\smolvla_lekiwi_v1\checkpoints\001200\pretrained_model`（并修复 `lerobot` 在 Windows 下创建 `last` 软链接的 `WinError 1314` 权限兼容问题）。
  - 端到端无头推理（`.\run_smolvla_demo.ps1 -Headless -Episodes 12`）：全链路 0 报错跑通（单轮 120 步推理约 3.4 s）；轨迹诊断显示仅 1.04 epoch 训练后 SmolVLA 已学会完整四阶段动作（底盘前进对准 → 停稳降臂 → 夹爪闭合 `0.88 → 0.07` → 抬臂，最小末端距目标 `4.45 cm`），因仅 1 个 epoch 存在约 3 cm 空间欠拟合，12 轮物理抓起率为 `0/12`（需增加训练步数至 5k–10k 步或扩充数据集进一步收敛）。
  - 闭环纠偏与增训迭代（2026-12-25～2026-12-26）：
    - 1）将 `play_smolvla.py` 默认 `n_action_steps` 由 `50`（2.0 s 开环盲走）改为 `10`（0.4 s 闭环重看摄像头），同套 1,200 步权重 12 轮举起率由 `0/12 (0.0%)` 升至 `1/12 (8.3%)`；
    - 2）扩录 120 条成功轨迹（`D:\lekiwi_vla\datasets\lekiwi_grasp_v2`，8,975 帧，293.5 s）并运行 `.\train_smolvla_sft.ps1 -Steps 5000 -BatchSize 8 -SaveFreq 1000 -Clean`（32 分 35 秒，4.46 epoch / 40K 样本，PyTorch 显存峰值 `2.39 GB`，最终 `loss = 0.054` / `losses_after_rm_padding = 0.036`）；
    - 3）同随机种子 12 轮无头实测（`.\run_smolvla_demo.ps1 -Headless -Episodes 12 -NActionSteps 10`）：**夹住率 `9/12 (75.0%)`、举起成功率 `8/12 (66.7%)`**，其中四色标准正方体 **`4/4 (100%)`**、小圆柱 **`3/4 (75%)`**、旋转长方体 **`1/4` 举起（`2/4` 夹住）**。
- 未验证事项：多物体干扰指令区分抓取、10k+ 步进一步提升旋转长条精度，以及将 SmolVLA 接入三房间长程巡检尚未验收。

## 2026-12-26 V0.5.6 SmolVLA 异步流式推理架构与双物体同屏 L-A 语言对齐训练
- 问题：1）同步推理模式下每次重规划均阻塞 MuJoCo 物理与 3D 视窗导致画面卡顿；2）单物体场景下 SmolVLA 出现“语言坍缩（Language Shortcut）”，光看视觉即可盲抓而忽略语言条件 L。
- 改动文件：`my_lekiwi_rl/play_smolvla.py`（升级为后台线程异步预取 + 时间偏移对齐 + 2 步过渡混合，减少渲染阻塞）；新增无视觉提示双物体场景 `lekiwi_repo/packages/lekiwi_sim/lekiwi_sim/assets/lekiwi_two_obj_scene.xml` 并镜像同步至 `docs/scenes/lekiwi_two_obj_scene.xml`；新增 `my_lekiwi_rl/record_vla_two_obj.py`（双物体二选一抓取 + 约 14% 静止负样本自动录制）、`my_lekiwi_rl/play_smolvla_two_obj.py`（双物体异步流式 3D 交互演示与 L-A 对齐无头评测，不将未知中文改写为抓方块指令）、`run_smolvla_two_obj.ps1`、`CHANGELOG.md`。
- 验证命令与结果：
  - 双物体数据集录制（`record_vla_two_obj.py --episodes 120 --overwrite`）：252.4 s 录制 **120 条（103 条双物体二选一抓取 + 17 条静止负样本，共 8,594 帧，零失败）**至 `D:\lekiwi_vla\datasets\lekiwi_two_obj_v1`。
  - 双物体 L-A 对齐 SFT 训练（`.\train_smolvla_sft.ps1 -Steps 5000 -BatchSize 8 -SaveFreq 1000 -RepoId local/lekiwi_two_obj_v1 -DatasetRoot D:\lekiwi_vla\datasets\lekiwi_two_obj_v1 -OutputDir D:\lekiwi_vla\outputs\smolvla_two_obj_v1 -Clean`）：34 分 55 秒完成 **5,000 步**（4.65 epoch / 40K 样本，PyTorch 显存峰值 `2.39 GB`），最终 `loss = 0.027`（`losses_after_rm_padding = 0.019`），权重已保存至 `D:\lekiwi_vla\outputs\smolvla_two_obj_v1\checkpoints\last\pretrained_model`。
  - 2026-12-27 实测与解冻对照实验：
    - `smolvla_two_obj_v1`（3 色 2.8 cm，冻结 VLM，5,000 步）12 轮无头评测：`0/9` 抓起，负样本 `2/3 (66.7%)` 原地不动（`do nothing` 位移 `0.2 cm`、`stay still` `0.1 cm`）；同场景 4 组诊断中未见闲聊句 `who are you` 位移仅 `0.95 cm`（成功拒绝盲抓），但远景 12 像素色块在 3D 实测中出现红黄混淆。
    - `smolvla_two_obj_v2`（聚焦红/蓝高对比 3.2 cm，120 条 8,540 帧，解冻 VLM `train_expert_only=false`，4,000 步 / 1.87 epoch，28 分 01 秒，显存峰值 `3.30 GB`，`loss = 0.044`）12 轮无头评测：物理抓起恢复至 3 次（3.6～6.2 s 举高 `7.0～7.6 cm`），但 3 次均抓错目标颜色（`0/9` 选对、`3/9` 抓错、`1/3` 负样本不动）。
    - 实验结论：在**单目远景相机（无腕部近景相机）+ 冻结 64-token 视觉编码器 + 小样本（120 条）**条件下，端到端 450M SmolVLA 难以同时完成精准选色与空间定位，验证了本项目主线采用 **“VLM 高层语义决策 + 3D 深度几何定位（0.10 cm）+ PointNet+IK（97.8%）/ PPO（91.1%）”分层架构**的工程合理性。
- 未验证事项：加装夹爪腕部相机并上云端大样本（300+ 条 / 20k+ 步全解冻）的端到端 VLA 评测留作后续拓展，当前主线回归分层具身系统交付。

## 2026-12-27 V0.6.0 逼真室内家居仿真与零微调开放词汇 3D 抓取（GroundingDINO + RGB-D + IK）
- 目标：突破单一色块场景与端到端小 VLA 泛化瓶颈，构建仿 RoboCasa/家居风格的 MuJoCo 室内环境及逼真多材质日常物体（矿泉水瓶、橘子、红苹果、易拉罐），接入零微调预训练开放词汇检测大模型 `IDEA-Research/grounding-dino-tiny`（缓存于 `D:\huggingface`）+ 框内深度 3D 点云定位 + 雅可比 IK 抓取与回收闭环。
- 新增文件：`lekiwi_repo/packages/lekiwi_sim/lekiwi_sim/assets/lekiwi_indoor_scene.xml` 并镜像同步至 `docs/scenes/lekiwi_indoor_scene.xml`（木地板、地毯、墙面踢脚线、沙发、茶几、台灯、盆栽、书架、绿色回收垫，以及 `water_bottle`/`orange`/`apple`/`soda_can` 四个复合刚体；球形水果采用 `condim="6"` 真实滚动摩擦防止自滚）、`my_lekiwi_rl/open_vocab_detector.py`（零样本 GroundingDINO 检测 + 框内深度 3D 点云反投影与抗果蒂中位数 `z` 定位）、`my_lekiwi_rl/play_open_vocab_grasp.py`（Windows `spawn` 离屏 RGB-D 渲染 + 3D 实时交互演示，支持自然语言指定抓取或运送至绿色回收垫）、`run_open_vocab_demo.ps1`、`CHANGELOG.md`。保留全部既有模式与路径。
- 验证命令与结果：
  - 零样本 RGB-D 3D 定位实测（4 件日常物体同屏）：`water bottle` 置信度 `0.84` 误差 **`0.11 cm`**、`orange` `0.70` 误差 **`0.08 cm`**、`red apple` `0.85` 误差 **`0.05 cm`**、`red soda can` `0.72` 误差 **`0.03 cm`**，`banana` 未误报。
  - 15 轮全自动无头基准（`.\run_open_vocab_demo.ps1 -Headless`，4 物体 × 3 组随机乱序摆放 + 3 组缺席负样本）：
    - **日常物体选择性抓起率：`12/12 (100.0%)`**（矿泉水瓶 `3/3`、橘子 `3/3`、红苹果 `3/3`、易拉罐 `3/3`，零抓错，单轮约 `1.1～2.4 s`）；
    - **不存在物体拒绝率：`2/3 (66.7%)`**（`banana`、`laptop` 精准拒绝不动，`coffee mug` 因圆柱外形相似误匹配 `soda_can`）。
- 未验证事项：将 `GroundingDINO + RGB-D` 开放词汇检测接入三房间 SLAM/Nav2 长程巡检与 Basalt 35B `--chat` 主循环、以及 STM32 实板 HIL 验收尚未开展。

## 2026-12-27 V0.6.1 双系统逼真室内具身 Agent（Basalt 35B VLM + GroundingDINO + RGB-D + IK）
- 目标：将 VLM 慢系统大脑（Basalt `Qwen4-35B-A3B` / Ollama `qwen2.5vl:7b`）与零微调开放词汇 3D 抓取技能（`GroundingDINO-tiny + RGB-D + 雅可比 IK`）正式合体，实现逼真室内客厅中的自由多轮对话、实时看图问答、多步规划、选择性回收与持物待命。
- 新增文件：`my_lekiwi_rl/indoor_vlm_agent.py`（6 工具 Function Calling：`scan_objects`/`pick_object`/`deliver_to_recycle_zone`/`place_here`/`move_relative`/`reset_scene`；连 Basalt 35B 时自动将 `GroundingDINO-tiny` 置于 CPU 释放 100% 12GB 显存，修复全向轮 `wz` 偏航反馈符号）、`run_indoor_agent.ps1`（一键自动按安全 16K ctx / 7.5GB 显存参数拉起 Basalt 并启动 3D 室内对话演示）、`CHANGELOG.md`。
- 验证命令与结果：
  - 3 轮端到端无头联调（`.\run_indoor_agent.ps1 -HeadlessTest`，Basalt `Qwen4-35B-A3B` + CPU `GroundingDINO-tiny` + MuJoCo，总耗时 1 分 59 秒）：
    - 第 1 轮“告诉我你面前有什么东西？”：模型自主调用 `scan_objects`，准确汇报地毯上 4 件物体（矿泉水瓶、橘子、红苹果、红色易拉罐）及 3D 坐标与背景木桌/台灯；
    - 第 2 轮“把矿泉水瓶放到绿色回收区，其他水果别动”：自主规划 `pick_object("water bottle")`（`score=0.85`）→ `deliver_to_recycle_zone()`，成功送达回收垫 `(-0.21, -0.48)` 并自动退回 `(0, 0)`，水果原地未动；
    - 第 3 轮“把橘子拿起来，先拿着别放”：调用 `pick_object("orange")`（`score=0.70`）稳稳抓起并保持夹持待命（`holding=orange | delivered=['water_bottle']`）。
- 未验证事项：将本双系统室内技能进一步接入多房间 SLAM/Nav2 跨房巡检及 STM32 COM5 实板 HIL 闭环尚未开展。

## 2026-12-28 V0.6.2 室内双系统 Agent 360° 虚拟激光雷达与双层碰撞自恢复
- 问题：V0.6.1 室内单进程 Agent 仅依赖车头单目 RGB-D 摄像头，缺少 360° 周围净空感知与底层碰撞/堵转检测；小车卡进茶几腿与盆栽夹角时无法自知，只能反复硬顶导致朝向飘移并陷入重复 `turn_left` 死循环。
- 改动文件：`my_lekiwi_rl/indoor_vlm_agent.py`（新增 36 束 `mujoco.mj_ray` 360° 虚拟激光雷达四向净空 `scan_lidar_clearance`、机器人-家具实时接触检测 `_detect_obstacle_contact`、28 步堵转/10 步碰撞看门狗自动刹车、底层自动脱困反射 `recover_to_open_space` 工具，以及向 Basalt 35B 实时注入四向净空与 `blocked_by:<furniture>` 结构化诊断）、`CHANGELOG.md`。
- 验证命令与结果：
  - 死角脱困实测（将 LeKiwi 置于茶几腿+盆栽+书架夹角 `(1.18, -0.95)`，初始净空 `前=0.22m, 后=0.45m, 左=0.06m, 右=0.15m`）：
    - Step 1：Basalt 35B 识别三面受阻，调用 `recover_to_open_space` 沿后方退至 `(1.02, -0.95)`；
    - Step 2：尝试左移 `0.5m` 时触发 `blocked_by:console_table`，看门狗立刻刹车并自动反射脱离至 `(0.88, -0.70)`，同步更新后方净空 `1.82m`；
    - Step 3：Basalt 35B 反思后主动改向 `backward 0.5m` 顺利退回客厅开阔区 `(0.42, -0.61)`（最终四向净空 `前=0.97m, 后=1.36m, 左=1.45m, 右=0.56m`，无碰撞，朝向 `-10°`）。
- 未验证事项：将本双系统室内技能与三房间 SLAM/Nav2 跨房巡检及 STM32 COM5 实板 HIL 闭环融合尚未开展。

## 2026-12-28 V0.6.3 通用空间物理原语与组合泛化（`place_at` / `move_to` + 矮茶几）
- 问题：V0.6.1～V0.6.2 的放置工具为业务专用的 `deliver_to_recycle_zone` 和 `place_here`，遇到“把易拉罐放到桌子上”“把橘子放到红苹果旁边”等新指令时因缺少对应专用工具而无法执行。
- 改动文件：`lekiwi_repo/packages/lekiwi_sim/lekiwi_sim/assets/lekiwi_indoor_scene.xml` 并镜像同步至 `docs/scenes/lekiwi_indoor_scene.xml`（客厅新增 14.2 cm 高木质矮茶几 `low_table`，处于 SO-ARM100 0.24 m 可达高度内并纳入碰撞检测）；`my_lekiwi_rl/indoor_vlm_agent.py`（移除写死的专用投放工具，升级为通用空间物理原语 `place_at(x, y, z_above_floor)`（含高举越障进近、雅可比 IK 轻放、抬臂撤回与物理臂长 0.24 m 上限校验）与 `move_to(x, y, yaw_deg)`，`scan_objects` 新增物体离地高度 `height_cm` 返回）、`CHANGELOG.md`。
- 验证命令与结果：
  - 2 轮零微调组合泛化实测（Basalt `Qwen4-35B-A3B` + CPU `GroundingDINO-tiny` + MuJoCo，总耗时 1 分 59 秒）：
    - 第 1 轮“把红色易拉罐放到矮茶几上”：模型自主拆解为 `scan_objects` → `pick_object("red soda can")` → `place_at(0.52, -0.42, 0.15)`，易拉罐稳稳落在 14.2 cm 茶几桌面上（`landed_xy=(0.54, -0.43)`、`landed_height_cm=17.0cm`，水平偏差仅 **`1.6 cm`**）；
    - 第 2 轮“再回到观察位，把橘子放到红苹果旁边”：模型自主拆解为 `move_to(0, 0, 0)` → `scan_objects("orange. red apple")` → `pick_object("orange")` → 自主计算苹果旁坐标 `(0.43, -0.07+0.08=0.01)` → `place_at(0.43, 0.01, 0.03)`，橘子精准落于 `(0.43, 0.01)`（距红苹果 8.0 cm，落点偏差仅 **`0.5 cm`**）；
    - 后续补充高处桌面抓取修复：`open_vocab_detector.py` 放开抓取高度上限至 `floor_z + 0.24` 并增加低位摄像头被桌沿遮挡的 `z_max - 2.2 cm` 补偿，`pick_object` 新增高处越障进近与抓后先退离桌边再收臂逻辑；实测从 14.2 cm 矮茶几桌面抓取 `red soda can` 返回 `success=True, holding='soda_can'`。
    - 后续补充三阶段稳定轻放（Soft-Placement）与长任务步数放宽：`indoor_vlm_agent.py` 的 `place_at` 将原先距桌面 1.6 cm 直接松手升级为“贴近桌面 1 mm 触底 → 静止消抖 0.3 s → 0.5 s 线性缓慢松爪（`0.02 → 0.95`）→ 垂直抬臂 8.5 cm → 后撤退离（高处放置按 360° 激光雷达自动退至距桌沿 ≥ 0.52 m 保证低位摄像头越过桌沿看到桌面）”，并将单轮 ReAct `max_steps` 由 8 提升至 16；`pick_object` 新增 3D 尺寸过滤（拒识花盆等大型家具误检）、接近阶段家具碰撞看门狗及无论成败均先抬臂退离桌沿再收臂保护（杜绝勾桌角翻车）；同步修正 `play_open_vocab_grasp.py` 中 `water_bottle`（`0.030 m`）与 `soda_can`（`0.028 m`）的几何半高。实测“地面抓易拉罐 → 放 14.2 cm 矮茶几（误差 `1.6 cm`、直立 `0.0°`）→ 直接从茶几再抓起（`holding=soda_can`）→ 送至绿色回收垫（误差 `2.2 cm`）”四步全闭环 `100%` 通过且全程底盘倾角 **`0.0°`**。
- 未验证事项：将本双系统通用原语与三房间 SLAM/Nav2 跨房巡检及 STM32 COM5 实板 HIL 闭环融合尚未开展。

## 2026-12-28 V0.6.4 双目手眼协同（底盘 `FRONT` + 机械臂腕部俯视 `WRIST`）
- 问题：LeKiwi 车头 `front` 摄像头离地仅 7.5 cm（低于 14.2 cm 矮茶几桌面 6.7 cm），贴近茶几时桌面完全被桌沿遮挡，导致无法直接看清或二次定位桌面物体。
- 改动文件：`my_lekiwi_rl/play_open_vocab_grasp.py`（`_rgbd_worker` 新增 `render_dual` 双相机同步离屏 RGB-D 渲染，保留原 `render` 兼容）；`my_lekiwi_rl/open_vocab_detector.py`（新增腕部俯视视角窄深度切片 `2.8 cm` 与顶面偏移 `z_max - 1.5 cm` 定位补偿）；`my_lekiwi_rl/indoor_vlm_agent.py`（接入 `wrist` 摄像头，向 Basalt 35B 实时输入带标注的左右双视角拼图 `FRONT (chassis) | WRIST (arm top-down)`，`scan_objects`/`pick_object` 升级为双相机联合零样本检测与 3D 空间去重合并，并加入 28% 大框面积过滤防止桌角误检）、`CHANGELOG.md`。
- 验证命令与结果：
  - 极限贴桌盲区实测（将 LeKiwi 紧贴 14.2 cm 茶几边，底盘 `front` 完全钻入桌底，水瓶平躺于桌面 `(0.49, -0.41, 0.058)`）：腕部 `wrist` 俯视摄像头直接检出 `water bottle`（置信度 **`0.82`**），3D 定位 **`[0.491, -0.421, 0.058]`**（X 误差 `0.1 cm`、Z 误差 `0.0 cm`），同步生成的双视角 VLM 画面 `indoor_live_cam.jpg` 清晰显示桌面物体与夹爪状态；全程底盘倾角 `0.0°`。
  - 实时用户打断与急停（Barge-In）：`indoor_vlm_agent.py` 新增后台 `stdin` 监听线程 + `interrupt_event` + `InterruptedByUser` 物理安全急停（三轮瞬间归零、机械臂锁死当前位置且持物不松爪），单轮 `max_steps` 放宽至 20，推理/执行任意时刻回车输入“停下/stop”可急停，输入新指令自动合规闭合未完成工具消息并立即切入新任务；实测运动中触发打断响应仅 **`11 ms`**（`dt=0.091 s`，三轮控制归零 `[0.0, 0.0, 0.0]`）。
  - 桌面取回矿泉水瓶与长对话上下文稳定修复：修正 `lekiwi_indoor_scene.xml`（及 `docs/scenes` 镜像）中 `water_bottle` 瓶肩/瓶颈/瓶盖与 `soda_can` 上下沿装饰件未设 `mass="0.0001"` 导致的头重脚轻必倒问题，同步升级为 `condim="6"` 防滚摩擦；`pick_object` 新增可选 `target_xy` 坐标锁定、16 步线性缓夹、裸桌面高度带 (`10.5~15.2 cm`) 与腕部低置信度 (`<0.38`) 误检过滤、腕部主动视觉探头俯视 (`peek_arm`) 及抵近桌边即停稳抓取逻辑；`run_agent_turn` 升级为每步自动滑动裁剪历史（`_trim_history`）与单行精简状态注入，`run_indoor_agent.ps1` 调优 Basalt 为 `8K ctx / 6.0 GB / 512 MB RAM 护栏`。实测四步全闭环：**矿泉水瓶**（放茶几 `xy_err=1.0 cm` → 桌面一次抓起 `score=0.82` → 送回收垫）与**红色易拉罐**（放茶几 `xy_err=0.3 cm` → 不挪车原地主动视觉探头直接从茶几一次抓起 `score=0.72` → 送回收垫 `xy_err=0.3 cm`）均 100% 一次通过。
- 未验证事项：横躺物体（长轴平行左右方向）的 6-DoF 偏航绕行对齐抓取，以及实物双 USB 摄像头（底盘 + 腕部）与 STM32 COM5 联合 HIL 闭环待后续验证。
