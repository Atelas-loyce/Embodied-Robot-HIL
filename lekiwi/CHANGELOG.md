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
