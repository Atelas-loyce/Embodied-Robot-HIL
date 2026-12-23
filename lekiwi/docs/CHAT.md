# V0.5.0 · 感知—决策一体化自由 ReAct Agent（Basalt 35B / Ollama 7B）

在保留原有 `--agent`、`--react`、`--collect`、`--explore`、`--survey-collect`、只读 MCP 和 `--stm32` 路径不变的前提下，将多轮对话模式 `--chat` 升级为真正的 **感知—决策一体化自由 ReAct 架构**（彻底拆掉 `pick_policy` 硬编码状态机与意图分类路由）。

## 核心架构

1. **全量实时多模态感知 + 轻量 3D 场景图（Scene Graph）**（`my_lekiwi_rl/semantic_memory.py`、`lekiwi_patrol_sim.py`、`robot_snapshot.py`、`action_tools.py`、`context_manager.py`）：
   - **方块轨迹去重与投放吸附**：将固定 12cm 匹配升级为最近邻 + 22cm 容差、绿色区域投放落点 36cm 吸附、以及 18cm 漂移重复轨迹自动合并，解决“3 个物块数成 4 个”的重复计数问题；
   - **3D 场景图环境地标建图**：基于现有 RGB-D（零额外显存）自动检测并 3D 反投影去重棕色大圆柱（`pillar`）、蓝灰障碍箱（`crate`）与棕色长台（`bench`），定位误差约 1~25cm，持久化暴露至 `observe_scene`；
   - 每一步决策直接向大模型提供：**实时前置摄像头 RGB 图像 + 地图位姿 `(x, y, yaw)` + 四向激光雷达净空距离 + 语义记忆（黄色方块/绿色区域）+ `[3D场景图-环境地标(已去重)]` + 真实执行轨迹**。
2. **双引擎统一后端**（`my_lekiwi_rl/llm_backend.py`）：
   - **Basalt (`--backend basalt`)**：直连本地 `http://127.0.0.1:18081/v1`（`Qwen4-35B-A3B-NVFP4`，32K 上下文 + GPU 动态多模态视觉 + `reasoning_effort=low`），常驻显存 8.5 GB，在 12GB RTX 5070 Ti 上为 MuJoCo/PPO 留出充足显存；
   - **Ollama (`--backend ollama`)**：直连本地 `http://127.0.0.1:11434/api/chat`（`qwen2.5vl:7b`，存储于 `D:\Ollama\models`）。
3. **自由感知—决策 ReAct 循环**（`my_lekiwi_rl/chat_agent.py`）：
   - 不再使用意图分类或代码状态机选工具，模型在每一步自主推理“当前位姿与净空如何、还缺什么信息、失败后怎么调整步长或换目标”，通过原生 Function Calling 自由调用 `explore_frontier`、`scan_360`、`move_relative`、`navigate_to`、`grasp_object`、`place_in_zone`、`recycle_object`、`cancel_task`；
   - 底层仅保留 MCP 安全护栏（阶段合法性校验、Nav2 避障、PPO 抓取、真实状态核验）与 Windows 快照并发重试。

## 一键启动交互式对话（推荐）

~~~powershell
Set-Location -LiteralPath 'C:\Users\Loyce Karina\Desktop\layout试一下\LeKiwi-V04'
.\run_chat.ps1                  # 默认使用 Basalt Qwen4-35B-A3B
.\run_chat.ps1 -Backend ollama  # 切换为本地 Ollama qwen2.5vl:7b 对照
~~~

可选参数：`-Seed 42`、`-Domain 98`、`-Backend basalt|ollama|auto`、`-WithRviz`。

## 单元测试与 SIL 验收

- 真实 stdio MCP 5 轮自由 ReAct 联调（Basalt `Qwen4-35B-A3B`）：`.\.venv\Scripts\python.exe -m my_lekiwi_rl.check_chat_mcp`（PASS，`verified=1`）
- 固定近距 SIL 联合仿真：
  - **[V0.5.0 Basalt Qwen4-35B-A3B 感知—决策一体化全闭环](evidence/chat-basalt-35b-sil.txt)**（163.2s，`rc=0`，`verified=1`）：
    1. 结合实时画面与语义记忆精准描述眼前方块、绿色带状区域、灰墙与棕色圆柱；
    2. “往左走两步”时先读净空试 0.5m 受阻，**自主反思并自适应改为 0.3m 成功移动至 `(0.00, 0.29)`**；
    3. “找物块放进绿色区域”时自主择近选择 2 号方块回收核验 1/1；
    4. 追问“刚刚做了哪些操作”完整准确回顾全部 3 步真实轨迹。
  - 历史 V0.4.4 3B 对比基线：[5 轮交互](evidence/chat-five-turn.txt)、[复合指令](evidence/chat-compound.txt)、[视觉看图](evidence/chat-vision-sil.txt)、[相对移动与问答](evidence/chat-move-qa-sil.txt)、[运行中插话取消](evidence/chat-interrupt.txt)。
- 尚未验证随机三房间大地图多轮统计和 STM32 实板 HIL。
