# V0.4.3 · 本机 SIL 的 ReAct 回收任务

在本副本根目录打开两个 PowerShell，先检查本机 Ollama 已有 qwen2.5vl:3b。复现依赖见 [MCP](MCP.md)。第一窗口启动一次隔离的 ROS 图，域及端口应空闲。

~~~powershell
wsl -d Ubuntu-24.04 -- bash -c 'source /opt/ros/jazzy/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=97 LEKIWI_PORT=16097 LEKIWI_NO_RVIZ=1 && bash start_explore.sh'
~~~

第二窗口输入以下命令。仿真使用原 Python，决策进程自动调用本副本 .venv 中的 Python 并启动 stdio MCP 子进程。每轮结束后在第一窗口 Ctrl+C，再重启两端。

~~~powershell
$py = "$HOME\Desktop\机器人强化学习感受一下\luwu_mjlab\.venv\Scripts\python.exe"
& $py -m my_lekiwi_rl.check_collect --compact --react --port 16097 --seed 42 --instruction "先找齐三个黄色方块，再回收最近的一个"
~~~

上面是无界面、固定近距布局。若要看 MuJoCo 窗口，另起一轮执行下方三房间命令。三房间长程尚未验收。

~~~powershell
& $py -m my_lekiwi_rl.lekiwi_patrol_sim --react --port 16097 --seed 42 --instruction "回收两个黄色方块，优先最近的"
~~~

### 运行时分工

1. 仿真侧解析回收数量和目标约束。首次发现锁定、先调查、远近排序、冷却与回收区确认均由执行器限制。距离按当前机器人位置计算。
2. 客户端通过 MCP 获取工具描述，用 observe_scene 获取当前阶段、核验数量及许可目标。Qwen 每轮根据原始指令、最新观察与最近四条结果选择菜单项，客户端映射为工具和参数。查看日志中的 observation、call、result 与 Skill。被受理和已完成分开记录。
3. 空闲时可查询记忆。缺目标时允许 explore_frontier 或 scan_360，有目标时允许 grasp_object 或 recycle_object。抓稳后 HOLD 状态允许 place_in_zone。受限菜单降低了误选风险，也限制了自主规划范围。模型不决定电机输出。查询每轮去重，决策预算 32 步，持物额外最多 4 步。
4. 探索在观测变化或 25 秒仿真预算结束后返回，扫描复用机械臂扫掠半径检查。navigate_to 接收 odom 坐标并由 ROS 检查地图和净空。坐标导航和取消留给显式调用，不交给当前回收策略自由生成。提交绑定本地会话与阶段序号，过期命令丢弃。仅供可信单用户环境，本地文件没有额外身份认证。
5. 每轮独立写入 .robot/会话编号/，不进入 Git。旧 --agent、--collect、--survey-collect、--explore 和只读 MCP 保留。--react 禁止固定场景模式和 STM32。若模型退出、步数耗尽或失去反馈，不再派发新动作，既有技能可能继续执行或保持夹持。此时检查窗口并结束仿真。

第三窗口可使用启动日志 [ReAct] session 后的编号。取消只在探索、扫描、坐标导航、接近或对准时接受。检查仿真出现 CANCELLED 确认，取消不会重启任务，不能替代急停。

~~~powershell
$id = "替换为本次32位编号"
.\.venv\Scripts\python.exe -m my_lekiwi_rl.mcp_client --session $id get_task_progress
.\.venv\Scripts\python.exe -m my_lekiwi_rl.mcp_client --session $id --cancel
~~~

### 验收记录

| 近距指令 | 模型调用与结果 |
|---|---|
| [回收一个黄色方块，分步执行，先抓稳最近的那个，再放到绿色回收区](evidence/react-split.txt) | grasp_object → grasped → place_in_zone，1/1 |
| [回收两个黄色方块，优先最近的](evidence/react-double.txt) | 两轮 list_discoveries 与 recycle_object，目标 1、2，2/2 |
| [先找齐三个黄色方块，再回收最近的一个](evidence/react-survey.txt) | scan_360 后从两条增至三条，分步抓取和投放，1/1 |

以上是三个独立任务的事件节选。轨迹可能重复，不能用于估算真实物体总数。首次启动曾因快照陈旧退出，增加有限等待后重跑。分步测试曾出现 Windows 快照替换冲突，后续在后台线程短暂重试。第二件回收和先调查任务均有额外调整或查询。未验证随机地图成功率、连续多轮对话、独立坐标导航实机效果及中途取消真机行为。

原解释器运行 python -m my_lekiwi_rl.check_actions、check_mission、check_agent、check_discoveries。MCP 解释器运行 python -m my_lekiwi_rl.check_mcp 和 check_action_mcp。后者使用临时快照校验七个动作的协议提交，不代表七项都完成真实仿真。WSL 域 93 的 check_frontier.py 使用模拟动作服务器。
