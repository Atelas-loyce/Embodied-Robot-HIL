# V0.4.2 · 本地只读 Robot MCP

原有仿真进程继续执行动作。开启 --mcp-state 后每约 0.2 秒向 .robot/state.json 发布一次最新状态，写盘在线程中执行。客户端拉起独立 stdio 子进程，通过 MCP 发现和调用工具。未开网络监听端口。每个副本只启动一个发布者，状态文件包含会话、坐标和时间，已排除出 Git。已关闭或超过 3 秒的状态拒绝查询。

## 运行

在本副本根目录打开 PowerShell。使用原仿真环境，新建的 .venv 只安装 MCP SDK。换电脑时需先按 README 准备模型和场景，并用 Python 3.11 创建 .venv、执行 .\.venv\Scripts\python.exe -m pip install -r requirements-mcp.txt。

第一个窗口启动 ROS 2，结束后按 Ctrl+C。

~~~powershell
wsl -d Ubuntu-24.04 -- bash -c 'source /opt/ros/jazzy/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=92 LEKIWI_PORT=16092 LEKIWI_NO_RVIZ=1 && bash start_explore.sh'
~~~

第二个窗口运行可视化任务，需本机 Ollama 运行 qwen2.5vl:3b。

~~~powershell
$py = "$HOME\Desktop\机器人强化学习感受一下\luwu_mjlab\.venv\Scripts\python.exe"
& $py -m my_lekiwi_rl.lekiwi_patrol_sim --agent --mcp-state --port 16092 --seed 42 --instruction "回收两个黄色方块，优先最近的"
~~~

第三个窗口查询。直接调用工具不需要模型，--ask 用 Ollama 按 MCP 返回的工具描述做一次选择，输出结构化结果。查询指定方块时用阿拉伯数字。

~~~powershell
$m = ".\.venv\Scripts\python.exe"
& $m -m my_lekiwi_rl.mcp_client
& $m -m my_lekiwi_rl.mcp_client --ask "现在已经回收了几个？"
& $m -m my_lekiwi_rl.mcp_client --ask "你发现了哪些方块？"
& $m -m my_lekiwi_rl.mcp_client get_object_info --object-id 1
& $m -m my_lekiwi_rl.mcp_client get_robot_state
& $m -m my_lekiwi_rl.mcp_client get_drop_zone
~~~

## 验证与边界

- 独立测试使用 .venv 中的 python -m my_lekiwi_rl.check_mcp --live。实际 Qwen 选择三个查询工具，协议调用另用构造状态验证，包含非法编号、单次观测过滤和过期状态。
- 近距联调在启动仿真前用 .venv 中的 python -m my_lekiwi_rl.check_mcp --watch，第二个窗口改用原环境运行 python -m my_lekiwi_rl.check_collect --compact --agent --mcp-state --port 16092 --seed 42 --instruction "只回收一个黄色方块，选最先发现的那个"。见[客户端输出](evidence/mcp042.txt)。MCP 读取进度，最终件数由退出时的仿真快照核验。
- 仅支持 SIL 的 --agent、--collect、--survey-collect。查询结果按最新状态返回，不能保证多次调用同一时刻。轨迹数不代表物体数。没有开放运动、取消或硬件控制，也未实现多轮对话。
