# V0.4 · 按首次发现回收

问题是如何让“拿最先发现的那个”在机器人移动和导航失败后仍指向同一件物体。

| 开源参考 | 借鉴点 | 本项目取舍 |
|---|---|---|
| [NASA JPL ROSA](https://github.com/nasa-jpl/rosa/wiki/Custom-Agents) | 用自定义工具适配机器人 | 只向模型提供本轮可用技能 |
| [RobotecAI RAI](https://github.com/RobotecAI/rai) | 将感知、工具和评测分开 | 既跑固定观察测试，也跑闭环仿真 |
| [ROS MCP Server](https://github.com/robotmcp/ros-mcp-server) | 通过统一接口访问 ROS 状态和动作 | 保留现有 TCP 与 Nav2，不向模型开放任意话题发布 |

本轮未引入以上框架依赖。Qwen 解析完整指令，生成 first_seen 意图。执行器根据意图调用只读 list_discoveries，按首次观测的时间戳排列至少被观察两次的轨迹。同帧按建轨编号排序。回收区已确认且满足调查条件时锁定首个编号。模型收到锁定编号、记录摘要及当下可执行工具，选择 explore_frontier 或 recycle_ID。执行器复查白名单，复合技能继续使用原导航、抓取、投放与验证程序。

查询由执行器触发，模型没有自由查询任意数据库。记录限当前会话，时间为观察处理时间。首次决策后才确认的轨迹不会更换锁定目标。轨迹丢失、重复或目标已在区内时可能持续搜索，暂未加入询问用户改选的机制。只支持单件首次发现任务，不支持对话中途改令。

## 在本机验证

在本副本根目录打开 PowerShell。沿用原工程虚拟环境及本地 Ollama。

~~~powershell
$py = "$HOME\Desktop\机器人强化学习感受一下\luwu_mjlab\.venv\Scripts\python.exe"
& $py -m my_lekiwi_rl.check_discoveries --live
~~~

固定观察测试先输入 1.3 m 远方块，再输入 0.4 m 近方块，并反转内存列表。首次选择使用真实模型，失败冷却和重试刻意注入错误编号。距离差异由测试构造，没有运行物理仿真。

完整近距 SIL 需两个终端均进入本副本。第一个运行以下命令。

~~~powershell
wsl -d Ubuntu-24.04 -- bash -c 'source /opt/ros/jazzy/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=91 LEKIWI_PORT=16091 LEKIWI_NO_RVIZ=1 && bash start_explore.sh'
~~~

第二个定义上方 $py 后运行以下命令。测试结束后在第一个终端 Ctrl+C。

~~~powershell
& $py -m my_lekiwi_rl.check_collect --compact --agent --port 16091 --seed 42 --instruction "只回收一个黄色方块，选最先发现的那个"
~~~

[近距日志节选](evidence/agent04-compact.txt) 中两个方块同帧出现，首号也最近，完成 1/1。该轮只验证链路。后续应加入查询工具自主选择、澄清与任务修订，并在随机场景测量误选率。
