# 课程演示 · 中文指令控制 LeKiwi

先确保本机 Ollama 在 127.0.0.1:11434 运行，ollama list 中有 qwen2.5vl:3b。模型目录为 D:\Ollama\models。无需下载新权重。先关闭旧的导航和仿真。两个 PowerShell 分别进入 README 中的工程根目录。

窗口一启动建图和导航

~~~powershell
wsl -d Ubuntu-24.04 --exec bash start_explore.sh
~~~

窗口二运行 Agent

~~~powershell
.\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.lekiwi_patrol_sim --agent --seed 42 --instruction "只回收最近的一个黄色方块"
~~~

省略 --instruction 会在启动时提示输入一次。任务执行期间空格暂停，P 恢复。每轮重新启动两端，清空旧地图。仅支持随机布局 SIL，不连接 STM32。旧的 --explore、--collect、--survey-collect 保留。

## 演示设计

- 只回收最近的一个黄色方块。已找到地垫且有候选时就可行动，最近指当前可用目标到车体的平面距离。
- 先找齐三个黄色方块，再回收最远的两个。先等地垫和三条确认轨迹，再逐次选目标。可能重复跟踪，找齐不等于地图全覆盖。
- 回收全部黄色方块。未指定顺序时模型可自行选择候选。

## 看懂控制台

plan 显示解析并校验后的数量、排序与勘察要求。observation 记录地垫是否已知、候选距离、剩余数量和上一轮结果。action 中 proposed 是模型返回，executed 是实际执行，source 为 ollama 或 fallback。discard_stale 表示推理期间候选已变。result 为技能执行反馈。DONE verified=N/N 才代表任务完成。用 PowerShell 的 Tee-Object 保存输出时请注意任务文本也会写入日志。

本地模型使用 Ollama 受限 JSON 生成。代码按白名单分派 explore_frontier 和 recycle_ID 两类技能。SEARCH 默认继续前沿探索，有可用目标且满足计划时优先回收。模型只在状态变化时异步选目标，启动任务解析是同步的。规则检查明确的数量和远近偏好。启动解析失败退出，运行中超时、非法 ID 或违反偏好时回退到有效候选。失败目标有 12 仿真秒冷却，重新观测后可再选。返回与投放重试由原控制逻辑处理。

recycle_ID 复用 Nav2 接近、视觉复核、PPO 抓取、返航和落点判定。底层沿用 COLLECT 通信协议。模型读取结构化记忆，不直接读取图像或输出电机动作。自然语言解析可能误判，仅用于黄色方块回收的单一肯定指令，开场检查 plan。夹持和落点使用仿真反馈。

## 分层验证

在项目虚拟环境运行 python -m my_lekiwi_rl.check_mission 和 python -m my_lekiwi_rl.check_agent --live。后者先注入错误 ID 和超时，再调用本地模型解析两条任务并打印同一组候选的远近选择。真实 ROS 仿真另测。check_collect --compact 使用固定近距摆放，不能当作随机三房间成功率。
