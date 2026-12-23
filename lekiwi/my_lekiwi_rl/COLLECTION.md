# LeKiwi 三种自主模式

窗口一在工程根目录执行 `wsl -d Ubuntu-24.04 --exec bash start_explore.sh`。同一端口只运行一个桥和调度节点。切换场景时先结束上一次的仿真和 ROS 进程，让 SLAM 清空旧地图。不要同时运行 ros2_auto_patrol.py。

窗口二在同一目录选一条命令执行。

```powershell
.\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.lekiwi_patrol_sim --explore --seed 42
.\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.lekiwi_patrol_sim --collect --seed 42
.\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.lekiwi_patrol_sim --survey-collect --seed 42
```

- explore 只建图和记录物体。
- collect 在发现地垫且至少有一个可用目标时启动回收。如果地垫附近尚未建图，先补扫。
- survey-collect 等到发现地垫和三个方块后开始回收。这里的勘察完成以发现目标为准，不要求所有地图栅格均已知。
- 两种回收模式使用同一个 PPO 权重。仅在重新看到目标、完成对准并停车后交给 PPO。空格暂停，P 恢复。仅在仿真使用，未做实板验收。

## 读日志

SEARCH 探索，PICK 去方块附近，ALIGN 近距离复核，GRASP 用 PPO 抓取，CLEAR 抓起后根据雷达短距退让，RETURN 搬运，PLACE 对准地垫，DROP 松爪。WAIT 表示等待重试。只有 DONE verified=3/3 表示仿真验收通过。Memory 的 tracks 数是历史轨迹数，不能当作已回收数量。

地垫和方块导航坐标来自 RGB-D 的 odom 记忆，通过 TF 变换到 map。会话 ID 和序号用于隔离旧的到点消息。地垫落点判定和夹持确认依赖 MuJoCo 仿真反馈，不能直接迁移真机。巡航轮廓固定，带物时形状可能不同。短距末端对准不经过 Nav2，尚未验证动态障碍物。

## 回归

`python -m my_lekiwi_rl.check_mission` 可验证模式门控和过期消息处理。check_collect 使用隔离的 ROS 栈、独立端口和无窗口仿真。--compact 是固定近距离夹取回归，不能代表随机三房间通过率。默认超时 600 秒，TEST_SECONDS 可覆盖。


## 仿真设定

- 直行路径全局预留半径 0.31 m，局部规划沿用包含腕部相机的八边形，原地旋转半径 0.43 m。
- CARRY 期间将 MuJoCo 接触求解参数 impratio 由 10 调至 100，降低长时间夹持的数值滑移。这是仿真调参，非硬件性能证明。
- 单件落地判定要求连续 8 个控制周期在地垫中心 ±0.26 m 范围内、高度接近地面并已松爪。计数使用实际物体 ID，完成时复查三件都在区内。
- 回收任务默认使用软件 PID。自动模式不提供方向键接管。独立测试不应复用正在运行的端口或 ROS 域。

## 三房间单次验收

--survey-collect --seed 42，SIL，非 compact。random100.log 记录 DONE verified=3/3，约 6 分 17 秒。4 次接近中有 1 次未能重新确认目标，返回搜索后完成 3 次抓取和投放。按仿真中不同方块的实际落点验收，视觉轨迹数不代表回收数。单次结果不能估计多种子成功率。
