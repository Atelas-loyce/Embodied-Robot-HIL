# 工程协作

- 开始前阅读 README.md 和 CHANGELOG.md，检查 git status，保留已有用户修改。每次功能变更在 CHANGELOG.md 追加日期、问题、改动文件、验证命令与结果、未验证事项。涉及运行方式时同步更新交接文档。
- 仅提交相关文件，不纳入密钥、虚拟环境和批量日志。运行场景位于独立仓库，修改后同步 docs/scenes 对应 XML 并核对差异。依赖升级时记录两个仓库的提交号。
- 保留三种模式、PPO 29/9 接口和 --stm32 COM5 路径。中文路径加载场景先进入 assets 再使用相对文件名。Windows 离屏渲染使用 spawn 子进程，避免与 passive viewer 同进程。
- WSL 先 source /opt/ros/jazzy/setup.bash 并 export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp。隔离测试使用独立 ROS 域及端口。不要在 C 盘下载大模型。
- 调度改动先运行 python -m my_lekiwi_rl.check_mission。分开记录单元测试、近距离回归、随机 SIL 和 HIL，禁止用轨迹数代替回收数。
