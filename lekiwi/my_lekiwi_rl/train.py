"""你的专属 LeKiwi 动态掉落抓取 (3 阶段门控版) 训练入口.

运行方式 (在项目根目录执行):
    纯训练 (最快): .\luwu_mjlab\.venv\Scripts\python.exe -u -m my_lekiwi_rl.train
    边训练边看 3D: .\luwu_mjlab\.venv\Scripts\python.exe -u -m my_lekiwi_rl.train --render
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
import mujoco.viewer
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from my_rl_framework.algo import ActorCritic, PPOAgent, RolloutBuffer
from .env import ParallelLeKiwiPickEnv, PickRewardConfig

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 LeKiwi 动态掉落抓取策略")
    parser.add_argument("--render", action="store_true", help="边训练边弹出 MuJoCo 3D 窗口实时观看第 0 号考场")
    parser.add_argument("--resume", action="store_true", help="从 checkpoints/lekiwi_pick_best.pt 断点续训")
    parser.add_argument("--iters", type=int, default=300, help="本次训练轮数 (默认 300)")
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cpu"

    # ================== 1. 你以后调参主要改这里 ==================
    num_envs = 32         # 32 个考场真正多核并行 (每轮采集 6400 步，梯度更稳!)
    num_workers = 8       # 开 8 个独立 CPU 进程并行跑 MuJoCo
    num_steps = 200       # 每回合 4.0 秒 @ 50Hz
    num_iters = args.iters  # 总训练轮数 (可通过 --iters 指定)
    hidden_dims = (128, 128)
    init_std = 0.45       # 降低初始噪声，配合低学习率防止 std 后期爆炸
    lr = 3e-4             # PPO 黄金学习率
    clip_eps = 0.2
    gamma = 0.99
    gae_lambda = 0.95

    reward_cfg = PickRewardConfig(
        w_aim=1.5,
        w_dist=2.5,
        w_close=2.5,
        w_base_guide=1.0,
        w_jaw_open=0.3,
        w_jaw_close=3.0,
        w_touch_one=0.8,
        w_grasp=6.0,
        w_center=3.0,
        w_lift=250.0,
        w_lift_vel=2.0,
        w_lift_success=25.0,
        lift_target_h=0.08,
        w_action_rate=0.02,
    )
    # ============================================================

    env = ParallelLeKiwiPickEnv(
        num_envs=num_envs,
        num_workers=num_workers,
        reward_cfg=reward_cfg,
        max_steps=num_steps,
        device=device,
        enable_render=args.render,
    )
    policy = ActorCritic(env.obs_dim, env.act_dim, hidden_dims=hidden_dims, init_std=init_std).to(device)
    best_ckpt_path = CKPT_DIR / "lekiwi_pick_best.pt"
    if args.resume and best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        policy.load_state_dict(ckpt["state_dict"])
        print(f"已加载断点权重继续训练: {best_ckpt_path}")
    agent = PPOAgent(
        policy,
        lr=lr,
        clip_eps=clip_eps,
        num_epochs=5,
        num_mini_batches=16,
        value_coef=0.5,
        entropy_coef=0.001,
    )
    buffer = RolloutBuffer(num_steps, num_envs, env.obs_dim, env.act_dim, device)

    # 启动时打印真正生效的配置，防止改了参数没生效
    print("=" * 76)
    print("项目         : my_lekiwi_rl (动态掉落瞄准 -> 静止解锁移动 -> 双指夹起举高)")
    print(f"Obs / Act    : {env.obs_dim} / {env.act_dim} | Hidden: {hidden_dims}")
    print(
        f"PPO生效参数  : lr={agent.optimizer.param_groups[0]['lr']} | "
        f"clip={agent.clip_eps} | gamma={gamma} | lambda={gae_lambda}"
    )
    print(f"Reward生效参数: {asdict(reward_cfg)}")
    print("=" * 76)

    obs = env.reset()
    best_reward = -1e9
    hist_it, hist_rew, hist_dist, hist_aim, hist_pinch = [], [], [], [], []

    viewer = None
    last_sync = 0.0
    if args.render:
        viewer = mujoco.viewer.launch_passive(env.render_model, env.render_data)
        viewer.cam.lookat[:] = [0.22, 0.0, 0.02]
        viewer.cam.distance = 1.25
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -24
        print("已开启实时 3D 监控窗口 (正在直播第 0 号考场，关闭窗口后训练仍会在后台继续)。")

    t0 = time.time()
    try:
        for it in range(1, num_iters + 1):
            ep_reward = 0.0
            dist_acc = 0.0
            aim_acc = 0.0
            pinch_acc = 0.0
            lift_acc = 0.0
            height_acc = 0.0

            for _ in range(num_steps):
                with torch.no_grad():
                    action, log_prob, value = policy.act(obs)
                next_obs, reward, done, info = env.step(action)
                buffer.add(obs, action, log_prob, reward, done, value)

                if viewer is not None and viewer.is_running():
                    now = time.perf_counter()
                    if now - last_sync >= 0.033:  # 限频 30 FPS 刷新画面，几乎不拖慢训练速度
                        viewer.sync()
                        last_sync = now

                ep_reward += float(reward.mean().item())
                dist_acc += info["mean_dist"]
                aim_acc += info["mean_aim"]
                pinch_acc += info["pinch_rate"]
                lift_acc += info["lift_rate"]
                height_acc += info["mean_height"]
                obs = next_obs

            with torch.no_grad():
                _, _, last_val = policy.act(obs)
            buffer.compute_gae(last_val, gamma=gamma, gae_lambda=gae_lambda)
            stats = agent.update(buffer)

            mean_dist_cm = (dist_acc / num_steps) * 100.0
            mean_aim = aim_acc / num_steps
            pinch_pct = (pinch_acc / num_steps) * 100.0
            lift_pct = (lift_acc / num_steps) * 100.0
            mean_h_cm = (height_acc / num_steps) * 100.0

            hist_it.append(it)
            hist_rew.append(ep_reward)
            hist_dist.append(mean_dist_cm)
            hist_aim.append(mean_aim)
            hist_pinch.append(pinch_pct)

            # 自动保存历史最高分模型
            if ep_reward > best_reward:
                best_reward = ep_reward
                torch.save(
                    {
                        "obs_dim": env.obs_dim,
                        "act_dim": env.act_dim,
                        "hidden_dims": hidden_dims,
                        "state_dict": policy.state_dict(),
                        "reward_cfg": asdict(reward_cfg),
                    },
                    CKPT_DIR / "lekiwi_pick_best.pt",
                )

            if it == 1 or it % 10 == 0 or it == num_iters:
                print(
                    f"Iter {it:3d}/{num_iters} | "
                    f"得分: {ep_reward:7.2f} | "
                    f"均距: {mean_dist_cm:4.1f}cm | "
                    f"夹住: {pinch_pct:4.1f}% | "
                    f"举高均: {mean_h_cm:4.2f}cm | "
                    f"举起率: {lift_pct:4.1f}% | "
                    f"std: {stats['action_std']:.3f} | "
                    f"{time.time() - t0:5.1f}s"
                )
    finally:
        if viewer is not None:
            viewer.close()
        env.close()

    # 保存最终曲线图
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(hist_it, hist_rew, color="#2563eb", linewidth=2)
    axes[0].set_title("Episode Reward")
    axes[0].set_xlabel("Iteration")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hist_it, hist_dist, color="#dc2626", linewidth=2)
    axes[1].set_title("Gripper-to-Cube Dist (cm)")
    axes[1].set_xlabel("Iteration")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(hist_it, hist_pinch, color="#16a34a", linewidth=2, label="Pinch %")
    axes[2].set_title("Pinch Contact Rate (%)")
    axes[2].set_xlabel("Iteration")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    curve_path = CKPT_DIR / "lekiwi_pick_curve.png"
    fig.savefig(curve_path, dpi=150)
    plt.close(fig)
    print(f"\n最佳模型已保存至: {CKPT_DIR / 'lekiwi_pick_best.pt'}")
    print(f"训练曲线已保存至: {curve_path}")


if __name__ == "__main__":
    main()
