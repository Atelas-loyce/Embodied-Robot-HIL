"""在 MuJoCo 3D 窗口中实时验收你的 LeKiwi 动态掉落方块抓取策略.

运行方式:
    .\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.play
"""

from __future__ import annotations

import time
from pathlib import Path

import mujoco
import mujoco.viewer
import torch

from my_rl_framework.algo import ActorCritic
from .env import LeKiwiDynamicPickEnv

CKPT_PATH = Path(__file__).resolve().parent / "checkpoints" / "lekiwi_pick_best.pt"


def main() -> None:
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"找不到模型权重 {CKPT_PATH}，请先运行 my_lekiwi_rl.train 训练！")

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    policy = ActorCritic(
        obs_dim=ckpt["obs_dim"],
        act_dim=ckpt["act_dim"],
        hidden_dims=tuple(ckpt["hidden_dims"]),
    )
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()

    env = LeKiwiDynamicPickEnv(max_steps=240, seed=2026)
    obs = env.reset()
    print("3D 窗口已启动：观察 阶段1(方块掉落滚动，小车锁定、夹爪瞄准) -> 阶段2(方块静止、小车开过去夹起举高)！")

    control_dt = env.model.opt.timestep * env.substeps
    episode = 1
    unlocked_printed = False

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.22, 0.0, 0.02]
        viewer.cam.distance = 1.25
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -24

        while viewer.is_running():
            t0 = time.perf_counter()
            with torch.no_grad():
                obs_t = torch.from_numpy(obs).unsqueeze(0)
                action = policy.act_deterministic(obs_t).squeeze(0).numpy()

            obs, _rew, done, info = env.step(action)
            viewer.sync()

            if info["settled"] > 0.5 and not unlocked_printed:
                print(f"  [第 {episode:02d} 轮] 方块已停稳 -> 底盘解锁，开始移动抓取！")
                unlocked_printed = True

            if done > 0.5:
                print(
                    f"[第 {episode:02d} 轮结束] 末端距: {info['ee_dist'] * 100:.1f}cm | "
                    f"方块离地: {info['cube_height'] * 100:.1f}cm | "
                    f"夹住={int(info['pinched'])} 举起={int(info['lifted'])}"
                )
                episode += 1
                unlocked_printed = False
                obs = env.reset()

            dt = time.perf_counter() - t0
            if dt < control_dt:
                time.sleep(control_dt - dt)


if __name__ == "__main__":
    main()
