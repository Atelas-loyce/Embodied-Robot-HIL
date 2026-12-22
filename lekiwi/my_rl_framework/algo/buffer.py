"""RolloutBuffer: PPO 经验轨迹池与 GAE (广义优势估计) 计算器."""

import torch


class RolloutBuffer:
    """存储一批在线采集的并行环境轨迹，并在采集结束后计算 Advantage 与 Return。

    张量形状约定:
      T: num_steps (每个环境每次采集的步数，例如 24 或 64 步)
      N: num_envs  (并行环境数量，例如 16 或 64 个)
    """

    def __init__(self, num_steps: int, num_envs: int, obs_dim: int, act_dim: int, device: str):
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.device = device
        self.step = 0

        self.obs = torch.zeros((num_steps, num_envs, obs_dim), device=device)
        self.actions = torch.zeros((num_steps, num_envs, act_dim), device=device)
        self.log_probs = torch.zeros((num_steps, num_envs), device=device)
        self.rewards = torch.zeros((num_steps, num_envs), device=device)
        self.dones = torch.zeros((num_steps, num_envs), device=device)
        self.values = torch.zeros((num_steps, num_envs), device=device)

        self.advantages = torch.zeros((num_steps, num_envs), device=device)
        self.returns = torch.zeros((num_steps, num_envs), device=device)

    def add(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """存入当前 1 步 (覆盖 N 个并行环境) 的采样数据。"""
        assert self.step < self.num_steps, "Buffer 已满，请先调用 compute_returns_and_advantages() 并 clear()"
        self.obs[self.step].copy_(obs)
        self.actions[self.step].copy_(action)
        self.log_probs[self.step].copy_(log_prob)
        self.rewards[self.step].copy_(reward)
        self.dones[self.step].copy_(done)
        self.values[self.step].copy_(value)
        self.step += 1

    def compute_gae(self, last_value: torch.Tensor, gamma: float = 0.99, gae_lambda: float = 0.95) -> None:
        """从最后一步倒推，计算每一步的 GAE 优势值 (Advantage) 与目标回报 (Return)。

        核心公式 (倒序 t = T-1, ..., 0):
          mask = 1.0 - self.dones[t]   (如果这一步摔死/结束了，后面就没有未来价值，mask=0)
          1) TD 误差 delta = 这一步实际奖励 + gamma * 下一刻Critic估值 * mask - 这一刻Critic估值
          2) 累积优势 last_gae = delta + gamma * gae_lambda * mask * last_gae
        """
        last_gae = torch.zeros(self.num_envs, device=self.device)
        for t in reversed(range(self.num_steps)):
            next_value = last_value if t == self.num_steps - 1 else self.values[t + 1]
            mask = 1.0 - self.dones[t]

            # 【第 1 处核心公式: GAE 优势估计】
            delta = self.rewards[t] + gamma * next_value * mask - self.values[t]
            last_gae = delta + gamma * gae_lambda * mask * last_gae

            self.advantages[t] = last_gae

        # 目标总回报 Return = 优势 + 当前状态原本估值 (用来训练 Critic 评论家更准)
        self.returns = self.advantages + self.values

    def iter_minibatches(self, num_mini_batches: int):
        """把 (T, N) 拉平为 (T*N, ...)，打乱顺序后切成小批量喂给 PPO 更新。"""
        total = self.num_steps * self.num_envs
        batch_size = total // num_mini_batches
        indices = torch.randperm(total, device=self.device)

        b_obs = self.obs.reshape(total, -1)
        b_actions = self.actions.reshape(total, -1)
        b_log_probs = self.log_probs.reshape(total)
        b_advantages = self.advantages.reshape(total)
        b_returns = self.returns.reshape(total)
        b_values = self.values.reshape(total)

        # Advantage 标准化（均值0、方差1），是 PPO 稳定收敛的关键工程技巧
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        for start in range(0, total, batch_size):
            idx = indices[start : start + batch_size]
            yield (
                b_obs[idx],
                b_actions[idx],
                b_log_probs[idx],
                b_advantages[idx],
                b_returns[idx],
                b_values[idx],
            )

    def clear(self) -> None:
        self.step = 0
