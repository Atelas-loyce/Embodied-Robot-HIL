"""PPO (Proximal Policy Optimization) + Actor-Critic 纯 PyTorch 实现."""

import torch
import torch.nn as nn
from torch.distributions import Normal

from .buffer import RolloutBuffer


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        layers.append(nn.ELU())
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """演员-评论家双网络架构:
    - Actor  (演员): 输入 obs -> 输出高斯动作均值 mean，配合可学习的探索噪声 std 采样动作。
    - Critic (评论家): 输入 obs -> 输出标量状态价值 V(s)，只在训练时指导 Actor，部署时直接丢弃。
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        init_std: float = 0.8,
    ):
        super().__init__()
        self.actor_mean = _build_mlp(obs_dim, hidden_dims, act_dim)
        self.critic = _build_mlp(obs_dim, hidden_dims, 1)
        # 探索标准差参数 (用 log_std 存储保证 exp 后永远为正)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(torch.tensor(init_std).log())))

    @property
    def action_std(self) -> torch.Tensor:
        return self.log_std.exp().clamp(min=0.05, max=2.0)

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """采集阶段调用: 按高斯分布随机探索采样动作，同时返回 log_prob 和 Critic 估值。"""
        mean = self.actor_mean(obs)
        dist = Normal(mean, self.action_std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, value

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        """推理/验收阶段调用: 去掉探索噪声，直接输出最确定的均值动作。"""
        return self.actor_mean(obs)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """训练更新阶段调用: 重新评估旧动作在新网络下的 log_prob、分布熵 entropy 和价值 V(s)。"""
        mean = self.actor_mean(obs)
        dist = Normal(mean, self.action_std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return log_prob, entropy, value


class PPOAgent:
    """PPO 算法更新器: 用 ±clip_eps 紧箍咒稳步更新 Actor 和 Critic 参数。"""

    def __init__(
        self,
        policy: ActorCritic,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        num_epochs: int = 5,
        num_mini_batches: int = 4,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 1.0,
    ):
        self.policy = policy
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.num_epochs = num_epochs
        self.num_mini_batches = num_mini_batches
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        """利用 RolloutBuffer 里采集好的一整批轨迹更新网络参数，返回监控指标。"""
        total_actor_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        n_updates = 0

        for _ in range(self.num_epochs):
            for obs, actions, old_log_probs, advantages, returns, _old_values in buffer.iter_minibatches(
                self.num_mini_batches
            ):
                new_log_probs, entropy, values = self.policy.evaluate(obs, actions)

                # 【第 2 处核心公式: PPO Clip 截断损失】
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                # Critic 评论家损失: 让预测估值 values 尽量贴近真实算出来的 returns
                value_loss = nn.functional.mse_loss(values, returns)
                entropy_loss = -entropy.mean()

                loss = actor_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_actor_loss += float(actor_loss.item())
                total_value_loss += float(value_loss.item())
                total_entropy += float(entropy.mean().item())
                n_updates += 1

        buffer.clear()
        return {
            "actor_loss": total_actor_loss / n_updates,
            "value_loss": total_value_loss / n_updates,
            "entropy": total_entropy / n_updates,
            "action_std": float(self.policy.action_std.mean().item()),
        }
