"""
Pure-PyTorch Action-Masked PPO, Unconstrained PPO, Masked A2C Fallback,
and Rule-Based Thermostat Baseline for Constrained Thermal-Energy Control.

Key neuro-symbolic mechanism:
- Invalid actions flagged by the Brick/SHACL shield have their actor logits
  replaced with `-1e8` strictly BEFORE constructing `torch.distributions.Categorical`.
- Uses decoupled 2-layer 64-unit Actor and Critic MLPs with linear LR annealing
  for stable CPU training without external RL wrapper dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.building_env import BuildingCoordEnv
from src.kg_shield import NUM_ACTIONS, SAFE_FALLBACK_ACTION_ID

MASK_LOGIT_FILL: float = -1e8


def set_global_seeds(seed: int) -> None:
    """Sets deterministic NumPy and PyTorch CPU seeds."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def _ortho_linear(in_dim: int, out_dim: int, gain: float) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCriticNet(nn.Module):
    """Decoupled two-layer 64-unit Actor and Critic MLPs (pure PyTorch, CPU-lightweight)."""

    def __init__(self, obs_dim: int = 10, action_dim: int = NUM_ACTIONS, hidden_dim: int = 64) -> None:
        super().__init__()
        self.actor_net = nn.Sequential(
            _ortho_linear(obs_dim, hidden_dim, gain=math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(hidden_dim, hidden_dim, gain=math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(hidden_dim, action_dim, gain=0.01),
        )
        self.critic_net = nn.Sequential(
            _ortho_linear(obs_dim, hidden_dim, gain=math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(hidden_dim, hidden_dim, gain=math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_linear(hidden_dim, 1, gain=1.0),
        )

    def forward(
        self,
        obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes (masked_logits, state_value).
        When `action_mask` is provided (bool tensor), invalid logits are set to `-1e8`.
        """
        logits = self.actor_net(obs)
        value = self.critic_net(obs).squeeze(-1)

        if action_mask is not None:
            mask_bool = action_mask.to(dtype=torch.bool, device=logits.device)
            fill = torch.full_like(logits, MASK_LOGIT_FILL)
            logits = torch.where(mask_bool, logits, fill)

        return logits, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Samples (or evaluates) an action under the masked Categorical distribution."""
        logits, value = self.forward(obs, action_mask=action_mask)
        dist = Categorical(logits=logits)

        if action is None:
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


@dataclass
class PPOConfig:
    """Hyperparameters tuned for converged, state-adaptive CPU policies (~1 min/agent)."""

    seed: int = 42
    algorithm: str = "ppo"          # "ppo" (primary) or "a2c" (fast CPU fallback)
    use_action_mask: bool = True    # True -> SHACL-Masked, False -> Unconstrained
    total_episodes: int = 800       # 800 * 96 = 76,800 environment steps (200 PPO updates)
    episodes_per_update: int = 4    # 384 transitions per rollout update
    ppo_epochs: int = 6
    minibatch_size: int = 96
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    lr: float = 5e-4
    lr_end: float = 5e-5
    value_coef: float = 0.50
    entropy_coef: float = 0.012
    max_grad_norm: float = 0.50
    hidden_dim: int = 64


class MaskedPPOAgent:
    """
    Pure-PyTorch PPO (with optional A2C fallback) supporting both
    SHACL-Masked (`use_action_mask=True`) and Unconstrained (`use_action_mask=False`) modes.
    """

    def __init__(self, config: Optional[PPOConfig] = None, obs_dim: int = 10) -> None:
        self.config = config if config is not None else PPOConfig()
        set_global_seeds(self.config.seed)
        self.device = torch.device("cpu")
        self.net = ActorCriticNet(
            obs_dim=obs_dim,
            action_dim=NUM_ACTIONS,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.config.lr, eps=1e-5)

    @torch.no_grad()
    def select_action(
        self,
        obs: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> int:
        """Selects a discrete action ID, respecting SHACL mask when `use_action_mask=True`."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t: Optional[torch.Tensor] = None
        if self.config.use_action_mask and action_mask is not None:
            mask_t = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device).unsqueeze(0)

        action_t, _, _, _ = self.net.get_action_and_value(
            obs_t, action_mask=mask_t, deterministic=deterministic
        )
        action_id = int(action_t.item())

        if self.config.use_action_mask and action_mask is not None and not bool(action_mask[action_id]):
            return SAFE_FALLBACK_ACTION_ID
        return action_id

    @staticmethod
    def _compute_gae(
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        gamma: float,
        gae_lambda: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes Generalized Advantage Estimation (GAE) and bootstrapped returns."""
        n = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_non_terminal = 1.0 - float(dones[t])
            next_val = float(values[t + 1]) if (t + 1 < n and next_non_terminal > 0.0) else 0.0
            delta = float(rewards[t]) + gamma * next_val * next_non_terminal - float(values[t])
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        return advantages, returns

    def train(self, env: BuildingCoordEnv) -> Dict[str, Any]:
        """
        Trains the Actor-Critic policy on CPU with linear LR annealing and returns metrics.
        """
        cfg = self.config
        set_global_seeds(cfg.seed)
        t0 = time.perf_counter()

        num_updates = max(1, math.ceil(cfg.total_episodes / cfg.episodes_per_update))
        update_idx = 0

        episode_rewards: List[float] = []
        episode_violations: List[int] = []

        obs_buf: List[np.ndarray] = []
        mask_buf: List[np.ndarray] = []
        act_buf: List[int] = []
        logp_buf: List[float] = []
        rew_buf: List[float] = []
        done_buf: List[bool] = []
        val_buf: List[float] = []

        for ep in range(cfg.total_episodes):
            obs, info = env.reset(seed=cfg.seed + ep)
            ep_reward = 0.0
            ep_viols = 0
            done = False

            while not done:
                mask_np = np.asarray(info["action_mask"], dtype=bool)
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                mask_t = (
                    torch.as_tensor(mask_np, dtype=torch.bool, device=self.device).unsqueeze(0)
                    if cfg.use_action_mask
                    else None
                )

                with torch.no_grad():
                    act_t, logp_t, _, val_t = self.net.get_action_and_value(
                        obs_t, action_mask=mask_t, deterministic=False
                    )

                action_id = int(act_t.item())
                next_obs, reward, terminated, truncated, next_info = env.step(action_id)
                done = bool(terminated or truncated)

                obs_buf.append(obs)
                mask_buf.append(mask_np)
                act_buf.append(action_id)
                logp_buf.append(float(logp_t.item()))
                rew_buf.append(float(reward))
                done_buf.append(done)
                val_buf.append(float(val_t.item()))

                ep_reward += float(reward)
                if next_info.get("shacl_violated", False):
                    ep_viols += 1

                obs = next_obs
                info = next_info

            episode_rewards.append(ep_reward)
            episode_violations.append(ep_viols)

            is_update_boundary = ((ep + 1) % cfg.episodes_per_update == 0) or (ep + 1 == cfg.total_episodes)
            if is_update_boundary and len(obs_buf) > 0:
                frac = 1.0 - (update_idx / float(num_updates))
                lr_now = cfg.lr_end + frac * (cfg.lr - cfg.lr_end)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_now

                self._update_policy(obs_buf, mask_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf)
                update_idx += 1
                obs_buf.clear()
                mask_buf.clear()
                act_buf.clear()
                logp_buf.clear()
                rew_buf.clear()
                done_buf.clear()
                val_buf.clear()

        wall_time_s = time.perf_counter() - t0
        return {
            "algorithm": cfg.algorithm,
            "use_action_mask": cfg.use_action_mask,
            "total_episodes": cfg.total_episodes,
            "wall_time_s": round(wall_time_s, 2),
            "episode_rewards": episode_rewards,
            "episode_violations": episode_violations,
            "mean_last40_reward": float(np.mean(episode_rewards[-40:])),
            "total_train_violations": int(sum(episode_violations)),
        }

    def _update_policy(
        self,
        obs_list: List[np.ndarray],
        mask_list: List[np.ndarray],
        act_list: List[int],
        logp_list: List[float],
        rew_list: List[float],
        done_list: List[bool],
        val_list: List[float],
    ) -> None:
        """Executes a PPO (or single-pass A2C fallback) gradient step on the collected rollout."""
        cfg = self.config
        rewards_np = np.asarray(rew_list, dtype=np.float32)
        values_np = np.asarray(val_list, dtype=np.float32)
        dones_np = np.asarray(done_list, dtype=np.float32)

        adv_np, ret_np = self._compute_gae(
            rewards_np, values_np, dones_np, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda
        )
        adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

        b_obs = torch.as_tensor(np.asarray(obs_list), dtype=torch.float32, device=self.device)
        b_mask = (
            torch.as_tensor(np.asarray(mask_list), dtype=torch.bool, device=self.device)
            if cfg.use_action_mask
            else None
        )
        b_act = torch.as_tensor(np.asarray(act_list), dtype=torch.long, device=self.device)
        b_old_logp = torch.as_tensor(np.asarray(logp_list), dtype=torch.float32, device=self.device)
        b_adv = torch.as_tensor(adv_np, dtype=torch.float32, device=self.device)
        b_ret = torch.as_tensor(ret_np, dtype=torch.float32, device=self.device)

        if cfg.algorithm.lower() == "a2c":
            _, new_logp, entropy, new_val = self.net.get_action_and_value(
                b_obs, action_mask=b_mask, action=b_act
            )
            policy_loss = -(new_logp * b_adv).mean()
            value_loss = 0.5 * ((new_val - b_ret) ** 2).mean()
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy.mean()
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
            self.optimizer.step()
            return

        n_samples = b_obs.shape[0]
        batch_size = min(cfg.minibatch_size, n_samples)

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(n_samples, device=self.device)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                mb_mask = b_mask[idx] if b_mask is not None else None
                _, new_logp, entropy, new_val = self.net.get_action_and_value(
                    b_obs[idx], action_mask=mb_mask, action=b_act[idx]
                )

                log_ratio = new_logp - b_old_logp[idx]
                ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

                mb_adv = b_adv[idx]
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = 0.5 * ((new_val - b_ret[idx]) ** 2).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optimizer.step()


class RuleBasedThermostat:
    """
    Conventional temperature-driven deadband thermostat baseline (deadband 21.5°C - 23.0°C).
    Unaware of Window_West interlocks, CO2 ventilation floors, or occupant fairness,
    representing standard non-semantic building automation.
    """

    def __init__(self, low_setpoint_c: float = 21.5, high_setpoint_c: float = 23.0) -> None:
        self.low_setpoint_c = low_setpoint_c
        self.high_setpoint_c = high_setpoint_c

    def select_action(self, env: BuildingCoordEnv) -> int:
        t_c = env.t_zone_c
        if t_c < self.low_setpoint_c - 1.2:
            return 8  # High + Heat
        if t_c < self.low_setpoint_c:
            return 5  # Med + Heat
        if t_c > self.high_setpoint_c + 1.2:
            return 6  # High + Cool
        if t_c > self.high_setpoint_c:
            return 3  # Med + Cool
        return 1      # Low + Neutral (energy-saving standby, ignores CO2)