from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np


@dataclass
class ReplayBatch:
    """Mini-batch sampled from the replay buffer."""

    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_obs: np.ndarray
    dones: np.ndarray

    def as_tuple(self):
        return self.obs, self.actions, self.rewards, self.next_obs, self.dones


class RolloutReplayBuffer:
    """Fixed-size replay buffer for off-policy RL.

    The buffer stores one transition per row:

        obs_t, action_t, reward_t, obs_{t+1}, done_t

    It is designed for parallel CarSim rollout collection: ``add_batch`` can append
    transitions from all workers at one control step.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        dtype: np.dtype = np.float32,
    ):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if obs_dim <= 0:
            raise ValueError("obs_dim must be positive")
        if action_dim <= 0:
            raise ValueError("action_dim must be positive")

        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.dtype = dtype

        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=dtype)
        self.actions = np.zeros((self.capacity, self.action_dim), dtype=dtype)
        self.rewards = np.zeros((self.capacity,), dtype=dtype)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=dtype)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)

        self.pos = 0
        self.size = 0
        self.total_added = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action, reward: float, next_obs, done: bool) -> None:
        self.obs[self.pos] = np.asarray(obs, dtype=self.dtype)
        self.actions[self.pos] = np.asarray(action, dtype=self.dtype)
        self.rewards[self.pos] = float(reward)
        self.next_obs[self.pos] = np.asarray(next_obs, dtype=self.dtype)
        self.dones[self.pos] = float(done)

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.total_added += 1

    def add_batch(self, obs, actions, rewards, next_obs, dones) -> None:
        obs = np.asarray(obs, dtype=self.dtype)
        actions = np.asarray(actions, dtype=self.dtype)
        rewards = np.asarray(rewards, dtype=self.dtype).reshape(-1)
        next_obs = np.asarray(next_obs, dtype=self.dtype)
        dones = np.asarray(dones, dtype=np.float32).reshape(-1)

        n = obs.shape[0]
        if actions.shape[0] != n or rewards.shape[0] != n or next_obs.shape[0] != n or dones.shape[0] != n:
            raise ValueError("all batch inputs must have the same first dimension")
        if obs.shape[1] != self.obs_dim:
            raise ValueError(f"obs dim mismatch: expected {self.obs_dim}, got {obs.shape[1]}")
        if next_obs.shape[1] != self.obs_dim:
            raise ValueError(f"next_obs dim mismatch: expected {self.obs_dim}, got {next_obs.shape[1]}")
        if actions.shape[1] != self.action_dim:
            raise ValueError(f"action dim mismatch: expected {self.action_dim}, got {actions.shape[1]}")

        for i in range(n):
            self.add(obs[i], actions[i], float(rewards[i]), next_obs[i], bool(dones[i]))

    def sample(self, batch_size: int, rng: Optional[np.random.Generator] = None) -> ReplayBatch:
        if self.size <= 0:
            raise RuntimeError("cannot sample from an empty buffer")
        if batch_size > self.size:
            raise ValueError(f"batch_size={batch_size} exceeds buffer size={self.size}")

        rng = rng or np.random.default_rng()
        idx = rng.integers(0, self.size, size=int(batch_size))
        return ReplayBatch(
            obs=self.obs[idx].copy(),
            actions=self.actions[idx].copy(),
            rewards=self.rewards[idx].copy(),
            next_obs=self.next_obs[idx].copy(),
            dones=self.dones[idx].copy(),
        )

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            "obs": self.obs[: self.size].copy(),
            "actions": self.actions[: self.size].copy(),
            "rewards": self.rewards[: self.size].copy(),
            "next_obs": self.next_obs[: self.size].copy(),
            "dones": self.dones[: self.size].copy(),
            "capacity": np.asarray([self.capacity], dtype=np.int64),
            "size": np.asarray([self.size], dtype=np.int64),
            "total_added": np.asarray([self.total_added], dtype=np.int64),
        }

    def save_npz(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.as_dict())

    @classmethod
    def load_npz(cls, path: str | Path) -> "RolloutReplayBuffer":
        data = np.load(path)
        obs = data["obs"]
        actions = data["actions"]
        next_obs = data["next_obs"]
        rewards = data["rewards"]
        dones = data["dones"]

        capacity = int(data["capacity"][0]) if "capacity" in data else len(obs)
        buf = cls(capacity=capacity, obs_dim=obs.shape[1], action_dim=actions.shape[1], dtype=obs.dtype)
        buf.add_batch(obs, actions, rewards, next_obs, dones)
        if "total_added" in data:
            buf.total_added = int(data["total_added"][0])
        return buf
