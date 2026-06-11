from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class CarSimSACAdapterConfig:
    """Default observation/action/reward adapter for SAC.

    The default follows the referenced CarSim SAC example idea:
      policy action = [longitudinal_control, steer_raw] in [-1, 1]^2
      CarSim import action = [throttle, brake, steer]

    The observation uses five normalized values:
      [lat_error_norm, speed_norm, target_speed_norm, prev_lon, prev_steer]

    You should update the indices after confirming the Run_all.par EXPORT order.
    """

    lateral_error_index: int = 4
    speed_index: int = 5
    target_speed_kmh: float = 50.0
    max_speed_kmh: float = 160.0
    lateral_error_scale_m: float = 3.0
    brake_gain: float = 10.0
    steer_scale_deg: float = 540.0
    action_clip: float = 1.0


def sac_action_to_carsim(action: Sequence[float], cfg: CarSimSACAdapterConfig) -> np.ndarray:
    """Map 2-D SAC action in [-1, 1] to 3-D CarSim import action."""
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    if a.size < 2:
        raise ValueError("SAC action must have at least 2 dimensions: [lon, steer]")

    lon = float(np.clip(a[0], -cfg.action_clip, cfg.action_clip))
    steer_raw = float(np.clip(a[1], -cfg.action_clip, cfg.action_clip))

    if lon >= 0.0:
        throttle = lon
        brake = 0.0
    else:
        throttle = 0.0
        brake = -lon * cfg.brake_gain

    steer = steer_raw * cfg.steer_scale_deg
    return np.asarray([throttle, brake, steer], dtype=np.float64)


def build_policy_obs(
    raw_obs: Sequence[float],
    prev_policy_action: Sequence[float],
    cfg: CarSimSACAdapterConfig,
) -> np.ndarray:
    """Convert raw CarSim EXPORT values to the 5-D SAC observation."""
    raw = np.asarray(raw_obs, dtype=np.float32).reshape(-1)
    prev = np.asarray(prev_policy_action, dtype=np.float32).reshape(-1)
    if prev.size < 2:
        prev = np.zeros(2, dtype=np.float32)

    needed = max(cfg.lateral_error_index, cfg.speed_index)
    if raw.size <= needed:
        raise ValueError(
            f"raw_obs has length {raw.size}, but indices "
            f"lateral_error_index={cfg.lateral_error_index}, speed_index={cfg.speed_index} are required. "
            "Check Run_all.par EXPORT order and update adapter config."
        )

    lat_error = float(raw[cfg.lateral_error_index])
    speed = float(raw[cfg.speed_index])

    lat_n = np.clip(lat_error / cfg.lateral_error_scale_m, -1.0, 1.0)
    spd_n = np.clip((speed / cfg.max_speed_kmh) * 2.0 - 1.0, -1.0, 1.0)
    tgt_spd_n = np.clip((cfg.target_speed_kmh / cfg.max_speed_kmh) * 2.0 - 1.0, -1.0, 1.0)
    lon_prev = np.clip(float(prev[0]), -1.0, 1.0)
    steer_prev = np.clip(float(prev[1]), -1.0, 1.0)

    return np.asarray([lat_n, spd_n, tgt_spd_n, lon_prev, steer_prev], dtype=np.float32)


def compute_default_reward(
    raw_obs: Sequence[float],
    policy_action: Sequence[float],
    done: bool,
    cfg: CarSimSACAdapterConfig,
) -> float:
    """A replaceable placeholder reward for path/speed tracking.

    This is intentionally simple. Once the exact EXPORT variables are finalized,
    replace this function or tune the indices/scales.
    """
    raw = np.asarray(raw_obs, dtype=np.float32).reshape(-1)
    action = np.asarray(policy_action, dtype=np.float32).reshape(-1)

    lat_error = 0.0
    speed = cfg.target_speed_kmh
    if raw.size > cfg.lateral_error_index:
        lat_error = float(raw[cfg.lateral_error_index])
    if raw.size > cfg.speed_index:
        speed = float(raw[cfg.speed_index])

    lat_penalty = abs(lat_error) / max(cfg.lateral_error_scale_m, 1e-6)
    speed_penalty = abs(speed - cfg.target_speed_kmh) / max(cfg.max_speed_kmh, 1e-6)
    action_penalty = float(np.mean(np.square(np.clip(action, -1.0, 1.0))))

    reward = 1.0 - 1.0 * lat_penalty - 0.5 * speed_penalty - 0.05 * action_penalty
    if done:
        reward -= 0.5
    return float(reward)
