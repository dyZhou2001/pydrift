from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from parallel.vector_env import CarSimVectorEnv
from rl.carsim_sac_adapter import (
    CarSimSACAdapterConfig,
    build_policy_obs,
    compute_default_reward,
    sac_action_to_carsim,
)
from rl.replay_buffer import RolloutReplayBuffer


def main():
    parser = argparse.ArgumentParser(description="Collect parallel CarSim rollouts with a random SAC-style policy.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1000, help="Number of vector-environment control steps")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--inner-steps", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--target-speed", type=float, default=50.0)
    parser.add_argument("--speed-index", type=int, default=5)
    parser.add_argument("--lateral-index", type=int, default=4)
    parser.add_argument("--out", default="rollouts/random_sac_rollout.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.num_workers > 2:
        print("[WARN] Current validated CarSim concurrency limit is 2 workers. Proceed with caution.")

    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    adapter_cfg = CarSimSACAdapterConfig(
        target_speed_kmh=args.target_speed,
        speed_index=args.speed_index,
        lateral_error_index=args.lateral_index,
    )

    envs = CarSimVectorEnv(
        runs_dir=args.runs_dir,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        inner_steps=args.inner_steps,
        auto_reset=True,
        timeout=args.timeout,
    )

    try:
        envs.start()
        reset_results = envs.reset_all()
        raw_obs_batch = [r["obs"] for r in reset_results]
        prev_policy_actions = np.zeros((args.num_workers, 2), dtype=np.float32)
        policy_obs_batch = np.stack([
            build_policy_obs(raw_obs_batch[i], prev_policy_actions[i], adapter_cfg)
            for i in range(args.num_workers)
        ])

        buffer = RolloutReplayBuffer(
            capacity=args.steps * args.num_workers,
            obs_dim=policy_obs_batch.shape[1],
            action_dim=2,
        )

        episode_returns = np.zeros(args.num_workers, dtype=np.float32)
        episode_lengths = np.zeros(args.num_workers, dtype=np.int32)
        start = time.perf_counter()

        for step in range(args.steps):
            policy_actions = rng.uniform(-1.0, 1.0, size=(args.num_workers, 2)).astype(np.float32)
            carsim_actions = [sac_action_to_carsim(a, adapter_cfg) for a in policy_actions]
            results = envs.step_all(carsim_actions)

            next_policy_obs_batch = []
            rewards = []
            dones = []

            for i, r in enumerate(results):
                info = r.get("info", {}) or {}
                done = bool(r.get("done", False))
                raw_next_for_transition = info.get("terminal_observation", r["obs"])
                reward = compute_default_reward(raw_next_for_transition, policy_actions[i], done, adapter_cfg)
                next_policy_for_transition = build_policy_obs(raw_next_for_transition, policy_actions[i], adapter_cfg)

                rewards.append(reward)
                dones.append(done)
                next_policy_obs_batch.append(next_policy_for_transition)

                episode_returns[i] += reward
                episode_lengths[i] += 1

                if done:
                    print(
                        f"[episode] worker={i} return={episode_returns[i]:.3f} "
                        f"length={episode_lengths[i]} info={info}",
                        flush=True,
                    )
                    episode_returns[i] = 0.0
                    episode_lengths[i] = 0
                    prev_policy_actions[i] = 0.0
                    # r['obs'] is already the auto-reset observation.
                    next_policy_obs_batch[-1] = next_policy_for_transition
                    policy_obs_after_reset = build_policy_obs(r["obs"], prev_policy_actions[i], adapter_cfg)
                    # Keep the control state aligned with the reset episode.
                    # The terminal transition stored below still uses next_policy_for_transition.
                    next_state_for_control = policy_obs_after_reset
                else:
                    prev_policy_actions[i] = policy_actions[i]
                    next_state_for_control = next_policy_for_transition

                # Temporarily store the next control state back into results for batch update below.
                r["_next_state_for_control"] = next_state_for_control

            rewards = np.asarray(rewards, dtype=np.float32)
            dones = np.asarray(dones, dtype=np.float32)
            transition_next_obs = np.stack(next_policy_obs_batch)
            buffer.add_batch(policy_obs_batch, policy_actions, rewards, transition_next_obs, dones)

            policy_obs_batch = np.stack([r["_next_state_for_control"] for r in results])

            if (step + 1) % 100 == 0:
                elapsed = time.perf_counter() - start
                env_steps = (step + 1) * args.num_workers
                print(
                    f"[collect] step={step+1}/{args.steps} transitions={len(buffer)} "
                    f"env_steps/s={env_steps/elapsed:.2f}",
                    flush=True,
                )

        buffer.save_npz(args.out)
        print(f"Saved rollout buffer: {args.out} transitions={len(buffer)}")

    finally:
        envs.close()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
