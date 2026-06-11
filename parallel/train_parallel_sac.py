from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from SACModule import SACAgent
from parallel.vector_env import CarSimVectorEnv
from rl.carsim_sac_adapter import (
    CarSimSACAdapterConfig,
    build_policy_obs,
    compute_default_reward,
    sac_action_to_carsim,
)
from rl.replay_buffer import RolloutReplayBuffer


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main():
    parser = argparse.ArgumentParser(description="Train SAC on the 2-worker CarSim vector environment.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--total-steps", type=int, default=10000, help="Total individual worker transitions")
    parser.add_argument("--max-steps", type=int, default=500, help="Max control steps per episode before auto reset")
    parser.add_argument("--inner-steps", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=120.0)

    parser.add_argument("--replay-size", type=int, default=200000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--tau", type=float, default=5e-3)
    parser.add_argument("--lr-actor", type=float, default=3e-4)
    parser.add_argument("--lr-critic", type=float, default=3e-4)
    parser.add_argument("--lr-alpha", type=float, default=3e-4)

    parser.add_argument("--target-speed", type=float, default=50.0)
    parser.add_argument("--speed-index", type=int, default=5)
    parser.add_argument("--lateral-index", type=int, default=4)
    parser.add_argument("--steer-scale", type=float, default=540.0)
    parser.add_argument("--brake-gain", type=float, default=10.0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--logdir", default="logs/sac_parallel")
    parser.add_argument("--save-dir", default="saves")
    parser.add_argument("--save-interval", type=int, default=5000)
    args = parser.parse_args()

    if args.num_workers > 2:
        print("[WARN] Current validated CarSim concurrency limit is 2 workers. Proceed with caution.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed)
    print(f"Using device: {device}")

    adapter_cfg = CarSimSACAdapterConfig(
        target_speed_kmh=args.target_speed,
        speed_index=args.speed_index,
        lateral_error_index=args.lateral_index,
        steer_scale_deg=args.steer_scale,
        brake_gain=args.brake_gain,
    )

    obs_dim = 5
    act_dim = 2
    action_scale = np.ones(act_dim, dtype=np.float32)

    agent = SACAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        action_scale=action_scale,
        device=device,
        gamma=args.gamma,
        alpha=args.alpha,
        auto_alpha=True,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        lr_alpha=args.lr_alpha,
        hidden_size=args.hidden_size,
        tau=args.tau,
    )
    replay = RolloutReplayBuffer(args.replay_size, obs_dim=obs_dim, action_dim=act_dim)
    writer = SummaryWriter(args.logdir)
    rng = np.random.default_rng(args.seed)

    envs = CarSimVectorEnv(
        runs_dir=args.runs_dir,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        inner_steps=args.inner_steps,
        auto_reset=True,
        timeout=args.timeout,
    )

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()
    global_steps = 0
    update_count = 0
    episode_returns = np.zeros(args.num_workers, dtype=np.float32)
    episode_lengths = np.zeros(args.num_workers, dtype=np.int32)
    prev_policy_actions = np.zeros((args.num_workers, act_dim), dtype=np.float32)

    try:
        envs.start()
        reset_results = envs.reset_all()
        raw_obs_batch = [r["obs"] for r in reset_results]
        policy_obs_batch = np.stack([
            build_policy_obs(raw_obs_batch[i], prev_policy_actions[i], adapter_cfg)
            for i in range(args.num_workers)
        ])

        while global_steps < args.total_steps:
            if global_steps < args.warmup_steps:
                policy_actions = rng.uniform(-1.0, 1.0, size=(args.num_workers, act_dim)).astype(np.float32)
            else:
                policy_actions = agent.select_action_batch(policy_obs_batch, deterministic=False).astype(np.float32)

            carsim_actions = [sac_action_to_carsim(a, adapter_cfg) for a in policy_actions]
            results = envs.step_all(carsim_actions)

            rewards = []
            dones = []
            transition_next_obs = []
            next_control_obs = []

            for i, r in enumerate(results):
                info = r.get("info", {}) or {}
                done = bool(r.get("done", False))
                raw_next_for_transition = info.get("terminal_observation", r["obs"])
                reward = compute_default_reward(raw_next_for_transition, policy_actions[i], done, adapter_cfg)
                next_obs_for_transition = build_policy_obs(raw_next_for_transition, policy_actions[i], adapter_cfg)

                rewards.append(reward)
                dones.append(done)
                transition_next_obs.append(next_obs_for_transition)

                episode_returns[i] += reward
                episode_lengths[i] += 1

                if done:
                    writer.add_scalar(f"episode/return_worker_{i}", float(episode_returns[i]), global_steps)
                    writer.add_scalar(f"episode/length_worker_{i}", int(episode_lengths[i]), global_steps)
                    print(
                        f"[episode] step={global_steps} worker={i} "
                        f"return={episode_returns[i]:.3f} length={episode_lengths[i]} info={info}",
                        flush=True,
                    )
                    episode_returns[i] = 0.0
                    episode_lengths[i] = 0
                    prev_policy_actions[i] = 0.0
                    next_control_obs.append(build_policy_obs(r["obs"], prev_policy_actions[i], adapter_cfg))
                else:
                    prev_policy_actions[i] = policy_actions[i]
                    next_control_obs.append(next_obs_for_transition)

            rewards = np.asarray(rewards, dtype=np.float32)
            dones = np.asarray(dones, dtype=np.float32)
            transition_next_obs = np.stack(transition_next_obs)
            replay.add_batch(policy_obs_batch, policy_actions, rewards, transition_next_obs, dones)
            global_steps += args.num_workers

            if global_steps >= args.warmup_steps and len(replay) >= args.batch_size:
                for _ in range(args.updates_per_step * args.num_workers):
                    batch = replay.sample(args.batch_size)
                    losses = agent.update(batch)
                    update_count += 1
                    if update_count % 100 == 0:
                        for k, v in losses.items():
                            writer.add_scalar(f"loss/{k}", v, global_steps)

            policy_obs_batch = np.stack(next_control_obs)

            if global_steps % max(args.num_workers * 100, 1) == 0:
                elapsed = time.perf_counter() - start_time
                writer.add_scalar("train/buffer_size", len(replay), global_steps)
                writer.add_scalar("train/env_steps_per_sec", global_steps / max(elapsed, 1e-6), global_steps)
                print(
                    f"[train] steps={global_steps}/{args.total_steps} buffer={len(replay)} "
                    f"updates={update_count} env_steps/s={global_steps/max(elapsed,1e-6):.2f}",
                    flush=True,
                )

            if args.save_interval > 0 and global_steps % args.save_interval == 0:
                model_path = Path(args.save_dir) / f"sac_carsim_step_{global_steps}.pth"
                agent.save(str(model_path))
                replay_path = Path(args.save_dir) / f"replay_step_{global_steps}.npz"
                replay.save_npz(replay_path)
                print(f"[save] {model_path}")

        final_model = Path(args.save_dir) / "sac_carsim_final.pth"
        final_replay = Path(args.save_dir) / "replay_final.npz"
        agent.save(str(final_model))
        replay.save_npz(final_replay)
        print(f"Saved final model: {final_model}")
        print(f"Saved final replay buffer: {final_replay}")

    finally:
        writer.close()
        envs.close()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
