from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from parallel.vector_env import CarSimVectorEnv


def random_action():
    return [
        random.uniform(0.0, 0.2),
        0.0,
        random.uniform(-5.0, 5.0),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--inner-steps", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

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
        print("reset results:")
        for r in reset_results:
            obs = r["obs"]
            print(
                "worker:", r["worker_id"],
                "obs_head:", obs[:6] if hasattr(obs, "__len__") else obs,
            )

        for k in range(args.steps):
            actions = [random_action() for _ in range(args.num_workers)]
            results = envs.step_all(actions)

            for r in results:
                obs = r["obs"]
                print(
                    "step:", k,
                    "worker:", r["worker_id"],
                    "obs_head:", obs[:6] if hasattr(obs, "__len__") else obs,
                    "reward:", r["reward"],
                    "done:", r["done"],
                    "info:", r["info"],
                )

            done_workers = [r["worker_id"] for r in results if r.get("done")]
            if done_workers:
                print("auto_reset workers:", done_workers)

    finally:
        envs.close()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()