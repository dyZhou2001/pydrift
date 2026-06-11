from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from carsim_env import CarSimEnv


def random_action():
    # 按原项目约定：action 数组前 n_import 个通道写入 Import buffer
    # 这里默认 3 个输入：[throttle, brake, steer]
    return [
        random.uniform(0.0, 0.2),
        0.0,
        random.uniform(-5.0, 5.0),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-dir", default="runs/worker_00")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--control-dt", type=float, default=0.02)
    args = parser.parse_args()

    worker_dir = Path(args.worker_dir)
    sim_path = worker_dir / "simfile.sim"

    env = CarSimEnv(str(sim_path))

    try:
        obs = env.reset()
        print("reset obs:", obs)

        # 原项目 README 里提到 env.config['t_step']
        t_step = env.config.get("t_step") or env.config.get("t_dt")
        if t_step is None:
            inner_steps = 1
        else:
            inner_steps = max(1, int(round(args.control_dt / float(t_step))))

        print("inner_steps:", inner_steps)

        for k in range(args.steps):
            action = random_action()

            if hasattr(env, "control_step"):
                obs, reward, done, info = env.control_step(action, inner_steps)
            else:
                obs, reward, done, info = env.step(action)

            print(
                "step:", k,
                "obs_head:", obs[:6] if hasattr(obs, "__len__") else obs,
                "reward:", reward,
                "done:", done,
                "info:", info,
            )

            if done:
                break

    finally:
        env.close()


if __name__ == "__main__":
    main()