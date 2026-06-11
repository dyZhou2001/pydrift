from __future__ import annotations

import sys
import traceback
from multiprocessing import Queue
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from carsim_env import CarSimEnv


def worker_loop(
    worker_id: int,
    simfile: str,
    max_steps: int,
    cmd_queue: Queue,
    result_queue: Queue,
    auto_reset: bool = True,
):
    """Worker process loop.

    Each worker owns one CarSimEnv instance and responds to three commands:
    reset, step, close.  When auto_reset=True, a done worker immediately starts a
    new CarSim episode and returns the reset observation as ``obs`` while keeping
    the true terminal observation in ``info['terminal_observation']``.
    """
    env = None
    step_count = 0
    episode_id = 0

    try:
        env = CarSimEnv(simfile)

        while True:
            cmd = cmd_queue.get()
            kind = cmd["kind"]

            if kind == "reset":
                obs = env.reset()
                step_count = 0
                episode_id += 1
                result_queue.put({
                    "worker_id": worker_id,
                    "kind": "reset_result",
                    "obs": obs,
                    "episode_id": episode_id,
                })

            elif kind == "step":
                action = cmd["action"]
                inner_steps = int(cmd.get("inner_steps", 1))

                if hasattr(env, "control_step"):
                    obs, reward, done, info = env.control_step(action, inner_steps)
                else:
                    obs, reward, done, info = env.step(action)

                step_count += 1
                if not isinstance(info, dict):
                    info = {}

                if step_count >= max_steps:
                    done = True
                    info["max_steps_reached"] = True
                    # If CarSim itself has not ended, close the current run before reset.
                    try:
                        env.close()
                    except Exception as exc:
                        info["close_on_max_steps_error"] = repr(exc)

                if done:
                    terminal_obs = obs
                    terminal_step_count = step_count
                    info["terminal_observation"] = terminal_obs
                    info["episode_id"] = episode_id
                    info["episode_length"] = terminal_step_count

                    if auto_reset:
                        reset_obs = env.reset()
                        step_count = 0
                        episode_id += 1
                        info["auto_reset"] = True
                        info["reset_observation"] = reset_obs
                        obs_to_return = reset_obs
                    else:
                        obs_to_return = terminal_obs
                else:
                    obs_to_return = obs

                result_queue.put({
                    "worker_id": worker_id,
                    "kind": "step_result",
                    "obs": obs_to_return,
                    "reward": reward,
                    "done": done,
                    "info": info,
                    "episode_id": episode_id,
                })

            elif kind == "close":
                if env is not None:
                    env.close()

                result_queue.put({
                    "worker_id": worker_id,
                    "kind": "closed",
                })
                break

            else:
                raise ValueError(f"Unknown command: {kind}")

    except Exception:
        result_queue.put({
            "worker_id": worker_id,
            "kind": "error",
            "traceback": traceback.format_exc(),
        })

    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
