from __future__ import annotations

import multiprocessing as mp
import queue
import time
from pathlib import Path
from typing import Iterable, List

from parallel.worker_env import worker_loop


class CarSimVectorEnv:
    """Small process-based vector environment for independent CarSim workers."""

    def __init__(
        self,
        runs_dir: str,
        num_workers: int,
        max_steps: int = 1000,
        inner_steps: int = 1,
        auto_reset: bool = True,
        timeout: float = 120.0,
    ):
        self.runs_dir = Path(runs_dir)
        self.num_workers = int(num_workers)
        self.max_steps = int(max_steps)
        self.inner_steps = int(inner_steps)
        self.auto_reset = bool(auto_reset)
        self.timeout = float(timeout)

        self.cmd_queues: List[mp.Queue] = []
        self.result_queue = mp.Queue()
        self.processes: List[mp.Process] = []
        self.started = False

    def start(self):
        if self.started:
            return

        for worker_id in range(self.num_workers):
            worker_dir = self.runs_dir / f"worker_{worker_id:02d}"
            simfile = worker_dir / "simfile.sim"

            cmd_q = mp.Queue()
            proc = mp.Process(
                target=worker_loop,
                kwargs={
                    "worker_id": worker_id,
                    "simfile": str(simfile),
                    "max_steps": self.max_steps,
                    "cmd_queue": cmd_q,
                    "result_queue": self.result_queue,
                    "auto_reset": self.auto_reset,
                },
            )

            proc.start()
            self.cmd_queues.append(cmd_q)
            self.processes.append(proc)

        self.started = True

    def reset_all(self):
        self._ensure_started()
        for q in self.cmd_queues:
            q.put({"kind": "reset"})

        results = self._collect_results(self.num_workers, expected_kind="reset_result")
        self._raise_if_error(results)
        return sorted(results, key=lambda x: x["worker_id"])

    def step_all(self, actions: Iterable):
        self._ensure_started()
        actions = list(actions)
        if len(actions) != self.num_workers:
            raise ValueError("actions length must equal num_workers")

        for q, action in zip(self.cmd_queues, actions):
            q.put({
                "kind": "step",
                "action": action,
                "inner_steps": self.inner_steps,
            })

        results = self._collect_results(self.num_workers, expected_kind="step_result")
        self._raise_if_error(results)
        return sorted(results, key=lambda x: x["worker_id"])

    def close(self):
        if not self.started:
            return

        for q in self.cmd_queues:
            try:
                q.put({"kind": "close"})
            except Exception:
                pass

        # Drain close acknowledgements if possible, but do not block forever.
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                self.result_queue.get(timeout=0.2)
            except queue.Empty:
                if all(not p.is_alive() for p in self.processes):
                    break

        for p in self.processes:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=3.0)
            if p.is_alive():
                p.kill()
                p.join(timeout=3.0)

        self.started = False

    def _collect_results(self, expected: int, expected_kind: str | None = None):
        results = []
        received_workers = set()
        deadline = time.time() + self.timeout

        while len(results) < expected:
            remaining = deadline - time.time()
            if remaining <= 0:
                alive = [p.is_alive() for p in self.processes]
                exitcodes = [p.exitcode for p in self.processes]
                pending_workers = [i for i in range(self.num_workers) if i not in received_workers]
                raise TimeoutError(
                    "Timeout while waiting for workers. "
                    f"expected={expected}, received={len(results)}, "
                    f"received_workers={sorted(received_workers)}, "
                    f"pending_workers={pending_workers}, "
                    f"alive={alive}, exitcodes={exitcodes}"
                )

            try:
                item = self.result_queue.get(timeout=min(remaining, 5.0))
            except queue.Empty:
                continue

            kind = item.get("kind")
            worker_id = item.get("worker_id")

            if kind == "error":
                results.append(item)
                if worker_id is not None:
                    received_workers.add(worker_id)
                continue

            if expected_kind is not None and kind != expected_kind:
                # Ignore stale close/status messages from previous commands.
                continue

            if worker_id is not None:
                received_workers.add(worker_id)
            results.append(item)

        return results

    @staticmethod
    def _raise_if_error(results):
        for r in results:
            if r.get("kind") == "error":
                raise RuntimeError(
                    f"Worker {r['worker_id']} failed:\n{r['traceback']}"
                )

    def _ensure_started(self):
        if not self.started:
            raise RuntimeError("CarSimVectorEnv.start() must be called first")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
