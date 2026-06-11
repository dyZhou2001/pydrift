# Changelog

## Unreleased

### Added

- Added process-based vector environment management for independent CarSim workers.
- Added automatic worker-side episode reset after terminal states or `max_steps` truncation.
- Added timeout-aware result collection in the vector environment to avoid silent blocking when a worker does not return.
- Added rollout / replay buffer utilities under `rl/replay_buffer.py`.
- Added random rollout collection entry point: `parallel/collect_rollouts.py`.
- Added SAC baseline components:
  - `SACModule.py`
  - `parallel/train_parallel_sac.py`
  - `rl/carsim_sac_adapter.py`
- Added Git ignore rules for generated rollout files, training logs, checkpoints, model weights, worker outputs, and CarSim runtime files.

### Changed

- Updated the worker preparation flow to recommend `--no-activate` by default, so the original CarSim-generated `Run_all.par` Import/Export configuration is preserved unless explicit activation is requested.
- Updated documentation to remove local absolute paths and replace them with generic placeholders such as `base_run/simfile.sim`, `base_run/yoursimfile.sim`, and `C:\path\to\your\Run_all.par`.
- Updated the project description from a basic CarSim DLL wrapper to a 2-worker parallel simulation and RL-ready baseline.
- Clarified that `simfile.sim`, `Run_all.par`, worker directories, rollout data, logs, checkpoints, and virtual environments are local runtime artifacts and should not be committed.

### Verified

- Verified stable 2-worker parallel simulation with:

```text
num_workers = 2
steps = 1000
inner_steps = 40
return_code = 0
```

- With solver step `0.0005 s`, the verified smoke test corresponds to about 20 seconds of simulated time per worker.
- In the current local CarSim/runtime environment, 3 or more workers may block during reset or solver initialization. The current practical parallel baseline is therefore documented as 2 workers.

### Notes

- The default reward, observation adapter, and SAC training script are baseline implementations. They should be customized according to the actual Export variable order and target control task.
- CarSim proprietary files, exported simfiles, parsfiles, and generated output files are intentionally excluded from version control.
