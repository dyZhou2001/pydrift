# python_carsim_env 2-worker 并行强化学习扩展版

本仓库是基于原始 `python_carsim_env` 项目的 fork 扩展版本。原项目的核心思路是：通过 Python `ctypes` 调用 CarSim / VehicleSim 的 VS Solver DLL，将 CarSim 工况封装为类似 Gym 的强化学习环境。本 fork 在此基础上进一步补充了 **多进程并行仿真、worker 文件隔离、rollout 数据采集、自动 episode reset 以及 SAC 训练骨架**。

当前已经验证的稳定基线是：

```text
CarSim 2024.1 + Python + VS Solver DLL
2-worker multiprocessing parallel simulation
inner_steps = 40
steps = 1000
return_code = 0
```

在当前本地 CarSim / license / solver 运行环境下，3-worker 或 4-worker 可能在 reset / solver 初始化阶段阻塞。因此，本 fork 将 **2-worker** 作为当前稳定并行基线。

---

## 1. 与原项目的关系

原项目已经提供了单 CarSim 环境调用和 SAC 训练的基本框架。本 fork 的主要扩展包括：

```text
1. 保留原项目的 CarSimEnv / VS Solver DLL 调用思路；
2. 增加多进程 worker，并为每个 worker 准备独立 simfile / Run_all.par / output；
3. 增加 vector_env，用于主进程统一管理多个 CarSim worker；
4. 增加自动 episode reset，避免某个 worker 提前结束后导致并行采样中断；
5. 增加 rollout / replay buffer；
6. 增加随机 rollout 采集脚本；
7. 增加 2-worker SAC 训练入口；
```

本项目不是重写 CarSim 车辆动力学模型，而是把 CarSim 作为仿真后端，由 Python 负责控制输入、状态读取、并行调度和强化学习训练。

---

## 2. 当前功能状态

### 已完成

```text
✓ Python 调用 CarSim 2024.1 VS Solver DLL
✓ 单环境 reset / step / control_step
✓ 从 simfile 定位 DLLFILE 和 Run_all.par
✓ 多 worker 独立运行目录生成
✓ 2-worker 多进程并行仿真
✓ worker 结果 timeout 检查
✓ 自动 episode reset
✓ rollout / replay buffer
✓ 随机 rollout 采集
✓ SAC baseline 训练脚本
```

### 当前限制

```text
1. 当前稳定并发基线为 2-worker；
2. 3/4-worker 在当前本地环境下可能阻塞；
3. 默认 reward 和 observation adapter 只是 baseline，需要根据实际 Export 顺序修改；
4. simfile.sim、Run_all.par 和 worker 输出均为本机运行时文件，不应提交到 Git；
5. 本项目依赖本机已安装且可授权运行的 CarSim / VehicleSim。
```

---

## 3. 目录结构

```text
python_carsim_env/
  carsim_env.py                 # 单 CarSim 环境封装，提供 reset / step / control_step
  vs_solver.py                  # VS Solver DLL / C API 的 ctypes 封装
  simple_controller.py          # 原项目中的简单控制器
  SACModule.py                  # SAC 网络和 agent 实现
  train_carsim_sac_v3.py        # 原项目单环境 SAC 训练脚本

  configs/
    activation_config.json      # Import / Export 显式激活配置模板
    parallel_config.json        # 并行配置示例

  tools/
    check_config.py             # 检查 simfile、DLL、Run_all.par 和 I/O 数量
    check_single_env.py         # 单 worker 环境测试
    make_run_all_from_simfile.py# 生成单个 worker 运行目录
    prepare_workers.py          # 批量生成 worker 运行目录

  parallel/
    worker_env.py               # 子进程 worker 逻辑
    vector_env.py               # 主进程并行环境管理器
    run_parallel_smoke_test.py  # 并行仿真 smoke test
    collect_rollouts.py         # 随机策略 rollout 采集
    train_parallel_sac.py       # 2-worker SAC 训练入口

  rl/
    replay_buffer.py            # rollout / replay buffer
    carsim_sac_adapter.py       # CarSim obs/action 与 SAC 之间的适配

  README.md                     # 当前说明文档
  LICENSE
```

运行时会额外使用或生成以下目录：

```text
base_run/simfile.sim            # 用户从 CarSim 导出的当前工况 simfile
runs/worker_*/                  # 自动生成的 worker 运行目录
rollouts/                       # 采集的 rollout 数据
logs/                           # 训练日志
saves/                          # 模型权重与 replay buffer 保存结果
checkpoints/                    # 中间检查点
```

---

## 4. 环境要求

### 软件要求

```text
Windows
CarSim / VehicleSim 2024.1 或兼容版本
64-bit Python
有效 CarSim / VehicleSim license
```

注意：如果使用的是 `carsim_64.dll`，Python 也必须是 64 位。

检查 Python 位数：

```powershell
python -c "import platform; print(platform.architecture())"
```

期望输出包含：

```text
64bit
```

### Python 依赖

建议使用虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

安装常用依赖：

```powershell
pip install numpy torch gymnasium tensorboard
```

如果你有自己的 `requirements.txt`，也可以使用：

```powershell
pip install -r requirements.txt
```

---

## 5. CarSim 工况准备

在 CarSim GUI / VS Browser 中准备一个可运行工况，并确认其中已经配置好 Import / Export。

本 fork 当前验证过的典型配置为：

```text
n_import = 3
n_export = 6
t_step = 0.0005 s
```

其中 `n_import = 3` 通常对应类似：

```text
throttle / brake / steer
```

但具体变量名和顺序必须以你的 `Run_all.par` 为准。

将 CarSim 导出的 simfile 放到：

```text
base_run/simfile.sim
```

如果目录不存在，请先创建：

```powershell
mkdir base_run
mkdir runs
```

---

## 6. 单环境检查流程

### 6.1 检查 base simfile

```powershell
python tools\check_config.py --simfile base_run\simfile.sim
```

期望看到类似：

```text
get_api: True
configuration: {'n_import': 3, 'n_export': 6, 't_start': 0.0, 't_stop': ..., 't_step': 0.0005}
```

如果出现：

```text
n_import = 0
n_export = 0
t_step = 0
```

通常说明：

```text
1. simfile 没有指向真实 Run_all.par；
2. Run_all.par 不是 CarSim 真实导出的文件；
3. Import / Export 配置被误删或变量名错误；
4. DLLFILE 路径不可用。
```

### 6.2 检查 Import / Export 顺序

```powershell
Select-String -Path base_run\simfile.sim -Pattern "INPUT","DLLFILE"
```

找到 `INPUT` 指向的 `Run_all.par` 后，检查：

```powershell
Select-String -Path C:\path\to\your\Run_all.par -Pattern "^\s*IMPORT\s+","^\s*EXPORT\s+"
```

Import / Export 的顺序非常重要：

```text
第 1 个 IMPORT -> action[0]
第 2 个 IMPORT -> action[1]
第 3 个 IMPORT -> action[2]

第 1 个 EXPORT -> obs[0]
第 2 个 EXPORT -> obs[1]
...
```

后续 reward、observation adapter 和控制器都需要基于这个顺序修改。

---

## 7. 生成 2-worker 运行目录

推荐默认使用 `--no-activate`，即只复制原始 `Run_all.par`，不覆盖 CarSim 已经生成好的 Import / Export。

```powershell
python tools\prepare_workers.py `
  --simfile base_run\simfile.sim `
  --activation configs\activation_config.json `
  --runs-dir runs `
  --num-workers 2 `
  --no-activate
```

生成结果：

```text
runs/
  worker_00/
    simfile.sim
    Run_all.par
    io_map.yaml
    generation_report.json
    output/

  worker_01/
    simfile.sim
    Run_all.par
    io_map.yaml
    generation_report.json
    output/
```

如果你已经确认 `configs/activation_config.json` 中的 Import / Export 变量名完全正确，可以选择显式激活：

```powershell
python tools\prepare_workers.py `
  --simfile base_run\simfile.sim `
  --activation configs\activation_config.json `
  --runs-dir runs `
  --num-workers 2 `
  --clean-existing-io
```

但在一般情况下，建议优先使用 `--no-activate`。

---

## 8. 检查每个 worker

```powershell
python tools\check_config.py --simfile runs\worker_00\simfile.sim
python tools\check_config.py --simfile runs\worker_01\simfile.sim
```

两个 worker 都应返回有效配置：

```text
n_import = 3
n_export = 6
t_step = 0.0005
```

然后单独测试一个 worker：

```powershell
python tools\check_single_env.py `
  --worker-dir runs\worker_00 `
  --steps 10 `
  --control-dt 0.02
```

如果单 worker 测试失败，不要继续并行测试。

---

## 9. 2-worker 并行仿真测试

当前推荐设置：

```text
num_workers = 2
inner_steps = 40
```

运行：

```powershell
python parallel\run_parallel_smoke_test.py `
  --runs-dir runs `
  --num-workers 2 `
  --steps 1000 `
  --max-steps 5000 `
  --inner-steps 40
```

如果运行到：

```text
step: 999 worker: 0 ... reward: 0.0 done: False info: {'return_code': 0}
step: 999 worker: 1 ... reward: 0.0 done: False info: {'return_code': 0}
```

说明 2-worker 并行仿真测试通过。

因为：

```text
1000 × 40 × 0.0005 s = 20 s
```

所以这相当于验证了每个 worker 约 20 秒的仿真时间。

---

## 10. 关于 3/4-worker

在当前本地环境中，3-worker 或 4-worker 可能出现：

```text
Timeout while waiting for workers. received=2/3, alive=[True, True, True], exitcodes=[None, None, None]
```

这表示主进程只收到 2 个 worker 的 reset 结果，第 3 个 worker 进程仍然存在但没有返回。这个现象更像是 CarSim / VS Solver / license / native 初始化阶段的阻塞，而不是普通 Python 异常。

因此当前文档将稳定基线定义为：

```text
2-worker parallel simulation baseline
```

如果你的 CarSim license 和运行环境支持更多并发，可以自行测试更大的 `--num-workers`。

---

## 11. 采集 rollout 数据

在不训练 SAC 的情况下，可以先使用随机策略采集 rollout，验证并行采样和数据保存是否正常：

```powershell
python parallel\collect_rollouts.py `
  --runs-dir runs `
  --num-workers 2 `
  --steps 1000 `
  --max-steps 500 `
  --inner-steps 40 `
  --out rollouts\random_sac_rollout.npz
```

输出：

```text
rollouts/random_sac_rollout.npz
```

该文件包含：

```text
obs
actions
rewards
next_obs
dones
```

---

## 12. SAC 并行训练

训练入口：

```text
parallel/train_parallel_sac.py
```

初次建议先用较小步数验证流程：

```powershell
python parallel\train_parallel_sac.py `
  --runs-dir runs `
  --num-workers 2 `
  --total-steps 2000 `
  --warmup-steps 500 `
  --batch-size 256 `
  --max-steps 500 `
  --inner-steps 40 `
  --device auto
```

确认流程可运行后，再加大训练步数：

```powershell
python parallel\train_parallel_sac.py `
  --runs-dir runs `
  --num-workers 2 `
  --total-steps 50000 `
  --warmup-steps 2000 `
  --batch-size 256 `
  --max-steps 500 `
  --inner-steps 40 `
  --device auto
```

默认输出：

```text
logs/sac_parallel/
saves/sac_carsim_final.pth
saves/replay_final.npz
```

---

## 13. Observation / Action 适配说明

### SAC 动作

当前 SAC 使用 2 维连续动作：

```text
sac_action = [lon, steer_raw] ∈ [-1, 1]^2
```

再映射到 CarSim 3 维 Import：

```text
lon >= 0: throttle = lon, brake = 0
lon <  0: throttle = 0,   brake = -lon * brake_gain
steer = steer_raw * steer_scale
```

默认参数：

```text
steer_scale = 540.0
brake_gain = 10.0
```

这些参数需要根据你的 CarSim Import 单位修改。

### SAC 观测

当前 baseline adapter 默认使用：

```text
raw_obs[lateral_index]
raw_obs[speed_index]
target_speed
previous_action
```

默认参数为：

```text
lateral_index = 4
speed_index = 5
target_speed = 50.0
```

这只是一个 baseline。请务必根据真实 Export 顺序修改：

```powershell
Select-String -Path runs\worker_00\Run_all.par -Pattern "^\s*EXPORT\s+"
```

---