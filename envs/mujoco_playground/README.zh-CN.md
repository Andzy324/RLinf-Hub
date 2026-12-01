# MuJoCo Playground SO101PickCube

[English](README.md) | [简体中文](README.zh-CN.md)

使用 [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) 的 `SO101PickCube` 做基于状态观测的 PPO 训练。RLinf 0.3.0 用一个 worker 托管 CPU 或 MuJoCo Warp 仿真环境，RSL-RL 在主进程训练 policy。

## 安装

在 Hub 根目录使用 Python 3.12 或 3.13 安装依赖。首次运行时若资产缓存为空，需要安装 Git 并能访问 GitHub。Playground 会拉取 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)。Playground 1.1.0 固定使用 commit `370c43965323c0944b433b202aac5058b5f907a9`。

```bash
python -m pip install rlinf==0.3.0
python -m pip install -r envs/mujoco_playground/requirements.txt
export MUJOCO_PLAYGROUND_LOCAL_DIR="$PWD/.playground-assets"
mkdir -p "$MUJOCO_PLAYGROUND_LOCAL_DIR"
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1 MUJOCO_GL=egl
export PYTHONPATH="$PWD/envs/mujoco_playground"
```

## 运行

启动本地 Ray 集群，在 CPU 上用 4 个并行环境跑 1 轮 PPO 更新。可在命令行传入 `num_envs`、`seed`、`iterations` 和 `output_dir` 覆盖 [Hydra 默认配置](configs/so101_pickcube.yaml)。

```bash
CUDA_VISIBLE_DEVICES="" python -m playground_hub.train
```

`model_0.pt` 和 TensorBoard 日志写入 `outputs/so101-pickcube`。

## Worker 输入和输出

每步输入的 action batch 形状为 `[num_envs, 6]`。Worker 把 actions 交给 Playground 自带的 VecEnv wrapper，并通过 Ray 返回 CPU tensors。`policy` 和 `critic` 的观测形状均为 `[num_envs, 24]`，reward 和 done 每个环境各有一个值。原生 wrapper 会先 reset 已结束的环境，再返回下一条观测，同时保留 PPO 所需的 timeout 标志。

## 验证

在同一终端运行 Playground 原生环境与 Hub worker 的 rollout 对照。用相同的 actions 在 2 个 CPU 环境中逐步核对观测、reward、done 和 timeout，直到两个环境都经历一次 reset。

```bash
python -m pip install pytest
CUDA_VISIBLE_DEVICES="" SO101_NATIVE_CHECKPOINT="" python -m pytest -q envs/mujoco_playground/tests
```

CPU rollout 测试应通过，GPU 测试默认跳过。

### 单卡验证

使用支持 CUDA 的 PyTorch，沿用安装段的环境变量，并按验证段安装 `pytest`。给 PyTorch 暴露一张 NVIDIA GPU，并设置对应的 RLinf hardware rank。下面以任务已分配 GPU 0 为例。在共享主机上，使用实际分配的 GPU 及对应的 RLinf hardware rank。

先用原生 runner 训练并保存 checkpoint，再由 Hub 加载并续跑一次 PPO，最后运行 GPU rollout 测试。请使用自己生成或来自可信来源的 checkpoint。

```bash
export CUDA_VISIBLE_DEVICES=0
export SO101_WORKER_GPU_RANK=0
playground train rsl_rl --env=SO101PickCube --device=cuda --seed=0 \
  --overrides='{"nworld":16,"max_iterations":1}' --logdir=outputs/so101-native
export SO101_NATIVE_CHECKPOINT="$PWD/outputs/so101-native/model_0.pt"
python -m playground_hub.train device=cuda worker_gpu_rank="$SO101_WORKER_GPU_RANK" \
  num_envs=16 seed=0 resume_path="$SO101_NATIVE_CHECKPOINT" output_dir=outputs/so101-resumed
python -m pytest -q envs/mujoco_playground/tests -k gpu
```

对照覆盖 16 个环境，每个环境经历一次 timeout reset。测试也检查只有到达时限的环境才会 reset。观测和 reward 的绝对容差分别为 `5e-6` 和 `1e-6`。done、timeout、step type 和恢复后的 actor、critic、optimizer state 要求逐项一致。

单 B200 的观测最大差为 `1.94e-6`，两次独立 native rollout 之间的最大差为 `1.92e-6`。续跑更新收集 384 条 transitions，并写入 `outputs/so101-resumed/model_0.pt`。

### 短训练

沿用上方的 GPU 设置，从头跑 5 次 PPO update。

```bash
python -m playground_hub.train device=cuda worker_gpu_rank="$SO101_WORKER_GPU_RANK" \
  num_envs=16 seed=0 iterations=5 output_dir=outputs/so101-five-updates
```

单 B200 的实测共收集 1,920 条 transitions，并保存 `model_4.pt`。终端会显示每次 update 的 loss 和各项 reward。这次运行的 success reward 日志均为 `0.0000`。

实测覆盖单卡、单 worker 的 state observation。更大批量、分布式训练、成功抓取评估和仿真完整状态恢复后的轨迹一致性尚未验证。
