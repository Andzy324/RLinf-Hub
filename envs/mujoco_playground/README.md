# MuJoCo Playground SO101PickCube

[English](README.md) | [简体中文](README.zh-CN.md)

Run state-based PPO for `SO101PickCube` from [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground). One RLinf 0.3.0 worker owns the CPU or MuJoCo Warp simulator while RSL-RL trains the policy in the driver.

## Install

Install the dependencies from the Hub root with Python 3.12 or 3.13. The first run with an empty asset cache needs Git and access to GitHub. Playground fetches [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) from GitHub on the first run. Playground 1.1.0 pins the assets at `370c43965323c0944b433b202aac5058b5f907a9`.

```bash
python -m pip install rlinf==0.3.0
python -m pip install -r envs/mujoco_playground/requirements.txt
export MUJOCO_PLAYGROUND_LOCAL_DIR="$PWD/.playground-assets"
mkdir -p "$MUJOCO_PLAYGROUND_LOCAL_DIR"
export RAY_ADDRESS=local RAY_TMPDIR=/tmp OMP_NUM_THREADS=1 MUJOCO_GL=egl
export PYTHONPATH="$PWD/envs/mujoco_playground"
```

## Run

Launch a local Ray cluster and train for one CPU PPO update across four worlds. Set `num_envs`, `seed`, `iterations`, and `output_dir` on the command line to override the [Hydra defaults](configs/so101_pickcube.yaml).

```bash
CUDA_VISIBLE_DEVICES="" python -m playground_hub.train
```

Look for `model_0.pt` and TensorBoard logs under `outputs/so101-pickcube`.

## Worker contract

Each step accepts an action batch with shape `[num_envs, 6]`. The worker passes actions to Playground's native VecEnv wrapper and returns CPU tensors over Ray. Observations contain `policy` and `critic` with shape `[num_envs, 24]`. Rewards and done flags have one value per world. The native wrapper resets finished worlds before returning their next observations and retains their timeout flags for PPO.

## Verification

In the same shell, run the native versus worker rollout check until both CPU worlds have reset. The test compares observations, rewards, done flags, and timeouts for the same actions.

```bash
python -m pip install pytest
CUDA_VISIBLE_DEVICES="" SO101_NATIVE_CHECKPOINT="" python -m pytest -q envs/mujoco_playground/tests
```

Expect the CPU rollout test to pass and the opt-in GPU test to be skipped.

### Single-GPU verification

Use a CUDA-enabled PyTorch install. Keep the environment exports from Install and install `pytest` as shown under Verification. Expose one NVIDIA GPU to PyTorch and set the matching RLinf hardware rank. The example assumes GPU 0 is assigned to the job. On shared hosts, use the assigned GPU selector and its matching RLinf hardware rank.

Train with the native runner, resume the checkpoint in Hub for one PPO update, then run the GPU rollout test. Use a checkpoint you created or obtained from a trusted source.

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

The comparison covers 16 worlds through one timeout reset each. It also checks that a timeout resets only the affected worlds. It checks observations with absolute tolerance `5e-6` and rewards with `1e-6`. The done, timeout and step-type flags and restored actor, critic and optimizer state must agree exactly.

On one B200 the maximum observation difference was `1.94e-6`. Comparing two independent native runs gives a maximum difference of `1.92e-6`. The resumed update collects 384 transitions and writes `outputs/so101-resumed/model_0.pt`.

### Short training run

With the same GPU setup, start a fresh run for five PPO updates.

```bash
python -m playground_hub.train device=cuda worker_gpu_rank="$SO101_WORKER_GPU_RANK" \
  num_envs=16 seed=0 iterations=5 output_dir=outputs/so101-five-updates
```

On one B200, the run collected 1,920 transitions and saved `model_4.pt`. The console logs losses and reward terms for each update. The logged success reward was `0.0000` throughout.

This check covers state observations on one GPU with one worker. Larger batches, distributed training, successful pick evaluation and exact simulation-state restart are outside the measured scope.
