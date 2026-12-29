# FastSAC

[English](README.md) | [简体中文](README.zh-CN.md)

Train a stochastic policy on MuJoCo Warp Hopper with [RLinf 2e2243d7e](https://github.com/RLinf/RLinf/commit/2e2243d7edeaab1fd55d559685841f31a991036d). This CPU recipe follows the actor, entropy and categorical critic objectives in [Holosoma FastSAC](https://github.com/amazon-far/holosoma/tree/2d1b39bf761a8c4e9eac9b0594a34da493c41dfd/src/holosoma/holosoma/agents/fast_sac).

## Install

Run the commands in Bash from the RLinf-Hub root on Linux with uv installed. Use a new sibling directory for the editable RLinf checkout so the simulator can read the bundled XML. Training starts from scratch and runs without rendering.

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf-fastsac
git -C ../RLinf-fastsac checkout --detach 2e2243d7edeaab1fd55d559685841f31a991036d
uv venv --python 3.11 .venv-fastsac
source .venv-fastsac/bin/activate
uv pip install --torch-backend cpu -e ../RLinf-fastsac torch==2.11.0 numpy==2.4.6 ray==2.59.0 hydra-core==1.3.7 pytest==9.1.1 -r algorithms/fastsac/requirements.txt
```

## Usage

Keep the environment active. The exports let the driver and Ray worker register the `fastsac` policy loss. Add `worker=false` to both commands to run in the driver.

```bash
export PYTHONPATH="$PWD/algorithms/fastsac"
export RLINF_EXT_MODULE=rlinf_fastsac OMP_NUM_THREADS=1 RAY_ADDRESS=local
mkdir -p outputs
out=$(mktemp -d "$PWD/outputs/fastsac.XXXXXXXX")
python -m rlinf_fastsac.train checkpoint="$out/hopper.pt"
python -m rlinf_fastsac.train resume="$out/hopper.pt" steps=3 checkpoint="$out/resumed.pt"
```

The first run collects 24 transitions and performs 5 updates. The second restores the networks, optimizers, temperature, replay buffer and random generator states. It resets Hopper and runs 3 more steps in each of 4 environments, adding 12 transitions and reaching 36 transitions and 8 updates. The checkpoint omits the physical state of ongoing episodes.

## Recipe

In [train.yaml](configs/train.yaml), `training.worlds=4` runs four environments in parallel. Each step stores one transition per environment. After `training.warmup=8` transitions, each step samples a batch of 8 and updates the actor, both critics and the entropy temperature. Each critic projects its own soft target onto 33 atoms. Timeouts bootstrap from the final observation. A true termination always stops bootstrapping.

## Verification

With the same exports, run the offline tests first, then enable the simulator test.

```bash
python -m pytest -q algorithms/fastsac/tests
FASTSAC_LIVE=1 python -m pytest -q algorithms/fastsac/tests
```

The offline run passed 12 tests and skipped the simulator test. All 13 passed with it enabled. On CPU with seed 917, direct and worker checkpoints matched exactly after both runs. The final temperature was 0.099500 at update 5 and 0.099197 at update 8. This short run checks training and resume only. Throughput and policy convergence remain unmeasured.
