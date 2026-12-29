# FastSAC

[English](README.md) | [简体中文](README.zh-CN.md)

本示例在 [RLinf 2e2243d7e](https://github.com/RLinf/RLinf/commit/2e2243d7edeaab1fd55d559685841f31a991036d) 中用 CPU 训练 MuJoCo Warp Hopper 的随机 policy。actor、熵温度和 categorical critic 的目标函数参考了 [Holosoma FastSAC](https://github.com/amazon-far/holosoma/tree/2d1b39bf761a8c4e9eac9b0594a34da493c41dfd/src/holosoma/holosoma/agents/fast_sac)。

## 安装

在 Linux 上安装 uv 后，从 RLinf-Hub 根目录用 Bash 执行以下命令。请为 RLinf 预留一个新的同级目录。以可编辑模式安装后，模拟器可直接读取仓库里的 XML。训练从头开始，无需渲染。

```bash
git clone https://github.com/RLinf/RLinf.git ../RLinf-fastsac
git -C ../RLinf-fastsac checkout --detach 2e2243d7edeaab1fd55d559685841f31a991036d
uv venv --python 3.11 .venv-fastsac
source .venv-fastsac/bin/activate
uv pip install --torch-backend cpu -e ../RLinf-fastsac torch==2.11.0 numpy==2.4.6 ray==2.59.0 hydra-core==1.3.7 pytest==9.1.1 -r algorithms/fastsac/requirements.txt
```

## 使用方法

保持虚拟环境激活。以下环境变量让主进程和 Ray worker 都能注册 `fastsac` policy loss。如需直接在主进程中训练，给两条训练命令都加上 `worker=false`。

```bash
export PYTHONPATH="$PWD/algorithms/fastsac"
export RLINF_EXT_MODULE=rlinf_fastsac OMP_NUM_THREADS=1 RAY_ADDRESS=local
mkdir -p outputs
out=$(mktemp -d "$PWD/outputs/fastsac.XXXXXXXX")
python -m rlinf_fastsac.train checkpoint="$out/hopper.pt"
python -m rlinf_fastsac.train resume="$out/hopper.pt" steps=3 checkpoint="$out/resumed.pt"
```

首次运行收集 24 条经验，更新 5 次。第二次运行恢复网络、优化器、熵温度、经验回放缓冲区和随机数生成器状态，重置 Hopper 后，4 个环境各再运行 3 步，共新增 12 条经验，累计收集 36 条经验、更新 8 次。checkpoint 不保存未结束回合的物理状态。

## 训练配置

在 [train.yaml](configs/train.yaml) 中，`training.worlds=4` 表示并行运行 4 个环境，每步各存一条经验。收集到 `training.warmup=8` 条经验后，每步采样 8 条，更新 actor、两个 critic 和熵温度。每个 critic 将各自的 soft target 投影到 33 个支撑点上。超时时用重置前的最后观测估计后续回报，真正终止时后续回报为零。

## 验证

沿用上述环境变量，先跑离线测试，再启用模拟器测试。

```bash
python -m pytest -q algorithms/fastsac/tests
FASTSAC_LIVE=1 python -m pytest -q algorithms/fastsac/tests
```

离线测试通过 12 项，跳过模拟器测试。启用模拟器后 13 项全部通过。使用 CPU 和随机种子 917 时，主进程与 worker 在两次运行后保存的 checkpoint 逐项一致。第 5 次和第 8 次更新后的熵温度分别为 0.099500 和 0.099197。短测只验证训练与恢复流程，尚未评估吞吐量或 policy 的收敛性。
