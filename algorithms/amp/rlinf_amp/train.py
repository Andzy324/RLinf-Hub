# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Train the AMP discriminator and one H1 PPO policy on CPU."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from .reward import mix_rewards, update_discriminator


def load_expert() -> torch.Tensor:
    """Load adjacent observations from the pinned UnitreeH1 walk."""
    from huggingface_hub import hf_hub_download
    from loco_mujoco.core.trajectory import Trajectory
    from loco_mujoco.task_factories import CustomDatasetConf, ImitationFactory

    path = Path(
        hf_hub_download(
            "robfiras/loco-mujoco-datasets",
            "DefaultDatasets/mocap/UnitreeH1/walk.npz",
            repo_type="dataset",
            revision="75479db3e07a86a4477982ca8a706b8a45828974",
        )
    )
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "144ffaf90969cffed8391fbc36a4ae43784e6a5df2f997bab039494cf73c068e"
    ):
        raise ValueError("Unexpected UnitreeH1 walk file")
    frames = 256
    with (
        tempfile.TemporaryDirectory() as directory,
        np.load(path, allow_pickle=True) as motion,
    ):
        fields = dict(motion)
        for key in ("qpos", "qvel"):
            fields[key] = fields[key][:frames]
        fields["split_points"] = np.array([0, len(fields["qpos"])])
        prefix = Path(directory) / "walk.npz"
        np.savez(prefix, **fields)
        trajectory = Trajectory.load(prefix)
        env, _ = ImitationFactory.make(
            "UnitreeH1",
            custom_dataset_conf=CustomDatasetConf(trajectory),
            n_substeps=20,
        )
        try:
            data = env.create_dataset()
        finally:
            env.stop()
        return torch.as_tensor(
            np.concatenate([data.observations, data.next_observations], axis=1),
            dtype=torch.float32,
        )


def weights(module: torch.nn.Module) -> torch.Tensor:
    """Flatten model parameters for update and reload comparisons."""
    return torch.cat([param.detach().flatten() for param in module.parameters()])


def verify_optimizer(
    original: torch.optim.Optimizer, restored: torch.optim.Optimizer
) -> None:
    """Check all per-parameter moments, counters and group settings."""
    expected, actual = original.state_dict(), restored.state_dict()
    if not expected["state"] or expected["param_groups"] != actual["param_groups"]:
        raise RuntimeError("Missing optimizer state or changed parameter groups")
    torch.testing.assert_close(actual["state"], expected["state"], rtol=0, atol=0)


def train(args: DictConfig) -> None:
    """Run CPU PPO and verify the saved models and optimizers."""
    from loco_mujoco_hub import train as h1
    from rlinf.algorithms.rewards import get_rule_based_reward_class
    from rsl_rl.runners import OnPolicyRunner

    from rlinf_amp import register

    register()
    if (
        type(args.iterations) is not int
        or args.iterations < 1
        or not 0 <= args.style_weight <= 1
    ):
        raise ValueError(
            f"Expected positive iterations and style_weight in [0, 1], got {args.iterations} and {args.style_weight}"
        )
    config = Path(h1.__file__).resolve().parents[1] / "configs/unitreeh1_walk.yaml"
    output = Path(args.output_dir)
    torch.manual_seed(args.seed)
    expert = load_expert()
    worker = h1.launch_worker(args.seed, "cpu", 1, 0)
    env = h1.RemoteUnitreeH1(worker)
    cfg = OmegaConf.to_container(OmegaConf.load(config).ppo, resolve=True)
    algo = OnPolicyRunner(env, cfg, device="cpu").alg
    algo.train_mode()
    obs = env.get_observations()
    reward_cls = get_rule_based_reward_class(args.reward_type)
    reward = reward_cls(args)
    discriminator = reward.discriminator
    discriminator.fit_normalizer(expert)
    optimizer = torch.optim.Adam(discriminator.parameters(), lr=3e-4)
    before = {
        name: weights(model)
        for name, model in [
            ("actor", algo.actor),
            ("critic", algo.critic),
            ("discriminator", discriminator),
        ]
    }

    policy_pairs = []
    with torch.no_grad():
        for _ in range(cfg["num_steps_per_env"]):
            action = algo.actor(obs, stochastic_output=True)
            nxt, _, ended, _ = env.step(action)
            if not ended.item():
                policy_pairs.append(torch.cat([obs["policy"], nxt["policy"]], dim=1))
            obs = nxt

    for _ in range(args.iterations):
        if not policy_pairs:
            raise RuntimeError("No within-episode transitions for AMP")
        generated = torch.cat(policy_pairs)
        loss, penalty = update_discriminator(
            discriminator, optimizer, expert, generated
        )
        policy_pairs = []
        style_rewards, task_rewards = [], []
        ended_count = 0
        with torch.no_grad():
            for _ in range(cfg["num_steps_per_env"]):
                action = algo.act(obs)
                nxt, task, ended, extras = env.step(action)
                pair = torch.cat([obs["policy"], nxt["policy"]], dim=1)
                # The CPU worker returns a reset observation when an episode ends.
                # Exclude that cross-episode pair from the style reward.
                if not ended.item():
                    policy_pairs.append(pair)
                style = reward.get_reward(pair, ended)
                mixed = mix_rewards(task, style, args.style_weight)
                algo.process_env_step(nxt, mixed, ended, extras)
                ended_count += int(ended.item())
                task_rewards.append(task.item())
                style_rewards.append(style.item())
                obs = nxt
            algo.compute_returns(obs)
        metrics = algo.update()
    changes = {
        name: (weights(model) - before[name]).norm().item()
        for name, model in [
            ("actor", algo.actor),
            ("critic", algo.critic),
            ("discriminator", discriminator),
        ]
    }
    if not all(np.isfinite(v) and v > 0 for v in changes.values()):
        raise RuntimeError(f"Expected finite, nonzero model updates, got {changes}")
    if not all(np.isfinite(v) for v in metrics.values()):
        raise FloatingPointError(f"Non-finite PPO metrics: {metrics}")
    if not all(0 <= value <= 1 for value in style_rewards):
        raise FloatingPointError("Expected finite style rewards in [0, 1]")
    result = {
        "iterations": args.iterations,
        "seed": args.seed,
        "expert_pairs": len(expert),
        "discriminator_policy_pairs": len(generated),
        "features": expert.shape[1],
        "ppo_steps": len(style_rewards),
        "rollout_ends": ended_count,
        "discriminator_loss": loss,
        "gradient_penalty": penalty,
        "style_reward_mean": float(np.mean(style_rewards)),
        "style_reward_std": float(np.std(style_rewards)),
        "task_reward_mean": float(np.mean(task_rewards)),
        "parameter_l2_change": changes,
        "ppo_metrics": metrics,
    }
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ppo": algo.save(),
            "discriminator": discriminator.state_dict(),
            "discriminator_optimizer": optimizer.state_dict(),
        },
        output / "checkpoint.pt",
    )
    checkpoint = torch.load(
        output / "checkpoint.pt", map_location="cpu", weights_only=True
    )
    again = OnPolicyRunner(
        env,
        OmegaConf.to_container(OmegaConf.load(config).ppo, resolve=True),
        device="cpu",
    ).alg
    again.load(checkpoint["ppo"], load_cfg=None, strict=True)
    restored = reward_cls(args).discriminator
    restored.load_state_dict(checkpoint["discriminator"])
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=3e-4)
    restored_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])
    verify_optimizer(optimizer, restored_optimizer)
    verify_optimizer(algo.optimizer, again.optimizer)
    for original, loaded in (
        (algo.actor, again.actor),
        (algo.critic, again.critic),
        (discriminator, restored),
    ):
        torch.testing.assert_close(weights(loaded), weights(original), rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(
            restored.style(expert), discriminator.style(expert), rtol=0, atol=0
        )
    result["fresh_checkpoint_reload_exact"] = True
    sys.stdout.write(json.dumps(result) + "\n")
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


@hydra.main(version_base="1.3", config_path="../configs", config_name="h1")
def main(cfg: DictConfig) -> None:
    """Run the recipe and release Ray on completion or interruption."""
    import ray

    try:
        train(cfg)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
