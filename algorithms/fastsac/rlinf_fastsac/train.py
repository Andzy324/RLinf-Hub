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
"""Train a distributional stochastic policy on Hopper."""

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig
from rlinf.utils.ext_module import load_user_extension_module

from . import checked_loss
from .learning import Recipe
from .session import Session


def validate(cfg: DictConfig) -> Recipe:
    """Check inputs before scheduling a worker."""
    if (
        set(cfg) != {"worker", "steps", "training", "checkpoint", "resume"}
        or type(cfg.worker) is not bool
    ):
        raise ValueError("Expected worker, steps, training, checkpoint and resume")
    if type(cfg.steps) is not int or cfg.steps < 1:
        raise ValueError("Expected positive integer steps")
    for path in (cfg.checkpoint, cfg.resume):
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError("Expected a path or null")
    recipe = Recipe(**cfg.training)
    load_user_extension_module()
    checked_loss()
    return recipe


def train(cfg: DictConfig) -> dict:
    """Run additional vector steps, resuming into fresh worlds if requested."""
    c = validate(cfg)
    from contextlib import closing

    from rlinf.envs.sim.mujoco_warp.mujoco_warp_env import MujocoWarpEnv

    with closing(
        MujocoWarpEnv(
            {
                "task_name": "hopper",
                "device": "cpu",
                "max_episode_steps": c.horizon,
                "seed": c.seed,
            },
            num_envs=c.worlds,
        )
    ) as env:
        run = Session(c, env, cfg.resume)
        reward = 0.0
        for _ in range(cfg.steps):
            stats = run.step()
            reward += stats["reward"]
        if cfg.checkpoint:
            run.save(Path(cfg.checkpoint))
        return {
            "transitions": run.steps * c.worlds,
            "updates": run.agent.updates,
            "run_reward_sum": reward,
            "last": stats,
        }


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """Dispatch a CPU worker or run in the current process."""
    validate(cfg)
    if cfg.worker:
        from rlinf.scheduler import Cluster, NodePlacementStrategy

        from .worker import FastSACWorker

        group = FastSACWorker.create_group().launch(
            cluster=Cluster(num_nodes=1),
            placement_strategy=NodePlacementStrategy([0]),
            name="FastSAC",
        )
        try:
            result = group.fit(cfg).wait()[0]
        finally:
            group.shutdown()
    else:
        result = train(cfg)
    logging.getLogger(__name__).info("FastSAC %s", result)


if __name__ == "__main__":
    main()
