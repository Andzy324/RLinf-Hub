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

"""Verify the CPU recipe can be composed without simulator assets."""

import os
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


def test_compose_unitreeh1_recipe():
    config = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config)):
        recipe = compose(config_name="unitreeh1_walk", overrides=["iterations=2"])
    assert recipe.iterations == 2
    assert recipe.ppo.obs_groups.actor == ["policy"]
    assert recipe.ppo.obs_groups.critic == ["policy"]


@pytest.mark.skipif(
    os.environ.get("H1_TEST_MJWARP") != "1",
    reason="set H1_TEST_MJWARP=1 to run the single-GPU acceptance test",
)
def test_mjwarp_rollout_matches_native():
    import jax
    import numpy as np
    import ray
    import torch
    from loco_mujoco.task_factories import DefaultDatasetConf, ImitationFactory
    from loco_mujoco_hub.train import RemoteUnitreeH1, launch_worker

    seed, num_envs = 0, 4
    try:
        rank = int(os.environ.get("H1_WORKER_GPU_RANK", "0"))
        worker = launch_worker(seed, "mjwarp", num_envs, rank)
        assert jax.default_backend() == "gpu" and len(jax.devices("gpu")) == 1
        env, trajectory = ImitationFactory.make(
            "MjxUnitreeH1",
            default_dataset_conf=DefaultDatasetConf(["walk"]),
            use_mjwarp=True,
            naconmax=64 * num_envs,
            njmax=256,
        )
        reset = jax.jit(jax.vmap(env.mjx_reset, in_axes=(0, None)))
        advance = jax.jit(jax.vmap(env.mjx_step, in_axes=(0, 0, None)))
        state = reset(jax.random.split(jax.random.key(seed), num_envs), trajectory)
        rng = np.random.default_rng(seed)
        completed = 0
        remote = RemoteUnitreeH1(worker, num_envs, "mjwarp")
        np.testing.assert_array_equal(
            remote.get_observations()["policy"], state.observation
        )
        for _ in range(128):
            action = rng.uniform(-0.05, 0.05, (num_envs, remote.num_actions)).astype(
                np.float32
            )
            obs, reward, ended, extras = remote.step(torch.from_numpy(action))
            space = env.info.action_space
            state = advance(state, np.clip(action, space.low, space.high), trajectory)
            absorbing, done = np.asarray(state.absorbing), np.asarray(state.done)
            np.testing.assert_allclose(
                obs["policy"], state.observation, atol=1e-5, rtol=1e-5, equal_nan=False
            )
            np.testing.assert_allclose(
                reward, state.reward, atol=1e-6, rtol=1e-5, equal_nan=False
            )
            np.testing.assert_array_equal(ended, absorbing | done)
            np.testing.assert_array_equal(extras["time_outs"], done & ~absorbing)
            completed += int(ended.sum())
        assert completed > 0
    finally:
        ray.shutdown()
