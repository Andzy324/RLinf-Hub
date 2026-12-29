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
"""Vectorized one-step replay and fresh-world checkpoint resume."""

from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .learning import Learner, Recipe

CPU = torch.device("cpu")


class Session:
    """Train in a synchronous Hopper environment owned by the caller."""

    def __init__(
        self, c: Recipe, env, resume: str | None = None, *, device: torch.device = CPU
    ):
        self.c, self.env = c, env
        low, high = map(torch.as_tensor, (env.action_space.low, env.action_space.high))
        self.device = device
        self.agent = Learner(c, env.obs_dim, low.to(device), high.to(device))
        self.steps = 0
        self.replay = [
            torch.zeros(c.capacity * c.worlds, *shape, device=device)
            for shape in [(env.obs_dim,), low.shape, (), (), (env.obs_dim,)]
        ]
        if resume is not None:
            self.restore(torch.load(resume, map_location="cpu", weights_only=True))
        self.obs = env.reset()[0]["states"].clone()
        self._states(self.obs)

    def _states(self, x):
        if (
            x.shape != (self.c.worlds, self.env.obs_dim)
            or x.dtype != torch.float32
            or x.device != self.device
        ):
            raise ValueError("Expected finite float32 Hopper states [worlds, obs_dim]")

        self._finite(x)

    @staticmethod
    def _finite(x):
        if x.is_cuda:
            torch._assert_async(x.isfinite().all(), "Nonfinite rollout tensor")
        elif not x.isfinite().all():
            raise ValueError("Nonfinite rollout tensor")

    def step(self):
        """Bootstrap timeouts on final observations, never on reset states."""
        c = self.c
        with torch.no_grad():
            action, _ = self.agent.sample(self.obs)
            self._finite(action)
            obs, r, term, timeout, info = self.env.step(action)
            next_obs = obs["states"].clone()
            self._states(next_obs)
            if (
                any(v.shape != (c.worlds,) for v in (r, term, timeout))
                or term.dtype != torch.bool
                or timeout.dtype != torch.bool
                or any(v.device != self.device for v in (r, term, timeout))
            ):
                raise ValueError("Expected finite rewards and boolean flags per world")
            self._finite(r)
            y = next_obs
            done = term | timeout
            mask = info.get("_final_observation")
            if mask is None:
                mask = torch.zeros_like(done)
            if done.is_cuda:
                torch._assert_async(
                    (mask.to(self.device) == done).all(),
                    "Invalid final observation mask",
                )
            elif not torch.equal(mask, done):
                raise ValueError("Missing or inconsistent final observation mask")
            if "final_observation" in info:
                y = torch.where(
                    done[:, None], info["final_observation"]["states"], next_obs
                )
                self._states(y)
            elif done.is_cuda:
                torch._assert_async((~done).all(), "Missing final observation")
            elif done.any():
                raise ValueError("Missing final observation")
            offset = (self.steps % c.capacity) * c.worlds
            for buf, x in zip(
                self.replay, (self.obs, action, r, c.gamma * (~term), y), strict=True
            ):
                buf[offset : offset + c.worlds].copy_(x)
            self.steps += 1
            self.obs = next_obs
        result = {
            "reward": r.sum() if r.is_cuda else r.sum().item(),
            "timeouts": timeout.sum() if timeout.is_cuda else int(timeout.sum()),
            "terminations": term.sum() if term.is_cuda else int(term.sum()),
        }
        size = min(self.steps, c.capacity) * c.worlds
        if size >= max(c.warmup, c.batch):
            indices = torch.randint(
                size, (c.batch,), generator=self.agent.rng, device=self.device
            )
            result.update(self.agent.update([buf[indices] for buf in self.replay]))
        return result

    def _components(self):
        a = self.agent
        return {
            "actor": a.actor,
            "critics": a.q,
            "target": a.target,
            "temperature": a.temperature,
            "policy_optimizer": a.policy,
            "critic_optimizer": a.critic,
            "temperature_optimizer": a.tuner,
        }

    def save(self, path: Path):
        """Replace the previous file only after serialization succeeds."""
        state = {
            "format": "fastsac-v1",
            "backend": self.device.type,
            "training": asdict(self.c),
            "steps": self.steps,
            "updates": self.agent.updates,
            "components": {k: v.state_dict() for k, v in self._components().items()},
            "replay": self.replay,
            "generator": self.agent.rng.get_state(),
            "reset_rng": self.env._np_generator.bit_generator.state,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            tmp = Path(file.name)
            try:
                torch.save(state, file)
                file.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)

    def restore(self, state):
        """Restore the learner and replay before sampling a fresh reset."""
        if state.get("format") != "fastsac-v1" or state.get("training") != asdict(
            self.c
        ):
            raise ValueError(
                "Incompatible FastSAC checkpoint or training configuration"
            )
        if state.get("backend", "cpu") != self.device.type:
            raise ValueError("Incompatible checkpoint backend")
        steps = state["steps"]
        first = (max(self.c.batch, self.c.warmup) + self.c.worlds - 1) // self.c.worlds
        if (
            type(steps) is not int
            or steps < 0
            or state["updates"] != max(0, steps - first + 1)
        ):
            raise ValueError("Inconsistent checkpoint counters")
        for dest, src in zip(self.replay, state["replay"], strict=True):
            if (
                src.shape != dest.shape
                or src.dtype != dest.dtype
                or not src.isfinite().all()
            ):
                raise ValueError("Invalid checkpoint replay")
            dest.copy_(src)
        for key, component in self._components().items():
            component.load_state_dict(state["components"][key])
        self.steps, self.agent.updates = steps, state["updates"]
        self.agent.rng.set_state(state["generator"])
        self.env._np_generator.bit_generator.state = state["reset_rng"]
