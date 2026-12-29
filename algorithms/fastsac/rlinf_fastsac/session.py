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


class Session:
    """Train in a synchronous Hopper environment owned by the caller."""

    def __init__(self, c: Recipe, env, resume: str | None = None):
        self.c, self.env = c, env
        low, high = map(torch.as_tensor, (env.action_space.low, env.action_space.high))
        self.agent = Learner(c, env.obs_dim, low, high)
        self.steps = 0
        self.replay = [
            torch.zeros(c.capacity * c.worlds, *shape)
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
            or not x.isfinite().all()
        ):
            raise ValueError("Expected finite float32 Hopper states [worlds, obs_dim]")

    def step(self):
        """Bootstrap timeouts on final observations, never on reset states."""
        c = self.c
        with torch.no_grad():
            action, _ = self.agent.sample(self.obs)
            if not action.isfinite().all():
                raise FloatingPointError("Nonfinite policy action")
            obs, r, term, timeout, info = self.env.step(action)
            next_obs = obs["states"].clone()
            self._states(next_obs)
            if (
                any(v.shape != (c.worlds,) for v in (r, term, timeout))
                or term.dtype != torch.bool
                or timeout.dtype != torch.bool
                or not r.isfinite().all()
            ):
                raise ValueError("Expected finite rewards and boolean flags per world")
            y = next_obs
            done = term | timeout
            if done.any():
                if not torch.equal(
                    info.get("_final_observation", torch.zeros_like(done)), done
                ):
                    raise ValueError("Missing or inconsistent final observation mask")
                y = torch.where(
                    done[:, None], info["final_observation"]["states"], next_obs
                )
                self._states(y)
            offset = (self.steps % c.capacity) * c.worlds
            for buf, x in zip(
                self.replay, (self.obs, action, r, c.gamma * (~term), y), strict=True
            ):
                buf[offset : offset + c.worlds].copy_(x)
            self.steps += 1
            self.obs = next_obs
        result = {
            "reward": r.sum().item(),
            "timeouts": int(timeout.sum()),
            "terminations": int(term.sum()),
        }
        size = min(self.steps, c.capacity) * c.worlds
        if size >= max(c.warmup, c.batch):
            indices = torch.randint(size, (c.batch,), generator=self.agent.rng)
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
