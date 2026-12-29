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
"""Entropy-regularized actor objective for the Hub FastSAC recipe."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

_registered = None


def actor_loss(
    *, twin_q_values: Tensor, log_prob: Tensor, alpha: Tensor
) -> tuple[Tensor, dict]:
    """Average over critics before taking the policy expectation."""
    if (
        log_prob.ndim != 1
        or not log_prob.numel()
        or twin_q_values.shape != (2, log_prob.numel())
    ):
        raise ValueError("Expected twin_q_values [2, batch] and log_prob [batch]")
    if alpha.ndim:
        raise ValueError("Expected scalar temperature")
    if alpha.is_cuda:
        import torch

        torch._assert_async(alpha.isfinite() & (alpha > 0), "Invalid temperature")
    elif not alpha.isfinite() or alpha <= 0:
        raise ValueError("Expected a finite positive scalar temperature")
    loss = (alpha.detach() * log_prob - twin_q_values.mean(0)).mean()
    if not loss.is_cuda and not loss.isfinite():
        raise FloatingPointError("Nonfinite actor loss")
    return loss, {"actor_loss": loss.detach() if loss.is_cuda else loss.item()}


def checked_loss():
    """Reject missing registration and collisions in either process."""
    from rlinf.algorithms.registry import get_policy_loss

    if _registered is None or get_policy_loss("fastsac") is not _registered:
        raise RuntimeError(
            "Expected RLINF_EXT_MODULE=rlinf_fastsac and an unambiguous fastsac loss"
        )
    return _registered


def register() -> None:
    """Register the actor objective with RLinf."""
    global _registered
    from rlinf.algorithms.registry import LOSS_REGISTRY, register_policy_loss

    if "fastsac" not in LOSS_REGISTRY:
        _registered = register_policy_loss("fastsac")(actor_loss)
    checked_loss()
