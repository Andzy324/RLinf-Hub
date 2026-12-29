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

"""RLinf extension for the H1 transition discriminator."""

from functools import cache


def _build_discriminator(cfg, torch_dtype):
    from .reward import StyleDiscriminator

    return StyleDiscriminator().to(dtype=torch_dtype)


@cache
def register() -> None:
    """Expose the reward and discriminator to RLinf in each process."""
    from rlinf.algorithms.rewards import register_reward
    from rlinf.models import register_model

    from .reward import H1StyleReward

    register_model("amp_h1", _build_discriminator)
    register_reward("amp_h1", H1StyleReward)
