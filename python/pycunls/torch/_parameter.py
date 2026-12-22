# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Group values as parameters of any ``torch.optim`` optimizer: :class:`ManifoldParameter`."""

from __future__ import annotations

import weakref
from typing import Optional

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from ._groups import Group

# The parameters to rebase after an optimizer step, by id of their delta (weak: a deleted module
# leaves nothing behind), and the matching parameters of every optimizer seen (weak by optimizer).
_REGISTRY: "weakref.WeakValueDictionary[int, ManifoldParameter]" = weakref.WeakValueDictionary()
_MATCHES: "weakref.WeakKeyDictionary[torch.optim.Optimizer, tuple]" = weakref.WeakKeyDictionary()
_HOOK: Optional[object] = None
#: Bumped whenever a parameter registers (a new one, a copy, a moved one): cached matches of
#: the optimizers are rebuilt.
_GENERATION = 0


def _register(m: "ManifoldParameter") -> None:
    global _GENERATION, _HOOK
    if _HOOK is None:
        _HOOK = register_optimizer_step_post_hook(_after_step)
    _REGISTRY[id(m.delta)] = m
    _GENERATION += 1


def _after_step(optimizer: torch.optim.Optimizer, args, kwargs) -> None:
    """The global optimizer step post-hook: rebases the parameters this optimizer owns."""
    count = sum(len(g["params"]) for g in optimizer.param_groups)
    cached = _MATCHES.get(optimizer)
    if cached is None or cached[0] != count or cached[1] != _GENERATION:
        owned = []
        for group in optimizer.param_groups:
            for p in group["params"]:
                m = _REGISTRY.get(id(p))
                if m is not None and m.delta is p:
                    owned.append(weakref.ref(m))
        cached = (count, _GENERATION, owned)
        _MATCHES[optimizer] = cached
    for ref in cached[2]:
        m = ref()
        if m is not None and m.auto_rebase:
            m.rebase()


class ManifoldParameter(torch.nn.Module):
    """A group value that trains with any ``torch.optim`` optimizer (SGD, Adam, LBFGS, ...), in
    any loss, with no change to the training loop::

        self.extrinsic = pt.ManifoldParameter(pt.SE3.identity())
        ...
        T = self.extrinsic.value                    # a pt.SE3, differentiable

    The optimizer sees ``delta``, a tangent vector ``[*batch, tangent_size]``; the value is
    ``base ⊞ delta = base Exp(delta)`` (the solver's ⊞, right perturbation). With ``rebase``
    (default), after every step of an optimizer that owns ``delta`` the step is folded into
    ``base`` and ``delta`` reset to 0 (a PyTorch optimizer step post-hook), so each step is a
    gradient step in the tangent space at the current value followed by the exponential.

    Adam's running averages live in ``delta``'s coordinates: a rebase rotates the tangent space
    they refer to by ``Ad(Exp(-delta))``, negligible at ordinary learning rates. ``rebase=False``
    keeps the base fixed (fine-tuning near the initial value; the averages stay exact).
    Optimizers that do not subclass ``torch.optim.Optimizer`` get no automatic rebase; call
    :meth:`rebase` after their steps.

    Args:
        init: The initial value: a group value of any batch shape (e.g. ``pt.SE3.identity()``,
            ``pt.SO3.from_quaternion(q, order="xyzw")``).
        rebase: Fold ``delta`` into ``base`` after every optimizer step.
    """

    def __init__(self, init: Group, rebase: bool = True):
        super().__init__()
        if not isinstance(init, Group):
            raise TypeError(f"pycunls.torch.ManifoldParameter: init must be a group value (got "
                            f"{type(init).__name__}). Fix: e.g. pt.SE3.identity() or "
                            "pt.SE3.from_rt(R, t); vectors are ordinary nn.Parameters.")
        self.group = type(init)
        self.register_buffer("base", init.matrix().detach().clone().float())
        self.delta = torch.nn.Parameter(
            torch.zeros(tuple(init.shape) + (self.group.tangent_size,), dtype=torch.float32,
                        device=self.base.device))
        self.auto_rebase = bool(rebase)
        _register(self)

    @property
    def value(self) -> Group:
        """``base ⊞ delta``: the current value, differentiable in ``delta``."""
        return self.group(self.base).plus(self.delta)

    @torch.no_grad()
    def rebase(self) -> None:
        """Folds ``delta`` into ``base`` and resets ``delta`` to 0, re-orthonormalizing the
        rotation (float32 rounding would otherwise accumulate over many steps). No host
        synchronization: capturable in a CUDA graph."""
        self.base.copy_(self.group._renormalized(self.value.matrix()))
        self.delta.zero_()

    def _apply(self, fn, recurse=True):
        # .cuda() / .to() may replace delta: keep the registry keyed by the live tensor.
        out = super()._apply(fn, recurse)
        _register(self)
        return out

    def __setstate__(self, state):
        # copy.deepcopy and pickle: the copy rebases too.
        super().__setstate__(state)
        _register(self)

    def extra_repr(self) -> str:
        return (f"{self.group.name}, shape={tuple(self.delta.shape[:-1])}, "
                f"rebase={self.auto_rebase}")
