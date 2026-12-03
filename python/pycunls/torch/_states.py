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

"""State types (the built-in manifolds as PyTorch sees them) and state handles (named sets of
states that factors connect to by slicing, like tensors)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import torch

from .. import _pycunls_core as _core
from ._lie import mm, se3_hat, so3_hat


class StateType:
    """A built-in state manifold: ambient storage ``shape`` per state, ``tangent`` size, and
    the operations the PyTorch front end needs (first-order ``x ⊞ δ`` for Jacobians, the
    projection of ambient cotangents to the tangent space and the lift of tangent gradients
    back, the identity element). Use :data:`SE3`, :data:`SO3` or :func:`Vector`."""

    name: str = ""
    shape: Tuple[int, ...] = ()
    tangent: int = 0

    def batch(self, buffer: torch.Tensor, count: int, constant: Optional[torch.Tensor]):
        """The cuNLS state batch over ``buffer`` (``count`` states, ``constant`` int32 ids)."""
        cls, extra = self._core_class()
        if constant is not None and constant.numel():
            batch = cls(buffer, count, constant, constant.numel(), **extra)
            batch.set_num_active_states(count, constant.numel())
        else:
            batch = cls(buffer, count, **extra)
            batch.set_num_active_states(count)
        return batch

    def identity(self, count: int, device) -> torch.Tensor:
        """``count`` identity elements (zeros for vectors)."""
        return torch.zeros((count,) + self.shape, device=device)

    def plus(self, x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """``x ⊞ δ`` to first order in δ: exact derivative at δ = 0 (Jacobians)."""
        raise NotImplementedError

    def to_tangent(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Ambient cotangent ``g`` at ``x`` -> tangent cotangent ``Pᵀ g``, P = ∂(x ⊞ δ)/∂δ|₀."""
        raise NotImplementedError

    def to_ambient(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Tangent gradient -> minimal-norm ambient gradient ``P (PᵀP)⁻¹ g``: correct for any
        upstream map onto the manifold."""
        raise NotImplementedError

    def _core_class(self):
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"pycunls.torch.{self.name}"

    def __eq__(self, other) -> bool:   # by value: Vector(3) == Vector(3), also under dynamo
        return isinstance(other, StateType) and other.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)


class _VectorType(StateType):
    def __init__(self, dim: int):
        self.name, self.shape, self.tangent = f"Vector({dim})", (dim,), dim

    def plus(self, x, d):
        return x + d

    def to_tangent(self, x, g):
        return g

    def to_ambient(self, x, g):
        return g

    def _core_class(self):
        return _core.VectorStateBatch, {"dim": self.tangent}


def _vee_skew(M: torch.Tensor) -> torch.Tensor:
    """⟨M, hat(e_i)⟩ for i = 0..2: the rotation part of a tangent cotangent."""
    return torch.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0],
                        M[..., 1, 0] - M[..., 0, 1]], -1)


class _SO3Type(StateType):
    name, shape, tangent = "SO3", (3, 3), 3

    def identity(self, count, device):
        return torch.eye(3, device=device).repeat(count, 1, 1)

    def plus(self, x, d):
        return x + mm(x, so3_hat(d))

    def to_tangent(self, x, g):
        return _vee_skew(mm(x.transpose(-1, -2), g))

    def to_ambient(self, x, g):
        return mm(x, so3_hat(0.5 * g))      # PᵀP = 2 I

    def _core_class(self):
        return _core.SO3StateBatch, {}


class _SE3Type(StateType):
    name, shape, tangent = "SE3", (4, 4), 6

    def identity(self, count, device):
        return torch.eye(4, device=device).repeat(count, 1, 1)

    def plus(self, x, d):
        return x + mm(x, se3_hat(d))

    def to_tangent(self, x, g):
        M = mm(x.transpose(-1, -2), g)
        return torch.cat([_vee_skew(M), M[..., :3, 3]], -1)

    def to_ambient(self, x, g):
        return mm(x, se3_hat(torch.cat([0.5 * g[..., :3], g[..., 3:]], -1)))  # PᵀP = diag(2, 1)

    def _core_class(self):
        return _core.SE3StateBatch, {}


#: SE(3) poses, ``[4, 4]`` row-major world_from_body, tangent [ω, v] (right perturbation).
SE3: StateType = _SE3Type()
#: SO(3) rotations, ``[3, 3]``, tangent ω (right perturbation).
SO3: StateType = _SO3Type()


def Vector(dim: int) -> StateType:
    """Vectors of ``dim`` components (``VectorStateBatch``)."""
    return _VectorType(int(dim))


class States:
    """A named set of states of one problem instance, returned by
    :meth:`pycunls.torch.Problem.add_state`. Index it like a tensor to connect factors:
    ``pose[:-1]``, ``pose[1:]``, ``pose[0]``, ``pose[[0, 3]]`` or ``pose`` itself (all)."""

    def __init__(self, name: str, kind: StateType, count: int):
        self.name, self.kind, self.count = name, kind, count

    def __getitem__(self, key) -> "StateRef":
        return StateRef(self, np.arange(self.count)[_numpy_key(key)])

    def __len__(self) -> int:
        return self.count

    def __repr__(self) -> str:
        return f"States({self.name!r}, {self.kind!r}, count={self.count})"


class StateRef:
    """Some states of a :class:`States`, one per factor (a single one is broadcast)."""

    def __init__(self, states: States, indices: Any):
        self.states = states
        self.indices = np.atleast_1d(np.asarray(indices, dtype=np.int64))


def _numpy_key(key):
    if isinstance(key, torch.Tensor):
        return key.cpu().numpy()
    return key


def as_ref(x) -> StateRef:
    """A connection: a :class:`StateRef`, or a whole :class:`States`."""
    if isinstance(x, StateRef):
        return x
    if isinstance(x, States):
        return x[:]
    raise TypeError(f"expected states (a pycunls.torch States or a slice of one), got "
                    f"{type(x).__name__}. Fix: pass e.g. pose[:-1] or pose.")
