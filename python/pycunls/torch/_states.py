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
from ._lie import mm, se2_hat, se3_hat, sim2_hat, sim3_hat, so2_hat, so3_hat


class StateType:
    """A built-in state manifold: ambient storage ``shape`` per state, ``tangent`` size, and
    the operations the PyTorch front end needs (first-order ``x ⊞ δ`` for Jacobians, the
    projection of ambient cotangents to the tangent space and the lift of tangent gradients
    back, the identity element). Use :data:`SO2`, :data:`SE2`, :data:`Sim2`, :data:`SO3`,
    :data:`SE3`, :data:`Sim3` or :func:`Vector`."""

    name: str = ""
    shape: Tuple[int, ...] = ()
    tangent: int = 0

    #: Box bounds come with the type (an articulation's joint limits): augmented Lagrangian.
    bounded: bool = False

    def storage(self, count: int, constant: Optional[torch.Tensor], device):
        """(the cuNLS state batch of ``count`` states, ``constant`` int32 ids, its storage
        ``[count, ambient]``). Default: a buffer of values the batch reads in place."""
        buffer = torch.empty((count,) + self.shape, dtype=torch.float32, device=device)
        cls, extra = self._core_class()
        if constant is not None and constant.numel():
            batch = cls(buffer, count, constant, constant.numel(), **extra)
            batch.set_num_active_states(count, constant.numel())
        else:
            batch = cls(buffer, count, **extra)
            batch.set_num_active_states(count)
        return batch, buffer

    def values(self, storage: torch.Tensor) -> torch.Tensor:
        """The states' values ``[count, *shape]`` in the storage (a view)."""
        return storage

    def load(self, batch, storage: torch.Tensor, values: torch.Tensor, stream) -> None:
        """Writes values ``[count, *shape]`` into the storage (on the current stream)."""
        storage.copy_(values)

    def identity(self, count: int, device) -> torch.Tensor:
        """``count`` identity elements (zeros for vectors)."""
        return torch.zeros((count,) + self.shape, dtype=torch.float32, device=device)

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
        return torch.eye(3, dtype=torch.float32, device=device).repeat(count, 1, 1)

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
        return torch.eye(4, dtype=torch.float32, device=device).repeat(count, 1, 1)

    def plus(self, x, d):
        return x + mm(x, se3_hat(d))

    def to_tangent(self, x, g):
        M = mm(x.transpose(-1, -2), g)
        return torch.cat([_vee_skew(M), M[..., :3, 3]], -1)

    def to_ambient(self, x, g):
        return mm(x, se3_hat(torch.cat([0.5 * g[..., :3], g[..., 3:]], -1)))  # PᵀP = diag(2, 1)

    def _core_class(self):
        return _core.SE3StateBatch, {}


class _MatrixGroupType(StateType):
    """A matrix Lie group stored as its ``n x n`` matrix, right perturbation ``x Exp(δ)``:
    ``x ⊞ δ = x + x hat(δ)`` to first order."""

    def __init__(self, name: str, n: int, tangent: int, hat, core_class):
        self.name, self.shape, self.tangent = name, (n, n), tangent
        self._hat, self._core = hat, core_class

    def identity(self, count, device):
        return torch.eye(self.shape[0], dtype=torch.float32, device=device).repeat(count, 1, 1)

    def plus(self, x, d):
        return x + mm(x, self._hat(d))

    def to_tangent(self, x, g):
        return _vee(mm(x.transpose(-1, -2), g), self._hat, self.tangent)

    def to_ambient(self, x, g):
        """P (PᵀP)⁻¹ g with P δ = x hat(δ): the Gram matrix of the generators at x."""
        basis = torch.eye(self.tangent, dtype=x.dtype, device=x.device)
        columns = [mm(x, self._hat(e.expand(x.shape[0], -1))) for e in basis]    # P e_i
        gram = torch.stack([self.to_tangent(x, c) for c in columns], -1)         # PᵀP
        coeffs = torch.linalg.solve_ex(gram, g)[0]   # no error check: no host read (capture)
        return mm(x, self._hat(coeffs))

    def _core_class(self):
        return self._core, {}


def _vee(M: torch.Tensor, hat, tangent: int) -> torch.Tensor:
    """⟨M, hat(e_i)⟩ for every tangent direction i (the transpose of δ -> hat(δ))."""
    basis = torch.eye(tangent, dtype=M.dtype, device=M.device)
    return torch.stack([(M * hat(e)).sum((-1, -2)) for e in basis], -1)


def quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions (x, y, z, w), batched."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz], -1)


class Articulation(StateType):
    """Instances of an articulated robot (a ``pycunls.ArticulationTopology``): the values are
    ``joint_q`` (``coord_count`` floats: one per scalar joint coordinate, BALL and FREE
    quaternions as x, y, z, w), the tangent ``dof_count`` (cuNLS's ``joint_qd`` order). With
    ``limits`` (default) the topology's joint limits are box bounds (augmented Lagrangian).

    The kinematic built-ins (:class:`LinkPosition`, :class:`LinkOrientation`, :class:`LinkPose`,
    :class:`Posture`) connect to these states; their data is differentiable."""

    def __init__(self, topology, limits: bool = True):
        self.topology, self.limits = topology, limits
        self.name = f"Articulation@{id(topology):x}{'' if limits else '/unlimited'}"
        self.shape, self.tangent = (topology.coord_count,), topology.dof_count
        self.bounded = bool(limits and topology.has_limits)
        types, qs, ds = topology.joint_types, topology.joint_q_start, topology.joint_qd_start
        # Per joint in coordinate order: (kind, first coordinate, first DOF, coordinates).
        self._joints = sorted(
            (qs[j], ("ball" if t == 2 else "free" if t == 4 else "scalar"), ds[j],
             qs[j + 1] - qs[j]) for j, t in enumerate(types) if qs[j + 1] > qs[j])
        scale = [1.0] * topology.coord_count
        for q0, kind, _, n in self._joints:     # quaternion coordinates: |dq/dδ|² = 1/4
            for c in range(q0 + (3 if kind == "free" else 0), q0 + n if kind != "scalar" else q0):
                scale[c] = 4.0
        self._scale = torch.tensor(scale, dtype=torch.float32)
        self._ancestors = None

    def storage(self, count, constant, device):
        n_const = constant.numel() if constant is not None else 0
        batch = _core.ArticulationStateBatch(self.topology, count,
                                             constant if n_const else None, n_const,
                                             apply_joint_limits=self.limits)
        batch.set_num_active_states(count, n_const)
        return batch, torch.from_dlpack(batch.storage)[:count]

    def values(self, storage):
        return storage[:, :self.tangent_coords]

    @property
    def tangent_coords(self) -> int:
        return self.topology.coord_count

    def load(self, batch, storage, values, stream):
        batch.set_joint_q(values.contiguous(), len(values), stream)

    def identity(self, count, device):
        q = torch.zeros(count, self.topology.coord_count, dtype=torch.float32, device=device)
        for q0, kind, _, n in self._joints:
            if kind != "scalar":
                q[:, q0 + n - 1] = 1.0           # quaternion w
        return q

    def plus(self, x, d):
        return x + self._step(x, d)

    def _step(self, x, d):
        """P δ: the coordinates' first-order change for a tangent step δ."""
        steps = []
        for q0, kind, d0, n in self._joints:
            if kind == "scalar":
                steps.append(d[:, d0:d0 + n])
                continue
            if kind == "free":
                steps.append(d[:, d0:d0 + 3])
                q0, d0 = q0 + 3, d0 + 3
            w = d[:, d0:d0 + 3]                  # quat <- Exp(w) quat, to first order
            pure = torch.cat([w, torch.zeros_like(w[:, :1])], -1)
            steps.append(0.5 * quaternion_multiply(pure, x[:, q0:q0 + 4]))
        return torch.cat(steps, -1)

    def to_tangent(self, x, g):
        zeros = x.new_zeros(x.shape[0], self.tangent)
        return torch.func.vjp(lambda d: self._step(x, d), zeros)[1](g)[0]

    def to_ambient(self, x, g):
        return self._step(x, g) * self._scale.to(x.device)    # P (PᵀP)⁻¹ g

    def ancestors(self, device) -> torch.Tensor:
        """``[link_count, dof_count]`` bool: which DOFs move each link."""
        if self._ancestors is None or self._ancestors.device != device:
            self._ancestors = torch.as_tensor(self.topology.ancestor_dofs(), device=device)
        return self._ancestors


#: SE(3) poses, ``[4, 4]`` row-major world_from_body, tangent [ω, v] (right perturbation).
SE3: StateType = _SE3Type()
#: SO(3) rotations, ``[3, 3]``, tangent ω (right perturbation).
SO3: StateType = _SO3Type()
#: SO(2) rotations, ``[2, 2]``, tangent θ (right perturbation).
SO2: StateType = _MatrixGroupType("SO2", 2, 1, so2_hat, _core.SO2StateBatch)
#: SE(2) poses, ``[3, 3]`` [R t; 0 0 1], tangent [v_x, v_y, θ] (translation first; right
#: perturbation).
SE2: StateType = _MatrixGroupType("SE2", 3, 3, se2_hat, _core.SE2StateBatch)
#: Sim(2) similarities, ``[3, 3]`` [R t; 0 0 1/s], tangent [u_x, u_y, θ, λ = log s] (right
#: perturbation).
Sim2: StateType = _MatrixGroupType("Sim2", 3, 4, sim2_hat, _core.Similarity2StateBatch)
#: Sim(3) similarities, ``[4, 4]`` [R t; 0 1/s], tangent [ω, u, λ = log s] (right perturbation).
Sim3: StateType = _MatrixGroupType("Sim3", 4, 7, sim3_hat, _core.Similarity3StateBatch)


def Vector(dim: int) -> StateType:
    """Vectors of ``dim`` components (``VectorStateBatch``)."""
    return _VectorType(int(dim))


class States:
    """A named set of states, returned by :meth:`pycunls.torch.Problem.add_state`. Index it
    like a tensor to connect factors: ``pose[:-1]``, ``pose[1:]``, ``pose[0]``, ``pose[-1]``,
    ``pose[[0, 3]]`` or ``pose`` itself (all). With per-instance counts the index applies to
    every instance's own states (``pose[-1]``: each instance's last)."""

    def __init__(self, name: str, kind: StateType, counts: np.ndarray):
        self.name, self.kind, self.counts = name, kind, counts

    def __getitem__(self, key) -> "StateRef":
        return StateRef(self, _numpy_key(key))

    def __repr__(self) -> str:
        counts = sorted(set(self.counts.tolist()))
        return f"States({self.name!r}, {self.kind!r}, count={counts[0] if len(counts) == 1 else counts})"


class StateRef:
    """Some states of a :class:`States`, one per factor (a single one is broadcast): an index
    applied to each instance's states."""

    def __init__(self, states: States, key: Any):
        self.states, self.key = states, key

    def resolve(self, count: int) -> np.ndarray:
        """The indices it selects among ``count`` states (an IndexError if out of range)."""
        return np.atleast_1d(np.arange(count)[self.key]).astype(np.int64)

    def key_repr(self) -> tuple:
        """The index as a hashable description (part of the structure key)."""
        k = self.key
        if isinstance(k, slice):
            return ("slice", k.start, k.stop, k.step)
        if isinstance(k, (int, np.integer)):
            return ("int", int(k))
        return ("array", np.asarray(k).tobytes(), np.asarray(k).dtype.str)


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
