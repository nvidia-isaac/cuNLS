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

"""State kinds: what the solver needs to know about a manifold (internal), and the two
manifolds that are not groups, :class:`Vector` and :class:`Articulation`.

Every state kind has three forms of its values:

* the **user form**: what ``Problem.add_state(init=...)`` takes (``[count, *shape]``: a group's
  textbook matrix, a vector, an articulation's ``joint_q``);
* the **evaluation form**: the tensor a factor's residual and the solution are built from
  (``[count, *eval_shape]``; an articulation's whole storage row, with the link poses its
  ``link()`` reads), wrapped into the value type by ``wrap``;
* the **storage**: the C++ state batch's buffer (a similarity group's ``[R t; 0 1/s]``).

Only the built-in manifolds exist (no manifold is defined in Python): a new one is added in C++.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.utils._pytree as pytree

from .. import _pycunls_core as _core
from ._groups import SE3, Group, is_group
from ._lie import mm, se3_hat

Tensor = torch.Tensor


class Kind:
    """A state manifold as the solver sees it (internal; see the module docstring)."""

    name: str = ""
    shape: Tuple[int, ...] = ()        # user form, per state
    eval_shape: Tuple[int, ...] = ()   # evaluation form, per state
    tangent: int = 0
    #: Box bounds come with the kind (an articulation's joint limits): augmented Lagrangian.
    bounded: bool = False
    #: What a factor annotates and what the solution's values are (a group class, or self).
    annotation: Any = None

    def wrap(self, t: Tensor):
        """The value type of evaluation-form tensors."""
        return t

    def unwrap(self, value) -> Tensor:
        """The evaluation-form tensor of a value (a value of the value type, or a tensor)."""
        return value

    def identity(self, count: int, device) -> Tensor:
        """``count`` identity elements in the user form."""
        raise NotImplementedError

    def plus(self, t: Tensor, d: Tensor) -> Tensor:
        """``t ⊞ d`` on the evaluation form, to first order in ``d`` (exact derivative at
        ``d = 0``: the solver's Jacobians)."""
        raise NotImplementedError

    def to_tangent(self, t: Tensor, g: Tensor) -> Tensor:
        """A cotangent ``g`` of the evaluation form at ``t`` -> the tangent cotangent."""
        raise NotImplementedError

    def to_ambient(self, x: Tensor, g: Tensor) -> Tensor:
        """A tangent gradient at user-form values ``x`` -> the gradient of the user form."""
        raise NotImplementedError

    def storage(self, count: int, constant: Optional[Tensor], device):
        """(the cuNLS state batch of ``count`` states with constant ids ``constant``, its storage
        ``[count, ambient]``)."""
        raise NotImplementedError

    def load(self, batch, buffer: Tensor, values: Tensor, stream) -> None:
        """Writes user-form values ``[count, *shape]`` into the storage (current stream)."""
        raise NotImplementedError

    def from_storage(self, rows: Tensor) -> Tensor:
        """Evaluation-form values of storage rows ``[n, ambient]``."""
        raise NotImplementedError

    def prepare(self, device) -> None:
        """Builds the device tensors the kind's operations read (before any is compiled)."""

    def __repr__(self) -> str:
        return f"pycunls.torch.{self.name}"

    def __eq__(self, other) -> bool:
        return isinstance(other, Kind) and other.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)


def _with_constants(cls, buffer: Tensor, count: int, constant: Optional[Tensor], **extra):
    """A cuNLS state batch over ``buffer`` with ``count`` active states and constant ids."""
    if constant is not None and constant.numel():
        batch = cls(buffer, count, constant, constant.numel(), **extra)
        batch.set_num_active_states(count, constant.numel())
    else:
        batch = cls(buffer, count, **extra)
        batch.set_num_active_states(count)
    return batch


# ------------------------------------------------------------------------------------------------
# Vectors
# ------------------------------------------------------------------------------------------------

class Vector(Kind):
    """Vectors of ``dim`` components: ``pt.Vector(3)``. Values are plain tensors ``[..., dim]``;
    ``x ⊞ δ = x + δ``. Annotate a factor's state argument with ``pt.Vector(dim)`` and pass it to
    ``Problem.add_state``."""

    def __init__(self, dim: int):
        dim = int(dim)
        if dim < 1:
            raise ValueError(f"pycunls.torch.Vector: dim must be >= 1 (got {dim}).")
        self.name, self.shape, self.eval_shape, self.tangent = f"Vector({dim})", (dim,), (dim,), dim
        self.annotation = self

    def identity(self, count, device):
        return torch.zeros((count,) + self.shape, dtype=torch.float32, device=device)

    def plus(self, t, d):
        return t + d

    def to_tangent(self, t, g):
        return g

    def to_ambient(self, x, g):
        return g

    def storage(self, count, constant, device):
        buffer = torch.empty((count,) + self.shape, dtype=torch.float32, device=device)
        return _with_constants(_core.VectorStateBatch, buffer, count, constant,
                               dim=self.tangent), buffer

    def load(self, batch, buffer, values, stream):
        buffer.copy_(values)

    def from_storage(self, rows):
        return rows


# ------------------------------------------------------------------------------------------------
# Groups
# ------------------------------------------------------------------------------------------------

class _GroupKind(Kind):
    """A group class as a state kind."""

    def __init__(self, group: type):
        self.group = self.annotation = group
        k = group._k
        self.name, self.shape, self.eval_shape = group.name, (k, k), (k, k)
        self.tangent = group.tangent_size

    def wrap(self, t):
        return self.group(t)

    def unwrap(self, value):
        if isinstance(value, Group):
            if type(value) is not self.group:
                raise TypeError(f"expected a {self.group.name} (got {value.name}).")
            return value.matrix()
        return value

    def identity(self, count, device):
        return self.group.identity(count, device=device).matrix()

    def plus(self, t, d):
        return self.group._plus_first_order(t, d)

    def to_tangent(self, t, g):
        return self.group._to_tangent(t, g)

    def to_ambient(self, x, g):
        return self.group._to_ambient(x, g)

    def storage(self, count, constant, device):
        buffer = torch.empty((count,) + self.shape, dtype=torch.float32, device=device)
        return _with_constants(self.group._core_class, buffer, count, constant), buffer

    def load(self, batch, buffer, values, stream):
        buffer.copy_(self.group._storage_from_matrix(values))

    def from_storage(self, rows):
        return self.group._matrix_from_storage(rows.reshape((-1,) + self.shape))


_GROUP_KINDS = {}


def kind_of(annotation) -> Optional[Kind]:
    """The state kind of an annotation or ``add_state`` kind (a group class, a :class:`Vector`,
    an :class:`Articulation`), or None for anything else."""
    if isinstance(annotation, Kind):
        return annotation
    if is_group(annotation):
        kind = _GROUP_KINDS.get(annotation)
        if kind is None:
            kind = _GROUP_KINDS[annotation] = _GroupKind(annotation)
        return kind
    return None


# ------------------------------------------------------------------------------------------------
# Articulated robots
# ------------------------------------------------------------------------------------------------

def quaternion_multiply(a: Tensor, b: Tensor) -> Tensor:
    """Hamilton product of quaternions (x, y, z, w), batched."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz], -1)


class Articulation(Kind):
    """Instances of an articulated robot (a ``pycunls.ArticulationTopology``): the values are
    ``joint_q`` (``coord_count`` floats: one per scalar joint coordinate, BALL and FREE
    quaternions as x, y, z, w), the tangent ``dof_count`` (the topology's ``joint_qd`` order). With
    ``limits`` (default) the topology's joint limits are box bounds (augmented Lagrangian).

    A factor reads an articulation as an :class:`ArticulationValue`: ``q.link(i)`` is a link's
    world pose from the solver's forward kinematics (C++), ``q.joint_q`` the coordinates."""

    def __init__(self, topology, limits: bool = True):
        if int(topology.dof_count) == 0:
            raise ValueError("pycunls.torch.Articulation: the topology has no degrees of freedom "
                             "(got dof_count = 0, expected at least 1): every joint is FIXED, so "
                             "there is nothing to solve for. Fix: give the robot a movable joint, "
                             "or pass its link poses to the factors as pt.SE3 data.")
        self.topology, self.limits = topology, limits
        self.annotation = self
        # Plain ints and lists (compiled code must not call into the topology's bindings).
        self.coord_count, self.link_count = int(topology.coord_count), int(topology.link_count)
        self.dof_count = int(topology.dof_count)
        self.joint_q_start = [int(v) for v in topology.joint_q_start]
        self.name = f"Articulation@{id(topology):x}{'' if limits else '/unlimited'}"
        self.shape = (topology.coord_count,)
        self.eval_shape = (topology.ambient_size,)
        self.tangent = topology.dof_count
        self.bounded = bool(limits and topology.has_limits)
        types, qs, ds = topology.joint_types, topology.joint_q_start, topology.joint_qd_start
        # Per joint in coordinate order: (first coordinate, kind, first DOF, coordinates).
        self._joints = sorted(
            (qs[j], ("ball" if t == 2 else "free" if t == 4 else "scalar"), ds[j],
             qs[j + 1] - qs[j]) for j, t in enumerate(types) if qs[j + 1] > qs[j])
        self._joint_of = {j: (qs[j], ("ball" if t == 2 else "free" if t == 4 else "scalar"))
                          for j, t in enumerate(types)}
        scale = [1.0] * topology.coord_count
        for q0, kind, _, n in self._joints:     # quaternion coordinates: |dq/dδ|² = 1/4
            if kind != "scalar":
                for c in range(q0 + (3 if kind == "free" else 0), q0 + n):
                    scale[c] = 4.0
        self._scale = torch.tensor(scale, dtype=torch.float32)
        self._ancestors_host = np.asarray(topology.ancestor_dofs(), dtype=np.float32)
        self._ancestors: Optional[Tensor] = None
        self.link_offset = topology.link_pose_offset(0) if topology.link_count else 0
        self.column_offset = topology.dof_column_offset(0)

    def wrap(self, t):
        return ArticulationValue(t, self)

    def unwrap(self, value):
        return value.storage_row if isinstance(value, ArticulationValue) else value

    def identity(self, count, device):
        q = torch.zeros(count, self.coord_count, dtype=torch.float32, device=device)
        for q0, kind, _, n in self._joints:
            if kind != "scalar":
                q[:, q0 + n - 1] = 1.0           # quaternion w
        return q

    def prepare(self, device) -> None:
        if self._ancestors is None or self._ancestors.device != torch.device(device):
            self._ancestors = torch.as_tensor(self._ancestors_host, device=device)
            self._scale = self._scale.to(device)

    def ancestors(self, device) -> Tensor:
        """``[link_count, dof_count]`` float: 1 where a DOF moves a link."""
        if self._ancestors is None or self._ancestors.device != device:
            self.prepare(device)
        return self._ancestors

    def _step(self, q: Tensor, d: Tensor) -> Tensor:
        """``P δ``: the coordinates' first-order change for a tangent step ``δ``."""
        steps = []
        for q0, kind, d0, n in self._joints:
            if kind == "scalar":
                steps.append(d[..., d0:d0 + n])
                continue
            if kind == "free":
                steps.append(d[..., d0:d0 + 3])
                q0, d0 = q0 + 3, d0 + 3
            w = d[..., d0:d0 + 3]                  # quat <- Exp(w) quat, to first order
            pure = torch.cat([w, torch.zeros_like(w[..., :1])], -1)
            steps.append(0.5 * quaternion_multiply(pure, q[..., q0:q0 + 4]))
        return torch.cat(steps, -1)

    def plus(self, t, d):
        """Joint coordinates by ``P δ``; every link pose by its world twist along ``δ``
        (``X ⊞ δ = X + hat(ξ) X``, ``ξ = Σ`` motion columns of the DOFs that move it); the motion
        columns unchanged (they change only to second order)."""
        C, L, T = self.coord_count, self.link_count, self.dof_count
        q = t[..., :C]
        poses = t[..., self.link_offset:self.link_offset + 12 * L].reshape(t.shape[:-1] + (L, 3, 4))
        columns = t[..., self.column_offset:self.column_offset + 6 * T].reshape(
            t.shape[:-1] + (T, 6))
        moves = self.ancestors(t.device)                                   # [L, T]
        twist = ((columns[..., None, :, :] * (d[..., None, :] * moves)[..., None])
                 .sum(-2))                                                 # [..., L, 6]
        bottom = torch.zeros_like(poses[..., :1, :])
        bottom[..., 0, 3] = 1
        X = torch.cat([poses, bottom], -2)                                 # [..., L, 4, 4]
        moved = (X + mm(se3_hat(twist), X))[..., :3, :]
        rest = t[..., self.column_offset:]
        between = t[..., C:self.link_offset]
        return torch.cat([q + self._step(q, d), between, moved.reshape(t.shape[:-1] + (12 * L,)),
                          rest], -1)

    def to_tangent(self, t, g):
        zeros = t.new_zeros(t.shape[:-1] + (self.tangent,))
        return torch.func.vjp(lambda d: self.plus(t, d), zeros)[1](g)[0]

    def to_ambient(self, x, g):
        return self._step(x, g) * self._scale.to(x.device)    # P (PᵀP)⁻¹ g

    def storage(self, count, constant, device):
        n_const = constant.numel() if constant is not None else 0
        batch = _core.ArticulationStateBatch(self.topology, count,
                                             constant if n_const else None, n_const,
                                             apply_joint_limits=self.limits)
        batch.set_num_active_states(count, n_const)
        return batch, torch.from_dlpack(batch.storage)[:count]

    def load(self, batch, buffer, values, stream):
        batch.set_joint_q(values.contiguous(), len(values), stream)

    def from_storage(self, rows):
        return rows


class ArticulationValue:
    """Articulation states as a factor or a solution sees them: ``joint_q``, and link poses from
    the solver's forward kinematics (C++; nothing runs forward kinematics in PyTorch)."""

    __slots__ = ("storage_row", "kind")

    def __init__(self, storage_row: Tensor, kind: Articulation):
        self.storage_row, self.kind = storage_row, kind

    @property
    def joint_q(self) -> Tensor:
        """The joint coordinates ``[..., coord_count]`` (quaternions x, y, z, w)."""
        return self.storage_row[..., :self.kind.coord_count]

    @property
    def shape(self) -> torch.Size:
        return self.storage_row.shape[:-1]

    def link(self, index) -> SE3:
        """World poses of links ``index`` (an int, or an int tensor broadcasting with the batch)
        as an :class:`SE3`."""
        kind = self.kind
        L = kind.link_count
        row = self.storage_row
        poses = row[..., kind.link_offset:kind.link_offset + 12 * L].reshape(
            row.shape[:-1] + (L, 3, 4))
        if isinstance(index, int):
            if not 0 <= index < L:
                raise IndexError(f"ArticulationValue.link: link {index} out of range (the robot "
                                 f"has {L}).")
            pose = poses[..., index, :, :]
        else:
            index = torch.as_tensor(index, device=row.device).long()
            index = index.expand(row.shape[:-1])
            pose = torch.gather(poses, -3, index[..., None, None, None].expand(
                index.shape + (1, 3, 4)))[..., 0, :, :]
        bottom = torch.zeros_like(pose[..., :1, :])
        bottom[..., 0, 3] = 1
        return SE3(torch.cat([pose, bottom], -2))

    def joint(self, j: int):
        """The coordinates of joint ``j``: a tensor for scalar joints (``[..., n]``), an
        :class:`SO3` for a BALL joint, an :class:`SE3` for a FREE joint."""
        from ._groups import SO3, _quaternion_matrix, _homogeneous
        q0, kind = self.kind._joint_of[j]
        q = self.joint_q
        if kind == "scalar":
            qs = self.kind.joint_q_start
            return q[..., qs[j]:qs[j + 1]]
        if kind == "ball":
            return SO3(_quaternion_matrix(q[..., q0:q0 + 4]))
        return SE3(_homogeneous(_quaternion_matrix(q[..., q0 + 3:q0 + 7]), q[..., q0:q0 + 3]))

    def __repr__(self) -> str:
        return f"ArticulationValue(shape={tuple(self.shape)})"


pytree.register_pytree_node(
    ArticulationValue, lambda v: ([v.storage_row], v.kind),
    lambda leaves, kind: ArticulationValue(leaves[0], kind),
    serialized_type_name="pycunls.torch.ArticulationValue")
