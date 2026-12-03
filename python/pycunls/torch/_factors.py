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

"""Factors written in PyTorch (:class:`Factor`), built-in factors (:class:`Builtin` and the
common ones by name: :class:`SE3Prior`, :class:`SE3Between`, :class:`VectorPrior`,
:class:`VectorBetween`), and what the rest of the front end reads about a factor
(:class:`FactorSpec`)."""

from __future__ import annotations

import dataclasses
import inspect
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .. import _pycunls_core as _core
from ._lie import mm, se3_hat, se3_inverse, se3_log, so3_log
from ._states import StateType


class Data:
    """Annotates a :class:`Factor`'s data argument with the shape of one factor's item, so
    its values broadcast like tensors in ``Problem.add_factor`` (a number fills it)::

        def residual(self, x: pt.Vector(3), target: pt.Data(3), scale: pt.Data()):

    Without it a data value is given per factor (``[n, *item]``, batched ``[B, n, *item]``)."""

    def __init__(self, *shape: int):
        self.shape = tuple(int(d) for d in shape)

    def __repr__(self) -> str:
        return f"pt.Data{self.shape}"


class Factor(torch.nn.Module):
    """A factor written in PyTorch: an ``nn.Module`` whose ``residual`` maps a batch of items to
    residuals. Its parameters train through the solve.

    The signature declares the factor. Parameters annotated with a state type (:data:`SE3`,
    :func:`Vector`, ...) are the states one factor reads, in slot order; the others are the
    factor's data (``Problem.add_factor`` keywords, optionally annotated with :class:`Data`).
    Every argument comes batched: ``[n, *shape]``. The residual returns ``[n, m]``::

        class Spring(pt.Factor):
            def residual(self, a: pt.Vector(3), b: pt.Vector(3), rest_length: pt.Data()):
                d = b - a
                return d - rest_length[:, None] * d / d.norm(dim=-1, keepdim=True)

    Jacobians are taken by ``torch.func`` through each state's ``x ⊞ δ``; ``jacobian`` picks
    the mode (``"auto"``: reverse mode when the residual has fewer rows than tangent columns).
    Write per-item matrix products with :func:`mm` / :func:`mv`, not ``@``.

    **Hybrid factors.** With ``base`` (a :class:`Builtin`), the factor's residual is the built-in
    batch's (evaluated by its C++ kernel) plus this module's ``residual`` added to the rows
    ``rows`` (a slice). The correction's state parameters are named after ``base.slots`` and read
    only those slots; only the correction is differentiated by PyTorch::

        class LearnedDrag(pt.Factor):
            base = pt.Builtin(pycunls.QuadrotorFactorBatch, slots=("T0", "v0", "w0", "f", "T1",
                              "v1", "w1"), data=("dt",), parameters=quad)
            rows = slice(6, 9)                      # the velocity rows

            def residual(self, v0, w0, f, dt):      # reads v0, w0, f
                return -dt[:, None] * self.net(torch.cat([v0, w0, f], -1))
    """

    jacobian: str = "auto"
    base: Optional["Builtin"] = None
    rows: Optional[slice] = None

    def residual(self, *args) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError(f"{type(self).__name__}: implement residual().")

    def data_names(self) -> Tuple[str, ...]:
        """The names of the factor's data (``Problem.add_factor`` keywords): the residual's
        arguments that are not states; for a hybrid, the base's data first."""
        params = list(inspect.signature(self.residual).parameters.values())
        if self.base is not None:
            own = [p.name for p in params if p.name not in self.base.slots]
            return tuple(self.base.data) + tuple(n for n in own if n not in self.base.data)
        hints = _annotations(self.residual)
        return tuple(p.name for p in params if not isinstance(hints.get(p.name), StateType))

    def item_shapes(self, slots: Sequence[StateType]) -> Dict[str, Tuple[int, ...]]:
        """The item shapes its :class:`Data` annotations declare."""
        hints = _annotations(self.residual)
        return {name: hint.shape for name, hint in hints.items() if isinstance(hint, Data)}

    def forward(self, *args) -> torch.Tensor:
        """Same as :meth:`residual` (so ``torch.func.functional_call`` can call it)."""
        return self.residual(*args)


class Builtin:
    """A built-in (C++, analytic Jacobians) factor: pass it to ``Problem.add_factor``, or use it
    as the ``base`` of a hybrid :class:`Factor`. The common ones have their own names
    (:class:`SE3Prior`, :class:`VectorBetween`, ...)::

        quad = pt.Builtin(pycunls.QuadrotorFactorBatch, slots=("T0", "v0", "w0", "f", "T1",
                          "v1", "w1"), data=("dt",), parameters=params)
        p.add_factor(quad, pose[:-1], vel[:-1], rate[:-1], thrust, pose[1:], vel[1:], rate[1:],
                     dt=0.05)

    Args:
        cls: The ``pycunls`` factor batch class.
        slots: A name for each of its state slots (a hybrid's correction reads them by name).
        data: Names for the data arrays its constructor takes, in order.
        **kwargs: Other constructor arguments (e.g. ``parameters``). Two built-ins are the same
            factor (one factor set in a batch, one setup) when their class, names and these
            objects are: create a built-in with such arguments once, not per forward pass.
    """

    #: Data arrays of integers (indices, e.g. a link per factor): int32, never differentiated.
    int_data: Tuple[str, ...] = ()

    def __init__(self, cls, slots: Sequence[str], data: Sequence[str] = (), **kwargs):
        self.cls, self.slots, self.data, self.kwargs = cls, tuple(slots), tuple(data), kwargs

    def data_names(self) -> Tuple[str, ...]:
        return self.data

    def defaults(self, slots: Sequence[StateType]) -> Dict[str, Any]:
        """Values of the data that may be left out of ``Problem.add_factor``."""
        return {}

    def reference(self) -> Optional[Callable[..., torch.Tensor]]:
        """The residual in PyTorch, (reference states..., data...) -> [n, m], the same function
        as the C++ kernel (tests check it): the data's gradients come from it. None: the data
        has no gradient (weights still do)."""
        return REFERENCE_RESIDUALS.get(self.cls.__name__)

    def reference_kinds(self, slots: Sequence[StateType]) -> List[StateType]:
        """The state types the reference residual reads (default: the slots')."""
        return list(slots)

    def reference_states(self, slot_storage: List[torch.Tensor], slot_kinds: List[StateType],
                         slot_lambdas: List[torch.Tensor], data: List[torch.Tensor]):
        """(states, tangents along λ) the reference residual reads, per factor, from the slots'
        state storage rows and adjoints (default: the states' values and λ)."""
        return [k.values(x) for k, x in zip(slot_kinds, slot_storage)], slot_lambdas

    def construct(self, data: List[torch.Tensor], capacity: int):
        """The cuNLS factor batch over the data buffers."""
        return self.cls(*data, capacity=capacity, **self.kwargs)

    def item_shapes(self, slots: Sequence[StateType]) -> Dict[str, Tuple[int, ...]]:
        """The shape of one factor's item of each data array, where known (its values then
        broadcast like tensors, e.g. a number to a whole vector)."""
        return {}

    def key(self) -> tuple:
        """Equal for equal built-ins (class, names, the identity of the other arguments)."""
        return (self.cls, self.slots, self.data,
                tuple(sorted((k, id(v)) for k, v in self.kwargs.items())))

    def __repr__(self) -> str:
        return f"pt.Builtin({self.cls.__name__}, slots={self.slots}, data={self.data})"


class SE3Prior(Builtin):
    """Pulls an SE(3) pose to ``target`` (``[4, 4]``): r = Log(target⁻¹ pose), [ω, v]."""

    def __init__(self):
        super().__init__(_core.SE3PriorFactorBatch, slots=("pose",), data=("target",))

    def item_shapes(self, slots):
        return {"target": (4, 4)}


class SE3Between(Builtin):
    """Relates SE(3) poses a and b by ``delta`` (``[4, 4]``, the inverse relative pose
    b⁻¹ a): r = Log(delta a⁻¹ b)."""

    def __init__(self):
        super().__init__(_core.SE3BetweenFactorBatch, slots=("a", "b"), data=("delta",))

    def item_shapes(self, slots):
        return {"delta": (4, 4)}


class VectorPrior(Builtin):
    """Pulls a vector state to ``target``: r = x - target."""

    def __init__(self):
        super().__init__(_core.PriorVectorFactorBatch, slots=("x",), data=("target",))

    def item_shapes(self, slots):
        return {"target": slots[0].shape}


class SO3Prior(Builtin):
    """Pulls an SO(3) rotation to ``target`` (``[3, 3]``): r = Log(targetᵀ R)."""

    def __init__(self):
        super().__init__(_core.SO3PriorFactorBatch, slots=("rotation",), data=("target",))

    def item_shapes(self, slots):
        return {"target": (3, 3)}


class SO3Between(Builtin):
    """Relates SO(3) rotations a and b by ``delta`` (``[3, 3]``): r = Log(aᵀ b delta)."""

    def __init__(self):
        super().__init__(_core.SO3BetweenFactorBatch, slots=("a", "b"), data=("delta",))

    def item_shapes(self, slots):
        return {"delta": (3, 3)}


class PointToPoint(Builtin):
    """Aligns a pose's ``source`` point (body frame, ``[3]``) with ``target`` (world, ``[3]``):
    r = target - (R source + t)."""

    def __init__(self):
        super().__init__(_core.PointToPointFactorBatch, slots=("pose",),
                         data=("target", "source"))

    def item_shapes(self, slots):
        return {"target": (3,), "source": (3,)}


class PointToPlane(Builtin):
    """Point-to-plane distance: r = normal · (target - (R source + t)), the normal (``[3]``) in
    the world frame."""

    def __init__(self):
        super().__init__(_core.PointToPlaneFactorBatch, slots=("pose",),
                         data=("target", "source", "normal"))

    def item_shapes(self, slots):
        return {"target": (3,), "source": (3,), "normal": (3,)}


class Reprojection(Builtin):
    """A world point seen by a camera pose (world_from_camera) at ``observation`` (normalized
    image coordinates, ``[2]``): P_c = R^T (point - t), r = P_c.xy / P_c.z - observation (zero for
    P_c.z < 1e-3). Slots: pose, point (a Vector(3) state)."""

    def __init__(self):
        super().__init__(_core.ReprojectionFactorBatch, slots=("pose", "point"),
                         data=("observation",))

    def item_shapes(self, slots):
        return {"observation": (2,)}


class PnP(Builtin):
    """Reprojection of a known world ``point`` (``[3]``, data): the pose's only state."""

    def __init__(self):
        super().__init__(_core.PnPFactorBatch, slots=("pose",), data=("observation", "point"))

    def item_shapes(self, slots):
        return {"observation": (2,), "point": (3,)}


class _LinkFrame(StateType):
    """A link's world pose ``[4, 4]`` perturbed by a world twist (ω, v) at the world origin:
    X ⊞ ξ = Exp(ξ) X (what a step of the joints does to a link, through the motion columns)."""
    name, shape, tangent = "LinkFrame", (4, 4), 6

    def plus(self, x, d):
        return x + mm(se3_hat(d), x)


LINK_FRAME = _LinkFrame()


def quaternion_matrix(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of quaternions (x, y, z, w), batched (normalized first)."""
    x, y, z, w = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                       -1).reshape(q.shape[:-1] + (3, 3))


class _LinkTarget(Builtin):
    """A kinematic target on a link of an :class:`Articulation` (one slot). Its reference
    residual reads the link's world pose from the state's cache and its world twist along λ
    from the motion columns of the DOFs that move it: no forward kinematics in PyTorch."""
    int_data = ("link",)

    def __init__(self, cls, topology, data):
        super().__init__(cls, slots=("articulation",), data=data, topology=topology)
        self.topology = topology

    def reference_kinds(self, slots):
        return [LINK_FRAME]

    def construct(self, data, capacity):
        return self.cls(self.topology, *data, capacity=capacity)

    def reference_states(self, slot_storage, slot_kinds, slot_lambdas, data):
        kind = slot_kinds[0]
        storage, lam, link = slot_storage[0], slot_lambdas[0], data[0].long()
        C, L, T = self.topology.coord_count, self.topology.link_count, self.topology.dof_count
        rows = (C + 12 * link)[:, None] + torch.arange(12, device=link.device)
        X = torch.gather(storage, 1, rows).reshape(-1, 3, 4)
        bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=X.device).expand(X.shape[0], 1, 4)
        X = torch.cat([X, bottom], 1)
        columns = storage[:, C + 12 * L:C + 12 * L + 6 * T].reshape(-1, T, 6)
        moves = kind.ancestors(link.device)[link]                       # [n, T]
        twist = (columns * (lam * moves)[:, :, None]).sum(1)           # world (ω, v) along λ
        return [X], [twist]


class LinkPosition(_LinkTarget):
    """r = row_weight ⊙ (X_link point - target): the world position of ``point`` (link frame,
    default its origin) on ``link`` should be ``target`` ([3], world)."""

    def __init__(self, topology):
        super().__init__(_core.LinkPositionFactorBatch, topology,
                         ("link", "point", "target", "row_weight"))

    def item_shapes(self, slots):
        return {"link": (), "point": (3,), "target": (3,), "row_weight": (3,)}

    def defaults(self, slots):
        return {"point": 0.0, "row_weight": 1.0}

    def reference(self):
        return lambda X, link, point, target, w: w * (_transform(X, point) - target)


class LinkOrientation(_LinkTarget):
    """r = row_weight ⊙ Log(R_link R_offset targetᵀ) (world rotation vector): the frame
    ``offset`` (quaternion x, y, z, w in the link frame, default identity) on ``link`` should
    have the world orientation ``target`` (quaternion)."""

    def __init__(self, topology):
        super().__init__(_core.LinkOrientationFactorBatch, topology,
                         ("link", "offset", "target", "row_weight"))

    def item_shapes(self, slots):
        return {"link": (), "offset": (4,), "target": (4,), "row_weight": (3,)}

    def defaults(self, slots):
        return {"offset": torch.tensor([0.0, 0.0, 0.0, 1.0]), "row_weight": 1.0}

    def reference(self):
        def residual(X, link, offset, target, w):
            R = mm(X[:, :3, :3], quaternion_matrix(offset))
            return w * so3_log(mm(R, quaternion_matrix(target).transpose(-1, -2)))
        return residual


class LinkPose(_LinkTarget):
    """r = row_weight ⊙ [X_link p_offset - p_target; Log(R_link R_offset R_targetᵀ)]: the frame
    ``offset`` (position, quaternion: 7 floats in the link frame) on ``link`` should have the
    world pose ``target`` (7 floats)."""

    def __init__(self, topology):
        super().__init__(_core.LinkPoseFactorBatch, topology,
                         ("link", "offset", "target", "row_weight"))

    def item_shapes(self, slots):
        return {"link": (), "offset": (7,), "target": (7,), "row_weight": (6,)}

    def defaults(self, slots):
        return {"offset": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), "row_weight": 1.0}

    def reference(self):
        def residual(X, link, offset, target, w):
            position = _transform(X, offset[:, :3]) - target[:, :3]
            R = mm(X[:, :3, :3], quaternion_matrix(offset[:, 3:]))
            rotation = so3_log(mm(R, quaternion_matrix(target[:, 3:]).transpose(-1, -2)))
            return w * torch.cat([position, rotation], -1)
        return residual


class Posture(Builtin):
    """r = row_weight ⊙ (q ⊟ target): the coordinates should stay near ``target`` (joint_q
    layout); per DOF: scalar q - q*, BALL and FREE rotations Log(R R*ᵀ), FREE positions
    p - p* (``row_weight`` one per DOF)."""

    def __init__(self, topology):
        super().__init__(_core.PostureFactorBatch, slots=("articulation",),
                         data=("target", "row_weight"), topology=topology)
        self.topology = topology

    def item_shapes(self, slots):
        return {"target": (self.topology.coord_count,),
                "row_weight": (self.topology.dof_count,)}

    def defaults(self, slots):
        return {"row_weight": 1.0}

    def construct(self, data, capacity):
        return self.cls(self.topology, *data, capacity=capacity)

    def reference(self):
        types, qs = self.topology.joint_types, self.topology.joint_q_start
        joints = sorted((qs[j], t, qs[j + 1] - qs[j]) for j, t in enumerate(types)
                        if qs[j + 1] > qs[j])

        def residual(q, target, w):
            rows = []
            for q0, t, n in joints:
                if t == 4:                       # FREE: position, then the rotation
                    rows.append(q[:, q0:q0 + 3] - target[:, q0:q0 + 3])
                    q0 = q0 + 3
                if t in (2, 4):
                    R = quaternion_matrix(q[:, q0:q0 + 4])
                    rows.append(so3_log(mm(R, quaternion_matrix(target[:, q0:q0 + 4])
                                           .transpose(-1, -2))))
                else:
                    rows.append(q[:, q0:q0 + n] - target[:, q0:q0 + n])
            return w * torch.cat(rows, -1)
        return residual


class VectorBetween(Builtin):
    """Relates vector states a and b by ``delta``: r = a - b - delta."""

    def __init__(self):
        super().__init__(_core.VectorBetweenFactorBatch, slots=("a", "b"), data=("delta",))

    def item_shapes(self, slots):
        return {"delta": slots[0].shape}


@dataclasses.dataclass
class FactorSpec:
    """What the front end needs to know about one factor batch: its slots, which slots and data
    arrays its PyTorch residual reads, which rows it writes, and its AD mode."""
    slots: List[StateType]          # the state type of every slot
    reads: List[int]                # slots the PyTorch residual reads (all, without a base)
    data: List[int]                 # data arrays the PyTorch residual reads, in its order
    rows: Tuple[int, int]           # rows [r0, r1) the PyTorch residual writes
    residual_size: int
    mode: str                       # "forward" or "reverse"

    @property
    def read_columns(self) -> List[int]:
        """Jacobian columns of the read slots."""
        offsets = [0]
        for s in self.slots:
            offsets.append(offsets[-1] + s.tangent)
        return [c for k in self.reads for c in range(offsets[k], offsets[k + 1])]


def describe(factor: Factor, slot_types: Sequence[StateType], data_names: Sequence[str],
             data: Sequence[torch.Tensor], base_residual_size: Optional[int]) -> FactorSpec:
    """The :class:`FactorSpec` of ``factor`` connected to states of ``slot_types`` with the
    named data arrays (example values ``data``, used to infer the residual size)."""
    owner = type(factor).__name__
    params = list(inspect.signature(factor.residual).parameters.values())
    if factor.base is not None:
        names = list(factor.base.slots)
        reads, rest = [], []
        for p in params:
            (reads if p.name in names else rest).append(p)
        read_slots = [names.index(p.name) for p in reads]
        if read_slots != sorted(read_slots):
            raise TypeError(f"{owner}.residual: read the base's slots in their order "
                            f"{names} (got {[p.name for p in reads]}).")
    else:
        hints = _annotations(factor.residual)
        reads = [p for p in params if isinstance(hints.get(p.name), StateType)]
        rest = [p for p in params if not isinstance(hints.get(p.name), StateType)]
        read_slots = list(range(len(reads)))
        declared = [hints[p.name] for p in reads]
        if declared != list(slot_types):
            raise TypeError(f"{owner}: residual() reads {declared} but is connected to "
                            f"{list(slot_types)}. Fix: connect one state set per annotated "
                            "state parameter, in order.")
    data_read = [list(data_names).index(p.name) for p in rest]
    # The residual size: one evaluation on one item at identity states.
    device = data[0].device if data else next(
        (p.device for p in factor.parameters()), torch.device("cuda"))
    with torch.no_grad():
        args = ([slot_types[k].identity(1, device) for k in read_slots]
                + [data[i][:1] for i in data_read])
        out = factor.residual(*args)
    if out.dim() != 2 or out.shape[0] != 1:
        raise TypeError(f"{owner}.residual must return [n, m] (got shape {tuple(out.shape)} for "
                        "n = 1).")
    m = int(out.shape[1])
    if factor.base is not None:
        rows = factor.rows if factor.rows is not None else slice(0, base_residual_size)
        r0, r1, _ = rows.indices(base_residual_size)
        if r1 - r0 != m:
            raise TypeError(f"{owner}: the correction returns {m} rows but rows={rows} selects "
                            f"{r1 - r0} of the base's {base_residual_size}.")
        size = base_residual_size
    else:
        r0, r1, size = 0, m, m
    spec = FactorSpec(list(slot_types), read_slots, data_read, (r0, r1), size, "forward")
    mode = factor.jacobian
    if mode == "auto":
        mode = "reverse" if (r1 - r0) < len(spec.read_columns) else "forward"
    if mode not in ("forward", "reverse"):
        raise ValueError(f"{owner}.jacobian must be 'auto', 'forward' or 'reverse' (got "
                         f"{mode!r}).")
    spec.mode = mode
    return spec


def _annotations(fn: Callable) -> Dict[str, Any]:
    try:
        return inspect.get_annotations(fn, eval_str=True)
    except Exception:  # an annotation that does not evaluate: not a state type
        return {}


# Built-in factors whose data has gradients: their residual in PyTorch, (states..., data...) ->
# [n, m], the same function as the C++ kernel (tests check it). A data array's gradient is the
# VJP of this function with the residual cotangent (one table; built-ins need no code for it).
REFERENCE_RESIDUALS: Dict[str, Callable[..., torch.Tensor]] = {
    "PriorVectorFactorBatch": lambda x, z: x - z,
    "VectorBetweenFactorBatch": lambda a, b, d: a - b - d,
    "SE3PriorFactorBatch": lambda X, Z: se3_log(mm(se3_inverse(Z), X)),
    # Delta = B⁻¹ A (the inverse relative pose); residual Log(Delta A⁻¹ B).
    "SE3BetweenFactorBatch": lambda A, B, D: se3_log(mm(D, mm(se3_inverse(A), B))),
    "SO3PriorFactorBatch": lambda R, Z: so3_log(mm(Z.transpose(-1, -2), R)),
    "SO3BetweenFactorBatch": lambda A, B, D: so3_log(mm(mm(A.transpose(-1, -2), B), D)),
    "PointToPointFactorBatch": lambda T, p, q: p - _transform(T, q),
    "PointToPlaneFactorBatch": lambda T, p, q, n: (n * (p - _transform(T, q))).sum(-1, True),
    "ReprojectionFactorBatch": lambda T, P, z: _project(T, P) - z,
    "PnPFactorBatch": lambda T, z, P: _project(T, P) - z,
}


def _transform(T: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """R q + t per item."""
    return (T[:, :3, :3] * q[:, None, :]).sum(-1) + T[:, :3, 3]


def _project(T: torch.Tensor, P: torch.Tensor, z_threshold: float = 1e-3) -> torch.Tensor:
    """P_c = R^T (P - t) projected, xy / z; 0 where P_c.z < z_threshold (as the kernels)."""
    d = P - T[:, :3, 3]
    pc = (T[:, :3, :3] * d[:, :, None]).sum(-2)
    z = pc[:, 2:]
    valid = z >= z_threshold
    return torch.where(valid, pc[:, :2] / torch.where(valid, z, torch.ones_like(z)),
                       torch.zeros_like(pc[:, :2]))
