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

"""PyTorch front end: factors written in PyTorch, and a solve as a differentiable layer.

Prototype (feasibility study, docs/design/DIFFERENTIABLE_SOLVE_AND_MIXED_PRECISION.md).

A :class:`Factor` is an ``nn.Module`` with a batched ``residual``::

    class Spring(pt.Factor):
        residual_size = 3
        slots = (pt.Vector(3), pt.Vector(3))          # the states one factor reads

        def residual(self, a, b, rest_length):        # a, b: [n, 3]; rest_length: [n]
            d = b - a
            return d - rest_length[:, None] * d / d.norm(dim=-1, keepdim=True)

Jacobians come from ``torch.func`` (forward mode, through each slot's own ``x ⊞ δ``), so they
follow cuNLS's tangent conventions. A :class:`Problem` collects named states and factors, and a
:class:`SolveLayer` solves it as a ``torch.autograd.Function``::

    prob = pt.Problem()
    prob.add_states("p", pt.Vector(3), count=n, constant=[0])
    prob.add_factor(Spring(), connect=[("p", i), ("p", j)], data={"rest": rest})
    layer = pt.SolveLayer(prob, method="lm")
    out = layer(p=p0, rest=rest)                       # keywords: state and data names
    out["p"].sum().backward()                          # gradients into rest, p0 (constant rows)

The solution is differentiable with respect to every tensor passed in (factor data, values of
constant states) and the parameters of the problem's PyTorch factors; the initial guess of free
states gets a zero gradient (the solution does not depend on it locally).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import warp as wp

from . import _pycunls_core as _core
from ._arrays import borrow_stream

__all__ = [
    "mm", "mv", "StateType", "Builtin", "SE3", "SO3", "Vector", "Factor", "Problem", "SolveLayer",
    "so3_hat", "so3_exp", "so3_log", "se3_exp", "se3_log", "se3_inverse",
]

# ---------------------------------------------------------------------------------------------
# Lie groups in PyTorch, with cuNLS's conventions (row-major 4 x 4 SE(3), tangent [ω, v],
# right perturbation x Exp(δ)). Safe for forward- and reverse-mode AD at the identity.
# ---------------------------------------------------------------------------------------------

# Squared angle below which the series forms are used. In float32 the closed forms cancel
# catastrophically for small angles ((1 - A / 2B) / θ², (θ - sin θ) / θ³), so the switch must be
# far from 0: at θ² = 1e-3 the two-term series are accurate to ~1e-8.
_SMALL = 1e-3


def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched product of small matrices ([..., i, k] @ [..., k, j]) as an element-wise
    multiply-and-sum. Use it instead of ``@`` for 3 x 3 / 4 x 4 per-item matrices: ``@`` runs a
    batched cuBLAS GEMM per product (slow for tiny matrices, and it stops torch.compile from
    fusing), this fuses with the surrounding element-wise code."""
    return (a[..., :, :, None] * b[..., None, :, :]).sum(-2)


def mv(a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Batched small matrix-vector product [..., i, k] x [..., k] (see :func:`mm`)."""
    return (a * v[..., None, :]).sum(-1)


def so3_hat(w: torch.Tensor) -> torch.Tensor:
    """[..., 3] -> [..., 3, 3] skew matrix."""
    z = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1),
                        torch.stack([w[..., 2], z, -w[..., 0]], -1),
                        torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def _so3_coefficients(theta2: torch.Tensor):
    """A = sin θ / θ, B = (1 - cos θ) / θ², C = (θ - sin θ) / θ³, AD-safe at θ = 0."""
    small = theta2 < _SMALL
    t2 = torch.where(small, torch.ones_like(theta2), theta2)
    t = torch.sqrt(t2)
    a = torch.where(small, 1 - theta2 / 6, torch.sin(t) / t)
    b = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(t)) / t2)
    c = torch.where(small, 1.0 / 6 - theta2 / 120, (t - torch.sin(t)) / (t2 * t))
    return a, b, c


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """[..., 3] -> [..., 3, 3] rotation (Rodrigues)."""
    a, b, _ = _so3_coefficients((w * w).sum(-1))
    W = so3_hat(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(W.shape)
    return eye + a[..., None, None] * W + b[..., None, None] * mm(W, W)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """[..., 3, 3] -> [..., 3]. Not valid near θ = π."""
    s = 0.5 * torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                           R[..., 1, 0] - R[..., 0, 1]], -1)   # sin θ · axis
    c = 0.5 * (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1)  # cos θ
    ns = (s * s).sum(-1)
    small = ns < _SMALL
    ns_safe = torch.where(small, torch.ones_like(ns), ns)
    sin_t = torch.sqrt(ns_safe)
    theta = torch.atan2(sin_t, c)
    scale = torch.where(small, 1 + ns / 6, theta / sin_t)
    return scale[..., None] * s


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """[..., 6] ([ω, v]) -> [..., 4, 4]."""
    w, v = xi[..., :3], xi[..., 3:]
    a, b, c = _so3_coefficients((w * w).sum(-1))
    W = so3_hat(w)
    W2 = mm(W, W)
    eye = torch.eye(3, dtype=xi.dtype, device=xi.device).expand(W.shape)
    R = eye + a[..., None, None] * W + b[..., None, None] * W2
    V = eye + b[..., None, None] * W + c[..., None, None] * W2
    t = mv(V, v)
    return _se3(R, t)


def se3_log(T: torch.Tensor) -> torch.Tensor:
    """[..., 4, 4] -> [..., 6] ([ω, v])."""
    w = so3_log(T[..., :3, :3])
    theta2 = (w * w).sum(-1)
    a, b, _ = _so3_coefficients(theta2)
    small = theta2 < _SMALL
    t2 = torch.where(small, torch.ones_like(theta2), theta2)
    # V⁻¹ = I - W/2 + (1 - A / (2B)) / θ² W²
    d = torch.where(small, 1.0 / 12 + theta2 / 720, (1 - a / (2 * b)) / t2)
    W = so3_hat(w)
    eye = torch.eye(3, dtype=T.dtype, device=T.device).expand(W.shape)
    v_inv = eye - 0.5 * W + d[..., None, None] * mm(W, W)
    v = mv(v_inv, T[..., :3, 3])
    return torch.cat([w, v], -1)


def se3_inverse(T: torch.Tensor) -> torch.Tensor:
    """[..., 4, 4] -> [..., 4, 4]."""
    Rt = T[..., :3, :3].transpose(-1, -2)
    return _se3(Rt, -mv(Rt, T[..., :3, 3]))


def _se3(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    top = torch.cat([R, t[..., None]], -1)
    bottom = torch.zeros(top.shape[:-2] + (1, 4), dtype=R.dtype, device=R.device)
    bottom[..., 0, 3] = 1
    return torch.cat([top, bottom], -2)


# ---------------------------------------------------------------------------------------------
# State types
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class StateType:
    """A built-in state batch type as PyTorch sees it: its ambient shape per state, tangent size,
    the first-order ``x ⊞ δ`` used for Jacobians, the projection of ambient cotangents onto the
    tangent space and the lift of tangent gradients back."""
    name: str
    shape: Tuple[int, ...]
    tangent: int

    @property
    def ambient(self) -> int:
        return int(np.prod(self.shape))

    def make_batch(self, buffer: torch.Tensor, count: int, const_ids: Optional[torch.Tensor]):
        if self.name == "SE3":
            cls, extra = _core.SE3StateBatch, {}
        elif self.name == "SO3":
            cls, extra = _core.SO3StateBatch, {}
        else:
            cls, extra = _core.VectorStateBatch, {"dim": self.tangent}
        if const_ids is not None and const_ids.numel():
            batch = cls(buffer, count, const_ids, const_ids.numel(), **extra)
            batch.set_num_active_states(count, const_ids.numel())
        else:
            batch = cls(buffer, count, **extra)
            batch.set_num_active_states(count)
        return batch

    def plus_first_order(self, x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """x ⊞ δ to first order in δ (exact derivative at δ = 0)."""
        if self.name == "SE3":
            hat = torch.zeros(x.shape, dtype=x.dtype, device=x.device)
            hat = hat + _se3_hat(d)
            return x + mm(x, hat)
        if self.name == "SO3":
            return x + mm(x, so3_hat(d))
        return x + d

    def to_tangent(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Ambient cotangent g [n, *shape] -> tangent cotangent Pᵀ g [n, T]."""
        if self.name == "SE3":
            M = x.transpose(-1, -2) @ g                       # gᵀ-contracted with x G_c
            w = torch.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0],
                             M[..., 1, 0] - M[..., 0, 1]], -1)
            v = M[..., :3, 3]
            return torch.cat([w, v], -1)
        if self.name == "SO3":
            M = x.transpose(-1, -2) @ g
            return torch.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0],
                                M[..., 1, 0] - M[..., 0, 1]], -1)
        return g.reshape(g.shape[0], -1)

    def to_ambient(self, x: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Tangent gradient [n, T] -> minimal-norm ambient gradient P (PᵀP)⁻¹ gt."""
        if self.name == "SE3":
            scaled = torch.cat([0.5 * gt[..., :3], gt[..., 3:]], -1)
            return x @ _se3_hat(scaled)
        if self.name == "SO3":
            return x @ so3_hat(0.5 * gt)
        return gt.reshape((gt.shape[0],) + self.shape)


def _se3_hat(d: torch.Tensor) -> torch.Tensor:
    top = torch.cat([so3_hat(d[..., :3]), d[..., 3:, None]], -1)
    return torch.cat([top, torch.zeros(top.shape[:-2] + (1, 4), dtype=d.dtype,
                                       device=d.device)], -2)


SE3 = StateType("SE3", (4, 4), 6)
SO3 = StateType("SO3", (3, 3), 3)


def Vector(dim: int) -> StateType:
    """A vector state of ``dim`` components (``VectorStateBatch``)."""
    return StateType("Vector", (dim,), dim)


# ---------------------------------------------------------------------------------------------
# Factors
# ---------------------------------------------------------------------------------------------

class Factor(torch.nn.Module):
    """A factor written in PyTorch. Subclasses set ``residual_size`` and ``slots`` (a tuple of
    :class:`StateType`, the states one factor reads) and implement ``residual(*states, *data)``:
    each state ``[n, *shape]``, each data tensor ``[n, ...]`` (the factor's rows), returning
    ``[n, residual_size]``. ``jacobian`` picks the AD mode: ``"auto"`` (default: reverse mode
    when ``residual_size`` < the tangent columns, else forward), ``"forward"`` or ``"reverse"``.
    Write small per-item matrix products with :func:`mm` / :func:`mv`, not ``@``."""

    residual_size: int = 0
    slots: Tuple[StateType, ...] = ()
    jacobian: str = "auto"
    #: Optional analytic part (:class:`Builtin`): the factor's residual is then the built-in
    #: factor's plus this module's ``residual`` (the *correction*) on ``rows`` (start, stop),
    #: which reads only the slots ``reads`` (indices into ``slots``). The built-in batch is
    #: evaluated by its C++ kernel; only the correction's Jacobian is taken by AD.
    base: Optional["Builtin"] = None
    rows: Optional[Tuple[int, int]] = None
    reads: Optional[Tuple[int, ...]] = None

    def residual(self, *args):  # pragma: no cover - abstract
        raise NotImplementedError

    def forward(self, *args):
        """Same as :meth:`residual` (so ``torch.func.functional_call`` can call it)."""
        return self.residual(*args)


@dataclasses.dataclass
class Builtin:
    """A built-in factor batch class as the analytic part of a :class:`Factor`: constructed as
    ``cls(*[data named in data], capacity=n, **kwargs)`` from the factor's data buffers."""
    cls: Any
    data: Tuple[str, ...] = ()
    kwargs: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def __init__(self, cls, data: Sequence[str] = (), **kwargs):
        self.cls, self.data, self.kwargs = cls, tuple(data), kwargs


class _TorchFactorBatch(_core.CustomFactorBatch):
    """cuNLS's view of a :class:`Factor`: evaluates it on cuNLS's buffers and stream."""

    def __init__(self, factor: Factor, data: List[torch.Tensor], capacity: int,
                 compile: bool = False, record: bool = False, base: Any = None,
                 data_names: Sequence[str] = ()):
        sizes = [s.tangent for s in factor.slots]
        super().__init__(factor.residual_size, sizes, capacity)
        self.factor, self.data = factor, data
        self.m = factor.residual_size
        self.columns = int(sum(sizes))
        self.base = base
        # The correction: rows [r0, r1) from the slots `reads`; the whole factor without a base.
        nslots = len(factor.slots)
        self.reads = tuple(factor.reads) if factor.reads is not None else tuple(range(nslots))
        self.r0, self.r1 = factor.rows if factor.rows is not None else (0, self.m)
        offsets = np.cumsum([0] + sizes)
        self.read_columns = torch.as_tensor(
            np.concatenate([np.arange(offsets[k], offsets[k + 1]) for k in self.reads]),
            dtype=torch.long, device=data[0].device if data else "cuda")
        # The correction reads every data array of the factor.
        self.corr_data = list(range(len(data)))
        self.device = data[0].device if data else torch.device("cuda")
        self._wp_device = wp.get_cuda_device()
        self._cache: Dict[Tuple, Any] = {}
        self._basis: Dict[int, List[torch.Tensor]] = {}
        self.record = "cpp" if record is True else record
        self._graphs: Dict[Tuple, Any] = {}
        self.stats = {"evaluate": 0, "replay": 0, "record": 0}
        mode = getattr(factor, "jacobian", "auto")
        if mode == "auto":
            mode = "reverse" if (self.r1 - self.r0) < len(self.read_columns) else "forward"
        if mode not in ("forward", "reverse"):
            raise ValueError(f"{type(factor).__name__}.jacobian must be 'auto', 'forward' or "
                             f"'reverse' (got {mode!r})")
        self.mode = mode
        lin, res = self._linearize, self._residual
        if compile:
            lin = torch.compile(lin, dynamic=False, fullgraph=False)
            res = torch.compile(res, dynamic=False, fullgraph=False)
        self._lin, self._res = lin, res

    # -- the math ------------------------------------------------------------------------------

    def _residual(self, xs, data):
        return self.factor.residual(*xs, *data)

    def _linearize(self, xs, data, basis):
        slots = [self.factor.slots[k] for k in self.reads]

        def f(*deltas):
            ys = [s.plus_first_order(x, d) for s, x, d in zip(slots, xs, deltas)]
            return self.factor.residual(*ys, *data)

        zeros = [torch.zeros(x.shape[0], s.tangent, dtype=x.dtype, device=x.device)
                 for s, x in zip(slots, xs)]
        if self.mode == "reverse":
            # One vector-Jacobian product per residual row (items are independent).
            r, vjp = torch.func.vjp(f, *zeros)
            m = r.shape[1]
            rows = torch.eye(m, dtype=r.dtype, device=r.device)[:, None, :].expand(
                m, r.shape[0], m)
            per_slot = torch.func.vmap(vjp)(rows)                   # each [m, n, T_k]
            return r, torch.cat(per_slot, -1).permute(1, 0, 2)
        r = f(*zeros)

        def column(*tangents):
            return torch.func.jvp(f, tuple(zeros), tangents)[1]

        jt = torch.func.vmap(column)(*basis)          # [J, n, m]
        return r, jt.permute(1, 2, 0)

    def basis(self, n: int) -> List[torch.Tensor]:
        """Per read slot [J, n, T]: column c's tangent (unit in its slot, zero elsewhere)."""
        b = self._basis.get(n)
        if b is None:
            b, col = [], 0
            J = len(self.read_columns)
            for s in [self.factor.slots[k] for k in self.reads]:
                e = torch.zeros(J, n, s.tangent, device=self.device)
                for c in range(s.tangent):
                    e[col + c, :, c] = 1
                col += s.tangent
                b.append(e)
            self._basis[n] = b
        return b

    # -- cuNLS's callback -------------------------------------------------------------------------

    def _views(self, res_ptr, jac_ptr, sp_ptr, ids_ptr, n):
        key = (res_ptr, jac_ptr, sp_ptr, ids_ptr, n)
        v = self._cache.get(key)
        if v is None:
            dev = self._wp_device
            res = wp.to_torch(wp.array(ptr=res_ptr, dtype=wp.float32, shape=(n, self.m),
                                       device=dev, copy=False))
            jac = (wp.to_torch(wp.array(ptr=jac_ptr, dtype=wp.float32,
                                        shape=(n, self.m, self.columns), device=dev, copy=False))
                   if jac_ptr else None)
            ptrs = wp.array(ptr=sp_ptr, dtype=wp.uint64, shape=(n, len(self.factor.slots)),
                            device=dev, copy=False)
            ids_src = ("ptr", ids_ptr) if ids_ptr else None
            states = [torch.empty((n,) + s.shape, device=self.device) for s in self.factor.slots]
            v = (res, jac, ptrs, ids_src, states)
            self._cache[key] = v
        return key, v

    def evaluate(self, res_ptr, jac_ptr, sp_ptr, stream_handle, ids_ptr, num_ids):
        n = num_ids
        key, (res, jac, ptrs, ids_src, states) = self._views(res_ptr, jac_ptr, sp_ptr, ids_ptr, n)
        raw = (res_ptr, jac_ptr, sp_ptr)
        stream = torch.cuda.ExternalStream(stream_handle, device=self.device)
        with torch.cuda.stream(stream), torch.no_grad():
            if torch.cuda.is_current_stream_capturing():
                # A user's capture of the whole solve: evaluate in place (recorded into it).
                self._run(res, jac, ptrs, ids_ptr, states, n, stream_handle, raw)
                self.stats["evaluate"] += 1
                return True
            g = self._graphs.get(key) if self.record else None
            if g is not None:  # record="python": replay from Python
                g.replay()
                self.stats["replay"] += 1
                return True
            if self.record:
                # Warm up once outside the capture (lazy init, compilation), then record the
                # evaluation as a CUDA graph in PyTorch's private pool.
                self._run(res, jac, ptrs, ids_ptr, states, n, stream_handle, raw)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    self._run(res, jac, ptrs, ids_ptr, states, n, stream_handle, raw)
                self._graphs[key] = g
                self.stats["record"] += 1
                if self.record == "cpp":
                    # Later evaluations at this call site: C++ launches the graph, no Python.
                    self.register_graph(res_ptr, jac_ptr, sp_ptr, ids_ptr, n,
                                        g.raw_cuda_graph_exec())
                return True
            self._run(res, jac, ptrs, ids_ptr, states, n, stream_handle, raw)
            self.stats["evaluate"] += 1
        return True

    def _run(self, res, jac, ptrs, ids_ptr, states, n, stream_handle, raw=None):
        stream_now = torch.cuda.current_stream().cuda_stream
        if self.base is not None:
            # The analytic part, by its C++ kernel on this stream (recorded with the rest).
            res_ptr, jac_ptr, sp_ptr = raw
            self.base.evaluate_items(res_ptr, jac_ptr, sp_ptr, stream_now, ids_ptr, n)
        read_states = [states[k] for k in self.reads]
        _gather(ptrs, read_states, self.reads, self._wp_device, stream_now)
        if ids_ptr:
            ids = wp.to_torch(wp.array(ptr=ids_ptr, dtype=wp.int32, shape=(n,),
                                       device=self._wp_device, copy=False)).long()
        else:
            N = self.num_active_factors
            ids = torch.arange(n, device=self.device) % N
        data = [self.data[i].index_select(0, ids) for i in self.corr_data]
        r0, r1 = self.r0, self.r1
        if jac is None:
            r = self._res(read_states, data)
            if self.base is None:
                res.copy_(r)
            else:
                res[:, r0:r1] += r
            return
        r, J = self._lin(read_states, data, self.basis(n))
        if self.base is None:
            res.copy_(r)
            jac.copy_(J)
        else:
            res[:, r0:r1] += r
            jac[:, r0:r1, :].index_add_(2, self.read_columns, J)

    def residual_at(self, states: List[torch.Tensor], data: List[torch.Tensor]) -> torch.Tensor:
        """The (correction) residuals at the given per-factor states (all slots) and data (all
        arrays), autograd on: rows [r0, r1) of the factor's residual."""
        return self.factor.residual(*[states[k] for k in self.reads],
                                    *[data[i] for i in self.corr_data])


@wp.kernel
def _gather_kernel(ptrs: wp.array2d(dtype=wp.uint64), slot: int, out: wp.array2d(dtype=float)):
    t, i = wp.tid()
    a = wp.array(ptr=ptrs[t, slot], shape=(out.shape[1],), dtype=float)
    out[t, i] = a[i]


def _gather(ptrs: wp.array, states: List[torch.Tensor], slots: Sequence[int], device,
            stream_handle: int) -> None:
    stream = borrow_stream(stream_handle, device)
    for k, s in zip(slots, states):
        flat = s.view(s.shape[0], -1)
        wp.launch(_gather_kernel, dim=flat.shape, inputs=[ptrs, k], device=device,
                  outputs=[wp.from_torch(flat)], stream=stream)


# ---------------------------------------------------------------------------------------------
# Problem
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass
class _States:
    name: str
    kind: StateType
    count: int
    buffer: torch.Tensor            # [count, *shape], the batch's storage
    const_ids: Optional[torch.Tensor]
    batch: Any
    index: int


@dataclasses.dataclass
class _FactorEntry:
    kind: str                       # "torch" or "builtin"
    batch: Any
    factor: Optional[Factor]
    data_names: List[str]
    data: List[torch.Tensor]        # persistent buffers, one per data name
    table: torch.Tensor             # [n, slots] int32 state indices
    slot_states: List[str]
    data_gradient: Optional[Callable]  # built-ins: PyTorch residual for data gradients
    weight: float = 1.0             # residual scale (WeightedFactorBatch around the batch)


# Built-in factors whose data has gradients: their residual in PyTorch, (states..., data...) ->
# [n, m], the same function as the C++ kernel (tests check it). The backward pass takes the
# data's gradient as the VJP of this function with the residual cotangent r̄ (one table).
_BUILTIN_RESIDUALS = {
    "PriorVectorFactorBatch": lambda x, z: x - z,
    "VectorBetweenFactorBatch": lambda a, b, d: a - b - d,
    "SE3PriorFactorBatch": lambda X, Z: se3_log(mm(se3_inverse(Z), X)),
    # Delta = B⁻¹ A (the inverse relative pose), residual Log(Delta A⁻¹ B).
    "SE3BetweenFactorBatch": lambda A, B, D: se3_log(mm(D, mm(se3_inverse(A), B))),
}


class Problem:
    """Named states and factors, the structure a :class:`SolveLayer` solves.

    States and data are PyTorch tensors the problem owns (persistent buffers); a layer call
    copies its keyword tensors into them.
    """

    def __init__(self, device: Any = "cuda"):
        self.device = torch.device(device)
        self.problem = _core.Problem()
        self.states: Dict[str, _States] = {}
        self.factors: List[_FactorEntry] = []
        self.data: Dict[str, torch.Tensor] = {}
        self._partition = None
        self._keep: List[Any] = []

    def add_states(self, name: str, kind: StateType, count: int,
                   constant: Optional[Sequence[int]] = None,
                   initial: Optional[torch.Tensor] = None) -> None:
        """Adds ``count`` states of ``kind`` named ``name``; ``constant``: indices held fixed
        (their values are inputs with gradients)."""
        if name in self.states or name in self.data:
            raise ValueError(f"Problem.add_states: the name {name!r} is taken. Fix: choose "
                             "another name.")
        buf = torch.zeros((count,) + kind.shape, device=self.device)
        if kind.name in ("SE3", "SO3"):
            buf[:] = torch.eye(kind.shape[0], device=self.device)
        if initial is not None:
            buf.copy_(initial)
        const = (torch.as_tensor(np.asarray(constant, dtype=np.int32), device=self.device)
                 if constant is not None and len(constant) else None)
        batch = kind.make_batch(buf, count, const)
        self.problem.add_state_batch(batch)
        self.states[name] = _States(name, kind, count, buf, const, batch, len(self.states))

    def add_factor(self, factor, connect: Sequence[Tuple[str, Any]],
                   data: Optional[Dict[str, torch.Tensor]] = None, loss=None,
                   weight: float = 1.0, compile: bool = False, record: bool = False,
                   **kwargs) -> None:
        """Adds a factor batch: a :class:`Factor` instance or a built-in factor class.

        Args:
            factor: A :class:`Factor` or a ``pycunls`` factor batch class.
            connect: One ``(state name, indices[n])`` per slot.
            data: Named per-factor tensors ``[n, ...]`` (layer inputs by these names). For a
                built-in class, its measurement arrays in constructor order.
            weight: Scale of the factor's residuals (its cost is weighted by weight²).
            compile: PyTorch factors: ``torch.compile`` the residual and linearization.
            record: PyTorch factors: record each call site's evaluation as a CUDA graph once;
                ``"cpp"`` (or True): later evaluations launch it from C++, no Python;
                ``"python"``: replay it from Python (for comparison).
            **kwargs: Extra constructor arguments of a built-in class.
        """
        data = dict(data or {})
        names = list(data)
        for nm in names:
            if nm in self.states or nm in self.data:
                raise ValueError(f"Problem.add_factor: the name {nm!r} is taken. Fix: choose "
                                 "another name.")
        idx = [torch.as_tensor(np.asarray(i), dtype=torch.int32).reshape(-1) for _, i in connect]
        n = int(idx[0].numel())
        table = torch.stack(idx, 1).to(self.device).contiguous()
        bufs = []
        for nm in names:
            t = torch.as_tensor(data[nm], dtype=torch.float32, device=self.device)
            b = t.clone().contiguous()
            self.data[nm] = b
            bufs.append(b)
        slot_names = [s for s, _ in connect]
        batches = [self.states[s].batch for s in slot_names]
        if isinstance(factor, Factor):
            factor.to(self.device)
            if len(factor.slots) != len(connect):
                raise ValueError(f"Problem.add_factor: {type(factor).__name__} reads "
                                 f"{len(factor.slots)} states but connect gives {len(connect)}")
            for k, (s, nm) in enumerate(zip(factor.slots, slot_names)):
                if self.states[nm].kind != s:
                    raise ValueError(f"Problem.add_factor: slot {k} of {type(factor).__name__} "
                                     f"is {s.name}{s.shape} but {nm!r} holds "
                                     f"{self.states[nm].kind.name}{self.states[nm].kind.shape}")
            base = None
            if factor.base is not None:
                spec = factor.base
                base = spec.cls(*[self.data[nm] for nm in spec.data], capacity=n, **spec.kwargs)
                base.set_num_active_factors(n)
                self._keep.append(base)
            batch = _TorchFactorBatch(factor, bufs, n, compile=compile, record=record, base=base,
                                      data_names=names)
            kind, grad = "torch", None
        else:
            batch = factor(*bufs, capacity=n, **kwargs)
            kind, grad = "builtin", _BUILTIN_RESIDUALS.get(factor.__name__)
        batch.set_num_active_factors(n)
        solved = batch
        if weight != 1.0:
            solved = _core.WeightedFactorBatch(batch, float(weight))
            self._keep.append(batch)
        self.problem.add_factor_batch(solved, batches, table, loss)
        self._keep.append(table)
        self.factors.append(_FactorEntry(kind, batch, factor if kind == "torch" else None,
                                         names, bufs, table, slot_names, grad, float(weight)))

    def set_partition(self, num_problems: int, problem_ids: Dict[str, Any]) -> None:
        """Independent subproblems: ``problem_ids[name][i]`` is the subproblem of state i."""
        ids = []
        for nm, st in self.states.items():
            t = torch.as_tensor(np.asarray(problem_ids[nm]), dtype=torch.int32).to(self.device)
            ids.append(t.contiguous())
        self._partition = ids
        self.problem.set_problem_partition(num_problems, ids)

    def set_stages(self, stages: Dict[str, Any]) -> None:
        """Time ordering for the block-tridiagonal solver: ``stages[name][i]`` is the stage of
        state i (factors may only connect the same or adjacent stages of a subproblem); then
        solve with ``SolveLayer(..., linear_solver="BlockTridiagonal")``."""
        ids = [torch.as_tensor(np.asarray(stages[nm]), dtype=torch.int32).to(self.device)
               .contiguous() for nm in self.states]
        self._stages = ids
        self.problem.set_state_stages(ids)

    @property
    def torch_factors(self) -> List[Factor]:
        return [f.factor for f in self.factors if f.kind == "torch"]


# ---------------------------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------------------------

def _make_minimizer(method: str, options: Dict[str, Any]):
    solver = options.pop("linear_solver", None)
    if solver is not None:
        options["sparse_linear_solver_type"] = getattr(_core.SparseLinearSolverType, solver)
    if method == "lm":
        o = _core.LevenbergMarquardtMinimizerOptions()
        base = o.base_options
        for k, v in options.items():
            if hasattr(base, k):
                setattr(base, k, v)
            else:
                setattr(o, k, v)
        o.base_options = base
        return _core.LevenbergMarquardtMinimizer(o)
    if method == "gn":
        o = _core.MinimizerOptions()
        for k, v in options.items():
            setattr(o, k, v)
        return _core.GaussNewtonMinimizer(o)
    raise ValueError(f"SolveLayer: method must be 'lm' or 'gn' (got {method!r})")


# The solve and its backward pass are opaque PyTorch custom ops: torch.compile sees one node
# each (no graph break, nothing traced inside), and autograd calls the backward op. A layer is
# found by its id; the op's inputs are the call's keyword tensors and the PyTorch factors'
# parameters (so autograd returns their gradients).
_LAYERS: Dict[int, "SolveLayer"] = {}


@torch.library.custom_op("pycunls::solve", mutates_args=())
def _solve_op(layer_id: int, names: str, inputs: List[torch.Tensor],
              params: List[torch.Tensor]) -> List[torch.Tensor]:
    layer = _LAYERS[layer_id]
    out = layer._forward(dict(zip(names.split(","), inputs)))
    return [out[nm] for nm in layer.output_names]


@_solve_op.register_fake
def _solve_fake(layer_id, names, inputs, params):
    layer = _LAYERS[layer_id]
    return [torch.empty(st.buffer.shape, device=layer.prob.device)
            for st in layer.prob.states.values()]


@torch.library.custom_op("pycunls::solve_backward", mutates_args=())
def _solve_backward_op(layer_id: int, names: str, grads: List[torch.Tensor],
                       params: List[torch.Tensor]) -> List[torch.Tensor]:
    layer = _LAYERS[layer_id]
    core = layer._backward_core(grads)
    g_in, g_params = layer._backward_inputs(core, names.split(","), list(params))
    return g_in + g_params


@_solve_backward_op.register_fake
def _solve_backward_fake(layer_id, names, grads, params):
    layer = _LAYERS[layer_id]
    prob = layer.prob
    out = []
    for nm in names.split(","):
        src = prob.states[nm].buffer if nm in prob.states else prob.data[nm]
        out.append(torch.empty(src.shape, device=prob.device))
    return out + [torch.empty_like(p) for p in params]


def _solve_setup(ctx, inputs, output):
    ctx.layer_id, ctx.names = inputs[0], inputs[1]
    ctx.num_inputs = len(inputs[2])
    ctx.save_for_backward(*inputs[3])


def _solve_backward(ctx, grads):
    layer = _LAYERS[ctx.layer_id]
    grads = [g if g is not None else torch.zeros(st.buffer.shape, device=layer.prob.device)
             for g, st in zip(grads, layer.prob.states.values())]
    out = _solve_backward_op(ctx.layer_id, ctx.names, grads, list(ctx.saved_tensors))
    return None, None, out[:ctx.num_inputs], out[ctx.num_inputs:]


_solve_op.register_autograd(_solve_backward, setup_context=_solve_setup)


class SolveLayer(torch.nn.Module):
    """A :class:`Problem` solved as a differentiable PyTorch layer.

    ``layer(**inputs)`` copies each keyword tensor into the problem buffer of that name (a state
    batch's values, or a factor's data), solves, and returns ``{state name: solved values}``.
    Gradients flow to every keyword tensor and to the parameters of the problem's
    :class:`Factor` modules (registered as submodules, so ``layer.parameters()`` lists them).

    Args:
        problem: The :class:`Problem`.
        method: ``"lm"`` (Levenberg-Marquardt) or ``"gn"`` (Gauss-Newton).
        damping: μ of the backward pass's (H + μ diag H) λ = x̄ (0: exact).
        **options: Minimizer options (``max_num_iterations``, ``real_time``, ...).
    """

    def __init__(self, problem: Problem, method: str = "lm", damping: float = 0.0, **options):
        super().__init__()
        self.prob = problem
        self.factor_modules = torch.nn.ModuleList(problem.torch_factors)
        options.setdefault("reuse_structure", True)
        self.minimizer = _make_minimizer(method, options)
        self.damping = damping
        self.stream = _core.CudaStream()
        self.output_names = tuple(problem.states)
        self.last_summary = None
        self.last_backward = None
        self._initialized = False
        _LAYERS[id(self)] = self

    def forward(self, **inputs):
        unknown = [k for k in inputs if k not in self.prob.states and k not in self.prob.data]
        if unknown:
            raise TypeError(f"SolveLayer: unknown input(s) {unknown}. Valid names: states "
                            f"{list(self.prob.states)}, data {list(self.prob.data)}.")
        names = tuple(inputs)
        params = [p for p in self.factor_modules.parameters()]
        outs = _solve_op(id(self), ",".join(names),
                         [inputs[k].float().contiguous() for k in names], params)
        return dict(zip(self.output_names, outs))

    # -- forward ---------------------------------------------------------------------------------

    def _forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        torch_stream = torch.cuda.current_stream()
        with torch.no_grad():
            for nm, t in inputs.items():
                buf = self.prob.states[nm].buffer if nm in self.prob.states else self.prob.data[nm]
                buf.copy_(t.reshape(buf.shape))
        # cuNLS runs on its own stream, ordered after the copies.
        ev = torch.cuda.Event()
        ev.record(torch_stream)
        cs = torch.cuda.ExternalStream(self.stream.get_stream())
        cs.wait_event(ev)
        if not self._initialized:
            self.minimizer.initialize(self.stream, self.prob.problem)
            self._initialized = True
        self.last_summary = self.minimizer.minimize(self.stream, self.prob.problem)
        done = torch.cuda.Event()
        done.record(cs)
        torch_stream.wait_event(done)
        return {nm: st.buffer.clone() for nm, st in self.prob.states.items()}

    # -- backward --------------------------------------------------------------------------------

    def _backward_core(self, cotangents: List[torch.Tensor]) -> List[torch.Tensor]:
        """The C++ part of the backward pass: from dL/dx* (ambient, one per state batch) to the
        residual cotangents r̄ (one per factor batch) and the constant states' tangent
        gradients (one per state batch, zeros without constant states)."""
        prob = self.prob
        torch_stream = torch.cuda.current_stream()
        cot, cgrads = [], []
        for st, g in zip(prob.states.values(), cotangents):
            x = st.buffer
            cot.append(st.kind.to_tangent(x, g.reshape(x.shape)).contiguous().float())
            cgrads.append(torch.zeros(st.count, st.kind.tangent, device=prob.device))
        rbars = [torch.empty(f.table.shape[0], f.batch.residuals_size, device=prob.device)
                 for f in prob.factors]
        ev = torch.cuda.Event()
        ev.record(torch_stream)
        cs = torch.cuda.ExternalStream(self.stream.get_stream())
        cs.wait_event(ev)
        self.last_backward = self.minimizer.backward(
            self.stream, prob.problem, cot,
            [c if st.const_ids is not None else None
             for c, st in zip(cgrads, prob.states.values())], rbars, self.damping)
        done = torch.cuda.Event()
        done.record(cs)
        torch_stream.wait_event(done)
        return rbars + cgrads

    def _backward_inputs(self, core: List[torch.Tensor], names: Sequence[str],
                         params: List[torch.Tensor]):
        """The PyTorch part: input and parameter gradients from the core's outputs, by
        torch.func VJPs of the factors' PyTorch residuals (traceable by torch.compile)."""
        prob = self.prob
        rbars, cgrads = core[:len(prob.factors)], core[len(prob.factors):]
        g_in: Dict[str, Optional[torch.Tensor]] = {nm: None for nm in names}
        for (nm, st), cg in zip(prob.states.items(), cgrads):
            if nm in g_in:
                g_in[nm] = (st.kind.to_ambient(st.buffer, cg) if st.const_ids is not None
                            else torch.zeros_like(st.buffer))
        g_params = [torch.zeros_like(p) for p in params]
        index = {id(p): i for i, p in enumerate(params)}
        for f, rbar in zip(prob.factors, rbars):
            rbar = rbar * f.weight      # r̄ of the weighted residual w r -> r̄ of r
            states = [prob.states[s].buffer[f.table[:, k].long()]
                      for k, s in enumerate(f.slot_states)]
            if f.kind == "builtin":
                needed = [i for i, nm in enumerate(f.data_names) if nm in g_in]
                if not needed:
                    continue
                if f.data_gradient is None:
                    raise NotImplementedError(
                        f"SolveLayer: the data {[f.data_names[i] for i in needed]} of "
                        f"{type(f.batch).__name__} has no gradient (got an input of a built-in "
                        "factor without a PyTorch reference residual; built-ins with one: "
                        f"{sorted(_BUILTIN_RESIDUALS)}). Fix: pass it without requires_grad, "
                        "model the parameter as a constant state, or write the factor as a "
                        "pycunls.torch.Factor.")

                def builtin_residual(*wrt, f=f, states=states, needed=needed):
                    data = list(f.data)
                    for i, d in zip(needed, wrt):
                        data[i] = d
                    return f.data_gradient(*states, *data)

                r, vjp = torch.func.vjp(builtin_residual, *[f.data[i] for i in needed])
                for i, g in zip(needed, vjp(rbar.reshape(r.shape))):
                    g_in[f.data_names[i]] = g
                continue
            fb = f.batch
            needed = [i for i in fb.corr_data if f.data_names[i] in g_in]
            named = {k: p for k, p in f.factor.named_parameters() if p.requires_grad}
            if not needed and not named:
                continue
            buffers = dict(f.factor.named_buffers())

            def correction(pdict, *wrt, f=f, fb=fb, states=states, needed=needed,
                           buffers=buffers):
                data = list(f.data)
                for i, d in zip(needed, wrt):
                    data[i] = d
                args = ([states[k] for k in fb.reads] + [data[i] for i in fb.corr_data])
                return torch.func.functional_call(f.factor, {**pdict, **buffers}, tuple(args))

            r, vjp = torch.func.vjp(correction, named, *[f.data[i] for i in needed])
            gp, *gd = vjp(rbar[:, fb.r0:fb.r1].contiguous())
            for i, g in zip(needed, gd):
                g_in[f.data_names[i]] = g
            for k, g in gp.items():
                j = index.get(id(named[k]))
                if j is not None:
                    g_params[j] = g_params[j] + g
        for nm in names:
            if g_in[nm] is None:
                src = prob.states[nm].buffer if nm in prob.states else prob.data[nm]
                g_in[nm] = torch.zeros_like(src)
        return [g_in[nm] for nm in names], g_params
