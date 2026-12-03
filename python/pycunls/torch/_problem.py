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

"""A least-squares problem built from tensors: states, factors and constraints of one instance
or of a batch of instances, which may differ in structure.

A problem is data, built anew in every forward pass (like a batch of graphs in a GNN); its
structure (state counts, connections, which states are fixed) is kept apart from its values
(initial states, factor data) so a :class:`~pycunls.torch.Solver` sets up each structure once.

Internally every state set and factor set is a list of *segments*: a run of ``reps`` instances
of one structure. A batched problem is one segment per set; :meth:`Problem.batch` concatenates
the segments of its problems.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ._factors import Builtin, Factor
from ._states import StateRef, States, StateType, as_ref

Number = Union[int, float]


@dataclasses.dataclass
class StateSegment:
    """``reps`` instances with ``count`` states each."""
    count: int
    reps: int
    init: torch.Tensor                       # [reps, count, *shape] (may be an expanded view)
    fixed: np.ndarray                        # [reps, count] bool
    bounds: Optional[Tuple[torch.Tensor, torch.Tensor]]  # [reps, count, dim] each

    def key(self) -> tuple:
        return (self.count, self.reps, self.fixed.tobytes(), self.bounds is not None)


@dataclasses.dataclass
class StateSet:
    """The states of one name, over all instances."""
    name: str
    kind: StateType
    segments: List[StateSegment]

    def counts(self) -> np.ndarray:
        """States per instance."""
        return np.concatenate([np.full(s.reps, s.count, dtype=np.int64) for s in self.segments])

    def key(self) -> tuple:
        return (self.name, self.kind.name, tuple(s.key() for s in self.segments))


@dataclasses.dataclass
class FactorSegment:
    """``reps`` instances with the same ``n`` factors (``indices``: per factor and slot, the
    state index within the instance)."""
    indices: np.ndarray                      # [n, slots] int64
    reps: int
    data: Dict[str, torch.Tensor]            # name -> [reps, n, *item] (may be expanded views)
    weight: Optional[torch.Tensor] = None    # [reps, n] per-factor weights (a weighted set)

    @property
    def n(self) -> int:
        return int(self.indices.shape[0])

    def key(self) -> tuple:
        items = tuple((name, tuple(v.shape[2:])) for name, v in self.data.items())
        return (self.indices.shape, self.indices.tobytes(), self.reps, items)


@dataclasses.dataclass
class FactorSet:
    """The factors of one kind (same factor, slots, data names, loss, weighting)."""
    factor: Any                              # a Factor module or a Builtin
    slots: Tuple[str, ...]                   # the state set of every slot
    data: Tuple[str, ...]                    # data names, in the factor's order
    loss: Any                                # a pycunls loss batch, or None
    weighted: bool                           # per-factor weights (a value, like the data)
    constraint: Optional[Tuple[str, float]]  # ("equality" | "inequality", scale), or None
    segments: List[FactorSegment]

    def ident(self) -> tuple:
        """What makes two factor sets one (across the problems of a batch); never values."""
        factor = self.factor.key() if isinstance(self.factor, Builtin) else id(self.factor)
        return (factor, self.slots, self.data, id(self.loss), self.weighted, self.constraint)

    @property
    def num_values(self) -> int:
        """Its entries in ``Problem.values()``: the data arrays, then the weights."""
        return len(self.data) + int(self.weighted)

    def counts(self) -> np.ndarray:
        return np.concatenate([np.full(s.reps, s.n, dtype=np.int64) for s in self.segments])

    def key(self) -> tuple:
        return (self.ident(), tuple(s.key() for s in self.segments))

    @property
    def module(self) -> Optional[Factor]:
        return self.factor if isinstance(self.factor, Factor) else None


class Problem:
    """A nonlinear least-squares problem built from tensors, for one instance or a batch.

    Build it in the model's ``forward`` from the tensors at hand and solve it with a
    :class:`~pycunls.torch.Solver`; gradients flow back to every tensor it was built from (factor
    data, initial and fixed state values) and to the parameters of its :class:`Factor` modules::

        p = pt.Problem(batch_size=B)
        x = p.add_state(pt.Vector(2), N + 1, init=x0[:, None], fixed=0)
        u = p.add_state(pt.Vector(2), N)
        p.add_factor(self.dynamics, x[:-1], u, x[1:], dt=0.1)
        p.add_factor(pt.VectorPrior(), x[-1], target=goal[:, None], weight=10.0)
        sol = self.solver(p)
        sol[u]                                   # [B, N, 2]

    **Shapes.** ``pt.Problem()`` is one instance: a state set's values are ``[count, *shape]``
    and a factor's data ``[n, *item]`` (n factors). ``pt.Problem(batch_size=B)`` is B instances
    of the same structure: every value gets a leading ``B``. A dimension of size 1 broadcasts
    (e.g. ``[B, 1, *item]``: one value per instance for all its factors), and a Python number
    is shared by everything.

    **Batches of different structures.** Build one problem per instance (or per group of
    identical instances) and join them with :meth:`batch`; instances may differ in state counts,
    connections, fixed states and in which state and factor sets they have. State sets are
    matched by name (give names when the problems declare different sets).
    """

    def __init__(self, batch_size: Optional[int] = None):
        if batch_size is not None and int(batch_size) < 1:
            raise ValueError(f"Problem: batch_size must be >= 1 (got {batch_size}).")
        self._batched = batch_size is not None
        self._size = int(batch_size) if batch_size is not None else 1
        self._states: Dict[str, StateSet] = {}
        self._handles: Dict[str, States] = {}
        self._factors: List[FactorSet] = []

    # -- building -------------------------------------------------------------------------------

    @property
    def batch_size(self) -> Optional[int]:
        """The number of instances, or None for a single (unbatched) instance."""
        return self._size if self._batched else None

    def add_state(self, kind: StateType, count: int, *, init: Any = None, fixed: Any = None,
                  bounds: Optional[Tuple[Any, Any]] = None, name: Optional[str] = None
                  ) -> States:
        """Adds ``count`` states of ``kind`` (:data:`SE3`, :data:`SO3`, :func:`Vector`) per
        instance and returns them, to connect factors to (``x[:-1]``, ``x[1:]``, ``x[0]``, ...)
        and to read the solution (``sol[x]``).

        Args:
            kind: The manifold of the states.
            count: States per instance.
            init: Initial values, broadcast to ``[count, *kind.shape]`` (batched: ``[B, count,
                *kind.shape]``). Default: identity elements (zeros for vectors). The initial
                values of free states get no gradient; fixed states' values do.
            fixed: The states held constant: an index, a list or slice of indices, or a bool
                mask ``[count]`` (batched: also ``[B, count]``, per instance).
            bounds: Vector states only: ``(lower, upper)``, each broadcast like ``init`` with
                ``kind.shape`` = ``[dim]``. The problem is then solved by the augmented
                Lagrangian.
            name: Names the set in the solution and in error messages; sets of the problems
                joined by :meth:`batch` are matched by name. Default: ``"state{i}"`` by order.
        """
        name = name if name is not None else f"state{len(self._states)}"
        if name in self._states:
            raise ValueError(f"Problem.add_state: the name {name!r} is taken. Fix: pass another "
                             "name=.")
        count = int(count)
        if count < 1:
            raise ValueError(f"Problem.add_state: count must be >= 1 (got {count}).")
        reps, lead = self._size, ((self._size,) if self._batched else ())
        shape = lead + (count,) + kind.shape
        init = (kind.identity(count, self._device()).expand(shape) if init is None
                else self._broadcast("init", init, shape))
        fixed_mask = self._fixed_mask(fixed, count)
        if bounds is not None:
            if kind.shape != (kind.tangent,):
                raise TypeError(f"Problem.add_state: bounds are for vector states (got {kind!r}).")
            bounds = tuple(self._broadcast("bounds", b, shape).detach().reshape(
                (reps, count) + kind.shape) for b in bounds)
        segment = StateSegment(count, reps, init.reshape((reps, count) + kind.shape), fixed_mask,
                               bounds)
        self._states[name] = StateSet(name, kind, [segment])
        handle = States(name, kind, count)
        self._handles[name] = handle
        return handle

    def add_factor(self, factor: Union[Factor, Builtin], *states, weight: Any = None,
                   loss: Any = None, **data: Any) -> None:
        """Adds factors: one per connected state, ``n`` per instance.

        Args:
            factor: A :class:`Factor` (an ``nn.Module`` written in PyTorch, possibly a hybrid
                with a built-in base) or a built-in factor (:class:`SE3Prior`,
                :class:`VectorBetween`, ..., or any :class:`Builtin`).
            *states: One connection per slot, in slot order: states of this problem, sliced or
                indexed like a tensor (``x[:-1]``, ``x[1:]``, ``x[[0, 4]]``); each gives ``n``
                states, or one (broadcast to every factor). n is the most states a slot gives,
                or the factor dimension of the data (``K`` correspondences of one pose:
                ``add_factor(pt.PointToPoint(), pose, target=p, source=q)``, p and q
                ``[K, 3]``).
            weight: Scales the factors' residuals: a number, or per factor ``[n]`` (batched
                ``[B, n]``, size-1 dimensions broadcast). A value like the data: it gets a
                gradient (learned confidences), and changing it never sets the problem up again.
            loss: A robust loss (a ``pycunls`` loss batch, e.g.
                ``pycunls.HuberLossFunctionBatch(0.1)``).
            **data: The factor's data by name (a :class:`Factor`'s residual arguments that are
                not states; a built-in's documented names), each ``[n, *item]`` (batched:
                ``[B, n, *item]``) with size-1 dimensions broadcast, or a number. A built-in
                whose item shape is known (``SE3Prior``'s ``[4, 4]`` target, a :class:`Data`
                annotation) broadcasts like a tensor: ``target=goal`` with ``goal [4, 4]``
                serves every factor, a number fills the item.
        """
        self._factors.append(self._factor_set("add_factor", factor, states, data, loss, weight,
                                              None))

    def add_constraint(self, factor: Union[Factor, Builtin], *states,
                       kind: str = "equality", scale: float = 1.0, **data: Any) -> None:
        """Adds constraints: every residual row r of the factor gives ``scale * r = 0``
        (``kind="equality"``) or ``scale * r <= 0`` (``kind="inequality"``). The arguments are
        those of :meth:`add_factor`; the problem is then solved by the augmented Lagrangian."""
        if kind not in ("equality", "inequality"):
            raise ValueError(f"Problem.add_constraint: kind must be 'equality' or 'inequality' "
                             f"(got {kind!r}).")
        self._factors.append(self._factor_set("add_constraint", factor, states, data, None, None,
                                              (kind, float(scale))))

    @staticmethod
    def batch(problems: Sequence["Problem"]) -> "Problem":
        """Joins problems into one batched problem: its instances are those of ``problems``, in
        order (a single problem is one instance). The problems may differ in structure; state
        sets are matched by name and kind, factor sets by factor, slots, data names, loss and
        weight. Usable as a ``DataLoader`` ``collate_fn``."""
        problems = list(problems)
        if not problems:
            raise ValueError("Problem.batch: got no problems.")
        out = Problem(batch_size=sum(p._size for p in problems))
        for p in problems:
            for name, s in p._states.items():
                mine = out._states.get(name)
                if mine is not None and mine.kind != s.kind:
                    raise TypeError(f"Problem.batch: state set {name!r} is {mine.kind!r} in one "
                                    f"problem and {s.kind!r} in another.")
                if mine is None:
                    out._states[name] = StateSet(name, s.kind, [])
                    out._handles[name] = p._handles[name]
        for p in problems:
            for name, mine in out._states.items():
                theirs = p._states.get(name)
                mine.segments += (theirs.segments if theirs is not None
                                  else [_empty_states(mine.kind, p._size)])
        # A problem may have several sets of one kind (two priors on one state set): the k-th
        # of a kind matches the k-th of that kind in the other problems.
        idents: Dict[tuple, FactorSet] = {}
        for p in problems:
            for key, f in _occurrences(p._factors).items():
                if key not in idents:
                    idents[key] = dataclasses.replace(f, segments=[])
                    out._factors.append(idents[key])
        for p in problems:
            present = _occurrences(p._factors)
            for ident, mine in idents.items():
                theirs = present.get(ident)
                mine.segments += (theirs.segments if theirs is not None
                                  else [_empty_factors(len(mine.slots), p._size,
                                                       mine.weighted)])
        return out

    # -- read by the solver ---------------------------------------------------------------------

    @property
    def num_instances(self) -> int:
        return self._size

    @property
    def state_sets(self) -> List[StateSet]:
        return list(self._states.values())

    @property
    def factor_sets(self) -> List[FactorSet]:
        return list(self._factors)

    def state_set(self, key: Union[States, str]) -> StateSet:
        """The state set of a handle (from this problem or from one joined into it) or name."""
        name = key.name if isinstance(key, States) else key
        if name not in self._states:
            raise KeyError(f"no state set {name!r} in the problem (it has "
                           f"{list(self._states)}).")
        return self._states[name]

    def structure_key(self) -> tuple:
        """Everything the solver's setup depends on (not the values): equal keys, one setup."""
        return (tuple(s.key() for s in self._states.values()),
                tuple(f.key() for f in self._factors))

    def modules(self) -> List[Factor]:
        """The problem's :class:`Factor` modules, each once."""
        seen: Dict[int, Factor] = {}
        for f in self._factors:
            if f.module is not None:
                seen.setdefault(id(f.module), f.module)
        return list(seen.values())

    def values(self) -> List[torch.Tensor]:
        """The problem's values as flat tensors, in the solver's order: per state set its
        initial values ``[total, *shape]``, then per factor set its data ``[total n, *item]``
        and, if weighted, its weights ``[total n]``.
        Differentiable (broadcasts and joins are autograd operations)."""
        out = []
        for s in self._states.values():
            out.append(torch.cat([seg.init.reshape((-1,) + s.kind.shape)
                                  for seg in s.segments]))
        for f in self._factors:
            present = [seg for seg in f.segments if seg.n]   # instances without these factors
            for name in f.data:
                out.append(torch.cat([seg.data[name].reshape((-1,) + seg.data[name].shape[2:])
                                      for seg in present]))
            if f.weighted:
                out.append(torch.cat([seg.weight.reshape(-1) for seg in present]))
        return out

    @property
    def batched(self) -> bool:
        return self._batched

    # -- internals ------------------------------------------------------------------------------

    def _device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    def _tensor(self, value: Any) -> torch.Tensor:
        """A float32 GPU tensor. A number is filled on the device (no host copy, so a problem
        of numbers and GPU tensors can be built inside a CUDA graph capture)."""
        if isinstance(value, (int, float)):
            return torch.full((), float(value), device=self._device())
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value, dtype=torch.float32)
        return value.to(device=self._device(), dtype=torch.float32)

    def _broadcast(self, what: str, value: Any, shape: Tuple[int, ...]) -> torch.Tensor:
        """``value`` broadcast to ``shape`` (float32, on the GPU, differentiable)."""
        value = self._tensor(value)
        try:
            return value.expand(shape)
        except RuntimeError:
            raise ValueError(f"Problem: {what} has shape {tuple(value.shape)}, which does not "
                             f"broadcast to {tuple(shape)}.") from None

    def _fixed_mask(self, fixed: Any, count: int) -> np.ndarray:
        reps = self._size
        mask = np.zeros(count, dtype=bool)
        if fixed is None:
            return np.broadcast_to(mask, (reps, count))
        if isinstance(fixed, torch.Tensor):
            fixed = fixed.detach().cpu().numpy()
        fixed_array = np.asarray(fixed) if not isinstance(fixed, slice) else None
        if fixed_array is not None and fixed_array.dtype == bool:
            try:
                return np.broadcast_to(fixed_array, (reps, count))
            except ValueError:
                raise ValueError(f"Problem.add_state: the fixed mask has shape "
                                 f"{fixed_array.shape}, expected [{count}]"
                                 + (f" or [{reps}, {count}]." if self._batched else ".")) from None
        mask[np.arange(count)[fixed]] = True
        return np.broadcast_to(mask, (reps, count))

    def _factor_set(self, method: str, factor, states, data: Dict[str, Any], loss, weight,
                    constraint) -> FactorSet:
        if not isinstance(factor, (Factor, Builtin)):
            raise TypeError(f"Problem.{method}: the factor must be a pycunls.torch.Factor or a "
                            f"built-in (pt.SE3Prior(), pt.Builtin(...)); got "
                            f"{type(factor).__name__}.")
        refs: List[StateRef] = [as_ref(s) for s in states]
        if not refs:
            raise TypeError(f"Problem.{method}: connect at least one state set.")
        for r in refs:
            if self._handles.get(r.states.name) is not r.states:
                raise ValueError(f"Problem.{method}: the states {r.states.name!r} are not of "
                                 "this problem. Fix: connect states returned by its add_state.")
        names = _data_names(factor, data, method)
        lead = (self._size,) if self._batched else ()
        items = factor.item_shapes([r.states.kind for r in refs])
        # n factors: the most states a slot connects, or the factor dimension of the data.
        n = max([len(r.indices) for r in refs]
                + [_factor_dim(data[k], len(lead), items.get(k)) for k in names]
                + [_factor_dim(weight, len(lead), ())])
        for r in refs:
            if len(r.indices) not in (1, n):
                raise ValueError(f"Problem.{method}: every slot needs {n} states (one per "
                                 f"factor) or 1 (broadcast); {r.states.name!r} gives "
                                 f"{len(r.indices)}.")
        indices = np.stack([np.broadcast_to(r.indices, (n,)) for r in refs], 1)
        weights = None
        if weight is not None and not (isinstance(weight, (int, float)) and weight == 1.0):
            if constraint is not None:
                raise TypeError(f"Problem.{method}: constraints take scale=, not weight=.")
            shape = lead + (n,)
            weights = self._broadcast("weight", weight, shape).reshape(self._size, n)
        values = {}
        for name in names:
            if name in items:   # a known item shape: broadcast like a tensor
                shape = lead + (n,) + tuple(items[name])
                values[name] = self._broadcast(f"data {name!r}", data[name], shape).reshape(
                    (self._size, n) + tuple(items[name]))
            else:
                values[name] = self._data(method, name, data[name], lead, n)
        return FactorSet(factor, tuple(r.states.name for r in refs), names, loss,
                         weights is not None, constraint,
                         [FactorSegment(indices, self._size, values, weights)])

    def _data(self, method: str, name: str, value: Any, lead: Tuple[int, ...], n: int
              ) -> torch.Tensor:
        """A data value as ``[reps, n, *item]``."""
        value = self._tensor(value)
        if value.dim() == 0:
            return value.expand((self._size, n))
        if value.dim() < len(lead) + 1:
            raise ValueError(f"Problem.{method}: data {name!r} has shape {tuple(value.shape)}; "
                             f"expected {'[B, n, ...]' if lead else '[n, ...]'} with n = {n} "
                             "(size 1 broadcasts), or a number.")
        head = value.shape[:len(lead) + 1]
        want = lead + (n,)
        if any(h not in (1, w) for h, w in zip(head, want)):
            raise ValueError(f"Problem.{method}: data {name!r} has shape {tuple(value.shape)}; "
                             f"its leading dimensions {tuple(head)} must be {want} or 1 "
                             f"({'[B, n, ...]' if lead else '[n, ...]'}).")
        item = tuple(value.shape[len(lead) + 1:])
        value = value.expand(want + item)
        return value.reshape((self._size, n) + item) if lead else value[None]


def _factor_dim(value: Any, lead: int, item: Optional[Tuple[int, ...]]) -> int:
    """The factor dimension a value gives (1 if it gives none): the dimension after the batch
    dimension, when the value has one besides its item shape (unknown item: any dimension)."""
    if not isinstance(value, torch.Tensor):
        return 1
    needed = lead + 1 + (len(item) if item is not None else 0)
    return int(value.shape[lead]) if value.dim() >= needed and value.dim() > lead else 1


def _data_names(factor, data: Dict[str, Any], method: str) -> Tuple[str, ...]:
    """The factor's data names, in its order, checked against the given ones."""
    expected = factor.data_names()
    missing = [k for k in expected if k not in data]
    unknown = [k for k in data if k not in expected]
    if missing or unknown:
        owner = type(factor).__name__
        raise TypeError(f"Problem.{method}: {owner} takes the data {list(expected)}"
                        + (f"; missing {missing}" if missing else "")
                        + (f"; unknown {unknown}" if unknown else "")
                        + ". Fix: pass each by name (e.g. target=...).")
    return tuple(expected)


def _empty_states(kind: StateType, reps: int) -> StateSegment:
    device = torch.device("cuda", torch.cuda.current_device())
    return StateSegment(0, reps, torch.empty((reps, 0) + kind.shape, device=device),
                        np.zeros((reps, 0), dtype=bool), None)


def _empty_factors(slots: int, reps: int, weighted: bool) -> FactorSegment:
    return FactorSegment(np.zeros((0, slots), dtype=np.int64), reps, {},
                         torch.empty(reps, 0) if weighted else None)


def _occurrences(factors: List[FactorSet]) -> Dict[tuple, FactorSet]:
    """The factor sets by (kind, occurrence of that kind)."""
    seen: Dict[tuple, int] = {}
    out = {}
    for f in factors:
        k = seen.get(f.ident(), 0)
        seen[f.ident()] = k + 1
        out[(f.ident(), k)] = f
    return out
