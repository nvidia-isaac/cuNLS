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
(initial states, factor data, weights) so a :class:`~pycunls.torch.Solver` sets up each
structure once.

Internally every state set and factor set is a list of *segments*: ``reps`` consecutive
instances, each with its own count, values padded to the widest instance (``[reps, width,
...]``). A batched problem is one segment per set; :meth:`Problem.batch` concatenates the
segments of its problems.
"""

from __future__ import annotations

import dataclasses
import difflib
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ._factors import Builtin, Factor
from ._states import StateRef, States, StateType, as_ref


def _rows(counts: np.ndarray, width: int) -> Optional[torch.Tensor]:
    """The flat indices of the real rows of ``[reps, width]`` padded values (None: all are
    real). Computed on the host: a boolean mask would make PyTorch wait for the device."""
    if counts.size == 0 or (counts == width).all():
        return None
    rows = np.flatnonzero(np.arange(width)[None, :] < counts[:, None])
    return torch.as_tensor(rows, device=torch.device("cuda", torch.cuda.current_device()))


def flatten_padded(values: torch.Tensor, counts: np.ndarray) -> torch.Tensor:
    """``[reps, width, *item]`` padded values -> ``[counts.sum(), *item]`` (differentiable)."""
    flat = values.reshape((-1,) + tuple(values.shape[2:]))
    rows = _rows(counts, values.shape[1])
    return flat if rows is None else flat.index_select(0, rows)


@dataclasses.dataclass
class StateSegment:
    """``reps`` instances; instance b has ``counts[b]`` states."""
    counts: np.ndarray                       # [reps] int64
    init: torch.Tensor                       # [reps, width, *shape] (padded; may be expanded)
    fixed: np.ndarray                        # [reps, width] bool (padding False)
    bounds: Optional[Tuple[torch.Tensor, torch.Tensor]]  # [reps, width, dim] each

    @property
    def reps(self) -> int:
        return len(self.counts)

    def key(self) -> tuple:
        return (self.counts.tobytes(), self.fixed.tobytes(), self.bounds is not None)


@dataclasses.dataclass
class StateSet:
    """The states of one name, over all instances."""
    name: str
    kind: StateType
    segments: List[StateSegment]

    def counts(self) -> np.ndarray:
        """States per instance."""
        return np.concatenate([s.counts for s in self.segments])

    def key(self) -> tuple:
        return (self.name, self.kind.name, tuple(s.key() for s in self.segments))


@dataclasses.dataclass
class FactorSegment:
    """``reps`` instances; instance b has ``counts[b]`` factors. ``indices`` is per factor and
    slot the state index within its instance: ``[n, slots]`` shared by every instance when
    ``shared``, else the rows of all instances in order (``[counts.sum(), slots]``)."""
    counts: np.ndarray                       # [reps] int64
    indices: np.ndarray
    shared: bool
    data: Dict[str, torch.Tensor]            # name -> [reps, width, *item] (padded)
    weight: Optional[torch.Tensor]           # [reps, width] per-factor weights (weighted sets)
    recipe: tuple                            # what determines ``indices`` (the structure key)

    @property
    def reps(self) -> int:
        return len(self.counts)

    @property
    def total(self) -> int:
        return int(self.counts.sum())

    def key(self) -> tuple:
        items = tuple((name, tuple(v.shape[2:])) for name, v in self.data.items())
        return (self.counts.tobytes(), self.recipe, items)

    def table(self, offsets: np.ndarray) -> np.ndarray:
        """Global rows ``[total, slots]`` given each instance's first row per slot
        (``offsets [reps, slots]``)."""
        if self.shared:
            return (self.indices[None] + offsets[:, None]).reshape(-1, self.indices.shape[1])
        return self.indices + np.repeat(offsets, self.counts, axis=0)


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

    @property
    def total(self) -> int:
        return sum(s.total for s in self.segments)

    def key(self) -> tuple:
        return (self.ident(), tuple(s.key() for s in self.segments))

    @property
    def module(self) -> Optional[Factor]:
        return self.factor if isinstance(self.factor, Factor) else None


class Problem:
    """A nonlinear least-squares problem built from tensors, for one instance or a batch.

    Build it in the model's ``forward`` from the tensors at hand and solve it with a
    :class:`~pycunls.torch.Solver`; gradients flow back to every tensor it was built from (factor
    data and weights, initial and fixed state values) and to the parameters of its
    :class:`Factor` modules::

        p = pt.Problem(batch_size=B)
        x = p.add_state(pt.Vector(2), N + 1, init=x0[:, None], fixed=0)
        u = p.add_state(pt.Vector(2), N)
        p.add_factor(self.dynamics, x[:-1], u, x[1:], dt=0.1)
        p.add_factor(pt.VectorPrior(), x[-1], target=goal[:, None], weight=10.0)
        sol = self.solver(p)
        sol[u]                                   # [B, N, 2]

    **Shapes.** ``pt.Problem()`` is one instance: a state set's values are ``[count, *shape]``
    and a factor's data ``[n, *item]`` (n factors). ``pt.Problem(batch_size=B)`` is B instances:
    every value gets a leading ``B``. A dimension of size 1 broadcasts (e.g. ``[B, 1, *item]``:
    one value per instance for all its factors), and a Python number is shared by everything.

    **Instances of different sizes.** Counts may be per instance (``count=horizons + 1`` with
    ``horizons [B]``): indices apply to each instance's own states (``x[:-1]``, ``x[-1]``,
    ``fixed=0``), values come padded to the largest count (``[B, max count, ...]``, the rest
    ignored) and the solution reads back padded with a mask (``sol[x]``, ``sol.mask(x)``). The
    same model code serves batches of one structure and of many. Problems that differ beyond
    counts (other factors, other state sets) join with :meth:`batch`.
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

    def add_state(self, kind: StateType, count: Any, *, init: Any = None, fixed: Any = None,
                  bounds: Optional[Tuple[Any, Any]] = None, name: Optional[str] = None
                  ) -> States:
        """Adds ``count`` states of ``kind`` (:func:`Vector`, :data:`SO2`, :data:`SE2`,
        :data:`Sim2`, :data:`SO3`, :data:`SE3`, :data:`Sim3`, :class:`Articulation`) per
        instance and returns them, to connect factors to (``x[:-1]``, ``x[1:]``, ``x[0]``, ...)
        and to read the solution (``sol[x]``).

        Args:
            kind: The manifold of the states.
            count: States per instance: a number, or per instance ``[B]`` (an int tensor, array
                or list) for instances of different sizes.
            init: Initial values, broadcast to ``[count, *kind.shape]`` (batched: ``[B, count,
                *kind.shape]``, count the largest; rows past an instance's count are ignored).
                Default: identity elements (zeros for vectors). The initial values of free
                states get no gradient; fixed states' values do.
            fixed: The states held constant: an index, a list or slice of indices (applied to
                each instance's states: ``fixed=-1`` is every instance's last), or a bool mask
                ``[count]`` (batched: also ``[B, count]``, per instance).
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
        counts = self._counts("add_state", "count", count)
        if (counts < 1).any():
            raise ValueError(f"Problem.add_state: every count must be >= 1 (got "
                             f"{int(counts.min())}).")
        width = int(counts.max())
        reps, lead = self._size, ((self._size,) if self._batched else ())
        shape = lead + (width,) + kind.shape
        trim = len(lead) if np.ndim(_host(count)) else None    # padded values: per-instance counts
        init = (kind.identity(width, self._device()).expand(shape) if init is None
                else self._broadcast("init", init, shape, trim=trim))
        fixed_mask = self._fixed_mask(fixed, counts, width)
        if bounds is not None:
            if kind.shape != (kind.tangent,):
                raise TypeError(f"Problem.add_state: bounds are for vector states (got {kind!r}).")
            bounds = tuple(self._broadcast("bounds", b, shape, trim=trim).detach().reshape(
                (reps, width) + kind.shape) for b in bounds)
        segment = StateSegment(counts, init.reshape((reps, width) + kind.shape), fixed_mask,
                               bounds)
        self._states[name] = StateSet(name, kind, [segment])
        handle = States(name, kind, counts)
        self._handles[name] = handle
        return handle

    def add_factor(self, factor: Union[Factor, Builtin], *states, weight: Any = None,
                   loss: Any = None, count: Any = None, **data: Any) -> None:
        """Adds factors: one per connected state, ``n`` per instance.

        Args:
            factor: A :class:`Factor` (an ``nn.Module`` written in PyTorch, possibly a hybrid
                with a built-in base) or a built-in factor (:class:`SE3Prior`,
                :class:`VectorBetween`, ..., or any :class:`Builtin`).
            *states: One connection per slot, in slot order: states of this problem, indexed
                like a tensor (``x[:-1]``, ``x[1:]``, ``x[[0, 4]]``), per instance; each gives
                ``n`` states, or one (broadcast to every factor). n is the most states a slot
                gives, else ``count``, else the factor dimension of the data (``K``
                correspondences of one pose: ``add_factor(pt.PointToPoint(), pose, target=p,
                source=q)``, p and q ``[K, 3]``).
            weight: Scales the factors' residuals: a number, or per factor ``[n]`` (batched
                ``[B, n]``, size-1 dimensions broadcast). A value like the data: it gets a
                gradient (learned confidences), and changing it never sets the problem up again.
            loss: A robust loss (a ``pycunls`` loss batch, e.g.
                ``pycunls.HuberLossFunctionBatch(0.1)``); differentiated exactly.
            count: Factors per instance when no slot gives n (every slot one state): a number or
                per instance ``[B]`` (K correspondences per scene, data padded to the largest).
            **data: The factor's data by name (a :class:`Factor`'s residual arguments that are
                not states; a built-in's documented names), each ``[n, *item]`` (batched:
                ``[B, n, *item]``, n the largest; rows past an instance's n are ignored) with
                size-1 dimensions broadcast, or a number. A built-in whose item shape is known
                (``SE3Prior``'s ``[4, 4]`` target, a :class:`Data` annotation) broadcasts like
                a tensor: ``target=goal`` with ``goal [4, 4]`` serves every factor, a number
                fills the item.
        """
        self._factors.append(self._factor_set("add_factor", factor, states, data, loss, weight,
                                              None, count))

    def add_constraint(self, factor: Union[Factor, Builtin], *states,
                       kind: str = "equality", scale: float = 1.0, count: Any = None,
                       **data: Any) -> None:
        """Adds constraints: every residual row r of the factor gives ``scale * r = 0``
        (``kind="equality"``) or ``scale * r <= 0`` (``kind="inequality"``). The arguments are
        those of :meth:`add_factor`; the problem is then solved by the augmented Lagrangian."""
        if kind not in ("equality", "inequality"):
            raise ValueError(f"Problem.add_constraint: kind must be 'equality' or 'inequality' "
                             f"(got {kind!r}).")
        self._factors.append(self._factor_set("add_constraint", factor, states, data, None, None,
                                              (kind, float(scale)), count))

    @staticmethod
    def batch(problems: Sequence["Problem"]) -> "Problem":
        """Joins problems into one batched problem: its instances are those of ``problems``, in
        order (a single problem is one instance). The problems may differ in structure; state
        sets are matched by name and kind, factor sets by factor, slots, data names, loss and
        weighting. Usable as a ``DataLoader`` ``collate_fn``."""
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
        for p in problems:
            for name, mine in out._states.items():
                theirs = p._states.get(name)
                mine.segments += (theirs.segments if theirs is not None
                                  else [_empty_states(mine.kind, p._size)])
        for name, mine in out._states.items():
            out._handles[name] = States(name, mine.kind, mine.counts())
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
    def batched(self) -> bool:
        return self._batched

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
        and, if weighted, its weights ``[total n]``. Differentiable (broadcasts, padding and
        joins are autograd operations)."""
        out = []
        for s in self._states.values():
            out.append(torch.cat([flatten_padded(seg.init, seg.counts) for seg in s.segments]))
        for f in self._factors:
            present = [seg for seg in f.segments if seg.total]   # instances with these factors
            for name in f.data:
                out.append(_join([flatten_padded(seg.data[name], seg.counts) for seg in present],
                                 f.segments[0].data.get(name)))
            if f.weighted:
                out.append(_join([flatten_padded(seg.weight, seg.counts) for seg in present],
                                 f.segments[0].weight))
        return out

    def bounds(self) -> List[Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Per state set its bounds ``(lower, upper)`` ``[total, *shape]`` (±inf where an
        instance has none), or None without bounds."""
        return [state_bounds(s, self._device()) for s in self._states.values()]

    # -- internals ------------------------------------------------------------------------------

    def _device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    def _counts(self, method: str, what: str, value: Any) -> np.ndarray:
        """A count per instance, ``[B]`` int64, from a number or a ``[B]`` tensor / array /
        list (only for batched problems)."""
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        counts = np.asarray(value)
        if counts.ndim == 0:
            return np.full(self._size, int(counts), dtype=np.int64)
        if counts.ndim != 1 or len(counts) != self._size or not self._batched:
            raise ValueError(f"Problem.{method}: {what} must be a number"
                             + (f" or [{self._size}] (one per instance)" if self._batched else "")
                             + f" (got shape {counts.shape}).")
        return counts.astype(np.int64)

    def _tensor(self, value: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """A GPU tensor (float32, or int32 for index data). A number is filled on the device (no
        host copy, so a problem of numbers and GPU tensors can be built inside a CUDA graph
        capture)."""
        if isinstance(value, (int, float)):
            return torch.full((), value, dtype=dtype, device=self._device())
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value, dtype=dtype)
        return value.to(device=self._device(), dtype=dtype)

    def _broadcast(self, what: str, value: Any, shape: Tuple[int, ...],
                   trim: Optional[int] = None, dtype: torch.dtype = torch.float32
                   ) -> torch.Tensor:
        """``value`` broadcast to ``shape`` (on the GPU, differentiable). With ``trim`` (the
        position of the count dimension), a longer count dimension is cut to ``shape``'s (values
        padded to a fixed size)."""
        value = self._tensor(value, dtype)
        if trim is not None and value.dim() == len(shape) and value.shape[trim] > shape[trim]:
            value = value.narrow(trim, 0, shape[trim])
        try:
            return value.expand(shape)
        except RuntimeError:
            raise ValueError(f"Problem: {what} has shape {tuple(value.shape)}, which does not "
                             f"broadcast to {tuple(shape)}.") from None

    def _fixed_mask(self, fixed: Any, counts: np.ndarray, width: int) -> np.ndarray:
        """``[reps, width]``: an index (per instance) or a bool mask."""
        reps = self._size
        if fixed is None:
            return np.zeros((reps, width), dtype=bool)
        if isinstance(fixed, torch.Tensor):
            fixed = fixed.detach().cpu().numpy()
        array = np.asarray(fixed) if not isinstance(fixed, slice) else None
        if array is not None and array.dtype == bool:
            try:
                mask = np.broadcast_to(array, (reps, width)).copy()
            except ValueError:
                raise ValueError(f"Problem.add_state: the fixed mask has shape {array.shape}, "
                                 f"expected [{width}]"
                                 + (f" or [{reps}, {width}]." if self._batched else ".")) from None
            mask &= np.arange(width)[None, :] < counts[:, None]
            return mask
        mask = np.zeros((reps, width), dtype=bool)
        for c in np.unique(counts):           # the index of each instance's own states
            row = np.zeros(width, dtype=bool)
            row[np.arange(c)[fixed]] = True
            mask[counts == c] = row
        return mask

    def _factor_set(self, method: str, factor, states, data: Dict[str, Any], loss, weight,
                    constraint, count) -> FactorSet:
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
        kinds = [r.states.kind for r in refs]
        if isinstance(factor, Builtin):     # data a built-in lets you leave out
            data = {**{k: v for k, v in factor.defaults(kinds).items() if k not in data}, **data}
        names = _data_names(factor, data, method)
        lead = (self._size,) if self._batched else ()
        items = factor.item_shapes(kinds)
        ints = set(getattr(factor, "int_data", ()))
        data_n = max([_factor_dim(data[k], len(lead), items.get(k)) for k in names]
                     + [_factor_dim(weight, len(lead), ())])
        # Padded values (wider than an instance's factors) only with per-instance counts.
        padded = np.ndim(_host(count)) > 0 or any(
            _ragged(self._states[r.states.name].counts()) for r in refs)
        counts, indices, shared, recipe = self._connect(method, refs, count, data_n, padded)
        width = max(int(counts.max()), 1)
        trim = len(lead) if padded else None
        weights = None
        if weight is not None and not (isinstance(weight, (int, float)) and weight == 1.0):
            if constraint is not None:
                raise TypeError(f"Problem.{method}: constraints take scale=, not weight=.")
            weights = self._broadcast("weight", weight, lead + (width,),
                                      trim=trim).reshape(self._size, width)
        values = {}
        for name in names:
            if name in items:   # a known item shape: broadcast like a tensor
                shape = lead + (width,) + tuple(items[name])
                values[name] = self._broadcast(
                    f"data {name!r}", data[name], shape, trim=trim,
                    dtype=torch.int32 if name in ints else torch.float32).reshape(
                    (self._size, width) + tuple(items[name]))
            else:
                values[name] = self._data(method, name, data[name], lead, width, padded)
        return FactorSet(factor, tuple(r.states.name for r in refs), names, loss,
                         weights is not None, constraint,
                         [FactorSegment(counts, indices, shared, values, weights, recipe)])

    def _connect(self, method: str, refs: List[StateRef], count: Any, data_n: int,
                 padded: bool):
        """Per instance the factors' state indices: (counts [B], indices, shared, recipe).
        Computed once per distinct combination of the slots' counts."""
        slot_counts = np.stack([self._states[r.states.name].counts() for r in refs], 1)  # [B, S]
        factor_counts = (self._counts(method, "count", count) if count is not None
                         else np.full(self._size, -1, dtype=np.int64))
        keys = np.concatenate([slot_counts, factor_counts[:, None]], 1)
        if not _ragged(keys):           # one structure for every instance (no sort)
            combos, inverse = keys[:1], np.zeros(len(keys), dtype=np.int64)
        elif (int(keys.max()) + 2) ** keys.shape[1] < 2 ** 62:   # rows as one int: 1-D unique
            base = int(keys.max()) + 2
            codes = ((keys + 1) * base ** np.arange(keys.shape[1], dtype=np.int64)).sum(1)
            _, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
            combos, inverse = keys[first], inverse.reshape(-1)
        else:
            combos, inverse = np.unique(keys, axis=0, return_inverse=True)
            inverse = inverse.reshape(-1)
        tables, ns = [], []
        for combo in combos:
            try:
                idx = [r.resolve(int(c)) for r, c in zip(refs, combo[:-1])]
            except IndexError:
                raise IndexError(f"Problem.{method}: an index of the states is out of range "
                                 f"(counts {combo[:-1].tolist()}).") from None
            n = max(len(i) for i in idx)
            if combo[-1] >= 0:      # an explicit count (0: no factors in that instance)
                n = int(combo[-1]) if n == 1 else n
            elif n == 1 or not padded:  # else the data's factor dimension may give n
                n = max(n, data_n)
            for r, i in zip(refs, idx):
                if len(i) not in (1, n):
                    raise ValueError(f"Problem.{method}: every slot needs {n} states (one per "
                                     f"factor) or 1 (broadcast); {r.states.name!r} gives "
                                     f"{len(i)}.")
            tables.append(np.stack([np.broadcast_to(i, (n,)) for i in idx], 1)
                          if n else np.zeros((0, len(refs)), dtype=np.int64))
            ns.append(n)
        ns = np.asarray(ns, dtype=np.int64)
        counts = ns[inverse]
        recipe = (tuple(r.key_repr() for r in refs), combos.tobytes(), inverse.tobytes())
        if len(combos) == 1:
            return counts, tables[0].astype(np.int64), True, (tuple(r.key_repr() for r in refs),
                                                             combos.tobytes())
        # Rows of every instance, in order: instance b takes its combination's table.
        starts = np.concatenate([[0], np.cumsum(ns)[:-1]])
        stacked = np.concatenate(tables).astype(np.int64)
        firsts = np.repeat(starts[inverse], counts)
        within = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        return counts, stacked[firsts + within], False, recipe

    def _data(self, method: str, name: str, value: Any, lead: Tuple[int, ...], n: int,
              padded: bool) -> torch.Tensor:
        """A data value as ``[reps, n, *item]``."""
        value = self._tensor(value)
        if value.dim() == 0:
            return value.expand((self._size, n))
        if value.dim() < len(lead) + 1:
            raise ValueError(f"Problem.{method}: data {name!r} has shape {tuple(value.shape)}; "
                             f"expected {'[B, n, ...]' if lead else '[n, ...]'} with n = {n} "
                             "(size 1 broadcasts), or a number.")
        if padded and value.shape[len(lead)] > n:           # padded to a fixed size
            value = value.narrow(len(lead), 0, n)
        head = value.shape[:len(lead) + 1]
        want = lead + (n,)
        if any(h not in (1, w) for h, w in zip(head, want)):
            raise ValueError(f"Problem.{method}: data {name!r} has shape {tuple(value.shape)}; "
                             f"its leading dimensions {tuple(head)} must be {want} or 1 "
                             f"({'[B, n, ...]' if lead else '[n, ...]'}).")
        item = tuple(value.shape[len(lead) + 1:])
        value = value.expand(want + item)
        return value.reshape((self._size, n) + item) if lead else value[None]


def _ragged(counts: np.ndarray) -> bool:
    """Whether the rows (or entries) of ``counts`` differ between instances."""
    return counts.size > 0 and bool((counts != counts[:1]).any())


def _host(value: Any) -> Any:
    """A count argument on the host (an int tensor's values)."""
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value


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
        base = getattr(factor, "base", None)
        names = list(base.slots) + list(base.data) if base is not None else []
        hints = [f"{k!r} -> {close[0]!r}" for k in missing
                 for close in [difflib.get_close_matches(k, names, n=1)] if close]
        if hints:              # a hybrid's misspelled state or data argument
            raise TypeError(f"{owner}.residual: arguments {missing} are not states or data of "
                            f"{base!r} (states {list(base.slots)}, data {list(base.data)}). "
                            f"Fix: rename them ({', '.join(hints)}).")
        raise TypeError(f"Problem.{method}: {owner} takes the data {list(expected)}"
                        + (f"; missing {missing}" if missing else "")
                        + (f"; unknown {unknown}" if unknown else "")
                        + ". Fix: pass each by name (e.g. target=...).")
    return tuple(expected)


def _join(parts: List[torch.Tensor], like: Optional[torch.Tensor]) -> torch.Tensor:
    """The parts joined; for a factor set with no factors, an empty ``[0, *item]`` tensor of the
    type of ``like`` (a segment's ``[reps, width, *item]`` values)."""
    if parts:
        return torch.cat(parts)
    item = tuple(like.shape[2:]) if like is not None else ()
    dtype = like.dtype if like is not None else torch.float32
    device = torch.device("cuda", torch.cuda.current_device())
    return torch.empty((0,) + item, dtype=dtype, device=device)


def _empty_states(kind: StateType, reps: int) -> StateSegment:
    device = torch.device("cuda", torch.cuda.current_device())
    return StateSegment(np.zeros(reps, dtype=np.int64),
                        torch.empty((reps, 0) + kind.shape, dtype=torch.float32, device=device),
                        np.zeros((reps, 0), dtype=bool), None)


def _empty_factors(slots: int, reps: int, weighted: bool) -> FactorSegment:
    return FactorSegment(np.zeros(reps, dtype=np.int64), np.zeros((0, slots), dtype=np.int64),
                         True, {}, torch.empty(reps, 0, dtype=torch.float32) if weighted else None,
                         ("empty",))


def _occurrences(factors: List[FactorSet]) -> Dict[tuple, FactorSet]:
    """The factor sets by (kind, occurrence of that kind)."""
    seen: Dict[tuple, int] = {}
    out = {}
    for f in factors:
        k = seen.get(f.ident(), 0)
        seen[f.ident()] = k + 1
        out[(f.ident(), k)] = f
    return out


def state_bounds(s: StateSet, device) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """A state set's bounds ``(lower, upper)`` ``[total, *shape]``, ±inf for instances without,
    or None when no instance has bounds."""
    if all(seg.bounds is None for seg in s.segments):
        return None
    return tuple(torch.cat([
        (flatten_padded(seg.bounds[i], seg.counts) if seg.bounds is not None else
         torch.full((int(seg.counts.sum()),) + s.kind.shape, sign * float("inf"),
                    dtype=torch.float32, device=device))
        for seg in s.segments]).contiguous() for i, sign in ((0, -1.0), (1, 1.0)))
