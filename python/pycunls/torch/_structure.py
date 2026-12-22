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

"""The cuNLS problem of one problem structure (internal): state batches and factor batches on
persistent buffers (one subproblem per instance), and the copies of a problem's values in and
out."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import warp as wp

from .. import _pycunls_core as _core
from ._evaluation import Linearizer, TorchFactorBatch
from ._factor import Factor, FactorSpec, describe
from ._kinds import Kind
from ._problem import FactorSet, Problem, StateSet, state_bounds


@dataclasses.dataclass
class StateBlock:
    """A state set on the GPU: its storage ``[total, ambient]`` (the cuNLS batch's) and layout."""
    set: StateSet
    buffer: torch.Tensor                     # the storage the batch reads
    batch: Any                               # the cuNLS state batch
    counts: np.ndarray                       # [B] states per instance
    offsets: np.ndarray                      # [B] first row of every instance
    fixed: torch.Tensor                      # [total] bool
    has_constants: bool                      # any fixed state (known on the host)
    bounds: Optional[tuple] = None           # (lower, upper) [total, *shape], the batch's

    @property
    def kind(self) -> Kind:
        return self.set.kind

    @property
    def values(self) -> torch.Tensor:
        """The states in the evaluation form, ``[total, *eval_shape]`` (a view, or a converted
        copy for the similarity groups)."""
        return self.set.kind.from_storage(self.buffer)


@dataclasses.dataclass
class FactorBlock:
    """A factor set on the GPU: its cuNLS batch, connections and data buffers."""
    set: FactorSet
    table: torch.Tensor                      # [total n, slots] int32 rows of the slots' states
    data: List[torch.Tensor]                 # per data name: [total n, *entry]
    weight: Optional[torch.Tensor]           # [total n] per-factor weights (weighted sets)
    evaluated: TorchFactorBatch              # what cuNLS evaluates
    spec: FactorSpec
    instance: torch.Tensor                   # [total n] the instance of each factor
    rho: Optional[torch.Tensor] = None       # [total n, 3] ρ, ρ', ρ'' of a robust loss
    #: Constraint sets: views of the batch's augmented-Lagrangian multipliers and penalties.
    multipliers: Optional[torch.Tensor] = None
    penalties: Optional[torch.Tensor] = None
    #: The module state the recorded evaluations were made with (see Structure.check_modules).
    guard: Any = None

    @property
    def module(self) -> Factor:
        return self.set.module


class Structure:
    """The cuNLS problem for every problem with ``problem.structure_key()``, on persistent
    buffers. ``load`` copies a problem's values in; ``solution`` reads the states out. With
    ``stages`` (the block-tridiagonal solver) state i of a set is in stage i of its instance.

    ``linearizers`` is shared between structures (keyed by factor module and connection): the
    compiled residuals and Jacobians of a module are reused when the batch's structure changes."""

    def __init__(self, problem: Problem, linearizers: Dict[tuple, Linearizer], compile: bool,
                 stages: bool = False):
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_instances = problem.num_instances
        self.core = _core.Problem()
        self.states: List[StateBlock] = []
        self.factors: List[FactorBlock] = []
        self._keep: List[Any] = []           # objects the C++ problem points to
        self._names: Dict[str, int] = {}
        for s in problem.state_sets:
            self._names[s.name] = len(self.states)
            self.states.append(self._state_block(s))
        # Factor sets with no factor in this batch (absent from every instance) get no block.
        self._data_sizes = [f.num_values for f in problem.factor_sets]
        self._blocks_of = []                 # per block: its factor set's position
        values = problem.values()
        #: Shapes of ``Problem.values()`` for this structure.
        self.value_shapes = [tuple(v.shape) for v in values]
        data = self._per_set(values[len(self.states):])
        for k, f in enumerate(problem.factor_sets):
            if f.total:
                self._blocks_of.append(k)
                self.factors.append(self._factor_block(f, data[k], linearizers, compile))
        B = self.num_instances
        self._ids = [self._ints(np.repeat(np.arange(B), b.counts)) for b in self.states]
        self.core.set_problem_partition(B, self._ids)
        if stages:   # the block-tridiagonal solver: a state's stage is its index in its set
            self._stages = [self._ints(np.arange(b.counts.sum()) - np.repeat(b.offsets, b.counts))
                            for b in self.states]
            self.core.set_state_stages(self._stages)
        #: Bounds or constraints: solved with the augmented Lagrangian.
        self.constrained = (
            any(b.kind.bounded or any(seg.bounds is not None for seg in b.set.segments)
                for b in self.states)
            or any(f.set.constraint is not None for f in self.factors))
        # Keep the sets' descriptions, not the first problem's values (and autograd graph).
        for b in self.states:
            b.set = dataclasses.replace(b.set, segments=[])
        for f in self.factors:
            f.set = dataclasses.replace(f.set, segments=[])

    def check_modules(self) -> None:
        """Forgets the recorded evaluations of every factor whose module changed since they were
        recorded (train / eval mode, a replaced tensor, a number or string attribute): a
        recorded CUDA graph replays the module as it was."""
        for block in self.factors:
            guard = _module_guard(block.module)
            if guard != block.guard:
                if block.guard is not None:
                    block.evaluated.reset()
                block.guard = guard

    def module_states(self) -> List[tuple]:
        """What the evaluation of each factor block depends on besides tensor contents, now: the
        backward pass compares it with the solve's."""
        return [_module_guard(block.module) for block in self.factors]

    def constraint_state(self) -> List[torch.Tensor]:
        """Copies of the constraint sets' multipliers and penalties (the backward pass of a
        constrained solve linearizes with them)."""
        return [t.clone() for b in self.factors if b.multipliers is not None
                for t in (b.multipliers, b.penalties)]

    def load_constraint_state(self, state: List[torch.Tensor]) -> None:
        """Writes back what constraint_state() copied."""
        it = iter(state)
        for b in self.factors:
            if b.multipliers is not None:
                b.multipliers.copy_(next(it))
                b.penalties.copy_(next(it))

    def modules(self) -> List[Factor]:
        seen: Dict[int, Factor] = {}
        for f in self.factors:
            seen.setdefault(id(f.module), f.module)
        return list(seen.values())

    # -- values in and out ----------------------------------------------------------------------

    def load(self, values: List[torch.Tensor], stream,
             bounds: Optional[List[Optional[tuple]]] = None) -> None:
        """Copies ``Problem.values()`` and ``Problem.bounds()`` (of a problem of this structure)
        into the buffers, on the current stream (``stream``: the same, as a cuNLS stream)."""
        states, data = self.split_values(values)
        for b, v in zip(self.states, states):
            b.kind.load(b.batch, b.buffer, v.detach(), stream)
        for b, new in zip(self.states, bounds or []):
            if b.bounds is not None and new is not None:
                b.bounds[0].copy_(new[0].detach())
                b.bounds[1].copy_(new[1].detach())
        for block, values in zip(self.factors, data):
            for buf, v in zip(block.data, values):
                buf.copy_(v.detach())
            if block.weight is not None:
                block.weight.copy_(values[-1].detach())

    def split_values(self, values: List[torch.Tensor]):
        """``Problem.values()`` -> (per state block its values, per factor block its data)."""
        n = len(self.states)
        per_set = self._per_set(values[n:])
        return values[:n], [per_set[k] for k in self._blocks_of]

    def value_index(self) -> List[tuple]:
        """Per factor block: (the positions of its data in ``Problem.values()``, the position of
        its weights or None)."""
        first, out = len(self.states), []
        starts = np.concatenate([[0], np.cumsum(self._data_sizes)]).astype(int) + first
        for k, block in zip(self._blocks_of, self.factors):
            positions = list(range(starts[k], starts[k] + self._data_sizes[k]))
            if block.weight is not None:
                out.append((positions[:-1], positions[-1]))
            else:
                out.append((positions, None))
        return out

    def _per_set(self, values: List[torch.Tensor]) -> List[List[torch.Tensor]]:
        out = []
        for size in self._data_sizes:
            out.append(values[:size])
            values = values[size:]
        return out

    def solution(self) -> List[torch.Tensor]:
        """Copies of every state set's values in the evaluation form, ``[total, *eval_shape]``."""
        return [b.values.clone() for b in self.states]

    def slot_index(self, block: FactorBlock, k: int) -> int:
        """The state block of ``block``'s slot k."""
        return self._names[block.set.slots[k]]

    def slot_values(self, block: FactorBlock, k: int, per_state: List[torch.Tensor]
                    ) -> torch.Tensor:
        """Rows of a per-state array (one tensor per state block) for slot k of every factor."""
        return per_state[self.slot_index(block, k)][block.table[:, k].long()]

    def factor_states(self, block: FactorBlock) -> List[torch.Tensor]:
        """The states of every factor of ``block``, per slot, in the evaluation form."""
        return [self.states[self._names[name]].values[block.table[:, k].long()]
                for k, name in enumerate(block.set.slots)]

    # -- construction ---------------------------------------------------------------------------

    def _ints(self, values: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.int32,
                               device=self.device)

    def _state_block(self, s: StateSet) -> StateBlock:
        kind = s.kind
        counts = s.counts()
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        total = int(counts.sum())
        fixed_np = np.concatenate([seg.fixed[np.arange(seg.fixed.shape[1])[None, :]
                                             < seg.counts[:, None]] for seg in s.segments])
        fixed = torch.as_tensor(fixed_np, device=self.device)
        constant = self._ints(np.flatnonzero(fixed_np)) if fixed_np.any() else None
        if constant is not None:
            self._keep.append(constant)
        kind.prepare(self.device)
        batch, buffer = kind.storage(total, constant, self.device)
        bounds = state_bounds(s, self.device)
        if bounds is not None:
            bounds = tuple(b.detach().clone() for b in bounds)    # persistent, refreshed by load
            batch.set_bounds(*bounds)
        self.core.add_state_batch(batch)
        return StateBlock(s, buffer, batch, counts, offsets, fixed, bool(fixed_np.any()), bounds)

    def _factor_block(self, f: FactorSet, values: List[torch.Tensor],
                      linearizers: Dict[tuple, Linearizer], compile: bool) -> FactorBlock:
        total = f.total
        weight = (torch.empty_like(values[-1], memory_format=torch.contiguous_format)
                  if f.weighted else None)
        values = values[:len(f.data)]
        data = [torch.empty_like(v, memory_format=torch.contiguous_format) for v in values]
        slot_kinds = [self.states[self._names[name]].kind for name in f.slots]
        module = f.module
        off = [n for n, t in list(module.named_parameters()) + list(module.named_buffers())
               if t.device.type != "cuda"]
        if off:
            raise ValueError(f"Solver: {type(module).__name__} has tensors off the GPU "
                             f"({off[:3]}). Fix: move the model to the GPU (model.cuda()).")
        spec = describe(module, slot_kinds, [v.detach() for v in values])
        key = (id(module), tuple(k.name for k in slot_kinds), f.data)
        linearizer = linearizers.get(key)
        if linearizer is None:
            linearizer = linearizers[key] = Linearizer(module, spec, compile)
        evaluated = TorchFactorBatch(module, spec, data, total, linearizer)
        evaluated.set_num_active_factors(total)
        solved = evaluated
        if weight is not None:
            solved = _core.WeightedFactorBatch(evaluated, weights=weight)
        if f.constraint is not None:
            kind, scale = f.constraint
            core_kind = (_core.ConstraintKind.Equality if kind == "equality"
                         else _core.ConstraintKind.Inequality)
            solved = _core.ConstraintFactorBatch(evaluated, core_kind, float(scale))
        self._keep += [evaluated, solved]
        table = self._ints(self._table(f))
        self._keep.append(table)
        self.core.add_factor_batch(solved, [self.states[self._names[n]].batch for n in f.slots],
                                   table, f.loss)
        first = self._names[f.slots[0]]
        instance = np.repeat(np.arange(self.num_instances), self.states[first].counts)
        block = FactorBlock(f, table, data, weight, evaluated, spec,
                            self._ints(instance)[table[:, 0].long()].long())
        if f.constraint is not None:
            block.multipliers = _device_view(solved.multipliers_ptr, total * spec.residual_size)
            block.penalties = _device_view(solved.penalties_ptr, total)
        return block

    def _table(self, f: FactorSet) -> np.ndarray:
        """[total n, slots]: the global state row of every factor's slot."""
        slot_offsets = np.stack([self.states[self._names[n]].offsets for n in f.slots], 1)
        parts, b = [], 0
        for seg in f.segments:
            if seg.total:
                parts.append(seg.table(slot_offsets[b:b + seg.reps]))
            b += seg.reps
        return np.concatenate(parts)


def _device_view(ptr: int, n: int, dtype=wp.float32) -> torch.Tensor:
    """A CUDA tensor over ``n`` values at ``ptr`` (memory a C++ object owns)."""
    return wp.to_torch(wp.array(ptr=ptr, dtype=dtype, shape=(n,),
                                device=wp.get_cuda_device(), copy=False))


#: What torch.nn.Module keeps in every instance (its mode is compared on its own).
_MODULE_ATTRIBUTES = frozenset(vars(torch.nn.Module()))


def _module_guard(module: torch.nn.Module) -> tuple:
    """What a recorded evaluation of ``module`` depends on besides tensor contents: per
    submodule its mode, the storage and layout of its tensors (parameters, buffers, attributes),
    and its number and string attributes, of the instance or its class (private ones too, except
    torch.nn.Module's own)."""
    out = []
    for m in module.modules():
        attributes: Dict[str, Any] = {}
        for cls in reversed(type(m).__mro__):         # the defaults the instance does not set
            if cls not in (object, torch.nn.Module):
                attributes.update(vars(cls))
        attributes.update((k, v) for k, v in vars(m).items() if k not in _MODULE_ATTRIBUTES)
        tensors = tuple((n, t.data_ptr(), t.dtype, tuple(t.shape), t.stride())
                        for d in (m._parameters, m._buffers, attributes)
                        for n, t in d.items() if isinstance(t, torch.Tensor))
        plain = tuple((k, v) for k, v in attributes.items()
                      if isinstance(v, (bool, int, float, str, type(None))))
        out.append((m.training, tensors, plain))
    return tuple(out)
