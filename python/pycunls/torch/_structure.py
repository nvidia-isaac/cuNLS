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

"""The cuNLS problem of one problem structure: its state and factor batches over persistent
buffers (one subproblem per instance), and the copies of a problem's values in and out."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from .. import _pycunls_core as _core
from ._evaluation import Linearizer, TorchFactorBatch
from ._factors import Factor, FactorSpec, describe
from ._problem import FactorSet, Problem, StateSet, state_bounds


@dataclasses.dataclass
class StateBlock:
    """A state set on the GPU: its storage ``[total, ambient]`` (the cuNLS batch's), the
    values in it ``[total, *shape]`` (a view) and its layout."""
    set: StateSet
    buffer: torch.Tensor                     # the storage the batch reads
    batch: Any                               # the cuNLS state batch
    counts: np.ndarray                       # [B] states per instance
    offsets: np.ndarray                      # [B] first row of every instance
    fixed: torch.Tensor                      # [total] bool
    has_constants: bool                      # any fixed state (known on the host)
    bounds: Optional[tuple] = None           # (lower, upper) [total, *shape], the batch's

    @property
    def kind(self):
        return self.set.kind

    @property
    def values(self) -> torch.Tensor:
        """The states' values ``[total, *shape]`` (a view of the storage)."""
        return self.set.kind.values(self.buffer)


@dataclasses.dataclass
class FactorBlock:
    """A factor set on the GPU: its cuNLS batch, connections and data buffers."""
    set: FactorSet
    table: torch.Tensor                      # [total n, slots] int32 rows of the slots' states
    data: List[torch.Tensor]                 # per data name: [total n, *item]
    weight: Optional[torch.Tensor]           # [total n] per-factor weights (weighted sets)
    pointers: torch.Tensor                   # [total n, slots] uint64 state addresses
    raw: torch.Tensor                        # [total n, m] raw residuals at the solution
    evaluated: Any                           # the batch that evaluates (custom or built-in)
    spec: Optional[FactorSpec]               # PyTorch factors only
    reference: Optional[Callable]            # built-ins with data gradients (REFERENCE_RESIDUALS)
    raw_jacobians: Optional[torch.Tensor] = None  # [total n, m, columns], when evaluated
    rho: Optional[torch.Tensor] = None       # [total n, 3] ρ, ρ', ρ'' of a robust loss

    @property
    def module(self) -> Optional[Factor]:
        return self.set.module


class Structure:
    """The cuNLS problem for every problem with ``problem.structure_key()``, on persistent
    buffers. ``load`` copies a problem's values in; ``solution`` reads the states out. With
    ``stages`` (the block-tridiagonal solver) state i of a set is in stage i of its instance.

    ``linearizers`` is shared between structures (keyed by factor module): the compiled
    residuals and Jacobians of a module are reused when the batch's structure changes."""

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

    def modules(self) -> List[Factor]:
        seen: Dict[int, Factor] = {}
        for f in self.factors:
            if f.module is not None:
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

    def raw_residuals(self, block: FactorBlock, jacobians: bool = False) -> torch.Tensor:
        """The residuals of ``block`` at the current states before weights and losses, ``[total n,
        m]``, and with ``jacobians`` their Jacobians ``[total n, m, columns]`` in
        ``block.raw_jacobians``: one evaluation of the factor batch (on the current stream). The
        buffers are persistent: a PyTorch factor caches its call site by address."""
        out = block.raw
        jac = 0
        if jacobians:
            if block.raw_jacobians is None:
                columns = sum(self.states[self.slot_index(block, k)].kind.tangent
                              for k in range(len(block.set.slots)))
                block.raw_jacobians = torch.empty(out.shape[0], out.shape[1], columns,
                                                  dtype=torch.float32, device=self.device)
            jac = block.raw_jacobians.data_ptr()
        if not block.evaluated.evaluate_items(out.data_ptr(), jac, block.pointers.data_ptr(),
                                              torch.cuda.current_stream().cuda_stream, 0,
                                              len(out)):
            raise RuntimeError(f"Solver: evaluating {block.set.factor!r} for the backward pass "
                               "failed (its residuals and Jacobians were not written). Fix: check "
                               "the factor's own error above, then run the step again.")
        return out

    def _per_set(self, values: List[torch.Tensor]) -> List[List[torch.Tensor]]:
        out = []
        for size in self._data_sizes:
            out.append(values[:size])
            values = values[size:]
        return out

    def solution(self) -> List[torch.Tensor]:
        """Copies of every state set's values, ``[total, *shape]``."""
        return [b.values.clone() for b in self.states]

    def slot_index(self, block: FactorBlock, k: int) -> int:
        """The state block of ``block``'s slot k."""
        return self._names[block.set.slots[k]]

    def slot_values(self, block: FactorBlock, k: int, per_state: List[torch.Tensor]
                    ) -> torch.Tensor:
        """Rows of a per-state array (one tensor per state block) for slot k of every factor."""
        return per_state[self.slot_index(block, k)][block.table[:, k].long()]

    def factor_storage(self, block: FactorBlock) -> List[torch.Tensor]:
        """The storage rows of the state of every factor of ``block``, per slot."""
        return [self.states[self._names[name]].buffer[block.table[:, k].long()]
                for k, name in enumerate(block.set.slots)]

    def factor_states(self, block: FactorBlock) -> List[torch.Tensor]:
        """The states of every factor of ``block``, per slot ``[total n, *shape]``."""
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
        slot_types = [self.states[self._names[name]].kind for name in f.slots]
        spec = reference = None
        if f.module is not None:
            module = f.module
            off = [n for n, t in list(module.named_parameters()) + list(module.named_buffers())
                   if t.device.type != "cuda"]
            if off:
                raise ValueError(f"Solver: {type(module).__name__} has tensors off the GPU "
                                 f"({off[:3]}). Fix: move the model to the GPU "
                                 "(model.cuda()).")
            base = None
            if module.base is not None:
                b = module.base
                base = b.construct([data[f.data.index(name)] for name in b.data], total)
                base.set_num_active_factors(total)
                self._keep.append(base)
            spec = describe(module, slot_types, f.data, [d[:1] for d in values],
                            base.residuals_size if base is not None else None)
            key = (id(module), tuple(t.name for t in slot_types), f.data)
            linearizer = linearizers.get(key)
            if linearizer is None:
                linearizer = linearizers[key] = Linearizer(module, spec, compile)
            evaluated = TorchFactorBatch(module, spec, data, total, base, linearizer)
        else:
            b = f.factor
            evaluated = b.construct(data, total)
            reference = b.reference()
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
        # The address of every factor's slot state (for evaluations outside the minimizer).
        slot_states = [self.states[self._names[n]] for n in f.slots]
        pointers = torch.stack(
            [b.buffer.data_ptr() + table[:, k].long() * (b.buffer[0].numel() * 4)
             for k, b in enumerate(slot_states)], 1).contiguous()
        raw = torch.empty(total, evaluated.residuals_size, dtype=torch.float32, device=self.device)
        return FactorBlock(f, table, data, weight, pointers, raw, evaluated, spec, reference)

    def _table(self, f: FactorSet) -> np.ndarray:
        """[total n, slots]: the global state row of every factor's slot."""
        slot_offsets = np.stack([self.states[self._names[n]].offsets for n in f.slots], 1)
        parts, b = [], 0
        for seg in f.segments:
            if seg.total:
                parts.append(seg.table(slot_offsets[b:b + seg.reps]))
            b += seg.reps
        return np.concatenate(parts)
