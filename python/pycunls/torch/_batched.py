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

"""The GPU problem of a batch: a :class:`~pycunls.torch.Problem` replicated for B instances
(one subproblem each), its persistent buffers, and the copies in and out of them."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from .. import _pycunls_core as _core
from ._evaluation import TorchFactorBatch
from ._factors import REFERENCE_RESIDUALS, Factor, FactorSpec, describe
from ._problem import FactorDecl, Problem, StateDecl


@dataclasses.dataclass
class StateBlock:
    """The states of one name for the whole batch: ``buffer [B * count, *shape]``."""
    decl: StateDecl
    buffer: torch.Tensor
    batch: Any                               # the cuNLS state batch
    has_constants: bool

    @property
    def kind(self):
        return self.decl.states.kind


@dataclasses.dataclass
class FactorBlock:
    """One factor batch for the whole batch: its cuNLS batch, connections and data."""
    decl: FactorDecl
    table: torch.Tensor                      # [B * n, slots] int32 state indices (per batch)
    evaluated: Any                           # the batch that evaluates (custom or built-in)
    spec: Optional[FactorSpec]               # PyTorch factors only
    reference: Optional[Callable]            # built-ins with data gradients (REFERENCE_RESIDUALS)

    @property
    def module(self) -> Optional[Factor]:
        return self.decl.factor if isinstance(self.decl.factor, Factor) else None


class BatchedProblem:
    """``problem`` for ``batch_size`` instances on ``device``: the cuNLS problem and its buffers.

    State ``name`` of instance b, index i, is row ``b * count + i`` of its buffer; factor j of
    instance b is row ``b * n + j`` of its data and connection table.
    """

    def __init__(self, problem: Problem, batch_size: int, device, compile: bool, record: bool):
        self.template, self.batch_size, self.device = problem, int(batch_size), device
        self.core = _core.Problem()
        self.states: Dict[str, StateBlock] = {}
        self.data: Dict[str, torch.Tensor] = {}
        self.factors: List[FactorBlock] = []
        self._keep: List[Any] = []           # objects the C++ problem points to
        B = self.batch_size
        for name, decl in problem.states.items():
            self.states[name] = self._state_block(decl)
        for name, value in problem.data.items():
            self.data[name] = value.to(device).repeat((B,) + (1,) * (value.dim() - 1))
        for decl in problem.factors:
            self.factors.append(self._factor_block(decl, compile, record))
        instance = {name: np.repeat(np.arange(B), b.decl.states.count)
                    for name, b in self.states.items()}
        self._ids = [self._device_ints(instance[name]) for name in self.states]
        self.core.set_problem_partition(B, self._ids)
        if all(b.decl.stages is not None for b in self.states.values()):
            self._stages = [self._device_ints(np.tile(b.decl.stages, B))
                            for b in self.states.values()]
            self.core.set_state_stages(self._stages)

    @property
    def constrained(self) -> bool:
        """Bounds or constraints: solved with the augmented Lagrangian."""
        return (any(b.decl.bounds is not None for b in self.states.values())
                or any(f.decl.constraint is not None for f in self.factors))

    # -- copies in and out --------------------------------------------------------------------

    def shape(self, name: str) -> torch.Size:
        """The shape of input ``name`` for the batch: ``[B, rows, ...]``."""
        if name in self.states:
            block = self.states[name]
            return torch.Size((self.batch_size, block.decl.states.count) + block.kind.shape)
        buf = self.data[name]
        return torch.Size((self.batch_size, buf.shape[0] // self.batch_size) + buf.shape[1:])

    def target(self, name: str) -> torch.Tensor:
        """The buffer of input ``name`` as ``[B, rows, ...]``."""
        buf = self.states[name].buffer if name in self.states else self.data[name]
        return buf.view(self.shape(name))

    def assign(self, name: str, value: torch.Tensor) -> None:
        """Copies ``value`` (``[B, rows, ...]``, or ``[rows, ...]`` for every instance) into the
        buffer of ``name``."""
        target = self.target(name)
        value = value.detach().to(device=target.device, dtype=target.dtype)
        try:
            target.copy_(value.expand(target.shape))
        except RuntimeError:
            raise ValueError(
                f"SolveLayer: input {name!r} has shape {tuple(value.shape)}, expected "
                f"{tuple(target.shape)} or {tuple(target.shape[1:])} (one value for every "
                "instance).") from None

    def solution(self) -> Dict[str, torch.Tensor]:
        """Copies of every state buffer, ``[B, count, *shape]``."""
        return {name: self.target(name).clone() for name in self.states}

    def factor_states(self, block: FactorBlock) -> List[torch.Tensor]:
        """The states of every factor of ``block``, per slot ``[B * n, *shape]``."""
        return [self.states[s.name].buffer[block.table[:, k].long()]
                for k, s in enumerate(block.decl.slots)]

    # -- construction ---------------------------------------------------------------------------

    def _device_ints(self, values: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.int32,
                               device=self.device)

    def _state_block(self, decl: StateDecl) -> StateBlock:
        B, kind, count = self.batch_size, decl.states.kind, decl.states.count
        buffer = decl.init.to(self.device).repeat((B,) + (1,) * len(kind.shape)).contiguous()
        constant = None
        if decl.fixed.size:
            constant = self._device_ints((np.arange(B)[:, None] * count
                                          + decl.fixed[None, :]).reshape(-1))
            self._keep.append(constant)
        batch = kind.batch(buffer, B * count, constant)
        if decl.bounds is not None:
            lower, upper = (b.to(self.device).repeat(B, 1).contiguous() for b in decl.bounds)
            batch.set_bounds(lower, upper)
            self._keep += [lower, upper]
        self.core.add_state_batch(batch)
        return StateBlock(decl, buffer, batch, constant is not None)

    def _factor_block(self, decl: FactorDecl, compile: bool, record: bool) -> FactorBlock:
        B, n = self.batch_size, decl.count
        data = [self.data[name] for name in decl.data]
        slot_types = [s.kind for s in decl.slots]
        spec = reference = None
        if isinstance(decl.factor, Factor):
            module = decl.factor.to(self.device)
            base = None
            if module.base is not None:
                spec_base = module.base
                base = spec_base.cls(*[self.data[name] for name in spec_base.data],
                                     capacity=B * n, **spec_base.kwargs)
                base.set_num_active_factors(B * n)
                self._keep.append(base)
            spec = describe(module, slot_types, decl.data, [d[:n] for d in data],
                            base.residuals_size if base is not None else None)
            evaluated = TorchFactorBatch(module, spec, data, B * n, base, compile, record)
        else:
            evaluated = decl.factor(*data, capacity=B * n, **decl.kwargs)
            reference = REFERENCE_RESIDUALS.get(decl.factor.__name__)
        evaluated.set_num_active_factors(B * n)
        solved = evaluated
        if decl.weight != 1.0:
            solved = _core.WeightedFactorBatch(evaluated, decl.weight)
        if decl.constraint is not None:
            kind, scale = decl.constraint
            core_kind = (_core.ConstraintKind.Equality if kind == "equality"
                         else _core.ConstraintKind.Inequality)
            solved = _core.ConstraintFactorBatch(evaluated, core_kind, float(scale))
        self._keep += [evaluated, solved]
        offsets = np.stack([np.arange(B) * s.count for s in decl.slots], 1)      # [B, slots]
        table = self._device_ints((decl.indices[None, :, :] + offsets[:, None, :])
                                  .reshape(B * n, len(decl.slots)))
        self._keep.append(table)
        self.core.add_factor_batch(solved, [self.states[s.name].batch for s in decl.slots], table,
                                   decl.loss)
        return FactorBlock(decl, table, evaluated, spec, reference)
