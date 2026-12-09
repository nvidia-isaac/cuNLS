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

"""The PyTorch part of the backward pass: from the C++ pass's adjoints λ (and residual
cotangents r̄ for constraints) to the gradients of the problem's values (factor data, weights,
fixed states' values) and of the PyTorch factors' parameters.

At the solution the cost gradient vanishes: ∇F = Σ ρ'(sᵢ) J̃ᵢᵀ R̃ᵢ = 0, with R̃ = w r the weighted
residual, J̃ = w J, s = |R̃|² and ρ the robust loss (ρ' = 1 without). For any input θ,
dL/dθ = -λᵀ ∂(∇F)/∂θ, the derivative of one scalar per factor:

    dL/dθ = ∂/∂θ  -Σᵢ ρ'(sᵢ(θ)) (J̃ᵢ(θ) λᵢ) · R̃ᵢ(θ)

It covers the residuals' values, their Jacobians (a JVP along λ), the weights and the robust
loss (ρ' varies through ρ''): exact up to the Gauss-Newton H of λ. PyTorch evaluates r and Jλ
for PyTorch factors and built-ins with a reference residual; the C++ factor evaluates them for
the rest (a hybrid's built-in residual parts, built-ins whose weights only are differentiated)."""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ._evaluation import bucket, compiled
from ._factors import add_parts, take_parts
from ._structure import FactorBlock, Structure

_GradFn = Callable[..., Tuple[torch.Tensor, ...]]

#: False: only the part through the residuals' values (r̄ · ∂r/∂θ), the gradient before revision
#: 9, for measuring what the exact objective changes. Weights then get no gradient.
_EXACT = True


@dataclasses.dataclass
class _BlockPlan:
    """What one factor block's gradients need, decided before the C++ pass (the engine
    evaluates on the solver's stream what ``cpp_residuals`` / ``cpp_jacobians`` ask for)."""
    needed: Tuple[int, ...]                 # data arrays differentiated
    named: Dict[str, torch.Tensor]          # module parameters differentiated
    weight: bool                            # its weights differentiated
    torch_residual: bool                    # PyTorch evaluates its residual (module/reference)
    cpp_residuals: bool                     # needs r from the C++ factor (and ρ if robust)
    cpp_jacobians: bool                     # needs J from the C++ factor

    @property
    def active(self) -> bool:
        return bool(self.needed or self.named or self.weight)


class GradientMap:
    """Maps the C++ backward pass's outputs to value and parameter gradients.

    One gradient function per factor set and set of differentiated inputs, built on first use
    and (with ``compile``) compiled: the work is many small kernels. The functions are shared by
    every structure (batch) the factor set is in; item counts are padded to buckets so that a
    few compiled shapes serve every batch."""

    def __init__(self, compile: bool):
        self.compile = compile
        self._fns: Dict[tuple, _GradFn] = {}

    def plan(self, structure: Structure, wanted: Sequence[bool]) -> List[_BlockPlan]:
        """Per factor block, what its gradients need."""
        out = []
        for block, (positions, weight_at) in zip(structure.factors, structure.value_index()):
            weight = weight_at is not None and wanted[weight_at]
            needed = tuple(i for i, pos in enumerate(positions) if wanted[pos])
            named = {}
            if block.module is not None:
                needed = tuple(i for i in needed if i in block.spec.data)
                named = {n: p for n, p in block.module.named_parameters() if p.requires_grad}
            torch_residual = block.module is not None or block.reference is not None
            if needed and not torch_residual:
                raise NotImplementedError(
                    f"pycunls.torch: the data {[block.set.data[i] for i in needed]} of "
                    f"{block.set.factor!r} has no gradient (a built-in factor without a PyTorch "
                    "reference residual). Fix: pass it without requires_grad, model the "
                    "parameter as a fixed state, or write the factor as a pycunls.torch.Factor.")
            hybrid = block.module is not None and block.module.base is not None
            active = bool(needed or named or weight)
            constraint = block.set.constraint is not None
            cpp_r = active and not constraint and (
                hybrid or not torch_residual or block.set.loss is not None)
            cpp_j = active and not constraint and (hybrid or not torch_residual)
            out.append(_BlockPlan(needed, named, weight, torch_residual, cpp_r, cpp_j))
        return out

    def prepare(self, structure: Structure, plan: List[_BlockPlan], stream) -> None:
        """On the solver's stream, after the C++ pass: the C++ evaluations the plan asks for, and
        ρ, ρ', ρ'' of robust losses at the solution."""
        for block, bp in zip(structure.factors, plan):
            if not bp.cpp_residuals:
                continue
            r = structure.raw_residuals(block, jacobians=bp.cpp_jacobians)
            loss = block.set.loss
            if loss is not None:
                w2 = block.weight[:, None] ** 2 if block.weight is not None else 1.0
                s = (w2 * r * r).sum(-1).contiguous()
                if block.rho is None or len(block.rho) != len(s):
                    block.rho = torch.empty(len(s), 3, device=s.device)
                loss.evaluate(s, block.rho, len(s), stream)

    def __call__(self, structure: Structure, plan: List[_BlockPlan], rbars: List[torch.Tensor],
                 constant: List[Optional[torch.Tensor]], lambdas: List[torch.Tensor],
                 wanted: Sequence[bool], params: Sequence[torch.Tensor]
                 ) -> Tuple[List[Optional[torch.Tensor]], List[torch.Tensor]]:
        """Gradients of the values ``wanted`` (``Problem.values()`` order; None for the others)
        and of ``params``. Free states' rows get zero (the solution does not depend on the
        initial guess); constant states' through their residual values (C++)."""
        grads: List[Optional[torch.Tensor]] = [None] * len(wanted)
        for k, (block, g) in enumerate(zip(structure.states, constant)):
            if wanted[k]:
                grads[k] = (block.kind.to_ambient(block.values, g) if g is not None
                            else torch.zeros_like(block.values))
        param_grads = [torch.zeros_like(p) for p in params]
        index = {id(p): i for i, p in enumerate(params)}
        for block, bp, rbar, (positions, weight_at) in zip(structure.factors, plan, rbars,
                                                           structure.value_index()):
            if not bp.active:
                continue
            if block.set.constraint is not None or not _EXACT:
                if block.weight is not None:
                    rbar = rbar * block.weight[:, None]     # the cotangent of r
                g_params, g_data = self._constraint(structure, block, bp, rbar, lambdas)
                g_weight = None
            else:
                g_params, g_data, g_weight = self._objective(structure, block, bp, lambdas)
            for n, g in g_params.items():
                j = index.get(id(bp.named[n]))
                if j is not None:
                    param_grads[j] = param_grads[j] + g
            for i, g in zip(bp.needed, g_data):
                grads[positions[i]] = g
            if g_weight is not None:
                grads[weight_at] = g_weight
        return grads, param_grads

    # -- factors (with or without a robust loss) -------------------------------------------------

    def _objective(self, structure: Structure, block: FactorBlock, bp: _BlockPlan,
                   lambdas: List[torch.Tensor]):
        states, lam = _residual_inputs(structure, block, lambdas) if bp.torch_residual \
            else ([], [])
        r_cpp = jl_cpp = None
        if bp.cpp_jacobians:            # J λ of every row, from the C++ Jacobians
            r_cpp = block.raw
            lam_all = torch.cat([structure.slot_values(block, k, lambdas)
                                 for k in range(len(block.set.slots))], -1)
            jl_cpp = (block.raw_jacobians * lam_all[:, None, :]).sum(-1)
        robust = block.set.loss is not None
        rho = block.rho if robust else None
        weight = block.weight
        n = len(block.raw)
        pad = _padding(n, block.raw.device)
        data = block.data
        valid = torch.ones(n, device=block.raw.device)
        if pad is not None:
            take = lambda x: x[pad] if x is not None else None   # noqa: E731
            states, lam, data = [take(x) for x in states], [take(x) for x in lam], \
                [take(d) for d in data]
            r_cpp, jl_cpp, rho, weight = take(r_cpp), take(jl_cpp), take(rho), take(weight)
            valid = (torch.arange(len(pad), device=pad.device) < n).float()
        key = (block.set.ident(), bp.needed, bp.weight, bp.torch_residual, bp.cpp_jacobians,
               robust, weight is not None)
        fn = self._function(key, lambda: _objective_fn(block, structure, bp, robust,
                                                      weight is not None))
        g_params, g_data, g_weight = fn(bp.named, states, data, weight, lam, r_cpp, jl_cpp, rho,
                                        valid)
        g_data = [g[:n] for g in g_data]
        return g_params, g_data, (g_weight[:n] if g_weight is not None else None)

    # -- constraints: the values term through r̄ (the augmented-Lagrangian rows) ---------------
    # (and every factor with _EXACT off)

    def _constraint(self, structure: Structure, block: FactorBlock, bp: _BlockPlan,
                    rbar: torch.Tensor, lambdas: List[torch.Tensor]):
        ranges = block.spec.ranges if block.module is not None else [(0, rbar.shape[1])]
        states, _ = _residual_inputs(structure, block, lambdas)
        rbar = take_parts(rbar, ranges).contiguous()
        fn = self._function((block.set.ident(), bp.needed, "constraint"),
                            lambda: _values_fn(block, bp))
        g_params, *g_data = fn(bp.named, states, block.data, rbar)
        return g_params, g_data

    def _function(self, key, build: Callable[[], _GradFn]) -> _GradFn:
        fn = self._fns.get(key)
        if fn is None:
            fn = build()
            if self.compile:
                fn = compiled(fn, f"gradient_{len(self._fns)}")
            self._fns[key] = fn
        return fn


def _residual_inputs(structure: Structure, block: FactorBlock, lambdas: List[torch.Tensor]):
    """(states, tangents along λ) the PyTorch residual of ``block`` reads, per factor: a
    module's read slots, or what a built-in's reference residual says it reads."""
    if block.module is not None:
        reads = block.spec.reads
        return ([structure.factor_states(block)[k] for k in reads],
                [structure.slot_values(block, k, lambdas) for k in reads])
    slots = range(len(block.set.slots))
    return block.set.factor.reference_states(
        structure.factor_storage(block),
        [structure.states[structure.slot_index(block, k)].kind for k in slots],
        [structure.slot_values(block, k, lambdas) for k in slots], block.data)


def _residual_fn(block: FactorBlock):
    """(parameters, states, data) -> residual rows PyTorch evaluates (a module's, or a built-in's
    reference residual)."""
    module = block.module
    if module is not None:
        spec = block.spec
        buffers = dict(module.named_buffers())

        def residual(p, states, data):
            inputs = list(states) + [data[i] for i in spec.data]
            return torch.func.functional_call(module, {**p, **buffers}, tuple(inputs))
        return residual
    reference = block.reference

    def residual(p, states, data):
        return reference(*states, *data)
    return residual


def _objective_fn(block: FactorBlock, structure: Structure, bp: _BlockPlan, robust: bool,
                  weighted: bool) -> _GradFn:
    """(parameters, states, data, w, λ, r_cpp, Jλ_cpp, ρ, valid) -> (parameter gradients, data
    gradients, weight gradient or None) of -Σ ρ'(s) (J̃λ)·R̃ (see the module docstring)."""
    needed, want_w = bp.needed, bp.weight
    residual = _residual_fn(block) if bp.torch_residual else None
    if block.module is not None:
        kinds = [block.spec.slots[k] for k in block.spec.reads]
        ranges = block.spec.ranges
    else:
        kinds = block.set.factor.reference_kinds(
            [structure.states[structure.slot_index(block, k)].kind
             for k in range(len(block.set.slots))])
        ranges = None
    hybrid = bp.cpp_jacobians and residual is not None      # C++ rows + PyTorch rows

    def fn(params, states, data, w, lam, r_cpp, jl_cpp, rho, valid):
        def objective(p, *wrt):
            args = list(data)
            for i, d in zip(needed, wrt):
                args[i] = d
            ww = wrt[len(needed)] if want_w else w
            if residual is not None:
                def moved(*deltas):
                    return residual(p, [kd.plus(x, d) for kd, x, d in zip(kinds, states, deltas)],
                                    args)

                zeros = tuple(x.new_zeros(x.shape[0], kd.tangent) for kd, x in zip(kinds, states))
                if zeros:
                    c, jl = torch.func.jvp(moved, zeros, tuple(lam))
                else:                             # reads data only: J λ = 0
                    c = moved()
                    jl = torch.zeros_like(c)
                if hybrid:      # the C++ values at θ₀ plus what PyTorch changes in its parts
                    R = add_parts(r_cpp, c - c.detach(), ranges)
                    JL = add_parts(jl_cpp, jl - jl.detach(), ranges)
                else:
                    R, JL = c, jl
            else:
                R, JL = r_cpp, jl_cpp
            if ww is not None:
                R, JL = ww[:, None] * R, ww[:, None] * JL
            dot = (JL * R).sum(-1)
            if robust:          # ρ'(s(θ)) to first order: exact derivative at the solution
                s = (R * R).sum(-1)
                dot = (rho[:, 1] + rho[:, 2] * (s - s.detach())) * dot
            return -(valid * dot).sum()

        wrt = [data[i] for i in needed] + ([w] if want_w else [])
        g = torch.func.grad(objective, argnums=tuple(range(1 + len(wrt))))(params, *wrt)
        g_params, g_rest = g[0], list(g[1:])
        g_weight = g_rest.pop() if want_w else None
        return g_params, g_rest, g_weight

    return fn


def _values_fn(block: FactorBlock, bp: _BlockPlan) -> _GradFn:
    """(parameters, states, data, r̄) -> (parameter gradients, *data gradients) of Σ c · r̄."""
    residual = _residual_fn(block)
    needed = bp.needed

    def fn(params, states, data, rbar):
        def objective(p, *wrt):
            args = list(data)
            for i, d in zip(needed, wrt):
                args[i] = d
            return (residual(p, states, args) * rbar).sum()

        return torch.func.grad(objective, argnums=tuple(range(1 + len(needed))))(
            params, *[data[i] for i in needed])

    return fn


def _padding(n: int, device) -> Optional[torch.Tensor]:
    """Row indices padding n items to bucket(n), or None."""
    m = bucket(n)
    return torch.arange(m, device=device) % n if m > n else None
