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

"""The PyTorch part of the backward pass (internal): from the C++ pass's adjoints λ (and the
residual cotangents r̄ of constraints) to the gradients of the problem's values (factor data,
weights, fixed states' values) and of the factors' parameters.

At the solution the cost gradient vanishes: ∇F = Σ ρ'(sᵢ) J̃ᵢᵀ R̃ᵢ = 0, with R̃ = w r the weighted
residual, J̃ = w J, s = |R̃|² and ρ the robust loss (ρ' = 1 without). For any input θ,
dL/dθ = -λᵀ ∂(∇F)/∂θ, the derivative of one scalar per factor:

    dL/dθ = ∂/∂θ  -Σᵢ ρ'(sᵢ(θ)) (J̃ᵢ(θ) λᵢ) · R̃ᵢ(θ)

It covers the residuals' values, their Jacobians (a JVP along λ), the weights and the robust loss
(ρ' varies through ρ''): exact up to the Gauss-Newton H of λ. Constraint factors contribute
Σ c(θ) · r̄ with r̄ the C++ cotangent of their values (the augmented-Lagrangian rows).

Fixed states' values are inputs too: θ = δ, a tangent at the fixed state, x ⊞ δ; a fixed state
returned in the solution also gets its output cotangent directly (it is its own value).
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .. import _pycunls_core as _core
from ._evaluation import _warn_on_graph_breaks, bucket, compiled
from ._kinds import Articulation
from ._structure import FactorBlock, Structure

_GradFn = Callable[..., Tuple[torch.Tensor, ...]]
_SINGULAR = int(_core.BackwardStatus.SingularSystem)


@dataclasses.dataclass
class _BlockPlan:
    """What one factor block's gradients need, decided before the C++ pass."""
    needed: Tuple[int, ...]                 # data arrays differentiated
    named: Dict[str, torch.Tensor]          # module parameters differentiated
    weight: bool                            # its weights differentiated
    fixed: Tuple[int, ...] = ()             # slots whose fixed states are differentiated

    @property
    def active(self) -> bool:
        return bool(self.needed or self.named or self.weight or self.fixed)


class GradientMap:
    """Maps the C++ backward pass's outputs to value and parameter gradients.

    One gradient function per factor set and set of differentiated inputs, built on first use
    and (with ``compile``) compiled: the work is many small kernels. The functions are shared by
    every structure (batch) the factor set is in; factor counts are padded to buckets so that a
    few compiled shapes serve every batch."""

    def __init__(self, compile: bool):
        self.compile = compile
        self._fns: Dict[tuple, _GradFn] = {}

    def plan(self, structure: Structure, wanted: Sequence[bool]) -> List[_BlockPlan]:
        """Per factor block, what its gradients need."""
        out = []
        for block, (positions, weight_at) in zip(structure.factors, structure.value_index()):
            weight = weight_at is not None and wanted[weight_at]
            needed = tuple(i for i, pos in enumerate(positions)
                           if wanted[pos] and block.data[i].dtype == torch.float32)
            named = {n: p for n, p in block.module.named_parameters() if p.requires_grad}
            fixed = tuple(k for k in range(len(block.set.slots))
                          if wanted[structure.slot_index(block, k)]
                          and structure.states[structure.slot_index(block, k)].has_constants)
            for k in fixed:
                kind = structure.states[structure.slot_index(block, k)].kind
                if isinstance(kind, Articulation):
                    raise NotImplementedError(
                        f"pycunls.torch: the values of fixed {kind.name} states have no gradient "
                        "(their link poses would need second derivatives of the forward "
                        "kinematics). Fix: pass them without requires_grad.")
            out.append(_BlockPlan(needed, named, weight, fixed))
        return out

    def prepare(self, structure: Structure, plan: List[_BlockPlan], stream) -> None:
        """On the solver's stream, after the C++ pass: ρ, ρ', ρ'' of robust losses at the
        solution."""
        for block, bp in zip(structure.factors, plan):
            loss = block.set.loss
            if not bp.active or loss is None or block.set.constraint is not None:
                continue
            with torch.no_grad():
                r = block.module(*[k.wrap(x) for k, x in zip(block.spec.slots,
                                                             structure.factor_states(block))],
                                 *block.data)
            w2 = block.weight[:, None] ** 2 if block.weight is not None else 1.0
            s = (w2 * r * r).sum(-1).to(torch.float32).contiguous()
            if block.rho is None or len(block.rho) != len(s):
                block.rho = torch.empty(len(s), 3, dtype=torch.float32, device=s.device)
            loss.evaluate(s, block.rho, len(s), stream)

    def __call__(self, structure: Structure, plan: List[_BlockPlan], rbars: List[torch.Tensor],
                 seeds: List[torch.Tensor], lambdas: List[torch.Tensor], status: torch.Tensor,
                 wanted: Sequence[bool], params: Sequence[torch.Tensor]
                 ) -> Tuple[List[Optional[torch.Tensor]], List[torch.Tensor]]:
        """Gradients of the values ``wanted`` (``Problem.values()`` order; None for the others)
        and of ``params``. ``seeds``: the output cotangents per state block (evaluation form);
        ``status``: the ``BackwardStatus`` per instance (singular ones contribute nothing).
        Free states' rows get zero (the solution does not depend on the initial guess); fixed
        states' through the factors plus their seed."""
        grads: List[Optional[torch.Tensor]] = [None] * len(wanted)
        tangent = [torch.zeros(len(b.fixed), b.kind.tangent, dtype=torch.float32,
                               device=structure.device)
                   if wanted[k] and b.has_constants else None
                   for k, b in enumerate(structure.states)]
        param_grads = [torch.zeros_like(p) for p in params]
        index = {id(p): i for i, p in enumerate(params)}
        for block, bp, rbar, (positions, weight_at) in zip(structure.factors, plan, rbars,
                                                           structure.value_index()):
            if not bp.active:
                continue
            solved = status[block.instance] != _SINGULAR
            if block.set.constraint is not None:
                g_params, g_data, g_fixed = self._constraint(structure, block, bp, rbar, solved)
                g_weight = None
            else:
                g_params, g_data, g_weight, g_fixed = self._objective(structure, block, bp,
                                                                      lambdas, solved)
            for n, g in g_params.items():
                j = index.get(id(bp.named[n]))
                if j is not None:
                    param_grads[j] = param_grads[j] + g
            for i, g in zip(bp.needed, g_data):
                grads[positions[i]] = g
            if g_weight is not None:
                grads[weight_at] = g_weight
            for k, g in zip(bp.fixed, g_fixed):
                tangent[structure.slot_index(block, k)].index_add_(0, block.table[:, k].long(), g)
        for k, b in enumerate(structure.states):
            if not wanted[k]:
                continue
            if tangent[k] is None:
                grads[k] = torch.zeros(structure.value_shapes[k], dtype=torch.float32,
                                       device=structure.device)
                continue
            x = b.values
            mask = b.fixed.reshape((-1,) + (1,) * (x.dim() - 1))
            g = b.kind.to_ambient(x, tangent[k] * b.fixed[:, None])
            grads[k] = torch.where(mask, g + seeds[k].reshape(g.shape), torch.zeros_like(g))
        return grads, param_grads

    # -- objective factors (with or without a robust loss) -----------------------------------------

    def _objective(self, structure: Structure, block: FactorBlock, bp: _BlockPlan,
                   lambdas: List[torch.Tensor], solved: torch.Tensor):
        slots = range(len(block.set.slots))
        states = structure.factor_states(block)
        lam = [structure.slot_values(block, k, lambdas) for k in slots]
        robust = block.set.loss is not None
        rho, weight, data = block.rho if robust else None, block.weight, block.data
        n = len(states[0]) if states else len(data[0])
        rows = _solved_rows(solved, bucket(n))
        take = lambda x: x[rows] if x is not None else None   # noqa: E731
        states, lam, data = [take(x) for x in states], [take(x) for x in lam], \
            [take(d) for d in data]
        rho, weight = take(rho), take(weight)
        valid = torch.zeros(len(rows), dtype=torch.float32, device=structure.device)
        valid[:n] = solved
        key = (id(block.module), tuple(s.name for s in block.spec.slots), block.spec.data,
               bp.needed, bp.weight, bp.fixed, robust, weight is not None, tuple(bp.named))
        fn = self._function(key, lambda: _objective_fn(block, bp, robust),
                            type(block.module).__name__)
        g_params, g_data, g_weight, g_fixed = fn(bp.named, dict(block.module.named_buffers()),
                                                 states, data, weight, lam, rho, valid)
        keep = _keep_if(solved.any())
        return ({k: keep(g) for k, g in g_params.items()}, [keep(g[:n]) for g in g_data],
                (keep(g_weight[:n]) if g_weight is not None else None),
                [keep(g[:n]) for g in g_fixed])

    # -- constraints: Σ c · r̄ ----------------------------------------------------------------------

    def _constraint(self, structure: Structure, block: FactorBlock, bp: _BlockPlan,
                    rbar: torch.Tensor, solved: torch.Tensor):
        rows = _solved_rows(solved, len(rbar))
        states = [x[rows] for x in structure.factor_states(block)]
        data = [d[rows] for d in block.data]
        rbar = rbar[rows] * solved[:, None]
        key = (id(block.module), tuple(s.name for s in block.spec.slots), block.spec.data,
               bp.needed, bp.fixed, tuple(bp.named), "constraint")
        fn = self._function(key, lambda: _constraint_fn(block, bp), type(block.module).__name__)
        g_params, g_data, g_fixed = fn(bp.named, dict(block.module.named_buffers()), states, data,
                                       rbar)
        keep = _keep_if(solved.any())
        return ({k: keep(g) for k, g in g_params.items()}, [keep(g) for g in g_data],
                [keep(g) for g in g_fixed])

    def _function(self, key, build: Callable[[], _GradFn], owner: str) -> _GradFn:
        fn = self._fns.get(key)
        if fn is None:
            fn = build()
            if self.compile:
                fn = _warn_on_graph_breaks(compiled(fn, f"gradient_{len(self._fns)}"), owner)
            self._fns[key] = fn
        return fn


def _call(module: torch.nn.Module, kinds: list):
    """(parameters and buffers, states, data) -> residuals ``[n, m]`` of ``module`` (states in
    the evaluation form). Captures only the module and the slot kinds: the cached gradient
    functions must not keep a structure (an evicted one) alive, and read the buffers per call."""

    def residual(p, states, data):
        values = tuple(k.wrap(x) for k, x in zip(kinds, states))
        return torch.func.functional_call(module, p, values + tuple(data))
    return residual


def _fixed_zeros(tangents: Tuple[int, ...], n: int, device) -> List[torch.Tensor]:
    return [torch.zeros(n, t, dtype=torch.float32, device=device) for t in tangents]


def _objective_fn(block: FactorBlock, bp: _BlockPlan, robust: bool) -> _GradFn:
    """(parameters, states, data, w, λ, ρ, valid) -> (parameter gradients, data gradients,
    weight gradient or None, fixed-state tangent gradients per fixed slot) of
    -Σ ρ'(s) (J̃λ)·R̃ (see the module docstring)."""
    needed, want_w, fixed = bp.needed, bp.weight, bp.fixed
    kinds = list(block.spec.slots)
    residual = _call(block.module, kinds)
    tangents = tuple(kinds[k].tangent for k in fixed)

    def fn(params, buffers, states, data, w, lam, rho, valid):
        n = len(valid)
        deltas0 = _fixed_zeros(tangents, n, valid.device)

        def objective(p, *wrt):
            args = list(data)
            for i, d in zip(needed, wrt):
                args[i] = d
            ww = wrt[len(needed)] if want_w else w
            deltas = wrt[len(wrt) - len(fixed):]
            base = list(states)
            for k, d in zip(fixed, deltas):
                base[k] = kinds[k].plus(base[k], d)

            def moved(*tangents):
                return residual({**p, **buffers},
                                [kd.plus(x, t) for kd, x, t in zip(kinds, base, tangents)], args)

            zeros = tuple(x.new_zeros(x.shape[0], kd.tangent) for kd, x in zip(kinds, base))
            R, JL = torch.func.jvp(moved, zeros, tuple(lam))
            if ww is not None:
                R, JL = ww[:, None] * R, ww[:, None] * JL
            dot = (JL * R).sum(-1)
            if robust:          # ρ'(s(θ)) to first order: exact derivative at the solution
                s = (R * R).sum(-1)
                dot = (rho[:, 1] + rho[:, 2] * (s - s.detach())) * dot
            return -(valid * dot).sum()

        wrt = [data[i] for i in needed] + ([w] if want_w else []) + deltas0
        g = torch.func.grad(objective, argnums=tuple(range(1 + len(wrt))))(params, *wrt)
        g_params, rest = g[0], list(g[1:])
        g_fixed = rest[len(rest) - len(fixed):]
        rest = rest[:len(rest) - len(fixed)]
        g_weight = rest.pop() if want_w else None
        return g_params, rest, g_weight, g_fixed

    return fn


def _constraint_fn(block: FactorBlock, bp: _BlockPlan) -> _GradFn:
    """(parameters, states, data, r̄) -> (parameter gradients, data gradients, fixed-state tangent
    gradients) of Σ c · r̄."""
    needed, fixed = bp.needed, bp.fixed
    kinds = list(block.spec.slots)
    residual = _call(block.module, kinds)
    tangents = tuple(kinds[k].tangent for k in fixed)

    def fn(params, buffers, states, data, rbar):
        deltas0 = _fixed_zeros(tangents, len(rbar), rbar.device)

        def objective(p, *wrt):
            args = list(data)
            for i, d in zip(needed, wrt):
                args[i] = d
            base = list(states)
            for k, d in zip(fixed, wrt[len(needed):]):
                base[k] = kinds[k].plus(base[k], d)
            return (residual({**p, **buffers}, base, args) * rbar).sum()

        g = torch.func.grad(objective, argnums=tuple(range(1 + len(needed) + len(fixed))))(
            params, *[data[i] for i in needed], *deltas0)
        return g[0], list(g[1:1 + len(needed)]), list(g[1 + len(needed):])

    return fn


def _solved_rows(solved: torch.Tensor, size: int) -> torch.Tensor:
    """The factor to evaluate in each of ``size`` rows: factor i (repeated past the last one), or
    the first factor of a solved instance in place of one of a singular instance. Those get a
    zero cotangent, but their values may be non-finite, and 0 * Inf = NaN would reach the
    parameters every instance shares."""
    n = len(solved)
    own = torch.arange(n, device=solved.device)
    rows = torch.where(solved, own, solved.to(torch.int32).argmax())
    return rows[torch.arange(size, device=solved.device) % n] if size > n else rows


def _keep_if(any_solved: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Zeros the gradients when no instance was solved (then no row had finite values)."""
    return lambda g: torch.where(any_solved, g, torch.zeros_like(g))
