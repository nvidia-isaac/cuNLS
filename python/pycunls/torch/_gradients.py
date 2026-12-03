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

"""The PyTorch part of the backward pass: from the residual cotangents and constant-state
gradients the C++ pass returns, to the gradients of the problem's values (factor data, fixed
states' values) and of the PyTorch factors' parameters, by ``torch.func`` VJPs of the factors'
residuals."""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ._evaluation import bucket, compiled
from ._structure import FactorBlock, Structure

_VjpFn = Callable[..., Tuple[torch.Tensor, ...]]

#: Adds the part of the gradient through the factors' Jacobians (see GradientMap); False only
#: for measuring what it changes.
_JACOBIAN_TERM = True


class GradientMap:
    """Maps the C++ backward pass's outputs to value and parameter gradients.

    One VJP function per factor set and set of differentiated data arrays, built on first use
    and (with ``compile``) ``torch.compile``'d with automatic dynamic shapes: the VJPs are many
    small kernels, so eager PyTorch would spend more time launching them than the solver spends
    differentiating. The functions are shared by every structure (batch) the factor set is in.
    """

    def __init__(self, compile: bool):
        self.compile = compile
        self._fns: Dict[tuple, _VjpFn] = {}

    def plan(self, structure: Structure, wanted: Sequence[bool]) -> List[_BlockPlan]:
        """Per factor block, what its gradients need (decided before the C++ pass, so its raw
        residuals are evaluated on the solver's stream)."""
        out = []
        for block, (positions, weight_at) in zip(structure.factors, structure.value_index()):
            weight = weight_at is not None and wanted[weight_at]
            needed = tuple(i for i, pos in enumerate(positions) if wanted[pos])
            if block.module is not None:
                needed = tuple(i for i in needed if i in block.spec.data)
            named = ({n: p for n, p in block.module.named_parameters() if p.requires_grad}
                     if block.module is not None else {})
            exact = (_JACOBIAN_TERM and bool(needed or named) and block.set.loss is None
                     and block.set.constraint is None)
            out.append(_BlockPlan(needed, named, weight, exact, weight or exact))
        return out

    def __call__(self, structure: Structure, plan: List["_BlockPlan"], rbars: List[torch.Tensor],
                 constant: List[Optional[torch.Tensor]], lambdas: List[torch.Tensor],
                 wanted: Sequence[bool], params: Sequence[torch.Tensor]
                 ) -> Tuple[List[Optional[torch.Tensor]], List[torch.Tensor]]:
        """Gradients of the values ``wanted`` (``Problem.values()`` order; None for the others)
        and of ``params``, from the C++ pass's residual cotangents r̄ = -Jλ, constant-state
        gradients and adjoints λ (per state set). Free states' rows get zero (the solution does
        not depend on the initial guess).

        dL/dθ = -λᵀ ∂(∇F)/∂θ with ∇F = Σ Jᵀ r: the part through the residuals' values is
        Σ r̄ · ∂r/∂θ; the part through the Jacobians, -Σ r · ∂(Jλ)/∂θ, is added for factors
        without a robust loss or constraint (one JVP along λ in the same compiled function).
        It vanishes at zero residual, and is what makes the gradient exact for any residual up
        to the Gauss-Newton H of λ."""
        grads: List[Optional[torch.Tensor]] = [None] * len(wanted)
        for k, (block, g) in enumerate(zip(structure.states, constant)):
            if wanted[k]:
                grads[k] = (block.kind.to_ambient(block.buffer, g) if g is not None
                            else torch.zeros_like(block.buffer))
        param_grads = [torch.zeros_like(p) for p in params]
        index = {id(p): i for i, p in enumerate(params)}
        for block, bp, rbar, (positions, weight_at) in zip(structure.factors, plan, rbars,
                                                           structure.value_index()):
            raw = block.raw                    # evaluated by the engine where bp.raw
            if bp.weight:
                # dL/dw = -λᵀ ∂(∇F)/∂w with ∇F = Σ w² J_rᵀ r: 2 w (J_r λ)ᵀ r = 2 r̄ · r, r̄ = -J λ
                # the cotangent of w r. Exact at any residual: w scales the Jacobian too.
                grads[weight_at] = 2 * (rbar * raw).sum(-1)
            needed, named, exact = bp.needed, bp.named, bp.exact
            if not needed and not named:
                continue
            if block.module is None and block.reference is None:
                raise NotImplementedError(
                    f"pycunls.torch: the data {[block.set.data[i] for i in needed]} of "
                    f"{block.set.factor!r} has no gradient (a built-in factor without a PyTorch "
                    "reference residual). Fix: pass it without requires_grad, model the "
                    "parameter as a fixed state, or write the factor as a pycunls.torch.Factor.")
            w = block.weight[:, None] if block.weight is not None else None
            if w is not None:
                rbar = rbar * w                              # the cotangent of r
            r0, r1 = block.spec.rows if block.module is not None else (0, rbar.shape[1])
            rbar = rbar[:, r0:r1].contiguous()
            slots = block.spec.reads if block.module is not None else range(len(block.set.slots))
            states = [structure.factor_states(block)[k] for k in slots]
            lam = rw = None
            if exact:
                lam = [structure.slot_values(block, k, lambdas) for k in slots]
                rw = raw[:, r0:r1] if w is None else (w * w) * raw[:, r0:r1]
                rw = rw.contiguous()
            fn = self._function((block.set.ident(), needed, exact),
                                lambda: _gradient_fn(block, structure, needed, exact))
            # Bucketed item counts (few compiled shapes across batch structures): padding rows
            # repeat real items and get zero cotangents, so they add nothing.
            n = rbar.shape[0]
            pad = _padding(n, rbar.device)
            data = block.data
            if pad is not None:
                states, data = [x[pad] for x in states], [d[pad] for d in data]
                rbar = _zero_tail(rbar[pad], n)
                if exact:
                    lam, rw = [x[pad] for x in lam], _zero_tail(rw[pad], n)
            g_params, *g_data = fn(named, states, data, rbar, lam, rw)
            g_data = [g[:n] for g in g_data]
            for n, g in g_params.items():
                j = index.get(id(named[n]))
                if j is not None:
                    param_grads[j] = param_grads[j] + g
            for i, g in zip(needed, g_data):
                grads[positions[i]] = g
        return grads, param_grads

    def _function(self, key, build: Callable[[], _VjpFn]) -> _VjpFn:
        fn = self._fns.get(key)
        if fn is None:
            fn = build()
            if self.compile:
                fn = compiled(fn, f"gradient_{len(self._fns)}")
            self._fns[key] = fn
        return fn


@dataclasses.dataclass
class _BlockPlan:
    """What one factor block's gradients need."""
    needed: Tuple[int, ...]                 # data arrays differentiated
    named: Dict[str, torch.Tensor]          # module parameters differentiated
    weight: bool                            # its weights differentiated
    exact: bool                             # with the Jacobian term
    raw: bool                               # needs its raw residuals


def _padding(n: int, device) -> Optional[torch.Tensor]:
    """Row indices padding n items to bucket(n), or None."""
    m = bucket(n)
    return torch.arange(m, device=device) % n if m > n else None


def _zero_tail(x: torch.Tensor, n: int) -> torch.Tensor:
    x = x.clone()
    x[n:] = 0
    return x


def _gradient_fn(block: FactorBlock, structure: Structure, needed: Tuple[int, ...],
                 exact: bool) -> _VjpFn:
    """(parameters, states, data, r̄, λ, w² r) -> (parameter gradients, *gradients of the data
    arrays ``needed``) of Σ c · r̄ - Σ w² r · (J_c λ), c the residual PyTorch evaluates (a
    module's, or a built-in's reference residual) and J_c its state Jacobian (the second term
    only when ``exact``)."""
    module = block.module
    if module is not None:
        spec = block.spec
        buffers = dict(module.named_buffers())
        kinds = [spec.slots[k] for k in spec.reads]

        def residual(p, states, data):
            inputs = list(states) + [data[i] for i in spec.data]
            return torch.func.functional_call(module, {**p, **buffers}, tuple(inputs))
    else:
        reference = block.reference
        kinds = [structure.states[structure.slot_index(block, k)].kind
                 for k in range(len(block.set.slots))]

        def residual(p, states, data):
            return reference(*states, *data)

    def fn(params, states, data, rbar, lam, rw):
        def objective(p, *wrt):
            args = list(data)
            for i, d in zip(needed, wrt):
                args[i] = d
            if not exact:
                return (residual(p, states, args) * rbar).sum()

            def moved(*deltas):
                return residual(p, [kind.plus(x, d) for kind, x, d in zip(kinds, states, deltas)],
                                args)

            zeros = tuple(x.new_zeros(x.shape[0], kind.tangent) for kind, x in zip(kinds, states))
            c, jl = torch.func.jvp(moved, zeros, tuple(lam))
            return (c * rbar).sum() - (jl * rw).sum()

        return torch.func.grad(objective, argnums=tuple(range(1 + len(needed))))(
            params, *[data[i] for i in needed])

    return fn
