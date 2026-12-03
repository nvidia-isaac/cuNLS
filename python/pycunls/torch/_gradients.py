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

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ._evaluation import mark_items
from ._structure import FactorBlock, Structure

_VjpFn = Callable[..., Tuple[torch.Tensor, ...]]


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

    def __call__(self, structure: Structure, rbars: List[torch.Tensor],
                 constant: List[Optional[torch.Tensor]], wanted: Sequence[bool],
                 params: Sequence[torch.Tensor]
                 ) -> Tuple[List[Optional[torch.Tensor]], List[torch.Tensor]]:
        """Gradients of the values ``wanted`` (``Problem.values()`` order; None for the others)
        and of ``params``. Free states' rows get zero (the solution does not depend on the
        initial guess)."""
        grads: List[Optional[torch.Tensor]] = [None] * len(wanted)
        for k, (block, g) in enumerate(zip(structure.states, constant)):
            if wanted[k]:
                grads[k] = (block.kind.to_ambient(block.buffer, g) if g is not None
                            else torch.zeros_like(block.buffer))
        param_grads = [torch.zeros_like(p) for p in params]
        index = {id(p): i for i, p in enumerate(params)}
        for block, rbar, positions in zip(structure.factors, rbars, structure.value_index()):
            needed = tuple(i for i, pos in enumerate(positions) if wanted[pos])
            if block.module is not None:
                out = self._module(structure, block, rbar, needed, param_grads, index)
            elif needed:
                out = self._builtin(structure, block, rbar, needed)
            else:
                out = {}
            for i, g in out.items():
                grads[positions[i]] = g
        return grads, param_grads

    # -- built-in factors: VJP of the reference residual ----------------------------------------

    def _builtin(self, structure: Structure, block: FactorBlock, rbar: torch.Tensor,
                 needed: Tuple[int, ...]) -> Dict[int, torch.Tensor]:
        if block.reference is None:
            raise NotImplementedError(
                f"pycunls.torch: the data {[block.set.data[i] for i in needed]} of "
                f"{block.set.factor!r} has no gradient (a built-in factor without a PyTorch "
                "reference residual). Fix: pass it without requires_grad, model the parameter "
                "as a fixed state, or write the factor as a pycunls.torch.Factor.")
        fn = self._function((block.set.ident(), needed), lambda: _builtin_vjp(block, needed))
        states, rbar = structure.factor_states(block), rbar * block.set.weight
        mark_items(states + block.data + [rbar])
        out = fn(states, block.data, rbar)
        return dict(zip(needed, out))

    # -- PyTorch factors: VJP of the module ----------------------------------------------------

    def _module(self, structure: Structure, block: FactorBlock, rbar: torch.Tensor,
                needed: Tuple[int, ...], param_grads: List[torch.Tensor],
                index: Dict[int, int]) -> Dict[int, torch.Tensor]:
        needed = tuple(i for i in needed if i in block.spec.data)
        named = {n: p for n, p in block.module.named_parameters() if p.requires_grad}
        if not needed and not named:
            return {}
        fn = self._function((block.set.ident(), needed), lambda: _module_vjp(block, needed))
        r0, r1 = block.spec.rows
        states = structure.factor_states(block)
        rbar = (rbar[:, r0:r1] * block.set.weight).contiguous()
        mark_items(states + block.data + [rbar])
        g_params, g_data = fn(named, dict(block.module.named_buffers()), states, block.data, rbar)
        for n, g in g_params.items():
            j = index.get(id(named[n]))
            if j is not None:
                param_grads[j] = param_grads[j] + g
        return dict(zip(needed, g_data))

    def _function(self, key, build: Callable[[], _VjpFn]) -> _VjpFn:
        fn = self._fns.get(key)
        if fn is None:
            fn = build()
            if self.compile:
                fn = torch.compile(fn)
            self._fns[key] = fn
        return fn


def _builtin_vjp(block: FactorBlock, needed: Tuple[int, ...]) -> _VjpFn:
    """(states, data, r̄) -> gradients of the data arrays ``needed``."""
    reference = block.reference

    def vjp(states, data, rbar):
        def residual(*wrt):
            args = list(data)
            for i, d in zip(needed, wrt):
                args[i] = d
            return reference(*states, *args)

        r, pull = torch.func.vjp(residual, *[data[i] for i in needed])
        return pull(rbar.reshape(r.shape))

    return vjp


def _module_vjp(block: FactorBlock, needed: Tuple[int, ...]) -> _VjpFn:
    """(parameters, buffers, states, data, r̄) -> (parameter gradients, data gradients)."""
    module, spec = block.module, block.spec

    def vjp(params, buffers, states, data, rbar):
        def residual(p, *wrt):
            args = list(data)
            for i, d in zip(needed, wrt):
                args[i] = d
            inputs = [states[k] for k in spec.reads] + [args[i] for i in spec.data]
            return torch.func.functional_call(module, {**p, **buffers}, tuple(inputs))

        _, pull = torch.func.vjp(residual, params, *[data[i] for i in needed])
        g_params, *g_data = pull(rbar)
        return g_params, g_data

    return vjp
