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
gradients the C++ pass returns, to the gradients of the layer's inputs (data, state values) and
of the PyTorch factors' parameters, by ``torch.func`` VJPs of the factors' residuals."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ._batched import BatchedProblem, FactorBlock

_VjpFn = Callable[..., Tuple[torch.Tensor, ...]]


class GradientMap:
    """Maps the C++ backward pass's outputs to input and parameter gradients.

    One VJP function per factor batch and set of differentiated data arrays, built on first
    use and (with ``compile``) ``torch.compile``'d: the VJPs are many small kernels, so eager
    PyTorch would spend more time launching them than the solver spends differentiating.
    """

    def __init__(self, batched: BatchedProblem, compile: bool):
        self.batched, self.compile = batched, compile
        self._fns: Dict[Tuple[int, Tuple[int, ...]], _VjpFn] = {}

    def __call__(self, rbars: List[torch.Tensor], constant: List[Optional[torch.Tensor]],
                 names: Sequence[str], params: Sequence[torch.Tensor]
                 ) -> Tuple[Dict[str, torch.Tensor], List[torch.Tensor]]:
        """Gradients of the inputs ``names`` (buffer layouts, ``[B * rows, ...]``) and of
        ``params``. Free states' rows get zero (the solution does not depend on the initial
        guess); inputs no gradient reaches get zeros."""
        batched, wanted = self.batched, set(names)
        grads: Dict[str, torch.Tensor] = {}
        for (name, block), g in zip(batched.states.items(), constant):
            if name in wanted:
                grads[name] = (block.kind.to_ambient(block.buffer, g) if g is not None
                               else torch.zeros_like(block.buffer))
        param_grads = [torch.zeros_like(p) for p in params]
        index = {id(p): i for i, p in enumerate(params)}
        for k, (block, rbar) in enumerate(zip(batched.factors, rbars)):
            needed = tuple(i for i, name in enumerate(block.decl.data) if name in wanted)
            if block.module is not None:
                self._module(k, block, rbar, needed, grads, param_grads, index)
            elif needed:
                self._builtin(k, block, rbar, needed, grads)
        for name in names:
            if name not in grads:
                grads[name] = torch.zeros_like(batched.data[name])
        return grads, param_grads

    # -- built-in factors: VJP of the reference residual ----------------------------------------

    def _builtin(self, k: int, block: FactorBlock, rbar: torch.Tensor, needed: Tuple[int, ...],
                 grads: Dict[str, torch.Tensor]) -> None:
        if block.reference is None:
            raise NotImplementedError(
                f"SolveLayer: the data {[block.decl.data[i] for i in needed]} of "
                f"{block.decl.factor.__name__} has no gradient (a built-in factor without a "
                "PyTorch reference residual). Fix: pass it without requires_grad, model the "
                "parameter as a fixed state, or write the factor as a pycunls.torch.Factor.")
        fn = self._function((k, needed), lambda: _builtin_vjp(block, needed))
        data = [self.batched.data[name] for name in block.decl.data]
        out = fn(self.batched.factor_states(block), data, rbar * block.decl.weight)
        for i, g in zip(needed, out):
            grads[block.decl.data[i]] = g

    # -- PyTorch factors: VJP of the module ----------------------------------------------------

    def _module(self, k: int, block: FactorBlock, rbar: torch.Tensor, needed: Tuple[int, ...],
                grads: Dict[str, torch.Tensor], param_grads: List[torch.Tensor],
                index: Dict[int, int]) -> None:
        needed = tuple(i for i in needed if i in block.spec.data)
        named = {n: p for n, p in block.module.named_parameters() if p.requires_grad}
        if not needed and not named:
            return
        fn = self._function((k, needed), lambda: _module_vjp(block, needed))
        data = [self.batched.data[name] for name in block.decl.data]
        r0, r1 = block.spec.rows
        g_params, g_data = fn(named, dict(block.module.named_buffers()),
                              self.batched.factor_states(block), data,
                              (rbar[:, r0:r1] * block.decl.weight).contiguous())
        for i, g in zip(needed, g_data):
            grads[block.decl.data[i]] = g
        for n, g in g_params.items():
            j = index.get(id(named[n]))
            if j is not None:
                param_grads[j] = param_grads[j] + g

    def _function(self, key, build: Callable[[], _VjpFn]) -> _VjpFn:
        fn = self._fns.get(key)
        if fn is None:
            fn = build()
            if self.compile:
                fn = torch.compile(fn, dynamic=False)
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
