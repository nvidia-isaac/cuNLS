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

"""The solve as a PyTorch layer: :class:`SolveLayer` and its two custom ops."""

from __future__ import annotations

import weakref
from typing import List, Optional

import torch

from .. import _pycunls_core as _core
from ._batched import BatchedProblem
from ._gradients import GradientMap
from ._problem import Problem
from ._solver import Solver


class Solution(dict):
    """The solved states, ``{name: [B, count, *shape]}``; also as attributes (``sol.pose``)."""

    def __getattr__(self, name: str) -> torch.Tensor:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"no state named {name!r} (states: {list(self)})") from None


class SolveLayer(torch.nn.Module):
    """A :class:`Problem` solved for a batch of instances, as a differentiable layer.

    ``layer(**inputs)`` takes new values for any of the problem's named states (initial values;
    fixed states' values) and data arrays, shaped ``[B, rows, ...]`` or ``[rows, ...]`` (the same
    for every instance), solves every instance, and returns a :class:`Solution`. Gradients flow
    to every input and to the parameters of the problem's :class:`Factor` modules (registered as
    submodules: ``layer.parameters()`` lists them). The initial values of free states get zero
    gradients: the solution does not depend on them.

    The solve and its backward pass are opaque ``torch.library`` custom ops: ``torch.compile``
    compiles models that contain the layer, and with ``iterations`` (a fixed budget, nothing read
    back) a training step can be captured in a CUDA graph.

    Args:
        problem: The :class:`Problem` of one instance.
        batch_size: B, the number of instances (each one an independent subproblem).
        method: ``"lm"`` (Levenberg-Marquardt) or ``"gn"`` (Gauss-Newton). Bounds and
            constraints are solved by the augmented Lagrangian around Levenberg-Marquardt.
        iterations: A fixed iteration budget (real time: no read-back, capturable). None: iterate
            to convergence (``max_num_iterations`` and the tolerances in ``options``).
        linear_solver: A ``pycunls.SparseLinearSolverType`` name, e.g. ``"BlockTridiagonal"``
            for trajectories (needs ``stages`` on every state); default ``"BlockSparseCholesky"``.
        compile: ``torch.compile`` the PyTorch factors' residuals and Jacobians.
        record: Record each PyTorch factor evaluation once as a CUDA graph that C++ replays.
        backward_damping: μ of the backward pass's (H + μ diag H) λ = x̄: 0 (default) gives the
            exact gradient, a small positive value a gradient for problems with a gauge freedom
            no fixed state removes (at the cost of a bias).
        **options: Minimizer options by name (``max_num_iterations``, ``cost_tolerance``,
            ``initial_lambda``, ``max_outer_iterations``, ...).
    """

    def __init__(self, problem: Problem, batch_size: int, *, method: str = "lm",
                 iterations: Optional[int] = None, linear_solver: Optional[str] = None,
                 compile: bool = True, record: bool = True, backward_damping: float = 0.0,
                 **options):
        super().__init__()
        self.factors = torch.nn.ModuleList(problem.modules)
        device = torch.device("cuda", torch.cuda.current_device())
        self._batched = BatchedProblem(problem, batch_size, device, compile, record)
        if iterations is not None:
            options.update(max_num_iterations=int(iterations), real_time=True)
        if linear_solver is not None:
            options["sparse_linear_solver_type"] = getattr(_core.SparseLinearSolverType,
                                                           linear_solver)
        self._solver = Solver(self._batched, method, options, backward_damping)
        self._gradients = GradientMap(self._batched, compile)
        self.state_names = tuple(self._batched.states)
        _LAYERS[id(self)] = self

    @property
    def batch_size(self) -> int:
        return self._batched.batch_size

    @property
    def summary(self):
        """The last solve's summary (``MinimizerSummary`` or the augmented Lagrangian's)."""
        return self._solver.summary

    @property
    def backward_summary(self):
        """The last backward pass's ``BackwardSummary``."""
        return self._solver.backward_summary

    def forward(self, **inputs: torch.Tensor) -> Solution:
        valid = self.state_names + tuple(self._batched.data)
        unknown = [k for k in inputs if k not in valid]
        if unknown:
            raise TypeError(f"SolveLayer: unknown input(s) {unknown}. Valid names: states "
                            f"{list(self.state_names)}, data {list(self._batched.data)}.")
        names = tuple(inputs)
        outputs = _solve_op(id(self), ",".join(names), [inputs[k] for k in names],
                            list(self.parameters()))
        return Solution(zip(self.state_names, outputs))

    # -- the work of the custom ops -------------------------------------------------------------

    def _solve(self, names: List[str], inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        for name, value in zip(names, inputs):
            self._batched.assign(name, value)
        self._solver.solve()
        return list(self._batched.solution().values())

    def _backward(self, names: List[str], grads: List[torch.Tensor],
                  params: List[torch.Tensor]) -> List[torch.Tensor]:
        batched = self._batched
        cotangents = [g.reshape(b.buffer.shape) for g, b in zip(grads, batched.states.values())]
        rbars, constant = self._solver.backward(cotangents)
        g_in, g_params = self._gradients(rbars, constant, names, params)
        return [g_in[name].view(batched.shape(name)) for name in names] + g_params


# Layers by id: the custom ops' handle on their layer (an int is a valid op argument).
_LAYERS: "weakref.WeakValueDictionary[int, SolveLayer]" = weakref.WeakValueDictionary()


@torch.library.custom_op("pycunls::solve", mutates_args=())
def _solve_op(layer: int, names: str, inputs: List[torch.Tensor],
              params: List[torch.Tensor]) -> List[torch.Tensor]:
    return _LAYERS[layer]._solve(_split(names), inputs)


@_solve_op.register_fake
def _(layer, names, inputs, params):
    batched = _LAYERS[layer]._batched
    return [torch.empty(batched.shape(name), device=batched.device) for name in batched.states]


@torch.library.custom_op("pycunls::solve_backward", mutates_args=())
def _solve_backward_op(layer: int, names: str, grads: List[torch.Tensor],
                       params: List[torch.Tensor]) -> List[torch.Tensor]:
    return _LAYERS[layer]._backward(_split(names), grads, params)


@_solve_backward_op.register_fake
def _(layer, names, grads, params):
    batched = _LAYERS[layer]._batched
    return ([torch.empty(batched.shape(name), device=batched.device) for name in _split(names)]
            + [torch.empty_like(p) for p in params])


def _setup_context(ctx, inputs, output):
    ctx.layer, ctx.names = inputs[0], inputs[1]
    ctx.keep_alive = _LAYERS[inputs[0]]      # the layer outlives the graph that uses it
    ctx.shapes = [x.shape for x in inputs[2]]
    ctx.save_for_backward(*inputs[3])


def _backward(ctx, grads):
    layer = _LAYERS[ctx.layer]
    grads = [g if g is not None else torch.zeros(layer._batched.shape(name),
                                                 device=layer._batched.device)
             for g, name in zip(grads, layer.state_names)]
    out = _solve_backward_op(ctx.layer, ctx.names, grads, list(ctx.saved_tensors))
    n = len(ctx.shapes)
    # Inputs given once for every instance ([rows, ...]) get the sum over the batch.
    g_inputs = [g if len(shape) == g.dim() else g.sum(0) for g, shape in zip(out[:n], ctx.shapes)]
    return None, None, g_inputs, out[n:]


_solve_op.register_autograd(_backward, setup_context=_setup_context)


def _split(names: str) -> List[str]:
    return names.split(",") if names else []
