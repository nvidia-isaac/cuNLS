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

"""The solver as a differentiable layer: :class:`Solver` (an ``nn.Module``) solves a
:class:`~pycunls.torch.Problem` and returns a :class:`Solution`.

Inside, one :class:`_Engine` per problem structure (an LRU cache): the structure's cuNLS problem,
its minimizer and its :class:`pycunls.SolutionGradient`, set up once and reused by every batch of
that structure. The solve and its backward pass are ``torch.library`` custom ops."""

from __future__ import annotations

import collections
import contextlib
import warnings
import weakref
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np
import torch

from .. import _pycunls_core as _core
from ..builder import make_solver
from ._evaluation import Linearizer, TorchFactorBatch
from ._gradients import GradientMap
from ._problem import Problem
from ._states import States
from ._structure import Structure


class Solution:
    """The solution of a :class:`~pycunls.torch.Problem`, by state set: index it with the handle
    ``add_state`` returned (or the set's name).

    ``sol[x]`` is ``[count, *shape]`` for a single problem and ``[B, count, *shape]`` for a
    batch, count the largest: instances with fewer states are padded with zeros, and
    :meth:`mask` tells the real rows. :meth:`split` gives one tensor per instance, :meth:`flat`
    all states in a row (with :meth:`counts` / :meth:`instance_index`)."""

    def __init__(self, problem: Problem, flats: Sequence[torch.Tensor]):
        self._problem = problem
        self._flat = {s.name: x for s, x in zip(problem.state_sets, flats)}

    def flat(self, states: Union[States, str]) -> torch.Tensor:
        """All instances' states, ``[total, *shape]`` (instance by instance)."""
        return self._flat[self._problem.state_set(states).name]

    def instance_index(self, states: Union[States, str]) -> torch.Tensor:
        """The instance of every row of :meth:`flat`, ``[total]`` (int64)."""
        counts = self.counts(states)
        return torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)

    def counts(self, states: Union[States, str]) -> torch.Tensor:
        """The number of states of every instance, ``[B]`` (int64): e.g. the last state of each
        instance is ``sol.flat(x)[sol.counts(x).cumsum(0) - 1]``."""
        return torch.as_tensor(self._problem.state_set(states).counts(),
                               device=self.flat(states).device)

    def padded(self, states: Union[States, str], fill: float = 0.0):
        """``(values [B, max count, *shape], mask [B, max count])``: every instance's states,
        padded with ``fill`` (mask False) to the largest count. Differentiable."""
        x, counts = self.flat(states), self.counts(states)
        instance = torch.repeat_interleave(torch.arange(len(counts), device=x.device), counts)
        position = torch.arange(len(x), device=x.device) - (counts.cumsum(0) - counts)[instance]
        size = int(counts.max()) if len(counts) else 0
        out = x.new_full((len(counts), size) + tuple(x.shape[1:]), fill)
        out = out.index_put((instance, position), x)
        mask = torch.zeros(len(counts), size, dtype=torch.bool, device=x.device)
        mask[instance, position] = True
        return out, mask

    def split(self, states: Union[States, str]) -> List[torch.Tensor]:
        """One ``[count_b, *shape]`` tensor per instance."""
        return list(torch.split(self.flat(states),
                                self._problem.state_set(states).counts().tolist()))

    def __getitem__(self, states: Union[States, str]) -> torch.Tensor:
        s = self._problem.state_set(states)
        x = self.flat(states)
        if not self._problem.batched:
            return x
        counts = s.counts()
        if (counts == counts[0]).all():
            return x.view((len(counts), int(counts[0])) + s.kind.shape)
        return self.padded(states)[0]

    def mask(self, states: Union[States, str]) -> torch.Tensor:
        """``[B, max count]`` bool: the real rows of ``sol[x]``."""
        counts = self._problem.state_set(states).counts()
        return torch.as_tensor(np.arange(counts.max())[None, :] < counts[:, None],
                               device=self.flat(states).device)

    def __repr__(self) -> str:
        return f"Solution({list(self._flat)})"


class Solver(torch.nn.Module):
    """Solves :class:`~pycunls.torch.Problem` s as a differentiable layer: an ``nn.Module`` you
    make a submodule of your model like any layer. It holds no parameters; the
    :class:`~pycunls.torch.Factor` s you build problems with do.

    ``solver(problem)`` solves every instance and returns a :class:`Solution`. Gradients flow
    to the tensors the problem was built from (factor data, fixed states' values) and to the
    parameters of its factors, by implicit differentiation at the solution (one extra linear
    solve). The initial values of free states get zero gradients: the solution does not depend
    on them.

    Each problem structure (state counts, connections, fixed states; not the values) is set up
    once and cached (``max_structures``, least recently used out first): a batch of a structure
    seen before costs only its solve, and the setup of a new batch analyzes each distinct
    instance structure once.

    With ``iterations`` (a fixed budget, nothing read back) a training step whose structures
    are set up can be captured in a CUDA graph.

    Args:
        method: ``"lm"`` (Levenberg-Marquardt) or ``"gn"`` (Gauss-Newton). Bounds and
            constraints are solved by the augmented Lagrangian around Levenberg-Marquardt.
        iterations: A fixed iteration budget (real time: no read-back, capturable). None:
            iterate to convergence (``max_num_iterations`` and the tolerances in ``options``).
        linear_solver: A ``pycunls.SparseLinearSolverType`` name; default
            ``"BlockSparseCholesky"``. ``"BlockTridiagonal"`` is faster on trajectories: state
            i of every set is in time stage i, and factors may connect only the same or
            adjacent stages (``x[:-1]``, ``u``, ``x[1:]``).
        backward_damping: μ of the backward pass's (H + μ diag H) λ = x̄: 0 (default) gives the
            exact gradient, a small positive value a gradient for problems with a gauge freedom
            no fixed state removes (at the cost of a bias).
        compile: ``torch.compile`` the PyTorch factors' residuals, Jacobians and VJPs.
        record: Record each PyTorch factor evaluation of a reused structure as a CUDA graph
            that the solver replays without calling Python.
        max_structures: Structures kept set up.
        **options: Minimizer options by name (``max_num_iterations``, ``cost_tolerance``,
            ``initial_lambda``, ``max_outer_iterations``, ...).
    """

    def __init__(self, method: str = "lm", *, iterations: Optional[int] = None,
                 linear_solver: Optional[str] = None, backward_damping: float = 0.0,
                 compile: bool = True, record: bool = True, max_structures: int = 8,
                 **options: Any):
        super().__init__()
        if iterations is not None:
            options.update(max_num_iterations=int(iterations), real_time=True)
        if linear_solver is not None:
            options["sparse_linear_solver_type"] = getattr(_core.SparseLinearSolverType,
                                                           linear_solver)
        self.method, self.options = method, options
        self.backward_damping, self.compile, self.record = backward_damping, compile, record
        self.max_structures = int(max_structures)
        self._engines: "collections.OrderedDict[tuple, _Engine]" = collections.OrderedDict()
        self._linearizers: Dict[tuple, Linearizer] = {}
        self._gradients = GradientMap(compile)
        self._stream = _SolverStream()
        self._last: Optional[_Engine] = None
        self._last_modules: List[tuple] = []
        self._warned = False

    @property
    def summary(self):
        """The last solve's summary (``MinimizerSummary`` or the augmented Lagrangian's)."""
        return self._last.summary if self._last is not None else None

    @property
    def backward_summary(self):
        """The last backward pass's ``BackwardSummary``."""
        return self._last.backward_summary if self._last is not None else None

    @property
    def num_structures(self) -> int:
        """Structures set up (cached)."""
        return len(self._engines)

    @torch.compiler.disable   # a graph break: the setup is Python, the solve an opaque op
    def forward(self, problem: Problem) -> Solution:
        if not isinstance(problem, Problem):
            raise TypeError(f"Solver: expected a pycunls.torch.Problem, got "
                            f"{type(problem).__name__}.")
        engine = self._engine(problem)
        engine.bounds = problem.bounds()      # loaded with the values (not differentiated)
        params = [p for m in engine.structure.modules() for p in m.parameters()
                  if p.requires_grad]
        flats = _solve_op(engine.id, problem.values(), params)
        return Solution(problem, flats)

    def extra_repr(self) -> str:
        return f"method={self.method!r}, options={self.options}"

    def _engine(self, problem: Problem) -> "_Engine":
        key = problem.structure_key()
        engine = self._engines.get(key)
        modules = [(type(m), id(m)) for m in problem.modules()]
        if engine is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Solver: a problem structure not set up yet, inside a CUDA graph capture "
                    "(the setup synchronizes). Fix: run the step once with this structure "
                    "before capturing it.")
            self._warn_new_modules(modules)
            stages = self.options.get("sparse_linear_solver_type") == \
                _core.SparseLinearSolverType.BlockTridiagonal
            engine = _Engine(Structure(problem, self._linearizers, self.compile, stages), self)
            self._engines[key] = engine
            while len(self._engines) > self.max_structures:
                self._engines.popitem(last=False)
        else:
            self._engines.move_to_end(key)
            if self.record:
                engine.enable_recording()
        self._last, self._last_modules = engine, modules
        return engine

    def _warn_new_modules(self, modules: List[tuple]) -> None:
        """Warns once when a new structure differs from the last only by new instances of the
        same Factor classes: factors created in every forward pass make every call a new
        structure (a setup per call)."""
        last = self._last_modules
        if (self._warned or not modules or len(modules) != len(last)
                or [t for t, _ in modules] != [t for t, _ in last]
                or any(i == j for (_, i), (_, j) in zip(modules, last))):
            return
        self._warned = True
        warnings.warn("pycunls.torch.Solver: the problem uses new instances of the same Factor "
                      f"classes ({sorted({t.__name__ for t, _ in modules})}) as the last call, so "
                      "it is set up again. Fix: create factors once (e.g. as submodules in "
                      "__init__) and reuse them.", stacklevel=4)


class _SolverStream:
    """The solver's CUDA stream, joined to PyTorch's current stream: fork and join by events,
    so solver work is ordered with the caller's and can be captured into the caller's graph.
    (PyTorch's default stream is the legacy null stream, which cuNLS does not take.) A blocking
    stream: work cuNLS leaves on the legacy stream stays ordered with it."""

    def __init__(self):
        self.core = _core.CudaStream()
        self.torch = torch.cuda.ExternalStream(self.core.get_stream())
        self._fork, self._join = torch.cuda.Event(), torch.cuda.Event()

    @contextlib.contextmanager
    def joined(self) -> Iterator[None]:
        caller = torch.cuda.current_stream()
        self._fork.record(caller)
        self.torch.wait_event(self._fork)
        with torch.cuda.stream(self.torch):
            yield
        self._join.record(self.torch)
        caller.wait_event(self._join)


class _Engine:
    """One structure's solve and backward pass: its :class:`Structure`, minimizer and
    ``SolutionGradient`` (set up on first use), on the solver's stream."""

    def __init__(self, structure: Structure, solver: Solver):
        self.structure = structure
        self.minimizer = make_solver(solver.method, structure.constrained, dict(solver.options),
                                     "Solver")
        self.gradient = _core.SolutionGradient(self.minimizer, damping=solver.backward_damping)
        self.stream, self.gradients = solver._stream, solver._gradients
        self.summary: Any = None
        self.backward_summary: Any = None
        self.bounds: List[Optional[tuple]] = []   # the next solve's bounds (Problem.bounds())
        self.solution_shapes = [tuple(b.values.shape) for b in structure.states]
        self._initialized = False
        self.id = id(self)
        _ENGINES[self.id] = self

    def enable_recording(self) -> None:
        """Records the PyTorch factors' evaluations from now on (the structure is reused)."""
        for f in self.structure.factors:
            if isinstance(f.evaluated, TorchFactorBatch):
                f.evaluated.record = True

    def solve(self, values: List[torch.Tensor]) -> List[torch.Tensor]:
        core = self.structure.core
        with self.stream.joined():
            self.structure.load(values, self.stream.core, self.bounds)
            if not self._initialized:
                self.minimizer.initialize(self.stream.core, core)
                self._set_up_gradient()
                self._initialized = True
            self.summary = self.minimizer.minimize(self.stream.core, core)
        # Outputs are made on the caller's stream (after the join): PyTorch's allocator then
        # never reuses their memory on the solver's stream while the caller still reads them.
        return self.structure.solution()

    def backward(self, grads: List[torch.Tensor], wanted: Sequence[bool],
                 params: Sequence[torch.Tensor]):
        """dL/dx* (flat, per state set) -> (value gradients or None, parameter gradients)."""
        structure = self.structure
        plan = self.gradients.plan(structure, wanted)
        with self.stream.joined():
            for view, b, g in zip(self._xbar, structure.states, grads):
                view.copy_(b.kind.to_tangent(b.values, g).reshape(view.shape))
            self.backward_summary = self.gradient.backward(self.stream.core, structure.core)
            self.gradients.prepare(structure, plan, self.stream.core)
        # On the caller's stream (see solve), from the gradient's persistent buffers.
        return self.gradients(structure, plan, self._rbars, grads, self._lambda, wanted,
                              params)

    def _set_up_gradient(self) -> None:
        """Sizes the gradient's buffers and keeps tensor views of them."""
        gradient, blocks = self.gradient, self.structure.states
        gradient.initialize(self.stream.core, self.structure.core)
        self._xbar = [torch.from_dlpack(gradient.solution_cotangents(k))
                      for k in range(len(blocks))]
        self._rbars = [torch.from_dlpack(gradient.residual_cotangents(i))
                       for i in range(len(self.structure.factors))]
        self._lambda = [torch.from_dlpack(gradient.adjoints(k)) for k in range(len(blocks))]


# Engines by id: the custom ops' handle on their engine (an int is a valid op argument).
_ENGINES: "weakref.WeakValueDictionary[int, _Engine]" = weakref.WeakValueDictionary()


@torch.library.custom_op("pycunls::solve", mutates_args=())
def _solve_op(engine: int, values: List[torch.Tensor],
              params: List[torch.Tensor]) -> List[torch.Tensor]:
    return _ENGINES[engine].solve(values)


@_solve_op.register_fake
def _(engine, values, params):
    return [torch.empty(shape, dtype=torch.float32, device=values[0].device)
            for shape in _ENGINES[engine].solution_shapes]


@torch.library.custom_op("pycunls::solve_backward", mutates_args=())
def _solve_backward_op(engine: int, wanted: str, grads: List[torch.Tensor],
                       params: List[torch.Tensor]) -> List[torch.Tensor]:
    """The gradients of the wanted values (in order), then of ``params``."""
    mask = [c == "1" for c in wanted]
    g_values, g_params = _ENGINES[engine].backward(grads, mask, params)
    return [g for g, w in zip(g_values, mask) if w] + g_params


@_solve_backward_op.register_fake
def _(engine, wanted, grads, params):
    shapes = _ENGINES[engine].structure.value_shapes
    return ([torch.empty(s, dtype=torch.float32, device=grads[0].device)
             for s, w in zip(shapes, wanted) if w == "1"]
            + [torch.empty_like(p) for p in params])


def _setup_context(ctx, inputs, output):
    engine, values, params = inputs
    ctx.engine = _ENGINES[engine]           # outlives the solver's cache while the graph lives
    ctx.wanted = "".join("1" if v.requires_grad else "0" for v in values)
    ctx.save_for_backward(*params)


def _backward(ctx, grads):
    engine = ctx.engine
    grads = [g if g is not None else torch.zeros(shape, dtype=torch.float32,
                                                 device=engine.structure.device)
             for g, shape in zip(grads, engine.solution_shapes)]
    out = _solve_backward_op(engine.id, ctx.wanted, grads, list(ctx.saved_tensors))
    it = iter(out)
    g_values = [next(it) if w == "1" else None for w in ctx.wanted]
    return None, g_values, list(it)


_solve_op.register_autograd(_backward, setup_context=_setup_context)
