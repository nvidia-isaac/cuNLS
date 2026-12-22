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
its minimizer and its ``pycunls.SolutionGradient``, set up once and reused by every batch of
that structure. The solve and its backward pass are ``torch.library`` custom ops."""

from __future__ import annotations

import collections
import contextlib
import itertools
import warnings
import weakref
from typing import Any, Dict, Iterator, List, Optional, Union

import numpy as np
import torch
import warp as wp

from .. import _pycunls_core as _core
from ..builder import make_solver
from ._evaluation import Linearizer
from ._gradients import GradientMap
from ._kinds import Articulation
from ._problem import Problem, States, device_ints
from ._structure import Structure, _device_view


class Solution:
    """The solution of a :class:`~pycunls.torch.Problem`, by state set: index it with the handle
    ``add_state`` returned (or the set's name).

    ``sol[x]`` is a value of the states' kind (an :class:`SE3`, a tensor for :class:`Vector`
    states, an :class:`ArticulationValue`) of batch shape ``[count]`` for a single problem and
    ``[B, count]`` for a batch, count the largest: instances with fewer states are padded (with
    identities) and :meth:`mask` tells the real rows. :meth:`split` gives one value per instance,
    :meth:`flat` all states in a row (with :meth:`counts` / :meth:`instance_index`)."""

    def __init__(self, problem: Problem, flats: List[torch.Tensor]):
        self._problem = problem
        self._flat = {s.name: x for s, x in zip(problem.state_sets, flats)}

    def _wrap(self, states, t: torch.Tensor):
        return self._problem.state_set(states).kind.wrap(t)

    def flat(self, states: Union[States, str]):
        """All instances' states, batch shape ``[total]`` (instance by instance)."""
        return self._wrap(states, self._flat[self._problem.state_set(states).name])

    def instance_index(self, states: Union[States, str]) -> torch.Tensor:
        """The instance of every row of :meth:`flat`, ``[total]`` (int64)."""
        counts = self._problem.state_set(states).counts()
        return device_ints(np.repeat(np.arange(len(counts)), counts),
                           ("instance", counts.tobytes()))

    def counts(self, states: Union[States, str]) -> torch.Tensor:
        """The number of states of every instance, ``[B]`` (int64)."""
        counts = self._problem.state_set(states).counts()
        return device_ints(counts, ("counts", counts.tobytes()))

    def padded(self, states: Union[States, str]):
        """``(values of batch shape [B, max count], mask [B, max count])``: every instance's
        states, padded with identities (mask False) to the largest count. Differentiable; no
        host synchronization (capturable once the layout was seen)."""
        s = self._problem.state_set(states)
        x, counts = self._flat[s.name], s.counts()
        size = int(counts.max()) if len(counts) else 0
        where = device_ints(np.flatnonzero(np.arange(size)[None, :] < counts[:, None]),
                            ("padded", counts.tobytes()))
        fill = _identity_rows(s.kind, len(counts) * size, x)
        out = fill.index_copy(0, where, x).reshape((len(counts), size) + tuple(x.shape[1:]))
        return s.kind.wrap(out), self.mask(states)

    def split(self, states: Union[States, str]) -> list:
        """One value per instance (batch shape ``[count_b]``)."""
        s = self._problem.state_set(states)
        parts = torch.split(self._flat[s.name], s.counts().tolist())
        return [s.kind.wrap(p) for p in parts]

    def __getitem__(self, states: Union[States, str]):
        s = self._problem.state_set(states)
        x = self._flat[s.name]
        if not self._problem.batched:
            return s.kind.wrap(x)
        counts = s.counts()
        if (counts == counts[0]).all():
            return s.kind.wrap(x.view((len(counts), int(counts[0])) + tuple(x.shape[1:])))
        return self.padded(states)[0]

    def mask(self, states: Union[States, str]) -> torch.Tensor:
        """``[B, max count]`` bool: the real rows of ``sol[x]``."""
        counts = self._problem.state_set(states).counts()
        size = int(counts.max()) if len(counts) else 0
        mask = np.arange(size)[None, :] < counts[:, None]
        return device_ints(mask.reshape(-1), ("mask", counts.tobytes())).view(
            len(counts), size).bool()

    def __repr__(self) -> str:
        return f"Solution({list(self._flat)})"


def _identity_rows(kind, n: int, like: torch.Tensor) -> torch.Tensor:
    """``n`` identity elements in the evaluation form (zeros where the kind has no identity in
    that form, e.g. an articulation's storage row)."""
    if tuple(like.shape[1:]) == kind.shape:
        return kind.identity(n, like.device).to(like.dtype)
    return like.new_zeros((n,) + tuple(like.shape[1:]))


#: Default stopping rule of a converging differentiable solve (see Solver).
_CONVERGED = dict(max_num_iterations=100, cost_tolerance=1e-10, state_tolerance=1e-10,
                  relative_reduction_tolerance=1e-8)


class Solver(torch.nn.Module):
    """Solves :class:`~pycunls.torch.Problem` s as a differentiable layer: an ``nn.Module`` you
    make a submodule of your model like any layer. It holds no parameters; the
    :class:`~pycunls.torch.Factor` s you build problems with do.

    ``solver(problem)`` solves every instance and returns a :class:`Solution`. Gradients flow
    to the tensors the problem was built from (factor data, weights, fixed states' values) and
    to the parameters of its factors, by implicit differentiation at the solution (one extra
    linear solve with the Gauss-Newton matrix of the solve). The initial values of free states
    get zero gradients: the solution does not depend on them.

    Each problem structure (state counts, connections, fixed states; not the values) is set up
    once and cached (``max_structures``, least recently used out first): a batch of a structure
    seen before costs only its solve.

    With ``iterations`` (a fixed budget, nothing read back) a training step whose structures
    are set up can be captured in a CUDA graph, except problems with constraints
    (``add_constraint``: their solve reads its status back; bounds alone are fine).

    The backward pass evaluates the factors again: change a factor (its mode, a number or
    another attribute) after ``backward()``, not between the solve and it (an error).

    Args:
        method: ``"lm"`` (Levenberg-Marquardt, default) or ``"gn"`` (Gauss-Newton). Problems
            with bounds or constraints are solved by the augmented Lagrangian around
            Levenberg-Marquardt (also ``"al"``).
        iterations: A fixed iteration budget (real time: no read-back; capturable
            without constraints). None:
            iterate to convergence: by default at most 100 iterations, cost and squared-step
            tolerances 1e-10, relative reduction 1e-8 (tighter than a plain solve's: gradients
            are those of a stationary point); override them in ``options``.
        linear_solver: A ``pycunls.SparseLinearSolverType`` name; default
            ``"BlockSparseCholesky"``. ``"BlockTridiagonal"`` is faster on trajectories: state
            i of every set is in time stage i, and factors may connect only the same or
            adjacent stages (``x[:-1]``, ``u``, ``x[1:]``).
        backward_damping: μ of the backward pass's (H + μ diag H) λ = x̄: 0 (default) gives the
            exact gradient, a small positive value a gradient for problems with a gauge freedom
            no fixed state removes (at the cost of a bias).
        compile: ``torch.compile`` the factors' residuals, Jacobians and gradients.
        record: Record each factor evaluation of a reused structure as a CUDA graph that the
            solver replays without calling Python.
        max_structures: Structures kept set up.
        **options: Minimizer options by name (``max_num_iterations``, ``cost_tolerance``,
            ``initial_lambda``, ``max_outer_iterations``, ...).
    """

    def __init__(self, method: str = "lm", *, iterations: Optional[int] = None,
                 linear_solver: Optional[str] = None, backward_damping: float = 0.0,
                 compile: bool = True, record: bool = True, max_structures: int = 8,
                 **options: Any):
        super().__init__()
        if method not in ("lm", "gn", "al"):
            raise ValueError(f"pycunls.torch.Solver: method must be 'lm', 'gn' or 'al' (got "
                             f"{method!r}). Fix: use 'lm' (SQP and RANSAC have no backward "
                             "pass).")
        if iterations is not None:
            options.update(max_num_iterations=int(iterations), real_time=True)
        else:
            # A gradient is taken at the solution: converge further than a plain solve does
            # (the C++ defaults stop at a cost of 1e-6, x = 0.999 for a target of 1).
            for key, value in _CONVERGED.items():
                if method != "gn" or key != "relative_reduction_tolerance":
                    options.setdefault(key, value)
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
        self._backward = _LastBackward()
        self._last: Optional[_Engine] = None
        self._last_modules: List[tuple] = []
        self._warned = False

    @property
    def summary(self):
        """The last solve's ``MinimizerSummary``."""
        return self._last.summary if self._last is not None else None

    @property
    def backward_summary(self):
        """The ``BackwardSummary`` of the last backward pass through this solver (of whichever
        solve it was). With ``iterations`` nothing is read back: its status is
        ``NotDetermined``, not a check that the solve converged."""
        return self._backward.summary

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
        values = problem.values()
        if torch.is_grad_enabled() and any(
                isinstance(b.kind, Articulation) and b.has_constants and v.requires_grad
                for b, v in zip(engine.structure.states, values)):
            # Raises, now and not in backward(), if a factor reads them.
            self._gradients.plan(engine.structure, [v.requires_grad for v in values])
        flats = _solve_op(engine.id, values, params)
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
        try:
            with torch.cuda.stream(self.torch):
                yield
        finally:            # also after an error: the caller may reuse the buffers
            self._join.record(self.torch)
            caller.wait_event(self._join)


class _LastBackward:
    """The outcome of a solver's last backward pass, shared by its engines (a backward pass may
    run through an engine the solver no longer caches)."""
    summary: Any = None


_TOKENS = itertools.count(1)


class _Engine:
    """One structure's solve and backward pass: its :class:`Structure`, minimizer and
    ``SolutionGradient`` (set up on first use), on the solver's stream."""

    def __init__(self, structure: Structure, solver: Solver):
        self.structure = structure
        self.minimizer = make_solver(solver.method, structure.constrained, dict(solver.options),
                                     "Solver")
        self.gradient = _core.SolutionGradient(self.minimizer, damping=solver.backward_damping)
        self.stream, self.gradients = solver._stream, solver._gradients
        self.last_backward = solver._backward
        self.real_time = bool(solver.options.get("real_time"))
        self.summary: Any = None
        self.bounds: List[Optional[tuple]] = []   # the next solve's bounds (Problem.bounds())
        self.solution_shapes = [tuple(b.values.shape) for b in structure.states]
        #: The solve whose states and data the buffers hold (backward checks it); 0: none, e.g.
        #: after a solve that raised.
        self.token = 0
        #: Whether a solve was captured in a CUDA graph: a replay writes the buffers without
        #: Python, so the token does not tell.
        self.captured = False
        self._initialized = False
        self.id = id(self)
        _ENGINES[self.id] = self

    def enable_recording(self) -> None:
        """Records the factors' evaluations from now on (the structure is reused)."""
        for f in self.structure.factors:
            f.evaluated.record = True

    def solve(self, values: List[torch.Tensor]) -> List[torch.Tensor]:
        core = self.structure.core
        self.structure.check_modules()        # recorded evaluations of changed modules go
        self.token = 0                        # until this solve completes
        self.captured |= torch.cuda.is_current_stream_capturing()
        with self.stream.joined():
            self.structure.load(values, self.stream.core, self.bounds)
            if not self._initialized:
                self.minimizer.initialize(self.stream.core, core)
                self._set_up_gradient()
                self._initialized = True
            self.summary = self.minimizer.minimize(self.stream.core, core)
        self.token = next(_TOKENS)
        # Outputs are made on the caller's stream (after the join): PyTorch's allocator then
        # never reuses their memory on the solver's stream while the caller still reads them.
        return self.structure.solution()

    def restore(self, values: List[torch.Tensor], solution: List[torch.Tensor],
                bounds: List[Optional[tuple]], constraint_state: List[torch.Tensor],
                reasons: Optional[torch.Tensor], token: int) -> None:
        """Puts a past solve's data, bounds, solution, constraint multipliers and termination
        reasons back into the buffers (another solve of this structure ran since): the backward
        pass linearizes at them."""
        self.token = 0
        with self.stream.joined():
            self.structure.load(values, self.stream.core, bounds)
            for b, x in zip(self.structure.states, solution):
                user = x if tuple(x.shape[1:]) == b.kind.shape else x[:, :b.kind.shape[0]]
                b.kind.load(b.batch, b.buffer, user, self.stream.core)
            self.structure.load_constraint_state(constraint_state)
            if reasons is not None:
                self._reasons().copy_(reasons)
        self.token = token

    def _reasons(self) -> torch.Tensor:
        """A view of the minimizer's ``TerminationReason`` per instance (the backward status)."""
        return _device_view(self.minimizer.subproblem_termination_reasons_ptr,
                            self.structure.num_instances, wp.int32)

    def termination_reasons(self) -> Optional[torch.Tensor]:
        """A copy of the last solve's reasons; None in real time (they are not determined)."""
        return None if self.real_time else self._reasons().clone()

    def backward(self, grads: List[torch.Tensor], wanted: List[bool],
                 params: List[torch.Tensor]):
        """dL/dx* (evaluation form, per state set) -> (value gradients or None, parameter
        gradients)."""
        structure = self.structure
        plan = self.gradients.plan(structure, wanted)
        with self.stream.joined():
            for view, b, g in zip(self._xbar, structure.states, grads):
                view.copy_(b.kind.to_tangent(b.values, g).reshape(view.shape))
            self.last_backward.summary = self.gradient.backward(self.stream.core, structure.core)
            self.gradients.prepare(structure, plan, self.stream.core)
        # On the caller's stream (see solve), from the gradient's persistent buffers.
        return self.gradients(structure, plan, self._rbars, grads, self._lambda, self._status,
                              wanted, params)

    def _set_up_gradient(self) -> None:
        """Sizes the gradient's buffers and keeps tensor views of them."""
        gradient, blocks = self.gradient, self.structure.states
        gradient.initialize(self.stream.core, self.structure.core)
        self._xbar = [torch.from_dlpack(gradient.solution_cotangents(k))
                      for k in range(len(blocks))]
        self._rbars = [torch.from_dlpack(gradient.residual_cotangents(i))
                       for i in range(len(self.structure.factors))]
        self._lambda = [torch.from_dlpack(gradient.adjoints(k)) for k in range(len(blocks))]
        self._status = torch.from_dlpack(gradient.subproblem_statuses())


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
    ctx.token = ctx.engine.token
    # What a later solve of the structure overwrites and the backward pass reads besides the
    # values and the solution (saved below): the bounds, the constraint multipliers and the
    # termination reasons.
    ctx.bounds = ctx.engine.bounds
    ctx.constraint_state = (ctx.engine.structure.constraint_state()
                            if ctx.engine.structure.constrained else [])
    ctx.reasons = ctx.engine.termination_reasons()
    ctx.captured = torch.cuda.is_current_stream_capturing()
    ctx.modules = ctx.engine.structure.module_states()
    ctx.wanted = "".join("1" if v.requires_grad else "0" for v in values)
    ctx.num_values, ctx.num_solution = len(values), len(output)
    ctx.save_for_backward(*values, *output, *params)


def _backward(ctx, grads):
    engine = ctx.engine
    changed = {type(b.module).__name__ for b, then, now in zip(
        engine.structure.factors, ctx.modules, engine.structure.module_states()) if then != now}
    if changed:
        raise RuntimeError(
            f"pycunls.torch: the factors {sorted(changed)} changed between the solve and its "
            "backward pass, which evaluates them again (got another train / eval mode, tensor, "
            "number or string attribute, expected those of the solve). Fix: call backward() "
            "before changing a factor, or use one factor object per setting.")
    grads = [g if g is not None else torch.zeros(shape, dtype=torch.float32,
                                                 device=engine.structure.device)
             for g, shape in zip(grads, engine.solution_shapes)]
    saved = list(ctx.saved_tensors)
    values = saved[:ctx.num_values]
    solution = saved[ctx.num_values:ctx.num_values + ctx.num_solution]
    params = saved[ctx.num_values + ctx.num_solution:]
    # Restore if another solve of this structure ran since, or may have in the replay of a graph
    # (not when this solve and its backward pass are captured together).
    together = ctx.captured and torch.cuda.is_current_stream_capturing()
    if engine.token != ctx.token or (engine.captured and not together):
        engine.restore([v.detach() for v in values], solution, ctx.bounds, ctx.constraint_state,
                       ctx.reasons, ctx.token)
    out = _solve_backward_op(engine.id, ctx.wanted, grads, params)
    it = iter(out)
    g_values = [next(it) if w == "1" else None for w in ctx.wanted]
    return None, g_values, list(it)


_solve_op.register_autograd(_backward, setup_context=_setup_context)
