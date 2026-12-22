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

"""Problems from arrays: :class:`ProblemBuilder` and the one-call :func:`solve`.

The builder sets up a :class:`pycunls.Problem` from NumPy or Warp arrays: states from their
initial values, factors from their measurements and an index array saying which states each
factor connects. It owns the device arrays, the capacities, active counts, constant ids and the
connectivity table, checks shapes against the catalog, runs :func:`pycunls.diagnose` before the
first solve, and returns the solved states as NumPy arrays. The underlying objects stay reachable
(``builder.problem``, ``handle.batch``) to move on to the full API.

Example (a pose graph)::

    pb = pycunls.ProblemBuilder()
    poses = pb.add_states(pycunls.SE3StateBatch, initial=T0, constant=[0])     # T0: (N, 4, 4)
    pb.add_factors(pycunls.SE3BetweenFactorBatch, deltas, connect=(poses, edges))  # edges (M, 2)
    result = pb.solve()
    result.converged, result.message
    T = result[poses]                                                           # (N, 4, 4)

Or in one call, when there is one state batch and one factor batch::

    result = pycunls.solve(pycunls.SE3BetweenFactorBatch, deltas, initial=T0, connect=edges,
                           constant=[0])
"""

import dataclasses
import warnings
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import warp as wp

from pycunls import _pycunls_core as _core
from pycunls._vectors import NUMBERED
from pycunls._arrays import to_device, to_numpy
from pycunls.catalog import factor_info, slot_mismatch, slot_states, state_info
from pycunls.diagnostics import diagnose, evaluate

_MINIMIZER_OPTIONS = ("max_num_iterations", "state_tolerance", "cost_tolerance",
                      "max_consecutive_rejected_steps", "max_line_search_steps",
                      "sparse_linear_solver_type", "linear_system", "column_scaling",
                      "jacobian_mode", "reuse_structure", "disable_safety_checks", "real_time")
_LM_OPTIONS = ("initial_lambda", "relative_reduction_tolerance", "lambda_upscale",
               "lambda_downscale", "lambda_max", "lambda_min", "min_diagonal",
               "step_accept_threshold", "lambda_downscale_threshold")
_AL_OPTIONS = ("constraint_tolerance", "max_outer_iterations", "inner_iterations",
               "initial_penalty", "penalty_increase", "max_penalty", "violation_decrease",
               "max_bound_refinements")
_SQP_OPTIONS = ("constraint_tolerance", "qp_iterations", "qp_tolerance",
                "initial_elastic_penalty", "max_elastic_penalty", "regularization",
                "relative_reduction_tolerance", "qp_warm_start", "initial_lambda")
_METHODS = ("lm", "gn", "al", "sqp")


def _method_options(method: str, constrained: bool) -> tuple:
    """The option names (besides MinimizerOptions') that ``method`` takes."""
    if method == "gn":
        return ()
    if method == "sqp":
        return _SQP_OPTIONS
    if method == "al" or constrained:
        return _LM_OPTIONS + _AL_OPTIONS
    return _LM_OPTIONS


def _check_options(method: str, constrained: bool, options: dict, caller: str) -> None:
    """Raises ValueError for an unknown method, an unknown option name, or an option of another
    method (named with the methods it belongs to)."""
    if method not in _METHODS:
        raise ValueError(f"{caller}: unknown method (got {method!r}, expected one of "
                         f"{', '.join(map(repr, _METHODS))}). Fix: pass one of them.")
    valid = _MINIMIZER_OPTIONS + _LM_OPTIONS + _AL_OPTIONS + _SQP_OPTIONS
    unknown = sorted(set(options) - set(valid))
    if unknown:
        raise ValueError(f"{caller}: unknown option(s) (got {unknown}, expected names from "
                         f"{', '.join(dict.fromkeys(valid))}). Fix: correct the spelling or "
                         "drop them.")
    allowed = set(_MINIMIZER_OPTIONS + _method_options(method, constrained))
    foreign = sorted(set(options) - allowed)
    if foreign:
        owners = {k: [m for m in _METHODS if k in _method_options(m, True)] for k in foreign}
        detail = ", ".join(f"{k} ({'/'.join(v)})" for k, v in owners.items())
        if method == "lm" and not constrained and set(foreign) <= set(_AL_OPTIONS):
            raise ValueError(f"{caller}: augmented Lagrangian options given for a problem "
                             f"without bounds or constraint factors: {detail}. Fix: pass "
                             "method='al' to solve it with the augmented Lagrangian, or drop "
                             "them.")
        raise ValueError(f"{caller}: option(s) {detail} do not apply to method={method!r}. Fix: "
                         "drop them, or choose the method they belong to.")


def _resolve(cls_or_name, base, kind: str):
    if isinstance(cls_or_name, str):
        cls = getattr(_core, cls_or_name, None) or NUMBERED.get(cls_or_name)
        if cls is None:
            raise ValueError(f"unknown {kind} class {cls_or_name!r}; see pycunls.catalog('{kind}')")
        return cls
    if not (isinstance(cls_or_name, type) and issubclass(cls_or_name, base)):
        raise TypeError(f"expected a {kind} batch class (e.g. pycunls.SE3StateBatch) or its name; "
                        f"got {cls_or_name!r}")
    return cls_or_name


def _float32(a, name: str) -> wp.array:
    return to_device(a, np.float32, name, "ProblemBuilder")


@dataclasses.dataclass(eq=False)
class StateHandle:
    """A state batch added with :meth:`ProblemBuilder.add_states`.

    Attributes:
        batch: The :class:`pycunls.StateBatch`.
        data: Its device array (``wp.array``, float32), shaped like the initial values; the
            solve updates it in place.
        index: Position among the builder's state batches.
    """
    batch: Any
    data: wp.array
    index: int

    @property
    def count(self) -> int:
        """Number of states."""
        return self.data.shape[0]

    @property
    def values(self) -> np.ndarray:
        """The current states as a NumPy array (same shape as the initial values)."""
        return self.data.numpy()

    def set(self, values) -> None:
        """Overwrites the states (same shape), e.g. a new initial guess before solving again."""
        new = to_numpy(values, np.float32, "values", "StateHandle.set")
        if new.shape != self.data.shape:
            raise ValueError(f"values must have shape {self.data.shape}, got {new.shape}")
        self.data.assign(new)


@dataclasses.dataclass(eq=False)
class FactorHandle:
    """A factor batch added with :meth:`ProblemBuilder.add_factors`.

    Attributes:
        batch: The :class:`pycunls.FactorBatch`.
        measurements: Its device measurement arrays (``wp.array``, float32).
        connectivity: The (num_factors, num_slots) int32 state indices (host copy).
        index: Residual batch index in the problem (as in :func:`pycunls.evaluate`).
    """
    batch: Any
    measurements: List[wp.array]
    connectivity: np.ndarray
    index: int

    def set_measurements(self, *arrays) -> None:
        """Overwrites the measurement arrays (same shapes) before solving again."""
        if len(arrays) != len(self.measurements):
            raise ValueError(f"expected {len(self.measurements)} arrays, got {len(arrays)}")
        for old, new in zip(self.measurements, arrays):
            new = _float32(new, "measurements")
            if new.shape != old.shape:
                raise ValueError(f"measurement shape {new.shape} differs from {old.shape}")
            old.assign(new)


@dataclasses.dataclass
class SolveResult:
    """Result of :meth:`ProblemBuilder.solve` / :func:`solve`.

    ``result[handle]`` (or ``result.states`` with one state batch) gives the solved states as
    NumPy arrays. ``converged``, ``message`` and ``summary`` come from the solver;
    ``evaluate()`` gives the residuals per factor batch at the solution.
    """
    summary: Any
    converged: bool
    message: str
    _builder: Any

    def __getitem__(self, handle: StateHandle) -> np.ndarray:
        return handle.values

    @property
    def states(self) -> np.ndarray:
        """The solved states of the only state batch (use ``result[handle]`` with several)."""
        handles = self._builder.state_handles
        if len(handles) != 1:
            raise ValueError("several state batches: use result[handle]")
        return handles[0].values

    def evaluate(self):
        """:func:`pycunls.evaluate` at the solution (cost, RMS, worst factor per batch)."""
        return evaluate(self._builder.problem, self._builder.stream)

    def report(self) -> str:
        """The solver summary's report."""
        return self.summary.report()


class ProblemBuilder:
    """Builds and solves a :class:`pycunls.Problem` from arrays (see the module docs).

    Args:
        stream: CUDA stream for every solve (a new one by default).
    """

    def __init__(self, stream: Optional[_core.CudaStream] = None):
        self.stream = stream if stream is not None else _core.CudaStream()
        self.problem = _core.Problem()
        self.state_handles: List[StateHandle] = []
        self.factor_handles: List[FactorHandle] = []
        self._solved_once = False
        # (options key, minimizer, augmented Lagrangian wrapper or None) of the last solve; kept
        # while the structure is unchanged so that repeated solves reuse its setup.
        self._solver = None

    def _structure_changed(self) -> None:
        self._solver = None
        self._solved_once = False

    # -- states -----------------------------------------------------------------------------------

    def add_states(self, state_class, initial, constant: Optional[Sequence[int]] = None,
                   bounds: Optional[Tuple[Any, Any]] = None) -> StateHandle:
        """Adds a state batch with its initial values.

        Args:
            state_class: A state batch class or its name, e.g. ``pycunls.SE3StateBatch``.
            initial: Initial values, ``(N, ...)`` with ``ambient_size`` floats per state (SE3:
                ``(N, 4, 4)`` row-major ``world_from_body``; VectorStateBatch: ``(N, dim)``).
            constant: Indices of states held fixed (e.g. ``[0]`` to fix the gauge).
            bounds: Vector states only: ``(lower, upper)`` per component, scalars or arrays
                broadcastable to ``(N, dim)``; then the solve uses the augmented Lagrangian.

        Returns:
            A :class:`StateHandle` to connect factors to and read results from.
        """
        cls = _resolve(state_class, _core.StateBatch, "state")
        data = _float32(initial, "initial")
        info = state_info(cls.__name__)
        n = data.shape[0] if data.ndim else 0
        if info is not None and info.ambient and data.size != n * info.ambient:
            raise ValueError(f"{cls.__name__} stores {info.ambient} floats per state "
                             f"({info.layout}); initial has shape {data.shape}, i.e. "
                             f"{data.size / max(n, 1):g} per state")
        const_ids = None
        if constant is not None and len(constant):
            ids = to_numpy(constant, np.int32, "constant", "ProblemBuilder").reshape(-1)
            if int(ids.max()) >= n or int(ids.min()) < 0:
                raise ValueError(f"constant ids must be in [0, {n}); got {constant}")
            const_ids = wp.array(ids, dtype=wp.int32, device=data.device)
        # A vector state's size is what initial holds per state ((N,) holds scalars).
        size = {"dim": data.size // n} if issubclass(cls, _core.VectorStateBatch) and n else {}
        if const_ids is not None:
            batch = cls(data, n, const_ids, const_ids.size, **size)
            batch.set_num_active_states(n, const_ids.size)
        else:
            batch = cls(data, n, **size)
            batch.set_num_active_states(n)
        handle = StateHandle(batch, data, len(self.state_handles))
        if bounds is not None:
            if not hasattr(batch, "set_bounds"):
                raise TypeError(f"{cls.__name__} has no bounds; only VectorStateBatch does")
            dim = batch.tangent_size
            def bound(b, name):
                b = to_numpy(b, np.float32, name, "ProblemBuilder")
                return _float32(np.broadcast_to(b, (n, dim)), name)

            lo, hi = bound(bounds[0], "lower"), bound(bounds[1], "upper")
            batch.set_bounds(lo, hi)
        self.problem.add_state_batch(batch)
        self.state_handles.append(handle)
        self._structure_changed()
        return handle

    # -- factors ----------------------------------------------------------------------------------

    def add_factors(self, factor_class, *measurements, connect, loss=None, **kwargs
                    ) -> FactorHandle:
        """Adds a factor batch: its measurements and the states each factor connects.

        Args:
            factor_class: A factor batch class or its name, e.g. ``pycunls.SE3BetweenFactorBatch``
                (``pycunls.describe(...)`` shows its states and measurement layout).
            *measurements: The constructor's measurement arrays in order (one item per factor),
                e.g. ``deltas`` ``(M, 4, 4)``; NumPy or Warp arrays, converted to float32.
            connect: Which states each factor reads, one entry per state slot of the factor:
                ``(handle, indices)`` with ``indices`` of shape ``(M, num_slots)`` (all slots in
                one state batch, e.g. ``(poses, edges)`` for between factors), or a list of
                ``(handle, indices_m)`` pairs, one per slot (e.g. ``[(cams, cam_ids),
                (points, point_ids)]``).
            loss: Optional robust loss (a :class:`pycunls.LossFunctionBatch`).
            **kwargs: Extra constructor arguments (e.g. ``z_threshold``).

        Returns:
            A :class:`FactorHandle`.
        """
        cls = _resolve(factor_class, _core.FactorBatch, "factor")
        handles, columns = self._connectivity(connect)
        num_factors = columns.shape[0]
        arrays = [_float32(m, f"measurement {i}") for i, m in enumerate(measurements)]
        try:
            batch = cls(*arrays, num_factors, **kwargs)
        except TypeError as exc:
            info = factor_info(cls.__name__)
            expected = (", ".join(info.arrays) if info is not None else "see help()")
            raise TypeError(f"{cls.__name__}({len(arrays)} measurement arrays, capacity="
                            f"{num_factors}) failed: {exc}. Expected measurement arrays: "
                            f"{expected}") from exc
        batch.set_num_active_factors(num_factors)
        sizes = list(batch.state_sizes())
        if len(sizes) != len(handles):
            raise ValueError(f"{cls.__name__} connects {len(sizes)} states per factor but connect "
                             f"gives {len(handles)} slots")
        expected = slot_states(batch)
        for slot, (size, handle) in enumerate(zip(sizes, handles)):
            mismatch = slot_mismatch(cls.__name__, slot, size, handle.batch,
                                     expected[slot] if expected else None)
            if mismatch:
                raise ValueError(mismatch)
            col = columns[:, slot]
            if col.size and (int(col.min()) < 0 or int(col.max()) >= handle.count):
                raise ValueError(f"connect: slot {slot} indices must be in [0, {handle.count}) "
                                 f"for {type(handle.batch).__name__}; got [{int(col.min())}, "
                                 f"{int(col.max())}]")
        table = wp.array(np.ascontiguousarray(columns.reshape(-1)), dtype=wp.int32,
                         device=wp.get_cuda_device())
        self.problem.add_factor_batch(batch, [h.batch for h in handles], table, loss)
        handle = FactorHandle(batch, arrays, columns, len(self.factor_handles))
        self.factor_handles.append(handle)
        self._structure_changed()
        return handle

    def _own(self, handle: StateHandle) -> StateHandle:
        if not (0 <= handle.index < len(self.state_handles)
                and self.state_handles[handle.index] is handle):
            raise ValueError("connect: a state handle from another ProblemBuilder; use the handle "
                             "that this builder's add_states returned")
        return handle

    def _connectivity(self, connect) -> Tuple[List[StateHandle], np.ndarray]:
        if isinstance(connect, tuple) and len(connect) == 2 and isinstance(connect[0],
                                                                           StateHandle):
            handle, idx = connect
            idx = to_numpy(idx, np.int32, "connect", "ProblemBuilder")
            if idx.ndim == 1:
                idx = idx[:, None]
            return [self._own(handle)] * idx.shape[1], np.ascontiguousarray(idx)
        if isinstance(connect, (list, tuple)) and all(
                isinstance(c, tuple) and len(c) == 2 and isinstance(c[0], StateHandle)
                for c in connect):
            handles = [self._own(c[0]) for c in connect]
            cols = [to_numpy(c[1], np.int32, "connect", "ProblemBuilder").reshape(-1)
                    for c in connect]
            if len({c.size for c in cols}) != 1:
                raise ValueError("connect: every slot needs one index per factor (equal lengths)")
            return handles, np.ascontiguousarray(np.stack(cols, axis=1))
        raise TypeError("connect must be (handle, indices[M, slots]) or a list of "
                        "(handle, indices[M]) pairs, one per state slot")

    # -- solve -------------------------------------------------------------------------------------

    def diagnose(self):
        """:func:`pycunls.diagnose` on the built problem."""
        return diagnose(self.problem, self.stream)

    def evaluate(self, keep_residuals: bool = False):
        """:func:`pycunls.evaluate` on the built problem at the current states."""
        return evaluate(self.problem, self.stream, keep_residuals)

    def solve(self, method: str = "lm", validate: bool = True, **options) -> SolveResult:
        """Solves the problem; the states are updated in place.

        Args:
            method: ``"lm"`` (Levenberg-Marquardt, default), ``"gn"`` (Gauss-Newton), ``"al"``
                (:class:`pycunls.AugmentedLagrangianMinimizer`) or ``"sqp"``
                (:class:`pycunls.SequentialQuadraticMinimizer`). With box bounds
                (``add_states(..., bounds=...)``) or constraint factor batches, ``"lm"`` is
                ``"al"`` (Levenberg-Marquardt inside the augmented Lagrangian; ``"gn"``
                raises), and ``max_num_iterations`` caps its full inner solves; ``"sqp"``
                enforces them by sequential quadratic programming (tight tolerances, many
                active constraints; ``max_num_iterations`` counts SQP iterations). Both also
                solve problems without constraints.
            validate: Run :func:`pycunls.diagnose` before the first solve (and again after
                add_states / add_factors): errors raise
                ``ValueError`` (with the fix), warnings (e.g. a gauge freedom) warn.
            **options: Solver options by name: ``max_num_iterations``, ``state_tolerance``,
                ``cost_tolerance``, ``sparse_linear_solver_type``, ``linear_system``, ... (the
                fields of :class:`pycunls.MinimizerOptions`), Levenberg-Marquardt fields
                (``initial_lambda``, ...), augmented Lagrangian fields
                (``constraint_tolerance``, ``max_outer_iterations``, ...) and SQP fields
                (``constraint_tolerance``, ``qp_iterations``, ``initial_elastic_penalty``, ...). An
                unknown name raises with the valid ones; a field of another method raises with
                the method it belongs to.
                Repeated solves with the same method and options reuse the minimizer and its
                structure setup (new measurements or initial values are fine; ``add_states`` /
                ``add_factors`` start over); ``reuse_structure=False`` forces a fresh setup.

        Returns:
            :class:`SolveResult`.
        """
        if not self.factor_handles:
            raise ValueError("add factors before solving (add_factors)")
        if validate and not self._solved_once:
            issues = self.diagnose()
            errors = [i for i in issues if i.severity == "error"]
            if errors:
                raise ValueError("the problem is not ready to solve:\n" +
                                 "\n".join(str(i) for i in errors))
            for issue in issues:
                warnings.warn(issue.message, stacklevel=2)
        constrained = (any(getattr(h.batch, "has_bounds", False) for h in self.state_handles) or
                       any(isinstance(f.batch, _core.ConstraintFactorBatchBase)
                           for f in self.factor_handles))
        _check_options(method, constrained, options, "ProblemBuilder.solve")
        reuse = options.pop("reuse_structure", None)
        key = (method, constrained, tuple(sorted((k, repr(v)) for k, v in options.items())))
        if self._solver is None or self._solver[0] != key or reuse is False:
            self._solver = (key, make_solver(method, constrained, options,
                                             "ProblemBuilder.solve"))
        solver = self._solver[1]
        # Uploads and StateHandle.set() run on Warp's stream; the solve on self.stream (and
        # minimize() synchronizes it before returning).
        wp.synchronize_stream(wp.get_stream(wp.get_cuda_device()))
        summary = solver.minimize(self.stream, self.problem)
        self._solved_once = True
        return SolveResult(summary, bool(summary.converged()), summary.message, self)


def make_solver(method: str, constrained: bool, options: dict, caller: str):
    """The solver for ``method`` ("lm", "gn", "al" or "sqp") and the solver ``options`` by name
    (as :meth:`ProblemBuilder.solve` takes them): "al", and "lm" on a ``constrained`` problem
    (bounds or constraint factors), get an :class:`pycunls.AugmentedLagrangianMinimizer`, whose
    ``max_num_iterations`` caps its full inner solves; "sqp" a
    :class:`pycunls.SequentialQuadraticMinimizer`. ``caller`` names the API in errors."""
    _check_options(method, constrained, options, caller)
    if constrained and method == "gn":
        raise ValueError(f"{caller}: bounds and constraints need a constrained method (got "
                         "method='gn', expected 'lm', 'al' or 'sqp'). Fix: use method='sqp' or "
                         "method='al'.")
    if method == "sqp":
        sqp_options = _core.SequentialQuadraticMinimizerOptions()
        for key in _MINIMIZER_OPTIONS:
            if key in options:
                setattr(sqp_options.base_options, key, options[key])
        sqp_options.base_options.reuse_structure = True
        for key in _SQP_OPTIONS:
            if key in options:
                setattr(sqp_options, key, options[key])
        return _core.SequentialQuadraticMinimizer(sqp_options)
    if method == "al":
        constrained = True
    if constrained:
        solver_options = _core.AugmentedLagrangianMinimizerOptions()
    elif method == "lm":
        solver_options = _core.LevenbergMarquardtMinimizerOptions()
    else:
        solver_options = None
    base = _core.MinimizerOptions() if solver_options is None else solver_options.base_options
    for key in _MINIMIZER_OPTIONS:
        if key in options:
            setattr(base, key, options[key])
    # The builder sees every structural change (add_states / add_factors drop the solver), so a
    # kept solver may always skip the setup; a new one runs it on its first call.
    base.reuse_structure = True
    if solver_options is None:
        return _core.GaussNewtonMinimizer(base)
    for key in _LM_OPTIONS + (_AL_OPTIONS if constrained else ()):
        if key in options:
            setattr(solver_options, key, options[key])
    if constrained:  # warm_start stays off: every solve starts from zero multipliers
        return _core.AugmentedLagrangianMinimizer(solver_options)
    return _core.LevenbergMarquardtMinimizer(solver_options)


def solve(factor_class, *measurements, initial, connect, state_class=None,
          constant: Optional[Sequence[int]] = None, loss=None, method: str = "lm",
          **options) -> SolveResult:
    """Builds and solves a problem with one state batch and one factor batch in one call.

    Args:
        factor_class: The factor batch class (or name), e.g. ``pycunls.SE3BetweenFactorBatch``.
        *measurements: Its measurement arrays (``pycunls.describe(factor_class)``).
        initial: Initial states, e.g. ``(N, 4, 4)`` poses.
        connect: ``(M, num_slots)`` state indices per factor (e.g. ``(M, 2)`` edges).
        state_class: The state batch class; by default the factor's state type from the catalog.
        constant: Indices of states held fixed (e.g. ``[0]``).
        loss: Optional robust loss.
        method, **options: As :meth:`ProblemBuilder.solve`.

    Returns:
        :class:`SolveResult`; ``result.states`` are the solved states (NumPy).
    """
    if state_class is None:
        cls = _resolve(factor_class, _core.FactorBatch, "factor")
        info = factor_info(cls.__name__)
        if info is None or not info.states or len(set(info.states)) != 1:
            raise ValueError(f"pass state_class: {cls.__name__} has no single state type in the "
                             "catalog")
        state_class = info.states[0]
    builder = ProblemBuilder()
    states = builder.add_states(state_class, initial, constant=constant)
    builder.add_factors(factor_class, *measurements, connect=(states, connect), loss=loss)
    return builder.solve(method=method, **options)
