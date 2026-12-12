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

"""Constraint batches and AugmentedLagrangianMinimizer (augmented Lagrangian).

References are exact and dependency-free: random convex QPs are solved in
float64 by enumerating active sets (KKT system per set), and the
Hock-Schittkowski problems have known solutions.
"""

import copy
import itertools

import numpy as np
import pytest
import warp as wp

import pycunls
from pycunls._arrays import borrow_stream


def make_solver():
    """An augmented Lagrangian minimizer whose inner solves run to convergence."""
    options = pycunls.AugmentedLagrangianMinimizerOptions()
    options.base_options.max_num_iterations = 50
    options.base_options.state_tolerance = 1e-12
    options.base_options.cost_tolerance = 1e-12
    options.base_options.sparse_linear_solver_type = pycunls.SparseLinearSolverType.DenseLDLT
    options.relative_reduction_tolerance = 1e-12
    return pycunls.AugmentedLagrangianMinimizer(options)


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------


# Two 3-vector priors (target) in the box [lower, upper]; some sides are open.
BOX = (np.array([2.0, -3.0, 0.5, 7.0, -4.0, 0.25], dtype=np.float32),
       np.array([-1, -1, -1, -np.inf, -2, 0.5], dtype=np.float32),
       np.array([1, 1, 1, 3, np.inf, np.inf], dtype=np.float32))


def test_box_projection(stream):
    target, lower, upper = BOX
    x = wp.zeros(6, dtype=wp.float32)
    t, lo, hi = wp.array(target), wp.array(lower), wp.array(upper)
    states = pycunls.VectorStateBatch3(x, 2)
    states.set_num_active_states(2)
    prior = pycunls.PriorVectorFactorBatch3(t, 2)
    prior.set_num_active_factors(2)
    bounds = pycunls.BoundFactorBatch3(lo, hi, 2)
    bounds.set_num_active_factors(2)
    assert bounds.kind == pycunls.ConstraintKind.Inequality
    assert bounds.residuals_size == 6 and bounds.state_sizes() == [3]
    problem = pycunls.Problem()
    problem.add_state_batch(states)
    ptrs = [states.state_device_ptr(i) for i in range(2)]
    problem.add_factor_batch(prior, ptrs)
    problem.add_factor_batch(bounds, ptrs)

    solver = make_solver()
    summary = solver.minimize(stream, problem)
    assert summary.converged()
    assert summary.max_violation <= 1e-4
    np.testing.assert_allclose(x.numpy(), np.clip(target, lower, upper), atol=2e-4)


def test_projected_state_bounds(stream):
    """The same box through VectorStateBatch.set_bounds: solved by the augmented
    Lagrangian without outer iterations (projected Gauss-Newton), exact, from an
    infeasible initial guess; the minimizers alone reject the bounded problem."""
    target, lower, upper = BOX
    x = wp.array(np.array([5, 0, 0, 0, 0, 0], dtype=np.float32))
    t, lo, hi = wp.array(target), wp.array(lower), wp.array(upper)
    states = pycunls.VectorStateBatch3(x, 2)
    states.set_num_active_states(2)
    assert not states.has_bounds
    states.set_bounds(lo, hi)
    assert states.has_bounds
    prior = pycunls.PriorVectorFactorBatch3(t, 2)
    prior.set_num_active_factors(2)
    problem = pycunls.Problem()
    problem.add_state_batch(states)
    problem.add_factor_batch(prior, [states.state_device_ptr(i) for i in range(2)])
    with pytest.raises(ValueError):
        pycunls.LevenbergMarquardtMinimizer().minimize(stream, problem)
    summary = make_solver().minimize(stream, problem)
    assert summary.num_iterations == 1
    # LM stops when its float32 cost decrease vanishes, a little before the exact minimum.
    np.testing.assert_allclose(x.numpy(), np.clip(target, lower, upper), atol=1e-3)
    states.set_bounds(None, None)
    assert not states.has_bounds
    with pytest.raises(ValueError):
        states.set_bounds(lo, None)


# ---------------------------------------------------------------------------
# Random convex QPs, batched (one QP per subproblem)
# ---------------------------------------------------------------------------


def solve_qp_reference(P, q, G, h, A, b):
    """min ½xᵀPx + qᵀx s.t. Gx <= h, Ax = b, by active-set enumeration (float64)."""
    n = P.shape[0]
    best = None
    for k in range(G.shape[0] + 1):
        for active in itertools.combinations(range(G.shape[0]), k):
            C = np.vstack([A, G[list(active)]])
            d = np.concatenate([b, h[list(active)]])
            if np.linalg.matrix_rank(C) < C.shape[0]:
                continue
            kkt = np.block([[P, C.T], [C, np.zeros((C.shape[0], C.shape[0]))]])
            sol = np.linalg.solve(kkt, np.concatenate([-q, d]))
            x, mult = sol[:n], sol[n:]
            if np.all(G @ x <= h + 1e-9) and np.all(mult[A.shape[0]:] >= -1e-9):
                best = x
                break
        if best is not None:
            break
    assert best is not None, "reference QP solver found no KKT point"
    return best


def test_random_convex_qps_match_reference(stream):
    rng = np.random.default_rng(3)
    batch, n, m_in, m_eq = 32, 3, 4, 1
    qps = []
    for _ in range(batch):
        M = rng.normal(size=(n, n))
        P = M.T @ M + 0.5 * np.eye(n)
        q = rng.normal(size=n) * 3.0
        x0 = rng.normal(size=n)  # a feasible point
        G = rng.normal(size=(m_in, n))
        h = G @ x0 + rng.uniform(0.0, 1.0, size=m_in)
        A = rng.normal(size=(m_eq, n))
        b = A @ x0
        qps.append((P, q, G, h, A, b))
    expected = np.stack([solve_qp_reference(*qp) for qp in qps])

    # ½xᵀPx + qᵀx = ½‖S(x - c)‖² + const with SᵀS = P and c = -P⁻¹q.
    centers = np.stack([-np.linalg.solve(P, q) for P, q, *_ in qps]).astype(np.float32)
    sqrt_info = np.stack([np.linalg.cholesky(P).T for P, *_ in qps]).astype(np.float32)
    normals_in = np.concatenate([G for _, _, G, *_ in qps]).astype(np.float32)
    offsets_in = np.concatenate([h for *_, h, _, _ in qps]).astype(np.float32)
    normals_eq = np.concatenate([A for *_, A, _ in qps]).astype(np.float32)
    offsets_eq = np.concatenate([b for *_, b in qps]).astype(np.float32)

    x = wp.zeros(batch * n, dtype=wp.float32)
    buffers = [wp.array(a.reshape(-1)) for a in
               (centers, sqrt_info, normals_in, offsets_in, normals_eq, offsets_eq)]
    c_buf, s_buf, gn_buf, go_buf, an_buf, ao_buf = buffers
    states = pycunls.VectorStateBatch3(x, batch)
    states.set_num_active_states(batch)
    prior = pycunls.PriorVectorFactorBatch3(c_buf, batch)
    prior.set_num_active_factors(batch)
    objective = pycunls.InformationFactorBatch(prior, s_buf)
    halfspaces = pycunls.HalfspaceFactorBatch3(gn_buf, go_buf, batch * m_in)
    halfspaces.set_num_active_factors(batch * m_in)
    inequalities = pycunls.ConstraintFactorBatch(halfspaces, pycunls.ConstraintKind.Inequality)
    hyperplanes = pycunls.HalfspaceFactorBatch3(an_buf, ao_buf, batch * m_eq)
    hyperplanes.set_num_active_factors(batch * m_eq)
    equalities = pycunls.ConstraintFactorBatch(hyperplanes, pycunls.ConstraintKind.Equality)

    problem = pycunls.Problem()
    problem.add_state_batch(states)
    ptr = [states.state_device_ptr(s) for s in range(batch)]
    problem.add_factor_batch(objective, ptr)
    problem.add_factor_batch(inequalities, [p for p in ptr for _ in range(m_in)])
    problem.add_factor_batch(equalities, [p for p in ptr for _ in range(m_eq)])
    problem.set_problem_partition(batch, [wp.array(np.arange(batch, dtype=np.int32))])

    solver = make_solver()
    summary = solver.minimize(stream, problem)
    assert summary.converged(), summary
    converged = [r for r in pycunls.TerminationReason
                 if r.name in ("CostTolerance", "StateTolerance", "RelativeReductionTolerance",
                               "NoCostDecrease")]
    assert sum(summary.num_problems_by_reason[int(r)] for r in converged) == batch
    assert summary.max_violation <= 1e-4
    result = x.numpy().reshape(batch, n)
    # Float32 inner solves stop when the cost decrease vanishes, and their
    # accept / stop decisions vary run to run with the atomic cost sums: x lands
    # up to ~6e-4 from the float64 optimum over 30 runs.
    np.testing.assert_allclose(result, expected, atol=2e-3)


# ---------------------------------------------------------------------------
# Hock-Schittkowski problems (nonlinear objective / constraints)
# ---------------------------------------------------------------------------

# Rows of the HS6 functions of x = (x1, x2): which 0: r = 10 (x2 - x1²), which 1: r = 1 - x1.
# (C++ covers HS2 and HS6 with both minimizers; this checks a Python factor as a constraint.)
@wp.kernel
def _hs_rows(which: int, state_ptrs: wp.array(dtype=wp.uint64), res: wp.array(dtype=float),
             jac_ptr: wp.uint64):
    t = wp.tid()
    x = wp.array(ptr=state_ptrs[t], shape=(2,), dtype=float)
    d0 = float(-1.0)
    d1 = float(0.0)
    if which == 0:
        res[t] = 10.0 * (x[1] - x[0] * x[0])
        d0 = -20.0 * x[0]
        d1 = 10.0
    else:
        res[t] = 1.0 - x[0]
    if jac_ptr != wp.uint64(0):
        jac = wp.array(ptr=jac_ptr, shape=(2 * (t + 1),), dtype=float)
        jac[2 * t] = d0
        jac[2 * t + 1] = d1


class HsRows(pycunls.CustomFactorBatch):
    def __init__(self, which):
        super().__init__(1, [2], 1)
        self.which = which

    def evaluate(self, res_ptr, jac_ptr, sp_ptr, stream_handle, factor_ids_ptr, num_factor_ids):
        n = num_factor_ids
        device = wp.get_cuda_device()
        state_ptrs = wp.array(ptr=sp_ptr, shape=(n,), dtype=wp.uint64, device=device)
        res = wp.array(ptr=res_ptr, shape=(n,), dtype=float, device=device)
        wp.launch(_hs_rows, dim=n, inputs=[self.which, state_ptrs, res, wp.uint64(jac_ptr)],
                  device=device, stream=borrow_stream(stream_handle, device))
        return True


def test_hs6_python_factor_as_nonlinear_equality(stream):
    # min (1 - x1)²  s.t.  10 (x2 - x1²) = 0;  x* = (1, 1).
    x = wp.array(np.array([-1.2, 1.0], dtype=np.float32))
    states = pycunls.VectorStateBatch(x, 1, dim=2)
    states.set_num_active_states(1)
    objective, rows = HsRows(1), HsRows(0)
    constraint = pycunls.ConstraintFactorBatch(rows, pycunls.ConstraintKind.Equality)
    problem = pycunls.Problem()
    problem.add_state_batch(states)
    for batch in (objective, constraint):
        batch.set_num_active_factors(1)
        problem.add_factor_batch(batch, [states.state_device_ptr(0)])
    summary = make_solver().minimize(stream, problem)
    assert summary.converged()
    assert summary.max_violation <= 1e-4
    np.testing.assert_allclose(x.numpy(), [1.0, 1.0], atol=1e-3)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


def test_constraint_wrapper_api(stream):
    obs = wp.zeros(3 * 4, dtype=wp.float32)
    inner = pycunls.PriorVectorFactorBatch3(obs, 4)
    c = pycunls.ConstraintFactorBatch(inner, pycunls.ConstraintKind.Equality, scale=2.0)
    assert c.capacity == 4 and c.num_active_factors == 0
    c.set_num_active_factors(3)
    assert inner.num_active_factors == 3
    assert c.kind == pycunls.ConstraintKind.Equality and c.scale == 2.0
    assert c.residuals_size == 3 and c.state_sizes() == [3]
    c.set_penalty(5.0, stream)
    wp.synchronize()
    penalties = wp.array(ptr=c.penalties_ptr, shape=(4,), dtype=wp.float32,
                         device=wp.get_cuda_device())
    np.testing.assert_array_equal(penalties.numpy(), 5.0)
    assert c.multipliers_ptr != 0
    with pytest.raises(ValueError):
        pycunls.ConstraintFactorBatch(inner, pycunls.ConstraintKind.Equality, scale=0.0)
    # Wrapping a constraint would hide it from the augmented Lagrangian.
    with pytest.raises(ValueError, match="constraint"):
        pycunls.WeightedFactorBatch(c, 2.0)
    with pytest.raises(ValueError, match="constraint"):
        pycunls.InformationFactorBatch(c, wp.zeros(4 * 9, dtype=wp.float32))
    options = pycunls.AugmentedLagrangianMinimizerOptions()
    assert options.constraint_tolerance == pytest.approx(1e-4)
    assert options.base_options.max_line_search_steps == 10
    assert pycunls.MinimizerOptions().max_line_search_steps == 0


# ---------------------------------------------------------------------------
# The augmented Lagrangian's options are those of its inner LM solves plus its own
# ---------------------------------------------------------------------------


def test_augmented_lagrangian_options_extend_levenberg_marquardt_options():
    options = pycunls.AugmentedLagrangianMinimizerOptions()
    assert isinstance(options, pycunls.LevenbergMarquardtMinimizerOptions)
    assert options.base_options.max_num_iterations == 50
    options.initial_lambda = 1e-2                   # the inner solves' damping
    options.base_options.real_time = True           # the call's budget
    pycunls.AugmentedLagrangianMinimizer(options)
    copied = copy.copy(options)                     # a copy for another minimizer
    copied.initial_lambda = 1.0
    assert copied.base_options.real_time
    assert options.initial_lambda == pytest.approx(1e-2)
    with pytest.raises(TypeError):
        pycunls.AugmentedLagrangianMinimizer(pycunls.LevenbergMarquardtMinimizer())
    with pytest.raises(ValueError, match="max_num_iterations"):
        options = pycunls.AugmentedLagrangianMinimizerOptions()
        options.base_options.max_num_iterations = 0
        pycunls.AugmentedLagrangianMinimizer(options)


def test_bounds_with_gauss_newton_raise():
    @wp.func
    def line(x: float, p: wp.vec2) -> float:
        return p[0] * x + p[1]

    x = np.linspace(0.0, 1.0, 8)
    with pytest.raises(ValueError, match="method='gn'"):
        pycunls.fit(line, x, 2.0 * x + 1.0, p0=[0.0, 0.0], bounds=(-5.0, 5.0), method="gn")
    builder = pycunls.ProblemBuilder()
    points = builder.add_states(pycunls.VectorStateBatch3, initial=np.zeros((2, 3)),
                                bounds=(-np.ones((2, 3)), np.ones((2, 3))))
    builder.add_factors(pycunls.PriorVectorFactorBatch3, np.full((2, 3), 3.0),
                        connect=(points, np.arange(2)))
    with pytest.raises(ValueError, match="method='gn'"):
        builder.solve(method="gn")
    np.testing.assert_allclose(builder.solve()[points], np.ones((2, 3)), atol=1e-3)


def test_real_time_minimizer_reads_nothing_back(stream):
    x = wp.zeros(6, dtype=wp.float32)
    states = pycunls.VectorStateBatch3(x, 2)
    states.set_num_active_states(2)
    prior = pycunls.PriorVectorFactorBatch3(wp.array(np.full(6, 2.0, dtype=np.float32)), 2)
    prior.set_num_active_factors(2)
    problem = pycunls.Problem()
    problem.add_state_batch(states)
    problem.add_factor_batch(prior, [states.state_device_ptr(i) for i in range(2)])
    options = pycunls.MinimizerOptions()
    options.max_num_iterations = 3
    options.real_time = True
    summary = pycunls.GaussNewtonMinimizer(options).minimize(stream, problem)
    assert summary.num_iterations == 3
    assert summary.termination_reason == pycunls.TerminationReason.NotDetermined
    assert np.isnan(summary.final_cost)
    np.testing.assert_allclose(x.numpy(), 2.0, atol=1e-5)
