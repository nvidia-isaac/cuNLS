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

"""SequentialQuadraticMinimizer from Python: closed-form projections and KKT multipliers,
constraints from Warp functions (autodiff, finite differences, cuNLS numeric Jacobians), Warp
streams and CUDA-graph capture, ProblemBuilder.solve(method="sqp" / "al"), and pycunls.mpc with
method="sqp"."""

import numpy as np
import pytest
import warp as wp

import pycunls
from pycunls import mpc
from pycunls.warp import WarpFunctionFactorBatch


def sqp(**fields):
    """A SequentialQuadraticMinimizer for small problems (dense solver, tight tolerances)."""
    options = pycunls.SequentialQuadraticMinimizerOptions()
    options.base_options.sparse_linear_solver_type = pycunls.SparseLinearSolverType.DenseLDLT
    options.base_options.state_tolerance = 1e-10
    options.constraint_tolerance = 1e-5
    for name, value in fields.items():
        if hasattr(options.base_options, name):
            setattr(options.base_options, name, value)
        else:
            setattr(options, name, value)
    return pycunls.SequentialQuadraticMinimizer(options)


# min ½‖x - t‖² s.t. A x = c in R^4.
A = np.array([[1, 2, 0, -1], [0, 1, 3, 1]], np.float64)
C = np.array([1, -2], np.float64)
T = np.array([0.3, -1.2, 2.0, 0.7], np.float64)


def affine_problem():
    x = wp.zeros(4, dtype=wp.float32)
    states = pycunls.VectorStateBatch4(x, 1)
    states.set_num_active_states(1)
    t = wp.array(T.astype(np.float32))
    prior = pycunls.PriorVectorFactorBatch4(t, 1)
    prior.set_num_active_factors(1)
    rows = pycunls.HalfspaceFactorBatch4(wp.array(A.astype(np.float32).ravel()),
                                         wp.array(C.astype(np.float32)), 2)
    rows.set_num_active_factors(2)
    constraint = pycunls.ConstraintFactorBatch(rows, pycunls.ConstraintKind.Equality)
    problem = pycunls.Problem()
    problem.add_state_batch(states)
    ptr = states.state_device_ptr(0)
    problem.add_factor_batch(prior, [ptr])
    problem.add_factor_batch(constraint, [ptr, ptr])
    keep = (states, t, prior, rows)
    return problem, x, constraint, keep


def test_affine_equality_and_its_multipliers(stream):
    problem, x, constraint, keep = affine_problem()
    summary = sqp().minimize(stream, problem)
    assert summary.converged(), summary.message
    assert summary.num_inner_iterations >= summary.num_iterations
    y = np.linalg.solve(A @ A.T, A @ T - C)  # KKT multipliers of L = f + yᵀ(A x - c)
    np.testing.assert_allclose(x.numpy(), T - A.T @ y, atol=1e-4)
    multipliers = wp.array(ptr=constraint.multipliers_ptr, dtype=wp.float32, shape=(2,),
                           device=x.device, copy=False).numpy()
    np.testing.assert_allclose(multipliers, y, rtol=1e-3, atol=1e-4)


def test_minimize_takes_a_warp_stream():
    s = wp.Stream(wp.get_cuda_device())
    with wp.ScopedStream(s):
        problem, x, _, keep = affine_problem()
    summary = sqp().minimize(s, problem)
    assert summary.converged(), summary.message
    y = np.linalg.solve(A @ A.T, A @ T - C)
    np.testing.assert_allclose(x.numpy(), T - A.T @ y, atol=1e-4)


@wp.func
def _outside_unit_ball(x: wp.vec3) -> float:
    return 1.0 - wp.length(x)  # <= 0: outside the unit ball


@pytest.mark.parametrize("jacobian", ["autodiff", "numeric", "cunls-numeric"])
def test_warp_function_constraint(stream, jacobian):
    """Points pulled to targets inside the unit ball end on its sphere, along the ray from the
    centre: an inequality from a Warp function, with Warp's or cuNLS's Jacobians."""
    n = 16
    rng = np.random.default_rng(1)
    targets = rng.normal(size=(n, 3)).astype(np.float32)
    targets *= (0.2 + 1.2 * rng.random(n))[:, None] / np.linalg.norm(targets, axis=1)[:, None]
    x = wp.array((targets * 1.5).ravel(), dtype=wp.float32)  # starts outside (gradient defined)
    states = pycunls.VectorStateBatch3(x, n)
    states.set_num_active_states(n)
    t = wp.array(targets.ravel())
    prior = pycunls.PriorVectorFactorBatch3(t, n)
    prior.set_num_active_factors(n)
    clearance = WarpFunctionFactorBatch(_outside_unit_ball, capacity=n,
                                        jacobian="autodiff" if jacobian != "numeric"
                                        else "numeric")
    clearance.set_num_active_factors(n)
    keep_out = pycunls.ConstraintFactorBatch(clearance, pycunls.ConstraintKind.Inequality)
    problem = pycunls.Problem()
    problem.add_state_batch(states)
    ptrs = [states.state_device_ptr(i) for i in range(n)]
    problem.add_factor_batch(prior, ptrs)
    override = pycunls.JacobianMode.numeric if jacobian == "cunls-numeric" else None
    problem.add_factor_batch(keep_out, ptrs, jacobian_mode_override=override)
    ids = wp.array(np.arange(n, dtype=np.int32))
    problem.set_problem_partition(n, [ids])
    solver = sqp(sparse_linear_solver_type=pycunls.SparseLinearSolverType.BlockSparseCholesky)
    summary = solver.minimize(stream, problem)
    assert summary.converged(), summary.message
    norms = np.linalg.norm(targets, axis=1)
    expected = np.where(norms[:, None] < 1, targets / norms[:, None], targets)
    np.testing.assert_allclose(x.numpy().reshape(n, 3), expected, atol=2e-3)
    reasons = solver.subproblem_termination_reasons()
    converged = [int(r) for r in (pycunls.TerminationReason.StateTolerance,
                                  pycunls.TerminationReason.RelativeReductionTolerance,
                                  pycunls.TerminationReason.NoCostDecrease)]
    assert np.all(np.isin(reasons, converged)), reasons
    assert np.all(solver.subproblem_violations() <= 1e-4)


def test_real_time_solve_in_a_cuda_graph():
    problem, x, _, keep = affine_problem()
    solver = sqp(real_time=True, reuse_structure=True, max_num_iterations=4, qp_iterations=12)
    stream = wp.get_stream()
    with pytest.raises(ValueError, match=r"Initialize\(stream, problem\) before the capture"):
        with wp.ScopedCapture():
            solver.minimize(stream, problem)
    solver.initialize(stream, problem)
    with wp.ScopedCapture() as capture:
        summary = solver.minimize(stream, problem)
    assert summary.termination_reason == pycunls.TerminationReason.NotDetermined
    x.zero_()
    wp.capture_launch(capture.graph)
    y = np.linalg.solve(A @ A.T, A @ T - C)
    np.testing.assert_allclose(x.numpy(), T - A.T @ y, atol=1e-3)


def test_options_are_validated():
    options = pycunls.SequentialQuadraticMinimizerOptions()
    assert options.elastic_penalty == 10 and options.max_elastic_penalty == 1e6
    options.max_elastic_penalty = 1.0
    with pytest.raises(ValueError, match="max_elastic_penalty"):
        pycunls.SequentialQuadraticMinimizer(options)
    options = pycunls.SequentialQuadraticMinimizerOptions()
    options.base_options.linear_system = pycunls.LinearSystemType.SchurComplement
    with pytest.raises(ValueError, match="Assembled"):
        pycunls.SequentialQuadraticMinimizer(options)


def test_problem_builder_methods():
    pb = pycunls.ProblemBuilder()
    x = pb.add_states(pycunls.VectorStateBatch2, np.zeros((3, 2)), bounds=(-1.0, [1.0, 0.5]))
    target = np.array([[3, 3], [0.2, 0.2], [-5, 0]], np.float32)
    pb.add_factors(pycunls.PriorVectorFactorBatch2, target, connect=(x, np.arange(3)))
    expected = [[1, 0.5], [0.2, 0.2], [-1, 0]]
    result = pb.solve(method="sqp", qp_iterations=20)
    assert result.converged, result.message
    np.testing.assert_allclose(result[x], expected, atol=1e-4)
    assert isinstance(pb._solver[1], pycunls.SequentialQuadraticMinimizer)
    result = pb.solve(method="al", max_outer_iterations=5)
    assert result.converged, result.message
    np.testing.assert_allclose(result[x], expected, atol=1e-3)
    assert isinstance(pb._solver[1], pycunls.AugmentedLagrangianMinimizer)
    with pytest.raises(ValueError, match="do not apply to method='sqp'"):
        pb.solve(method="sqp", max_outer_iterations=5)
    with pytest.raises(ValueError, match=r"qp_iterations \(sqp\) do not apply to method='lm'"):
        pb.solve(qp_iterations=5)
    with pytest.raises(ValueError, match="method='sqp' or method='al'"):
        pb.solve(method="gn")
    with pytest.raises(ValueError, match="method must be one of"):
        pb.solve(method="ipopt")


def test_problem_builder_sqp_without_constraints():
    pb = pycunls.ProblemBuilder()
    x = pb.add_states(pycunls.VectorStateBatch2, np.zeros((2, 2)))
    pb.add_factors(pycunls.PriorVectorFactorBatch2, np.array([[1, 2], [3, 4]], np.float32),
                   connect=(x, np.arange(2)))
    result = pb.solve(method="sqp")
    assert result.converged, result.message
    np.testing.assert_allclose(result[x], [[1, 2], [3, 4]], atol=1e-4)


R_WHEEL, TRACK = 0.125, 0.5


def carter_plant(T, u, dt):
    """Exact Carter motion over dt with constant wheel speeds."""
    v = R_WHEEL * (u[1] + u[0]) / 2
    w = R_WHEEL * (u[1] - u[0]) / TRACK
    if abs(dt * w) < 1e-9:
        a, b = 1.0, 0.0
    else:
        a, b = np.sin(dt * w) / (dt * w), (1 - np.cos(dt * w)) / (dt * w)
    c, s = np.cos(dt * w), np.sin(dt * w)
    step = np.array([[c, -s, a * dt * v], [s, c, b * dt * v], [0, 0, 1]])
    return T @ step


@pytest.mark.parametrize("real_time", [None, (2, 10)])
def test_mpc_drives_around_a_disk_with_sqp(stream, real_time):
    N, dt, radius, margin = 30, 0.1, 0.5, 0.3
    center = np.array([2.0, 0.05])
    h = mpc.Horizon(mpc.Carter(wheel_radius=R_WHEEL, track_width=TRACK), steps=N, dt=dt)
    goal = np.array([[1, 0, 4.0], [0, 1, 0], [0, 0, 1]], np.float32)
    h.track_pose(np.broadcast_to(goal, (1, N + 1, 3, 3)).astype(np.float32),
                 weight=[1.0, 1.0, 0.2])
    h.control_effort(weight=0.01)
    h.control_bounds(-30.0, 30.0)
    h.disk_obstacles(np.array([[[center[0], center[1], radius]]], np.float32), margin=margin)
    ctrl = h.build(method="sqp", real_time=real_time)
    assert isinstance(ctrl.solver, pycunls.SequentialQuadraticMinimizer)
    T, closest = np.eye(3), np.inf
    for _ in range(80):
        u0 = ctrl.step(stream, pose=T[None].astype(np.float32)).numpy()[0]
        assert np.all(np.abs(u0) <= 30.0 + 1e-3)
        T = carter_plant(T, u0, dt)
        closest = min(closest, np.hypot(T[0, 2] - center[0], T[1, 2] - center[1]))
    assert closest >= radius + margin - 0.02, f"clearance {closest:.3f}"
    assert np.hypot(T[0, 2] - 4.0, T[1, 2]) < 0.1, "goal not reached"


def test_mpc_build_checks_the_options_class():
    h = mpc.Horizon(mpc.Carter(wheel_radius=R_WHEEL, track_width=TRACK), steps=5, dt=0.1)
    h.control_effort(weight=0.01)
    with pytest.raises(ValueError, match="SequentialQuadraticMinimizerOptions"):
        h.build(options=pycunls.AugmentedLagrangianMinimizerOptions(), method="sqp")
    with pytest.raises(ValueError, match="method must be"):
        h.build(method="lm")
