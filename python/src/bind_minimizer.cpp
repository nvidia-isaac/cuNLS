/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Bindings for the minimizers: the Minimizer interface (minimize, initialize,
// subproblem_termination_reasons) and GaussNewtonMinimizer,
// LevenbergMarquardtMinimizer, AugmentedLagrangianMinimizer and
// SequentialQuadraticMinimizer (the RANSAC minimizers are in bind_ransac.cpp), and
// SolutionGradient, the backward pass (gradients of a solution by implicit differentiation).
//
// Every minimizer follows the same pattern:
//   1. Construct with its options struct (fixed for the minimizer's lifetime).
//   2. Call minimize(stream, problem) -> MinimizerSummary (on the interface).
//
// The minimize() wrapper releases the GIL before entering the C++ solver
// so that other Python threads (or async tasks) are not blocked during what
// can be a long-running GPU computation.  If the Problem contains a
// CustomFactorBatch whose evaluate() calls back into Python, the trampoline
// in PyFactorBatch re-acquires the GIL for the duration of that callback.

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "cunls/common/cuda_stream.h"
#include "cunls/common/helper.h"
#include "cunls/common/log.h"
#include "cunls/minimizer/backward/solution_gradient.h"
#include "cunls/minimizer/constrained/augmented_lagrangian_minimizer.h"
#include "cunls/minimizer/constrained/sequential_quadratic_minimizer.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/minimizer/unconstrained/gauss_newton_minimizer.h"
#include "cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h"

using cunls::LogError;  // used by THROW_ON_CUDA_ERROR

namespace {

using DeviceMatrix = nb::ndarray<float, nb::ndim<2>, nb::device::cuda, nb::c_contig>;

/** A zero-copy CUDA view (DLPack) of `rows` x `cols` floats owned by `owner`. */
DeviceMatrix View(const float *data, size_t rows, size_t cols, const cunls::Problem &problem,
                  nb::handle owner) {
  const size_t shape[2] = {rows, cols};
  return DeviceMatrix(const_cast<float *>(data), 2, shape, owner, nullptr, nb::dtype<float>(),
                      nb::device::cuda::value, problem.Device());
}

const cunls::StateBatch &StateBatchAt(const cunls::Problem &problem, size_t k) {
  const auto &batches = problem.GetStateBatches();
  if (k >= batches.size()) {
    throw nb::index_error(("state batch " + std::to_string(k) + " out of range (the problem has " +
                           std::to_string(batches.size()) + ")")
                              .c_str());
  }
  return *batches[k];
}

const cunls::FactorBatch &FactorBatchAt(const cunls::Problem &problem, size_t i) {
  const auto &batches = problem.GetResidualBatches();
  if (i >= batches.size()) {
    throw nb::index_error(("residual batch " + std::to_string(i) +
                           " out of range (the problem has " + std::to_string(batches.size()) + ")")
                              .c_str());
  }
  return *batches[i].GetFactorBatch();
}

/**
 * The problem of `gradient`'s last initialize(), or a Python error with the fix (also when its
 * sizes changed since: a view of the live sizes could exceed the buffers).
 */
const cunls::Problem &SetUpProblem(const cunls::SolutionGradient &gradient) {
  const cunls::Problem *problem = gradient.SetUpProblem();
  if (problem == nullptr) {
    throw nb::value_error(
        "SolutionGradient: not initialized (got no problem, expected one). Fix: call "
        "initialize(stream, problem) first.");
  }
  if (!gradient.SizesMatch()) {
    throw nb::value_error(
        "SolutionGradient: the problem's sizes (active or constant states, factors) changed since "
        "initialize() (got other sizes, expected those set up). Fix: call "
        "initialize(stream, problem) again.");
  }
  return *problem;
}

}  // namespace

void bind_minimizer(nb::module_ &m) {
  nb::class_<cunls::Minimizer>(
      m, "Minimizer",
      "The interface of every minimizer (GaussNewtonMinimizer, LevenbergMarquardtMinimizer, "
      "AugmentedLagrangianMinimizer, SequentialQuadraticMinimizer, the RANSAC minimizers): "
      "minimize() returns a MinimizerSummary, subproblem_termination_reasons() the outcome "
      "per subproblem. Not constructible; accepts any of them. A minimizer's options are fixed "
      "at construction.")
      .def(
          "minimize",
          [](cunls::Minimizer &self, cunls::CudaStream &stream, cunls::Problem &problem) {
            cunls::MinimizerSummary summary;
            {
              nb::gil_scoped_release release;
              DeviceScope scope(problem.Device());
              summary = self.Minimize(stream.GetStream(), problem);
            }
            return summary;
          },
          nb::arg("stream"), nb::arg("problem"),
          "Minimize the problem from its current states (subject to its constraint batches and "
          "bounds for the constrained minimizers); the states are updated in place. Returns a "
          "MinimizerSummary.")
      .def(
          "initialize",
          [](cunls::Minimizer &self, cunls::CudaStream &stream, cunls::Problem &problem) {
            nb::gil_scoped_release release;
            DeviceScope scope(problem.Device());
            self.Initialize(stream.GetStream(), problem);
          },
          nb::arg("stream"), nb::arg("problem"),
          "Set the problem's structure up without solving: the part of a first minimize() "
          "call that synchronizes (Hessian pattern, subproblem maps, the linear solver's "
          "analysis). Optional: minimize() does it itself when the structure is not set up. "
          "Call it before capturing minimize() in a CUDA graph (real_time and reuse_structure "
          "set; in base_options for Levenberg-Marquardt). Leaves the states unchanged; "
          "synchronizes the stream. Raises "
          "ValueError on a stream being captured.")
      .def(
          "subproblem_termination_reasons",
          [](const cunls::Minimizer &self) {
            return device_to_numpy(self.SubproblemTerminationReasons(), self.NumSubproblems());
          },
          "The last minimize() call's TerminationReason value of every subproblem "
          "(Problem.set_problem_partition), as a numpy int array: e.g. "
          "np.flatnonzero(r >= int(TerminationReason.MaxIterations)) lists the subproblems "
          "that did not converge.")
      .def_prop_ro(
          "subproblem_termination_reasons_ptr",
          [](const cunls::Minimizer &self) {
            return reinterpret_cast<uintptr_t>(self.SubproblemTerminationReasons());
          },
          "Device pointer to subproblem_termination_reasons() (one int32 per subproblem, 0 before "
          "the first solve); valid until the next setup. SolutionGradient reads the reasons "
          "there: write a saved copy back to differentiate an earlier solve.");

  nb::class_<cunls::GaussNewtonMinimizer, cunls::Minimizer>(
      m, "GaussNewtonMinimizer",
      "Gauss-Newton: solves the undamped normal equations and takes every step that lowers "
      "the cost. Needs every gauge fixed (a singular system fails); prefer "
      "LevenbergMarquardtMinimizer unless the problem is well constrained. Construct with "
      "options: MinimizerOptions.")
      .def(nb::init<const cunls::MinimizerOptions &>(),
           nb::arg("options") = cunls::MinimizerOptions());

  nb::class_<cunls::LevenbergMarquardtMinimizer, cunls::Minimizer>(
      m, "LevenbergMarquardtMinimizer",
      "Levenberg-Marquardt: Gauss-Newton with an adaptive damping per subproblem; the robust "
      "default. Construct with options: LevenbergMarquardtMinimizerOptions (its base_options "
      "holds the common MinimizerOptions).")
      .def(nb::init<const cunls::LevenbergMarquardtMinimizerOptions &>(),
           nb::arg("options") = cunls::LevenbergMarquardtMinimizerOptions());

  // --- Augmented Lagrangian outer loop for problems with constraint batches ---
  nb::class_<cunls::AugmentedLagrangianMinimizerOptions, cunls::LevenbergMarquardtMinimizerOptions>(
      m, "AugmentedLagrangianMinimizerOptions",
      "Options of AugmentedLagrangianMinimizer: those of its private inner Levenberg-Marquardt "
      "solver (the LevenbergMarquardtMinimizerOptions fields: damping, base_options with the "
      "linear solver and tolerances) and of the outer loop. Four base_options fields set the "
      "budget of a call, with or without constraint batches: max_num_iterations caps a "
      "subproblem's full inner solve (its first after it is feasible, and every subproblem's in "
      "the last outer iteration; without constraint batches every subproblem is feasible from "
      "the start, so this caps a bounds-only solve; default 50); max_line_search_steps is the "
      "line search of the inner solves (default 10 here); real_time runs a fixed budget without "
      "host synchronization (exactly max_outer_iterations outer iterations of inner_iterations "
      "inner iterations, the last max_num_iterations; costs in the summary are NaN; without "
      "constraint batches nothing is read back, status NotDetermined, so the call can be "
      "captured in a CUDA graph once the structure is set up: initialize() before the "
      "capture); reuse_structure skips the structure setup of a call whose problem structure "
      "is unchanged.")
      .def(nb::init<>())
      .def(
          "__copy__",
          [](const cunls::AugmentedLagrangianMinimizerOptions &self) {
            return cunls::AugmentedLagrangianMinimizerOptions(self);
          },
          "A copy (copy.copy): the options of a new minimizer, leaving these unchanged.")
      .def_rw("constraint_tolerance",
              &cunls::AugmentedLagrangianMinimizerOptions::constraint_tolerance,
              "Feasibility: |c| <= tol (equalities), c <= tol (inequalities). Default: 1e-4.")
      .def_rw("max_outer_iterations",
              &cunls::AugmentedLagrangianMinimizerOptions::max_outer_iterations,
              "Maximum number of multiplier updates. Default: 20.")
      .def_rw("inner_iterations", &cunls::AugmentedLagrangianMinimizerOptions::inner_iterations,
              "Iteration cap of the inner solves while infeasible. Default: 5.")
      .def_rw("initial_penalty", &cunls::AugmentedLagrangianMinimizerOptions::initial_penalty,
              "Initial penalty rho0. Default: 10.")
      .def_rw("penalty_increase", &cunls::AugmentedLagrangianMinimizerOptions::penalty_increase,
              "Penalty growth factor beta. Default: 10.")
      .def_rw("max_penalty", &cunls::AugmentedLagrangianMinimizerOptions::max_penalty,
              "Penalty cap. Default: 1e8.")
      .def_rw("violation_decrease", &cunls::AugmentedLagrangianMinimizerOptions::violation_decrease,
              "Required violation decrease eta before the penalty grows. Default: 0.25.")
      .def_rw("warm_start", &cunls::AugmentedLagrangianMinimizerOptions::warm_start,
              "Start from the previous call's multipliers and penalties. Default: False.")
      .def_rw("max_bound_refinements",
              &cunls::AugmentedLagrangianMinimizerOptions::max_bound_refinements,
              "Box-bounded states: at most this many extra solves per inner iteration holding "
              "the free components the step would push through their bound (exactly this many "
              "with base_options.real_time). Default: 3.");

  nb::class_<cunls::AugmentedLagrangianMinimizer, cunls::Minimizer>(
      m, "AugmentedLagrangianMinimizer",
      "Augmented Lagrangian solver for problems with constraint factor batches "
      "(ConstraintFactorBatch, BoundFactorBatchN) or box-bounded states "
      "(VectorStateBatch.set_bounds), with a private inner Levenberg-Marquardt solver built "
      "from options (an AugmentedLagrangianMinimizerOptions).")
      .def(nb::init<const cunls::AugmentedLagrangianMinimizerOptions &>(),
           nb::arg("options") = cunls::AugmentedLagrangianMinimizerOptions())
      .def(
          "subproblem_violations",
          [](const cunls::AugmentedLagrangianMinimizer &self) {
            return device_to_numpy(self.SubproblemViolations(), self.NumSubproblems());
          },
          "Every subproblem's largest constraint violation after the last outer iteration of "
          "the last minimize() call, as a numpy float array.");
  // --- Sequential quadratic programming: constraints and bounds without penalties ---
  nb::class_<cunls::SequentialQuadraticMinimizerOptions>(
      m, "SequentialQuadraticMinimizerOptions",
      "Options of SequentialQuadraticMinimizer. base_options (MinimizerOptions) sets the linear "
      "solver and the budget: max_num_iterations is the SQP iterations of a call (default 30 "
      "here), max_line_search_steps the step halvings on the l1 merit function (default 5 "
      "here), state_tolerance the stationarity test of a feasible subproblem, "
      "max_consecutive_rejected_steps (plus the damping's escalation room) the iterations "
      "without progress before a subproblem stops, real_time a fixed budget without host "
      "synchronization (capturable after initialize() with reuse_structure), jacobian_mode "
      "also for the constraint batches. linear_system must be Assembled and column_scaling "
      "None.")
      .def(nb::init<>())
      .def(
          "__copy__",
          [](const cunls::SequentialQuadraticMinimizerOptions &self) {
            return cunls::SequentialQuadraticMinimizerOptions(self);
          },
          "A copy (copy.copy): the options of a new minimizer, leaving these unchanged.")
      .def_rw("base_options", &cunls::SequentialQuadraticMinimizerOptions::base_options,
              "MinimizerOptions: linear solver, Jacobian mode and budget (see the class).")
      .def_rw("constraint_tolerance",
              &cunls::SequentialQuadraticMinimizerOptions::constraint_tolerance,
              "Feasibility of the scaled rows: |c| <= tol (equalities), c <= tol "
              "(inequalities). Default: 1e-4.")
      .def_rw("qp_iterations", &cunls::SequentialQuadraticMinimizerOptions::qp_iterations,
              "Interior-point iterations of one QP at most (exactly this many in real time); "
              "each assembles the constraint rows' part of the normal equations and solves "
              "them twice. Default: 25.")
      .def_rw("qp_tolerance", &cunls::SequentialQuadraticMinimizerOptions::qp_tolerance,
              "A subproblem's QP stops when its average complementarity falls below this. "
              "Default: 1e-7.")
      .def_rw("initial_elastic_penalty",
              &cunls::SequentialQuadraticMinimizerOptions::initial_elastic_penalty,
              "Initial price of a unit violation of a linearized constraint row (elastic QP "
              "rows), per subproblem; it grows x10 (up to max_elastic_penalty) while the QP's "
              "multipliers reach it and the violation stops falling. Default: 10.")
      .def_rw("max_elastic_penalty",
              &cunls::SequentialQuadraticMinimizerOptions::max_elastic_penalty,
              "Largest elastic penalty; a subproblem still infeasible without progress at it "
              "stops as Infeasible. Default: 1e6.")
      .def_rw("regularization", &cunls::SequentialQuadraticMinimizerOptions::regularization,
              "Added to the diagonal of the normal equations. Default: 1e-6.")
      .def_rw("relative_reduction_tolerance",
              &cunls::SequentialQuadraticMinimizerOptions::relative_reduction_tolerance,
              "A feasible subproblem whose QP predicts an objective change (in magnitude) below "
              "this fraction of its objective has converged (as LevenbergMarquardtMinimizerOptions"
              ".relative_reduction_tolerance). Default: 1e-6.")
      .def_rw("qp_warm_start", &cunls::SequentialQuadraticMinimizerOptions::qp_warm_start,
              "Start each QP's interior point from the previous QP's multipliers (also across "
              "calls with base_options.reuse_structure on the same structure) instead of the "
              "cold start. Default: False.")
      .def_rw("initial_lambda", &cunls::SequentialQuadraticMinimizerOptions::initial_lambda,
              "Initial damping lambda of every subproblem's QP (as "
              "LevenbergMarquardtMinimizerOptions.initial_lambda): after an accepted step it "
              "becomes the curvature the model missed along the step (at least 0.3x its value), "
              "after a rejected one x10; never above 1e8. Default: 1e-6.");

  nb::class_<cunls::SequentialQuadraticMinimizer, cunls::Minimizer>(
      m, "SequentialQuadraticMinimizer",
      "Sequential quadratic programming for problems with constraint factor batches "
      "(ConstraintFactorBatch, BoundFactorBatchN) or box-bounded states "
      "(VectorStateBatch.set_bounds, articulation joint limits): per iteration a QP "
      "(Gauss-Newton objective, linearized constraints, bounds) solved by a batched interior "
      "point on the problem's own linear solver, then an l1 merit line search; every decision "
      "per subproblem. A Minimizer beside AugmentedLagrangianMinimizer: no penalty grows, the "
      "constraints hold to constraint_tolerance at convergence (in float32). Constraint "
      "batches are read through their scaled values and Jacobians (numeric Jacobians and Warp "
      "factors included; no robust loss on a constraint). Construct with options (a "
      "SequentialQuadraticMinimizerOptions; defaults when omitted).")
      .def(nb::init<const cunls::SequentialQuadraticMinimizerOptions &>(),
           nb::arg("options") = cunls::SequentialQuadraticMinimizerOptions())
      .def(
          "subproblem_violations",
          [](const cunls::SequentialQuadraticMinimizer &self) {
            return device_to_numpy(self.SubproblemViolations(), self.NumSubproblems());
          },
          "Every subproblem's largest scaled constraint violation at the last minimize() call's "
          "final states, as a numpy float array.");

  nb::enum_<cunls::BackwardStatus>(
      m, "BackwardStatus", nb::is_arithmetic(),
      "Per-subproblem outcome of SolutionGradient.backward, ordered by severity: NotDetermined "
      "(real time: not checked), Ok, NoFreeStates, NotConverged (the forward solve stopped early: "
      "gradient of the final linearization), "
      "SingularSystem (H not factorable at the solution: zero gradients).")
      .value("NotDetermined", cunls::BackwardStatus::kNotDetermined,
             "Not checked: a real-time solve does not determine whether it converged.")
      .value("Ok", cunls::BackwardStatus::kOk, "Gradient at a converged solution.")
      .value("NoFreeStates", cunls::BackwardStatus::kNoFreeStates,
             "Every state constant: zero gradients.")
      .value("NotConverged", cunls::BackwardStatus::kNotConverged,
             "The forward solve did not converge: gradient of the linearization at the final "
             "states.")
      .value("SingularSystem", cunls::BackwardStatus::kSingularSystem,
             "H at the solution could not be factored: the subproblem's gradients are zero.");

  nb::class_<cunls::BackwardSummary>(m, "BackwardSummary", "Result of SolutionGradient.backward.")
      .def_ro("status", &cunls::BackwardSummary::status,
              "Most severe BackwardStatus over the subproblems (NotDetermined in real time).")
      .def_ro("num_problems_by_status", &cunls::BackwardSummary::num_problems_by_status,
              "Subproblems per BackwardStatus value (empty in real time).")
      .def_ro("message", &cunls::BackwardSummary::message, "What happened, with the fix.")
      .def_ro("time_ms", &cunls::BackwardSummary::time_ms, "Host wall time [ms].")
      .def("__repr__", [](const cunls::BackwardSummary &s) {
        return std::string("BackwardSummary(status=") + cunls::ToString(s.status) + ", message='" +
               s.message + "')";
      });

  nb::class_<cunls::SolutionGradient>(
      m, "SolutionGradient",
      "Gradients of a loss L(x*) on a minimizer's solution x* with respect to the problem's "
      "inputs, by implicit differentiation (one linear solve with the minimizer's system). After "
      "minimizer.minimize(stream, problem): initialize(stream, problem) once per structure, write "
      "dL/dx* into solution_cotangents(k), call backward(stream, problem), then read "
      "residual_cotangents(i) (dL/dr of every factor's raw residuals; the input z of a factor has "
      "the gradient (dr/dz)^T rbar) and constant_state_gradients(k). Robust losses: the robust "
      "weights are frozen at the solution. AugmentedLagrangianMinimizer: active bounds have zero "
      "sensitivity; constraint batches get the cotangent of their constraint values. The "
      "minimizer must outlive this object (it is kept alive).")
      .def(
          "__init__",
          [](cunls::SolutionGradient *self, cunls::Minimizer &minimizer, float damping) {
            new (self) cunls::SolutionGradient(minimizer, cunls::SolutionGradientOptions{damping});
          },
          nb::arg("minimizer"), nb::arg("damping") = 0.0f, nb::keep_alive<1, 2>(),
          "The gradient of the solutions of a GaussNewtonMinimizer, LevenbergMarquardtMinimizer "
          "or AugmentedLagrangianMinimizer (bounds and constraints; raises ValueError for "
          "another minimizer). damping: mu of the system (H + mu diag H) lambda = xbar; 0 "
          "(default) gives the exact gradient, a small positive value a gradient for problems "
          "with a gauge freedom no constant state fixes (at the cost of a bias).")
      .def(
          "initialize",
          [](cunls::SolutionGradient &self, cunls::CudaStream &stream,
             const cunls::Problem &problem) {
            nb::gil_scoped_release release;
            DeviceScope scope(problem.Device());
            self.Initialize(stream.GetStream(), problem);
          },
          nb::arg("stream"), nb::arg("problem"), nb::keep_alive<1, 3>(),
          "Set up for problem (the one the minimizer solves): sizes every buffer, "
          "solution_cotangents start at zero. Call again when the structure changes. Allocates "
          "and synchronizes the stream.")
      .def(
          "backward",
          [](cunls::SolutionGradient &self, cunls::CudaStream &stream,
             const cunls::Problem &problem) {
            nb::gil_scoped_release release;
            DeviceScope scope(problem.Device());
            return self.Backward(stream.GetStream(), problem);
          },
          nb::arg("stream"), nb::arg("problem"),
          "Gradients of the last minimize(problem)'s solution: reads solution_cotangents, writes "
          "residual_cotangents and constant_state_gradients. Allocates nothing; with "
          "base_options.real_time reads nothing back (capturable). Returns a BackwardSummary. "
          "Raises ValueError if problem is not the one of initialize() and of the minimizer's "
          "last solve.")
      .def(
          "subproblem_statuses",
          [](cunls::SolutionGradient &self) {
            const cunls::Problem &problem = SetUpProblem(self);
            const size_t shape[1] = {problem.NumProblems()};
            return nb::ndarray<int, nb::ndim<1>, nb::device::cuda, nb::c_contig>(
                const_cast<int *>(self.SubproblemStatuses()), 1, shape, nb::find(&self), nullptr,
                nb::dtype<int>(), nb::device::cuda::value, problem.Device());
          },
          "After backward(): the BackwardStatus value of every subproblem, a CUDA array (DLPack) "
          "of num_problems int32 owned by this object. Also written in real time, where every "
          "subproblem that is not SingularSystem or NoFreeStates is NotDetermined.")
      .def(
          "solution_cotangents",
          [](cunls::SolutionGradient &self, size_t k) {
            const cunls::Problem &problem = SetUpProblem(self);
            const auto &batch = StateBatchAt(problem, k);
            return View(self.SolutionCotangents(k), batch.NumActiveStates(), batch.TangentSize(),
                        problem, nb::find(&self));
          },
          nb::arg("k"),
          "dL/dx* of state batch k for the next backward(): a writable CUDA array (DLPack) of "
          "num_active_states x tangent_size floats owned by this object (tangent rows; rows of "
          "constant states are ignored).")
      .def(
          "residual_cotangents",
          [](cunls::SolutionGradient &self, size_t i) {
            const cunls::Problem &problem = SetUpProblem(self);
            const auto &batch = FactorBatchAt(problem, i);
            return View(self.ResidualCotangents(i), batch.NumActiveFactors(), batch.ResidualsSize(),
                        problem, nb::find(&self));
          },
          nb::arg("i"),
          "After backward(): dL/dr of residual batch i, a CUDA array (DLPack) of "
          "num_active_factors x residuals_size floats owned by this object.")
      .def(
          "adjoints",
          [](cunls::SolutionGradient &self, size_t k) {
            const cunls::Problem &problem = SetUpProblem(self);
            const auto &batch = StateBatchAt(problem, k);
            return View(self.Adjoints(k), batch.NumActiveStates(), batch.TangentSize(), problem,
                        nb::find(&self));
          },
          nb::arg("k"),
          "After backward(): lambda = (H + mu diag H)^-1 xbar of state batch k, a CUDA array "
          "(DLPack) of num_active_states x tangent_size floats owned by this object (constant "
          "rows are 0). dL/dtheta = -lambda^T d(grad F)/dtheta for any input theta: "
          "residual_cotangents gives the part through the residual values; the part through "
          "the Jacobians (sum r^T d(J lambda)/dtheta, zero at zero residual) needs lambda.")
      .def(
          "constant_state_gradients",
          [](cunls::SolutionGradient &self, size_t k) {
            const cunls::Problem &problem = SetUpProblem(self);
            const auto &batch = StateBatchAt(problem, k);
            return View(self.ConstantStateGradients(k), batch.NumActiveStates(),
                        batch.TangentSize(), problem, nb::find(&self));
          },
          nb::arg("k"),
          "After backward(): dL/d(state) of state batch k's constant states, a CUDA array "
          "(DLPack) of num_active_states x tangent_size floats owned by this object (free rows "
          "are 0).");
}
