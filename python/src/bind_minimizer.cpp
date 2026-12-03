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

// Bindings for the minimizers: the Minimizer base with GaussNewtonMinimizer
// and LevenbergMarquardtMinimizer, and the augmented Lagrangian around them.
//
// Both minimizers follow the same pattern:
//   1. Construct with an options struct (MinimizerOptions or LM-specific).
//   2. Call minimize(stream, problem) -> MinimizerSummary (on the base).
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
#include "cunls/minimizer/augmented_lagrangian_minimizer.h"
#include "cunls/minimizer/backward/solution_gradient.h"
#include "cunls/minimizer/gauss_newton_minimizer.h"
#include "cunls/minimizer/levenberg_marquardt_minimizer.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/problem/problem.h"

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

/** The problem of `gradient`'s last initialize(), or a Python error with the fix. */
const cunls::Problem &SetUpProblem(const cunls::SolutionGradient &gradient) {
  const cunls::Problem *problem = gradient.SetUpProblem();
  if (problem == nullptr) {
    throw nb::value_error(
        "SolutionGradient: not initialized (got no problem, expected one). Fix: call "
        "initialize(stream, problem) first.");
  }
  return *problem;
}

}  // namespace

void bind_minimizer(nb::module_ &m) {
  nb::enum_<cunls::BackwardStatus>(
      m, "BackwardStatus", nb::is_arithmetic(),
      "Per-subproblem outcome of Minimizer.backward, ordered by severity: Ok, NoFreeStates, "
      "NotConverged (the forward solve stopped early: gradient of the final linearization), "
      "SingularSystem (H not factorable at the solution: zero gradients).")
      .value("Ok", cunls::BackwardStatus::kOk, "Gradient at a converged (or real-time) solution.")
      .value("NoFreeStates", cunls::BackwardStatus::kNoFreeStates,
             "Every state constant: zero gradients.")
      .value("NotConverged", cunls::BackwardStatus::kNotConverged,
             "The forward solve did not converge: gradient of the linearization at the final "
             "states.")
      .value("SingularSystem", cunls::BackwardStatus::kSingularSystem,
             "H at the solution could not be factored: the subproblem's gradients are zero.");

  nb::class_<cunls::BackwardSummary>(m, "BackwardSummary", "Result of SolutionGradient.backward.")
      .def_ro("status", &cunls::BackwardSummary::status,
              "Most severe BackwardStatus over the subproblems (Ok in real time).")
      .def_ro("num_problems_by_status", &cunls::BackwardSummary::num_problems_by_status,
              "Subproblems per BackwardStatus value (empty in real time).")
      .def_ro("message", &cunls::BackwardSummary::message, "What happened, with the fix.")
      .def_ro("time_ms", &cunls::BackwardSummary::time_ms, "Host wall time [ms].")
      .def("__repr__", [](const cunls::BackwardSummary &s) {
        return std::string("BackwardSummary(status=") + cunls::ToString(s.status) + ", message='" +
               s.message + "')";
      });

  auto minimizer =
      nb::class_<cunls::Minimizer>(
          m, "Minimizer",
          "Common base of GaussNewtonMinimizer and LevenbergMarquardtMinimizer. Not "
          "constructible; accepts either.")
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
              "Minimize the problem's cost from its current states; the states are updated in "
              "place. Returns a MinimizerSummary.")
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
              "options", [](const cunls::Minimizer &self) { return self.Options(); },
              "Options the minimizer runs with (a copy; for Levenberg-Marquardt the base options "
              "with max_consecutive_rejected_steps widened by the damping's escalation room).");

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

  nb::enum_<cunls::AugmentedLagrangianMinimizerStatus>(
      m, "AugmentedLagrangianMinimizerStatus",
      "Outcome of AugmentedLagrangianMinimizer.minimize(); the summary's message explains it.")
      .value("Converged", cunls::AugmentedLagrangianMinimizerStatus::kConverged,
             "Every subproblem is feasible and stationary.")
      .value("MaxOuterIterations", cunls::AugmentedLagrangianMinimizerStatus::kMaxOuterIterations,
             "Some subproblem ran out of outer iterations (raise max_outer_iterations).")
      .value("MaxPenalty", cunls::AugmentedLagrangianMinimizerStatus::kMaxPenalty,
             "Some subproblem cannot reduce its violation at max_penalty (likely infeasible).")
      .value("NotDetermined", cunls::AugmentedLagrangianMinimizerStatus::kNotDetermined,
             "Convergence was not checked: a real-time call without constraint batches reads "
             "nothing back. converged() is False.")
      .value("InnerSolveFailed", cunls::AugmentedLagrangianMinimizerStatus::kInnerSolveFailed,
             "The inner solve of some subproblem stopped on a non-finite cost or step (a factor "
             "returned NaN or Inf, or the system is singular), feasible or not.");

  nb::class_<cunls::AugmentedLagrangianMinimizerSummary>(
      m, "AugmentedLagrangianMinimizerSummary", "Summary of a constrained minimization run.")
      .def_ro("status", &cunls::AugmentedLagrangianMinimizerSummary::status,
              "AugmentedLagrangianMinimizerStatus: Converged, MaxOuterIterations, MaxPenalty, "
              "InnerSolveFailed or NotDetermined.")
      .def_ro("outer_iterations", &cunls::AugmentedLagrangianMinimizerSummary::outer_iterations,
              "Outer (multiplier update) iterations performed.")
      .def_ro("inner_iterations", &cunls::AugmentedLagrangianMinimizerSummary::inner_iterations,
              "Inner minimizer iterations, summed over the outer iterations.")
      .def_ro("max_violation", &cunls::AugmentedLagrangianMinimizerSummary::max_violation,
              "Largest constraint violation over all rows and subproblems (compare with "
              "constraint_tolerance).")
      .def_ro("initial_cost", &cunls::AugmentedLagrangianMinimizerSummary::initial_cost,
              "Objective (cost of the non-constraint factors) before the solve.")
      .def_ro("final_cost", &cunls::AugmentedLagrangianMinimizerSummary::final_cost,
              "Objective after the solve (NaN in real time).")
      .def_ro("num_problems", &cunls::AugmentedLagrangianMinimizerSummary::num_problems,
              "Number of subproblems (Problem.set_problem_partition; 1 without).")
      .def_ro("num_converged", &cunls::AugmentedLagrangianMinimizerSummary::num_converged,
              "Subproblems that are feasible and stationary.")
      .def_ro("num_max_penalty", &cunls::AugmentedLagrangianMinimizerSummary::num_max_penalty,
              "Subproblems stopped at the penalty cap (constraints likely infeasible).")
      .def_ro("num_inner_failed", &cunls::AugmentedLagrangianMinimizerSummary::num_inner_failed,
              "Subproblems whose inner solve stopped on a non-finite cost or step.")
      .def_ro("message", &cunls::AugmentedLagrangianMinimizerSummary::message,
              "The outcome and, when not converged, the likely causes and what to try.")
      .def_ro("solve_time_ms", &cunls::AugmentedLagrangianMinimizerSummary::solve_time_ms,
              "Wall time of the minimize() call in milliseconds.")
      .def("converged", &cunls::AugmentedLagrangianMinimizerSummary::Converged,
           "status == AugmentedLagrangianMinimizerStatus.Converged.")
      .def("__repr__", [](const cunls::AugmentedLagrangianMinimizerSummary &s) {
        return "AugmentedLagrangianMinimizerSummary(outer_iterations=" +
               std::to_string(s.outer_iterations) +
               ", inner_iterations=" + std::to_string(s.inner_iterations) +
               ", max_violation=" + std::to_string(s.max_violation) +
               ", final_cost=" + std::to_string(s.final_cost) +
               ", converged=" + std::to_string(s.num_converged) + "/" +
               std::to_string(s.num_problems) + ")";
      });

  auto augmented_lagrangian =
      nb::class_<cunls::AugmentedLagrangianMinimizer>(
          m, "AugmentedLagrangianMinimizer",
          "Augmented Lagrangian solver for problems with constraint factor batches "
          "(ConstraintFactorBatch, BoundFactorBatchN) or box-bounded states "
          "(VectorStateBatch.set_bounds), with a private inner Levenberg-Marquardt solver built "
          "from options (an AugmentedLagrangianMinimizerOptions).")
          .def(nb::init<const cunls::AugmentedLagrangianMinimizerOptions &>(),
               nb::arg("options") = cunls::AugmentedLagrangianMinimizerOptions())
          .def(
              "minimize",
              [](cunls::AugmentedLagrangianMinimizer &self, cunls::CudaStream &stream,
                 cunls::Problem &problem) {
                cunls::AugmentedLagrangianMinimizerSummary summary;
                {
                  nb::gil_scoped_release release;
                  DeviceScope scope(problem.Device());
                  summary = self.Minimize(stream.GetStream(), problem);
                }
                return summary;
              },
              nb::arg("stream"), nb::arg("problem"),
              "Minimize the objective subject to the constraint batches. Returns a "
              "AugmentedLagrangianMinimizerSummary.")
          .def(
              "initialize",
              [](cunls::AugmentedLagrangianMinimizer &self, cunls::CudaStream &stream,
                 cunls::Problem &problem) {
                nb::gil_scoped_release release;
                DeviceScope scope(problem.Device());
                self.Initialize(stream.GetStream(), problem);
              },
              nb::arg("stream"), nb::arg("problem"),
              "Set the problem's structure up without solving: the part of a first minimize() "
              "call that synchronizes (constraint maps, bounded columns, the inner solver's "
              "setup). "
              "Optional: minimize() does it itself when the structure is not set up. Call it "
              "before capturing minimize() in a CUDA graph (base_options.real_time and "
              "reuse_structure set, no constraint batches). Leaves the states unchanged; the "
              "multipliers and penalties of a new constraint layout start as in a first call. "
              "Synchronizes the stream. Raises ValueError on a stream being captured.")
          .def_prop_rw(
              "options",
              [](const cunls::AugmentedLagrangianMinimizer &self) { return self.Options(); },
              [](cunls::AugmentedLagrangianMinimizer &self,
                 const cunls::AugmentedLagrangianMinimizerOptions &options) {
                self.SetOptions(options);
              },
              "Options of the following calls (a copy; assign a modified one). Assigning changes "
              "the outer loop and the budget (base_options.max_num_iterations, "
              "max_line_search_steps, real_time, reuse_structure) and keeps the warm-start state; "
              "the inner solver keeps the damping, linear solver and tolerances it was built with "
              "(create a new minimizer to change those).")
          .def(
              "subproblem_termination_reasons",
              [](const cunls::AugmentedLagrangianMinimizer &self) {
                return device_to_numpy(self.SubproblemTerminationReasons(), self.NumSubproblems());
              },
              "The TerminationReason value of every subproblem's last inner solve in the last "
              "minimize() call (Problem.set_problem_partition), as a numpy int array.");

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
          "The gradient of a GaussNewtonMinimizer's or LevenbergMarquardtMinimizer's solutions. "
          "damping: mu of the system (H + mu diag H) lambda = xbar; 0 (default) gives the exact "
          "gradient, a small positive value a gradient for problems with a gauge freedom no "
          "constant state fixes (at the cost of a bias).")
      .def(
          "__init__",
          [](cunls::SolutionGradient *self, cunls::AugmentedLagrangianMinimizer &minimizer,
             float damping) {
            new (self) cunls::SolutionGradient(minimizer, cunls::SolutionGradientOptions{damping});
          },
          nb::arg("minimizer"), nb::arg("damping") = 0.0f, nb::keep_alive<1, 2>(),
          "The gradient of an AugmentedLagrangianMinimizer's solutions (bounds and constraints).")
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
