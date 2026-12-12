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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "cunls/common/helper.h"
#include "cunls/common/log.h"
#include "cunls/minimizer/constrained/sequential_quadratic_minimizer.h"
#include "cunls/minimizer/linear_system/linear_system.h"
#include "cunls/minimizer/problem/residual_batch.h"
#include "cunls/state/state_batch.h"
#include "cunls/state/vector_state_batch.h"

namespace cunls {
namespace {

constexpr int kThreads = 256;
/// Rejections the QP damping needs to escalate from 1e-4 to its cap 1e8; added
/// to max_consecutive_rejected_steps (as Levenberg-Marquardt widens it).
constexpr int kDampingEscalation = 12;

unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

// Read-back slots (d_out_).
constexpr int kOutObjective = 0;
constexpr int kOutMaxViolation = 1;
constexpr int kOutRunning = 2;
constexpr int kOutPending = 3;  ///< Line search: running subproblems without an accepted step.
constexpr int kNumOut = 4;

/// A subproblem still iterating: its outcome (a TerminationReason) is not determined yet.
constexpr int kRunning = static_cast<int>(TerminationReason::NotDetermined);

__host__ __device__ constexpr int Reason(TerminationReason reason) {
  return static_cast<int>(reason);
}

/// InteriorPointQp::Outcome() of a subproblem whose QP failed before its first step.
constexpr int kQpFailed = static_cast<int>(internal::QpOutcome::kFailed);

__device__ __forceinline__ int ProblemOf(const int *map, size_t i) {
  return map != nullptr ? map[i] : 0;
}

/** Atomic max of a non-negative float (IEEE order equals int order for v >= 0). */
__device__ __forceinline__ void AtomicMaxNonNegative(float *address, float v) {
  atomicMax(reinterpret_cast<int *>(address), __float_as_int(fmaxf(v, 0.f)));
}

__global__ void fill_kernel(float *x, size_t n, float value) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) {
    x[i] = value;
  }
}

__global__ void fill_int_kernel(int *x, size_t n, int value) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) {
    x[i] = value;
  }
}

void FillInt(cudaStream_t stream, int *x, size_t n, int value) {
  if (n == 0) {
    return;
  }
  fill_int_kernel<<<Blocks(n), kThreads, 0, stream>>>(x, n, value);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

void Fill(cudaStream_t stream, float *x, size_t n, float value) {
  if (n == 0) {
    return;
  }
  fill_kernel<<<Blocks(n), kThreads, 0, stream>>>(x, n, value);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

void Zero(cudaStream_t stream, float *x, size_t n) {
  if (n > 0) {
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(x, 0, n * sizeof(float), stream));
  }
}

/** active[p] = whether subproblem p is still running (its QP is solved). */
__global__ void qp_active_kernel(size_t num_problems, const int *status, int *active) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems) {
    active[p] = status[p] == kRunning ? 1 : 0;
  }
}

/** row_active[col] = whether the column's subproblem is still running. */
__global__ void row_active_kernel(size_t n, const int *row_problem, const int *status,
                                  int *row_active) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) {
    row_active[i] = status[ProblemOf(row_problem, i)] == kRunning ? 1 : 0;
  }
}

/** predicted[p] = (-gᵀδ) - ½ δᵀHδ. */
__global__ void predicted_kernel(size_t num_problems, const float *curvature, float *predicted) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems) {
    predicted[p] -= 0.5f * curvature[p];
  }
}

/** Line-search start: running subproblems try the full step (no step where the QP failed). */
__global__ void line_search_start_kernel(size_t num_problems, const int *status,
                                         const int *qp_outcome, float *alpha, float *accepted) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems) {
    return;
  }
  const bool running = status[p] == kRunning && qp_outcome[p] != kQpFailed;
  alpha[p] = running ? 1.f : 0.f;
  accepted[p] = running ? -1.f : 0.f;  // -1: pending
}

/**
 * Accepts a pending subproblem's trial when it lowers the l1 merit
 * f + ν Σ violation (or its QP step is negligible), else halves its step.
 * Counts the subproblems still pending into *pending.
 */
__global__ void line_search_accept_kernel(size_t num_problems, const float *objective,
                                          const float *violation, const float *trial_objective,
                                          const float *trial_violation, const float *nu,
                                          const float *step_squared, float tiny_step, float *alpha,
                                          float *accepted, float *pending) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems || accepted[p] >= 0.f) {
    return;
  }
  const float phi = objective[p] + nu[p] * violation[p];
  const float trial = trial_objective[p] + nu[p] * trial_violation[p];
  // A finite trial only: a tiny step across a factor's domain boundary is not taken.
  if (isfinite(trial) && (trial < phi || step_squared[p] <= tiny_step)) {
    accepted[p] = alpha[p];
    return;
  }
  alpha[p] *= 0.5f;
  atomicAdd(pending, 1.f);
}

/** Line-search end: pending subproblems take no step. */
__global__ void line_search_end_kernel(size_t num_problems, float *accepted) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems && accepted[p] < 0.f) {
    accepted[p] = 0.f;
  }
}

/**
 * Per-subproblem stopping rules and damping after a step (see the class
 * description). The damping of an accepted step is the curvature the model
 * missed along it: with the objective f(α) at the accepted length α, the
 * secant curvature 2 (f(α) - f(0) + α l) / α² (l = -gᵀδ the model's linear
 * decrease) less the model's δᵀHδ, per unit ‖δ‖²; never below 0.3 λ.
 */
__global__ void control_kernel(size_t num_problems, const float *objective,
                               const float *previous_objective, const float *violation_sum,
                               const float *previous_violation, const float *violation_max,
                               const float *previous_violation_max, const int *qp_outcome,
                               const float *step_squared, const float *predicted,
                               const float *curvature, const float *accepted, const float *nu,
                               float tolerance, float state_tolerance,
                               float relative_decrease_tolerance, int max_stalled,
                               float initial_damping, float max_penalty, int *stalled,
                               float *lambda, float *penalty, int *status) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems || status[p] != kRunning) {
    return;
  }
  if (!isfinite(objective[p]) || !isfinite(violation_sum[p])) {
    status[p] = Reason(TerminationReason::NonFiniteCost);
    return;
  }
  const bool feasible = violation_max[p] <= tolerance;
  // A failed QP is a rejected step: more damping, no convergence test (its
  // step is no solution); repeated failures stop the subproblem.
  if (qp_outcome[p] == kQpFailed) {
    lambda[p] = fminf(fmaxf(10.f * lambda[p], fmaxf(initial_damping, 1e-4f)), 1e8f);
    stalled[p] += 1;
    if (max_stalled > 0 && stalled[p] >= max_stalled) {
      status[p] = Reason(TerminationReason::NonFiniteStep);
    }
    return;
  }
  // Stationary: the QP's own step is negligible, or the objective change it
  // predicts is (float32 noise of a solved QP). The magnitude: a step that
  // raises the objective to restore feasibility predicts a negative decrease.
  // The QP was solved at the point before the step: it must have been
  // feasible there too, or a step that only restores feasibility (its
  // predicted change measured where the objective was flat) would stop a
  // subproblem that can still descend.
  const bool small = step_squared[p] <= state_tolerance;
  const bool flat = fabsf(predicted[p]) <= relative_decrease_tolerance * fabsf(objective[p]);
  if (feasible && previous_violation_max[p] <= tolerance && (small || flat)) {
    status[p] = small ? Reason(TerminationReason::StateTolerance)
                      : Reason(TerminationReason::RelativeReductionTolerance);
    return;
  }
  // The QP's multipliers at the elastic penalty (ν = 1.1 max |z| + 1e-3) while
  // the violation stops falling: the solution needs a larger multiplier than
  // M allows. Raising M is progress, not a stall.
  const bool saturated = nu[p] >= 0.99f * (1.1f * penalty[p]);
  const bool stuck = !(violation_sum[p] < 0.9f * previous_violation[p]);
  if (!feasible && saturated && stuck && penalty[p] < max_penalty) {
    penalty[p] = fminf(10.f * penalty[p], max_penalty);
    stalled[p] = 0;
    return;
  }
  const bool progress = accepted[p] > 0.f && !small;
  stalled[p] = progress ? 0 : stalled[p] + 1;
  // Levenberg-Marquardt-style damping of the QP: shorter, steeper steps after a
  // rejection (the linearization misses the constraints' curvature), longer
  // ones after a success.
  const float a = accepted[p];
  if (a > 0.f) {
    const float linear = predicted[p] + 0.5f * curvature[p];
    const float secant = 2.f * (objective[p] - previous_objective[p] + a * linear) / (a * a);
    const float missing = (secant - curvature[p]) / fmaxf(step_squared[p], 1e-30f);
    lambda[p] = fmaxf(0.3f * lambda[p], isfinite(missing) ? missing : 0.f);
  } else {
    lambda[p] = fminf(fmaxf(10.f * lambda[p], fmaxf(initial_damping, 1e-4f)), 1e8f);
  }
  if (max_stalled > 0 && stalled[p] >= max_stalled) {
    // No more progress: at a feasible point that is convergence, as for Gauss-Newton.
    status[p] = feasible ? Reason(TerminationReason::NoCostDecrease)
                         : Reason(TerminationReason::Infeasible);
  }
}

/** The running subproblems, the objective sum and the largest violation into d_out. */
__global__ void report_kernel(size_t num_problems, const int *status, const float *objective,
                              const float *violation_max, float *out) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems) {
    return;
  }
  atomicAdd(out + kOutObjective, objective[p]);
  AtomicMaxNonNegative(out + kOutMaxViolation, violation_max[p]);
  if (status[p] == kRunning) {
    atomicAdd(out + kOutRunning, 1.f);
  }
}

/** Without free states: NoFreeStates where the constraints hold, Infeasible where not. */
__global__ void no_free_status_kernel(size_t num_problems, const float *violation_max,
                                      float tolerance, int *status) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems) {
    status[p] = violation_max[p] <= tolerance ? Reason(TerminationReason::NoFreeStates)
                                              : Reason(TerminationReason::Infeasible);
  }
}

/** Subproblems still iterating at the end of a converging call ran out of iterations. */
__global__ void finish_status_kernel(size_t num_problems, int *status) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems && status[p] == kRunning) {
    status[p] = Reason(TerminationReason::MaxIterations);
  }
}

/** Host-side size signature of the problem's structure (reuse_structure). */
std::vector<size_t> SizeSignature(const Problem &problem) {
  std::vector<size_t> signature;
  signature.push_back(problem.NumProblems());
  for (const StateBatch *batch : problem.GetStateBatches()) {
    signature.push_back(reinterpret_cast<size_t>(batch));
    signature.push_back(batch->NumActiveStates());
    signature.push_back(batch->NumConstStates());
    // Bounds added or removed (or other bounded components) change the QP's bound rows; new
    // values in the same arrays do not.
    const bool bounded = HasBoxBounds(batch);
    signature.push_back(bounded ? 1 : 0);
    signature.push_back(
        bounded ? reinterpret_cast<size_t>(
                      dynamic_cast<const BoxBoundedStates *>(batch)->BoundedComponentOffsets())
                : 0);
  }
  const auto &residual_batches = problem.GetResidualBatches();
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    signature.push_back(reinterpret_cast<size_t>(residual_batches[i].GetFactorBatch()));
    signature.push_back(residual_batches[i].GetFactorBatch()->NumActiveFactors());
    signature.push_back(problem.NumStatePointers(i));
  }
  return signature;
}

/** x ⊞ step for every state batch. */
void Plus(cudaStream_t stream, StateBatchOps &state_ops, const MinimizerState &x,
          const dvector<float> &step, MinimizerState &out) {
  std::vector<const float *> in;
  for (const auto &v : x.GetStates()) {
    in.push_back(v.data());
  }
  std::vector<float *> result;
  for (auto &v : out.GetStates()) {
    result.push_back(v.data());
  }
  state_ops.Plus(stream, in, step, result);
}

/** The subproblems of `summary` that stopped for `reason`. */
size_t Count(const MinimizerSummary &summary, TerminationReason reason) {
  const auto r = static_cast<size_t>(reason);
  return r < summary.num_problems_by_reason.size() ? summary.num_problems_by_reason[r] : 0;
}

/** The summary's message. */
std::string Describe(const MinimizerSummary &s, const SequentialQuadraticMinimizerOptions &options,
                     size_t num_problems) {
  std::ostringstream out;
  out.precision(4);
  if (options.base_options.real_time) {
    out << "Real-time solve: " << s.num_iterations
        << " SQP iterations; the per-subproblem outcome is in SubproblemTerminationReasons().";
    return out.str();
  }
  const TerminationReason reason = s.termination_reason;
  if (s.Converged()) {
    out << "Converged: every subproblem is feasible (max violation " << s.max_violation
        << " <= constraint_tolerance " << options.constraint_tolerance
        << ") and stationary; objective " << s.initial_cost << " -> " << s.final_cost << " in "
        << s.num_iterations << " SQP iterations (" << s.num_inner_iterations
        << " interior-point iterations).";
  } else if (reason == TerminationReason::NonFiniteCost) {
    out << "Failed: " << Count(s, TerminationReason::NonFiniteCost) << " of " << num_problems
        << " subproblems reached a non-finite objective, constraint value or step. Fix: check "
           "that measurements and initial states are finite and that every factor and "
           "constraint is defined at the states.";
  } else if (reason == TerminationReason::NonFiniteStep) {
    out << "Failed: the QP of " << Count(s, TerminationReason::NonFiniteStep) << " of "
        << num_problems
        << " subproblems kept failing (a failed factorization or a non-finite direction, also "
           "at the largest damping). Fix: check the problem for a free gauge or an "
           "unconstrained state (pycunls.diagnose), and that the linear solver suits it.";
  } else if (reason == TerminationReason::Infeasible) {
    out << "Not converged: " << Count(s, TerminationReason::Infeasible) << " of " << num_problems
        << " subproblems make no progress while their constraints do not hold (max violation "
        << s.max_violation
        << "): the constraints cannot be met together near the reached point, or need a "
           "multiplier above max_elastic_penalty. Fix: check the constraints and bounds of those "
           "subproblems (SubproblemTerminationReasons() names them), scale the constraint rows "
           "(the batch scale), or start from another guess.";
  } else if (reason == TerminationReason::MaxIterations) {
    out << "Not converged: " << Count(s, TerminationReason::MaxIterations) << " of " << num_problems
        << " subproblems still iterating after " << s.num_iterations
        << " SQP iterations (max violation " << s.max_violation
        << "). Fix: raise base_options.max_num_iterations, or start closer to a feasible "
           "point.";
  } else {
    out << "Not determined.";
  }
  return out.str();
}

}  // namespace

SequentialQuadraticMinimizer::SequentialQuadraticMinimizer(
    const SequentialQuadraticMinimizerOptions &options)
    : options_(options) {
  auto reject = [](const std::string &what) {
    const std::string msg = "SequentialQuadraticMinimizer: " + what;
    LogError(msg);
    throw std::invalid_argument(msg);
  };
  if (!(options.constraint_tolerance > 0.f)) {
    reject("constraint_tolerance must be positive (got " +
           std::to_string(options.constraint_tolerance) + "). Fix: e.g. 1e-4.");
  }
  if (!(options.elastic_penalty > 0.f)) {
    reject("elastic_penalty must be positive (got " + std::to_string(options.elastic_penalty) +
           "). Fix: e.g. 10.");
  }
  if (!(options.relative_decrease_tolerance >= 0.f)) {
    reject("relative_decrease_tolerance must be >= 0 (got " +
           std::to_string(options.relative_decrease_tolerance) + "). Fix: e.g. 1e-6.");
  }
  if (!(options.initial_damping >= 0.f)) {
    reject("initial_damping must be >= 0 (got " + std::to_string(options.initial_damping) +
           "). Fix: e.g. 1e-6.");
  }
  if (!(options.max_elastic_penalty >= options.elastic_penalty)) {
    reject("max_elastic_penalty must be at least elastic_penalty (got " +
           std::to_string(options.max_elastic_penalty) + " and " +
           std::to_string(options.elastic_penalty) + "). Fix: e.g. 1e6.");
  }
  if (!(options.regularization > 0.f)) {
    reject("regularization must be positive (got " + std::to_string(options.regularization) +
           "). Fix: e.g. 1e-6.");
  }
  if (options.qp_iterations == 0 || options.base_options.max_num_iterations == 0) {
    reject("qp_iterations and base_options.max_num_iterations must be positive (got " +
           std::to_string(options.qp_iterations) + " and " +
           std::to_string(options.base_options.max_num_iterations) + "). Fix: e.g. 25 and 30.");
  }
  if (options.base_options.linear_system != LinearSystemType::Assembled) {
    reject(
        "base_options.linear_system must be Assembled (got SchurComplement): the interior "
        "point adds its row weights to the assembled normal equations. Fix: set "
        "LinearSystemType::Assembled.");
  }
  if (options.base_options.column_scaling != ColumnScaling::None) {
    reject(
        "base_options.column_scaling must be None (got HessianDiagonal). Fix: set "
        "ColumnScaling::None.");
  }
  if (options.base_options.sparse_linear_solver_type == SparseLinearSolverType::BlockSparsePCG) {
    LogWarning(
        "SequentialQuadraticMinimizer: BlockSparsePCG solves the interior point's normal "
        "equations inexactly; their row weights span many orders of magnitude, so its directions "
        "can be too inaccurate to converge. Prefer an exact solver (BlockSparseCholesky, cuDSS, "
        "the dense solvers, BlockTridiagonal).");
  }
  system_.linear_system = internal::CreateLinearSystem(options.base_options);
}

void SequentialQuadraticMinimizer::Initialize(cudaStream_t stream, const Problem &problem) {
  if (internal::StreamIsCapturing(stream)) {
    const std::string msg =
        "SequentialQuadraticMinimizer::Initialize: the stream is being captured into a CUDA "
        "graph, but the setup synchronizes (got a capturing stream, expected none). Fix: call "
        "Initialize() before the capture.";
    LogError(msg);
    throw std::invalid_argument(msg);
  }
  problem.CheckDevice("SequentialQuadraticMinimizer::Initialize", stream, &device_);
  SetUp(stream, problem);
}

void SequentialQuadraticMinimizer::SetUp(cudaStream_t stream, const Problem &problem) {
  structure_ = {};
  const MinimizerOptions &base = options_.base_options;
  internal::RejectConstraintLosses(problem, "SequentialQuadraticMinimizer");
  internal::SetUpStructure(stream, problem, base, state_ops_, system_);
  for (StateBatch *batch : problem.GetStateBatches()) {
    RefreshDerivedStateData(batch, stream);
  }
  current_.Recreate(stream, problem);
  trial_.Recreate(stream, problem);
  num_problems_ = problem.NumProblems();
  const size_t num_free = state_ops_.NumReducedStates();

  for (auto *v : {&nu_, &objective_, &previous_objective_, &previous_violation_,
                  &previous_violation_max_, &penalty_, &violation_sum_, &violation_max_,
                  &trial_objective_, &trial_violation_sum_, &trial_violation_max_, &alpha_,
                  &accepted_alpha_, &step_squared_, &curvature_, &lambda_, &predicted_}) {
    v->resize(num_problems_);
  }
  for (auto *v : {&status_, &stalled_, &qp_active_}) {
    v->resize(num_problems_);
  }
  d_out_.resize(kNumOut);
  h_out_.resize(kNumOut);
  reason_counts_.resize(kNumTerminationReasons);
  h_reason_counts_.resize(kNumTerminationReasons);
  // Without free states only the merit is evaluated (the constraints may still be violated):
  // the rows and the merit layout are set up, the objective's system is not.
  partition_.Build(stream, problem, current_, num_free);
  problem.PrepareStatePointers(stream);
  rows_.SetUp(stream, problem, *system_.linear_system, system_.factor_jacobians.data(), partition_,
              static_cast<int>(num_free));
  qp_.SetUp(rows_, num_free, num_problems_);
  for (auto *v : {&neg_gradient_, &curvature_step_, &scaled_step_}) {
    v->resize(num_free);
  }
  row_active_.resize(num_free);

  // The merit's cost layout (one cost per factor, constraint segments zero) and
  // its evaluation scratch.
  const auto &residual_batches = problem.GetResidualBatches();
  size_t num_costs = 0, max_residuals = 0, max_factors = 0;
  for (const auto &rb : residual_batches) {
    const FactorBatch *fb = rb.GetFactorBatch();
    num_costs += fb->NumActiveFactors();
    max_residuals = std::max(max_residuals, fb->NumActiveFactors() * fb->ResidualsSize());
    max_factors = std::max(max_factors, fb->NumActiveFactors());
  }
  merit_costs_.resize(num_costs);
  Zero(stream, merit_costs_.data(), num_costs);
  merit_residual_floats_ = max_residuals;
  merit_scratch_.resize(max_residuals + ResidualBatchWorkspaceNumFloats(max_factors));

  if (num_free == 0) {
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
    structure_.problem = &problem;
    structure_.signature = SizeSignature(problem);
    return;
  }
  // The objective's system at the current states (sizes the shared helpers'
  // buffers; the solver analyzed the pattern, which covers the constraint
  // batches too, in SetUpStructure).
  Zero(stream, system_.factor_jacobians.data(), system_.factor_jacobians.size());
  Zero(stream, system_.residuals.data(), system_.residuals.size());
  internal::BuildSystem(stream, problem, current_, base, system_, scratch_, &rows_.IsObjective());
  system_.step.resize(system_.rhs.size());
  // One constraint term now, so that its buffer exists before a real-time call
  // is captured in a CUDA graph (the interior point assembles it every iteration).
  if (rows_.Pairs().num_constraint_rows > 0) {
    system_.linear_system->AssembleConstraintTerm(stream, system_.factor_jacobians.data(),
                                                  rows_.IsConstraint());
  }
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  structure_.problem = &problem;
  structure_.signature = SizeSignature(problem);
}

void SequentialQuadraticMinimizer::EvaluateMerit(cudaStream_t stream, const Problem &problem,
                                                 const MinimizerState &state, float *objective,
                                                 float *violation_sum, float *violation_max) {
  // The objective: the non-constraint batches' factor costs at their places in
  // the cost layout (the constraint batches' segments stay zero from the setup).
  const auto &residual_batches = problem.GetResidualBatches();
  const auto &state_pointers = state.GetStatePointers();
  const std::vector<bool> &objective_batches = rows_.IsObjective();
  float *cost = merit_costs_.data();
  float *residuals = merit_scratch_.data();
  float *workspace = residuals + merit_residual_floats_;
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    const size_t n = residual_batches[i].GetFactorBatch()->NumActiveFactors();
    if (objective_batches[i] && n > 0 &&
        !residual_batches[i].Evaluate(stream, workspace, residuals, state_pointers[i].data(), cost,
                                      nullptr)) {
      const std::string msg = "SequentialQuadraticMinimizer: residual batch " + std::to_string(i) +
                              " failed to evaluate its cost (its FactorBatch::Evaluate() "
                              "returned false). Fix: check the factor's inputs.";
      LogError(msg);
      throw std::runtime_error(msg);
    }
    cost += n;
  }
  partition_.SumFactorCosts(stream, merit_costs_.data(), objective);
  rows_.Violations(stream, state, violation_sum, violation_max);
}

MinimizerSummary SequentialQuadraticMinimizer::Minimize(cudaStream_t stream, Problem &problem) {
  const MinimizerOptions &base = options_.base_options;
  const bool fixed = base.real_time;
  const bool set_up = base.reuse_structure && structure_.problem == &problem &&
                      SizeSignature(problem) == structure_.signature;
  if (internal::StreamIsCapturing(stream)) {
    std::string msg;
    if (!fixed) {
      msg =
          "SequentialQuadraticMinimizer::Minimize: the stream is being captured into a CUDA "
          "graph, but a converging solve reads its progress back every iteration (got "
          "real_time=false, expected true). Fix: set base_options.real_time, or solve outside "
          "the capture.";
    } else if (!set_up) {
      msg =
          "SequentialQuadraticMinimizer::Minimize: the stream is being captured into a CUDA "
          "graph, but this call sets up the problem's structure, which synchronizes (got no "
          "set-up structure, expected one). Fix: set base_options.reuse_structure and call "
          "Initialize(stream, problem) before the capture.";
    } else {
      // Numeric differentiation of a constraint batch builds and synchronizes its cache, and
      // the alternating iterate buffers change its inputs: not capturable.
      const std::vector<bool> &constraint = rows_.IsConstraint();
      for (size_t i = 0; i < constraint.size(); ++i) {
        if (constraint[i] && problem.JacobianModeFor(i, options_.base_options.jacobian_mode) ==
                                 JacobianMode::kNumeric) {
          msg =
              "SequentialQuadraticMinimizer::Minimize: the stream is being captured into a CUDA "
              "graph, but constraint residual batch " +
              std::to_string(i) +
              " is numerically differentiated, which synchronizes (got JacobianMode::kNumeric, "
              "expected kAnalytic for a captured call). Fix: give the constraint an analytic "
              "Jacobian, or solve outside the capture.";
          break;
        }
      }
    }
    if (!msg.empty()) {
      LogError(msg);
      throw std::invalid_argument(msg);
    }
  }
  problem.CheckDevice("SequentialQuadraticMinimizer::Minimize", stream, &device_);
  auto range = profiler_domain_.CreateDomainRange("Minimize");
  const auto start = std::chrono::steady_clock::now();
  MinimizerSummary summary;
  auto done = [&]() {
    summary.message = Describe(summary, options_, num_problems_);
    summary.solve_time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (!fixed) {
      LogMessage("{}", summary.message);
    }
    return summary;
  };
  if (!set_up) {
    SetUp(stream, problem);
  }

  // Bounded components start inside their box; then the iterate's copies.
  const size_t num_free = state_ops_.NumReducedStates();
  if (num_free > 0) {
    rows_.ClampToBounds(stream, problem);
  }
  for (StateBatch *batch : problem.GetStateBatches()) {
    RefreshDerivedStateData(batch, stream);
  }
  current_.Recreate(stream, problem);
  trial_.Recreate(stream, problem);

  const unsigned pb = Blocks(num_problems_);
  auto read_back = [&]() {
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(h_out_.data(), d_out_.data(), kNumOut * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  };
  auto report = [&]() {
    Zero(stream, d_out_.data(), kNumOut);
    report_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, status_.data(), objective_.data(),
                                               violation_max_.data(), d_out_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  };
  summary.num_free_parameters = num_free;
  if (num_free == 0) {
    // Nothing to optimize, but the constraints may still be violated: NoFreeStates where they
    // hold, Infeasible where not. A real-time call reads nothing back.
    EvaluateMerit(stream, problem, current_, objective_.data(), violation_sum_.data(),
                  violation_max_.data());
    no_free_status_kernel<<<pb, kThreads, 0, stream>>>(
        num_problems_, violation_max_.data(), options_.constraint_tolerance, status_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    if (fixed) {
      summary.initial_cost = summary.final_cost = std::numeric_limits<float>::quiet_NaN();
      return done();
    }
    report();
    internal::CountTerminationReasons(stream, status_.data(), num_problems_, reason_counts_.data());
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(h_reason_counts_.data(), reason_counts_.data(),
                                        kNumTerminationReasons * sizeof(unsigned int),
                                        cudaMemcpyDeviceToHost, stream));
    read_back();
    summary.initial_cost = summary.final_cost = h_out_[kOutObjective];
    summary.max_violation = h_out_[kOutMaxViolation];
    internal::SetTermination(h_reason_counts_.data(), summary);
    return done();
  }

  // Start: every subproblem running, the merit at the initial states.
  FillInt(stream, status_.data(), num_problems_, kRunning);
  FillInt(stream, stalled_.data(), num_problems_, 0);
  Fill(stream, lambda_.data(), num_problems_, options_.initial_damping);
  Fill(stream, penalty_.data(), num_problems_, options_.elastic_penalty);
  EvaluateMerit(stream, problem, current_, objective_.data(), violation_sum_.data(),
                violation_max_.data());
  summary.initial_cost = std::numeric_limits<float>::quiet_NaN();
  if (!fixed) {
    report();
    read_back();
    summary.initial_cost = h_out_[kOutObjective];
  }

  internal::QpOptions qp_options;
  qp_options.iterations = options_.qp_iterations;
  qp_options.tolerance = options_.qp_tolerance;
  qp_options.regularization = options_.regularization;
  qp_options.fixed = fixed;
  qp_options.warm_start = options_.qp_warm_start;
  internal::QpInputs qp_inputs;
  qp_inputs.neg_gradient = neg_gradient_.data();
  qp_inputs.damping = lambda_.data();
  qp_inputs.elastic_penalty = penalty_.data();
  qp_inputs.active = qp_active_.data();
  qp_inputs.row_active = num_problems_ > 1 ? &row_active_ : nullptr;
  LinearSystem &linear = *system_.linear_system;
  const int *row_problem = partition_.RowProblem();
  const size_t line_search_steps = base.max_line_search_steps;
  for (summary.num_iterations = 0; summary.num_iterations < base.max_num_iterations;) {
    auto it_range = profiler_domain_.CreateDomainRange("Iteration");
    // 1. Linearization: the objective (H, -g) without the constraint batches,
    // then the constraints (c, A).
    internal::BuildSystem(stream, problem, current_, base, system_, scratch_, &rows_.IsObjective());
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(neg_gradient_.data(), system_.rhs.data(),
                                        num_free * sizeof(float), cudaMemcpyDeviceToDevice,
                                        stream));
    rows_.Linearize(stream, problem, current_, base, system_.numeric_diff);
    qp_active_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, status_.data(), qp_active_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    if (num_problems_ > 1) {
      row_active_kernel<<<Blocks(num_free), kThreads, 0, stream>>>(
          num_free, row_problem, status_.data(), row_active_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
    // 2. The QP.
    {
      auto qp_range = profiler_domain_.CreateDomainRange("QP");
      summary.num_inner_iterations += qp_.Solve(stream, linear, rows_, qp_inputs, qp_options);
    }
    const dvector<float> &step = qp_.Step();
    // The QP's predicted objective decrease, -gᵀδ - ½ δᵀHδ, per subproblem.
    linear.MultiplyHessian(stream, step, curvature_step_);
    partition_.SumRows(stream, neg_gradient_.data(), step.data(), nullptr, predicted_.data());
    partition_.SumRows(stream, curvature_step_.data(), step.data(), nullptr, curvature_.data());
    predicted_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, curvature_.data(),
                                                  predicted_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    // 3. Line search on the l1 merit function, its weight ν from this QP's
    // multipliers (not the largest of the call: the large multipliers of the
    // first, far-from-feasible iterations would block the later steps along
    // curved constraints).
    auto ls_range = profiler_domain_.CreateDomainRange("LineSearch");
    qp_.MeritWeights(stream, rows_, nu_.data());
    partition_.SumRows(stream, step.data(), nullptr, nullptr, step_squared_.data());
    line_search_start_kernel<<<pb, kThreads, 0, stream>>>(
        num_problems_, status_.data(), qp_.Outcome(), alpha_.data(), accepted_alpha_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    for (size_t j = 0; j <= line_search_steps; ++j) {
      partition_.ScaleRows(stream, alpha_.data(), step.data(), scaled_step_.data());
      Plus(stream, state_ops_, current_, scaled_step_, trial_);
      EvaluateMerit(stream, problem, trial_, trial_objective_.data(), trial_violation_sum_.data(),
                    trial_violation_max_.data());
      Zero(stream, d_out_.data() + kOutPending, 1);
      line_search_accept_kernel<<<pb, kThreads, 0, stream>>>(
          num_problems_, objective_.data(), violation_sum_.data(), trial_objective_.data(),
          trial_violation_sum_.data(), nu_.data(), step_squared_.data(),
          base.state_tolerance * 1e-4f, alpha_.data(), accepted_alpha_.data(),
          d_out_.data() + kOutPending);
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      if (!fixed) {
        THROW_ON_CUDA_ERROR(cudaMemcpyAsync(h_out_.data() + kOutPending,
                                            d_out_.data() + kOutPending, sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
        THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
        if (h_out_[kOutPending] == 0.f) {
          break;
        }
      }
    }
    line_search_end_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, accepted_alpha_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    // 4. The accepted steps (0 for the others), the merit there, the stopping rules.
    partition_.ScaleRows(stream, accepted_alpha_.data(), step.data(), scaled_step_.data());
    Plus(stream, state_ops_, current_, scaled_step_, trial_);
    std::swap(current_, trial_);
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(previous_objective_.data(), objective_.data(),
                                        num_problems_ * sizeof(float), cudaMemcpyDeviceToDevice,
                                        stream));
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(previous_violation_.data(), violation_sum_.data(),
                                        num_problems_ * sizeof(float), cudaMemcpyDeviceToDevice,
                                        stream));
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(previous_violation_max_.data(), violation_max_.data(),
                                        num_problems_ * sizeof(float), cudaMemcpyDeviceToDevice,
                                        stream));
    EvaluateMerit(stream, problem, current_, objective_.data(), violation_sum_.data(),
                  violation_max_.data());
    control_kernel<<<pb, kThreads, 0, stream>>>(
        num_problems_, objective_.data(), previous_objective_.data(), violation_sum_.data(),
        previous_violation_.data(), violation_max_.data(), previous_violation_max_.data(),
        qp_.Outcome(), step_squared_.data(), predicted_.data(), curvature_.data(),
        accepted_alpha_.data(), nu_.data(), options_.constraint_tolerance, base.state_tolerance,
        options_.relative_decrease_tolerance,
        static_cast<int>(base.max_consecutive_rejected_steps) + kDampingEscalation,
        options_.initial_damping, options_.max_elastic_penalty, stalled_.data(), lambda_.data(),
        penalty_.data(), status_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    summary.num_iterations++;
    if (!fixed) {
      report();
      read_back();
      LogMessage("SQP iteration {}: objective {}, max violation {}, {} of {} subproblems running",
                 summary.num_iterations, h_out_[kOutObjective], h_out_[kOutMaxViolation],
                 h_out_[kOutRunning], num_problems_);
      if (h_out_[kOutRunning] == 0.f) {
        break;
      }
    }
  }

  Copy(stream, current_, problem);
  if (qp_.HasRows()) {
    rows_.WriteMultipliers(stream, qp_.Multipliers());
  }
  report();
  if (fixed) {
    summary.initial_cost = summary.final_cost = std::numeric_limits<float>::quiet_NaN();
    return done();
  }
  // Why each subproblem stopped, counted and read back with the final slots.
  finish_status_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, status_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  internal::CountTerminationReasons(stream, status_.data(), num_problems_, reason_counts_.data());
  THROW_ON_CUDA_ERROR(cudaMemcpyAsync(h_reason_counts_.data(), reason_counts_.data(),
                                      kNumTerminationReasons * sizeof(unsigned int),
                                      cudaMemcpyDeviceToHost, stream));
  read_back();
  summary.final_cost = h_out_[kOutObjective];
  summary.max_violation = h_out_[kOutMaxViolation];
  internal::SetTermination(h_reason_counts_.data(), summary);
  return done();
}

}  // namespace cunls
