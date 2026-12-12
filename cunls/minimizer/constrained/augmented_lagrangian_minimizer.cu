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

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cunls/common/helper.h"
#include "cunls/common/log.h"
#include "cunls/minimizer/constrained/augmented_lagrangian_minimizer.h"
#include "cunls/minimizer/device_reduction.h"
#include "cunls/minimizer/linear_system/sparse_matrix.h"
#include "cunls/minimizer/problem/residual_batch.h"
#include "cunls/minimizer/problem_partition.h"
#include "cunls/robustifier/trivial_loss_function_batch.h"
#include "cunls/state/state_batch.h"
#include "cunls/state/state_batch_ops.h"
#include "cunls/state/vector_state_batch.h"

namespace cunls {
namespace {

constexpr int kThreads = 256;

unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

/**
 * Per-subproblem status. kRunning and kPolishing iterate; the positive ones
 * are finished and frozen (InnerSolve::problem_frozen freezes positive
 * entries). kPolishing: feasible at the last check, so its next inner solve
 * runs to convergence (its own full solve), whatever the other subproblems do.
 */
enum Status : int { kPolishing = -1, kRunning = 0, kDone = 1, kStalled = 2, kFailed = 3 };

/// A violation above this fraction of the previous one is stagnating.
constexpr float kStagnation = 0.9f;

/// Read-back slots of the control kernel.
enum Out : int {
  kMaxViolation = 0,  ///< Over all subproblems.
  kNumRunning = 1,    ///< Subproblems still iterating (kRunning or kPolishing).
  kNumPolishing = 2,  ///< Of those, the ones whose next inner solve is a full solve.
  kNumDone = 3,
  kNumStalled = 4,
  kNumFailed = 5,  ///< Subproblems whose inner solve failed (non-finite cost or step).
  kNumOut = 6,
};

/** Max of non-negative floats through their integer bit patterns (monotone for v >= 0). */
__device__ void AtomicMaxNonNegative(float *address, float v) {
  atomicMax(reinterpret_cast<int *>(address), __float_as_int(v));
}

/** One thread per constraint row of a batch: the row's violation goes into violation[problem]. */
__global__ void violation_kernel(bool inequality, const float *values, size_t num_rows_total,
                                 int rows, const int *factor_problem, float *violation) {
  const size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (idx >= num_rows_total) return;
  const int f = static_cast<int>(idx / rows);
  const int p = factor_problem != nullptr ? factor_problem[f] : 0;
  const float c = values[idx];
  float v = inequality ? fmaxf(c, 0.f) : fabsf(c);
  if (isnan(c)) v = INFINITY;
  AtomicMaxNonNegative(violation + p, v);
}

/**
 * One thread per constraint row of a batch: first-order multiplier update with
 * the factor's current penalty, for subproblems still running after the
 * control step (a finished subproblem keeps the multipliers it finished with).
 */
__global__ void multiplier_kernel(bool inequality, const float *values, size_t num_rows_total,
                                  int rows, const int *factor_problem, const int *status,
                                  const float *penalties, float *multipliers) {
  const size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (idx >= num_rows_total) return;
  const int f = static_cast<int>(idx / rows);
  const int p = factor_problem != nullptr ? factor_problem[f] : 0;
  if (status[p] != kRunning && status[p] != kPolishing) return;
  const float updated = multipliers[idx] + penalties[f] * values[idx];
  multipliers[idx] = inequality ? fmaxf(updated, 0.f) : updated;
}

/**
 * One thread per subproblem: penalty growth per constraint batch, stopping,
 * and the read-back scalars. `inner_reason` (null in real time, where nothing
 * is read back) is the TerminationReason of each subproblem's inner solve: a
 * non-finite cost or step fails the subproblem, whatever its violation.
 *
 * A subproblem is done when it is feasible after an inner solve that ran to
 * convergence: its own full solve (it was kPolishing), or every subproblem's
 * (`full_solve`: the last outer iteration, or real time). With `polish`, a
 * subproblem that is feasible otherwise becomes kPolishing, and one that is
 * no longer feasible after its full solve falls back to kRunning; without
 * it (real time) a feasible subproblem stays kRunning until a full solve.
 */
__global__ void control_kernel(size_t num_problems, int num_constraints, float tolerance,
                               float violation_decrease, float penalty_increase, float max_penalty,
                               bool full_solve, bool polish, const int *at_cap,
                               const int *inner_reason, const float *violation,
                               float *prev_violation, float *penalty, int *status, int *reason,
                               float *violation_max, float *out) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems) return;
  float vp = 0.f;
  for (int c = 0; c < num_constraints; ++c) vp = fmaxf(vp, violation[c * num_problems + p]);
  AtomicMaxNonNegative(out + kMaxViolation, vp);
  violation_max[p] = vp;
  const bool iterating = status[p] == kRunning || status[p] == kPolishing;
  if (iterating && inner_reason != nullptr &&
      (inner_reason[p] == static_cast<int>(TerminationReason::NonFiniteCost) ||
       inner_reason[p] == static_cast<int>(TerminationReason::NonFiniteStep))) {
    status[p] = kFailed;
    reason[p] = inner_reason[p];
  }
  if (status[p] == kRunning || status[p] == kPolishing) {
    // The inner solve just run was a full solve for this subproblem.
    const bool solved_fully = full_solve || status[p] == kPolishing;
    bool stalled = false;
    for (int c = 0; c < num_constraints; ++c) {
      const size_t k = c * num_problems + p;
      const float v = violation[k];
      // Insufficient decrease grows the penalty. After an inner solve cut off by
      // its cap, only a stagnating violation does: a violation still falling is
      // limited by the solve, not the penalty, and a larger penalty would only
      // worsen the conditioning.
      const bool insufficient = !(v <= violation_decrease * prev_violation[k]);
      const bool stagnating = !(v <= kStagnation * prev_violation[k]);
      if (v > tolerance && insufficient && (at_cap[p] == 0 || stagnating)) {
        if (penalty[k] >= max_penalty) {
          // At the cap the multiplier updates alone still shrink the
          // violation linearly; only a stagnating one gives up.
          stalled = stalled || stagnating;
        } else {
          penalty[k] = fminf(penalty[k] * penalty_increase, max_penalty);
        }
      }
      prev_violation[k] = v;
    }
    // Done: feasible after an inner solve that converged on its own
    // (stationary), not one cut off by its iteration cap.
    // The outcome is recorded when the inner solve's reason is known (not in real time).
    if (vp <= tolerance && solved_fully && at_cap[p] == 0) {
      status[p] = kDone;
      if (inner_reason != nullptr) {
        // The final inner solve's own reason: a convergence reason, or why it stopped otherwise
        // (MaxRejectedSteps: feasible, but the solve was not shown to converge).
        reason[p] = inner_reason[p];
      }
    } else if (stalled) {
      status[p] = kStalled;
      if (inner_reason != nullptr) {
        reason[p] = static_cast<int>(TerminationReason::Infeasible);
      }
    } else if (polish) {
      status[p] = vp <= tolerance ? kPolishing : kRunning;
    }
  }
  if (status[p] == kRunning || status[p] == kPolishing) {
    atomicAdd(out + kNumRunning, 1.f);
    if (status[p] == kPolishing) atomicAdd(out + kNumPolishing, 1.f);
  } else if (status[p] == kDone) {
    atomicAdd(out + kNumDone, 1.f);
  } else if (status[p] == kFailed) {
    atomicAdd(out + kNumFailed, 1.f);
  } else {
    atomicAdd(out + kNumStalled, 1.f);
  }
}

/** Subproblems still iterating at the end of a converging call ran out of outer iterations. */
__global__ void finish_reasons_kernel(size_t num_problems, const int *status, int *reason) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems && (status[p] == kRunning || status[p] == kPolishing)) {
    reason[p] = static_cast<int>(TerminationReason::MaxIterations);
  }
}

/**
 * The iteration cap of every subproblem in the next inner solve
 * (InnerSolve::problem_iteration_cap): `polishing_cap` for kPolishing (its
 * full solve), `running_cap` for the others (frozen ones do not iterate).
 */
__global__ void cap_kernel(size_t num_problems, const int *status, int running_cap,
                           int polishing_cap, int *cap) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems) cap[p] = status[p] == kPolishing ? polishing_cap : running_cap;
}

/** factor_values[f] = slots[subproblem(f)] for the factors of one constraint batch. */
__global__ void scatter_slots_kernel(const float *slots, const int *factor_problem,
                                     size_t num_factors, float *factor_values) {
  const size_t f = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (f >= num_factors) return;
  factor_values[f] = slots[factor_problem != nullptr ? factor_problem[f] : 0];
}

/**
 * slots[subproblem(f)] = max(slots, factor_values[f]) over the factors of one constraint batch
 * (penalties and violations are non-negative, +inf included, so their bits order like the
 * floats; `slots` starts at 0).
 */
__global__ void gather_slots_kernel(const float *factor_values, const int *factor_problem,
                                    size_t num_factors, float *slots) {
  const size_t f = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (f >= num_factors) return;
  const float v = fmaxf(factor_values[f], 0.f);
  atomicMax(reinterpret_cast<int *>(slots + (factor_problem != nullptr ? factor_problem[f] : 0)),
            __float_as_int(v));
}

__global__ void decay_penalty_kernel(float *penalty, size_t n, float factor, float floor,
                                     float ceiling) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) penalty[i] = fminf(fmaxf(penalty[i] / factor, floor), ceiling);
}

void Fill(cudaStream_t stream, dvector<float> &v, float value) {
  thrust::fill_n(thrust::cuda::par_nosync.on(stream), thrust::device_pointer_cast(v.data()),
                 v.size(), value);
}

using internal::ConstraintBatchState;

/**
 * Index in the state array of the bounded value of tangent component i (state
 * i / dim, component i % dim): i for a batch whose bounded values are its whole
 * state, or the value at `offsets` within each state of `ambient` floats
 * (BoxBoundedStates::BoundedComponentOffsets), e.g. articulation joint
 * coordinates; -1 for a component without bounds.
 */
__device__ __forceinline__ long long BoundedIndex(size_t i, int dim, int ambient,
                                                  const int *offsets) {
  if (offsets == nullptr) return static_cast<long long>(i);
  const int offset = offsets[i % dim];
  return offset < 0 ? -1 : static_cast<long long>((i / dim) * ambient + offset);
}

/** Clamps the bounded components of the non-constant states (column >= 0) into [lower, upper]. */
__global__ void project_kernel(float *x, const int *column_offsets, const float *lower,
                               const float *upper, size_t n, int dim, int ambient,
                               const int *offsets) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n || column_offsets[i / dim] < 0) return;
  const long long k = BoundedIndex(i, dim, ambient, offsets);
  if (k >= 0) x[k] = fminf(fmaxf(x[k], lower[i]), upper[i]);
}

/**
 * mask[column] = 0 for the bounded components of non-constant states that sit
 * at a bound with `direction` (the right-hand side, minus the gradient)
 * pointing outward. A component within a relative 1e-6 of a bound counts as at
 * it (projection puts it exactly there; this catches float round-off).
 */
__global__ void hold_kernel(const float *x, const int *column_offsets, const float *lower,
                            const float *upper, const float *direction, size_t n, int dim,
                            int ambient, const int *offsets, float *mask) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const int column = column_offsets[i / dim];
  if (column < 0) return;
  const long long k = BoundedIndex(i, dim, ambient, offsets);
  if (k < 0) return;
  const int row = column + static_cast<int>(i % dim);
  const float v = x[k], d = direction[row], lo = lower[i], hi = upper[i];
  const bool at_lower = v <= lo + 1e-6f * (1.f + fabsf(lo));
  const bool at_upper = v >= hi - 1e-6f * (1.f + fabsf(hi));
  if ((at_lower && d <= 0.f) || (at_upper && d >= 0.f)) mask[row] = 0.f;
}

/**
 * Active-set refinement: components still free in `held` (1) but marked 0 in
 * `step_mask` (at a bound, the step pushes outward) become held. Writes
 * extra[i] = 0 for them (1 elsewhere), clears them in `held`, and counts them
 * in *count.
 */
__global__ void hold_outward_kernel(const float *step_mask, float *held, float *extra, int *count,
                                    size_t n) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n) return;
  const bool newly_held = held[i] != 0.f && step_mask[i] == 0.f;
  extra[i] = newly_held ? 0.f : 1.f;
  if (newly_held) {
    held[i] = 0.f;
    atomicAdd(count, 1);
  }
}

/** The bounds of a box-bounded state batch (see BoxBoundedStates). */
const BoxBoundedStates &Bounds(const StateBatch *batch) {
  return *dynamic_cast<const BoxBoundedStates *>(batch);
}

/**
 * Cost of the non-constraint residual batches at the problem's states, read
 * back (synchronizes the stream). `scratch`, `partials` and `d_out` are
 * evaluation buffers.
 */
float ComputeObjective(cudaStream_t stream, const Problem &problem, dvector<float> &scratch,
                       dvector<float> &partials, dvector<float> &d_out) {
  const auto &residual_batches = problem.GetResidualBatches();
  const size_t num_costs = EvaluateFactorCosts(
      stream, residual_batches,
      [&](size_t i) -> float const *const * {
        const bool constraint = dynamic_cast<const ConstraintFactorBatchBase *>(
                                    residual_batches[i].GetFactorBatch()) != nullptr;
        return constraint ? nullptr : problem.DeviceStatePointers(i);
      },
      scratch);
  if (d_out.size() < kNumOut) d_out.resize(kNumOut);
  if (num_costs == 0) return 0.f;
  const size_t num_partials = ReducePartialCount(num_costs);
  if (partials.size() < num_partials) partials.resize(num_partials);
  ReduceSumToDevice(stream, scratch.data(), num_costs, d_out.data(), partials.data());
  float result = 0.f;
  THROW_ON_CUDA_ERROR(
      cudaMemcpyAsync(&result, d_out.data(), sizeof(float), cudaMemcpyDeviceToHost, stream));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  return result;
}

/** The per-factor array of a constraint batch that a slot array mirrors. */
using FactorArray = float *(*)(ConstraintFactorBatchBase *);

float *FactorPenalties(ConstraintFactorBatchBase *batch) { return batch->Penalties(); }
float *FactorViolations(ConstraintFactorBatchBase *batch) { return batch->PreviousViolations(); }

/** array(batch)[f] = slots[constraint, subproblem(f)] for every constraint batch. */
void ScatterSlots(cudaStream_t stream, const std::vector<ConstraintBatchState> &constraints,
                  const dvector<float> &slots, size_t num_problems, FactorArray array) {
  for (size_t c = 0; c < constraints.size(); ++c) {
    const ConstraintBatchState &con = constraints[c];
    if (con.num_factors == 0) continue;
    scatter_slots_kernel<<<Blocks(con.num_factors), kThreads, 0, stream>>>(
        slots.data() + c * num_problems,
        con.factor_problem.size() > 0 ? con.factor_problem.data() : nullptr, con.num_factors,
        array(con.batch));
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
}

/**
 * slots[constraint, subproblem] = the value its factors hold in array(batch) (the largest of
 * them), for a warm start from the batches.
 */
void GatherSlots(cudaStream_t stream, const std::vector<ConstraintBatchState> &constraints,
                 dvector<float> &slots, size_t num_problems, FactorArray array) {
  Fill(stream, slots, 0.f);
  for (size_t c = 0; c < constraints.size(); ++c) {
    const ConstraintBatchState &con = constraints[c];
    if (con.num_factors == 0) continue;
    gather_slots_kernel<<<Blocks(con.num_factors), kThreads, 0, stream>>>(
        array(con.batch), con.factor_problem.size() > 0 ? con.factor_problem.data() : nullptr,
        con.num_factors, slots.data() + c * num_problems);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
}

/** The subproblems of `summary` that stopped for `reason`. */
size_t Count(const MinimizerSummary &summary, TerminationReason reason) {
  const auto r = static_cast<size_t>(reason);
  return r < summary.num_problems_by_reason.size() ? summary.num_problems_by_reason[r] : 0;
}

/** MinimizerSummary::message of a call. */
std::string Describe(const MinimizerSummary &summary,
                     const AugmentedLagrangianMinimizerOptions &options, size_t num_problems) {
  std::ostringstream out;
  out.precision(4);
  if (options.base_options.real_time) {
    out << "Real-time solve: " << summary.num_iterations << " outer iterations, max violation "
        << summary.max_violation << " (tolerance " << options.constraint_tolerance << ").";
    return out.str();
  }
  const TerminationReason reason = summary.termination_reason;
  if (summary.Converged()) {
    out << "Converged: feasible (max violation " << summary.max_violation
        << " <= constraint_tolerance " << options.constraint_tolerance
        << ") and stationary; objective " << summary.initial_cost << " -> " << summary.final_cost
        << " in " << summary.num_iterations << " outer / " << summary.num_inner_iterations
        << " inner iterations.";
  } else if (reason == TerminationReason::NonFiniteCost ||
             reason == TerminationReason::NonFiniteStep) {
    out << "Failed: the inner solve of "
        << Count(summary, TerminationReason::NonFiniteCost) +
               Count(summary, TerminationReason::NonFiniteStep)
        << " of " << num_problems << " subproblems stopped on a non-finite cost or step (objective "
        << summary.initial_cost << " -> " << summary.final_cost
        << "). A factor returns NaN or Inf at the states, or the linear system is singular. "
           "Fix: check that measurements and initial states are finite (pycunls.evaluate "
           "shows the cost per factor batch) and that every gauge is fixed.";
  } else if (reason == TerminationReason::Infeasible) {
    out << "Not converged: " << Count(summary, TerminationReason::Infeasible) << " of "
        << num_problems << " subproblems cannot reduce their violation (max "
        << summary.max_violation
        << ") at max_penalty: the constraints are likely infeasible or contradict each other "
           "(check bounds and targets), or the objective outweighs them (raise max_penalty).";
  } else if (reason == TerminationReason::MaxIterations) {
    out << "Not converged: reached max_outer_iterations (" << options.max_outer_iterations
        << ") with max violation " << summary.max_violation << " (constraint_tolerance "
        << options.constraint_tolerance << "); " << Count(summary, TerminationReason::MaxIterations)
        << " of " << num_problems
        << " subproblems still running. Fix: raise max_outer_iterations, or "
           "base_options.max_num_iterations when the inner solves stop at their iteration "
           "cap; with constraints also initial_penalty, and check that they can be met "
           "together.";
  } else if (reason == TerminationReason::MaxRejectedSteps) {
    out << "Feasible (max violation " << summary.max_violation << "), but the final inner solve of "
        << Count(summary, TerminationReason::MaxRejectedSteps) << " of " << num_problems
        << " subproblems stopped after max_consecutive_rejected_steps rejected steps, so their "
           "stationarity is not established (objective "
        << summary.initial_cost << " -> " << summary.final_cost
        << "). At a minimum this is float32 round-off; with a high objective, check the "
           "Jacobians (pycunls.check_jacobians) and the initial guess.";
  } else {
    out << "Convergence not determined after " << summary.num_iterations
        << " outer iterations (nothing was read back).";
  }
  return out.str();
}

/**
 * The sizes a call's setup depends on: the subproblem count, every state batch
 * with its active and constant counts, and every residual batch with its active
 * count and number of state pointers (the inner minimizer checks the same).
 */
/**
 * @brief The signature of warm starts: each constraint batch with its count,
 * then the subproblem count.
 */
std::vector<std::pair<const void *, size_t>> ConstraintSignature(
    const std::vector<ConstraintBatchState> &constraints, const Problem &problem) {
  std::vector<std::pair<const void *, size_t>> signature;
  for (const ConstraintBatchState &con : constraints) {
    signature.emplace_back(con.batch, con.num_factors);
  }
  signature.emplace_back(nullptr, problem.NumProblems());
  return signature;
}

std::vector<size_t> SizeSignature(const Problem &problem) {
  std::vector<size_t> sizes{problem.NumProblems()};
  for (const StateBatch *batch : problem.GetStateBatches()) {
    sizes.insert(sizes.end(), {reinterpret_cast<size_t>(batch), batch->NumActiveStates(),
                               batch->NumConstStates()});
  }
  const auto &residual_batches = problem.GetResidualBatches();
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    const FactorBatch *batch = residual_batches[i].GetFactorBatch();
    sizes.insert(sizes.end(), {reinterpret_cast<size_t>(batch), batch->NumActiveFactors(),
                               problem.NumStatePointers(i)});
  }
  return sizes;
}

/** `options`, checked (std::invalid_argument). */
const AugmentedLagrangianMinimizerOptions &Validated(
    const AugmentedLagrangianMinimizerOptions &options) {
  if (!(options.initial_penalty > 0.f) || !(options.max_penalty >= options.initial_penalty) ||
      !(options.penalty_increase >= 1.f) || !(options.constraint_tolerance >= 0.f) ||
      options.inner_iterations == 0 || options.base_options.max_num_iterations == 0 ||
      options.max_outer_iterations == 0) {
    const std::string msg =
        "AugmentedLagrangianMinimizerOptions: need initial_penalty > 0, max_penalty >= "
        "initial_penalty, penalty_increase >= 1, constraint_tolerance >= 0, "
        "inner_iterations > 0, base_options.max_num_iterations > 0 and "
        "max_outer_iterations > 0";
    LogError(msg);
    throw std::invalid_argument(msg);
  }
  return options;
}

}  // namespace

AugmentedLagrangianMinimizer::AugmentedLagrangianMinimizer(
    const AugmentedLagrangianMinimizerOptions &options)
    : minimizer_(Validated(options)), options_(options) {}

bool AugmentedLagrangianMinimizer::HoldActiveBounds(cudaStream_t stream,
                                                    const MinimizerState &state,
                                                    SystemModifications &modifications,
                                                    dvector<float> &rhs,
                                                    const dvector<float> *step) {
  if (rhs.empty()) return false;
  // mask[column] = 0 for the components at a bound that `direction` pushes outward.
  auto mark = [&](const float *direction, dvector<float> &mask) {
    mask.resize(rhs.size());
    Fill(stream, mask, 1.f);
    const auto &state_batches = problem_->GetStateBatches();
    for (size_t b : bounded_) {
      const StateBatch *batch = state_batches[b];
      const size_t n = batch->NumActiveStates() * batch->TangentSize();
      if (n == 0) continue;
      hold_kernel<<<Blocks(n), kThreads, 0, stream>>>(
          state.GetStates()[b].data(), column_offsets_[b].data(), Bounds(batch).LowerBounds(),
          Bounds(batch).UpperBounds(), direction, n, static_cast<int>(batch->TangentSize()),
          static_cast<int>(batch->AmbientSize()), Bounds(batch).BoundedComponentOffsets(),
          mask.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
  };
  if (step == nullptr) {
    // Before the solve: hold where the steepest-descent direction points outward.
    refinements_ = 0;
    mark(rhs.data(), bound_mask_);
    // The refinement buffers are sized here too, so that a refinement does not
    // allocate (the call may be captured into a CUDA graph).
    bound_step_mask_.resize(rhs.size());
    bound_extra_.resize(rhs.size());
    if (bound_count_.size() < 1) bound_count_.resize(1);
    modifications.mask = &bound_mask_;
    ElementwiseMultiplyInPlace(stream, rhs.data(), bound_mask_.data(), rhs.size());
    return false;
  }
  // After a solve: a free component at a bound (its gradient points inward)
  // can still get an outward step through the coupling with the others;
  // projecting that step away would spoil the descent direction. Hold such
  // components too and solve again. In real time exactly
  // max_bound_refinements passes, without the read-back of the count.
  if (refinements_ >= options_.max_bound_refinements) return false;
  ++refinements_;
  mark(step->data(), bound_step_mask_);
  THROW_ON_CUDA_ERROR(cudaMemsetAsync(bound_count_.data(), 0, sizeof(int), stream));
  hold_outward_kernel<<<Blocks(rhs.size()), kThreads, 0, stream>>>(
      bound_step_mask_.data(), bound_mask_.data(), bound_extra_.data(), bound_count_.data(),
      rhs.size());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  if (!options_.base_options.real_time) {
    int count = 0;
    THROW_ON_CUDA_ERROR(
        cudaMemcpyAsync(&count, bound_count_.data(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
    if (count == 0) return false;
    LogMessage("Bounds: {} more components held", count);
  }
  // hold_outward_kernel added the newly held components to bound_mask_: the
  // next solve holds them too.
  ElementwiseMultiplyInPlace(stream, rhs.data(), bound_extra_.data(), rhs.size());
  modifications.mask = &bound_mask_;
  return true;
}

void AugmentedLagrangianMinimizer::UpdateBoundedStates(cudaStream_t stream, const Problem &problem,
                                                       bool recompute) {
  const auto &state_batches = problem.GetStateBatches();
  bounded_.clear();
  for (size_t b = 0; b < state_batches.size(); ++b) {
    if (HasBoxBounds(state_batches[b])) bounded_.push_back(b);
  }
  // The setup computes the columns of the current layout, also without bounds (a later call
  // with reuse_structure may bound a state); a reuse call keeps them.
  if (!recompute && (bounded_.empty() || column_offsets_.size() == state_batches.size())) return;
  problem.CheckSizes();
  column_offsets_.resize(state_batches.size());
  int first_column = 0;
  for (size_t b = 0; b < state_batches.size(); ++b) {
    const StateBatch *batch = state_batches[b];
    ComputeStateColumnOffsets(stream, first_column, batch, column_offsets_[b]);
    first_column += static_cast<int>((batch->NumActiveStates() - batch->NumConstStates()) *
                                     batch->TangentSize());
  }
  // HoldActiveBounds' masks, one entry per free column: a call allocates nothing.
  for (auto *mask : {&bound_mask_, &bound_step_mask_, &bound_extra_}) mask->resize(first_column);
  if (bound_count_.size() < 1) bound_count_.resize(1);
}

void AugmentedLagrangianMinimizer::SetUp(cudaStream_t stream, const Problem &problem) {
  problem.CheckSizes();
  // The pointer tables of the constraint evaluations (the inner solver prepares its own), then
  // the constraint batches with the subproblem of every factor (one subproblem: none needed).
  if (!internal::FindConstraintBatches(stream, problem, /*subproblems=*/false).empty()) {
    problem.PrepareStatePointers(stream);
  }
  num_problems_ = problem.NumProblems();
  constraints_ = internal::FindConstraintBatches(stream, problem, num_problems_ > 1);
  std::vector<std::pair<const void *, size_t>> signature =
      ConstraintSignature(constraints_, problem);
  const bool same_constraints = signature == signature_ && problem_ == &problem;
  // A first setup with warm_start takes the multipliers and penalties the batches hold.
  const bool adopt = options_.warm_start && structure_signature_.empty();
  problem_ = nullptr;  // not set up until the setup below completes
  UpdateBoundedStates(stream, problem, true);
  // The buffers of the outer loop (none is allocated in a call, so a call can be
  // captured). Penalties, multipliers and violation history of a new constraint
  // layout start as in a first call, or, adopted, from the batches.
  size_t total_rows = 0;
  for (const ConstraintBatchState &con : constraints_) {
    total_rows += con.num_factors * con.batch->ResidualsSize();
  }
  values_.resize(total_rows);
  const size_t num_slots = constraints_.size() * num_problems_;
  if (!same_constraints || penalty_.size() != num_slots) {
    penalty_.resize(num_slots);
    prev_violation_.resize(num_slots);
    if (adopt) {
      // The adopted state continues the solve that wrote the batches: its penalties and the
      // violations it measured last.
      GatherSlots(stream, constraints_, penalty_, num_problems_, FactorPenalties);
      GatherSlots(stream, constraints_, prev_violation_, num_problems_, FactorViolations);
    } else {
      Fill(stream, penalty_, options_.initial_penalty);
      Fill(stream, prev_violation_, INFINITY);
      for (ConstraintBatchState &con : constraints_) con.batch->ResetMultipliers(stream);
    }
  }
  violation_.resize(num_slots);
  problem_status_.resize(num_problems_);
  reasons_.resize(num_problems_);
  violation_max_.resize(num_problems_);
  reason_counts_.resize(kNumTerminationReasons);
  h_reason_counts_.resize(kNumTerminationReasons);
  at_cap_.resize(num_problems_);
  iteration_cap_.resize(num_problems_);
  if (d_out_.size() < kNumOut) d_out_.resize(kNumOut);
  minimizer_.Initialize(stream, problem);
  signature_ = std::move(signature);
  structure_signature_ = SizeSignature(problem);
  problem_ = &problem;
}

void AugmentedLagrangianMinimizer::Initialize(cudaStream_t stream, const Problem &problem) {
  if (internal::StreamIsCapturing(stream)) {
    throw std::invalid_argument(
        "AugmentedLagrangianMinimizer::Initialize: the stream is being captured into a CUDA "
        "graph, but the setup synchronizes. Fix: call Initialize() before the capture.");
  }
  problem.CheckDevice("AugmentedLagrangianMinimizer::Initialize", stream, &device_);
  internal::RejectConstraintLosses(problem, "AugmentedLagrangianMinimizer");
  SetUp(stream, problem);
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
}

MinimizerSummary AugmentedLagrangianMinimizer::Minimize(cudaStream_t stream, Problem &problem) {
  problem.CheckDevice("AugmentedLagrangianMinimizer::Minimize", stream, &device_);
  // A robust loss on the objective is fine (the inner solver applies it); on a
  // constraint it would down-weight large violations of a hard constraint and
  // corrupt the multiplier update, so it is rejected.
  internal::RejectConstraintLosses(problem, "AugmentedLagrangianMinimizer");
  const auto start = std::chrono::steady_clock::now();
  MinimizerSummary summary;
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
  };

  // Constraint batches, and whether they are the ones of the last setup.
  const std::vector<ConstraintBatchState> constraints =
      internal::FindConstraintBatches(stream, problem, false);
  const std::vector<std::pair<const void *, size_t>> signature =
      ConstraintSignature(constraints, problem);
  const bool same_constraints = signature == signature_ && problem_ == &problem;
  // A warm start continues from the last call's state, or, in this minimizer's first call,
  // from the multipliers and penalties the batches hold (another minimizer's solve).
  const bool warm = options_.warm_start && (same_constraints || structure_signature_.empty());
  // Structure reuse across calls: the caller vouches for an unchanged
  // structure, and the sizes (state and factor counts) must agree too, as the
  // inner minimizer requires.
  const bool reuse = options_.base_options.reuse_structure && same_constraints &&
                     SizeSignature(problem) == structure_signature_;
  // A call captured into a CUDA graph must not synchronize or allocate: it is
  // real time, has no status to read back (no constraint batches) and reuses
  // the structure of an earlier call. Checked before any work, so the capture
  // stays valid.
  const MinimizerOptions &base = options_.base_options;
  if (internal::CheckCapture(stream, "AugmentedLagrangianMinimizer::Minimize", base.real_time,
                             !base.disable_safety_checks, reuse) &&
      !constraints.empty()) {
    const std::string msg =
        "AugmentedLagrangianMinimizer::Minimize: the stream is being captured into a CUDA "
        "graph, but a real-time solve with constraint batches reads its status back at the end "
        "(got " +
        std::to_string(constraints.size()) +
        " constraint batches, expected none). Fix: solve outside the capture; real-time solves "
        "without constraint batches (box bounds only) can be captured.";
    LogError(msg);
    throw std::invalid_argument(msg);
  }

  // The setup (also of the inner solver), unless the structure is reused.
  if (reuse) {
    UpdateBoundedStates(stream, problem, false);
  } else {
    SetUp(stream, problem);
  }
  // Box-bounded states: the initial values of the free states clamped into the
  // box. The inner solves hold the active bounds (HoldActiveBounds) and the
  // bounded Plus keeps their iterates in the box.
  const auto &state_batches = problem.GetStateBatches();
  if (!bounded_.empty()) {
    for (size_t b : bounded_) {
      StateBatch *batch = state_batches[b];
      const size_t n = batch->NumActiveStates() * batch->TangentSize();
      if (n == 0) continue;
      project_kernel<<<Blocks(n), kThreads, 0, stream>>>(
          batch->StateDevicePtr(0), column_offsets_[b].data(), Bounds(batch).LowerBounds(),
          Bounds(batch).UpperBounds(), n, static_cast<int>(batch->TangentSize()),
          static_cast<int>(batch->AmbientSize()), Bounds(batch).BoundedComponentOffsets());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
  }
  auto restrict_system = [this](cudaStream_t s, const MinimizerState &state,
                                SystemModifications &modifications, dvector<float> &rhs,
                                const dvector<float> *step) {
    return HoldActiveBounds(s, state, modifications, rhs, step);
  };
  const size_t final_cap = options_.base_options.max_num_iterations;

  const size_t num_slots = constraints_.size() * num_problems_;
  // A warm start keeps the multipliers and the penalties they were computed
  // with. A converging call lowers the penalties by one increase step (the
  // penalties of a receding horizon would otherwise only ever grow) and
  // restarts the violation history (the old one would make the stall rule
  // fire on the first outer iteration). A real-time call runs a few outer
  // iterations only: its penalty schedule continues across calls, so both are
  // kept as they are.
  // Either way the kept penalties are clamped to [initial_penalty,
  // max_penalty] of this minimizer's options (another minimizer may have
  // left them outside).
  const bool keep_state = warm;
  if (keep_state && num_slots > 0) {
    decay_penalty_kernel<<<Blocks(num_slots), kThreads, 0, stream>>>(
        penalty_.data(), num_slots,
        options_.base_options.real_time ? 1.f : options_.penalty_increase, options_.initial_penalty,
        options_.max_penalty);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  } else if (!keep_state) {
    Fill(stream, penalty_, options_.initial_penalty);
    for (ConstraintBatchState &con : constraints_) con.batch->ResetMultipliers(stream);
  }
  if (!(keep_state && options_.base_options.real_time)) Fill(stream, prev_violation_, INFINITY);
  // Without constraint batches every subproblem is feasible: it starts polishing
  // (its first inner solve is its full solve). A real-time call then has
  // nothing to track (nothing is read back): only its inner solves run.
  const bool feasible = constraints_.empty();
  const bool track = !(feasible && options_.base_options.real_time);
  static_assert(kPolishing == -1, "the memset below writes -1 (bytes 0xff)");
  // Every subproblem's outcome is not determined until the control kernel records it.
  static_assert(static_cast<int>(TerminationReason::NotDetermined) == 0, "memset writes 0");
  if (num_problems_ > 0) {
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(reasons_.data(), 0, num_problems_ * sizeof(int), stream));
    THROW_ON_CUDA_ERROR(
        cudaMemsetAsync(violation_max_.data(), 0, num_problems_ * sizeof(float), stream));
  }
  if (track) {
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(problem_status_.data(), feasible ? 0xff : 0,
                                        num_problems_ * sizeof(int), stream));
  }
  ScatterSlots(stream, constraints_, penalty_, num_problems_, FactorPenalties);

  const bool real_time = options_.base_options.real_time;
  // Without constraint batches the objective is the inner solves' cost: their
  // summaries report it, and it is not evaluated separately.
  const bool evaluate_objective = !real_time && !feasible;
  if (evaluate_objective) {
    // The objective reads derived data (articulation link poses): match it to the coordinates
    // the caller or the bound projection above wrote (the inner solves refresh on their own).
    for (StateBatch *batch : state_batches) RefreshDerivedStateData(batch, stream);
  }
  summary.initial_cost = evaluate_objective
                             ? ComputeObjective(stream, problem, scratch_, partials_, d_out_)
                             : std::numeric_limits<float>::quiet_NaN();
  summary.final_cost = summary.initial_cost;

  std::array<float, kNumOut> out{};
  // Whether the next inner solve is a full solve for every iterating
  // subproblem: in real time every outer iteration may finish a subproblem
  // (there is no read-back to schedule full solves), otherwise only the last.
  // Elsewhere each subproblem gets its own full solve once it is feasible
  // (kPolishing), independently of the others.
  bool full_solve = real_time;
  bool any_polishing = feasible;
  for (size_t k = 0; k < options_.max_outer_iterations; ++k) {
    const bool last = k + 1 == options_.max_outer_iterations;
    if (last) full_solve = true;
    const size_t running_cap = last ? final_cap : options_.inner_iterations;
    // The call runs as long as its longest per-subproblem cap.
    const size_t cap = any_polishing && !real_time ? std::max(running_cap, final_cap) : running_cap;
    internal::InnerSolve inner_solve;
    inner_solve.max_num_iterations = cap;
    if (!real_time) {
      cap_kernel<<<Blocks(num_problems_), kThreads, 0, stream>>>(
          num_problems_, problem_status_.data(), static_cast<int>(running_cap),
          static_cast<int>(final_cap), iteration_cap_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      inner_solve.problem_iteration_cap = iteration_cap_.data();
    }
    inner_solve.max_line_search_steps = options_.base_options.max_line_search_steps;
    inner_solve.fixed_iterations = real_time;
    inner_solve.problem_at_cap = track ? at_cap_.data() : nullptr;
    // Finished subproblems (done or stalled) keep their states: re-solving one
    // for the others' sake could move it off the point that was accepted.
    inner_solve.problem_frozen = track ? problem_status_.data() : nullptr;
    inner_solve.constraints_managed = true;
    if (!bounded_.empty()) inner_solve.restrict_system = restrict_system;
    // SetUp() (this call or an earlier one) set the inner solver up.
    inner_solve.reuse_structure = true;
    const MinimizerSummary inner =
        internal::InnerMinimize(minimizer_, stream, problem, inner_solve);
    summary.num_inner_iterations += inner.num_iterations;
    summary.num_iterations = k + 1;
    summary.num_free_parameters = inner.num_free_parameters;
    if (feasible && !real_time) {
      if (k == 0) summary.initial_cost = inner.initial_cost;
      summary.final_cost = inner.final_cost;
    }
    LogMessage("Outer iteration #{}: {} inner iterations (cap {}), cost {}", k,
               inner.num_iterations, cap, inner.final_cost);
    if (!track) continue;

    // Constraint values and violations at the new states.
    if (num_slots > 0) {
      THROW_ON_CUDA_ERROR(cudaMemsetAsync(violation_.data(), 0, num_slots * sizeof(float), stream));
    }
    size_t offset = 0;
    for (size_t c = 0; c < constraints_.size(); ++c) {
      const ConstraintBatchState &con = constraints_[c];
      const size_t rows = con.num_factors * con.batch->ResidualsSize();
      if (rows == 0) continue;
      if (!con.batch->EvaluateConstraint(values_.data() + offset, nullptr,
                                         problem.DeviceStatePointers(con.residual_batch), stream)) {
        throw std::runtime_error("AugmentedLagrangianMinimizer: constraint evaluation failed");
      }
      violation_kernel<<<Blocks(rows), kThreads, 0, stream>>>(
          con.batch->Kind() == ConstraintKind::kInequality, values_.data() + offset, rows,
          static_cast<int>(con.batch->ResidualsSize()),
          con.factor_problem.size() > 0 ? con.factor_problem.data() : nullptr,
          violation_.data() + c * num_problems_);
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      offset += rows;
    }
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(d_out_.data(), 0, kNumOut * sizeof(float), stream));
    control_kernel<<<Blocks(num_problems_), kThreads, 0, stream>>>(
        num_problems_, static_cast<int>(constraints_.size()), options_.constraint_tolerance,
        options_.violation_decrease, options_.penalty_increase, options_.max_penalty, full_solve,
        !real_time, at_cap_.data(), real_time ? nullptr : minimizer_.SubproblemTerminationReasons(),
        violation_.data(), prev_violation_.data(), penalty_.data(), problem_status_.data(),
        reasons_.data(), violation_max_.data(), d_out_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    // Multiplier updates of the subproblems still running.
    offset = 0;
    for (const ConstraintBatchState &con : constraints_) {
      const size_t rows = con.num_factors * con.batch->ResidualsSize();
      if (rows == 0) continue;
      multiplier_kernel<<<Blocks(rows), kThreads, 0, stream>>>(
          con.batch->Kind() == ConstraintKind::kInequality, values_.data() + offset, rows,
          static_cast<int>(con.batch->ResidualsSize()),
          con.factor_problem.size() > 0 ? con.factor_problem.data() : nullptr,
          problem_status_.data(), con.batch->Penalties(), con.batch->Multipliers());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      offset += rows;
    }
    if (real_time) {
      // No read-back: the budget is fixed; penalties go back to the batches on the device.
      if (!last) ScatterSlots(stream, constraints_, penalty_, num_problems_, FactorPenalties);
      continue;
    }
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(out.data(), d_out_.data(), kNumOut * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
    LogMessage("Outer iteration #{}: max violation {}, {} of {} subproblems running ({} polishing)",
               k, out[kMaxViolation], out[kNumRunning], num_problems_, out[kNumPolishing]);
    if (out[kNumRunning] == 0.f) break;
    // A feasible subproblem's next inner solve runs to convergence
    // (kPolishing): feasibility after it means stationarity too.
    any_polishing = out[kNumPolishing] > 0.f;
    ScatterSlots(stream, constraints_, penalty_, num_problems_, FactorPenalties);
  }
  if (track) {
    // The batches hold the outer loop's state at the end: a minimizer that adopts it
    // (warm_start) continues from the penalties and the violations measured last.
    ScatterSlots(stream, constraints_, penalty_, num_problems_, FactorPenalties);
    ScatterSlots(stream, constraints_, prev_violation_, num_problems_, FactorViolations);
  }
  if (!track) {
    // Nothing to report without constraint batches: no read-back, so the call
    // can be captured in a CUDA graph.
    summary.message = Describe(summary, options_, num_problems_);
    summary.solve_time_ms = elapsed_ms();
    return summary;
  }
  if (real_time) {
    // The one read-back of a real-time call: the last outer iteration's violation (the
    // outcome is not determined, as for every real-time call).
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(out.data(), d_out_.data(), kNumOut * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  } else {
    // Why each subproblem stopped, counted and read back.
    finish_reasons_kernel<<<Blocks(num_problems_), kThreads, 0, stream>>>(
        num_problems_, problem_status_.data(), reasons_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    internal::CountTerminationReasons(stream, reasons_.data(), num_problems_,
                                      reason_counts_.data());
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(h_reason_counts_.data(), reason_counts_.data(),
                                        kNumTerminationReasons * sizeof(unsigned int),
                                        cudaMemcpyDeviceToHost, stream));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
    internal::SetTermination(h_reason_counts_.data(), summary);
  }
  summary.max_violation = out[kMaxViolation];
  if (evaluate_objective) {
    summary.final_cost = ComputeObjective(stream, problem, scratch_, partials_, d_out_);
  }
  summary.message = Describe(summary, options_, num_problems_);
  summary.solve_time_ms = elapsed_ms();
  if (!real_time) LogMessage("{}", summary.message);
  return summary;
}

}  // namespace cunls
