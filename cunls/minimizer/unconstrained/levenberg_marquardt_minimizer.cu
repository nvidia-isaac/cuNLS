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
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "cunls/common/helper.h"
#include "cunls/minimizer/linear_system/sparse_matrix.h"
#include "cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h"

namespace cunls {
namespace {

constexpr int kThreads = 256;

unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

/**
 * Rejections in a row that take the damping from lambda_min to lambda_max
 * under the escalation of the class comment (the k-th multiplies by
 * lambda_upscale * 2^(k-1)).
 */
size_t RejectionsToMaxDamping(const LevenbergMarquardtMinimizerOptions &o) {
  float lambda = o.lambda_min;
  size_t k = 0;
  while (lambda < o.lambda_max && k < 64) {
    lambda *= o.lambda_upscale * std::ldexp(1.f, std::min(static_cast<int>(k), 30));
    ++k;
  }
  return k;
}

/**
 * The base options with room in max_consecutive_rejected_steps for the damping
 * to escalate first: the cap then counts the rejections at full damping (a
 * small lambda says little about whether progress is still possible).
 */
MinimizerOptions BaseOptions(const LevenbergMarquardtMinimizerOptions &o) {
  const std::string where = "LevenbergMarquardtMinimizer::LevenbergMarquardtMinimizer";
  internal::ValidateDamping(where, o.initial_lambda, o.lambda_min, o.lambda_max, o.lambda_upscale,
                            o.lambda_downscale);
  if (!(o.min_diagonal >= 0.f)) {
    throw std::invalid_argument(where + ": min_diagonal is negative (got " +
                                std::to_string(o.min_diagonal) +
                                ", expected >= 0). Fix: use e.g. 1e-6.");
  }
  MinimizerOptions base = o.base_options;
  if (base.max_consecutive_rejected_steps > 0) {
    base.max_consecutive_rejected_steps += RejectionsToMaxDamping(o);
  }
  return base;
}

/** The damping options the λ update reads (kernel arguments must be trivially copyable). */
struct DampingRule {
  float initial_lambda, lambda_min, lambda_max, lambda_upscale, lambda_downscale,
      lambda_downscale_threshold, min_diagonal;
};

/** λ of a subproblem after its previous step's outcome (see the class comment). */
__device__ float UpdatedLambda(const DampingRule &o, bool first, float lambda, int outcome,
                               int rejected, float quality) {
  if (first) return o.initial_lambda;
  if (outcome == kStepRejected) {
    // Nielsen's escalation: the k-th consecutive rejection multiplies by
    // lambda_upscale * 2^(k-1). Floored at lambda_min first, so an initial
    // lambda of 0 can grow.
    return fminf(
        fmaxf(lambda, o.lambda_min) * o.lambda_upscale * ldexpf(1.f, min(rejected - 1, 30)),
        o.lambda_max);
  }
  if (outcome == kStepTaken && quality > o.lambda_downscale_threshold) {
    return fminf(fmaxf(lambda * o.lambda_downscale, o.lambda_min), o.lambda_max);
  }
  // A step taken by the line search keeps the damping: the step length is the
  // line search's job.
  return lambda;
}

/**
 * One thread per row and per subproblem (whichever is more): thread p < P
 * writes subproblem p's updated λ to lambda_out; thread r < rows writes
 * λ'_{problem(r)} max(diag(H)_r, min_diagonal) to damping (recomputing λ', so no thread reads
 * what another writes).
 */
__global__ void damping_kernel(size_t num_rows, size_t num_problems, const int *row_problem,
                               DampingRule o, bool first, const int *outcome, const int *rejected,
                               const float *quality, const float *lambda_in, float *lambda_out,
                               const float *diagonal, float *damping) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < num_problems) {
    lambda_out[i] = UpdatedLambda(o, first, first ? 0.f : lambda_in[i], first ? 0 : outcome[i],
                                  first ? 0 : rejected[i], first ? 0.f : quality[i]);
  }
  if (i < num_rows) {
    const int p = row_problem != nullptr ? row_problem[i] : 0;
    const float lambda = UpdatedLambda(o, first, first ? 0.f : lambda_in[p], first ? 0 : outcome[p],
                                       first ? 0 : rejected[p], first ? 0.f : quality[p]);
    damping[i] = lambda * fmaxf(diagonal[i], o.min_diagonal);
  }
}

/** ρ and the rules of the class comment, per active subproblem. */
__global__ void classify_kernel(size_t num_problems, const float *cost, const float *new_cost,
                                const float *step_squared, const float *diag_weight,
                                const float *matrix_weight, const float *lambda, const int *active,
                                float state_tolerance, float cost_tolerance,
                                float relative_reduction_tolerance, float step_accept_threshold,
                                float *quality, int *reject, int *converged) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems || !active[p]) return;
  const float current = cost[p], updated = new_cost[p];
  // The damped step solves (H + λD) δ = -g, so the model decrease
  // -gᵀδ - ½ δᵀHδ is ½ δᵀHδ + λ δᵀDδ (H undamped; cost = ½ Σ ρ). Relative:
  const float predicted = (0.5f * matrix_weight[p] + lambda[p] * diag_weight[p]) / current;
  const float rho = (1.f - updated / current) / predicted;
  quality[p] = rho;
  // Written so that a NaN rho (non-finite cost) rejects.
  reject[p] = !(rho >= step_accept_threshold);
  TerminationReason reason = TerminationReason::NotDetermined;
  if (step_squared[p] < state_tolerance) {
    reason = TerminationReason::StateTolerance;
  } else if (predicted < relative_reduction_tolerance) {
    reason = TerminationReason::RelativeReductionTolerance;
  } else if (updated < cost_tolerance) {
    reason = TerminationReason::CostTolerance;
  }
  converged[p] = static_cast<int>(reason);
}

}  // namespace

void internal::ValidateDamping(const std::string &where, float initial_lambda, float lambda_min,
                               float lambda_max, float lambda_upscale, float lambda_downscale) {
  auto fail = [&](const std::string &what, float got, const std::string &expected,
                  const std::string &fix) {
    throw std::invalid_argument(where + ": " + what + " (got " + std::to_string(got) +
                                ", expected " + expected + "). Fix: " + fix + ".");
  };
  if (!(lambda_min > 0.f)) {
    fail("lambda_min must be positive", lambda_min, "> 0", "use a small positive floor, e.g. 1e-6");
  }
  if (!(lambda_max >= lambda_min)) {
    fail("lambda_max is below lambda_min", lambda_max, ">= " + std::to_string(lambda_min),
         "raise lambda_max");
  }
  if (!(initial_lambda >= 0.f && initial_lambda <= lambda_max)) {
    fail("initial_lambda is outside [0, lambda_max]", initial_lambda,
         "in [0, " + std::to_string(lambda_max) + "]", "use e.g. 1e-3");
  }
  if (!(lambda_upscale > 1.f)) {
    fail("lambda_upscale must grow the damping on a rejected step", lambda_upscale, "> 1",
         "use e.g. 2");
  }
  if (!(lambda_downscale > 0.f && lambda_downscale <= 1.f)) {
    fail("lambda_downscale must shrink the damping on a good step", lambda_downscale, "in (0, 1]",
         "use e.g. 0.5");
  }
}

LevenbergMarquardtMinimizer::LevenbergMarquardtMinimizer(
    const LevenbergMarquardtMinimizerOptions &options)
    : UnconstrainedMinimizer("LevenbergMarquardtMinimizer", BaseOptions(options)),
      options_(options) {}

void LevenbergMarquardtMinimizer::UpdateSystem(cudaStream_t stream, size_t iteration,
                                               const LinearSystem &system,
                                               SystemModifications &modifications,
                                               const ProblemPartition &partition) {
  const size_t num_problems = partition.NumProblems();
  const bool first = iteration == 0;
  if (first) {  // also the buffers of ClassifySteps: a captured call allocates nothing
    lambda_.resize(num_problems);
    next_lambda_.resize(num_problems);
    quality_.resize(num_problems);
    diag_weight_.resize(num_problems);
    matrix_weight_.resize(num_problems);
    step_product_.resize(partition.NumRows());
    if (modifications.column_scale != nullptr) {
      unscaled_diagonal_.resize(partition.NumRows());
    }
  }
  // The damping λ_p max(diag(S H S), min_diagonal) of the rows of subproblem
  // p, with λ updated in the same pass.
  system.HessianDiagonal(stream, scaled_diagonal_);
  if (modifications.column_scale != nullptr) {
    const float *s = modifications.column_scale->data();
    ElementwiseMultiplyInPlace(stream, scaled_diagonal_.data(), s, scaled_diagonal_.size());
    ElementwiseMultiplyInPlace(stream, scaled_diagonal_.data(), s, scaled_diagonal_.size());
  }
  damping_.resize(scaled_diagonal_.size());
  const size_t n = std::max(scaled_diagonal_.size(), num_problems);
  damping_kernel<<<Blocks(n), kThreads, 0, stream>>>(
      scaled_diagonal_.size(), num_problems, partition.RowProblem(),
      DampingRule{options_.initial_lambda, options_.lambda_min, options_.lambda_max,
                  options_.lambda_upscale, options_.lambda_downscale,
                  options_.lambda_downscale_threshold, options_.min_diagonal},
      first, partition.Outcome(), partition.Rejected(), quality_.data(), lambda_.data(),
      next_lambda_.data(), scaled_diagonal_.data(), damping_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  std::swap(lambda_, next_lambda_);
  modifications.damping = &damping_;
}

void LevenbergMarquardtMinimizer::ClassifySteps(cudaStream_t stream, const LinearSystem &system,
                                                const dvector<float> &step,
                                                ProblemPartition &partition) {
  const size_t n = partition.NumProblems();
  // The predicted reduction's terms δᵀDδ and δᵀHδ, per subproblem. The step
  // is in physical coordinates (dx = S z, see ColumnScaling), so the damping
  // term λ zᵀ diag(S H S) z is λ dxᵀ diag(H) dx with the unscaled Hessian;
  // without column scaling that is the diagonal UpdateSystem extracted. The
  // min_diagonal floor is left out: it only matters for unobservable unknowns,
  // whose step is zero.
  const dvector<float> *hessian_diagonal = &scaled_diagonal_;
  if (Options().column_scaling != ColumnScaling::None) {
    system.HessianDiagonal(stream, unscaled_diagonal_);
    hessian_diagonal = &unscaled_diagonal_;
  }
  partition.SumRows(stream, step.data(), nullptr, hessian_diagonal->data(), diag_weight_.data());
  system.MultiplyHessian(stream, step, step_product_);
  partition.SumRows(stream, step.data(), step_product_.data(), nullptr, matrix_weight_.data());
  const MinimizerOptions &base = Options();
  classify_kernel<<<Blocks(n), kThreads, 0, stream>>>(
      n, partition.Cost(), partition.NewCost(), partition.StepSquared(), diag_weight_.data(),
      matrix_weight_.data(), lambda_.data(), partition.Active(), base.state_tolerance,
      base.cost_tolerance, options_.relative_reduction_tolerance, options_.step_accept_threshold,
      quality_.data(), partition.Reject(), partition.Converged());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

}  // namespace cunls
