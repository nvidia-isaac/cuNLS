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
#include "cunls/minimizer/levenberg_marquardt_minimizer.h"
#include "cunls/minimizer/step_control_kernels.cuh"

namespace cunls {

// The step-control codes are cuNLSDx's (cunlsdx/step/lm_gn.cuh).
static_assert(static_cast<int>(kStepInactive) == cunlsdx::step::kStepInactive &&
                  static_cast<int>(kStepTaken) == cunlsdx::step::kStepTaken &&
                  static_cast<int>(kStepLineSearched) == cunlsdx::step::kStepLineSearched &&
                  static_cast<int>(kStepRejected) == cunlsdx::step::kStepRejected &&
                  static_cast<int>(kStepConverged) == cunlsdx::step::kStepConverged,
              "step outcome codes differ from cuNLSDx");
static_assert(
    static_cast<int>(TerminationReason::CostTolerance) == cunlsdx::step::kCostTolerance &&
        static_cast<int>(TerminationReason::StateTolerance) == cunlsdx::step::kStateTolerance &&
        static_cast<int>(TerminationReason::RelativeReductionTolerance) ==
            cunlsdx::step::kRelativeReductionTolerance &&
        static_cast<int>(TerminationReason::NoCostDecrease) == cunlsdx::step::kNoCostDecrease &&
        static_cast<int>(TerminationReason::NotDetermined) == cunlsdx::step::kNotConverged,
    "convergence codes differ from cuNLSDx");
namespace {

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
    : Minimizer(BaseOptions(options)), options_(options) {}

void LevenbergMarquardtMinimizer::UpdateSystem(cudaStream_t stream, size_t iteration,
                                               LinearSystem &system,
                                               const ProblemPartition &partition) {
  const size_t num_problems = partition.NumProblems();
  const bool first = iteration == 0;
  if (first) {  // also the buffers of ClassifySteps: a captured call allocates nothing
    lambda_.resize(num_problems);
    next_lambda_.resize(num_problems);
    quality_.resize(num_problems);
    diag_weight_.resize(num_problems);
    matrix_weight_.resize(num_problems);
    if (Options().column_scaling != ColumnScaling::None) {
      system.ExtractHessianDiagonal(stream, unscaled_diagonal_);
    }
  }
  // The damping λ_p max(diag(S H S), min_diagonal) of the rows of subproblem
  // p, with λ updated in the same pass.
  system.ExtractScaledHessianDiagonal(stream, scaled_diagonal_);
  damping_.resize(scaled_diagonal_.size());
  THROW_ON_KERNEL_ERROR(cunls::kernels::step::LmDamping(
      scaled_diagonal_.size(), num_problems, partition.RowProblem(),
      cunlsdx::step::DampingRule{options_.initial_lambda, options_.lambda_min, options_.lambda_max,
                                 options_.lambda_upscale, options_.lambda_downscale,
                                 options_.lambda_downscale_threshold, options_.min_diagonal},
      first, partition.Outcome(), partition.Rejected(), quality_.data(), lambda_.data(),
      next_lambda_.data(), scaled_diagonal_.data(), damping_.data(), stream));
  std::swap(lambda_, next_lambda_);
  system.SetDamping(&damping_);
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
    system.ExtractHessianDiagonal(stream, unscaled_diagonal_);
    hessian_diagonal = &unscaled_diagonal_;
  }
  partition.SumRows(stream, step.data(), nullptr, hessian_diagonal->data(), diag_weight_.data());
  system.StepCurvature(stream, step, partition, matrix_weight_.data());
  const MinimizerOptions &base = Options();
  THROW_ON_KERNEL_ERROR(cunls::kernels::step::LmClassify(
      n, partition.Cost(), partition.NewCost(), partition.StepSquared(), diag_weight_.data(),
      matrix_weight_.data(), lambda_.data(), partition.Active(), base.state_tolerance,
      base.cost_tolerance, options_.relative_reduction_tolerance, options_.step_accept_threshold,
      quality_.data(), partition.Reject(), partition.Converged(), stream));
}

}  // namespace cunls
