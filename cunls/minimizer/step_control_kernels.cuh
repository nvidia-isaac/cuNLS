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

/**
 * @file step_control_kernels.cuh
 * @brief Gauss-Newton and Levenberg-Marquardt step control over the independent subproblems of a
 * problem (one entry per subproblem; a single problem is one subproblem), entirely on the device
 * so an iteration never waits for the host. Each function returns a Status. The per-subproblem
 * rules and codes are cuNLSDx's (cunlsdx/step/lm_gn.cuh).
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "cunls/common/kernel_status.h"
#include "cunlsdx/step/lm_gn.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace step {
namespace detail {

constexpr int kThreads = 256;

inline unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

template <int kUnused = 0>
__global__ void DampingKernel(size_t num_rows, size_t num_problems, const int *row_problem,
                              dx::step::DampingRule o, bool first, const int *outcome,
                              const int *rejected, const float *quality, const float *lambda_in,
                              float *lambda_out, const float *diagonal, float *damping) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < num_problems) {
    lambda_out[i] =
        first ? o.initial_damping_factor
              : dx::step::NextDampingFactor(o, lambda_in[i], outcome[i], rejected[i], quality[i]);
  }
  if (i < num_rows) {
    const int p = row_problem != nullptr ? row_problem[i] : 0;
    const float lambda =
        first ? o.initial_damping_factor
              : dx::step::NextDampingFactor(o, lambda_in[p], outcome[p], rejected[p], quality[p]);
    damping[i] = dx::step::DiagonalDampingTerm(diagonal[i], lambda, o.min_diagonal);
  }
}

template <int kUnused = 0>
__global__ void LmClassifyKernel(size_t num_problems, const float *cost, const float *new_cost,
                                 const float *step_squared, const float *diag_weight,
                                 const float *matrix_weight, const float *lambda, const int *active,
                                 float state_tolerance, float cost_tolerance,
                                 float relative_reduction_tolerance, float step_accept_threshold,
                                 float *quality, int *reject, int *converged) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems || !active[p]) {
    return;
  }
  dx::step::StepMeasurements step{};
  step.new_cost = new_cost[p];
  step.step_norm_squared = step_squared[p];
  step.step_curvature = matrix_weight[p];
  step.step_diagonal_curvature = diag_weight[p];
  const dx::step::StepDecision d = dx::step::ClassifyLmStepByCost(
      cost[p], step, lambda[p],
      {state_tolerance, cost_tolerance, relative_reduction_tolerance, step_accept_threshold});
  quality[p] = d.gain_ratio;
  reject[p] = d.rejected;
  converged[p] = d.convergence;
}

template <int kUnused = 0>
__global__ void GnClassifyKernel(size_t num_problems, const float *cost, const float *new_cost,
                                 const float *step_squared, const int *active,
                                 float state_tolerance, float cost_tolerance, int *reject,
                                 int *converged) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems || !active[p]) {
    return;
  }
  dx::step::StepMeasurements step{};
  step.new_cost = new_cost[p];
  step.step_norm_squared = step_squared[p];
  const dx::step::StepDecision d =
      dx::step::ClassifyGnStepByCost(cost[p], step, {state_tolerance, cost_tolerance, 0.f, 0.f});
  reject[p] = d.rejected;
  converged[p] = d.convergence;
}

}  // namespace detail

/**
 * @brief LM damping: per subproblem p, lambda_out[p] = NextDampingFactor(...) from the last step's
 * outcome, consecutive rejections and quality; per row i (of subproblem row_problem[i], or 0 when
 * null), damping[i] = λ max(diagonal[i], min_diagonal). On the first iteration only `diagonal`
 * is read.
 */
inline Status LmDamping(size_t num_rows, size_t num_problems, const int *row_problem,
                        const dx::step::DampingRule &rule, bool first, const int *outcome,
                        const int *rejected, const float *quality, const float *lambda_in,
                        float *lambda_out, const float *diagonal, float *damping,
                        cudaStream_t stream) {
  const size_t n = num_rows > num_problems ? num_rows : num_problems;
  if (n == 0) {
    return Status::kSuccess;
  }
  detail::DampingKernel<><<<detail::Blocks(n), detail::kThreads, 0, stream>>>(
      num_rows, num_problems, row_problem, rule, first, outcome, rejected, quality, lambda_in,
      lambda_out, diagonal, damping);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/**
 * @brief LM step classification per active subproblem: quality ρ = actual / predicted reduction
 * (predicted from δᵀHδ = matrix_weight and δᵀDδ = diag_weight), reject = !(ρ >= threshold), and
 * the Convergence code.
 */
inline Status LmClassify(size_t num_problems, const float *cost, const float *new_cost,
                         const float *step_squared, const float *diag_weight,
                         const float *matrix_weight, const float *lambda, const int *active,
                         float state_tolerance, float cost_tolerance,
                         float relative_reduction_tolerance, float step_accept_threshold,
                         float *quality, int *reject, int *converged, cudaStream_t stream) {
  if (num_problems == 0) {
    return Status::kSuccess;
  }
  detail::LmClassifyKernel<><<<detail::Blocks(num_problems), detail::kThreads, 0, stream>>>(
      num_problems, cost, new_cost, step_squared, diag_weight, matrix_weight, lambda, active,
      state_tolerance, cost_tolerance, relative_reduction_tolerance, step_accept_threshold, quality,
      reject, converged);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @brief GN step classification per active subproblem: reject unless the cost fell. */
inline Status GnClassify(size_t num_problems, const float *cost, const float *new_cost,
                         const float *step_squared, const int *active, float state_tolerance,
                         float cost_tolerance, int *reject, int *converged, cudaStream_t stream) {
  if (num_problems == 0) {
    return Status::kSuccess;
  }
  detail::GnClassifyKernel<><<<detail::Blocks(num_problems), detail::kThreads, 0, stream>>>(
      num_problems, cost, new_cost, step_squared, active, state_tolerance, cost_tolerance, reject,
      converged);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace step
}  // namespace kernels
}  // namespace cunls
