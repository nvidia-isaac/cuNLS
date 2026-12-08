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

// Step 4 of the walkthrough (README.md): step control, i.e. judging each step. All of it is
// cuNLSDx.
//
//   BeginKernel    step::Begin    once, after the first linearization
//   DecideKernel   step::Decide   every iteration, after linearizing at the trial poses
//   FinishKernel   step::Finish   once, after the loop
//
// step::Decide is the one call that holds the LM method's judgement. Per problem it
//   * compares the actual cost reduction with the one the linear model predicted (the gain
//     ratio), and takes the step if the ratio is good enough (StepTolerances::min_gain_ratio);
//     where float32 cannot resolve the cost any more, it compares gradient norms instead;
//   * never takes a step with a non-finite cost or δ (a failed solve);
//   * stops a converged problem (step, relative reduction or cost below tolerance);
//   * counts rejections in a row and stops at Policy::max_consecutive_rejections;
//   * sets λ for the next solve (DampingRule).
//
// The engine keeps only the loop: how many iterations, and when to stop launching (main.cu).

#pragma once

#include "cunlsdx/step/control.cuh"
#include "problem.cuh"
#include "utils/cuda_utils.cuh"

constexpr int kStepThreads = 128;

/** Thread per problem: starts step control at the initial cost, with the first damping factor. */
__global__ void BeginKernel(const float *cost, cunlsdx::step::StepTolerances tolerances,
                            cunlsdx::step::DampingRule rule, OptimizerState *optimizer) {
  const int problem = blockIdx.x * blockDim.x + threadIdx.x;
  if (problem >= kNumProblems) {
    return;
  }
  // Active unless the cost is not finite or already below tolerance (nothing to do).
  optimizer[problem].progress =
      cunlsdx::step::Begin(cost[problem], tolerances.cost_tolerance, /*frozen=*/false);
  optimizer[problem].damping_factor = rule.initial_damping_factor;
}

/**
 * Thread per problem: completes the step's measurements, then lets step::Decide judge the step.
 * Counts the problems still active, so the host knows when to stop the loop.
 */
__global__ void DecideKernel(cunlsdx::step::DampingRule rule,
                             cunlsdx::step::StepTolerances tolerances, cunlsdx::step::Policy policy,
                             LinearizedProblem current, LinearizedProblem trial,
                             OptimizerState *optimizer, int *num_active) {
  const int problem = blockIdx.x * blockDim.x + threadIdx.x;
  if (problem >= kNumProblems) {
    return;
  }
  OptimizerState &state = optimizer[problem];

  // SolveKernel measured δ and ResidualKernel the actual reduction; what is left is the cost and
  // the gradient norms at both ends of the step.
  state.last_step.new_cost = trial.cost[problem];
  state.last_step.gradient_norm_squared = SquaredNorm(current.gradient + problem * kN, kN);
  state.last_step.new_gradient_norm_squared = SquaredNorm(trial.gradient + problem * kN, kN);

  // cuNLSDx: take or reject, converged or not, next λ. Updates state.progress and
  // state.damping_factor; an inactive problem is left as it is.
  state.take_step =
      cunlsdx::step::Decide(cunlsdx::step::kLevenbergMarquardt, rule, tolerances, policy,
                            state.last_step, state.damping_factor, state.progress);
  if (state.progress.active) {
    atomicAdd(num_active, 1);
  }
}

/**
 * Thread per problem: ends step control. A problem still active ran out of the engine's iterations
 * (termination kMaxIterations); the others already say why they stopped.
 */
__global__ void FinishKernel(OptimizerState *optimizer) {
  const int problem = blockIdx.x * blockDim.x + threadIdx.x;
  if (problem < kNumProblems) {
    cunlsdx::step::Finish(optimizer[problem].progress);
  }
}
