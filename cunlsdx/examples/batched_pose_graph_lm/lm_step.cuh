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

// Step 3 of the walkthrough (README.md): compute a Levenberg-Marquardt step and try it.
//
//   SolveKernel    a block per problem: solve the damped normal equations (H + λD) δ = -g, and
//                  measure δ for step control (δᵀHδ, δᵀDδ, |δ|²).
//   PlusKernel     a thread per pose: trial = x ⊞ δ.
//   AcceptKernel   a block per problem, after step::Decide took the step: trial becomes current.
//
// What damping does: with λ = 0 the step is the Gauss-Newton step, fast near the optimum but
// unreliable far from it. A large λ shrinks the step and turns it towards the gradient, which is
// slow but safe. step::Decide raises λ after a bad step and lowers it after a good one
// (step_control.cuh), so the solver moves between the two by itself.

#pragma once

#include "cunlsdx/manifold/plus.cuh"
#include "cunlsdx/normal/assembly.cuh"
#include "cunlsdx/step/lm_gn.cuh"
#include "problem.cuh"
#include "utils/linear_solver.cuh"

constexpr int kSolveThreads = 64;  // threads per SolveKernel block (one block per problem)

/**
 * Block per problem: solves (H + λD) δ = -g, D = diag(H), and measures the step.
 *
 * step::Decide needs to know how much the step was *predicted* to lower the cost; that prediction
 * is built from δᵀHδ and δᵀDδ, taken with the undamped H. So H is copied and damped in shared
 * memory, and the original stays untouched.
 *
 * A failed solve (H + λD not positive definite) writes a NaN step. That is the simplest correct
 * handling: step::Decide never takes a non-finite step, rejects it and raises λ, and the next solve
 * is better conditioned.
 */
__global__ void __launch_bounds__(kSolveThreads)
    SolveKernel(cunlsdx::step::DampingRule rule, LinearizedProblem current,
                OptimizerState *optimizer, float *delta) {
  __shared__ float A[kN * kN], b[kN];
  __shared__ float curvature, diagonal_curvature, norm_squared;
  const int problem = blockIdx.x;
  OptimizerState &state = optimizer[problem];
  if (!state.progress.active) {
    return;  // the whole block leaves together
  }
  const float *H = current.hessian + problem * kN * kN;

  // 1. A = H + λD and b = -g. cuNLSDx gives the diagonal term λ · max(H_ii, min_diagonal): the
  //    floor keeps unknowns that no residual observes (H_ii ≈ 0) damped too.
  for (int idx = threadIdx.x; idx < kN * kN; idx += blockDim.x) {
    const int i = idx / kN, j = idx % kN;
    const float damping =
        i == j ? cunlsdx::step::DiagonalDampingTerm(H[idx], state.damping_factor, rule.min_diagonal)
               : 0.f;
    A[idx] = H[idx] + damping;
  }
  for (int i = threadIdx.x; i < kN; i += blockDim.x) {
    b[i] = -current.gradient[problem * kN + i];
  }
  if (threadIdx.x == 0) {
    curvature = diagonal_curvature = norm_squared = 0.f;
  }
  __syncthreads();

  // 2. Solve A δ = b in place: b becomes δ. The linear solver is the engine's choice, not
  //    cuNLSDx's (utils/linear_solver.cuh).
  const bool solved = SolveSpd<kN, kSolveThreads>(A, b);
  for (int i = threadIdx.x; i < kN; i += blockDim.x) {
    if (!solved) {
      b[i] = NAN;
    }
    delta[problem * kN + i] = b[i];
  }
  __syncthreads();

  // 3. Measure δ: cuNLSDx gives each row's share of δᵀHδ and δᵀDδ; the block sums them.
  for (int i = threadIdx.x; i < kN; i += blockDim.x) {
    const cunlsdx::normal::StepCurvature row =
        cunlsdx::normal::StepCurvatureRow(H + i * kN, kN, b, i);
    atomicAdd(&curvature, row.curvature);
    atomicAdd(&diagonal_curvature, row.diagonal_curvature);
    atomicAdd(&norm_squared, b[i] * b[i]);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    state.last_step.step_curvature = curvature;                    // δᵀHδ
    state.last_step.step_diagonal_curvature = diagonal_curvature;  // δᵀDδ
    state.last_step.step_norm_squared = norm_squared;              // |δ|²
    state.last_step.actual_reduction = 0.f;  // ResidualKernel sums it at the trial poses
  }
}

/** Thread per (problem, pose): trial = x ⊞ δ = x Exp(δ). Pose 0 is fixed: copied as it is. */
__global__ void PlusKernel(const float *x, const float *delta, const OptimizerState *optimizer,
                           float *trial) {
  const int pose_index = blockIdx.x * blockDim.x + threadIdx.x;  // problem * kPoses + pose
  if (pose_index >= kNumProblems * kPoses) {
    return;
  }
  const int problem = pose_index / kPoses, pose = pose_index % kPoses;
  if (!optimizer[problem].progress.active) {
    return;
  }
  if (pose == 0) {
    for (int i = 0; i < 9; ++i) {
      trial[pose_index * 9 + i] = x[pose_index * 9 + i];
    }
  } else {
    // cuNLSDx: apply the pose's 3 entries of δ on the manifold; the result is a valid SE(2) pose.
    cunlsdx::manifold::SE2Plus(x + pose_index * 9, delta + problem * kN + Column(pose),
                               trial + pose_index * 9);
  }
}

/**
 * Block per problem whose step step::Decide took: the trial poses become the current poses x, and
 * their linearization the current one. That is why each iteration linearizes only once: the
 * linearization needed to judge the step is the one the next step starts from.
 *
 * Only what the next iteration reads is copied: H and g (next solve) and the residuals (next
 * actual reduction). The current cost lives in step::State, which step::Decide already updated.
 */
__global__ void AcceptKernel(const OptimizerState *optimizer, const float *trial_poses,
                             LinearizedProblem trial, float *poses, LinearizedProblem current) {
  const int problem = blockIdx.x;
  if (!optimizer[problem].take_step) {
    return;
  }
  auto copy = [problem](const float *from, float *to, int per_problem) {
    for (int i = threadIdx.x; i < per_problem; i += blockDim.x) {
      to[problem * per_problem + i] = from[problem * per_problem + i];
    }
  };
  copy(trial_poses, poses, kPoses * 9);
  copy(trial.residuals, current.residuals, kEdges * kResiduals);
  copy(trial.hessian, current.hessian, kN * kN);
  copy(trial.gradient, current.gradient, kN);
}
