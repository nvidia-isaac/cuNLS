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

// Step 2 of the walkthrough (README.md): linearize, i.e. build the normal equations at some poses.
//
// Two kernels, the first an engine writes for any least-squares problem:
//
//   ResidualKernel   a thread per edge: the residual r and its Jacobian J = ∂r/∂δ.
//                    This is the user's model. Here cuNLSDx has it built in
//                    (factor::SE2BetweenLinearize); for your own residual you write these lines.
//   AssembleKernel   a warp per edge: adds the edge's JᵀJ to H and Jᵀr to g
//                    (normal::AddToNormalEquationsWarp). Every factor of every problem goes through
//                    it.
//
// Both skip problems that step control has stopped (progress.active == 0): their work is done.

#pragma once

#include "cunlsdx/factor/between.cuh"
#include "cunlsdx/normal/assembly.cuh"
#include "problem.cuh"
#include "utils/cuda_utils.cuh"

constexpr int kLinearizeThreads = 128;

/**
 * Thread per (problem, edge): the edge's residual, Jacobian and cost ½ |r|².
 *
 * At the trial poses (`residuals_at_x` given) it also sums the step's actual cost reduction, edge
 * by edge, as ½ Σ (r_x - r)(r_x + r). Mathematically that is cost(x) - cost(trial), but computed
 * this way it stays exact in float32: near the optimum both costs agree in all their digits and
 * their difference would round to zero, which would make step control judge the step blindly.
 */
__global__ void ResidualKernel(const float *poses, const float *measurements,
                               OptimizerState *optimizer, LinearizedProblem out,
                               const float *residuals_at_x) {
  // One factor (edge) per thread; factors are numbered problem by problem.
  const int factor = blockIdx.x * blockDim.x + threadIdx.x;
  if (factor >= kNumProblems * kEdges) {
    return;
  }
  const int problem = factor / kEdges, edge = factor % kEdges;
  if (!optimizer[problem].progress.active) {
    return;
  }

  // cuNLSDx: r = Log(Δ L⁻¹ R) and its 3 x 6 Jacobian [∂r/∂δ_L | ∂r/∂δ_R]. The outputs may be
  // anywhere (registers, shared or global memory); here they go straight to global memory.
  const float *problem_poses = poses + problem * kPoses * 9;
  float *r = out.residuals + factor * kResiduals;
  cunlsdx::factor::SE2BetweenLinearize(
      problem_poses + 9 * FirstPose(edge), problem_poses + 9 * SecondPose(edge),
      measurements + 9 * factor, r, out.jacobians + factor * kResiduals * kEdgeColumns);
  atomicAdd(&out.cost[problem], 0.5f * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]));

  if (residuals_at_x != nullptr) {
    const float *r_x = residuals_at_x + factor * kResiduals;
    float reduction = 0.f;
    for (int i = 0; i < kResiduals; ++i) {
      reduction += (r_x[i] - r[i]) * (r_x[i] + r[i]);
    }
    atomicAdd(&optimizer[problem].last_step.actual_reduction, 0.5f * reduction);
  }
}

/**
 * A warp per (problem, edge): adds the edge's JᵀJ (6 x 6) and Jᵀr (6) to its problem's H and g.
 *
 * Why a warp and not a thread per edge: the 32 lanes load the edge's Jacobian with coalesced reads
 * and split the 21 + 6 output entries among them, which is several times faster. All 32 lanes call
 * the function with the same edge, so a warp exits as a whole (never lane by lane).
 */
__global__ void AssembleKernel(const OptimizerState *optimizer, LinearizedProblem linearized) {
  constexpr int kWarps = kLinearizeThreads / 32;
  // Each warp's private scratch for one edge (J and r), sized by cuNLSDx.
  __shared__ float stage[kWarps][cunlsdx::normal::WarpStageFloats(kResiduals, kEdgeColumns)];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int factor = blockIdx.x * kWarps + warp;  // problem * kEdges + edge
  if (factor >= kNumProblems * kEdges) {
    return;
  }
  const int problem = factor / kEdges, edge = factor % kEdges;
  if (!optimizer[problem].progress.active) {
    return;
  }

  // Where the entries go. The Jacobian's columns are the edge's two poses, 3 each; state_offsets
  // places each pose's block in the problem's dense H and g. A negative offset (pose 0) means
  // "fixed": its rows and columns are skipped.
  const int state_offsets[2] = {Column(FirstPose(edge)), Column(SecondPose(edge))};
  const int state_tangent_sizes[2] = {3, 3};
  const cunlsdx::normal::DenseStorage storage{state_offsets, linearized.hessian + problem * kN * kN,
                                              /*leading_dimension=*/kN,
                                              linearized.gradient + problem * kN};

  cunlsdx::normal::AddToNormalEquationsWarp(
      linearized.jacobians + factor * kResiduals * kEdgeColumns,
      linearized.residuals + factor * kResiduals, kResiduals,
      /*num_states=*/2, state_tangent_sizes, stage[warp], lane, storage);
}

/**
 * Host: H, g and the cost of every active problem at `poses`, into `out`. Pass the residuals at x
 * when linearizing at trial poses, to also measure the step's actual reduction.
 */
inline void Linearize(const float *poses, const float *measurements, OptimizerState *optimizer,
                      const LinearizedProblem &out, const float *residuals_at_x = nullptr) {
  // AddToNormalEquationsWarp and the cost add into these with atomics: start from zero.
  CHECK_CUDA(cudaMemsetAsync(out.hessian, 0, kNumProblems * kN * kN * sizeof(float)));
  CHECK_CUDA(cudaMemsetAsync(out.gradient, 0, kNumProblems * kN * sizeof(float)));
  CHECK_CUDA(cudaMemsetAsync(out.cost, 0, kNumProblems * sizeof(float)));

  const int num_factors = kNumProblems * kEdges;
  ResidualKernel<<<Blocks(num_factors, kLinearizeThreads), kLinearizeThreads>>>(
      poses, measurements, optimizer, out, residuals_at_x);
  AssembleKernel<<<Blocks(num_factors, kLinearizeThreads / 32), kLinearizeThreads>>>(optimizer,
                                                                                     out);
}
