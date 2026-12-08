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

// Levenberg-Marquardt with cuNLSDx: 4096 small SE(2) pose graphs solved at once on the GPU.
//
// Start here. This file is the solver loop, the part an engine (such as Warp's
// warp.optim.least_squares) writes around cuNLSDx. Each line of the loop launches a kernel, and
// each kernel calls one part of cuNLSDx:
//
//   what                         kernel           cuNLSDx call                       file
//   ---------------------------  ---------------  ---------------------------------  -----------
//   linearize at the poses x     ResidualKernel   factor::SE2BetweenLinearize        linearize
//                                AssembleKernel   normal::AddToNormalEquationsWarp   linearize
//   start step control           BeginKernel      step::Begin                        step_control
//   while some problem is active:
//     solve (H + λD) δ = -g      SolveKernel      step::DiagonalDampingTerm,         lm_step
//                                                 normal::StepCurvatureRow
//     trial = x ⊞ δ              PlusKernel       manifold::SE2Plus                  lm_step
//     linearize at trial         ResidualKernel, AssembleKernel                      linearize
//     take or reject the step    DecideKernel     step::Decide                       step_control
//     if taken: x = trial        AcceptKernel     (a copy)                           lm_step
//   end step control             FinishKernel     step::Finish                       step_control
//
// The files are .cuh headers of the same names. Then read problem.cuh (what is solved),
// linearize.cuh, lm_step.cuh and step_control.cuh.
// utils/ holds what is not cuNLSDx: the dense linear solver (yours to choose), CUDA plumbing, the
// test data and the report.
//
// The problems are independent: a kernel's thread (or block) works on one problem's factor, pose
// or system, and each problem stops on its own. The loop runs until no problem is active.

#include "cunlsdx/step/control.cuh"
#include "linearize.cuh"
#include "lm_step.cuh"
#include "problem.cuh"
#include "step_control.cuh"
#include "utils/buffers.cuh"
#include "utils/cuda_utils.cuh"
#include "utils/report.cuh"
#include "utils/test_data.cuh"

using namespace cunlsdx;

int main() {
  // ---- 1. Settings of cuNLSDx's step control (fields documented in cunlsdx/step/lm_gn.cuh and
  //         control.cuh). They are the usual LM knobs; these values suit float32.

  // How λ evolves: start at 1e-4; after a good step (gain ratio > 0.25) multiply it by 1/3;
  // after rejections in a row multiply it by 2, then 4, then 8, ...; stay within [1e-10, 1e10].
  const step::DampingRule rule{/*initial_damping_factor=*/1e-4f,
                               /*min_damping_factor=*/1e-10f,
                               /*max_damping_factor=*/1e10f,
                               /*increase_factor=*/2.f,
                               /*decrease_factor=*/1.f / 3.f,
                               /*decrease_threshold=*/0.25f,
                               /*min_diagonal=*/1e-6f};
  // When a problem has converged, and when a step is good enough to take.
  const step::StepTolerances tolerances{/*state_tolerance=*/1e-12f, /*cost_tolerance=*/1e-10f,
                                        /*relative_reduction_tolerance=*/1e-8f,
                                        /*min_gain_ratio=*/1e-3f};
  // When to give up on a problem. max_iterations = 0: the loop below sets the budget.
  const step::Policy policy{/*max_consecutive_rejections=*/10, /*max_iterations=*/0,
                            /*line_search=*/false};
  constexpr int kMaxIterations = 30;  // the engine's iteration budget

  // ---- 2. Buffers.

  const PoseGraphData data = MakePoseGraphData();  // measurements and initial poses (utils/)
  float *poses = data.poses;                       // x: the current poses, solved in place
  float *trial_poses = DeviceAlloc<float>(kNumProblems * kPoses * 9);  // x ⊞ δ
  float *delta = DeviceAlloc<float>(kNumProblems * kN);                // δ
  // Two linearizations: at x (the step is computed from it) and at x ⊞ δ (the step is judged
  // with it, and it becomes the one at x if the step is taken).
  const LinearizedProblem current = MakeLinearizedProblem(), trial = MakeLinearizedProblem();
  int *num_active = DeviceAlloc<int>(1);
  // Step control starts "active" for every problem, so that the first linearization covers them
  // all; BeginKernel then sets the real state from the initial cost.
  OptimizerState initial{};
  initial.progress.active = 1;
  OptimizerState *optimizer = Upload(std::vector<OptimizerState>(kNumProblems, initial));

  // ---- 3. The solve.

  const Timer timer;
  Linearize(poses, data.measurements, optimizer, current);
  BeginKernel<<<Blocks(kNumProblems, kStepThreads), kStepThreads>>>(current.cost, tolerances, rule,
                                                                    optimizer);
  int iteration = 0;
  while (iteration < kMaxIterations) {
    ++iteration;
    // Compute δ from H and g at x, and move: trial = x ⊞ δ.
    SolveKernel<<<kNumProblems, kSolveThreads>>>(rule, current, optimizer, delta);
    PlusKernel<<<Blocks(kNumProblems * kPoses, kLinearizeThreads), kLinearizeThreads>>>(
        poses, delta, optimizer, trial_poses);

    // Linearize at the trial poses; passing the residuals at x also measures the actual cost
    // reduction of the step.
    Linearize(trial_poses, data.measurements, optimizer, trial, current.residuals);

    // Judge the step (cuNLSDx), then take it where step::Decide says so.
    CHECK_CUDA(cudaMemsetAsync(num_active, 0, sizeof(int)));
    DecideKernel<<<Blocks(kNumProblems, kStepThreads), kStepThreads>>>(
        rule, tolerances, policy, current, trial, optimizer, num_active);
    AcceptKernel<<<kNumProblems, kLinearizeThreads>>>(optimizer, trial_poses, trial, poses,
                                                      current);

    // The engine's stopping rule: once no problem is active. Reading the count back is the loop's
    // only host synchronization; an engine that must not synchronize (CUDA graphs, real time)
    // runs a fixed number of iterations instead, and inactive problems then cost almost nothing.
    if (Download(num_active, 1)[0] == 0) {
      break;
    }
  }
  FinishKernel<<<Blocks(kNumProblems, kStepThreads), kStepThreads>>>(optimizer);
  const double ms = timer.Milliseconds();  // waits for the GPU

  // ---- 4. The result: each problem's progress (step::State) says its final cost, its number of
  //         steps and why it stopped. current.cost still holds the initial cost: taken steps
  //         update progress.cost instead.

  const bool ok = Report(ms, iteration, Download(current.cost, kNumProblems),
                         Download(optimizer, kNumProblems));
  return ok ? 0 : 1;
}
