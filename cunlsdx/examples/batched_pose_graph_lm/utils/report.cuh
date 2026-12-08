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

// The example's result: what it prints, and the check that makes it a test.

#pragma once

#include <cmath>
#include <cstdio>
#include <vector>

#include "../problem.cuh"
#include "cunlsdx/step/control.cuh"
#include "linear_solver.cuh"

/**
 * Prints the solve's outcome and checks it: every problem converged, and near the noise floor
 * (measurement noise σ ≈ 0.01 over 3 x kEdges residuals gives a cost near ½ · 24 · 1e-4 ≈ 1e-3;
 * far above it means the solve failed).
 */
inline bool Report(double ms, int loop_iterations, const std::vector<float> &initial_cost,
                   const std::vector<OptimizerState> &optimizer) {
  double mean_initial = 0, mean_final = 0, mean_steps = 0, worst_final = 0;
  int converged = 0;
  for (int problem = 0; problem < kNumProblems; ++problem) {
    const cunlsdx::step::State &progress = optimizer[problem].progress;
    mean_initial += initial_cost[problem] / kNumProblems;
    mean_final += progress.cost / kNumProblems;
    mean_steps += double(progress.iterations) / kNumProblems;
    worst_final = std::fmax(worst_final, progress.cost);
    converged += cunlsdx::step::IsConverged(progress.termination);  // why did it stop?
  }
  std::printf(
      "%d pose graphs (%d poses, %d unknowns each), %s: %.2f ms, %d loop iterations, "
      "%.1f steps per problem on average, %d converged\n",
      kNumProblems, kPoses, kN, kSolverName, ms, loop_iterations, mean_steps, converged);
  std::printf("cost: %.6g initial -> %.6g final (mean), %.6g final (worst)\n", mean_initial,
              mean_final, worst_final);
  const bool ok =
      worst_final < 1e-2 && mean_final < 0.01 * mean_initial && converged == kNumProblems;
  std::printf("[%s] batched_pose_graph_lm\n", ok ? "PASS" : "FAIL");
  return ok;
}
