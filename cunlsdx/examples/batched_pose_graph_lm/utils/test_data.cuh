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

// Synthetic test data: ring pose graphs with noisy measurements and a perturbed initial guess.

#pragma once

#include <cmath>
#include <random>
#include <vector>

#include "../problem.cuh"
#include "cuda_utils.cuh"

/** Device arrays of the test problems, in the layout of problem.cuh. */
struct PoseGraphData {
  float *poses;         // [problem][pose][3 x 3]: the initial guess (pose 0 at the truth)
  float *measurements;  // [problem][edge][3 x 3]: the measured relative pose Δ of each edge
};

/**
 * kNumProblems rings of kPoses poses on circles of slightly different radii. Edge e's measurement Δ
 * makes the between residual Log(Δ L⁻¹ R) zero at the true poses, up to noise (σ = 0.01 in
 * position, 0.005 in angle); the initial guess perturbs every pose but pose 0 (σ = 0.3, 0.2).
 */
inline PoseGraphData MakePoseGraphData() {
  struct Pose2 {
    float x, y, theta;
  };
  auto to_matrix = [](const Pose2 &p, float *m) {
    const float c = std::cos(p.theta), s = std::sin(p.theta);
    const float v[9] = {c, -s, p.x, s, c, p.y, 0.f, 0.f, 1.f};
    for (int i = 0; i < 9; ++i) {
      m[i] = v[i];
    }
  };
  auto between = [](const Pose2 &a, const Pose2 &b) {  // a⁻¹ b
    const float c = std::cos(a.theta), s = std::sin(a.theta);
    const float dx = b.x - a.x, dy = b.y - a.y;
    return Pose2{c * dx + s * dy, -s * dx + c * dy, b.theta - a.theta};
  };

  std::mt19937 rng(1);
  std::normal_distribution<float> noise(0.f, 1.f);
  std::vector<float> poses(size_t(kNumProblems) * kPoses * 9);
  std::vector<float> measurements(size_t(kNumProblems) * kEdges * 9);
  Pose2 truth[kPoses];
  for (int problem = 0; problem < kNumProblems; ++problem) {
    const float radius = 2.f + 0.001f * problem;
    for (int p = 0; p < kPoses; ++p) {
      const float a = 2.f * float(M_PI) * p / kPoses;
      truth[p] = {radius * std::cos(a), radius * std::sin(a), a + 0.5f * float(M_PI)};
    }
    for (int e = 0; e < kEdges; ++e) {
      // Log(Δ L⁻¹ R) = 0 for Δ = (L⁻¹ R)⁻¹ = R⁻¹ L.
      Pose2 d = between(truth[SecondPose(e)], truth[FirstPose(e)]);
      d.x += 0.01f * noise(rng);
      d.y += 0.01f * noise(rng);
      d.theta += 0.005f * noise(rng);
      to_matrix(d, &measurements[(size_t(problem) * kEdges + e) * 9]);
    }
    for (int p = 0; p < kPoses; ++p) {
      Pose2 guess = truth[p];
      if (p > 0) {
        guess.x += 0.3f * noise(rng);
        guess.y += 0.3f * noise(rng);
        guess.theta += 0.2f * noise(rng);
      }
      to_matrix(guess, &poses[(size_t(problem) * kPoses + p) * 9]);
    }
  }
  return {Upload(poses), Upload(measurements)};
}
