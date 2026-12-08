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

// Step 1 of the walkthrough (README.md): the problem, and the data the solve keeps per problem.
//
// We solve many independent least-squares problems at once, one per CUDA "batch entry". Each
// problem is a small 2D pose graph: a ring of kPoses robot poses in SE(2) (position and heading).
// Each edge holds a measured relative pose between two neighbouring poses: kPoses - 1 odometry
// edges and one loop closure from the last pose back to the first. The solve moves the poses
// until the edges agree with their measurements in the least-squares sense:
//
//   minimize over the poses  ½ Σ_edges |r_edge|²,   r_edge = Log(Δ L⁻¹ R)
//
// with L, R the edge's two poses and Δ its measurement (cuNLSDx's SE(2) between factor: each edge
// is one factor).
//
// Two conventions to know before reading the kernels:
//
// * Storage. cuNLSDx stores a Lie group element as its matrix: an SE(2) pose is a row-major
//   3 x 3 transform, 9 floats. The poses of problem p are poses[p][pose][9].
//
// * Unknowns. A pose is not a vector, so LM does not solve for poses directly. It solves for a
//   small correction δ in each pose's tangent space (3 numbers: v_x, v_y, θ) and then applies it
//   as x ⊞ δ = x Exp(δ) (the "right perturbation" that every cuNLSDx Jacobian assumes). Pose 0 is
//   fixed: without it the whole ring could slide and rotate freely and H would be singular. So a
//   problem has kN = 3 (kPoses - 1) unknowns, and Column(pose) says where a pose's three live in
//   δ, H and g.

#pragma once

#include "cunlsdx/step/lm_gn.cuh"

// ---- Sizes.

constexpr int kNumProblems = 4096;    // problems solved together; each is independent
constexpr int kPoses = 8;             // poses per problem (pose 0 fixed)
constexpr int kEdges = kPoses;        // kPoses - 1 odometry edges and one loop closure
constexpr int kN = 3 * (kPoses - 1);  // unknowns per problem: a 3-vector tangent per free pose
constexpr int kResiduals = 3;         // residuals per edge (an SE(2) tangent)
constexpr int kEdgeColumns = 6;       // Jacobian columns per edge: 3 per pose, two poses

// ---- The problem's layout.

/** Edge e joins pose e and pose (e + 1) % kPoses: the last edge is the loop closure. */
__host__ __device__ inline int FirstPose(int edge) { return edge; }
__host__ __device__ inline int SecondPose(int edge) { return (edge + 1) % kPoses; }

/** Where pose p's 3 unknowns start in δ, H and g; -1 for pose 0, which is fixed. */
__host__ __device__ inline int Column(int pose) { return pose == 0 ? -1 : 3 * (pose - 1); }

// ---- What the solve keeps per problem.

/**
 * Every problem linearized at one set of poses: the residuals and Jacobians of its edges, and the
 * normal equations H δ = -g they add up to. The solve keeps two: at the current poses x and at the
 * trial poses x ⊞ δ.
 */
struct LinearizedProblem {
  float *residuals;  // [problem][edge][kResiduals]
  float *jacobians;  // [problem][edge][kResiduals x kEdgeColumns], row-major: ∂r/∂(first, second)
  float *hessian;    // [problem][kN x kN], row-major: H = Σ JᵀJ (Gauss-Newton approximation)
  float *gradient;  // [problem][kN]:      g = Σ Jᵀr
  float *cost;      // [problem]:          ½ Σ |r|²
};

/**
 * The optimizer's state of one problem: what cuNLSDx's step control (step::Begin, step::Decide,
 * step::Finish) reads and writes. The engine stores it however it likes (here one struct per
 * problem); the step functions only see its fields.
 */
struct OptimizerState {
  cunlsdx::step::State progress;  // current cost, still active?, iterations, why it stopped
  float damping_factor;           // λ: how far LM leans from Gauss-Newton towards gradient descent

  // The last step δ, measured for step::Decide: SolveKernel (its curvatures and |δ|²),
  // ResidualKernel (the actual cost reduction) and DecideKernel (costs and gradient norms).
  cunlsdx::step::StepMeasurements last_step;
  int take_step;  // step::Decide's verdict on the last step: 1, the trial poses become x
};
