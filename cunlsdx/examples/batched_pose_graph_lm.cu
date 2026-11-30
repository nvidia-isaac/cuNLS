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

// Many small SE(2) pose graphs solved by Levenberg-Marquardt, one thread block per graph, the
// whole solve in one kernel: the way a JIT system such as Warp would use cuNLSDx.
//
// Each environment is a ring of kPoses poses: odometry between consecutive poses and one loop
// closure, pose 0 fixed. Per iteration the block
//   1. linearizes the between factors (cunlsdx/factor/between.cuh, lie.cuh),
//   2. accumulates the dense normal equations (cunlsdx/normal/assembly.cuh),
//   3. damps them (cunlsdx/step/lm_gn.cuh),
//   4. solves them with a small in-block Cholesky: the caller's linear solver, here written out
//      so the example has no dependency; cuSolverDx potrf / potrs, or Warp's tile_cholesky and
//      tile_cholesky_solve, take this place in practice,
//   5. applies x ⊞ δ (cunlsdx/manifold/plus.cuh) and lets step control accept or reject it.

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "cunlsdx/factor/between.cuh"
#include "cunlsdx/lie/lie.cuh"
#include "cunlsdx/manifold/plus.cuh"
#include "cunlsdx/normal/assembly.cuh"
#include "cunlsdx/normal/curvature.cuh"
#include "cunlsdx/normal/pattern.cuh"
#include "cunlsdx/step/lm_gn.cuh"

#define CHECK_CUDA(call)                                                               \
  do {                                                                                 \
    const cudaError_t _e = (call);                                                     \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

namespace {

using namespace cunlsdx;

constexpr int kPoses = 8;             // poses per environment (pose 0 fixed)
constexpr int kEdges = kPoses;        // kPoses - 1 odometry edges and one loop closure
constexpr int kN = 3 * (kPoses - 1);  // unknowns
constexpr int kThreads = 64;
constexpr int kMaxIterations = 20;

/** Column of pose p's tangent in the system (-1: pose 0, fixed). */
__device__ inline int Column(int p) { return p == 0 ? -1 : 3 * (p - 1); }

/** Edge e connects pose e and pose (e + 1) % kPoses. */
__device__ inline int Left(int e) { return e; }
__device__ inline int Right(int e) { return (e + 1) % kPoses; }

/**
 * Residuals (and Jacobians if `jac` is set) of every edge at poses `x`, and the cost ½ Σ |r|²
 * into *cost. The between factor in cuNLSDx is three device steps: the error E = Δ L⁻¹ R, the
 * residual Log(E), and the Jacobian from the residual.
 */
__device__ void Linearize(const float (*x)[9], const float *deltas, const float **pointers,
                          float *res, float *jac, float *cost) {
  const int e = threadIdx.x;
  if (e < kEdges) {
    pointers[2 * e] = x[Left(e)];
    pointers[2 * e + 1] = x[Right(e)];
    float E[9];
    factor::SE2BetweenError(x[Left(e)], x[Right(e)], deltas + 9 * e, E);
    lie::LogSE2(E, res + 3 * e);
    if (jac != nullptr) {
      FactorItems items;
      items.num_items = kEdges;
      items.num_factors = kEdges;
      items.state_pointers = pointers;
      factor::SE2BetweenJacobianItem(items, e, res, deltas, jac);
    }
    const float *r = res + 3 * e;
    atomicAdd(cost, 0.5f * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]));
  }
}

/** In-place Cholesky H = L Lᵀ (lower triangle) and the solve L Lᵀ δ = -g, by one block. */
__device__ void CholeskySolve(float (*H)[kN], const float *g, float *delta) {
  for (int k = 0; k < kN; ++k) {
    if (threadIdx.x == 0) H[k][k] = sqrtf(H[k][k]);
    __syncthreads();
    for (int i = k + 1 + threadIdx.x; i < kN; i += blockDim.x) H[i][k] /= H[k][k];
    __syncthreads();
    for (int idx = threadIdx.x; idx < kN * kN; idx += blockDim.x) {
      const int i = idx / kN, j = idx % kN;
      if (j > k && j <= i) H[i][j] -= H[i][k] * H[j][k];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < kN; ++i) {  // L y = -g
      float s = -g[i];
      for (int j = 0; j < i; ++j) s -= H[i][j] * delta[j];
      delta[i] = s / H[i][i];
    }
    for (int i = kN - 1; i >= 0; --i) {  // Lᵀ δ = y
      float s = delta[i];
      for (int j = i + 1; j < kN; ++j) s -= H[j][i] * delta[j];
      delta[i] = s / H[i][i];
    }
  }
  __syncthreads();
}

__global__ void __launch_bounds__(kThreads)
    SolvePoseGraphs(float *poses, const float *measurements, float *initial_cost, float *final_cost,
                    int *iterations) {
  __shared__ float x[kPoses][9], trial[kPoses][9];
  __shared__ float deltas[kEdges * 9];
  __shared__ const float *pointers[2 * kEdges];
  __shared__ float res[kEdges * 3], jac[kEdges * 18];
  __shared__ float H[kN][kN], H0[kN][kN], g[kN], delta[kN];
  __shared__ float stage[kThreads / 32][normal::WarpStageFloats(3, 6)];
  __shared__ float cost, new_cost, step_squared, matrix_weight, diag_weight, lambda, quality;
  __shared__ int outcome, rejected, done;

  const int env = blockIdx.x;
  for (int i = threadIdx.x; i < kPoses * 9; i += blockDim.x) {
    x[i / 9][i % 9] = poses[env * kPoses * 9 + i];
  }
  for (int i = threadIdx.x; i < kEdges * 9; i += blockDim.x) {
    deltas[i] = measurements[env * kEdges * 9 + i];
  }
  if (threadIdx.x == 0) {
    cost = 0.f;
    done = 0;
    rejected = 0;
    outcome = step::kStepInactive;
  }
  __syncthreads();

  const step::DampingRule rule{1e-4f, 1e-10f, 1e10f, 2.f, 1.f / 3.f, 0.25f, 1e-6f};
  const step::StepTolerances tol{1e-12f, 1e-10f, 1e-8f, 1e-3f};
  int it = 0;
  for (; it < kMaxIterations && !done; ++it) {
    // 1-2. Linearize at x, accumulate H = Σ JᵀJ and g = Σ Jᵀr.
    for (int i = threadIdx.x; i < kN * kN; i += blockDim.x) H[i / kN][i % kN] = 0.f;
    for (int i = threadIdx.x; i < kN; i += blockDim.x) g[i] = 0.f;
    if (threadIdx.x == 0) cost = 0.f;
    __syncthreads();
    Linearize(x, deltas, pointers, res, jac, &cost);
    __syncthreads();
    if (it == 0 && threadIdx.x == 0) initial_cost[env] = cost;
    {
      // One warp per edge (two warps take turns): coalesced loads, the 21 + 6 entries of an
      // edge split among the lanes.
      FactorItems items;
      items.num_items = kEdges;
      items.num_factors = kEdges;
      items.state_pointers = pointers;
      items.residuals = res;
      items.jacobians = jac;
      const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, dims[2] = {3, 3};
      for (int e = warp; e < kEdges; e += kThreads / 32) {
        const int columns[2] = {Column(Left(e)), Column(Right(e))};
        normal::ScatterItemWarp(items, e, 3, 2, dims, stage[warp], lane,
                                normal::DenseStorage{columns, &H[0][0], kN, g});
      }
    }
    __syncthreads();

    // 3. λ from the last step, then H + λ max(diag(H), min_diagonal); keep H0 undamped.
    if (threadIdx.x == 0) {
      lambda = step::UpdatedLambda(rule, it == 0, lambda, outcome, rejected, quality);
    }
    for (int i = threadIdx.x; i < kN * kN; i += blockDim.x) H0[i / kN][i % kN] = H[i / kN][i % kN];
    __syncthreads();
    for (int i = threadIdx.x; i < kN; i += blockDim.x) {
      H[i][i] += step::DampingEntry(lambda, H[i][i], rule.min_diagonal);
    }
    __syncthreads();

    // 4. The caller's linear solver.
    CholeskySolve(H, g, delta);

    // 5. Trial x ⊞ δ, its cost, and the curvature terms of the predicted reduction.
    for (int p = 1 + threadIdx.x; p < kPoses; p += blockDim.x) {
      manifold::SE2Plus(x[p], delta + Column(p), trial[p]);
    }
    for (int i = threadIdx.x; i < 9; i += blockDim.x) trial[0][i] = x[0][i];
    if (threadIdx.x == 0) {
      new_cost = step_squared = matrix_weight = diag_weight = 0.f;
    }
    __syncthreads();
    Linearize(trial, deltas, pointers, res, nullptr, &new_cost);
    for (int i = threadIdx.x; i < kN; i += blockDim.x) {
      const normal::Curvature c = normal::DenseCurvatureRow(H0[i], kN, delta, i);
      atomicAdd(&matrix_weight, c.matrix);
      atomicAdd(&diag_weight, c.diagonal);
      atomicAdd(&step_squared, delta[i] * delta[i]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      const step::StepDecision d = step::ClassifyLmStep(cost, new_cost, step_squared, diag_weight,
                                                        matrix_weight, lambda, tol);
      quality = d.quality;
      outcome = d.reject ? step::kStepRejected : step::kStepTaken;
      rejected = d.reject ? rejected + 1 : 0;
      if (!d.reject) cost = new_cost;
      done = d.converged != step::kNotConverged;
    }
    __syncthreads();
    if (outcome == step::kStepTaken) {
      for (int i = threadIdx.x; i < kPoses * 9; i += blockDim.x)
        x[i / 9][i % 9] = trial[i / 9][i % 9];
    }
    __syncthreads();
  }

  for (int i = threadIdx.x; i < kPoses * 9; i += blockDim.x) {
    poses[env * kPoses * 9 + i] = x[i / 9][i % 9];
  }
  if (threadIdx.x == 0) {
    final_cost[env] = cost;
    iterations[env] = it;
  }
}

// Host side: ground truth on a circle, noisy relative measurements, a perturbed initial guess.
struct Pose2 {
  float x, y, theta;
};

void ToMatrix(const Pose2 &p, float *m) {
  const float c = std::cos(p.theta), s = std::sin(p.theta);
  const float v[9] = {c, -s, p.x, s, c, p.y, 0.f, 0.f, 1.f};
  for (int i = 0; i < 9; ++i) m[i] = v[i];
}

/** a⁻¹ b for SE(2) poses. */
Pose2 Between(const Pose2 &a, const Pose2 &b) {
  const float c = std::cos(a.theta), s = std::sin(a.theta);
  const float dx = b.x - a.x, dy = b.y - a.y;
  return {c * dx + s * dy, -s * dx + c * dy, b.theta - a.theta};
}

}  // namespace

int main() {
  const int num_envs = 4096;
  std::mt19937 rng(1);
  std::normal_distribution<float> noise(0.f, 1.f);

  std::vector<float> poses(num_envs * kPoses * 9), measurements(num_envs * kEdges * 9);
  for (int env = 0; env < num_envs; ++env) {
    std::vector<Pose2> truth(kPoses);
    const float radius = 2.f + 0.001f * env;
    for (int p = 0; p < kPoses; ++p) {
      const float a = 2.f * float(M_PI) * p / kPoses;
      truth[p] = {radius * std::cos(a), radius * std::sin(a), a + 0.5f * float(M_PI)};
    }
    for (int e = 0; e < kEdges; ++e) {
      // The between factor's measurement Δ makes r = Log(Δ L⁻¹ R) zero at the truth:
      // Δ = (L⁻¹ R)⁻¹ = R⁻¹ L, plus noise.
      Pose2 d = Between(truth[(e + 1) % kPoses], truth[e]);
      d.x += 0.01f * noise(rng);
      d.y += 0.01f * noise(rng);
      d.theta += 0.005f * noise(rng);
      ToMatrix(d, &measurements[(env * kEdges + e) * 9]);
    }
    for (int p = 0; p < kPoses; ++p) {
      Pose2 guess = truth[p];
      if (p > 0) {
        guess.x += 0.3f * noise(rng);
        guess.y += 0.3f * noise(rng);
        guess.theta += 0.2f * noise(rng);
      }
      ToMatrix(guess, &poses[(env * kPoses + p) * 9]);
    }
  }

  float *d_poses, *d_measurements, *d_initial, *d_final;
  int *d_iterations;
  CHECK_CUDA(cudaMalloc(&d_poses, poses.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_measurements, measurements.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_initial, num_envs * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_final, num_envs * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_iterations, num_envs * sizeof(int)));
  CHECK_CUDA(
      cudaMemcpy(d_poses, poses.data(), poses.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_measurements, measurements.data(), measurements.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  const auto start = std::chrono::steady_clock::now();
  SolvePoseGraphs<<<num_envs, kThreads>>>(d_poses, d_measurements, d_initial, d_final,
                                          d_iterations);
  CHECK_CUDA(cudaDeviceSynchronize());
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

  std::vector<float> initial(num_envs), final_cost(num_envs);
  std::vector<int> iterations(num_envs);
  CHECK_CUDA(
      cudaMemcpy(initial.data(), d_initial, num_envs * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(
      cudaMemcpy(final_cost.data(), d_final, num_envs * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(
      cudaMemcpy(iterations.data(), d_iterations, num_envs * sizeof(int), cudaMemcpyDeviceToHost));
  double mean_initial = 0, mean_final = 0, mean_iterations = 0, worst_final = 0;
  for (int env = 0; env < num_envs; ++env) {
    mean_initial += initial[env] / num_envs;
    mean_final += final_cost[env] / num_envs;
    mean_iterations += double(iterations[env]) / num_envs;
    worst_final = std::fmax(worst_final, final_cost[env]);
  }
  std::printf("%d pose graphs (%d poses, %d unknowns each): %.2f ms, %.1f iterations on average\n",
              num_envs, kPoses, kN, ms, mean_iterations);
  std::printf("cost: %.4g initial -> %.4g final (mean), %.4g final (worst)\n", mean_initial,
              mean_final, worst_final);

  for (void *p : {(void *)d_poses, (void *)d_measurements, (void *)d_initial, (void *)d_final,
                  (void *)d_iterations}) {
    CHECK_CUDA(cudaFree(p));
  }
  // The noise floor: residual noise σ ≈ 0.01 over 3 kEdges components gives a cost near
  // ½ · 24 · 1e-4 ≈ 1e-3; far above it means the solve failed.
  const bool ok = worst_final < 1e-2 && mean_final < 0.01 * mean_initial;
  std::printf("[%s] batched_pose_graph_lm\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
