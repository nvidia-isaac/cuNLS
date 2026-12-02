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

// Many small SE(2) pose graphs (environments) solved together by Levenberg-Marquardt, as a
// pipeline of kernels: the structure of an engine such as Warp's warp.optim.least_squares.
//
// Each environment is a ring of kPoses poses: odometry between consecutive poses and one loop
// closure, pose 0 fixed. Who does what:
//
//   user       ResidualKernel: the between factor's residual and Jacobian (factor/between.cuh)
//   cuNLSDx    AssembleKernel: H = Σ JᵀJ, g = Σ Jᵀr (normal/assembly.cuh)
//              SolveKernel: the damping (step/lm_gn.cuh) and the step's curvature
//              PlusKernel: x ⊞ δ (manifold/plus.cuh)
//              DecideKernel: take or reject, stop, next damping factor λ (step/control.cuh)
//   linear     SolveKernel: (H + λ D) δ = -g, one block per environment, with cuSolverDx's
//   solver     posv (built with -DCUNLSDX_MATHDX_DIR=...) or a small Cholesky written out here
//   engine     the loop below: buffers, launch order, when to stop
//
// Each iteration linearizes once, at the trial states x ⊞ δ; an accepted step's linearization
// becomes the current one (AcceptKernel), so the step test can read the gradient at both ends
// (the float32-robust test of step::Decide).

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "cunlsdx/factor/between.cuh"
#include "cunlsdx/manifold/plus.cuh"
#include "cunlsdx/normal/assembly.cuh"
#include "cunlsdx/step/control.cuh"

#ifdef CUNLSDX_EXAMPLE_CUSOLVERDX
#include <cusolverdx.hpp>
#endif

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
constexpr int kN = 3 * (kPoses - 1);  // unknowns per environment
constexpr int kSolveThreads = 64;     // threads of a SolveKernel block
constexpr int kThreads = 128;
constexpr int kMaxIterations = 30;

/** Column of pose p's tangent in its environment's system (-1: pose 0, fixed). */
__host__ __device__ inline int Column(int p) { return p == 0 ? -1 : 3 * (p - 1); }

/** Edge e connects pose e and pose (e + 1) % kPoses. */
__host__ __device__ inline int Left(int e) { return e; }
__host__ __device__ inline int Right(int e) { return (e + 1) % kPoses; }

/** One linearization of every environment: residuals, Jacobians, normal equations, |g|². */
struct System {
  float *residuals;              // [env][edge][3]
  float *jacobians;              // [env][edge][3 x 6], row-major
  float *hessian;                // [env][kN x kN], row-major: H = Σ JᵀJ
  float *gradient;               // [env][kN]: g = Σ Jᵀr
  float *gradient_norm_squared;  // [env]: |g|²
};

/**
 * Step control per environment: step::State stored as one array per field, the damping factor λ,
 * the step δ and its step::StepMeasurements (also one array per field).
 */
struct Steps {
  float *cost, *damping_factor;
  int *active, *consecutive_rejections, *outcome, *termination, *iterations;
  int *take_step;   // [env]: step::Decide's verdict
  int *num_active;  // environments still active after the last decision
  float *delta;     // [env][kN]
  float *new_cost, *actual_reduction, *step_norm_squared, *step_diagonal_curvature, *step_curvature;
};

__device__ step::State Load(const Steps &s, int env) {
  return {s.cost[env],    s.active[env],      s.consecutive_rejections[env],
          s.outcome[env], s.termination[env], s.iterations[env]};
}

__device__ void Store(const step::State &st, const Steps &s, int env) {
  s.cost[env] = st.cost;
  s.active[env] = st.active;
  s.consecutive_rejections[env] = st.consecutive_rejections;
  s.outcome[env] = st.outcome;
  s.termination[env] = st.termination;
  s.iterations[env] = st.iterations;
}

// ---- The user's part: residuals and Jacobians.

/**
 * Thread (env, edge): r = Log(Δ L⁻¹ R) and its 3 x 6 Jacobian, the cost ½ |r|² into cost[env];
 * with `reference` (the residuals at x), the edge's exact cost reduction ½ Σ (r_old - r)(r_old + r)
 * into actual_reduction[env].
 */
__global__ void ResidualKernel(int num_envs, const float *poses, const float *measurements,
                               const int *active, System out, float *cost, const float *reference,
                               float *actual_reduction) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_envs * kEdges) return;
  const int env = t / kEdges, e = t % kEdges;
  if (!active[env]) return;
  const float *x = poses + env * kPoses * 9;
  float *r = out.residuals + t * 3;
  factor::SE2BetweenLinearize(x + 9 * Left(e), x + 9 * Right(e), measurements + 9 * t, r,
                              out.jacobians + t * 18);
  atomicAdd(cost + env, 0.5f * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]));
  if (reference != nullptr) {
    float reduction = 0.f;
    for (int i = 0; i < 3; ++i) {
      reduction += (reference[t * 3 + i] - r[i]) * (reference[t * 3 + i] + r[i]);
    }
    atomicAdd(actual_reduction + env, 0.5f * reduction);
  }
}

// ---- cuNLSDx: normal equations, damping, the step's terms, x ⊞ δ, the decision.

/** A warp per edge: H += JᵀJ and g += Jᵀr of its environment (H, g zeroed first). */
__global__ void AssembleKernel(int num_envs, const int *active, System sys) {
  __shared__ float stage[kThreads / 32][normal::WarpStageFloats(3, 6)];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int t = blockIdx.x * (kThreads / 32) + warp;
  if (t >= num_envs * kEdges) return;
  const int env = t / kEdges, e = t % kEdges;
  if (!active[env]) return;
  const int state_offsets[2] = {Column(Left(e)), Column(Right(e))};
  const int state_tangent_sizes[2] = {3, 3};
  normal::AccumulateItemWarp(sys.jacobians + t * 18, sys.residuals + t * 3, 3, 2,
                             state_tangent_sizes, stage[warp], lane,
                             normal::DenseStorage{state_offsets, sys.hessian + env * kN * kN, kN,
                                                  sys.gradient + env * kN});
}

/** Thread per environment: |g|². */
__global__ void GradientNormKernel(int num_envs, const int *active, System sys) {
  const int env = blockIdx.x * blockDim.x + threadIdx.x;
  if (env >= num_envs || !active[env]) return;
  float sum = 0.f;
  for (int i = 0; i < kN; ++i) sum += sys.gradient[env * kN + i] * sys.gradient[env * kN + i];
  sys.gradient_norm_squared[env] = sum;
}

/**
 * Solves (H + λ D) δ = -g in shared memory (A: H + λ D, column-major, any symmetric
 * storage; b: -g, overwritten by δ). Returns false if A is not positive definite.
 */
__device__ bool SolveSpd(float *A, float *b) {
#ifdef CUNLSDX_EXAMPLE_CUSOLVERDX
#ifdef __CUDA_ARCH__  // the device pass: the solver is specialized for the target GPU
  using namespace cusolverdx;
  using Posv = decltype(Size<kN, kN, 1>() + Precision<float>() + Type<type::real>() +
                        Function<function::posv>() + FillMode<fill_mode::lower>() +
                        Arrangement<arrangement::col_major>() + SM<__CUDA_ARCH__>() + Block() +
                        BlockDim<kSolveThreads>());
  __shared__ int info;
  Posv().execute(A, kN, b, kN, &info);
  __syncthreads();
  return info == 0;
#else
  return false;
#endif
#else
  // Right-looking Cholesky of the lower triangle, then two triangular solves.
  __shared__ int failed;
  if (threadIdx.x == 0) failed = 0;
  for (int k = 0; k < kN; ++k) {
    if (threadIdx.x == 0) {
      if (!(A[k * kN + k] > 0.f)) failed = 1;
      A[k * kN + k] = sqrtf(A[k * kN + k]);
    }
    __syncthreads();
    for (int i = k + 1 + threadIdx.x; i < kN; i += blockDim.x) A[k * kN + i] /= A[k * kN + k];
    __syncthreads();
    for (int idx = threadIdx.x; idx < kN * kN; idx += blockDim.x) {
      const int j = idx / kN, i = idx % kN;  // column j, row i
      if (j > k && i >= j) A[j * kN + i] -= A[k * kN + i] * A[k * kN + j];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < kN; ++i) {  // L y = b
      float s = b[i];
      for (int j = 0; j < i; ++j) s -= A[j * kN + i] * b[j];
      b[i] = s / A[i * kN + i];
    }
    for (int i = kN - 1; i >= 0; --i) {  // Lᵀ δ = y
      float s = b[i];
      for (int j = i + 1; j < kN; ++j) s -= A[i * kN + j] * b[j];
      b[i] = s / A[i * kN + i];
    }
  }
  __syncthreads();
  return failed == 0;
#endif
}

/**
 * A block per environment: damp (step::DiagonalDamping), solve, and the step's terms δᵀHδ, δᵀDδ
 * (normal::StepCurvatureRow, undamped H) and |δ|². A failed solve gives a NaN step, which
 * step control rejects.
 */
__global__ void __launch_bounds__(kSolveThreads)
    SolveKernel(float min_diagonal, System sys, Steps s) {
  __shared__ float A[kN * kN], b[kN];
  __shared__ float curvature, diagonal_curvature, norm_squared;
  const int env = blockIdx.x;
  if (!s.active[env]) return;
  const float *H = sys.hessian + env * kN * kN;
  const float damping_factor = s.damping_factor[env];
  for (int idx = threadIdx.x; idx < kN * kN; idx += blockDim.x) {
    const int i = idx / kN, j = idx % kN;
    A[idx] =
        H[idx] + (i == j ? step::DiagonalDampingTerm(H[idx], damping_factor, min_diagonal) : 0.f);
  }
  for (int i = threadIdx.x; i < kN; i += blockDim.x) b[i] = -sys.gradient[env * kN + i];
  if (threadIdx.x == 0) curvature = diagonal_curvature = norm_squared = 0.f;
  __syncthreads();
  const bool ok = SolveSpd(A, b);
  for (int i = threadIdx.x; i < kN; i += blockDim.x) {
    const float d = ok ? b[i] : NAN;
    s.delta[env * kN + i] = d;
    const normal::StepCurvature row = normal::StepCurvatureRow(H + i * kN, kN, b, i);
    atomicAdd(&curvature, row.curvature);
    atomicAdd(&diagonal_curvature, row.diagonal_curvature);
    atomicAdd(&norm_squared, d * d);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    s.step_curvature[env] = curvature;
    s.step_diagonal_curvature[env] = diagonal_curvature;
    s.step_norm_squared[env] = norm_squared;
  }
}

/** Thread (env, pose): trial = x ⊞ δ (pose 0 copied). */
__global__ void PlusKernel(int num_envs, const float *x, const Steps s, float *trial) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_envs * kPoses) return;
  const int env = t / kPoses, p = t % kPoses;
  if (!s.active[env]) return;
  if (p == 0) {
    for (int i = 0; i < 9; ++i) trial[t * 9 + i] = x[t * 9 + i];
  } else {
    manifold::SE2Plus(x + t * 9, s.delta + env * kN + Column(p), trial + t * 9);
  }
}

/** Thread per environment: step::Begin, with the initial damping factor. */
__global__ void BeginKernel(int num_envs, float cost_tolerance, float initial_damping_factor,
                            Steps s) {
  const int env = blockIdx.x * blockDim.x + threadIdx.x;
  if (env >= num_envs) return;
  Store(step::Begin(s.cost[env], cost_tolerance, false), s, env);
  s.damping_factor[env] = initial_damping_factor;
}

/** Thread per environment: step::Decide; counts the environments still active. */
__global__ void DecideKernel(int num_envs, step::DampingRule rule, step::StepTolerances tolerances,
                             step::Policy policy, const System current, const System trial,
                             Steps s) {
  const int env = blockIdx.x * blockDim.x + threadIdx.x;
  if (env >= num_envs) return;
  step::State st = Load(s, env);
  step::StepMeasurements m;
  m.new_cost = s.new_cost[env];
  m.actual_reduction = s.actual_reduction[env];
  m.step_norm_squared = s.step_norm_squared[env];
  m.step_diagonal_curvature = s.step_diagonal_curvature[env];
  m.step_curvature = s.step_curvature[env];
  m.gradient_norm_squared = current.gradient_norm_squared[env];
  m.new_gradient_norm_squared = trial.gradient_norm_squared[env];
  s.take_step[env] = step::Decide(step::kLevenbergMarquardt, rule, tolerances, policy, m,
                                  s.damping_factor[env], st);
  Store(st, s, env);
  if (st.active) atomicAdd(s.num_active, 1);
}

/** Thread per environment: step::Finish. */
__global__ void FinishKernel(int num_envs, Steps s) {
  const int env = blockIdx.x * blockDim.x + threadIdx.x;
  if (env >= num_envs) return;
  step::State st = Load(s, env);
  step::Finish(st);
  Store(st, s, env);
}

// ---- The engine's bookkeeping.

/** to[env][k] = from[env][k] where the environment's step was taken. */
__global__ void AcceptKernel(int num_envs, int per_env, const int *take_step, const float *from,
                             float *to) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < num_envs * per_env && take_step[t / per_env]) to[t] = from[t];
}

unsigned Blocks(int n, int threads = kThreads) { return (n + threads - 1) / threads; }

float *Floats(size_t n) {
  float *p;
  CHECK_CUDA(cudaMalloc(&p, n * sizeof(float)));
  return p;
}

int *Ints(size_t n) {
  int *p;
  CHECK_CUDA(cudaMalloc(&p, n * sizeof(int)));
  return p;
}

System MakeSystem(int num_envs) {
  return {Floats(num_envs * kEdges * 3), Floats(num_envs * kEdges * 18), Floats(num_envs * kN * kN),
          Floats(num_envs * kN), Floats(num_envs)};
}

/** Residuals, Jacobians and the normal equations at `poses` into `sys`. */
void Linearize(int num_envs, const float *poses, const float *measurements, const Steps &s,
               const System &sys, float *cost, const float *reference, float *actual_reduction) {
  CHECK_CUDA(cudaMemsetAsync(sys.hessian, 0, num_envs * kN * kN * sizeof(float)));
  CHECK_CUDA(cudaMemsetAsync(sys.gradient, 0, num_envs * kN * sizeof(float)));
  CHECK_CUDA(cudaMemsetAsync(cost, 0, num_envs * sizeof(float)));
  if (actual_reduction != nullptr) {
    CHECK_CUDA(cudaMemsetAsync(actual_reduction, 0, num_envs * sizeof(float)));
  }
  ResidualKernel<<<Blocks(num_envs * kEdges), kThreads>>>(num_envs, poses, measurements, s.active,
                                                          sys, cost, reference, actual_reduction);
  AssembleKernel<<<Blocks(num_envs * kEdges, kThreads / 32), kThreads>>>(num_envs, s.active, sys);
  GradientNormKernel<<<Blocks(num_envs), kThreads>>>(num_envs, s.active, sys);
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

  float *d_poses = Floats(poses.size()), *d_trial = Floats(poses.size());
  float *d_measurements = Floats(measurements.size()), *d_initial = Floats(num_envs);
  CHECK_CUDA(
      cudaMemcpy(d_poses, poses.data(), poses.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_measurements, measurements.data(), measurements.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  const System current = MakeSystem(num_envs), trial = MakeSystem(num_envs);
  Steps s;
  s.cost = Floats(num_envs);
  s.damping_factor = Floats(num_envs);
  for (int **p : {&s.active, &s.consecutive_rejections, &s.outcome, &s.termination, &s.iterations,
                  &s.take_step}) {
    *p = Ints(num_envs);
  }
  s.num_active = Ints(1);
  s.delta = Floats(num_envs * kN);
  for (float **p : {&s.new_cost, &s.actual_reduction, &s.step_norm_squared,
                    &s.step_diagonal_curvature, &s.step_curvature}) {
    *p = Floats(num_envs);
  }

  const step::DampingRule rule{1e-4f, 1e-10f, 1e10f, 2.f, 1.f / 3.f, 0.25f, 1e-6f};
  const step::StepTolerances tolerances{1e-12f, 1e-10f, 1e-8f, 1e-3f};
  const step::Policy policy{10, 0, false};

  const auto start = std::chrono::steady_clock::now();
  // The first linearization runs for every environment (active = 1 until Begin decides).
  std::vector<int> ones(num_envs, 1);
  CHECK_CUDA(cudaMemcpy(s.active, ones.data(), num_envs * sizeof(int), cudaMemcpyHostToDevice));
  Linearize(num_envs, d_poses, d_measurements, s, current, s.cost, nullptr, nullptr);
  CHECK_CUDA(
      cudaMemcpyAsync(d_initial, s.cost, num_envs * sizeof(float), cudaMemcpyDeviceToDevice));
  BeginKernel<<<Blocks(num_envs), kThreads>>>(num_envs, tolerances.cost_tolerance,
                                              rule.initial_damping_factor, s);
  int it = 0;
  for (; it < kMaxIterations; ++it) {
    SolveKernel<<<num_envs, kSolveThreads>>>(rule.min_diagonal, current, s);
    PlusKernel<<<Blocks(num_envs * kPoses), kThreads>>>(num_envs, d_poses, s, d_trial);
    Linearize(num_envs, d_trial, d_measurements, s, trial, s.new_cost, current.residuals,
              s.actual_reduction);
    CHECK_CUDA(cudaMemsetAsync(s.num_active, 0, sizeof(int)));
    DecideKernel<<<Blocks(num_envs), kThreads>>>(num_envs, rule, tolerances, policy, current, trial,
                                                 s);
    // An accepted step: the trial states and their linearization become the current ones.
    const std::pair<const float *, float *> copies[] = {
        {d_trial, d_poses},
        {trial.residuals, current.residuals},
        {trial.jacobians, current.jacobians},
        {trial.hessian, current.hessian},
        {trial.gradient, current.gradient},
        {trial.gradient_norm_squared, current.gradient_norm_squared}};
    const int sizes[] = {kPoses * 9, kEdges * 3, kEdges * 18, kN * kN, kN, 1};
    for (int k = 0; k < 6; ++k) {
      AcceptKernel<<<Blocks(num_envs * sizes[k]), kThreads>>>(num_envs, sizes[k], s.take_step,
                                                              copies[k].first, copies[k].second);
    }
    int num_active = 0;  // the engine's stopping rule: once no environment is active
    CHECK_CUDA(cudaMemcpy(&num_active, s.num_active, sizeof(int), cudaMemcpyDeviceToHost));
    if (num_active == 0) {
      ++it;
      break;
    }
  }
  FinishKernel<<<Blocks(num_envs), kThreads>>>(num_envs, s);
  CHECK_CUDA(cudaDeviceSynchronize());
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

  std::vector<float> initial(num_envs), final_cost(num_envs);
  std::vector<int> iterations(num_envs), termination(num_envs);
  CHECK_CUDA(
      cudaMemcpy(initial.data(), d_initial, num_envs * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(
      cudaMemcpy(final_cost.data(), s.cost, num_envs * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(
      cudaMemcpy(iterations.data(), s.iterations, num_envs * sizeof(int), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(termination.data(), s.termination, num_envs * sizeof(int),
                        cudaMemcpyDeviceToHost));
  double mean_initial = 0, mean_final = 0, mean_iterations = 0, worst_final = 0;
  int converged = 0;
  for (int env = 0; env < num_envs; ++env) {
    mean_initial += initial[env] / num_envs;
    mean_final += final_cost[env] / num_envs;
    mean_iterations += double(iterations[env]) / num_envs;
    worst_final = std::fmax(worst_final, final_cost[env]);
    converged += step::IsConverged(termination[env]);
  }
#ifdef CUNLSDX_EXAMPLE_CUSOLVERDX
  const char *solver = "cuSolverDx posv";
#else
  const char *solver = "built-in Cholesky";
#endif
  std::printf(
      "%d pose graphs (%d poses, %d unknowns each), %s: %.2f ms, %d loop iterations, "
      "%.1f steps per graph on average, %d converged\n",
      num_envs, kPoses, kN, solver, ms, it, mean_iterations, converged);
  std::printf("cost: %.6g initial -> %.6g final (mean), %.6g final (worst)\n", mean_initial,
              mean_final, worst_final);

  // The noise floor: residual noise σ ≈ 0.01 over 3 kEdges components gives a cost near
  // ½ · 24 · 1e-4 ≈ 1e-3; far above it means the solve failed.
  const bool ok = worst_final < 1e-2 && mean_final < 0.01 * mean_initial && converged == num_envs;
  std::printf("[%s] batched_pose_graph_lm\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
