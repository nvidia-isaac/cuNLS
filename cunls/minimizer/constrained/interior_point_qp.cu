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

#include "cunls/common/helper.h"
#include "cunls/minimizer/constrained/interior_point_qp.h"
#include "cunls/minimizer/linear_system/linear_system.h"

namespace cunls {
namespace internal {
namespace {

constexpr int kThreads = 256;

unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

// The pair flags of RowPairs.
constexpr int kHasMinus = RowPairs::kHasMinus;
constexpr int kElastic = RowPairs::kElastic;
constexpr int kPlusPresent = RowPairs::kPlusPresent;
constexpr int kMinusPresent = RowPairs::kMinusPresent;
constexpr int kEquality = RowPairs::kEquality;

constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ int ProblemOf(const int *map, size_t i) {
  return map != nullptr ? map[i] : 0;
}

/** Atomic max of a non-negative float (IEEE order equals int order for v >= 0). */
__device__ __forceinline__ void AtomicMaxNonNegative(float *address, float v) {
  atomicMax(reinterpret_cast<int *>(address), __float_as_int(fmaxf(v, 0.f)));
}

/** Atomic min of a non-negative float. */
__device__ __forceinline__ void AtomicMinNonNegative(float *address, float v) {
  atomicMin(reinterpret_cast<int *>(address), __float_as_int(fmaxf(v, 0.f)));
}

/**
 * Per-subproblem accumulation, called by every lane of a full warp: lane i
 * adds v into array[p] with `op` (p < 0: nothing). A subproblem's rows are
 * contiguous, so a warp usually holds one subproblem: it reduces with shuffles
 * and issues one atomic instead of 32 on the same address. Mixed warps fall
 * back to one atomic per lane.
 */
template <typename Op, typename Atomic>
__device__ __forceinline__ void WarpAccumulate(float *array, int p, float v, float identity, Op op,
                                               Atomic atomic) {
  const unsigned valid = __ballot_sync(kFullMask, p >= 0);
  if (valid == 0) {
    return;
  }
  const int leader = __ffs(valid) - 1;
  const int target = __shfl_sync(kFullMask, p, leader);
  if (__all_sync(kFullMask, p < 0 || p == target)) {
    float r = p >= 0 ? v : identity;
    for (int o = 16; o > 0; o >>= 1) {
      r = op(r, __shfl_xor_sync(kFullMask, r, o));
    }
    if ((threadIdx.x & 31) == leader) {
      atomic(array + target, r);
    }
  } else if (p >= 0) {
    atomic(array + p, v);
  }
}

__device__ __forceinline__ void WarpAdd(float *array, int p, float v) {
  WarpAccumulate(
      array, p, v, 0.f, [](float a, float b) { return a + b; },
      [](float *address, float x) {
        if (x != 0.f) {
          atomicAdd(address, x);
        }
      });
}

__device__ __forceinline__ void WarpMaxNonNegative(float *array, int p, float v) {
  WarpAccumulate(
      array, p, v, 0.f, [](float a, float b) { return fmaxf(a, b); },
      [](float *address, float x) {
        if (x > 0.f) {
          AtomicMaxNonNegative(address, x);
        }
      });
}

/** Minimum of values in [0, 1] (1: no limit). */
__device__ __forceinline__ void WarpMinStep(float *array, int p, float v) {
  WarpAccumulate(
      array, p, v, 1.f, [](float a, float b) { return fminf(a, b); },
      [](float *address, float x) {
        if (x < 1.f) {
          AtomicMinNonNegative(address, x);
        }
      });
}

/** Largest step a in [0, 1] keeping x + a dx >= 0. */
__device__ __forceinline__ float StepToBoundary(float x, float dx) {
  return dx < 0.f ? fminf(1.f, -x / dx) : 1.f;
}

__global__ void fill_kernel(float *x, size_t n, float value) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) {
    x[i] = value;
  }
}

void Fill(cudaStream_t stream, float *x, size_t n, float value) {
  if (n == 0) {
    return;
  }
  fill_kernel<<<Blocks(n), kThreads, 0, stream>>>(x, n, value);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

void Zero(cudaStream_t stream, float *x, size_t n) {
  if (n > 0) {
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(x, 0, n * sizeof(float), stream));
  }
}

// The values of QpOutcome, for the kernels.
constexpr int kRunning = static_cast<int>(QpOutcome::kRunning);
constexpr int kConverged = static_cast<int>(QpOutcome::kConverged);
constexpr int kStopped = static_cast<int>(QpOutcome::kStopped);
constexpr int kFailed = static_cast<int>(QpOutcome::kFailed);

// ---------------------------------------------------------------------------
// Start: the row variables of the active subproblems
// ---------------------------------------------------------------------------

/** row_count[p] += complementarity products of each present row (elastic rows count twice). */
__global__ void row_count_kernel(size_t num_pairs, const int *flags, const int *pair_problem,
                                 float *row_count) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  int p = -1, n = 0;
  if (i < num_pairs) {
    const int f = flags[i];
    const int per_row = (f & kElastic) ? 2 : 1;  // an equality: t⁺w⁺ and t⁻w⁻
    n = ((f & kPlusPresent) ? per_row : 0) + ((f & kMinusPresent) ? per_row : 0);
    p = pair_problem[i];
  }
  WarpAdd(row_count, p, static_cast<float>(n));
}

/**
 * Cold start of row i (pair i / 2): centred rows, elastic rows dual feasible
 * (z + w = M).
 */
__device__ void ColdStartRow(size_t i, int f, float M, const float *b_plus, const float *b_minus,
                             float *s, float *z, float *t, float *w) {
  const size_t pair = i / 2;
  const bool minus = i & 1;
  const float mu0 = 1e-2f;
  if (f & kEquality) {
    // λ = 0, w± = M, and t⁺ - t⁻ = -b at δ = 0 (row 2p: t⁺, row 2p + 1: t⁻).
    const float b = b_plus[pair];
    const bool present = f & kPlusPresent;
    s[i] = 0.f;
    z[i] = 0.f;
    w[i] = M;
    t[i] = present ? (minus ? fmaxf(b, 0.f) : fmaxf(-b, 0.f)) + mu0 : 0.f;
    return;
  }
  const bool present = minus ? (f & kMinusPresent) : (f & kPlusPresent);
  if (!present) {
    s[i] = 1.f, z[i] = 0.f, t[i] = 0.f, w[i] = 1.f;
    return;
  }
  const float b = minus ? b_minus[pair] : b_plus[pair];
  if (f & kElastic) {
    const float violation = fmaxf(-b, 0.f);
    z[i] = fminf(mu0 / (fmaxf(b, 0.f) + 1e-2f), 0.5f * M);
    w[i] = M - z[i];
    t[i] = violation + mu0 / w[i];
    s[i] = fmaxf(b + t[i], 1e-2f);
  } else {
    s[i] = fmaxf(b, 1e-2f);
    z[i] = mu0 / s[i];
    t[i] = 0.f;
    w[i] = 1.f;
  }
}

/**
 * Warm start of row i (pair i / 2) from the previous QP's rows: the
 * multipliers kept (shifted into the interior), the slacks recomputed for the
 * new right-hand sides at δ = 0.
 */
__device__ void WarmStartRow(size_t i, int f, float M, const float *b_plus, const float *b_minus,
                             float *s, float *z, float *t, float *w) {
  const size_t pair = i / 2;
  const bool minus = i & 1;
  const float floor = 1e-4f;
  if (f & kEquality) {
    // Both rows share the multiplier z[2 pair]: the plus row's thread reads it and
    // initializes both rows (no other thread touches it).
    if (minus) {
      return;
    }
    const bool present = f & kPlusPresent;
    const float b = b_plus[pair];
    const float old = isfinite(z[i]) ? z[i] : 0.f;
    const float lambda = fminf(fmaxf(old, -0.9f * M), 0.9f * M);
    z[i] = present ? lambda : 0.f;
    s[i] = s[i + 1] = 0.f;
    w[i] = M - lambda;
    w[i + 1] = M + lambda;
    t[i] = present ? fmaxf(-b, 0.f) + floor : 0.f;
    t[i + 1] = present ? fmaxf(b, 0.f) + floor : 0.f;
    return;
  }
  const bool present = minus ? (f & kMinusPresent) : (f & kPlusPresent);
  if (!present) {
    s[i] = 1.f, z[i] = 0.f, t[i] = 0.f, w[i] = 1.f;
    return;
  }
  const float b = minus ? b_minus[pair] : b_plus[pair];
  const float zi = isfinite(z[i]) ? z[i] : 0.f;
  if (f & kElastic) {
    // 0 < z < M with a margin relative to M (a small elastic penalty may be below the floor).
    const float margin = fminf(floor, 0.1f * M);
    z[i] = fminf(fmaxf(zi, margin), M - margin);
    w[i] = M - z[i];
    t[i] = fmaxf(-b, 0.f) + floor;
    s[i] = fmaxf(b + t[i], floor);
  } else {
    z[i] = fmaxf(zi, floor);
    s[i] = fmaxf(b, floor);
    t[i] = 0.f;
    w[i] = 1.f;
  }
}

/**
 * Start of the running subproblems: a warm start (with `warm_start`) of those
 * whose rows hold a QP (started[p]), a cold start of the others; the
 * subproblems that are not running keep their rows (multipliers, active set).
 * Decided on the device, so a replayed CUDA graph warm-starts too.
 */
__global__ void qp_start_kernel(size_t num_pairs, const int *flags, const int *pair_problem,
                                const int *active, const int *started, bool warm_start,
                                const float *b_plus, const float *b_minus, const float *penalty,
                                float *s, float *z, float *t, float *w) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= 2 * num_pairs) {
    return;
  }
  const int p = pair_problem[i / 2];
  if (active[p] == 0) {
    return;
  }
  const int f = flags[i / 2];
  if (warm_start && started[p] != 0) {
    WarmStartRow(i, f, penalty[p], b_plus, b_minus, s, z, t, w);
  } else {
    ColdStartRow(i, f, penalty[p], b_plus, b_minus, s, z, t, w);
  }
}

/** started[p] = 1 for the running subproblems (after qp_start_kernel: their rows hold a QP). */
__global__ void mark_started_kernel(size_t num_problems, const int *active, int *started) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems && active[p] != 0) {
    started[p] = 1;
  }
}

// ---------------------------------------------------------------------------
// Residuals, weights and the average complementarity
// ---------------------------------------------------------------------------

/**
 * One pair's residuals at the QP iterate, Q = s/z + t/w, the pair weight
 * W = Σ 1/Q; returns its complementarity sum.
 */
__device__ float QpResidualPair(size_t pair, const int *flags, const float *b_plus,
                                const float *b_minus, const float *y, float M, const float *s,
                                const float *z, const float *t, const float *w, float *rp,
                                float *rt, float *q, float *weight) {
  const int f = flags[pair];
  const bool elastic = f & kElastic;
  if (f & kEquality) {
    const size_t i = 2 * pair;
    if (!(f & kPlusPresent)) {
      rp[i] = rp[i + 1] = rt[i] = rt[i + 1] = 0.f;
      q[i] = q[i + 1] = 1.f;
      weight[pair] = 0.f;
      return 0.f;
    }
    const float lambda = z[i];
    rp[i] = y[pair] - b_plus[pair] - t[i] + t[i + 1];
    rp[i + 1] = 0.f;
    rt[i] = M - lambda - w[i];
    rt[i + 1] = M + lambda - w[i + 1];
    q[i] = fminf(fmaxf(t[i] / w[i] + t[i + 1] / w[i + 1], 1e-12f), 1e12f);
    q[i + 1] = 1.f;
    weight[pair] = 1.f / q[i];
    return t[i] * w[i] + t[i + 1] * w[i + 1];
  }
  float W = 0.f, mu = 0.f;
  for (int side = 0; side < 2; ++side) {
    const size_t i = 2 * pair + side;
    const bool present = side ? (f & kMinusPresent) : (f & kPlusPresent);
    if (!present) {
      rp[i] = 0.f, rt[i] = 0.f, q[i] = 1.f;
      continue;
    }
    const float sigma = side ? -1.f : 1.f;
    const float b = side ? b_minus[pair] : b_plus[pair];
    rp[i] = sigma * y[pair] + s[i] - b - (elastic ? t[i] : 0.f);
    rt[i] = elastic ? M - z[i] - w[i] : 0.f;
    const float qi = s[i] / z[i] + (elastic ? t[i] / w[i] : 0.f);
    q[i] = fminf(fmaxf(qi, 1e-12f), 1e12f);
    W += 1.f / q[i];
    mu += s[i] * z[i] + (elastic ? t[i] * w[i] : 0.f);
  }
  weight[pair] = W;
  return mu;
}

__global__ void qp_residual_kernel(size_t num_pairs, const int *flags, const int *pair_problem,
                                   const float *b_plus, const float *b_minus, const float *y,
                                   const float *penalty, const float *s, const float *z,
                                   const float *t, const float *w, float *rp, float *rt, float *q,
                                   float *weight, float *mu_sum) {
  const size_t pair = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  float mu = 0.f;
  int p = -1;
  if (pair < num_pairs) {
    p = pair_problem[pair];
    mu = QpResidualPair(pair, flags, b_plus, b_minus, y, penalty[p], s, z, t, w, rp, rt, q, weight);
  }
  WarpAdd(mu_sum, p, mu);
}

/**
 * Per subproblem: μ = sum / rows; the QP is done once μ <= tolerance (not
 * before the first direction) or when the subproblem is not running.
 */
__global__ void qp_mu_kernel(size_t num_problems, const float *row_count, const int *active,
                             float tolerance, bool first, float *mu, int *outcome, float *alpha,
                             float *num_running) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems) {
    return;
  }
  mu[p] = row_count[p] > 0.f ? mu[p] / row_count[p] : 0.f;
  if (active[p] == 0) {
    outcome[p] = kConverged;
  }
  if (!first && outcome[p] == kRunning && !(mu[p] > tolerance)) {
    outcome[p] = kConverged;
  }
  alpha[p] = 1.f;
  if (outcome[p] == kRunning) {
    atomicAdd(num_running, 1.f);
  }
}

// ---------------------------------------------------------------------------
// The normal equations and the direction's base right-hand side
// ---------------------------------------------------------------------------

/** damping[col] = ε + λ of the column's subproblem (the bound rows' weights are added after). */
__global__ void damping_kernel(size_t n, const int *row_problem, const float *lambda,
                               float regularization, float *damping) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) {
    damping[i] = regularization + lambda[ProblemOf(row_problem, i)];
  }
}

/** rhs = -g - H d - (ε + λ) d (H d in `hd`): the direction's right-hand side before Aᵀu. */
__global__ void qp_base_rhs_kernel(size_t n, const int *row_problem, const float *lambda,
                                   float regularization, const float *neg_gradient, const float *hd,
                                   const float *d, float *rhs) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float damping = regularization + lambda[ProblemOf(row_problem, i)];
  rhs[i] = neg_gradient[i] - hd[i] - damping * d[i];
}

// ---------------------------------------------------------------------------
// Directions: predictor, centring, corrector, row steps
// ---------------------------------------------------------------------------

/** Predictor right-hand sides: -s z, -t w. */
__global__ void qp_predictor_kernel(size_t num_pairs, const int *flags, const float *s,
                                    const float *z, const float *t, const float *w, float *rsz,
                                    float *rtw) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= 2 * num_pairs) {
    return;
  }
  rsz[i] = -s[i] * z[i];
  rtw[i] = (flags[i / 2] & kElastic) ? -t[i] * w[i] : 0.f;
}

/**
 * Row terms of a direction: rhl (the linearized primal right-hand side after
 * eliminating s, t, w) and the pair term u = Σ σ (rhl / Q - z) that enters the
 * normal equations' right-hand side -r_d + Aᵀ(rhl / Q) as Aᵀu.
 */
__global__ void qp_terms_kernel(size_t num_pairs, const int *flags, const float *s, const float *z,
                                const float *t, const float *w, const float *rp, const float *rt,
                                const float *rsz, const float *rtw, const float *q, float *rhl,
                                float *u) {
  const size_t pair = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (pair >= num_pairs) {
    return;
  }
  const int f = flags[pair];
  const bool elastic = f & kElastic;
  if (f & kEquality) {
    const size_t i = 2 * pair;
    if (!(f & kPlusPresent)) {
      rhl[i] = rhl[i + 1] = 0.f;
      u[pair] = 0.f;
      return;
    }
    // Δy - Q Δλ = rhl, with Q = t⁺/w⁺ + t⁻/w⁻.
    const float r =
        -rp[i] + (rtw[i] - t[i] * rt[i]) / w[i] - (rtw[i + 1] - t[i + 1] * rt[i + 1]) / w[i + 1];
    rhl[i] = r;
    rhl[i + 1] = 0.f;
    u[pair] = r / q[i] - z[i];
    return;
  }
  float acc = 0.f;
  for (int side = 0; side < 2; ++side) {
    const size_t i = 2 * pair + side;
    const bool present = side ? (f & kMinusPresent) : (f & kPlusPresent);
    if (!present) {
      rhl[i] = 0.f;
      continue;
    }
    const float sigma = side ? -1.f : 1.f;
    float r = -rp[i] - rsz[i] / z[i];
    if (elastic) {
      r += (rtw[i] - t[i] * rt[i]) / w[i];
    }
    rhl[i] = r;
    acc += sigma * (r / q[i] - z[i]);
  }
  u[pair] = acc;
}

/**
 * Running -> Stopped, the only transition within a kernel (Converged and Failed are written by
 * others). The plain read skips the atomic for finished QPs, whose non-finite directions (row
 * weights overflowing near convergence) would otherwise serialize every entry of their rows.
 */
__device__ void StopRunning(int *outcome) {
  if (*outcome == kRunning) {
    atomicCAS(outcome, kRunning, kStopped);
  }
}

/** Non-finite entries of the solved direction stop their subproblem's QP (zeroed). */
__global__ void qp_check_direction_kernel(size_t n, const int *row_problem, float *direction,
                                          int *outcome) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n || isfinite(direction[i])) {
    return;
  }
  // A QP still running failed; a finished one keeps its step (its later directions are not used).
  StopRunning(outcome + ProblemOf(row_problem, i));
  direction[i] = 0.f;
}

/** One pair's row steps; returns its step to the boundary (1: no limit), marks a failure. */
__device__ float QpRowStepsPair(size_t pair, const int *flags, const int *pair_problem,
                                const float *dy, const float *s, const float *z, const float *t,
                                const float *w, const float *rt, const float *rsz, const float *rtw,
                                const float *rhl, const float *q, float *ds, float *dz, float *dt,
                                float *dw, int *outcome) {
  const int f = flags[pair];
  const bool elastic = f & kElastic;
  float a = 1.f;
  bool bad = false;
  if (f & kEquality) {
    const size_t i = 2 * pair;
    if (!(f & kPlusPresent)) {
      ds[i] = dz[i] = dt[i] = dw[i] = ds[i + 1] = dz[i + 1] = dt[i + 1] = dw[i + 1] = 0.f;
      return 1.f;
    }
    const float dl = (dy[pair] - rhl[i]) / q[i];  // the free multiplier's step
    dz[i] = dl;
    dz[i + 1] = 0.f;
    ds[i] = ds[i + 1] = 0.f;
    dw[i] = rt[i] - dl;
    dt[i] = (rtw[i] - t[i] * dw[i]) / w[i];
    dw[i + 1] = rt[i + 1] + dl;
    dt[i + 1] = (rtw[i + 1] - t[i + 1] * dw[i + 1]) / w[i + 1];
    for (int side = 0; side < 2; ++side) {
      a = fminf(a, fminf(StepToBoundary(t[i + side], dt[i + side]),
                         StepToBoundary(w[i + side], dw[i + side])));
      bad = bad || !isfinite(dt[i + side]) || !isfinite(dw[i + side]);
    }
    bad = bad || !isfinite(dl);
  } else {
    for (int side = 0; side < 2; ++side) {
      const size_t i = 2 * pair + side;
      const bool present = side ? (f & kMinusPresent) : (f & kPlusPresent);
      if (!present) {
        ds[i] = dz[i] = dt[i] = dw[i] = 0.f;
        continue;
      }
      const float sigma = side ? -1.f : 1.f;
      dz[i] = (sigma * dy[pair] - rhl[i]) / q[i];
      ds[i] = (rsz[i] - s[i] * dz[i]) / z[i];
      if (elastic) {
        dw[i] = rt[i] - dz[i];
        dt[i] = (rtw[i] - t[i] * dw[i]) / w[i];
      } else {
        dw[i] = dt[i] = 0.f;
      }
      a = fminf(a, fminf(StepToBoundary(s[i], ds[i]), StepToBoundary(z[i], dz[i])));
      if (elastic) {
        a = fminf(a, fminf(StepToBoundary(t[i], dt[i]), StepToBoundary(w[i], dw[i])));
      }
      bad = bad || !isfinite(ds[i]) || !isfinite(dz[i]) || !isfinite(dt[i]) || !isfinite(dw[i]);
    }
  }
  if (bad) {
    StopRunning(outcome + pair_problem[pair]);  // a finished QP keeps its step
    return 1.f;
  }
  return a;
}

/** Row steps from the solved direction and each subproblem's step to the boundary. */
__global__ void qp_row_steps_kernel(size_t num_pairs, const int *flags, const int *pair_problem,
                                    const float *dy, const float *s, const float *z, const float *t,
                                    const float *w, const float *rt, const float *rsz,
                                    const float *rtw, const float *rhl, const float *q, float *ds,
                                    float *dz, float *dt, float *dw, float *alpha, int *outcome) {
  const size_t pair = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  float a = 1.f;
  int p = -1;
  if (pair < num_pairs) {
    a = QpRowStepsPair(pair, flags, pair_problem, dy, s, z, t, w, rt, rsz, rtw, rhl, q, ds, dz, dt,
                       dw, outcome);
    p = pair_problem[pair];
  }
  WarpMinStep(alpha, p, a);
}

/** Complementarity after the affine (predictor) step, per subproblem. */
__global__ void qp_affine_mu_kernel(size_t num_pairs, const int *flags, const int *pair_problem,
                                    const float *alpha, const float *s, const float *z,
                                    const float *t, const float *w, const float *ds,
                                    const float *dz, const float *dt, const float *dw,
                                    float *mu_aff) {
  const size_t pair = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  float acc = 0.f;
  int p = -1;
  if (pair < num_pairs) {
    const int f = flags[pair];
    p = pair_problem[pair];
    const float a = alpha[p];
    for (int side = 0; side < 2; ++side) {
      const size_t i = 2 * pair + side;
      if (f & kEquality) {
        if (f & kPlusPresent) {
          acc += (t[i] + a * dt[i]) * (w[i] + a * dw[i]);
        }
        continue;
      }
      const bool present = side ? (f & kMinusPresent) : (f & kPlusPresent);
      if (!present) {
        continue;
      }
      acc += (s[i] + a * ds[i]) * (z[i] + a * dz[i]);
      if (f & kElastic) {
        acc += (t[i] + a * dt[i]) * (w[i] + a * dw[i]);
      }
    }
  }
  WarpAdd(mu_aff, p, acc);
}

/** Mehrotra's centring target σμ with σ = (μ_aff / μ)³, per subproblem (into mu_aff). */
__global__ void qp_sigma_kernel(size_t num_problems, const float *row_count, const float *mu,
                                float *mu_aff) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems) {
    return;
  }
  const float m = row_count[p] > 0.f ? mu_aff[p] / row_count[p] : 0.f;
  const float sigma = mu[p] > 0.f ? fminf(fmaxf(m / mu[p], 0.f), 1.f) : 0.f;
  mu_aff[p] = sigma * sigma * sigma * mu[p];
}

/** Corrector right-hand sides: σμ - s z - Δs_aff Δz_aff (and the elastic pair). */
__global__ void qp_corrector_kernel(size_t num_pairs, const int *flags, const int *pair_problem,
                                    const float *target, const float *s, const float *z,
                                    const float *t, const float *w, const float *ds,
                                    const float *dz, const float *dt, const float *dw, float *rsz,
                                    float *rtw) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= 2 * num_pairs) {
    return;
  }
  const float sm = target[pair_problem[i / 2]];
  rsz[i] = sm - s[i] * z[i] - ds[i] * dz[i];
  rtw[i] = (flags[i / 2] & kElastic) ? sm - t[i] * w[i] - dt[i] * dw[i] : 0.f;
}

// ---------------------------------------------------------------------------
// The step
// ---------------------------------------------------------------------------

/** A failure in the first interior-point iteration: the QP has no step (QpOutcome::kFailed). */
__global__ void qp_first_failure_kernel(size_t num_problems, int *outcome) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems && outcome[p] == kStopped) {
    outcome[p] = kFailed;
  }
}

/** The step length of each subproblem: 0.99 of the boundary step, 0 when done or failed. */
__global__ void qp_final_alpha_kernel(size_t num_problems, const int *outcome, float *alpha) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems) {
    alpha[p] = outcome[p] != kRunning ? 0.f : 0.99f * alpha[p];
  }
}

/** QP iterate update: d += α Δd per column. */
__global__ void qp_update_columns_kernel(size_t n, const int *row_problem, const float *alpha,
                                         const float *direction, float *d) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) {
    d[i] += alpha[ProblemOf(row_problem, i)] * direction[i];
  }
}

/** QP iterate update of the rows. */
__global__ void qp_update_rows_kernel(size_t num_pairs, const int *pair_problem, const float *alpha,
                                      const float *ds, const float *dz, const float *dt,
                                      const float *dw, float *s, float *z, float *t, float *w) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= 2 * num_pairs) {
    return;
  }
  const float a = alpha[pair_problem[i / 2]];
  if (a == 0.f) {
    return;
  }
  s[i] += a * ds[i];
  z[i] += a * dz[i];
  t[i] += a * dt[i];
  w[i] += a * dw[i];
}

// ---------------------------------------------------------------------------
// Merit weights
// ---------------------------------------------------------------------------

/** ν[p] = max(ν[p], 1.1 max |z| + 1e-3) over the elastic (constraint) rows of p. */
__global__ void merit_weight_kernel(size_t num_pairs, const int *flags, const int *pair_problem,
                                    const float *z, float *nu) {
  const size_t pair = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  float v = 0.f;
  int p = -1;
  if (pair < num_pairs && (flags[pair] & kElastic)) {
    const float zmax =
        (flags[pair] & kEquality) ? fabsf(z[2 * pair]) : fmaxf(z[2 * pair], z[2 * pair + 1]);
    if (isfinite(zmax)) {
      v = 1.1f * zmax + 1e-3f;
      p = pair_problem[pair];
    }
  }
  WarpMaxNonNegative(nu, p, v);
}

}  // namespace

void InteriorPointQp::RowVariables::Resize(size_t n) {
  for (auto *v : {&s, &z, &t, &w}) {
    v->resize(n);
  }
}

void InteriorPointQp::RowTerms::Resize(size_t n) {
  for (auto *v : {&rp, &rt, &rsz, &rtw, &rhl, &q}) {
    v->resize(n);
  }
}

void InteriorPointQp::SetUp(cudaStream_t stream, const ConstraintRows &rows, size_t num_cols,
                            size_t num_problems) {
  num_problems_ = num_problems;
  has_rows_ = false;
  const size_t pairs = rows.Pairs().count;
  for (auto *v : {&y_, &dy_, &u_, &weight_}) {
    v->resize(pairs);
  }
  row_vars_.Resize(2 * pairs);
  row_steps_.Resize(2 * pairs);
  row_terms_.Resize(2 * pairs);
  for (auto *v : {&step_, &rhs_, &base_rhs_, &product_, &direction_, &damping_}) {
    v->resize(num_cols);
  }
  for (auto *v : {&mu_, &mu_aff_, &row_count_, &alpha_}) {
    v->resize(num_problems);
  }
  outcome_.resize(num_problems);
  // No subproblem's rows hold a QP yet: the first Start() of each is cold.
  started_.resize(num_problems);
  THROW_ON_CUDA_ERROR(cudaMemsetAsync(started_.data(), 0, num_problems * sizeof(int), stream));
  d_running_.resize(1);
  h_running_.resize(1);
}

void InteriorPointQp::Start(cudaStream_t stream, const ConstraintRows &rows, const QpInputs &inputs,
                            const QpOptions &options) {
  const RowPairs pairs = rows.Pairs();
  Zero(stream, step_.data(), step_.size());
  THROW_ON_CUDA_ERROR(cudaMemsetAsync(outcome_.data(), 0, num_problems_ * sizeof(int), stream));
  Zero(stream, row_count_.data(), num_problems_);
  if (pairs.count == 0) {
    return;
  }
  RowVariables &v = row_vars_;
  qp_start_kernel<<<Blocks(2 * pairs.count), kThreads, 0, stream>>>(
      pairs.count, pairs.flags, pairs.problem, inputs.active, started_.data(), options.warm_start,
      pairs.b_plus, pairs.b_minus, inputs.elastic_penalty, v.s.data(), v.z.data(), v.t.data(),
      v.w.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  mark_started_kernel<<<Blocks(num_problems_), kThreads, 0, stream>>>(num_problems_, inputs.active,
                                                                      started_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  has_rows_ = true;
  row_count_kernel<<<Blocks(pairs.count), kThreads, 0, stream>>>(pairs.count, pairs.flags,
                                                                 pairs.problem, row_count_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

void InteriorPointQp::Factorize(cudaStream_t stream, LinearSystem &system,
                                const ConstraintRows &rows, const QpInputs &inputs,
                                const QpOptions &options) {
  const size_t n = step_.size();
  // The diagonal: ε + λ, plus the bound rows' weights (AssembleWeighted adds those).
  damping_kernel<<<Blocks(n), kThreads, 0, stream>>>(n, rows.ColumnProblem(), inputs.damping,
                                                     options.regularization, damping_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  SystemModifications modifications;
  modifications.damping = &damping_;
  modifications.row_active = inputs.row_active;
  modifications.constraint_term =
      rows.AssembleWeighted(stream, weight_.data(), system, damping_.data());
  // One factorization for both directions (predictor and corrector); a failure shows in the
  // directions, per subproblem.
  system.Factorize(stream, modifications);
  // The directions' base right-hand side -g - G d (G = H + (ε + λ)I).
  system.MultiplyHessian(stream, step_, product_);
  qp_base_rhs_kernel<<<Blocks(n), kThreads, 0, stream>>>(
      n, rows.ColumnProblem(), inputs.damping, options.regularization, inputs.neg_gradient,
      product_.data(), step_.data(), base_rhs_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

void InteriorPointQp::Direction(cudaStream_t stream, LinearSystem &system,
                                const ConstraintRows &rows) {
  const size_t n = step_.size();
  const RowPairs pairs = rows.Pairs();
  RowVariables &v = row_vars_, &dv = row_steps_;
  RowTerms &r = row_terms_;
  if (pairs.count > 0) {
    qp_terms_kernel<<<Blocks(pairs.count), kThreads, 0, stream>>>(
        pairs.count, pairs.flags, v.s.data(), v.z.data(), v.t.data(), v.w.data(), r.rp.data(),
        r.rt.data(), r.rsz.data(), r.rtw.data(), r.q.data(), r.rhl.data(), u_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  // rhs = -r_d + Aᵀ(rhl / Q) = (-g - G d) + Aᵀu.
  THROW_ON_CUDA_ERROR(cudaMemcpyAsync(rhs_.data(), base_rhs_.data(), n * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
  if (pairs.count > 0) {
    rows.MultiplyTransposed(stream, u_.data(), rhs_.data());
  }
  // A failed factorization still gives a direction, non-finite for the failed subproblems
  // only (LinearSystem::Solve): the check below stops their QPs, the others continue.
  system.Solve(stream, rhs_, direction_);
  qp_check_direction_kernel<<<Blocks(n), kThreads, 0, stream>>>(n, rows.ColumnProblem(),
                                                                direction_.data(), outcome_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  if (pairs.count == 0) {
    return;
  }
  rows.Multiply(stream, direction_.data(), dy_.data());
  qp_row_steps_kernel<<<Blocks(pairs.count), kThreads, 0, stream>>>(
      pairs.count, pairs.flags, pairs.problem, dy_.data(), v.s.data(), v.z.data(), v.t.data(),
      v.w.data(), r.rt.data(), r.rsz.data(), r.rtw.data(), r.rhl.data(), r.q.data(), dv.s.data(),
      dv.z.data(), dv.t.data(), dv.w.data(), alpha_.data(), outcome_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

void InteriorPointQp::TakeStep(cudaStream_t stream, const ConstraintRows &rows, bool first) {
  const size_t n = step_.size();
  const RowPairs pairs = rows.Pairs();
  const unsigned pb = Blocks(num_problems_);
  if (first) {
    // A QP stopped before its first step has no step at all (kFailed); a later stop keeps the
    // step it reached (kStopped).
    qp_first_failure_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, outcome_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  qp_final_alpha_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, outcome_.data(), alpha_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  qp_update_columns_kernel<<<Blocks(n), kThreads, 0, stream>>>(
      n, rows.ColumnProblem(), alpha_.data(), direction_.data(), step_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  if (pairs.count > 0) {
    RowVariables &v = row_vars_, &dv = row_steps_;
    qp_update_rows_kernel<<<Blocks(2 * pairs.count), kThreads, 0, stream>>>(
        pairs.count, pairs.problem, alpha_.data(), dv.s.data(), dv.z.data(), dv.t.data(),
        dv.w.data(), v.s.data(), v.z.data(), v.t.data(), v.w.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
}

size_t InteriorPointQp::Solve(cudaStream_t stream, LinearSystem &system, const ConstraintRows &rows,
                              const QpInputs &inputs, const QpOptions &options) {
  const RowPairs pairs = rows.Pairs();
  const unsigned pb = Blocks(num_problems_);
  RowVariables &v = row_vars_, &dv = row_steps_;
  RowTerms &r = row_terms_;
  Start(stream, rows, inputs, options);
  size_t k = 0;
  for (; k < options.iterations; ++k) {
    // 1. Residuals, weights, the average complementarity μ; done subproblems stop.
    Zero(stream, mu_.data(), num_problems_);
    if (pairs.count > 0) {
      rows.Multiply(stream, step_.data(), y_.data());
      qp_residual_kernel<<<Blocks(pairs.count), kThreads, 0, stream>>>(
          pairs.count, pairs.flags, pairs.problem, pairs.b_plus, pairs.b_minus, y_.data(),
          inputs.elastic_penalty, v.s.data(), v.z.data(), v.t.data(), v.w.data(), r.rp.data(),
          r.rt.data(), r.q.data(), weight_.data(), mu_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
    Zero(stream, d_running_.data(), 1);
    qp_mu_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, row_count_.data(), inputs.active,
                                              options.tolerance, k == 0, mu_.data(),
                                              outcome_.data(), alpha_.data(), d_running_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    // A converging call stops once every subproblem's QP is done (a read-back
    // every other iteration); real time runs the full budget.
    if (!options.fixed && k >= 2 && k % 2 == 0) {
      THROW_ON_CUDA_ERROR(cudaMemcpyAsync(h_running_.data(), d_running_.data(), sizeof(float),
                                          cudaMemcpyDeviceToHost, stream));
      THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
      if (h_running_[0] == 0.f) {
        break;
      }
    }
    // 2. The normal equations, factored once.
    Factorize(stream, system, rows, inputs, options);
    // 3. The predictor (affine scaling) direction, Mehrotra's centring from it, the corrector.
    if (pairs.count > 0) {
      qp_predictor_kernel<<<Blocks(2 * pairs.count), kThreads, 0, stream>>>(
          pairs.count, pairs.flags, v.s.data(), v.z.data(), v.t.data(), v.w.data(), r.rsz.data(),
          r.rtw.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
    Direction(stream, system, rows);
    if (pairs.count > 0) {
      Zero(stream, mu_aff_.data(), num_problems_);
      qp_affine_mu_kernel<<<Blocks(pairs.count), kThreads, 0, stream>>>(
          pairs.count, pairs.flags, pairs.problem, alpha_.data(), v.s.data(), v.z.data(),
          v.t.data(), v.w.data(), dv.s.data(), dv.z.data(), dv.t.data(), dv.w.data(),
          mu_aff_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      qp_sigma_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, row_count_.data(), mu_.data(),
                                                   mu_aff_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      qp_corrector_kernel<<<Blocks(2 * pairs.count), kThreads, 0, stream>>>(
          pairs.count, pairs.flags, pairs.problem, mu_aff_.data(), v.s.data(), v.z.data(),
          v.t.data(), v.w.data(), dv.s.data(), dv.z.data(), dv.t.data(), dv.w.data(), r.rsz.data(),
          r.rtw.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      Fill(stream, alpha_.data(), num_problems_, 1.f);
      Direction(stream, system, rows);
    }
    // 4. The step.
    TakeStep(stream, rows, k == 0);
  }
  return k;
}

void InteriorPointQp::MeritWeights(cudaStream_t stream, const ConstraintRows &rows,
                                   float *nu) const {
  const RowPairs pairs = rows.Pairs();
  Zero(stream, nu, num_problems_);
  if (pairs.count == 0) {
    return;
  }
  merit_weight_kernel<<<Blocks(pairs.count), kThreads, 0, stream>>>(
      pairs.count, pairs.flags, pairs.problem, row_vars_.z.data(), nu);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

}  // namespace internal
}  // namespace cunls
