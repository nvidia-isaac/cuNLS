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

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

#include "cunls/common/helper.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/minimizer/constrained/interior_point_qp.h"
#include "cunls/minimizer/linear_system/hessian_structure.h"
#include "cunls/minimizer/linear_system/linear_system.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/problem/minimizer_state.h"
#include "cunls/minimizer/problem/numeric_diff_jacobian.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/minimizer/problem_partition.h"
#include "cunls/state/state_batch.h"
#include "cunls/state/state_batch_ops.h"
#include "cunls/state/vector_state_batch.h"

namespace cunls {
namespace internal {
namespace {

constexpr int kThreads = 256;

unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

// Pair flags.
constexpr int kHasMinus = 1;      ///< The pair has a minus row (equalities, bounds).
constexpr int kElastic = 2;       ///< Its rows are elastic (constraint rows).
constexpr int kPlusPresent = 4;   ///< The plus row is present (finite right-hand side).
constexpr int kMinusPresent = 8;  ///< The minus row is present.
/// An elastic equality a·δ + c = t⁺ - t⁻ (no slack s; z of row 2p holds the
/// free multiplier λ, the elastic sides use t / w of rows 2p and 2p + 1).
constexpr int kEquality = 16;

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

// ---------------------------------------------------------------------------
// ConstraintRows kernels
// ---------------------------------------------------------------------------

/** factor_columns[f * cols + j]: column of local column j of factor f, or -1 (constant). */
__global__ void factor_columns_kernel(size_t num_factors, int cols, int num_blocks,
                                      const int *factor_cols, const int *slot_of_col,
                                      const int *offset_of_col, int *factor_columns) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= num_factors * cols) {
    return;
  }
  const size_t f = i / cols;
  const int j = static_cast<int>(i - f * cols);
  const int base = factor_cols[f * num_blocks + slot_of_col[j]];
  factor_columns[i] = base < 0 ? -1 : base + offset_of_col[j];
}

/** Pair problems and flags of one constraint batch. */
__global__ void constraint_pairs_kernel(size_t num_factors, int rows, const int *factor_problem,
                                        bool equality, int *pair_problem, int *pair_flags) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= num_factors * rows) {
    return;
  }
  pair_problem[i] = factor_problem[i / rows];
  pair_flags[i] = kElastic | (equality ? kEquality : 0);
}

/** Pair problems and flags of bounded components. */
__global__ void bound_pairs_kernel(size_t n, const int *column, const int *row_problem,
                                   int *pair_problem, int *pair_flags) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (k >= n) {
    return;
  }
  pair_problem[k] = ProblemOf(row_problem, column[k]);
  pair_flags[k] = kHasMinus;
}

/** The constraint batch of row i (or of (item, column) entry i with `entries`). */
__device__ __forceinline__ int SegmentOf(const ConstraintSegment *segments, int num_segments,
                                         size_t i, bool entries) {
  int s = 0;
  while (s + 1 < num_segments &&
         (entries ? segments[s + 1].entry_begin : segments[s + 1].row_begin) <= i) {
    ++s;
  }
  return s;
}

/** Right-hand sides of constraint pairs: a·δ <= -c (and -a·δ <= c for equalities). */
__global__ void constraint_bounds_kernel(size_t n, const float *values, float *b_plus,
                                         float *b_minus, int *flags) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n) {
    return;
  }
  // A row with a non-finite value (an unbounded side of a bound batch, c =
  // -inf) is left out of the QP; the merit function still sees it.
  const float c = values[i];
  const bool finite = isfinite(c);
  b_plus[i] = finite ? -c : 0.f;
  b_minus[i] = finite ? c : 0.f;
  int f = flags[i] & (kHasMinus | kElastic | kEquality);
  if (finite) {
    f |= kPlusPresent;
    if (f & kHasMinus) {
      f |= kMinusPresent;
    }
  }
  flags[i] = f;
}

/** Right-hand sides of bound pairs: δ <= upper - x, -δ <= x - lower (infinite sides absent). */
__global__ void bound_bounds_kernel(size_t n, const float *x, const int *value_index,
                                    const int *bound_index, const float *lower, const float *upper,
                                    float *b_plus, float *b_minus, int *flags) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (k >= n) {
    return;
  }
  const float v = x[value_index[k]];
  const float hi = upper[bound_index[k]], lo = lower[bound_index[k]];
  b_plus[k] = hi - v;
  b_minus[k] = v - lo;
  int f = kHasMinus;
  if (isfinite(hi)) {
    f |= kPlusPresent;
  }
  if (isfinite(lo)) {
    f |= kMinusPresent;
  }
  flags[k] = f;
}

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

/** y[i] = a_i · v over the rows of every constraint batch. */
__global__ void products_kernel(size_t num_rows, const ConstraintSegment *segments,
                                int num_segments, const float *a, const float *v, float *y) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= num_rows) {
    return;
  }
  const ConstraintSegment &g = segments[SegmentOf(segments, num_segments, i, false)];
  const size_t local = i - g.row_begin;
  const float *row = a + g.jacobian_offset + local * g.cols;
  const int *col = g.factor_columns + (local / g.rows) * g.cols;
  float sum = 0.f;
  for (int j = 0; j < g.cols; ++j) {
    if (col[j] >= 0) {
      sum += row[j] * v[col[j]];
    }
  }
  y[i] = sum;
}

/**
 * The system's Jacobian slots of every constraint row := √W a. Slot row i of a
 * batch is row r of its item t, which holds factor order[t]: it receives that
 * factor's row r.
 */
__global__ void weighted_slots_kernel(size_t num_rows, const ConstraintSegment *segments,
                                      int num_segments, const float *a, const float *weight,
                                      float *system_jacobians) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= num_rows) {
    return;
  }
  const ConstraintSegment &g = segments[SegmentOf(segments, num_segments, i, false)];
  const size_t slot = i - g.row_begin;
  const size_t t = slot / g.rows;
  const size_t f = g.order != nullptr ? static_cast<size_t>(g.order[t]) : t;
  const size_t local = f * g.rows + (slot - t * g.rows);
  float *J = system_jacobians + g.system_jacobian_offset + slot * g.cols;
  const float s = sqrtf(weight[g.row_begin + local]);
  const float *row = a + g.jacobian_offset + local * g.cols;
  // An inactive row (weight 0) is not read: its Jacobian may be non-finite (the infinite
  // side of a one-sided bound, numerically differentiated), and 0 * NaN would poison H.
  for (int j = 0; j < g.cols; ++j) {
    J[j] = s > 0.f ? s * row[j] : 0.f;
  }
}

/** rhs[col] += Σ_rows A[item, row, j] u[row] per (item, column) entry (one atomic per entry). */
__global__ void scatter_kernel(size_t num_entries, const ConstraintSegment *segments,
                               int num_segments, const float *a, const float *u, float *rhs) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= num_entries) {
    return;
  }
  const ConstraintSegment &g = segments[SegmentOf(segments, num_segments, i, true)];
  const size_t local = i - g.entry_begin;
  const int col = g.factor_columns[local];
  if (col < 0) {
    return;
  }
  const size_t t = local / g.cols;
  const int j = static_cast<int>(local - t * g.cols);
  float sum = 0.f;
  for (int r = 0; r < g.rows; ++r) {
    const size_t row = t * g.rows + r;
    const float ur = u[g.row_begin + row];
    if (ur != 0.f) {  // inactive rows (u = 0) are not read, as in the weighted slots
      sum += a[g.jacobian_offset + row * g.cols + j] * ur;
    }
  }
  if (sum != 0.f) {
    atomicAdd(rhs + col, sum);
  }
}

/** Violation of every constraint row into its subproblem's sum and max. */
__global__ void violation_kernel(size_t num_rows, const ConstraintSegment *segments,
                                 int num_segments, const float *values, float *sum, float *max) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  int p = -1;
  float v = 0.f, m = 0.f;
  if (i < num_rows) {
    const ConstraintSegment &g = segments[SegmentOf(segments, num_segments, i, false)];
    const float c = values[i];
    const bool equality = g.equality != 0;
    p = g.factor_problem[(i - g.row_begin) / g.rows];
    // NaN, +inf, or an infinite equality value: the sum becomes non-finite (a
    // failure); an inequality at -inf always holds.
    if (isnan(c) || (isinf(c) && (equality || c > 0.f))) {
      v = fabsf(c);
    } else {
      v = equality ? fabsf(c) : fmaxf(c, 0.f);
      m = v;
    }
  }
  WarpAdd(sum, p, v);
  WarpMaxNonNegative(max, p, m);
}

/** y[k] = v[column[k]] for bound pairs. */
__global__ void bound_products_kernel(size_t n, const int *column, const float *v, float *y) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (k < n) {
    y[k] = v[column[k]];
  }
}

/** out[column[k]] += in[k] (bounds: one pair per column). */
__global__ void bound_scatter_kernel(size_t n, const int *column, const float *in, float *out) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (k < n) {
    out[column[k]] += in[k];
  }
}

/** Multipliers() of one batch := z of its rows. */
__global__ void multipliers_kernel(size_t n, const int *flags, const float *z, float *multipliers) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n) {
    return;
  }
  // Plus row: z >= 0 of a·δ <= b (c <= 0); equalities: the free multiplier.
  const float value = (flags[i] & kPlusPresent) ? z[2 * i] : 0.f;
  multipliers[i] = isfinite(value) ? value : 0.f;
}

// ---------------------------------------------------------------------------
// Interior-point kernels
// ---------------------------------------------------------------------------

/**
 * Interior-point start of the running subproblems: centred rows, elastic rows
 * dual feasible (z + w = M); the others keep their rows (multipliers, active set).
 */
__global__ void qp_start_kernel(size_t num_pairs, const int *flags, const int *pair_problem,
                                const int *status, int running, const float *b_plus,
                                const float *b_minus, const float *penalty, float *s, float *z,
                                float *t, float *w) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= 2 * num_pairs) {
    return;
  }
  const size_t pair = i / 2;
  if (status[pair_problem[pair]] != running) {
    return;
  }
  const float M = penalty[pair_problem[pair]];
  const bool minus = i & 1;
  const int f = flags[pair];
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
 * Warm start of the running subproblems from the previous QP's rows: the
 * multipliers kept (shifted into the interior), the slacks recomputed for the
 * new right-hand sides at δ = 0.
 */
__global__ void qp_warm_start_kernel(size_t num_pairs, const int *flags, const int *pair_problem,
                                     const int *status, int running, const float *b_plus,
                                     const float *b_minus, const float *penalty, float *s, float *z,
                                     float *t, float *w) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= 2 * num_pairs) {
    return;
  }
  const size_t pair = i / 2;
  if (status[pair_problem[pair]] != running) {
    return;
  }
  const float M = penalty[pair_problem[pair]];
  const bool minus = i & 1;
  const int f = flags[pair];
  const float floor = 1e-4f;
  if (f & kEquality) {
    const bool present = f & kPlusPresent;
    const float b = b_plus[pair];
    const float lambda = fminf(fmaxf(z[2 * pair], -0.9f * M), 0.9f * M);
    if (!minus) {
      z[i] = present ? lambda : 0.f;
    }
    s[i] = 0.f;
    w[i] = minus ? M + lambda : M - lambda;
    t[i] = present ? (minus ? fmaxf(b, 0.f) : fmaxf(-b, 0.f)) + floor : 0.f;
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
__global__ void qp_mu_kernel(size_t num_problems, const float *row_count, const int *status,
                             int running, float tolerance, bool first, float *mu, int *done,
                             float *alpha, float *num_running) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p >= num_problems) {
    return;
  }
  mu[p] = row_count[p] > 0.f ? mu[p] / row_count[p] : 0.f;
  if (status[p] != running) {
    done[p] = 1;
  }
  if (!first && done[p] == 0 && !(mu[p] > tolerance)) {
    done[p] = 1;
  }
  alpha[p] = 1.f;
  if (done[p] == 0) {
    atomicAdd(num_running, 1.f);
  }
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

/** Non-finite entries of the solved direction mark their subproblem's QP as failed (zeroed). */
__global__ void qp_check_direction_kernel(size_t n, const int *row_problem, float *direction,
                                          int *done) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= n || isfinite(direction[i])) {
    return;
  }
  // A QP still running failed; a finished one keeps its step (its later directions are not used).
  int &d = done[ProblemOf(row_problem, i)];
  if (d == 0) {
    d = 2;
  }
  direction[i] = 0.f;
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

/** One pair's row steps; returns its step to the boundary (1: no limit), marks a failure. */
__device__ float QpRowStepsPair(size_t pair, const int *flags, const int *pair_problem,
                                const float *dy, const float *s, const float *z, const float *t,
                                const float *w, const float *rt, const float *rsz, const float *rtw,
                                const float *rhl, const float *q, float *ds, float *dz, float *dt,
                                float *dw, int *done) {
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
    int &d = done[pair_problem[pair]];
    if (d == 0) {  // a finished QP keeps its step
      d = 2;
    }
    return 1.f;
  }
  return a;
}

/** Row steps from the solved direction and each subproblem's step to the boundary. */
__global__ void qp_row_steps_kernel(size_t num_pairs, const int *flags, const int *pair_problem,
                                    const float *dy, const float *s, const float *z, const float *t,
                                    const float *w, const float *rt, const float *rsz,
                                    const float *rtw, const float *rhl, const float *q, float *ds,
                                    float *dz, float *dt, float *dw, float *alpha, int *done) {
  const size_t pair = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  float a = 1.f;
  int p = -1;
  if (pair < num_pairs) {
    a = QpRowStepsPair(pair, flags, pair_problem, dy, s, z, t, w, rt, rsz, rtw, rhl, q, ds, dz, dt,
                       dw, done);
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

/** A failure in the first interior-point iteration: the QP has no step (done 3). */
__global__ void qp_first_failure_kernel(size_t num_problems, int *done) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems && done[p] == 2) {
    done[p] = 3;
  }
}

/** The step length of each subproblem: 0.99 of the boundary step, 0 when done or failed. */
__global__ void qp_final_alpha_kernel(size_t num_problems, const int *done, float *alpha) {
  const size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (p < num_problems) {
    alpha[p] = done[p] != 0 ? 0.f : 0.99f * alpha[p];
  }
}

/** damping[col] = ε + λ of the column's subproblem (the bound rows' weights are added after). */
__global__ void damping_kernel(size_t n, const int *row_problem, const float *lambda,
                               float regularization, float *damping) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) {
    damping[i] = regularization + lambda[ProblemOf(row_problem, i)];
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

/** Clamps the bounded components of the non-constant states into [lower, upper]. */
__global__ void clamp_kernel(size_t n, const int *value_index, const int *bound_index,
                             const float *lower, const float *upper, float *x) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (k >= n) {
    return;
  }
  float &v = x[value_index[k]];
  v = fminf(fmaxf(v, lower[bound_index[k]]), upper[bound_index[k]]);
}

/** The bounds of a box-bounded state batch. */
const BoxBoundedStates &Bounds(const StateBatch *batch) {
  return *dynamic_cast<const BoxBoundedStates *>(batch);
}

}  // namespace

// ---------------------------------------------------------------------------
// ConstraintRows
// ---------------------------------------------------------------------------

void ConstraintRows::SetUp(cudaStream_t stream, const Problem &problem, const LinearSystem &system,
                           const ProblemPartition &partition, int num_cols) {
  problem_ = &problem;
  batches_.clear();
  bounds_.clear();
  num_pairs_ = num_constraint_rows_ = num_entries_ = 0;
  const auto &residual_batches = problem.GetResidualBatches();
  is_constraint_.assign(residual_batches.size(), false);
  is_objective_.assign(residual_batches.size(), true);

  HessianStructureBuilder columns;
  columns.ResolveColumns(stream, problem, num_cols);

  // Constraint batches (with the subproblem of every factor): their rows in natural factor order.
  std::vector<ConstraintBatchState> found = FindConstraintBatches(stream, problem, true);
  size_t system_jacobian = 0, a_offset = 0;
  size_t next = 0;
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    FactorBatch *fb = residual_batches[i].GetFactorBatch();
    const size_t n = fb->NumActiveFactors(), m = fb->ResidualsSize();
    const std::vector<size_t> sizes = fb->StateSizes();
    const size_t cols = std::accumulate(sizes.begin(), sizes.end(), size_t{0});
    if (next < found.size() && found[next].residual_batch == i) {
      is_constraint_[i] = true;
      is_objective_[i] = false;
      batches_.emplace_back();
      Batch &b = batches_.back();
      b.found = std::move(found[next++]);
      if (n > 0) {
        std::vector<int> slot_of_col, offset_of_col;
        for (size_t k = 0; k < sizes.size(); ++k) {
          for (size_t o = 0; o < sizes[k]; ++o) {
            slot_of_col.push_back(static_cast<int>(k));
            offset_of_col.push_back(static_cast<int>(o));
          }
        }
        dvector<int> d_slot(slot_of_col), d_offset(offset_of_col);
        const HessianBatchLayout &layout = columns.Layout()[i];
        b.factor_columns.resize(n * cols);
        factor_columns_kernel<<<Blocks(n * cols), kThreads, 0, stream>>>(
            n, static_cast<int>(cols), layout.num_blocks,
            columns.FactorCols().data() + layout.col_offset, d_slot.data(), d_offset.data(),
            b.factor_columns.data());
        THROW_ON_CUDA_ERROR(cudaGetLastError());
        // The temporaries are freed at scope end: finish their use first.
        THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
      }
      ConstraintSegment &g = b.segment;
      g.row_begin = num_pairs_;
      g.entry_begin = num_entries_;
      g.jacobian_offset = a_offset;
      g.system_jacobian_offset = system_jacobian;
      g.factor_columns = b.factor_columns.data();
      g.factor_problem = b.found.factor_problem.data();
      g.order = system.Layout().evaluation_order[i];
      g.rows = static_cast<int>(m);
      g.cols = static_cast<int>(cols);
      g.equality = b.found.batch->Kind() == ConstraintKind::kEquality ? 1 : 0;
      num_pairs_ += n * m;
      num_entries_ += n * cols;
      a_offset += n * m * cols;
    }
    system_jacobian += n * m * cols;
  }
  num_constraint_rows_ = num_pairs_;

  // Box-bounded components of the free states.
  const auto &state_batches = problem.GetStateBatches();
  int first_column = 0;
  for (size_t sb = 0; sb < state_batches.size(); ++sb) {
    const StateBatch *batch = state_batches[sb];
    const int dim = static_cast<int>(batch->TangentSize());
    if (HasBoxBounds(batch)) {
      dvector<int> column_offsets;
      ComputeStateColumnOffsets(stream, first_column, batch, column_offsets);
      std::vector<int> host_columns(column_offsets.size());
      if (!host_columns.empty()) {
        THROW_ON_CUDA_ERROR(cudaMemcpyAsync(host_columns.data(), column_offsets.data(),
                                            host_columns.size() * sizeof(int),
                                            cudaMemcpyDeviceToHost, stream));
      }
      std::vector<int> component_offsets(dim);
      const int *offsets = Bounds(batch).BoundedComponentOffsets();
      if (offsets != nullptr) {
        THROW_ON_CUDA_ERROR(cudaMemcpyAsync(component_offsets.data(), offsets, dim * sizeof(int),
                                            cudaMemcpyDeviceToHost, stream));
      } else {
        std::iota(component_offsets.begin(), component_offsets.end(), 0);
      }
      THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
      std::vector<int> column, value_index, bound_index;
      const int ambient = static_cast<int>(batch->AmbientSize());
      for (size_t s = 0; s < batch->NumActiveStates(); ++s) {
        if (host_columns[s] < 0) {
          continue;
        }
        for (int k = 0; k < dim; ++k) {
          if (component_offsets[k] < 0) {
            continue;
          }
          column.push_back(host_columns[s] + k);
          value_index.push_back(static_cast<int>(s) * ambient + component_offsets[k]);
          bound_index.push_back(static_cast<int>(s) * dim + k);
        }
      }
      if (!column.empty()) {
        bounds_.emplace_back();
        BoundSegment &seg = bounds_.back();
        seg.state_batch = sb;
        seg.pair_offset = num_pairs_;
        seg.count = column.size();
        seg.column = dvector<int>(column);
        seg.value_index = dvector<int>(value_index);
        seg.bound_index = dvector<int>(bound_index);
        num_pairs_ += column.size();
      }
    }
    first_column += static_cast<int>((batch->NumActiveStates() - batch->NumConstStates()) * dim);
  }

  // Buffers and the per-pair maps.
  a_.resize(a_offset);
  values_.resize(num_constraint_rows_);
  for (auto *v : {&b_plus_, &b_minus_}) {
    v->resize(num_pairs_);
  }
  for (auto *v : {&pair_problem_, &pair_flags_}) {
    v->resize(num_pairs_);
  }
  std::vector<ConstraintSegment> table;
  for (const Batch &b : batches_) {
    table.push_back(b.segment);
    const size_t n = b.found.num_factors * b.segment.rows;
    if (n == 0) {
      continue;
    }
    constraint_pairs_kernel<<<Blocks(n), kThreads, 0, stream>>>(
        b.found.num_factors, b.segment.rows, b.found.factor_problem.data(), b.segment.equality != 0,
        pair_problem_.data() + b.segment.row_begin, pair_flags_.data() + b.segment.row_begin);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  num_segments_ = static_cast<int>(table.size());
  segments_ = dvector<ConstraintSegment>(table);
  for (const BoundSegment &seg : bounds_) {
    bound_pairs_kernel<<<Blocks(seg.count), kThreads, 0, stream>>>(
        seg.count, seg.column.data(), partition.RowProblem(),
        pair_problem_.data() + seg.pair_offset, pair_flags_.data() + seg.pair_offset);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
}

void ConstraintRows::Linearize(cudaStream_t stream, const Problem &problem,
                               const MinimizerState &state, const MinimizerOptions &options,
                               NumericDiffJacobianBuilder &numeric_diff) {
  const auto &state_pointers = state.GetStatePointers();
  for (const Batch &b : batches_) {
    if (b.found.num_factors == 0) {
      continue;
    }
    float *values = values_.data() + b.segment.row_begin;
    float *jacobians = a_.data() + b.segment.jacobian_offset;
    float const *const *ptrs = state_pointers[b.found.residual_batch].data();
    const bool numeric = problem.JacobianModeFor(b.found.residual_batch, options.jacobian_mode) ==
                         JacobianMode::kNumeric;
    const ConstraintFactorBatchBase *batch = b.found.batch;
    if (!batch->EvaluateConstraint(values, numeric ? nullptr : jacobians, ptrs, stream)) {
      throw std::runtime_error(
          "SequentialQuadraticMinimizer: constraint batch " +
          std::to_string(b.found.residual_batch) +
          " failed to evaluate (its EvaluateConstraint() returned false). Fix: check the "
          "factor's inputs and its Evaluate().");
    }
    if (numeric) {
      numeric_diff.Compute(stream, problem, b.found.residual_batch, state, values, jacobians,
                           options.numeric_diff_options,
                           [batch](float *out, float const *const *p, cudaStream_t s) {
                             return batch->EvaluateConstraint(out, nullptr, p, s);
                           });
    }
  }
}

void ConstraintRows::ClampToBounds(cudaStream_t stream, Problem &problem) const {
  const auto &state_batches = problem.GetStateBatches();
  for (const BoundSegment &seg : bounds_) {
    StateBatch *batch = state_batches[seg.state_batch];
    clamp_kernel<<<Blocks(seg.count), kThreads, 0, stream>>>(
        seg.count, seg.value_index.data(), seg.bound_index.data(), Bounds(batch).LowerBounds(),
        Bounds(batch).UpperBounds(), batch->StateDevicePtr(0));
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
}

void ConstraintRows::ComputeRowBounds(cudaStream_t stream, const MinimizerState &state) {
  if (num_constraint_rows_ > 0) {
    constraint_bounds_kernel<<<Blocks(num_constraint_rows_), kThreads, 0, stream>>>(
        num_constraint_rows_, values_.data(), b_plus_.data(), b_minus_.data(), pair_flags_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  for (const BoundSegment &seg : bounds_) {
    const StateBatch *batch = problem_->GetStateBatches()[seg.state_batch];
    bound_bounds_kernel<<<Blocks(seg.count), kThreads, 0, stream>>>(
        seg.count, state.GetStates()[seg.state_batch].data(), seg.value_index.data(),
        seg.bound_index.data(), Bounds(batch).LowerBounds(), Bounds(batch).UpperBounds(),
        b_plus_.data() + seg.pair_offset, b_minus_.data() + seg.pair_offset,
        pair_flags_.data() + seg.pair_offset);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
}

void ConstraintRows::Products(cudaStream_t stream, const float *v, float *y) const {
  if (num_constraint_rows_ > 0) {
    products_kernel<<<Blocks(num_constraint_rows_), kThreads, 0, stream>>>(
        num_constraint_rows_, segments_.data(), num_segments_, a_.data(), v, y);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  for (const BoundSegment &seg : bounds_) {
    bound_products_kernel<<<Blocks(seg.count), kThreads, 0, stream>>>(seg.count, seg.column.data(),
                                                                      v, y + seg.pair_offset);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
}

void ConstraintRows::Scatter(cudaStream_t stream, const float *u, float *rhs) const {
  if (num_entries_ > 0) {
    scatter_kernel<<<Blocks(num_entries_), kThreads, 0, stream>>>(num_entries_, segments_.data(),
                                                                  num_segments_, a_.data(), u, rhs);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  for (const BoundSegment &seg : bounds_) {
    bound_scatter_kernel<<<Blocks(seg.count), kThreads, 0, stream>>>(seg.count, seg.column.data(),
                                                                     u + seg.pair_offset, rhs);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
}

void ConstraintRows::WriteWeightedSlots(cudaStream_t stream, const float *weight,
                                        float *system_jacobians) const {
  if (num_constraint_rows_ == 0) {
    return;
  }
  weighted_slots_kernel<<<Blocks(num_constraint_rows_), kThreads, 0, stream>>>(
      num_constraint_rows_, segments_.data(), num_segments_, a_.data(), weight, system_jacobians);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

void ConstraintRows::AddBoundWeights(cudaStream_t stream, const float *weight,
                                     float *damping) const {
  for (const BoundSegment &seg : bounds_) {
    bound_scatter_kernel<<<Blocks(seg.count), kThreads, 0, stream>>>(
        seg.count, seg.column.data(), weight + seg.pair_offset, damping);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
}

void ConstraintRows::Violations(cudaStream_t stream, const float *values, float *sum, float *max,
                                size_t num_problems) const {
  Zero(stream, sum, num_problems);
  Zero(stream, max, num_problems);
  if (num_constraint_rows_ == 0) {
    return;
  }
  violation_kernel<<<Blocks(num_constraint_rows_), kThreads, 0, stream>>>(
      num_constraint_rows_, segments_.data(), num_segments_, values, sum, max);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

void ConstraintRows::Evaluate(cudaStream_t stream, const MinimizerState &state,
                              float *values) const {
  const auto &state_pointers = state.GetStatePointers();
  for (const Batch &b : batches_) {
    if (b.found.num_factors == 0) {
      continue;
    }
    if (!b.found.batch->EvaluateConstraint(values + b.segment.row_begin, nullptr,
                                           state_pointers[b.found.residual_batch].data(), stream)) {
      throw std::runtime_error(
          "SequentialQuadraticMinimizer: constraint batch " +
          std::to_string(b.found.residual_batch) +
          " failed to evaluate (its EvaluateConstraint() returned false). Fix: check the "
          "factor's inputs and its Evaluate().");
    }
  }
}

void ConstraintRows::WriteMultipliers(cudaStream_t stream, const float *z) const {
  for (const Batch &b : batches_) {
    const size_t n = b.found.num_factors * b.segment.rows;
    if (n == 0 || b.found.batch->Multipliers() == nullptr) {
      continue;
    }
    multipliers_kernel<<<Blocks(n), kThreads, 0, stream>>>(
        n, pair_flags_.data() + b.segment.row_begin, z + 2 * b.segment.row_begin,
        b.found.batch->Multipliers());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
}

// ---------------------------------------------------------------------------
// InteriorPointQp
// ---------------------------------------------------------------------------

void InteriorPointQp::SetUp(const ConstraintRows &rows, size_t num_cols, size_t num_problems) {
  num_problems_ = num_problems;
  has_rows_ = false;
  const size_t pairs = rows.NumPairs();
  for (auto *v : {&y_, &dy_, &u_, &weight_}) {
    v->resize(pairs);
  }
  for (auto *v :
       {&s_, &z_, &t_, &w_, &ds_, &dz_, &dt_, &dw_, &rp_, &rt_, &rsz_, &rtw_, &rhl_, &q_}) {
    v->resize(2 * pairs);
  }
  for (auto *v : {&step_, &rhs_, &base_rhs_, &product_, &direction_, &damping_}) {
    v->resize(num_cols);
  }
  for (auto *v : {&mu_, &mu_aff_, &row_count_, &alpha_}) {
    v->resize(num_problems);
  }
  done_.resize(num_problems);
}

void InteriorPointQp::Direction(cudaStream_t stream, LinearSystem &system,
                                const ConstraintRows &rows, const int *row_problem) {
  const size_t n = step_.size(), pairs = rows.NumPairs();
  if (pairs > 0) {
    qp_terms_kernel<<<Blocks(pairs), kThreads, 0, stream>>>(
        pairs, rows.PairFlags(), s_.data(), z_.data(), t_.data(), w_.data(), rp_.data(), rt_.data(),
        rsz_.data(), rtw_.data(), q_.data(), rhl_.data(), u_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  // rhs = -r_d + Aᵀ(rhl / Q) = (-g - G d) + Aᵀu.
  THROW_ON_CUDA_ERROR(cudaMemcpyAsync(rhs_.data(), base_rhs_.data(), n * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
  if (pairs > 0) {
    rows.Scatter(stream, u_.data(), rhs_.data());
  }
  if (!factored_ || !system.Solve(stream, rhs_, direction_)) {
    // A failed factorization: a NaN direction marks every subproblem's QP as failed below.
    THROW_ON_CUDA_ERROR(
        cudaMemsetAsync(direction_.data(), 0xff, direction_.size() * sizeof(float), stream));
  }
  qp_check_direction_kernel<<<Blocks(n), kThreads, 0, stream>>>(n, row_problem, direction_.data(),
                                                                done_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  if (pairs == 0) {
    return;
  }
  rows.Products(stream, direction_.data(), dy_.data());
  qp_row_steps_kernel<<<Blocks(pairs), kThreads, 0, stream>>>(
      pairs, rows.PairFlags(), rows.PairProblem(), dy_.data(), s_.data(), z_.data(), t_.data(),
      w_.data(), rt_.data(), rsz_.data(), rtw_.data(), rhl_.data(), q_.data(), ds_.data(),
      dz_.data(), dt_.data(), dw_.data(), alpha_.data(), done_.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

size_t InteriorPointQp::Solve(cudaStream_t stream, const Problem &problem, LinearSystem &system,
                              float *system_jacobians, const ConstraintRows &rows,
                              const int *row_problem, const dvector<float> &neg_gradient,
                              const float *lambda, const int *status, int running,
                              const QpSettings &settings, float *d_counter, float *h_counter) {
  (void)problem;
  const size_t n = step_.size(), pairs = rows.NumPairs();
  const unsigned pb = Blocks(num_problems_);
  const float *M = settings.elastic_penalty;
  Zero(stream, step_.data(), n);
  THROW_ON_CUDA_ERROR(cudaMemsetAsync(done_.data(), 0, num_problems_ * sizeof(int), stream));
  Zero(stream, row_count_.data(), num_problems_);
  if (pairs > 0) {
    if (settings.warm_start && has_rows_) {
      qp_warm_start_kernel<<<Blocks(2 * pairs), kThreads, 0, stream>>>(
          pairs, rows.PairFlags(), rows.PairProblem(), status, running, rows.BPlus(), rows.BMinus(),
          M, s_.data(), z_.data(), t_.data(), w_.data());
    } else {
      qp_start_kernel<<<Blocks(2 * pairs), kThreads, 0, stream>>>(
          pairs, rows.PairFlags(), rows.PairProblem(), status, running, rows.BPlus(), rows.BMinus(),
          M, s_.data(), z_.data(), t_.data(), w_.data());
    }
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    has_rows_ = true;
    row_count_kernel<<<Blocks(pairs), kThreads, 0, stream>>>(pairs, rows.PairFlags(),
                                                             rows.PairProblem(), row_count_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  size_t k = 0;
  for (; k < settings.iterations; ++k) {
    // Residuals, weights, complementarity.
    Zero(stream, mu_.data(), num_problems_);
    if (pairs > 0) {
      rows.Products(stream, step_.data(), y_.data());
      qp_residual_kernel<<<Blocks(pairs), kThreads, 0, stream>>>(
          pairs, rows.PairFlags(), rows.PairProblem(), rows.BPlus(), rows.BMinus(), y_.data(), M,
          s_.data(), z_.data(), t_.data(), w_.data(), rp_.data(), rt_.data(), q_.data(),
          weight_.data(), mu_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
    Zero(stream, d_counter, 1);
    qp_mu_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, row_count_.data(), status, running,
                                              settings.tolerance, k == 0, mu_.data(), done_.data(),
                                              alpha_.data(), d_counter);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    // A converging call stops once every subproblem's QP is done (a read-back
    // every other iteration); real time runs the full budget.
    if (!settings.fixed && k >= 2 && k % 2 == 0) {
      THROW_ON_CUDA_ERROR(
          cudaMemcpyAsync(h_counter, d_counter, sizeof(float), cudaMemcpyDeviceToHost, stream));
      THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
      if (*h_counter == 0.f) {
        break;
      }
    }
    // The normal equations H + (ε + λ)I + AᵀWA: the constraint rows as the
    // added term (their slots carry √W a), the bound rows' W and ε + λ as the
    // damping.
    SystemModifications modifications;
    modifications.damping = &damping_;
    modifications.row_active = settings.row_active;
    if (rows.NumConstraintRows() > 0) {
      rows.WriteWeightedSlots(stream, weight_.data(), system_jacobians);
      system.AssembleConstraintTerm(stream, system_jacobians, rows.IsConstraint());
      modifications.constraint_term = true;
    }
    damping_kernel<<<Blocks(n), kThreads, 0, stream>>>(n, row_problem, lambda,
                                                       settings.regularization, damping_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    rows.AddBoundWeights(stream, weight_.data(), damping_.data());
    // One factorization for both solves (predictor and corrector).
    factored_ = system.Factorize(stream, modifications);
    // -g - G d of the direction's right-hand side (G = H + (ε + λ)I).
    system.MultiplyHessian(stream, step_, product_);
    qp_base_rhs_kernel<<<Blocks(n), kThreads, 0, stream>>>(
        n, row_problem, lambda, settings.regularization, neg_gradient.data(), product_.data(),
        step_.data(), base_rhs_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    // Predictor.
    if (pairs > 0) {
      qp_predictor_kernel<<<Blocks(2 * pairs), kThreads, 0, stream>>>(
          pairs, rows.PairFlags(), s_.data(), z_.data(), t_.data(), w_.data(), rsz_.data(),
          rtw_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
    Direction(stream, system, rows, row_problem);
    if (pairs > 0) {
      // Mehrotra's centring from the affine step, then the corrector.
      Zero(stream, mu_aff_.data(), num_problems_);
      qp_affine_mu_kernel<<<Blocks(pairs), kThreads, 0, stream>>>(
          pairs, rows.PairFlags(), rows.PairProblem(), alpha_.data(), s_.data(), z_.data(),
          t_.data(), w_.data(), ds_.data(), dz_.data(), dt_.data(), dw_.data(), mu_aff_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      qp_sigma_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, row_count_.data(), mu_.data(),
                                                   mu_aff_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      qp_corrector_kernel<<<Blocks(2 * pairs), kThreads, 0, stream>>>(
          pairs, rows.PairFlags(), rows.PairProblem(), mu_aff_.data(), s_.data(), z_.data(),
          t_.data(), w_.data(), ds_.data(), dz_.data(), dt_.data(), dw_.data(), rsz_.data(),
          rtw_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      Fill(stream, alpha_.data(), num_problems_, 1.f);
      Direction(stream, system, rows, row_problem);
    }
    if (k == 0) {
      // A QP that fails before its first step has no step at all (3); a later failure stops it
      // with the step it reached (2).
      qp_first_failure_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, done_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
    qp_final_alpha_kernel<<<pb, kThreads, 0, stream>>>(num_problems_, done_.data(), alpha_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    qp_update_columns_kernel<<<Blocks(n), kThreads, 0, stream>>>(n, row_problem, alpha_.data(),
                                                                 direction_.data(), step_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    if (pairs > 0) {
      qp_update_rows_kernel<<<Blocks(2 * pairs), kThreads, 0, stream>>>(
          pairs, rows.PairProblem(), alpha_.data(), ds_.data(), dz_.data(), dt_.data(), dw_.data(),
          s_.data(), z_.data(), t_.data(), w_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
  }
  return k;
}

void InteriorPointQp::MeritWeights(cudaStream_t stream, const ConstraintRows &rows,
                                   float *nu) const {
  Zero(stream, nu, num_problems_);
  if (rows.NumPairs() == 0) {
    return;
  }
  merit_weight_kernel<<<Blocks(rows.NumPairs()), kThreads, 0, stream>>>(
      rows.NumPairs(), rows.PairFlags(), rows.PairProblem(), z_.data(), nu);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

}  // namespace internal
}  // namespace cunls
