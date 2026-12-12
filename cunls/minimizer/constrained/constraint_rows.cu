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

#include <numeric>
#include <stdexcept>
#include <string>

#include "cunls/common/helper.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/minimizer/constrained/constraint_rows.h"
#include "cunls/minimizer/linear_system/hessian_structure.h"
#include "cunls/minimizer/linear_system/linear_system.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/problem/minimizer_state.h"
#include "cunls/minimizer/problem/numeric_diff_jacobian.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/state/state_batch.h"
#include "cunls/state/state_batch_ops.h"
#include "cunls/state/vector_state_batch.h"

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

void Zero(cudaStream_t stream, float *x, size_t n) {
  if (n > 0) {
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(x, 0, n * sizeof(float), stream));
  }
}

// ---------------------------------------------------------------------------
// Layout: columns, pairs, right-hand sides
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

/**
 * The constraint batch of row i (or of (item, column) entry i with `entries`): the last
 * segment whose start is <= i (binary search; empty batches share their successor's start,
 * and the last of them wins).
 */
__device__ __forceinline__ int SegmentOf(const ConstraintSegment *segments, int num_segments,
                                         size_t i, bool entries) {
  int lo = 0, hi = num_segments - 1;  // the answer lies in [lo, hi]
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    const size_t start = entries ? segments[mid].entry_begin : segments[mid].row_begin;
    if (start <= i) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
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

// ---------------------------------------------------------------------------
// The QP's operators: A v, Aᵀu and the weighted rows √W a
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// States: violations, multipliers, bounds
// ---------------------------------------------------------------------------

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
    // NaN, +inf, or an infinite equality value: the sum and the maximum become
    // non-finite (a failure); an inequality at -inf always holds.
    if (isnan(c) || (isinf(c) && (equality || c > 0.f))) {
      v = fabsf(c);
      m = INFINITY;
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

void ConstraintRows::SetUp(cudaStream_t stream, const Problem &problem, const LinearSystem &system,
                           float *system_jacobians, const ProblemPartition &partition,
                           int num_cols) {
  problem_ = &problem;
  partition_ = &partition;
  system_jacobians_ = system_jacobians;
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
  state_values_.resize(num_constraint_rows_);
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

RowPairs ConstraintRows::Pairs() const {
  RowPairs pairs;
  pairs.count = num_pairs_;
  pairs.num_constraint_rows = num_constraint_rows_;
  pairs.problem = pair_problem_.data();
  pairs.flags = pair_flags_.data();
  pairs.b_plus = b_plus_.data();
  pairs.b_minus = b_minus_.data();
  return pairs;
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
  // The pairs' right-hand sides from the values (constraint rows) and the states (bounds).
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

void ConstraintRows::Multiply(cudaStream_t stream, const float *v, float *y) const {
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

void ConstraintRows::MultiplyTransposed(cudaStream_t stream, const float *u, float *rhs) const {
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

bool ConstraintRows::AssembleWeighted(cudaStream_t stream, const float *weight,
                                      LinearSystem &system, float *damping) const {
  // The bound rows of AᵀWA are diagonal: their weights go onto the damping.
  for (const BoundSegment &seg : bounds_) {
    bound_scatter_kernel<<<Blocks(seg.count), kThreads, 0, stream>>>(
        seg.count, seg.column.data(), weight + seg.pair_offset, damping);
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  if (num_constraint_rows_ == 0) {
    return false;
  }
  // The constraint rows: √W a into their Jacobian slots, assembled as the constraint term.
  weighted_slots_kernel<<<Blocks(num_constraint_rows_), kThreads, 0, stream>>>(
      num_constraint_rows_, segments_.data(), num_segments_, a_.data(), weight, system_jacobians_);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  system.AssembleConstraintTerm(stream, system_jacobians_, is_constraint_);
  return true;
}

void ConstraintRows::Violations(cudaStream_t stream, const MinimizerState &state, float *sum,
                                float *max) {
  const size_t num_problems = partition_->NumProblems();
  Zero(stream, sum, num_problems);
  Zero(stream, max, num_problems);
  if (num_constraint_rows_ == 0) {
    return;
  }
  const auto &state_pointers = state.GetStatePointers();
  for (const Batch &b : batches_) {
    if (b.found.num_factors == 0) {
      continue;
    }
    if (!b.found.batch->EvaluateConstraint(state_values_.data() + b.segment.row_begin, nullptr,
                                           state_pointers[b.found.residual_batch].data(), stream)) {
      throw std::runtime_error(
          "SequentialQuadraticMinimizer: constraint batch " +
          std::to_string(b.found.residual_batch) +
          " failed to evaluate (its EvaluateConstraint() returned false). Fix: check the "
          "factor's inputs and its Evaluate().");
    }
  }
  violation_kernel<<<Blocks(num_constraint_rows_), kThreads, 0, stream>>>(
      num_constraint_rows_, segments_.data(), num_segments_, state_values_.data(), sum, max);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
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

}  // namespace internal
}  // namespace cunls
