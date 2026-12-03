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

// Minimizer::Backward: implicit differentiation of the solution (backward.h).

#include <chrono>
#include <cmath>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

#include "cunls/common/helper.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/sparse_matrix.h"

namespace cunls {

const char *ToString(BackwardStatus status) {
  switch (status) {
    case BackwardStatus::kOk:
      return "Ok";
    case BackwardStatus::kNoFreeStates:
      return "NoFreeStates";
    case BackwardStatus::kNotConverged:
      return "NotConverged";
    case BackwardStatus::kSingularSystem:
      return "SingularSystem";
  }
  return "Unknown";
}

namespace {

constexpr int kThreads = 256;
/** State batches one residual batch's items can be resolved against (kernel parameter). */
constexpr int kMaxBackwardBatches = 32;
/** State slots of one factor (kernel parameter). */
constexpr int kMaxBackwardSlots = 16;

unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

/** One state batch as the item kernel sees it: where its states live and where they go. */
struct BatchView {
  const float *base;         ///< Minimizer copy of the batch's states.
  int count;                 ///< Active states.
  int ambient;               ///< Floats per state.
  int tangent;               ///< Tangent size.
  const int *column_offset;  ///< Reduced column per state, -1 if constant.
  float *gradient;           ///< Constant-state gradients (tangent rows), or nullptr.
};

struct BatchTable {
  BatchView batch[kMaxBackwardBatches];
  int num_batches;
};

struct SlotTable {
  int tangent[kMaxBackwardSlots];  ///< Tangent size of each slot.
  int column[kMaxBackwardSlots];   ///< First Jacobian column of each slot.
  int num_slots;
};

/** rhs[col(i) + c] = xbar[i * T + c] for the free states i of one batch. */
__global__ void GatherCotangentKernel(int count, int tangent, const int *column_offset,
                                      const float *xbar, float *rhs) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (k >= static_cast<size_t>(count) * tangent) return;
  const int i = static_cast<int>(k / tangent);
  const int c = static_cast<int>(k - static_cast<size_t>(i) * tangent);
  const int col = column_offset[i];
  if (col >= 0) rhs[col + c] = xbar[k];
}

/** out[i] = mu * in[i]. */
__global__ void ScaleKernel(size_t n, float mu, const float *in, float *out) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) out[i] = mu * in[i];
}

/**
 * Per subproblem p: the BackwardStatus from the forward termination reason and
 * the finiteness of ‖λ_p‖². `solve_failed`: the whole solve failed.
 */
__global__ void StatusKernel(int num_problems, const int *termination, const float *lambda_squared,
                             int solve_failed, int *status) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= num_problems) return;
  const int reason = termination[p];
  int s = static_cast<int>(BackwardStatus::kOk);
  if (reason == static_cast<int>(TerminationReason::NoFreeStates)) {
    s = static_cast<int>(BackwardStatus::kNoFreeStates);
  } else if (solve_failed || !isfinite(lambda_squared[p])) {
    s = static_cast<int>(BackwardStatus::kSingularSystem);
  } else if (reason >= static_cast<int>(TerminationReason::MaxIterations)) {
    s = static_cast<int>(BackwardStatus::kNotConverged);
  }
  status[p] = s;
}

/** λ_r = 0 for the rows of singular subproblems (also clears NaN). */
__global__ void ZeroSingularRowsKernel(size_t num_rows, const int *row_problem, const int *status,
                                       float *lambda) {
  const size_t r = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (r >= num_rows) return;
  const int p = row_problem != nullptr ? row_problem[r] : 0;
  if (status[p] == static_cast<int>(BackwardStatus::kSingularSystem)) lambda[r] = 0.f;
}

/**
 * One thread per item t of a residual batch (items in the linear system's
 * evaluation order: item t is factor f = order[t], or t): v = J λ over the
 * free slots, r̄_f = -v, and Jᵀ r̄ accumulated into the gradients of the
 * constant slots. A slot's state is found from its pointer into the
 * minimizer's state copies.
 */
__global__ void ItemAdjointKernel(int num_items, int m, int num_columns, const int *order,
                                  float *const *state_pointers,
                                  const __grid_constant__ SlotTable slots,
                                  const __grid_constant__ BatchTable batches, const float *lambda,
                                  const float *jacobians, float *residual_cotangents) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_items) return;
  const int f = order != nullptr ? order[t] : t;
  int column[kMaxBackwardSlots];  // reduced column of the slot's state, -1 if constant
  int batch_of[kMaxBackwardSlots];
  int index[kMaxBackwardSlots];
  for (int b = 0; b < slots.num_slots; ++b) {
    const float *p = state_pointers[static_cast<size_t>(f) * slots.num_slots + b];
    column[b] = -1;
    batch_of[b] = -1;
    index[b] = 0;
    for (int k = 0; k < batches.num_batches; ++k) {
      const BatchView &v = batches.batch[k];
      const ptrdiff_t offset = p - v.base;
      if (offset >= 0 && offset < static_cast<ptrdiff_t>(v.count) * v.ambient) {
        batch_of[b] = k;
        index[b] = static_cast<int>(offset / v.ambient);
        column[b] = v.column_offset[index[b]];
        break;
      }
    }
  }
  const float *J = jacobians + static_cast<size_t>(t) * m * num_columns;
  for (int r = 0; r < m; ++r) {
    const float *row = J + static_cast<size_t>(r) * num_columns;
    float v = 0.f;
    for (int b = 0; b < slots.num_slots; ++b) {
      if (column[b] < 0) continue;
      const float *jb = row + slots.column[b];
      const float *lb = lambda + column[b];
      for (int c = 0; c < slots.tangent[b]; ++c) v += jb[c] * lb[c];
    }
    const float rbar = -v;
    if (residual_cotangents != nullptr) {
      residual_cotangents[static_cast<size_t>(f) * m + r] = rbar;
    }
    for (int b = 0; b < slots.num_slots; ++b) {
      if (column[b] >= 0 || batch_of[b] < 0) continue;
      float *g = batches.batch[batch_of[b]].gradient;
      if (g == nullptr) continue;
      g += static_cast<size_t>(index[b]) * slots.tangent[b];
      const float *jb = row + slots.column[b];
      for (int c = 0; c < slots.tangent[b]; ++c) atomicAdd(g + c, jb[c] * rbar);
    }
  }
}

std::string DescribeBackward(const BackwardSummary &summary) {
  size_t total = 0;
  for (size_t c : summary.num_problems_by_status) total += c;
  std::ostringstream out;
  const auto count = [&](BackwardStatus s) {
    return summary.num_problems_by_status[static_cast<int>(s)];
  };
  if (count(BackwardStatus::kOk) + count(BackwardStatus::kNoFreeStates) == total) {
    out << "Gradients computed for " << total << " subproblem" << (total == 1 ? "" : "s") << ".";
    return out.str();
  }
  out << "Gradients of " << (total - count(BackwardStatus::kOk)) << " of " << total
      << " subproblems are not exact:";
  if (count(BackwardStatus::kNotConverged) > 0) {
    out << " " << count(BackwardStatus::kNotConverged)
        << " did not converge in the forward solve (gradient of the linearization at the final "
           "states; fix: raise max_num_iterations or loosen the tolerances);";
  }
  if (count(BackwardStatus::kSingularSystem) > 0) {
    out << " " << count(BackwardStatus::kSingularSystem)
        << " have a singular system at the solution, so their gradients are zero (a gauge "
           "freedom or an unconstrained state; fix: hold a state constant, add a prior, or set "
           "BackwardOptions::damping > 0);";
  }
  std::string text = out.str();
  text.back() = '.';
  return text;
}

}  // namespace

BackwardSummary Minimizer::Backward(cudaStream_t stream, Problem &problem,
                                    const BackwardBuffers &buffers,
                                    const BackwardOptions &options) {
  const auto start = std::chrono::steady_clock::now();
  auto range = profiler_domain_.CreateDomainRange("Backward");
  if (structure_.problem != &problem) {
    throw std::invalid_argument(
        "Minimizer::Backward: the problem is not the one this minimizer solved last (got another "
        "problem, expected the problem of the last Minimize call). Fix: call Minimize(stream, "
        "problem) on this minimizer first.");
  }
  const auto &state_batches = problem.GetStateBatches();
  const auto &residual_batches = problem.GetResidualBatches();
  const auto check_size = [](size_t got, size_t expected, const char *what) {
    if (got != 0 && got != expected) {
      throw std::invalid_argument(std::string("Minimizer::Backward: BackwardBuffers::") + what +
                                  " has the wrong length (got " + std::to_string(got) +
                                  ", expected 0 or " + std::to_string(expected) +
                                  "). Fix: one entry (or nullptr) per batch, in problem order.");
    }
  };
  check_size(buffers.solution_cotangents.size(), state_batches.size(), "solution_cotangents");
  check_size(buffers.constant_state_gradients.size(), state_batches.size(),
             "constant_state_gradients");
  check_size(buffers.residual_cotangents.size(), residual_batches.size(), "residual_cotangents");
  if (state_batches.size() > static_cast<size_t>(kMaxBackwardBatches)) {
    throw std::invalid_argument("Minimizer::Backward: more than " +
                                std::to_string(kMaxBackwardBatches) + " state batches (got " +
                                std::to_string(state_batches.size()) + ")");
  }
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    if (residual_batches[i].GetLossFunction() != nullptr) {
      throw std::invalid_argument(
          "Minimizer::Backward: residual batch " + std::to_string(i) +
          " has a robust loss, which Backward does not support yet (got a loss function, "
          "expected none). Fix: differentiate a problem without robust losses.");
    }
    if (residual_batches[i].GetFactorBatch()->StateSizes().size() >
        static_cast<size_t>(kMaxBackwardSlots)) {
      throw std::invalid_argument("Minimizer::Backward: residual batch " + std::to_string(i) +
                                  " has more than " + std::to_string(kMaxBackwardSlots) +
                                  " state slots");
    }
  }

  BackwardSummary summary;
  const size_t num_problems = partition_.NumProblems();
  const size_t num_free = state_ops_.NumReducedStates();
  const bool fixed = options_.real_time;
  auto finish = [&]() {
    summary.time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return summary;
  };
  if (num_free == 0) {
    summary.status = BackwardStatus::kNoFreeStates;
    summary.num_problems_by_status.assign(kNumBackwardStatuses, 0);
    summary.num_problems_by_status[static_cast<int>(BackwardStatus::kNoFreeStates)] = num_problems;
    summary.message = "Nothing to differentiate: every state is constant.";
    return finish();
  }

  // The linearization at the solution x* (the problem's states).
  for (StateBatch *batch : state_batches) RefreshDerivedStateData(batch, stream);
  current_state_.Recreate(stream, problem);
  internal::BuildSystem(stream, problem, current_state_, options_, system_, scratch_);
  LinearSystem &system = *system_.linear_system;
  system.SetRowActivity(nullptr);

  // Reduced column of every state, per batch.
  auto &offsets = backward_.column_offsets;
  offsets.resize(state_batches.size());
  int first_column = 0;
  for (size_t k = 0; k < state_batches.size(); ++k) {
    const StateBatch *batch = state_batches[k];
    ComputeStateColumnOffsets(stream, first_column, batch, offsets[k]);
    first_column += static_cast<int>((batch->NumActiveStates() - batch->NumConstStates()) *
                                     batch->TangentSize());
  }

  // rhs = S x̄ over the free columns.
  dvector<float> &rhs = system_.rhs;
  THROW_ON_CUDA_ERROR(cudaMemsetAsync(rhs.data(), 0, rhs.size() * sizeof(float), stream));
  for (size_t k = 0; k < buffers.solution_cotangents.size(); ++k) {
    const float *xbar = buffers.solution_cotangents[k];
    const StateBatch *batch = state_batches[k];
    const size_t n = batch->NumActiveStates() * batch->TangentSize();
    if (xbar == nullptr || n == 0) continue;
    GatherCotangentKernel<<<Blocks(n), kThreads, 0, stream>>>(
        static_cast<int>(batch->NumActiveStates()), static_cast<int>(batch->TangentSize()),
        offsets[k].data(), xbar, rhs.data());
  }
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  const bool scaled = options_.column_scaling != ColumnScaling::None;
  if (scaled)
    ElementwiseMultiplyInPlace(stream, rhs.data(), system_.column_scale.data(), rhs.size());
  if (options.damping > 0.f) {
    system.ExtractScaledHessianDiagonal(stream, backward_.damping);
    ScaleKernel<<<Blocks(backward_.damping.size()), kThreads, 0, stream>>>(
        backward_.damping.size(), options.damping, backward_.damping.data(),
        backward_.damping.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    system.SetDamping(&backward_.damping);
  }

  // H λ = x̄ (λ = S z with column scaling).
  dvector<float> &lambda = system_.step;
  const bool solved = system.Solve(stream, rhs, lambda);
  if (scaled) {
    ElementwiseMultiplyInPlace(stream, lambda.data(), system_.column_scale.data(), lambda.size());
  }

  // Status per subproblem; singular subproblems get λ = 0.
  backward_.lambda_squared.resize(num_problems);
  backward_.status.resize(num_problems);
  partition_.SumRows(stream, lambda.data(), nullptr, nullptr, backward_.lambda_squared.data());
  StatusKernel<<<Blocks(num_problems), kThreads, 0, stream>>>(
      static_cast<int>(num_problems), partition_.Termination(), backward_.lambda_squared.data(),
      solved ? 0 : 1, backward_.status.data());
  ZeroSingularRowsKernel<<<Blocks(lambda.size()), kThreads, 0, stream>>>(
      lambda.size(), partition_.RowProblem(), backward_.status.data(), lambda.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());

  // Per residual batch: r̄ = -J λ and the constant-state gradients Jᵀ r̄.
  BatchTable table{};
  table.num_batches = static_cast<int>(state_batches.size());
  for (size_t k = 0; k < state_batches.size(); ++k) {
    const StateBatch *batch = state_batches[k];
    table.batch[k] = {
        current_state_.GetStates()[k].data(),
        static_cast<int>(batch->NumActiveStates()),
        static_cast<int>(batch->AmbientSize()),
        static_cast<int>(batch->TangentSize()),
        offsets[k].data(),
        buffers.constant_state_gradients.empty() ? nullptr : buffers.constant_state_gradients[k]};
  }
  const float *jacobian_ptr = system_.factor_jacobians.data();
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    const FactorBatch *factor_batch = residual_batches[i].GetFactorBatch();
    const auto sizes = factor_batch->StateSizes();
    const int num_columns =
        static_cast<int>(std::accumulate(sizes.begin(), sizes.end(), size_t{0}));
    const int m = static_cast<int>(factor_batch->ResidualsSize());
    const int n = static_cast<int>(factor_batch->NumActiveFactors());
    SlotTable slots{};
    slots.num_slots = static_cast<int>(sizes.size());
    int column = 0;
    for (size_t b = 0; b < sizes.size(); ++b) {
      slots.tangent[b] = static_cast<int>(sizes[b]);
      slots.column[b] = column;
      column += static_cast<int>(sizes[b]);
    }
    const bool analytic =
        problem.JacobianModeFor(i, options_.jacobian_mode) == JacobianMode::kAnalytic;
    const int *order = analytic ? system.EvaluationOrder(i) : nullptr;
    float *rbar = buffers.residual_cotangents.empty() ? nullptr : buffers.residual_cotangents[i];
    if (n > 0) {
      ItemAdjointKernel<<<Blocks(n), kThreads, 0, stream>>>(
          n, m, num_columns, order, current_state_.GetStatePointers()[i].data(), slots, table,
          lambda.data(), jacobian_ptr, rbar);
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
    jacobian_ptr += static_cast<size_t>(n) * m * num_columns;
  }

  if (fixed) {
    summary.message = "Real-time backward pass: statuses were not read back.";
    return finish();
  }
  backward_.h_status.resize(num_problems);
  THROW_ON_CUDA_ERROR(cudaMemcpyAsync(backward_.h_status.data(), backward_.status.data(),
                                      num_problems * sizeof(int), cudaMemcpyDeviceToHost, stream));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  summary.num_problems_by_status.assign(kNumBackwardStatuses, 0);
  for (size_t p = 0; p < num_problems; ++p) {
    const int s = backward_.h_status[p];
    summary.num_problems_by_status[s]++;
    if (s > static_cast<int>(summary.status)) summary.status = static_cast<BackwardStatus>(s);
  }
  summary.message = DescribeBackward(summary);
  return finish();
}

}  // namespace cunls
