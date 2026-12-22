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
#include <chrono>
#include <cmath>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

#include "cunls/common/helper.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/minimizer/backward/solution_gradient.h"
#include "cunls/minimizer/constrained/augmented_lagrangian_minimizer.h"
#include "cunls/minimizer/linear_system/sparse_matrix.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/problem/residual_batch.h"
#include "cunls/state/state_batch_ops.h"

namespace cunls {

const char *ToString(BackwardStatus status) {
  switch (status) {
    case BackwardStatus::kNotDetermined:
      return "NotDetermined";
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
/** State batches the item kernel resolves pointers against (a kernel parameter). */
constexpr int kMaxBatches = 32;
/** State slots of one factor (a kernel parameter). */
constexpr int kMaxSlots = 16;

unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

/** One state batch as the item kernel sees it. */
struct BatchView {
  const float *base;         ///< The minimizer's copy of the batch's states.
  int count;                 ///< Active states.
  int ambient;               ///< Floats per state.
  const int *column_offset;  ///< Reduced column per state, -1 if constant.
  float *gradient;           ///< Constant-state gradients (tangent rows), or nullptr.
};

struct BatchTable {
  BatchView batch[kMaxBatches];
  int num_batches;
};

/** The state slots of one residual batch: tangent size and first Jacobian column. */
struct SlotTable {
  int tangent[kMaxSlots];
  int column[kMaxSlots];
  int num_slots;
};

/** rhs[col(i) + c] = xbar[i * T + c] for the free states i of one batch. */
__global__ void GatherCotangentKernel(int count, int tangent, const int *column_offset,
                                      const float *xbar, float *rhs) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (k >= static_cast<size_t>(count) * tangent) return;
  const int i = static_cast<int>(k / tangent);
  const int col = column_offset[i];
  if (col >= 0) rhs[col + static_cast<int>(k - static_cast<size_t>(i) * tangent)] = xbar[k];
}

/** The inverse of GatherCotangentKernel: λ per state (tangent rows), 0 for constant states. */
__global__ void ScatterAdjointKernel(int count, int tangent, const int *column_offset,
                                     const float *lambda, float *adjoint) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (k >= static_cast<size_t>(count) * tangent) return;
  const int i = static_cast<int>(k / tangent);
  const int col = column_offset[i];
  adjoint[k] =
      col >= 0 ? lambda[col + static_cast<int>(k - static_cast<size_t>(i) * tangent)] : 0.f;
}

__global__ void ScaleKernel(size_t n, float mu, float *v) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) v[i] *= mu;
}

/** BackwardStatus of subproblem p from its forward termination and ‖λ_p‖². */
__global__ void StatusKernel(int num_problems, const int *termination, const float *lambda_squared,
                             int *status) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= num_problems) return;
  const int reason = termination[p];
  int s = static_cast<int>(BackwardStatus::kOk);
  // A failed linear solve is non-finite in the subproblems it failed for only
  // (LinearSystem::Solve): λ, not the solver's result, says which.
  if (reason == static_cast<int>(TerminationReason::NoFreeStates)) {
    s = static_cast<int>(BackwardStatus::kNoFreeStates);
  } else if (!isfinite(lambda_squared[p])) {
    s = static_cast<int>(BackwardStatus::kSingularSystem);
  } else if (reason >= static_cast<int>(TerminationReason::MaxIterations)) {
    s = static_cast<int>(BackwardStatus::kNotConverged);
  } else if (reason == static_cast<int>(TerminationReason::NotDetermined)) {
    s = static_cast<int>(BackwardStatus::kNotDetermined);
  }
  status[p] = s;
}

/** Every subproblem gets `value`. */
__global__ void FillStatusKernel(int num_problems, int value, int *status) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < num_problems) status[p] = value;
}

/** λ_r = 0 on the rows of singular subproblems (clears their NaN). */
__global__ void ZeroSingularRowsKernel(size_t num_rows, const int *row_problem, const int *status,
                                       float *lambda) {
  const size_t r = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (r >= num_rows) return;
  const int p = row_problem != nullptr ? row_problem[r] : 0;
  if (status[p] == static_cast<int>(BackwardStatus::kSingularSystem)) lambda[r] = 0.f;
}

/**
 * One thread per item t (factor f = order[t], or t): v = J̃ λ over the free
 * slots, r̄_f = -v (natural order), and J̃ᵀ r̄ accumulated into the gradients
 * of the constant slots. A slot's state is found from its pointer into the
 * minimizer's state copies. A factor without a free slot, or of a singular
 * subproblem, has λ = 0: it is skipped (r̄_f = 0, skipped[f] = 1), because its
 * Jacobian may be non-finite, and Inf * 0 = NaN.
 */
__global__ void ItemGradientKernel(int num_items, int m, int num_columns, const int *order,
                                   float *const *state_pointers,
                                   const __grid_constant__ SlotTable slots,
                                   const __grid_constant__ BatchTable batches, const float *lambda,
                                   const int *row_problem, const int *status,
                                   const float *jacobians, float *residual_cotangents,
                                   int *skipped) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_items) return;
  const int f = order != nullptr ? order[t] : t;
  int column[kMaxSlots];  // reduced column of the slot's state, -1 if constant
  int batch_of[kMaxSlots];
  int index[kMaxSlots];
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
  int free_column = -1;
  for (int b = 0; b < slots.num_slots; ++b) {
    if (column[b] >= 0) free_column = column[b];
  }
  const int problem = free_column >= 0 && row_problem != nullptr ? row_problem[free_column] : 0;
  const bool skip =
      free_column < 0 || status[problem] == static_cast<int>(BackwardStatus::kSingularSystem);
  skipped[f] = skip;
  if (skip) {
    for (int r = 0; r < m; ++r) residual_cotangents[static_cast<size_t>(f) * m + r] = 0.f;
    return;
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
    residual_cotangents[static_cast<size_t>(f) * m + r] = rbar;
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

/** r̄_f = 0 for the skipped factors (the pullbacks may have made it Inf * 0). */
__global__ void ZeroSkippedFactorsKernel(int num_factors, int m, const int *skipped,
                                         float *residual_cotangents) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (k >= static_cast<size_t>(num_factors) * m) return;
  if (skipped[k / m]) residual_cotangents[k] = 0.f;
}

/** SlotTable of a factor batch (checked against kMaxSlots in SetUp). */
SlotTable Slots(const FactorBatch &batch) {
  SlotTable slots{};
  const auto sizes = batch.StateSizes();
  slots.num_slots = static_cast<int>(sizes.size());
  int column = 0;
  for (size_t b = 0; b < sizes.size(); ++b) {
    slots.tangent[b] = static_cast<int>(sizes[b]);
    slots.column[b] = column;
    column += static_cast<int>(sizes[b]);
  }
  return slots;
}

std::string Describe(const BackwardSummary &summary) {
  size_t total = 0;
  for (size_t c : summary.num_problems_by_status) total += c;
  const auto count = [&](BackwardStatus s) {
    return summary.num_problems_by_status[static_cast<int>(s)];
  };
  std::ostringstream out;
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
           "SolutionGradientOptions::damping > 0);";
  }
  std::string text = out.str();
  text.back() = '.';
  return text;
}

/**
 * The sizes the gradient's buffers depend on: per state batch its active and constant states,
 * per residual batch its active factors times its residual size (host values, no reads).
 */
std::vector<size_t> Sizes(const Problem &problem) {
  std::vector<size_t> sizes;
  for (const StateBatch *batch : problem.GetStateBatches()) {
    sizes.push_back(batch->NumActiveStates());
    sizes.push_back(batch->NumConstStates());
  }
  for (const auto &residuals : problem.GetResidualBatches()) {
    const FactorBatch *fb = residuals.GetFactorBatch();
    sizes.push_back(fb->NumActiveFactors() * fb->ResidualsSize());
  }
  return sizes;
}

}  // namespace

SolutionGradient::SolutionGradient(Minimizer &minimizer, const SolutionGradientOptions &options)
    : options_(options) {
  if (auto *al = dynamic_cast<AugmentedLagrangianMinimizer *>(&minimizer)) {
    linearize_ = [al](cudaStream_t stream, const Problem &problem) {
      return internal::LinearizeAtSolution(*al, stream, problem);
    };
  } else if (auto *gn_lm = dynamic_cast<internal::UnconstrainedMinimizer *>(&minimizer)) {
    linearize_ = [gn_lm](cudaStream_t stream, const Problem &problem) {
      return internal::LinearizeAtSolution(*gn_lm, stream, problem, {});
    };
  } else {
    throw std::invalid_argument(
        "SolutionGradient: the minimizer has no backward pass (got another minimizer, expected "
        "GaussNewtonMinimizer, LevenbergMarquardtMinimizer or AugmentedLagrangianMinimizer). "
        "Fix: solve with one of those to differentiate the solution.");
  }
  if (!std::isfinite(options.damping) || options.damping < 0.f) {
    throw std::invalid_argument("SolutionGradient: invalid damping (got " +
                                std::to_string(options.damping) +
                                ", expected a finite value >= 0). Fix: pass 0, or a small "
                                "positive value for a singular system.");
  }
}

void SolutionGradient::Initialize(cudaStream_t stream, const Problem &problem) {
  const auto &state_batches = problem.GetStateBatches();
  if (state_batches.size() > static_cast<size_t>(kMaxBatches)) {
    throw std::invalid_argument("SolutionGradient::Initialize: at most " +
                                std::to_string(kMaxBatches) + " state batches are supported (got " +
                                std::to_string(state_batches.size()) +
                                "). Fix: merge state batches of the same type.");
  }
  problem_ = nullptr;  // set up only once the setup below completes
  column_offsets_.resize(state_batches.size());
  solution_cotangents_.resize(state_batches.size());
  constant_gradients_.resize(state_batches.size());
  adjoints_.resize(state_batches.size());
  int num_columns = 0;
  for (size_t k = 0; k < state_batches.size(); ++k) {
    const StateBatch *batch = state_batches[k];
    const size_t floats = batch->NumActiveStates() * batch->TangentSize();
    solution_cotangents_[k].resize(floats);
    constant_gradients_[k].resize(floats);
    adjoints_[k].resize(floats);
    THROW_ON_CUDA_ERROR(
        cudaMemsetAsync(solution_cotangents_[k].data(), 0, floats * sizeof(float), stream));
    ComputeStateColumnOffsets(stream, num_columns, batch, column_offsets_[k]);
    num_columns += static_cast<int>((batch->NumActiveStates() - batch->NumConstStates()) *
                                    batch->TangentSize());
  }
  size_t raw = 0, workspace = 0, factors = 0;
  const auto &residual_batches = problem.GetResidualBatches();
  residual_cotangents_.resize(residual_batches.size());
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    const FactorBatch *fb = residual_batches[i].GetFactorBatch();
    residual_cotangents_[i].resize(fb->NumActiveFactors() * fb->ResidualsSize());
    if (fb->StateSizes().size() > static_cast<size_t>(kMaxSlots)) {
      throw std::invalid_argument("SolutionGradient::Initialize: factors of at most " +
                                  std::to_string(kMaxSlots) + " state slots are supported (got " +
                                  std::to_string(fb->StateSizes().size()) + ").");
    }
    raw = std::max(raw, fb->NumActiveFactors() * fb->ResidualsSize());
    factors = std::max(factors, fb->NumActiveFactors());
    workspace = std::max(workspace, ResidualBatchWorkspaceNumFloats(fb->NumActiveFactors()));
  }
  raw_residuals_.resize(raw);
  skipped_.resize(factors);
  workspace_.resize(workspace);
  const size_t num_problems = problem.NumProblems();
  lambda_squared_.resize(num_problems);
  status_.resize(num_problems);
  h_status_.resize(num_problems);
  damping_.resize(static_cast<size_t>(num_columns));
  sizes_ = Sizes(problem);
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  problem_ = &problem;
}

bool SolutionGradient::SizesMatch() const {
  return problem_ != nullptr && Sizes(*problem_) == sizes_;
}

BackwardSummary SolutionGradient::Backward(cudaStream_t stream, const Problem &problem) {
  const auto start = std::chrono::steady_clock::now();
  if (problem_ != &problem) {
    throw std::invalid_argument(
        "SolutionGradient::Backward: the problem is not the one of Initialize() (got another "
        "problem, expected the one set up). Fix: call Initialize(stream, problem) first.");
  }
  if (!SizesMatch()) {
    throw std::invalid_argument(
        "SolutionGradient::Backward: the problem's sizes (active or constant states, factors) "
        "changed since Initialize() (got other sizes, expected those set up). Fix: call "
        "Initialize(stream, problem) again.");
  }
  internal::SolutionLinearization at = linearize_(stream, problem);
  BackwardSummary summary;
  if (at.no_free_states) {
    // Nothing depends on the solution's free part: every output is zero (asynchronous).
    for (auto *buffers : {&residual_cotangents_, &constant_gradients_, &adjoints_}) {
      for (auto &b : *buffers) {
        THROW_ON_CUDA_ERROR(cudaMemsetAsync(b.data(), 0, b.size() * sizeof(float), stream));
      }
    }
    const int num_problems = static_cast<int>(status_.size());
    FillStatusKernel<<<Blocks(num_problems), kThreads, 0, stream>>>(
        num_problems, static_cast<int>(BackwardStatus::kNoFreeStates), status_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    summary.status = BackwardStatus::kNoFreeStates;
    summary.num_problems_by_status.assign(kNumBackwardStatuses, 0);
    summary.num_problems_by_status[static_cast<int>(BackwardStatus::kNoFreeStates)] =
        problem.NumProblems();
    summary.message = "Nothing to differentiate: every state is constant.";
  } else {
    if (at.rhs->size() != damping_.size()) {
      throw std::invalid_argument(
          "SolutionGradient::Backward: the problem's free states changed since Initialize() (got " +
          std::to_string(at.rhs->size()) + " free columns, expected " +
          std::to_string(damping_.size()) + "). Fix: call Initialize(stream, problem) again.");
    }
    Solve(stream, at);
    Propagate(stream, problem, at);
    summary = Summarize(stream, at.real_time);
  }
  summary.time_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return summary;
}

void SolutionGradient::Solve(cudaStream_t stream, internal::SolutionLinearization &at) {
  LinearSystem &system = *at.system;
  SystemModifications modifications = *at.modifications;  // scale and mask of the solve
  dvector<float> &rhs = *at.rhs;
  dvector<float> &lambda = *at.step;
  // rhs = S x̄ over the free columns, zero where the mask holds a column.
  THROW_ON_CUDA_ERROR(cudaMemsetAsync(rhs.data(), 0, rhs.size() * sizeof(float), stream));
  for (size_t k = 0; k < solution_cotangents_.size(); ++k) {
    const size_t n = solution_cotangents_[k].size();
    const int count = static_cast<int>(column_offsets_[k].size());
    if (n == 0 || count == 0) continue;
    GatherCotangentKernel<<<Blocks(n), kThreads, 0, stream>>>(
        count, static_cast<int>(n / count), column_offsets_[k].data(),
        solution_cotangents_[k].data(), rhs.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  if (modifications.column_scale != nullptr) {
    ElementwiseMultiplyInPlace(stream, rhs.data(), modifications.column_scale->data(), rhs.size());
  }
  if (modifications.mask != nullptr) {
    ElementwiseMultiplyInPlace(stream, rhs.data(), modifications.mask->data(), rhs.size());
  }
  modifications.damping = nullptr;
  modifications.row_active = nullptr;  // every subproblem's adjoint
  modifications.constraint_term = false;
  if (options_.damping > 0.f) {
    // μ diag(S H S) = μ S² diag(H).
    system.HessianDiagonal(stream, damping_);
    if (modifications.column_scale != nullptr) {
      ElementwiseMultiplyInPlace(stream, damping_.data(), modifications.column_scale->data(),
                                 damping_.size());
      ElementwiseMultiplyInPlace(stream, damping_.data(), modifications.column_scale->data(),
                                 damping_.size());
    }
    ScaleKernel<<<Blocks(damping_.size()), kThreads, 0, stream>>>(damping_.size(), options_.damping,
                                                                  damping_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
    modifications.damping = &damping_;
  }
  // Solve() also writes λ after a failure (here or in Factorize()): non-finite in the failed
  // subproblems, valid in the others. StatusKernel reads the failures from λ.
  system.Factorize(stream, modifications);
  system.Solve(stream, rhs, lambda);
  if (modifications.column_scale != nullptr) {
    ElementwiseMultiplyInPlace(stream, lambda.data(), modifications.column_scale->data(),
                               lambda.size());
  }
  ProblemPartition &partition = *at.partition;
  partition.SumRows(stream, lambda.data(), nullptr, nullptr, lambda_squared_.data());
  const int num_problems = static_cast<int>(status_.size());
  StatusKernel<<<Blocks(num_problems), kThreads, 0, stream>>>(
      num_problems, at.termination, lambda_squared_.data(), status_.data());
  ZeroSingularRowsKernel<<<Blocks(lambda.size()), kThreads, 0, stream>>>(
      lambda.size(), partition.RowProblem(), status_.data(), lambda.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

void SolutionGradient::Propagate(cudaStream_t stream, const Problem &problem,
                                 const internal::SolutionLinearization &at) {
  const MinimizerState &state = *at.state;
  const auto &state_batches = problem.GetStateBatches();
  for (size_t k = 0; k < adjoints_.size(); ++k) {
    const size_t n = adjoints_[k].size();
    const int count = static_cast<int>(column_offsets_[k].size());
    if (n == 0 || count == 0) continue;
    ScatterAdjointKernel<<<Blocks(n), kThreads, 0, stream>>>(count, static_cast<int>(n / count),
                                                             column_offsets_[k].data(),
                                                             at.step->data(), adjoints_[k].data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  BatchTable table{};
  table.num_batches = static_cast<int>(state_batches.size());
  for (size_t k = 0; k < state_batches.size(); ++k) {
    dvector<float> &gradient = constant_gradients_[k];
    THROW_ON_CUDA_ERROR(
        cudaMemsetAsync(gradient.data(), 0, gradient.size() * sizeof(float), stream));
    table.batch[k] = {state.GetStates()[k].data(),
                      static_cast<int>(state_batches[k]->NumActiveStates()),
                      static_cast<int>(state_batches[k]->AmbientSize()), column_offsets_[k].data(),
                      gradient.data()};
  }
  const float *jacobians = at.jacobians;
  const auto &residual_batches = problem.GetResidualBatches();
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    const ResidualBatch &rb = residual_batches[i];
    const FactorBatch &fb = *rb.GetFactorBatch();
    const SlotTable slots = Slots(fb);
    const int num_columns =
        slots.num_slots > 0 ? slots.column[slots.num_slots - 1] + slots.tangent[slots.num_slots - 1]
                            : 0;
    const int m = static_cast<int>(fb.ResidualsSize());
    const int n = static_cast<int>(fb.NumActiveFactors());
    float *rbar = residual_cotangents_[i].data();
    float *const *pointers = state.GetStatePointers()[i].data();
    if (n > 0) {
      const int *order = at.system->Layout().evaluation_order[i];
      ItemGradientKernel<<<Blocks(n), kThreads, 0, stream>>>(
          n, m, num_columns, order, pointers, slots, table, at.step->data(),
          at.partition->RowProblem(), status_.data(), jacobians, rbar, skipped_.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
      bool pulled_back = false;
      // r̄ of the rows the system holds -> r̄ of the batch's raw residuals.
      if (const auto *con = dynamic_cast<const ConstraintFactorBatchBase *>(&fb)) {
        CheckEvaluate(con->PullBackCotangents(rbar, pointers, raw_residuals_.data(), stream), i);
        pulled_back = true;
      } else if (rb.GetLossFunction() != nullptr) {
        CheckEvaluate(fb.Evaluate(raw_residuals_.data(), nullptr, pointers, stream), i);
        rb.PullBackCotangents(stream, workspace_.data(), raw_residuals_.data(), rbar);
        pulled_back = true;
      }
      if (pulled_back) {
        ZeroSkippedFactorsKernel<<<Blocks(static_cast<size_t>(n) * m), kThreads, 0, stream>>>(
            n, m, skipped_.data(), rbar);
        THROW_ON_CUDA_ERROR(cudaGetLastError());
      }
    }
    jacobians += static_cast<size_t>(n) * m * num_columns;
  }
}

float *SolutionGradient::SolutionCotangents(size_t k) { return solution_cotangents_.at(k).data(); }

const float *SolutionGradient::ConstantStateGradients(size_t k) const {
  return constant_gradients_.at(k).data();
}

const float *SolutionGradient::Adjoints(size_t k) const { return adjoints_.at(k).data(); }

const float *SolutionGradient::ResidualCotangents(size_t i) const {
  return residual_cotangents_.at(i).data();
}

BackwardSummary SolutionGradient::Summarize(cudaStream_t stream, bool real_time) {
  BackwardSummary summary;
  if (real_time) {
    summary.message = "Real-time backward pass: statuses were not read back.";
    return summary;
  }
  THROW_ON_CUDA_ERROR(cudaMemcpyAsync(h_status_.data(), status_.data(),
                                      status_.size() * sizeof(int), cudaMemcpyDeviceToHost,
                                      stream));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  summary.num_problems_by_status.assign(kNumBackwardStatuses, 0);
  for (size_t p = 0; p < status_.size(); ++p) {
    const int s = h_status_[p];
    summary.num_problems_by_status[s]++;
    if (s > static_cast<int>(summary.status)) summary.status = static_cast<BackwardStatus>(s);
  }
  summary.message = Describe(summary);
  return summary;
}

}  // namespace cunls
