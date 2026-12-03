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
#include "cunls/minimizer/factor_states.h"
#include "cunls/minimizer/problem.h"
#include "cunls/minimizer/problem_partition.h"
#include "cunls/minimizer/stage_block_system.h"
#include "cunls/state/state_batch_ops.h"

namespace cunls {
namespace {

constexpr int kThreads = 256;
constexpr int kWarp = 32;
/** Shared memory of one block of the assembly kernel (one factor per warp). */
constexpr size_t kAssemblySharedBytes = 48 * 1024;
/** State slots of one factor (a kernel parameter). */
constexpr int kMaxSlots = 16;

unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

/** A factor batch's slots and the states' columns, as the column kernel reads them. */
struct SlotTable {
  int tangent[kMaxSlots];
  int num_slots;
  const int *column_offset[internal::kMaxLocatedStateBatches];  ///< Per state batch, -1 constant.
};

/**
 * Per factor f and Jacobian column c (slot b, component j): the reduced column
 * of the state's component and its stage slot (-1 for a constant state); and
 * an error flag if two of the factor's columns are in different subproblems
 * or in stages that are not adjacent.
 */
__global__ void ColumnKernel(int num_factors, int num_columns, const int2 *states,
                             const __grid_constant__ SlotTable slots, const int *column_slot,
                             int stage_size, int num_stages, int *index, int *slot, int *error) {
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= num_factors) return;
  int c = 0, lo = INT_MAX, hi = -1, problem = -1;
  for (int b = 0; b < slots.num_slots; ++b) {
    const int2 at = states[static_cast<size_t>(f) * slots.num_slots + b];
    const int base = at.x >= 0 ? slots.column_offset[at.x][at.y] : -1;
    for (int j = 0; j < slots.tangent[b]; ++j, ++c) {
      const int column = base >= 0 ? base + j : -1;
      const int s = column >= 0 ? column_slot[column] : -1;
      index[static_cast<size_t>(f) * num_columns + c] = column;
      slot[static_cast<size_t>(f) * num_columns + c] = s;
      if (s < 0) continue;
      const int pk = s / stage_size;
      const int p = pk / num_stages, k = pk % num_stages;
      if (problem >= 0 && p != problem) atomicOr(error, 1);
      problem = p;
      lo = min(lo, k);
      hi = max(hi, k);
    }
  }
  if (hi - lo > 1) atomicOr(error, 2);
}

/**
 * One factor per warp: its Jacobian (m x n, row-major) and residuals in shared
 * memory, then rhs -= Jᵀr per free column and H_f = JᵀJ added into the stage
 * blocks, one upper-triangle pair per lane at a time.
 */
__global__ void AssembleKernel(int num_factors, int m, int n, const float *__restrict__ jacobians,
                               const float *__restrict__ residuals, const int *__restrict__ index,
                               const int *__restrict__ slot, int stage_size, size_t c_offset,
                               float *hessian, float *rhs) {
  extern __shared__ float shared[];
  const int warps = blockDim.x / kWarp;
  const int w = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
  const int f = blockIdx.x * warps + w;
  if (f >= num_factors) return;
  float *J = shared + static_cast<size_t>(w) * (m * n + m);
  float *r = J + m * n;
  const float *Jf = jacobians + static_cast<size_t>(f) * m * n;
  for (int i = lane; i < m * n; i += kWarp) J[i] = Jf[i];
  for (int i = lane; i < m; i += kWarp) r[i] = residuals[static_cast<size_t>(f) * m + i];
  __syncwarp();
  const int *col = index + static_cast<size_t>(f) * n;
  const int *sl = slot + static_cast<size_t>(f) * n;
  for (int a = lane; a < n; a += kWarp) {
    if (col[a] < 0) continue;
    float g = 0.f;
    for (int i = 0; i < m; ++i) g += J[i * n + a] * r[i];
    atomicAdd(rhs + col[a], -g);
  }
  const size_t mm = static_cast<size_t>(stage_size) * stage_size;
  for (int a = 0; a < n; ++a) {
    const int sa = sl[a];
    if (sa < 0) continue;
    const int pka = sa / stage_size, oa = sa % stage_size;
    for (int b = a + lane; b < n; b += kWarp) {
      const int sb = sl[b];
      if (sb < 0) continue;
      float h = 0.f;
      for (int i = 0; i < m; ++i) h += J[i * n + a] * J[i * n + b];
      const int pkb = sb / stage_size, ob = sb % stage_size;
      if (pka == pkb) {
        atomicAdd(hessian + pka * mm + oa * stage_size + ob, h);
        if (a != b) atomicAdd(hessian + pka * mm + ob * stage_size + oa, h);
      } else if (pkb == pka + 1) {
        atomicAdd(hessian + c_offset + pka * mm + oa * stage_size + ob, h);
      } else {  // pka == pkb + 1 (checked at Initialize)
        atomicAdd(hessian + c_offset + pkb * mm + ob * stage_size + oa, h);
      }
    }
  }
}

/**
 * The working matrix in the solver's blocks: S H S + diag(damping), masked
 * columns held (zero row and column, positive diagonal); padding and the C
 * blocks past a subproblem's last stage are zero. One entry per thread.
 */
__global__ void WorkingMatrixKernel(size_t c_offset, int num_stages, int stage_size,
                                    const int *__restrict__ slot_column,
                                    const float *__restrict__ hessian,
                                    const float *__restrict__ scale,
                                    const float *__restrict__ damping,
                                    const float *__restrict__ mask, float *__restrict__ out) {
  const size_t e = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (e >= 2 * c_offset) return;
  const bool upper = e >= c_offset;  // a C block (stage k with k + 1)
  const size_t local = upper ? e - c_offset : e;
  const size_t mm = static_cast<size_t>(stage_size) * stage_size;
  const int pk = static_cast<int>(local / mm);
  const int i = static_cast<int>((local % mm) / stage_size);
  const int j = static_cast<int>(local % stage_size);
  const int row = slot_column[pk * stage_size + i];
  int column = -1;
  if (!upper) {
    column = slot_column[pk * stage_size + j];
  } else if (pk % num_stages < num_stages - 1) {
    column = slot_column[(pk + 1) * stage_size + j];
  }
  if (row < 0 || column < 0) {
    out[e] = 0.f;
    return;
  }
  float v = hessian[e];
  if (scale != nullptr) v *= scale[row] * scale[column];
  const bool diagonal = !upper && i == j;
  if (diagonal && damping != nullptr) v += damping[row];
  if (mask != nullptr && (mask[row] == 0.f || mask[column] == 0.f)) {
    v = diagonal ? (v > 0.f ? v : 1.f) : 0.f;
  }
  out[e] = v;
}

/** diagonal[c] = H_cc, from the D blocks. */
__global__ void DiagonalKernel(size_t num_columns, int stage_size, const int *column_slot,
                               const float *hessian, float *diagonal) {
  const size_t c = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (c >= num_columns) return;
  const int s = column_slot[c];
  const int pk = s / stage_size, i = s % stage_size;
  diagonal[c] = hessian[(static_cast<size_t>(pk) * stage_size + i) * stage_size + i];
}

/** y = H δ row by row: D_k δ_k + C_k δ_{k+1} + C_{k-1}ᵀ δ_{k-1}. */
__global__ void MultiplyKernel(size_t num_columns, size_t c_offset, int num_stages, int stage_size,
                               const int *column_slot, const int *slot_column, const float *hessian,
                               const float *x, float *y) {
  const size_t c = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (c >= num_columns) return;
  const int m = stage_size;
  const size_t mm = static_cast<size_t>(m) * m;
  const int s = column_slot[c];
  const int pk = s / m, i = s % m, k = pk % num_stages;
  const float *D = hessian + pk * mm + static_cast<size_t>(i) * m;
  float sum = 0.f;
  for (int j = 0; j < m; ++j) {
    const int col = slot_column[pk * m + j];
    if (col >= 0) sum += D[j] * x[col];
  }
  if (k < num_stages - 1) {
    const float *C = hessian + c_offset + pk * mm + static_cast<size_t>(i) * m;
    for (int j = 0; j < m; ++j) {
      const int col = slot_column[(pk + 1) * m + j];
      if (col >= 0) sum += C[j] * x[col];
    }
  }
  if (k > 0) {
    const float *C = hessian + c_offset + (pk - 1) * mm + i;  // column i of C_{k-1}
    for (int j = 0; j < m; ++j) {
      const int col = slot_column[(pk - 1) * m + j];
      if (col >= 0) sum += C[static_cast<size_t>(j) * m] * x[col];
    }
  }
  y[c] = sum;
}

}  // namespace

StageBlockSystem::StageBlockSystem(bool check_failures) {
  if (!check_failures) solver_.DisableSafetyChecks();
}

void StageBlockSystem::Initialize(cudaStream_t stream, const Problem &problem, int num_cols,
                                  const std::vector<bool> &) {
  const std::string error = StageLayout::Build(stream, problem, static_cast<size_t>(num_cols),
                                               BlockTridiagonalSolver::kMaxStageSize, &layout_);
  if (!error.empty()) {
    throw std::invalid_argument("BlockTridiagonal linear solver: " + error +
                                ". Fix: give every state a stage (Problem::SetStateStages) with "
                                "factors coupling only the same or adjacent stages of one "
                                "subproblem, or choose another sparse_linear_solver_type.");
  }
  solver_.Initialize(stream, layout_);
  const int m = layout_.stage_size;
  std::vector<int> slot_column(layout_.VectorFloats(), -1);
  for (size_t c = 0; c < layout_.column_slot.size(); ++c) {
    slot_column[layout_.column_slot[c]] = static_cast<int>(c);
  }
  slot_column_ = dvector<int>(slot_column);
  column_slot_ = dvector<int>(layout_.column_slot);
  hessian_.resize(2 * layout_.BlockFloats());
  hessian_step_.resize(static_cast<size_t>(num_cols));

  // Every factor column's reduced column and stage slot, located once.
  const auto &state_batches = problem.GetStateBatches();
  std::vector<dvector<int>> column_offsets(state_batches.size());
  int first_column = 0;
  for (size_t k = 0; k < state_batches.size(); ++k) {
    ComputeStateColumnOffsets(stream, first_column, state_batches[k], column_offsets[k]);
    first_column += static_cast<int>(
        (state_batches[k]->NumActiveStates() - state_batches[k]->NumConstStates()) *
        state_batches[k]->TangentSize());
  }
  const std::vector<dvector<int2>> states = internal::LocateFactorStates(stream, problem);
  dvector<int> error_flag(std::vector<int>{0});
  const auto &residual_batches = problem.GetResidualBatches();
  batches_.clear();
  batches_.resize(residual_batches.size());
  jacobian_values_size_ = 0;
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    const FactorBatch *fb = residual_batches[i].GetFactorBatch();
    const auto sizes = fb->StateSizes();
    if (sizes.size() > static_cast<size_t>(kMaxSlots)) {
      throw std::invalid_argument("BlockTridiagonal linear solver: factors of at most " +
                                  std::to_string(kMaxSlots) + " state slots are supported.");
    }
    Batch &batch = batches_[i];
    batch.num_factors = static_cast<int>(fb->NumActiveFactors());
    batch.num_rows = static_cast<int>(fb->ResidualsSize());
    batch.num_columns = static_cast<int>(std::accumulate(sizes.begin(), sizes.end(), size_t{0}));
    const size_t entries = static_cast<size_t>(batch.num_factors) * batch.num_columns;
    batch.column_index.resize(entries);
    batch.column_slot.resize(entries);
    jacobian_values_size_ += entries * batch.num_rows;
    const size_t floats_per_warp = static_cast<size_t>(batch.num_rows) * (batch.num_columns + 1);
    if (floats_per_warp * sizeof(float) > kAssemblySharedBytes) {
      throw std::invalid_argument("BlockTridiagonal linear solver: a factor of " +
                                  std::to_string(batch.num_rows) + " x " +
                                  std::to_string(batch.num_columns) +
                                  " Jacobian entries exceeds the assembly's shared memory.");
    }
    if (batch.num_factors == 0) continue;
    SlotTable slots{};
    slots.num_slots = static_cast<int>(sizes.size());
    for (size_t b = 0; b < sizes.size(); ++b) slots.tangent[b] = static_cast<int>(sizes[b]);
    for (size_t k = 0; k < column_offsets.size(); ++k) {
      slots.column_offset[k] = column_offsets[k].data();
    }
    ColumnKernel<<<Blocks(batch.num_factors), kThreads, 0, stream>>>(
        batch.num_factors, batch.num_columns, states[i].data(), slots, column_slot_.data(), m,
        layout_.num_stages, batch.column_index.data(), batch.column_slot.data(), error_flag.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  int flag = 0;
  THROW_ON_CUDA_ERROR(
      cudaMemcpyAsync(&flag, error_flag.data(), sizeof(int), cudaMemcpyDeviceToHost, stream));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  if (flag != 0) {
    throw std::invalid_argument(
        std::string("BlockTridiagonal linear solver: a factor couples ") +
        ((flag & 1) ? "two subproblems" : "stages that are not adjacent") +
        ". Fix: give the states stages so that every factor reads the same or adjacent stages "
        "of one subproblem (Problem::SetStateStages, SetProblemPartition).");
  }
}

void StageBlockSystem::Assemble(cudaStream_t stream, const Problem &, const float *jacobians,
                                const float *residuals, dvector<float> &rhs) {
  const size_t num_columns = column_slot_.size();
  if (rhs.size() != num_columns) rhs.resize(num_columns);
  THROW_ON_CUDA_ERROR(cudaMemsetAsync(rhs.data(), 0, num_columns * sizeof(float), stream));
  THROW_ON_CUDA_ERROR(cudaMemsetAsync(hessian_.data(), 0, hessian_.size() * sizeof(float), stream));
  for (const Batch &batch : batches_) {
    const size_t values = static_cast<size_t>(batch.num_factors) * batch.num_rows;
    if (batch.num_factors > 0) {
      const size_t per_warp = static_cast<size_t>(batch.num_rows) * (batch.num_columns + 1);
      const int warps = static_cast<int>(
          std::clamp<size_t>(kAssemblySharedBytes / (per_warp * sizeof(float)), 1, 8));
      const unsigned grid = static_cast<unsigned>((batch.num_factors + warps - 1) / warps);
      AssembleKernel<<<grid, warps * kWarp, warps * per_warp * sizeof(float), stream>>>(
          batch.num_factors, batch.num_rows, batch.num_columns, jacobians, residuals,
          batch.column_index.data(), batch.column_slot.data(), layout_.stage_size,
          layout_.BlockFloats(), hessian_.data(), rhs.data());
      THROW_ON_CUDA_ERROR(cudaGetLastError());
    }
    jacobians += values * batch.num_columns;
    residuals += values;
  }
}

void StageBlockSystem::ExtractHessianDiagonal(cudaStream_t stream, dvector<float> &diagonal) const {
  const size_t n = column_slot_.size();
  if (diagonal.size() != n) diagonal.resize(n);
  if (n == 0) return;
  DiagonalKernel<<<Blocks(n), kThreads, 0, stream>>>(n, layout_.stage_size, column_slot_.data(),
                                                     hessian_.data(), diagonal.data());
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

bool StageBlockSystem::PrepareSolver(cudaStream_t, const Problem &, const dvector<float> &rhs,
                                     dvector<float> &step) {
  return rhs.size() == column_slot_.size() && step.size() == column_slot_.size();
}

bool StageBlockSystem::Solve(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &step) {
  const size_t c_offset = layout_.BlockFloats();
  if (c_offset > 0) {
    const auto data = [](const dvector<float> *v) { return v != nullptr ? v->data() : nullptr; };
    WorkingMatrixKernel<<<Blocks(2 * c_offset), kThreads, 0, stream>>>(
        c_offset, layout_.num_stages, layout_.stage_size, slot_column_.data(), hessian_.data(),
        data(ColumnScale()), data(Damping()), data(Mask()), solver_.StageBlocks());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  return solver_.SolveStoredMatrix(stream, rhs, step);
}

void StageBlockSystem::StepCurvature(cudaStream_t stream, const dvector<float> &step,
                                     ProblemPartition &partition, float *out) const {
  const size_t n = column_slot_.size();
  if (n > 0) {
    MultiplyKernel<<<Blocks(n), kThreads, 0, stream>>>(
        n, layout_.BlockFloats(), layout_.num_stages, layout_.stage_size, column_slot_.data(),
        slot_column_.data(), hessian_.data(), step.data(), hessian_step_.data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  partition.SumRows(stream, step.data(), hessian_step_.data(), nullptr, out);
}

}  // namespace cunls
