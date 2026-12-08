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
#include "cunls/common/log.h"
#include "cunls/linear_solver/block_sparse_cholesky_solver.h"
#include "cunls/linear_solver/sparse_cholesky.cuh"

namespace cunls {
BlockSparseCholeskySolver::BlockSparseCholeskySolver() : failure_host_(1) {}

bool BlockSparseCholeskySolver::Initialize(cudaStream_t stream, const Problem & /*problem*/,
                                           const CSRSparseMatrix &spd_matrix,
                                           const dvector<float> &rhs, dvector<float> &result) {
  const size_t n = spd_matrix.NumRows();
  if (rhs.size() != n || result.size() != n) {
    LogError("BlockSparseCholeskySolver: matrix size {} does not match rhs {} / result {}", n,
             rhs.size(), result.size());
    return false;
  }
  // Drop the previous factorization first: it points into workspace_ and plan_, which the
  // analysis and resize below replace. If either throws, the solver holds no stale view.
  cholesky_ = {};
  plan_ = {};
  const cunls::kernels::CsrPattern pattern{
      static_cast<int>(n), static_cast<int64_t>(spd_matrix.col_ids.size()),
      spd_matrix.row_offsets.data(), spd_matrix.col_ids.data()};
  {
    dvector<char> scratch(cunls::kernels::AnalysisScratchBytes(pattern));
    THROW_ON_KERNEL_ERROR(cunls::kernels::AnalyzeSparseCholesky(pattern, scratch.data(),
                                                                scratch.size(), stream, &plan_));
  }
  workspace_.resize(plan_.WorkspaceBytes(pattern.nnz));
  THROW_ON_KERNEL_ERROR(cunls::kernels::SparseCholesky::Create(
      plan_, pattern, workspace_.data(), workspace_.size(), stream, &cholesky_));
  const auto &plan = plan_.Detail();
  LogMessage(
      "BlockSparseCholesky: n {}, {} supervariables, {} ordering, {} supernodes, {} panels ({} "
      "small), {} levels, {} launches, factor {:.2f} M entries, relative map {:.2f} M entries, "
      "{:.3f} GFLOP",
      n, plan.num_supervariables, plan.ordering, plan.num_supernodes, plan.panels.size(),
      plan.num_small_panels, plan.num_levels, plan.program.size(), plan.factor_size / 1e6,
      plan.relmap_size / 1e6, plan.flops / 1e9);
  return true;
}

SolverMatrixStorage BlockSparseCholeskySolver::MatrixStorage() {
  return {cholesky_.FactorValues(), cholesky_.EntryMap(), cholesky_.EntryMap64()};
}

void BlockSparseCholeskySolver::ClearMatrixStorage(cudaStream_t stream) {
  THROW_ON_KERNEL_ERROR(cholesky_.Clear(stream));
}

bool BlockSparseCholeskySolver::SolveStoredMatrix(cudaStream_t stream, const dvector<float> &rhs,
                                                  dvector<float> &result) {
  if (plan_.Size() == 0) {
    // Empty system, or no successful Initialize (a failed one leaves no plan).
    if (rhs.empty()) {
      return true;
    }
    LogError("BlockSparseCholeskySolver: Solve without a successful Initialize (rhs size {})",
             rhs.size());
    return false;
  }
  if (safety_checks_) {
    THROW_ON_KERNEL_ERROR(cholesky_.ResetFailure(stream));
  }
  THROW_ON_KERNEL_ERROR(cholesky_.FactorAndSolve(rhs.data(), result.data(), stream, row_active_));
  if (safety_checks_) {
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(failure_host_.data(), cholesky_.Failure(), sizeof(int),
                                        cudaMemcpyDeviceToHost, stream));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
    if (failure_host_[0] != 0) {
      LogError("BlockSparseCholeskySolver: the matrix is not positive definite");
      return false;
    }
  }
  return true;
}

}  // namespace cunls
