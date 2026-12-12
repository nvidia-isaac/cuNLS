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

#include "cunls/linear_solver/cudss_sparse_linear_solver.h"

#include <cudss.h>

#include <cassert>

#include "cunls/common/cudss_dynamic.h"
#include "cunls/common/cudss_helper.h"
#include "cunls/common/log.h"

namespace cunls {
namespace {

/** @brief cuDSS's default reordering (CUDSS_ALG_DEFAULT before cuDSS 0.8). */
int DefaultOrdering() {
#ifdef CUNLS_CUDSS_NEW_API
  return static_cast<int>(CUDSS_REORDERING_ALG_DEFAULT);
#else
  return static_cast<int>(CUDSS_ALG_DEFAULT);
#endif
}

}  // namespace

/** @copydoc cuDSSLinearSolver::cuDSSLinearSolver */
cuDSSLinearSolver::cuDSSLinearSolver(cuDSSLinearSolverOptions options)
    : options_(options), cudss_config_(DefaultOrdering(), options.nthreads) {}

bool cuDSSLinearSolver::Analyze(cudaStream_t stream, const Problem & /*problem*/,
                                const SparsityPattern &pattern) {
  if (pattern.csr == nullptr) {
    LogError(
        "cuDSSLinearSolver::Analyze: cuDSS reads a scalar CSR pattern (got a BSR or no "
        "pattern)");
    return false;
  }
  const CSRSparseMatrix &csr = *pattern.csr;
  auto dss_handle = static_cast<cudssHandle_t>(Handle(stream));
  if (cudss_data_.GetData(dss_handle) == nullptr) {
    LogError("cuDSSLinearSolver::Analyze: cuDSS could not create its data object");
    return false;
  }
  if (options_.nthreads > 1 && !options_.threading_lib_path.empty()) {
    THROW_ON_CUDSS_ERROR(
        GetCudssApi().SetThreadingLayer(dss_handle, options_.threading_lib_path.c_str()));
  }
  pattern_ = &csr;
  values_.resize(csr.values.size());
  scratch_.resize(csr.NumRows());
  if (values_.size() > 0) {
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(values_.data(), 0, values_.size() * sizeof(float), stream));
  }
  // Symbolic analysis only: each Factorize() factors the current values.
  if (csr.NumRows() > 0) {
    Execute(stream, CUDSS_PHASE_ANALYSIS, scratch_, scratch_);
  }
  return true;
}

void *cuDSSLinearSolver::Handle(cudaStream_t stream) {
  void *handle = cudss_handle_.GetHandle(stream);
  // cudss_handle_ keeps one handle (rebound on a stream change): attach the pool once.
  if (!pool_attached_) {
    SetcuDSSDeviceMemHandler(handle, device_mem_pool_);
    pool_attached_ = true;
  }
  return handle;
}

SolverMatrixStorage cuDSSLinearSolver::MatrixStorage(cudaStream_t) { return {values_.data()}; }

void cuDSSLinearSolver::Execute(cudaStream_t stream, int phase, const dvector<float> &rhs,
                                dvector<float> &x) {
  auto dss_handle = static_cast<cudssHandle_t>(Handle(stream));
  auto cudss_data = reinterpret_cast<cudssData_t>(cudss_data_.GetData(dss_handle));
  cuDSSDescription m_desc(*pattern_, values_.data());
  cuDSSDescription rhs_desc(rhs);
  cuDSSDescription x_desc(x);
  cudssConfig_t cfg = reinterpret_cast<cudssConfig_t>(cudss_config_.GetData());
  THROW_ON_CUDSS_ERROR(
      GetCudssApi().Execute(dss_handle, static_cast<cudssPhase_t>(phase), cfg, cudss_data,
                            reinterpret_cast<cudssMatrix_t>(m_desc.GetDescription()),
                            reinterpret_cast<cudssMatrix_t>(x_desc.GetDescription()),
                            reinterpret_cast<cudssMatrix_t>(rhs_desc.GetDescription())));
}

bool cuDSSLinearSolver::Factorize(cudaStream_t stream, const int * /*row_active*/) {
  if (pattern_ == nullptr) {
    LogError("cuDSSLinearSolver::Factorize: no pattern. Fix: call Analyze() first.");
    return false;
  }
  if (pattern_->NumRows() > 0) {
    Execute(stream, CUDSS_PHASE_FACTORIZATION, scratch_, scratch_);
  }
  return true;
}

bool cuDSSLinearSolver::Solve(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &x) {
  if (pattern_ == nullptr) {
    LogError("cuDSSLinearSolver::Solve: no pattern. Fix: call Analyze() and Factorize() first.");
    return false;
  }
  if (pattern_->NumRows() != rhs.size() || pattern_->NumRows() != x.size()) {
    LogError(
        "cuDSSLinearSolver::Solve: rhs / x size does not match the system (got {} / {}, "
        "expected {})",
        rhs.size(), x.size(), pattern_->NumRows());
    return false;
  }
  if (rhs.size() > 0) {
    Execute(stream, CUDSS_PHASE_SOLVE, rhs, x);
  }
  return true;
}

}  // namespace cunls
