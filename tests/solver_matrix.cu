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

/**
 * @file solver_matrix.cu
 * @brief Writes a whole matrix into a solver's storage, for tests only.
 */

#include <cstdint>

#include "cunls/common/helper.h"
#include "tests/solver_matrix.h"

namespace cunls {
namespace test_utils {
namespace {

constexpr int kThreads = 256;

/** storage[slot(e)] = values[e], slot(e) = e without a map, skipping slot -1. */
template <typename Slot>
__global__ void CopyKernel(size_t n, const float *values, const Slot *slot, float *storage) {
  const size_t e = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (e >= n) {
    return;
  }
  const Slot target = slot != nullptr ? slot[e] : static_cast<Slot>(e);
  if (target >= 0) {
    storage[target] = values[e];
  }
}

void Write(cudaStream_t stream, SparseLinearSolver &solver, const dvector<float> &values) {
  const SolverMatrixStorage storage = solver.MatrixStorage(stream);
  const size_t n = values.size();
  if (n == 0) {
    return;
  }
  const unsigned blocks = static_cast<unsigned>((n + kThreads - 1) / kThreads);
  if (storage.entry_slot64 != nullptr) {
    CopyKernel<<<blocks, kThreads, 0, stream>>>(n, values.data(), storage.entry_slot64,
                                                storage.values);
  } else {
    CopyKernel<<<blocks, kThreads, 0, stream>>>(n, values.data(), storage.entry_slot,
                                                storage.values);
  }
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

template <typename Matrix>
bool Solve(cudaStream_t stream, SparseLinearSolver &solver, const Matrix &matrix,
           const dvector<float> &rhs, dvector<float> &x, const int *row_active) {
  WriteMatrix(stream, solver, matrix);
  return solver.Factorize(stream, row_active) && solver.Solve(stream, rhs, x);
}

}  // namespace

bool Analyze(cudaStream_t stream, SparseLinearSolver &solver, const Problem &problem,
             const CSRSparseMatrix &matrix) {
  SparsityPattern pattern;
  pattern.csr = &matrix;
  return solver.Analyze(stream, problem, pattern);
}

bool Analyze(cudaStream_t stream, SparseLinearSolver &solver, const Problem &problem,
             const BSRSparseMatrix &matrix) {
  SparsityPattern pattern;
  pattern.bsr = &matrix;
  return solver.Analyze(stream, problem, pattern);
}

void WriteMatrix(cudaStream_t stream, SparseLinearSolver &solver, const CSRSparseMatrix &matrix) {
  Write(stream, solver, matrix.values);
}

void WriteMatrix(cudaStream_t stream, SparseLinearSolver &solver, const BSRSparseMatrix &matrix) {
  Write(stream, solver, matrix.values);
}

bool SolveMatrix(cudaStream_t stream, SparseLinearSolver &solver, const CSRSparseMatrix &matrix,
                 const dvector<float> &rhs, dvector<float> &x, const int *row_active) {
  return Solve(stream, solver, matrix, rhs, x, row_active);
}

bool SolveMatrix(cudaStream_t stream, SparseLinearSolver &solver, const BSRSparseMatrix &matrix,
                 const dvector<float> &rhs, dvector<float> &x, const int *row_active) {
  return Solve(stream, solver, matrix, rhs, x, row_active);
}

}  // namespace test_utils
}  // namespace cunls
