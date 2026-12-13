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

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/types.h"
#include "cunls/linear_solver/sparse_linear_solver_base.h"
#include "cunls/minimizer/problem/problem.h"

namespace cunls {
namespace test_utils {

/**
 * @brief SparseLinearSolver::Analyze() with the pattern of `matrix` (kept by
 * pointer: `matrix` must outlive the solves).
 */
bool Analyze(cudaStream_t stream, SparseLinearSolver &solver, const Problem &problem,
             const CSRSparseMatrix &matrix);
/** @copydoc Analyze */
bool Analyze(cudaStream_t stream, SparseLinearSolver &solver, const Problem &problem,
             const BSRSparseMatrix &matrix);

/**
 * @brief Writes the values of `matrix` (the pattern given to Analyze()) into
 * the solver's MatrixStorage(), the way the library's linear systems do.
 */
void WriteMatrix(cudaStream_t stream, SparseLinearSolver &solver, const CSRSparseMatrix &matrix);
/** @copydoc WriteMatrix */
void WriteMatrix(cudaStream_t stream, SparseLinearSolver &solver, const BSRSparseMatrix &matrix);

/**
 * @brief WriteMatrix(), Factorize(row_active) and one Solve(): A x = b for
 * the values of `matrix` (its pattern analyzed). Test-only; the library writes
 * its matrices into the storage directly.
 */
bool SolveMatrix(cudaStream_t stream, SparseLinearSolver &solver, const CSRSparseMatrix &matrix,
                 const dvector<float> &rhs, dvector<float> &x, const int *row_active = nullptr);
/** @copydoc SolveMatrix */
bool SolveMatrix(cudaStream_t stream, SparseLinearSolver &solver, const BSRSparseMatrix &matrix,
                 const dvector<float> &rhs, dvector<float> &x, const int *row_active = nullptr);

}  // namespace test_utils
}  // namespace cunls
