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

#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cunls/common/cusparse_helper.h"
#include "cunls/linear_solver/ba_hessian_vector_product.h"
#include "cunls/linear_solver/sparse_linear_solver_base.h"

namespace cunls {

/**
 * @brief Configuration options for @ref BlockSparsePCGSolver.
 *
 * Two block-Jacobi layouts are supported:
 *  - **Uniform** (default): every diagonal tile is @ref block_size × @ref
 *    block_size.  Requires @c block_size to divide the matrix dimension.
 *  - **Variable** (preferred for SBA-like problems): @ref block_layout
 *    describes a sequence of contiguous segments
 *    `[(count_0, size_0), (count_1, size_1), ...]`, each contributing
 *    `count_i * size_i` rows to the matrix.  When non-empty,
 *    @c block_layout overrides @c block_size.  Use this when the matrix
 *    contains tiles of different sizes (e.g. SBA: 6×6 pose tiles followed
 *    by 3×3 landmark tiles).
 *
 * All other fields are convergence / numerical knobs for the inner
 * Preconditioned Conjugate Gradient loop.  See @ref BlockSparsePCGSolver
 * for the math.
 */
struct BlockSparsePCGOptions {
  /**
   * @brief Uniform diagonal tile size (rows = cols), used when
   *        @ref block_layout is empty.
   *
   * Must divide the matrix dimension.  `block_size = 1` reduces the
   * preconditioner to scalar Jacobi (M = diag(H)^{-1}).
   */
  int block_size = 6;

  /**
   * @brief Heterogeneous block-diagonal layout for the preconditioner.
   *
   * When non-empty, each element `(count_i, size_i)` describes a
   * contiguous segment of `count_i` consecutive diagonal blocks of
   * dimension `size_i × size_i`.  Segments are concatenated in order:
   * segment 0 covers rows `[0, count_0 * size_0)`, segment 1 covers
   * the next `count_1 * size_1` rows, etc.  The sum
   * `Σ count_i * size_i` must equal the matrix dimension.
   *
   * For a Gauss-Newton Hessian, the natural layout follows the order of
   * @ref Problem state batches with the tangent dimension of each batch
   * as the segment block size.  BlockSparsePCGSolver::Analyze derives
   * that layout itself when its Problem has state batches (the minimizer
   * always passes its Problem), and the derived layout takes precedence.
   * This field applies when the solver is used directly on a matrix,
   * with a Problem without state batches.
   */
  std::vector<std::pair<int, int>> block_layout;

  /** @brief Maximum number of PCG iterations per @ref Solve call. */
  int max_iterations = 200;

  /**
   * @brief Relative-residual convergence threshold.
   *
   * The iteration stops when `||r_k|| <= relative_tolerance * ||b||`.
   * The squared residual is polled on the GPU every
   * `check_period` iterations to avoid one host sync per step.
   */
  float relative_tolerance = 1e-3f;

  /**
   * @brief Absolute-residual convergence threshold.
   *
   * The iteration also stops when `||r_k|| <= absolute_tolerance`.
   * The effective stopping rule is
   * `||r||^2 <= max(absolute_tolerance^2, relative_tolerance^2 * ||b||^2)`.
   */
  float absolute_tolerance = 1e-30f;

  /**
   * @brief Floor on |D_{kk}| during the per-block LDLT pivoting.
   *
   * Any pivot smaller in magnitude is replaced by @c pivot_floor with
   * the original sign.  Keeps the preconditioner invertible on
   * near-singular diagonal tiles (e.g. an unconstrained landmark);
   * does not affect correctness of the outer iteration because the
   * preconditioner is just a convergence accelerator.
   */
  float pivot_floor = 1e-12f;

  /**
   * @brief Number of PCG iterations between host-side convergence
   *        polls.  Higher values reduce host syncs but may do up to
   *        `check_period - 1` extra iterations after convergence.
   */
  int check_period = 4;

  /**
   * @brief Make repeated @ref Solve calls on the same `H` and `b` return the
   *        same bits (same GPU, build and sizes).
   *
   * When set, the PCG dot products add their per-CTA sums in a fixed order
   * instead of with float atomics, and scalar CSR input uses the
   * deterministic cuSPARSE algorithm `CUSPARSE_SPMV_CSR_ALG2` for `H p`.
   * Block (BSR) `H p` is fixed-order either way.  Off (default), the solver
   * uses atomic dot products and the default SpMV algorithm, which is faster
   * on large systems: on SE2 pose graphs (A40), turning it on cost up to 4 %
   * per solve with block (BSR) input and up to 22 % with CSR input.
   *
   * Covers only the PCG solve: the minimizer assembles the Hessian with
   * atomics, so a full Levenberg-Marquardt run is not bit-reproducible.
   */
  bool deterministic_mode = false;

  /** @brief How the PCG loop computes the Hessian-vector product `H p`. */
  enum class HessianProduct {
    kGeneric,           ///< Scalar CSR via cuSPARSE, block storage via the BSR SpMV.
    kBundleAdjustment,  ///< @ref BaHessianProduct when `H` is bundle-adjustment shaped.
  };

  /**
   * @brief Selects the `H p` kernel of the PCG loop.
   *
   * @c kBundleAdjustment applies when the layout is exactly
   * `{{num_cameras, 6}, {num_points, 3}}` (cameras first), `H` is scalar CSR
   * or 3x3 block storage with the bundle-adjustment pattern described on
   * @ref BaHessianProduct, and the GPU is sm_80 or newer.  @ref Analyze
   * validates this and otherwise keeps @c kGeneric, logging a warning that
   * names the reason (not repeated for the same reason until the product is
   * built again).  A new pattern (also one rewritten in place) needs
   * @ref Analyze, as for the CSR SpMV plan.  If the cooperative launch
   * does not fit at solve time (e.g. a reduced SM share under MPS), that
   * solve and later ones use @c kGeneric, whose products are
   * bit-reproducible for scalar CSR input only with @ref deterministic_mode.
   * The bundle-adjustment product is deterministic.  Calls on one solver
   * instance are stream-ordered; instances are independent.
   */
  HessianProduct hessian_product = HessianProduct::kGeneric;
};

/**
 * @brief Block-Jacobi preconditioned conjugate gradient solver for
 *        symmetric positive (semi-)definite systems (scalar CSR or BSR).
 *
 * Solves `H x = b` with the standard PCG recurrence
 * (Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., §9.2):
 * @code{.unparsed}
 *   r_0 = b - H x_0,  z_0 = M^{-1} r_0,  p_0 = z_0,  rz_0 = <r_0, z_0>
 *   for k = 0, 1, ...
 *     q_k     = H p_k
 *     alpha_k = rz_k / <p_k, q_k>
 *     x_{k+1} = x_k + alpha_k p_k
 *     r_{k+1} = r_k - alpha_k q_k
 *     z_{k+1} = M^{-1} r_{k+1}
 *     rz_{k+1}= <r_{k+1}, z_{k+1}>
 *     beta_k  = rz_{k+1} / rz_k
 *     p_{k+1} = z_{k+1} + beta_k p_k
 * @endcode
 * where `M` is the block-Jacobi preconditioner formed from the dense
 * diagonal tiles of `H`.  Each diagonal tile is factored independently
 * via in-shared-memory LDLT (`H_d = L D L^T`); applying `M^{-1}` is a
 * batched triangular solve plus diagonal scaling.
 *
 * The CG search direction satisfies `<p_i, q_j> = 0` for `i != j`, which
 * makes alpha and beta computable in closed form from the recurrence's
 * own inner products and removes the host's reorientation work that
 * dominates many iterative solver implementations.
 *
 * Implementation notes (see the `.cu` file for derivations):
 *  - `H p` takes one of three paths: block storage uses the in-house BSR
 *    kernels; scalar CSR uses cuSPARSE (`cusparseSpMV` with the default
 *    algorithm, or `CUSPARSE_SPMV_CSR_ALG2` under
 *    BlockSparsePCGOptions::deterministic_mode, and an up-front `preprocess`
 *    pass); BlockSparsePCGOptions::hessian_product = kBundleAdjustment uses
 *    BaHessianProduct.  The matrix structure is reused across all PCG steps
 *    of one @ref Solve and typically across the Solve calls of one Minimize.
 *  - All scalar quantities (`<p, q>`, `<r, r>`, `<r, z>`; `alpha` and
 *    `beta` inside the fused kernels) live on the device for the whole
 *    inner loop.  Only the
 *    residual norm is copied back to the host, and only once every
 *    `check_period` iterations (default 4).
 *  - The block-Jacobi factor `M` is rebuilt from the current `H` values
 *    on every @ref Solve (cheap: one CTA per tile reads a few floats
 *    and does a small LDLT entirely in shared memory).
 */
class BlockSparsePCGSolver : public SparseLinearSolver {
 public:
  /**
   * @brief Constructs the solver with the given options.
   *
   * Validates the uniform `block_size` (must be in `[1, 16]`) and the
   * `block_layout` per-segment sizes (same range).  Allocation of
   * device buffers is deferred to @ref Analyze.
   *
   * @param options Convergence and preconditioner-layout knobs.
   */
  explicit BlockSparsePCGSolver(BlockSparsePCGOptions options = {});

  /** @brief Releases owned resources. */
  ~BlockSparsePCGSolver() override;

  /** @brief Always true: CG reads CSR entries or BSR tiles. */
  bool AcceptsBlockPattern() const override { return true; }

  /**
   * @brief Working buffers, the block-Jacobi layout and the cuSPARSE SpMV plan
   * for the pattern (symbolic only).
   *
   * When @p problem has registered state batches, the block-Jacobi layout is
   * derived from `problem.GetStateBatches()`: each batch contributes one
   * segment with `size = TangentSize()` and `count = NumActiveStates() -
   * NumConstStates()` (consecutive equal sizes merged). When solving the
   * reduced system of @ref LinearSystemType::SchurComplement
   * (`problem.EliminatedStateBatches()` non-empty and its retained dimension
   * matches @p pattern), eliminated batches are skipped so the preconditioner
   * matches the retained blocks. It takes precedence over @ref
   * BlockSparsePCGOptions::block_layout; a problem without state batches uses
   * @c block_layout, or the uniform @ref BlockSparsePCGOptions::block_size
   * when that is empty.
   */
  bool Analyze(cudaStream_t stream, const Problem &problem, const SparsityPattern &pattern) final;

  /** @brief The values of the pattern, in its layout (the identity map; nothing to zero). */
  SolverMatrixStorage MatrixStorage(cudaStream_t stream) final;

  /** @brief Nothing to factor: each Solve() builds the preconditioner from the stored values. */
  bool Factorize(cudaStream_t stream, const int *row_active) final;

  /**
   * @brief Runs PCG on `H x = b` from x_0 = 0 with the stored values: the
   * block-Jacobi preconditioner, then up to
   * @ref BlockSparsePCGOptions::max_iterations iterations until the tolerance
   * rule of @ref BlockSparsePCGOptions::relative_tolerance holds.
   */
  bool Solve(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &x) final;

  /**
   * @brief Number of PCG iterations consumed by the most recent
   *        @ref Solve call.  Useful for convergence diagnostics.
   */
  int LastIterations() const { return last_iterations_; }

  /**
   * @brief Whether @ref Solve uses the bundle-adjustment `H p` (see
   *        @ref BlockSparsePCGOptions::hessian_product): false when it was not
   *        asked for, or when the matrix or GPU did not fit and the solver fell
   *        back to the generic product (the reason is logged as a warning).
   */
  bool UsesBundleAdjustmentProduct() const { return ba_product_.Ready(); }

 private:
  // ------------------------------------------------------------------
  // Layout helpers
  // ------------------------------------------------------------------

  /**
   * @brief Populates @ref segment_* device arrays from the current
   *        layout (either @c options_.block_layout or a single
   *        uniform segment derived from @c options_.block_size).
   *
   * Computes per-segment offsets into the factor buffer and the
   * required preconditioner-factor storage size.  Called by
   * @ref Analyze whenever the matrix dimension or layout changes.
   *
   * @param matrix_dim Total matrix size N.
   * @return false if the layout doesn't tile N exactly, true otherwise.
   */
  bool BuildSegmentTables(int matrix_dim);

  /**
   * @brief Shared part of Analyze: layout, segments and scratch.
   * @param problem The Analyze call's problem (its state batches set
   *        @ref problem_layout_).
   * @param n Matrix rows.
   */
  bool AnalyzeCommon(cudaStream_t stream, const Problem &problem, int n);

  /** @brief Builds the generic-API SpMV plan used by the CSR path only. */
  void AnalyzeCsrSpMV(cudaStream_t stream, const CSRSparseMatrix &spd_matrix);

  /** @brief Builds @ref ba_product_ for the current view when the options ask for it. */
  void AnalyzeBaProduct(cudaStream_t stream);

  /** @brief Logs why the bundle-adjustment product is not used, unless already logged. */
  void WarnBaProductNotUsed();

  /** @brief The CG recurrence, shared by both storage layouts, on the matrix values @p vals. */
  bool SolveCommon(cudaStream_t stream, int n, const float *vals, const dvector<float> &rhs,
                   dvector<float> &result);

  BlockSparsePCGOptions options_;
  /** Layout derived from the state batches of the last Analyze's
   *  Problem (empty when it had none); takes precedence over
   *  `options_.block_layout`, which is never modified. */
  std::vector<std::pair<int, int>> problem_layout_;

  /** Total matrix dimension N (cached from the last @ref Analyze). */
  int matrix_size_ = 0;
  /** Total entries in @ref precond_factors_. */
  size_t total_factor_floats_ = 0;

  /** Per-segment data, kept on the host for the launch loop. */
  struct Segment {
    int block_size;     ///< side length of each tile (rows = cols)
    int num_blocks;     ///< number of tiles in this segment
    int row_start;      ///< first matrix row covered by this segment
    int factor_offset;  ///< first index in @ref precond_factors_
  };
  std::vector<Segment> segments_;

  /**
   * @brief LDLT factors of every diagonal tile, packed contiguously.
   *
   * Tile @c b of segment @c s lives at
   * `precond_factors_[segments_[s].factor_offset + b * size_s * size_s ..]` in
   * row-major order.  Lower triangle holds `L` with unit diagonal (implicit);
   * the stored diagonal holds `D`; upper triangle is unused.
   */
  dvector<float> precond_factors_;

  // ------------------------------------------------------------------
  // PCG scratch
  // ------------------------------------------------------------------
  dvector<float> r_;   ///< residual `r_k`
  dvector<float> z_;   ///< preconditioned residual `z_k = M^{-1} r_k`
  dvector<float> p_;   ///< search direction `p_k`
  dvector<float> Ap_;  ///< `H p_k` (the SpMV output)

  /** Device-resident scalars (<p,Ap>, the two alternating <r,z> slots,
   *  ||r||^2, ||b||^2), followed in deterministic_mode by the dot partial
   *  sums and tickets.  Layout is fixed in the .cu file (kPAp.., kDotWork). */
  dvector<float> d_scratch_;

  // ------------------------------------------------------------------
  // cuSPARSE SpMV state
  // ------------------------------------------------------------------
  cuSPARSEHandle cusparse_handle_;
  cuSPARSEMatrixDescription mat_desc_;
  dvector<uint8_t> spmv_buffer_;  ///< work buffer for cuSPARSE SpMV

  /** Non-owning view of the matrix passed to the current Solve; exactly one
   *  of the two is non-null and selects the storage layout. */
  const CSRSparseMatrix *csr_view_ = nullptr;
  /// MatrixStorage(): the values of the pattern of Analyze() (its layout: the identity map).
  dvector<float> values_;
  const BSRSparseMatrix *bsr_view_ = nullptr;

  /** Bundle-adjustment `H p`, ready only when selected and applicable. */
  BaHessianProduct ba_product_;
  /** Reason of the last "not used" warning, so a repeated reason is logged once. */
  std::string last_ba_warning_;

  /** Iteration count reported by the last @ref Solve. */
  int last_iterations_ = 0;
};

}  // namespace cunls
