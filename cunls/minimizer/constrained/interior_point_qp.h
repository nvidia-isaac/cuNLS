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

#include <cstddef>

#include "cunls/common/pinned_vector.h"
#include "cunls/common/types.h"
#include "cunls/minimizer/constrained/constraint_rows.h"

namespace cunls {

class LinearSystem;

namespace internal {

/** @brief The outcome of one subproblem's QP (InteriorPointQp::Outcome()). */
enum class QpOutcome : int {
  kRunning = 0,    ///< Still iterating when the budget ended (its step is the last iterate).
  kConverged = 1,  ///< Converged, or not solved (not active in this call).
  /// Stopped by a failure after its first step (a non-finite direction, as near
  /// convergence when the row weights overflow): its step is the last iterate.
  kStopped = 2,
  /// Failed before its first step (a failed factorization or a non-finite
  /// direction): its step is 0, no solution.
  kFailed = 3,
};

/** @brief How InteriorPointQp::Solve() iterates (fixed for the minimizer). */
struct QpOptions {
  size_t iterations = 25;        ///< Interior-point iterations at most (exactly, `fixed`).
  float tolerance = 1e-7f;       ///< Average complementarity below which a QP is done.
  float regularization = 1e-6f;  ///< ε added to the diagonal.
  bool fixed = false;            ///< Real time: every iteration, no read-back.
  bool warm_start = false;       ///< Start from the previous QP's row variables.
};

/** @brief The data of one InteriorPointQp::Solve() (device arrays). */
struct QpInputs {
  const float *neg_gradient = nullptr;     ///< [column]: -g, the objective's right-hand side.
  const float *damping = nullptr;          ///< [subproblem]: λ (added to ε on the diagonal).
  const float *elastic_penalty = nullptr;  ///< [subproblem]: price M of a unit row violation.
  const int *active = nullptr;             ///< [subproblem]: nonzero to solve its QP.
  /// [column], or null for all: the columns of the active subproblems
  /// (SystemModifications::row_active).
  const dvector<int> *row_active = nullptr;
};

/**
 * @brief The batched QP of an SQP iteration, solved by a Mehrotra
 * predictor-corrector interior point on the problem's own linear system
 * (internal, SequentialQuadraticMinimizer):
 *
 * @verbatim
 *   min ½ δᵀ(H + (ε + λ_p) I)δ - bᵀδ   s.t. the row pairs of ConstraintRows
 * @endverbatim
 *
 * per subproblem p, with H the objective's Gauss-Newton Hessian (assembled in
 * the linear system), b = -g its right-hand side and λ_p its damping.
 * Constraint rows are elastic (an l1 penalty M on their violation), bounds
 * hard.
 *
 * Every row r of a pair has the variables of a primal-dual interior point:
 * its slack s (a·δ + s = b), multiplier z, and for elastic rows the elastic
 * slack t (the violation) with its multiplier w = M - z. Each iteration:
 *   1. residuals of the KKT conditions and the row weights W = z / s (and the
 *      elastic terms), the average complementarity μ;
 *   2. the normal equations H + (ε + λ)I + AᵀWA (ConstraintRows::
 *      AssembleWeighted), factored once;
 *   3. the predictor direction (affine scaling) and Mehrotra's centring σμ,
 *      then the corrector direction, both with that factorization;
 *   4. the step to 0.99 of the boundary, per subproblem.
 * A subproblem stops when μ falls below QpOptions::tolerance; every decision
 * (step length, completion) is per subproblem.
 */
class InteriorPointQp {
 public:
  /**
   * @brief Sizes the buffers for `rows` and `num_cols` columns of
   * `num_problems` subproblems, and marks every subproblem as not started (its
   * next QP starts cold), on `stream`.
   */
  void SetUp(cudaStream_t stream, const ConstraintRows &rows, size_t num_cols, size_t num_problems);

  /**
   * @brief Solves the QP of every active subproblem into Step(); the others
   * get a zero step and keep their row variables.
   *
   * @param stream CUDA stream.
   * @param system The linear system: H assembled (the objective only).
   * @param rows The constraint rows, linearized at the iterate.
   * @param inputs The per-call data.
   * @param options Budget and tolerances.
   * @return Interior-point iterations run.
   */
  size_t Solve(cudaStream_t stream, LinearSystem &system, const ConstraintRows &rows,
               const QpInputs &inputs, const QpOptions &options);

  /** @brief The QP step δ per column of the last Solve(). */
  const dvector<float> &Step() const { return step_; }

  /** @brief Per subproblem, the QpOutcome value of the last Solve(). */
  const int *Outcome() const { return outcome_.data(); }

  /** @brief Multipliers z of the rows (2 per pair; constraint rows first). */
  const float *Multipliers() const { return row_vars_.z.data(); }

  /**
   * @brief Margin of the merit weights over the multipliers: ν = kMeritMargin
   * max |z| + kMeritFloor (the l1 merit function needs ν above every |z|).
   */
  static constexpr float kMeritMargin = 1.1f;

  /** @brief Floor of the merit weights (see kMeritMargin). */
  static constexpr float kMeritFloor = 1e-3f;

  /**
   * @brief ν[p] = kMeritMargin max |z| + kMeritFloor over the constraint rows
   * of p (merit weights).
   */
  void MeritWeights(cudaStream_t stream, const ConstraintRows &rows, float *nu) const;

  /** @brief Whether a QP has started since SetUp(): the multipliers are set (host side). */
  bool HasRows() const { return has_rows_; }

 private:
  /** @brief The variables of every row (2 per pair), or a step of them. */
  struct RowVariables {
    dvector<float> s;  ///< Slack.
    dvector<float> z;  ///< Multiplier.
    dvector<float> t;  ///< Elastic slack (the row's violation; elastic rows only).
    dvector<float> w;  ///< Multiplier of t (M - z).
    void Resize(size_t n);
  };

  /** @brief The KKT residuals and Newton terms of every row (2 per pair). */
  struct RowTerms {
    dvector<float> rp;   ///< Primal residual.
    dvector<float> rt;   ///< Dual residual of the elastic slack.
    dvector<float> rsz;  ///< Complementarity right-hand side of s z.
    dvector<float> rtw;  ///< Complementarity right-hand side of t w.
    dvector<float> rhl;  ///< The row's reduced right-hand side.
    dvector<float> q;    ///< The row's reduced denominator (its weight is 1 / q).
    void Resize(size_t n);
  };

  /**
   * @brief Step 1: row variables of the active subproblems: a warm start
   * (QpOptions::warm_start) of those that have run a QP since SetUp(), a cold
   * start of the others (decided per subproblem on the device).
   */
  void Start(cudaStream_t stream, const ConstraintRows &rows, const QpInputs &inputs,
             const QpOptions &options);

  /** @brief Step 2: H + (ε + λ)I + AᵀWA factored, and the direction's base right-hand side. */
  void Factorize(cudaStream_t stream, LinearSystem &system, const ConstraintRows &rows,
                 const QpInputs &inputs, const QpOptions &options);

  /**
   * @brief One direction (step 3): rhs = base + Aᵀu, solved with the
   * iteration's factorization (non-finite where it failed: those subproblems'
   * QPs stop), row steps, each subproblem's step to the boundary.
   */
  void Direction(cudaStream_t stream, LinearSystem &system, const ConstraintRows &rows);

  /** @brief Step 4: the step of the active subproblems, columns and rows. */
  void TakeStep(cudaStream_t stream, const ConstraintRows &rows, bool first);

  size_t num_problems_ = 0;
  bool has_rows_ = false;
  RowVariables row_vars_;   ///< The rows' variables.
  RowVariables row_steps_;  ///< Their step along the current direction.
  RowTerms row_terms_;      ///< Residuals and Newton terms.
  // Per pair: A d, A Δd, the reduced right-hand sides u, the weights W.
  dvector<float> y_, dy_, u_, weight_;
  // Per column: the QP step, the direction's right-hand side and its base (-g - G d), H d, the
  // direction, the damping ε + λ (plus the bound weights).
  dvector<float> step_, rhs_, base_rhs_, product_, direction_, damping_;
  // Per subproblem: μ, μ after the affine step, rows counted in μ, the step length.
  dvector<float> mu_, mu_aff_, row_count_, alpha_;
  dvector<int> outcome_;  ///< [subproblem]: QpOutcome.
  /// [subproblem]: nonzero once its rows hold a QP (a warm start may follow);
  /// on the device, so replays of a captured call warm-start too.
  dvector<int> started_;
  dvector<float> d_running_;       ///< Subproblems still iterating (early-exit read-back).
  PinnedVector<float> h_running_;  ///< Host mirror of d_running_.
};

}  // namespace internal
}  // namespace cunls
