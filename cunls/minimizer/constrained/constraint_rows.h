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
#include <vector>

#include "cunls/common/types.h"
#include "cunls/minimizer/problem_partition.h"

namespace cunls {

class LinearSystem;
class NumericDiffJacobianBuilder;
struct MinimizerOptions;
class MinimizerState;
class Problem;

namespace internal {

/**
 * @brief The QP row pairs of ConstraintRows, as the interior point's kernels
 * read them (ConstraintRows::Pairs()). A pair is one constraint row (its plus
 * row a·δ <= b⁺, and for an equality its minus row -a·δ <= b⁻) or one bounded
 * component (δ <= b⁺ and -δ <= b⁻). Constraint rows come first.
 */
struct RowPairs {
  static constexpr int kHasMinus = 1;      ///< The pair has a minus row (equalities, bounds).
  static constexpr int kElastic = 2;       ///< Its rows are elastic (constraint rows).
  static constexpr int kPlusPresent = 4;   ///< The plus row is present (finite b⁺).
  static constexpr int kMinusPresent = 8;  ///< The minus row is present (finite b⁻).
  /// An elastic equality a·δ + c = t⁺ - t⁻ (no slack s; z of row 2p holds the
  /// free multiplier λ, the elastic sides use t / w of rows 2p and 2p + 1).
  static constexpr int kEquality = 16;

  size_t count = 0;                ///< Pairs.
  size_t num_constraint_rows = 0;  ///< Pairs that are constraint rows (the first ones).
  const int *problem = nullptr;    ///< [pair]: subproblem.
  const int *flags = nullptr;      ///< [pair]: k* flags.
  const float *b_plus = nullptr;   ///< [pair]: right-hand side of the plus row.
  const float *b_minus = nullptr;  ///< [pair]: right-hand side of the minus row.
};

/**
 * @brief One constraint batch in the device table of ConstraintRows' kernels:
 * where its rows, (factor, column) entries, Jacobians and system slots live.
 */
struct ConstraintSegment {
  size_t row_begin = 0;                 ///< First row of the batch among all constraint rows.
  size_t entry_begin = 0;               ///< First (factor, column) entry among all batches.
  size_t jacobian_offset = 0;           ///< First float of its rows' Jacobians in A.
  size_t system_jacobian_offset = 0;    ///< First Jacobian float in the system's buffer.
  const int *factor_columns = nullptr;  ///< [f * cols + j]: global column, or -1 (constant).
  const int *factor_problem = nullptr;  ///< [f]: subproblem.
  /// The system's evaluation order of the batch (JacobianLayout::evaluation_order;
  /// slot t holds factor order[t]), or null for the natural order.
  const int *order = nullptr;
  int rows = 0;      ///< Rows per factor.
  int cols = 0;      ///< Jacobian columns per factor.
  int equality = 0;  ///< Nonzero for equality rows.
};

/**
 * @brief The constraints of a problem, linearized as QP row pairs (internal,
 * SequentialQuadraticMinimizer): the constraint rows of every
 * ConstraintFactorBatchBase and the box bounds of the free states.
 *
 * Row pairs, in this order (see RowPairs):
 * - one per row of every constraint batch, in natural factor order: an
 *   inequality a·δ <= -c (one row), or an equality a·δ = -c (an elastic row
 *   with a free multiplier);
 * - one per bounded free component of a box-bounded state batch
 *   (BoxBoundedStates): δ <= upper - x and -δ <= x - lower (the sides with a
 *   finite bound).
 *
 * Use: SetUp() once per structure; per SQP iteration Linearize() at the
 * iterate; the QP then works with Multiply(), MultiplyTransposed() and
 * AssembleWeighted(); Violations() measures any state (the merit function).
 *
 * The constraint batches are read only through
 * ConstraintFactorBatchBase::EvaluateConstraint (the scaled values s·c and
 * Jacobians s·∂c; numerically differentiated for kNumeric batches) into the
 * rows' own buffers; the system build skips them (IsObjective()).
 */
class ConstraintRows {
 public:
  /**
   * @brief Finds the constraint batches and bounded components of `problem`
   * and lays out their rows; sizes every buffer. Synchronizes `stream`.
   *
   * @param stream CUDA stream.
   * @param problem The problem (its partition set, PrepareStatePointers done).
   * @param system The linear system (Initialize() done: Layout()).
   * @param system_jacobians The minimizer's per-factor Jacobian buffer, whose
   *        constraint slots AssembleWeighted() writes.
   * @param partition The subproblem maps (Build() done; kept by pointer).
   * @param num_cols Free tangent columns.
   */
  void SetUp(cudaStream_t stream, const Problem &problem, const LinearSystem &system,
             float *system_jacobians, const ProblemPartition &partition, int num_cols);

  /** @brief Per residual batch of the problem: whether it is a constraint batch. */
  const std::vector<bool> &IsConstraint() const { return is_constraint_; }
  /** @brief The complement of IsConstraint(): the objective's residual batches. */
  const std::vector<bool> &IsObjective() const { return is_objective_; }
  /** @brief The row pairs and their right-hand sides (of the last Linearize()). */
  RowPairs Pairs() const;
  /** @brief Subproblem of each free column (ProblemPartition::RowProblem()). */
  const int *ColumnProblem() const { return partition_->RowProblem(); }

  /**
   * @brief The linearization at `state`: the scaled values c and Jacobians A
   * of every constraint batch (EvaluateConstraint; for kNumeric batches
   * `numeric_diff`'s differences of it), and the pairs' right-hand sides (b⁺ =
   * -c, b⁻ = c; bounds b⁺ = upper - x, b⁻ = x - lower; non-finite sides absent).
   *
   * @throws std::runtime_error if a batch fails to evaluate.
   */
  void Linearize(cudaStream_t stream, const Problem &problem, const MinimizerState &state,
                 const MinimizerOptions &options, NumericDiffJacobianBuilder &numeric_diff);

  /** @brief y[pair] = (A v)[pair]: a·v for constraint rows, v[col] for bounds. */
  void Multiply(cudaStream_t stream, const float *v, float *y) const;

  /** @brief rhs += Aᵀu over every pair (inactive rows, u = 0, are not read). */
  void MultiplyTransposed(cudaStream_t stream, const float *u, float *rhs) const;

  /**
   * @brief AᵀWA of the pairs into the linear system (W per pair): the
   * constraint rows as its constraint term (√W·a written into their Jacobian
   * slots, then LinearSystem::AssembleConstraintTerm), the bound pairs' W onto
   * `damping` (their rows of AᵀWA are diagonal).
   *
   * @return Whether there is a constraint term (SystemModifications::constraint_term).
   */
  bool AssembleWeighted(cudaStream_t stream, const float *weight, LinearSystem &system,
                        float *damping) const;

  /**
   * @brief Per subproblem: the sum and the largest violation of the
   * constraint rows at `state` (|c| for equalities, max(c, 0) for
   * inequalities, scaled values).
   *
   * @throws std::runtime_error if a batch fails to evaluate.
   */
  void Violations(cudaStream_t stream, const MinimizerState &state, float *sum, float *max);

  /** @brief Clamps the bounded free components of the problem's states into their box. */
  void ClampToBounds(cudaStream_t stream, Problem &problem) const;

  /**
   * @brief Each constraint batch's Multipliers() := the multipliers z of its
   * rows (2 per pair; for the scaled rows: μ >= 0 of inequalities, λ of
   * equalities).
   */
  void WriteMultipliers(cudaStream_t stream, const float *z) const;

 private:
  /** @brief A constraint batch as the rows see it. */
  struct Batch {
    ConstraintBatchState found;   ///< FindConstraintBatches' record (with factor_problem).
    ConstraintSegment segment;    ///< Its table entry.
    dvector<int> factor_columns;  ///< ConstraintSegment::factor_columns.
  };

  /** @brief The bounded free components of one state batch. */
  struct BoundSegment {
    size_t state_batch = 0;    ///< Index into Problem::GetStateBatches().
    size_t pair_offset = 0;    ///< First pair of the segment.
    size_t count = 0;          ///< Bounded free components.
    dvector<int> column;       ///< [k]: column of component k.
    dvector<int> value_index;  ///< [k]: index of its value in the state's storage.
    dvector<int> bound_index;  ///< [k]: index into the batch's lower / upper bounds.
  };

  std::vector<Batch> batches_;
  std::vector<BoundSegment> bounds_;
  dvector<ConstraintSegment> segments_;  ///< Device table of batches_.
  int num_segments_ = 0;
  size_t num_pairs_ = 0, num_constraint_rows_ = 0, num_entries_ = 0;
  std::vector<bool> is_constraint_, is_objective_;
  const Problem *problem_ = nullptr;
  const ProblemPartition *partition_ = nullptr;
  float *system_jacobians_ = nullptr;  ///< The minimizer's per-factor Jacobian buffer.
  dvector<float> a_;                   ///< Raw constraint Jacobians (rows' layout).
  dvector<float> values_;              ///< Scaled constraint values of the linearization.
  dvector<float> state_values_;        ///< Scaled constraint values of Violations()' state.
  dvector<float> b_plus_, b_minus_;
  dvector<int> pair_problem_, pair_flags_;
};

}  // namespace internal
}  // namespace cunls
