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

class ConstraintFactorBatchBase;
class LinearSystem;
class NumericDiffJacobianBuilder;
struct MinimizerOptions;
class MinimizerState;
class Problem;

namespace internal {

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
 * @brief The constraint side of a constrained problem as QP row pairs
 * (internal, SequentialQuadraticMinimizer).
 *
 * Row pairs, in this order:
 * - one per row of every constraint batch (ConstraintFactorBatchBase), in
 *   natural factor order: an inequality a·δ <= -c (one row), or an equality
 *   a·δ = -c (one elastic row with a free multiplier);
 * - one per bounded free component of a box-bounded state batch
 *   (BoxBoundedStates): δ <= upper - x and -δ <= x - lower (the sides with a
 *   finite bound).
 *
 * The constraint batches are read only through
 * ConstraintFactorBatchBase::EvaluateConstraint (the scaled values s·c and
 * Jacobians s·∂c; numerically differentiated for kNumeric batches) into the
 * rows' own buffers; the system build skips them. Their Jacobian slots in the
 * system's buffer receive the interior point's weighted rows √W·a
 * (WriteWeightedSlots) for the constraint term of the normal equations.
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
   * @param partition The subproblem maps (Build() done).
   * @param num_cols Free tangent columns.
   */
  void SetUp(cudaStream_t stream, const Problem &problem, const LinearSystem &system,
             const ProblemPartition &partition, int num_cols);

  /** @brief Row pairs (constraint rows, then bounded components). */
  size_t NumPairs() const { return num_pairs_; }
  /** @brief Rows of all constraint batches (the first pairs). */
  size_t NumConstraintRows() const { return num_constraint_rows_; }
  /** @brief Per residual batch of the problem: whether it is a constraint batch. */
  const std::vector<bool> &IsConstraint() const { return is_constraint_; }
  /** @brief The complement of IsConstraint(): the objective's residual batches. */
  const std::vector<bool> &IsObjective() const { return is_objective_; }

  /**
   * @brief The linearization of every constraint batch at `state`: the scaled
   * values c and Jacobians A (EvaluateConstraint; for kNumeric batches the
   * values and `numeric_diff`'s differences of EvaluateConstraint).
   *
   * @throws std::runtime_error if a batch fails to evaluate.
   */
  void Linearize(cudaStream_t stream, const Problem &problem, const MinimizerState &state,
                 const MinimizerOptions &options, NumericDiffJacobianBuilder &numeric_diff);

  /**
   * @brief The QP's right-hand sides b of every pair at `state` from the
   * linearization's values (b⁺ = -c, b⁻ = c; bounds b⁺ = upper - x, b⁻ = x -
   * lower; non-finite sides absent).
   */
  void ComputeRowBounds(cudaStream_t stream, const MinimizerState &state);

  /** @brief Clamps the bounded free components of the problem's states into their box. */
  void ClampToBounds(cudaStream_t stream, Problem &problem) const;

  /** @brief y[pair] = (A v)[pair]: a·v for constraint rows, v[col] for bounds. */
  void Products(cudaStream_t stream, const float *v, float *y) const;

  /** @brief rhs += Aᵀu over every pair. */
  void Scatter(cudaStream_t stream, const float *u, float *rhs) const;

  /**
   * @brief Writes √W·a into the constraint batches' Jacobian slots of the
   * system's buffer (W per pair), for LinearSystem::AssembleConstraintTerm.
   */
  void WriteWeightedSlots(cudaStream_t stream, const float *weight, float *system_jacobians) const;

  /** @brief damping[col] += W of every bound pair (the bound rows of AᵀWA are diagonal). */
  void AddBoundWeights(cudaStream_t stream, const float *weight, float *damping) const;

  /**
   * @brief Per subproblem: the sum and the largest violation of the
   * constraint rows (|c| equalities, max(c, 0) inequalities) from scaled
   * values laid out like the rows (Evaluate's output). Zeroes both first.
   */
  void Violations(cudaStream_t stream, const float *values, float *sum, float *max,
                  size_t num_problems) const;

  /**
   * @brief The scaled constraint values of every constraint batch at `state`
   * (EvaluateConstraint, without Jacobians) into `values`, laid out like the
   * rows.
   *
   * @throws std::runtime_error if a batch fails to evaluate.
   */
  void Evaluate(cudaStream_t stream, const MinimizerState &state, float *values) const;

  /**
   * @brief Each constraint batch's Multipliers() := the multipliers z of its
   * rows (for the scaled rows: μ >= 0 of inequalities, λ of equalities).
   */
  void WriteMultipliers(cudaStream_t stream, const float *z) const;

  /** @brief Subproblem of each pair. */
  const int *PairProblem() const { return pair_problem_.data(); }
  /** @brief Flags of each pair (see the kPair* constants of the implementation). */
  const int *PairFlags() const { return pair_flags_.data(); }
  /** @brief Right-hand sides of the plus rows. */
  const float *BPlus() const { return b_plus_.data(); }
  /** @brief Right-hand sides of the minus rows. */
  const float *BMinus() const { return b_minus_.data(); }
  /** @brief The scaled constraint values of the linearization (rows' layout). */
  const float *Values() const { return values_.data(); }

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
  dvector<float> a_;       ///< Raw constraint Jacobians (rows' layout).
  dvector<float> values_;  ///< Scaled constraint values of the linearization.
  dvector<float> b_plus_, b_minus_;
  dvector<int> pair_problem_, pair_flags_;
};

/** @brief Settings of one InteriorPointQp::Solve. */
struct QpSettings {
  size_t iterations = 25;   ///< Interior-point iterations at most (exactly, `fixed`).
  float tolerance = 1e-7f;  ///< Average complementarity below which a QP is done.
  /// Device array, per subproblem: the price M of a unit violation of a linearized row.
  const float *elastic_penalty = nullptr;
  float regularization = 1e-6f;  ///< ε added to the diagonal.
  bool fixed = false;            ///< Real time: every iteration, no read-back.
  bool warm_start = false;       ///< Start from the previous QP's rows.
  /// One int per column, or null for all: the columns of the subproblems still
  /// iterating (SystemModifications::row_active).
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
 * the linear system), b = -g its right-hand side and λ_p a per-subproblem
 * damping. Constraint rows are elastic (an l1 penalty elastic_penalty on their
 * violation), bounds hard. Each iteration assembles the normal equations
 * H + (ε + λ)I + AᵀQ⁻¹A (the constraint rows as the linear system's constraint term,
 * the bound rows and ε + λ as its damping) and solves them twice (predictor and
 * corrector). Every decision (step length, completion) is per subproblem.
 */
class InteriorPointQp {
 public:
  /** @brief Sizes the buffers for `rows` and `num_cols` columns of `num_problems` subproblems. */
  void SetUp(const ConstraintRows &rows, size_t num_cols, size_t num_problems);

  /**
   * @brief Solves the QP of every running subproblem (status[p] == `running`)
   * into Step(); the others get a zero step and keep their rows.
   *
   * @param stream CUDA stream.
   * @param problem The problem (the linear system's).
   * @param system The linear system: H assembled (objective only).
   * @param system_jacobians The system's per-factor Jacobian buffer (the
   *        constraint slots are rewritten).
   * @param rows The constraint rows (bounds computed for this linearization).
   * @param row_problem ProblemPartition::RowProblem().
   * @param neg_gradient -g per column.
   * @param lambda Damping λ per subproblem.
   * @param status Status per subproblem; `running` marks those to solve.
   * @param running The status value of running subproblems.
   * @param settings Budget and tolerances.
   * @param d_counter A device float used for the early-exit read-back.
   * @param h_counter Its pinned host mirror.
   * @return Interior-point iterations run.
   */
  size_t Solve(cudaStream_t stream, const Problem &problem, LinearSystem &system,
               float *system_jacobians, const ConstraintRows &rows, const int *row_problem,
               const dvector<float> &neg_gradient, const float *lambda, const int *status,
               int running, const QpSettings &settings, float *d_counter, float *h_counter);

  /** @brief The QP step δ per column of the last Solve(). */
  const dvector<float> &Step() const { return step_; }

  /**
   * @brief Per subproblem, the outcome of the last Solve(): 3 where its QP
   * failed before its first step (a failed factorization or a non-finite
   * direction: Step() is 0 there, no solution); 2 where it failed later (it
   * stopped with the step it had reached, as it does near convergence when
   * the row weights overflow); otherwise 0 or 1.
   */
  const int *Outcome() const { return done_.data(); }

  /** @brief ν[p] = 1.1 max |z| + 1e-3 over the constraint rows of p (merit weights). */
  void MeritWeights(cudaStream_t stream, const ConstraintRows &rows, float *nu) const;

  /** @brief Multipliers z of the rows (2 per pair; constraint rows first). */
  const float *Multipliers() const { return z_.data(); }

  /** @brief Whether the rows hold a finished QP (warm starts may start there). */
  bool HasRows() const { return has_rows_; }

  /** @brief Forgets the rows (a new structure). */
  void Reset() { has_rows_ = false; }

 private:
  /**
   * @brief One direction: rhs = base + Aᵀu, solved with the iteration's
   * factorization (a failed one gives a NaN direction), row steps, step to
   * the boundary.
   */
  void Direction(cudaStream_t stream, LinearSystem &system, const ConstraintRows &rows,
                 const int *row_problem);

  size_t num_problems_ = 0;
  bool has_rows_ = false;
  bool factored_ = false;  ///< The iteration's LinearSystem::Factorize() succeeded.
  // Per pair.
  dvector<float> y_, dy_, u_, weight_;
  // Per row (2 per pair).
  dvector<float> s_, z_, t_, w_, ds_, dz_, dt_, dw_, rp_, rt_, rsz_, rtw_, rhl_, q_;
  // Per column.
  dvector<float> step_, rhs_, base_rhs_, product_, direction_, damping_;
  // Per subproblem.
  dvector<float> mu_, mu_aff_, row_count_, alpha_;
  dvector<int> done_;
};

}  // namespace internal
}  // namespace cunls
