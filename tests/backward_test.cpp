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

// SolutionGradient::Backward against closed forms (linear least squares), per
// subproblem, and its statuses.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/device_vector.h"
#include "cunls/common/helper.h"
#include "cunls/factor/between/vector_between_factor_batch.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/factor/halfspace_factor_batch.h"
#include "cunls/factor/prior/prior_vector_factor_batch.h"
#include "cunls/factor/weighted_factor_batch.h"
#include "cunls/minimizer/backward/solution_gradient.h"
#include "cunls/minimizer/constrained/augmented_lagrangian_minimizer.h"
#include "cunls/minimizer/constrained/sequential_quadratic_minimizer.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/minimizer/unconstrained/gauss_newton_minimizer.h"
#include "cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h"
#include "cunls/robustifier/cauchy_loss_function_batch.h"
#include "cunls/state/vector_state_batch.h"
#include "utils.h"

namespace cunls {
namespace {

/**
 * B subproblems, each a free 2-vector x_b and a constant 2-vector c_b (states
 * 2b and 2b + 1 of one batch): a prior x_b ≈ z_b and a between x_b - c_b ≈ d_b.
 The between's residual is c_b - x_b - d_b, so x_b* = (z_b + c_b - d_b) / 2 and for
 * L = Σ a_b · x_b*: dL/dc_b = a_b / 2; the prior's residual cotangent is -a_b / 2
 * (dL/dz_b = -(∂r/∂z)ᵀ r̄ = a_b / 2) and the between's +a_b / 2
 * (dL/dd_b = (∂r/∂d)ᵀ r̄ = -a_b / 2).
 * With `prior` off there is no prior and no constant state: x_b and c_b both
 * free, joined only by the between (a gauge freedom: H singular).
 */
struct LinearProblem {
  size_t num;
  DeviceVector<float> states, z, d;
  DeviceVector<int> constant_ids, problem_ids;
  VectorStateBatch<2> batch;
  PriorVectorFactorBatch<2> priors;
  VectorBetweenFactorBatch<2> betweens;
  Problem problem;

  explicit LinearProblem(size_t b, bool prior = true)
      : num(b),
        states(Initial(b)),
        z(Values(b, 1.f)),
        d(Values(b, 0.5f)),
        constant_ids(Odd(b)),
        problem_ids(Halves(b)),
        batch(states.data(), 2 * b, constant_ids.data(), b),
        priors(reinterpret_cast<const Vector<2> *>(z.data()), b),
        betweens(reinterpret_cast<const Vector<2> *>(d.data()), b) {
    batch.SetNumActiveStates(2 * b, prior ? b : 0);
    problem.AddStateBatch(&batch);
    std::vector<float *> between_ptrs;
    std::vector<float *> prior_ptrs;
    for (size_t i = 0; i < b; ++i) {
      prior_ptrs.push_back(states.data() + 4 * i);
      between_ptrs.push_back(states.data() + 4 * i + 2);  // c_b (left)
      between_ptrs.push_back(states.data() + 4 * i);      // x_b (right)
    }
    if (prior) {
      priors.SetNumActiveFactors(b);
      problem.AddFactorBatch(&priors, prior_ptrs);
    }
    betweens.SetNumActiveFactors(b);
    problem.AddFactorBatch(&betweens, between_ptrs);
    if (b > 1) problem.SetProblemPartition(b, {problem_ids.data()});
  }

  /** x_b = 0, c_b = (b, -b). */
  static std::vector<float> Initial(size_t b) {
    std::vector<float> out;
    for (size_t i = 0; i < b; ++i) {
      out.insert(out.end(), {0.f, 0.f, static_cast<float>(i), -static_cast<float>(i)});
    }
    return out;
  }
  static std::vector<float> Values(size_t b, float scale) {
    std::vector<float> out;
    for (size_t i = 0; i < b; ++i) out.insert(out.end(), {scale * (i + 1), -scale});
    return out;
  }
  static std::vector<int> Odd(size_t b) {
    std::vector<int> out;
    for (size_t i = 0; i < b; ++i) out.push_back(static_cast<int>(2 * i + 1));
    return out;
  }
  static std::vector<int> Halves(size_t b) {
    std::vector<int> out;
    for (size_t i = 0; i < 2 * b; ++i) out.push_back(static_cast<int>(i / 2));
    return out;
  }
  /** a_b = (1 + b, 2 - b) on x_b, garbage on c_b (ignored). */
  static std::vector<float> Cotangent(size_t b) {
    std::vector<float> out;
    for (size_t i = 0; i < b; ++i) out.insert(out.end(), {1.f + i, 2.f - i, 100.f, 100.f});
    return out;
  }
};

template <typename T>
std::vector<T> Host(const DeviceVector<T> &v) {
  std::vector<T> out(v.size());
  v.CopyToHost(out.data(), out.size());
  return out;
}

/** n floats of a device array. */
std::vector<float> Read(const float *device, size_t n) {
  std::vector<float> out(n);
  THROW_ON_CUDA_ERROR(cudaMemcpy(out.data(), device, n * sizeof(float), cudaMemcpyDeviceToHost));
  return out;
}

/** Writes x̄ of state batch k into SolutionCotangents(k). */
void SetCotangent(SolutionGradient &gradient, size_t k, const std::vector<float> &xbar) {
  THROW_ON_CUDA_ERROR(cudaMemcpy(gradient.SolutionCotangents(k), xbar.data(),
                                 xbar.size() * sizeof(float), cudaMemcpyHostToDevice));
}

void ExpectLinearGradients(LinearProblem &lp, Minimizer &minimizer) {
  CudaStream stream;
  const auto summary = minimizer.Minimize(stream.GetStream(), lp.problem);
  ASSERT_TRUE(summary.Converged()) << summary.message;
  const size_t b = lp.num;
  SolutionGradient gradient(minimizer);
  gradient.Initialize(stream.GetStream(), lp.problem);
  SetCotangent(gradient, 0, LinearProblem::Cotangent(b));
  const auto back = gradient.Backward(stream.GetStream(), lp.problem);
  EXPECT_EQ(back.status, BackwardStatus::kOk) << back.message;
  ASSERT_EQ(back.num_problems_by_status.size(), static_cast<size_t>(kNumBackwardStatuses));
  EXPECT_EQ(back.num_problems_by_status[static_cast<int>(BackwardStatus::kOk)], b);

  const auto a = LinearProblem::Cotangent(b);
  const auto g = Read(gradient.ConstantStateGradients(0), 4 * b);
  const auto rp = Read(gradient.ResidualCotangents(0), 2 * b);
  const auto rb = Read(gradient.ResidualCotangents(1), 2 * b);
  const auto lambda = Read(gradient.Adjoints(0), 4 * b);  // H = 2 I per free state: λ = x̄ / 2
  const auto x = Host(lp.states);
  const auto z = LinearProblem::Values(b, 1.f);
  const auto d = LinearProblem::Values(b, 0.5f);
  const auto c = LinearProblem::Initial(b);
  for (size_t i = 0; i < b; ++i) {
    for (int k = 0; k < 2; ++k) {
      const float half_a = 0.5f * a[4 * i + k];
      EXPECT_NEAR(x[4 * i + k], 0.5f * (z[2 * i + k] + c[4 * i + 2 + k] - d[2 * i + k]), 1e-5f);
      EXPECT_NEAR(g[4 * i + 2 + k], half_a, 1e-5f) << "constant state " << i;
      EXPECT_EQ(g[4 * i + k], 0.f) << "free state rows are zero";
      EXPECT_NEAR(rp[2 * i + k], -half_a, 1e-5f) << "prior " << i;
      EXPECT_NEAR(rb[2 * i + k], half_a, 1e-5f) << "between " << i;
      EXPECT_NEAR(lambda[4 * i + k], half_a, 1e-5f) << "adjoint " << i;
      EXPECT_EQ(lambda[4 * i + 2 + k], 0.f) << "constant state rows are zero";
    }
  }
}

TEST(Backward, LinearClosedFormGaussNewton) {
  LinearProblem lp(1);
  GaussNewtonMinimizer gn;
  ExpectLinearGradients(lp, gn);
}

TEST(Backward, LinearClosedFormLevenbergMarquardtPartitioned) {
  LinearProblem lp(5);
  LevenbergMarquardtMinimizer lm;
  ExpectLinearGradients(lp, lm);
}

TEST(Backward, ColumnScalingGivesTheSameGradients) {
  LinearProblem lp(3);
  LevenbergMarquardtMinimizerOptions options;
  options.base_options.column_scaling = ColumnScaling::HessianDiagonal;
  LevenbergMarquardtMinimizer lm(options);
  ExpectLinearGradients(lp, lm);
}

TEST(Backward, EveryLinearSolverGivesTheSameGradients) {
  for (const auto type : test_utils::AvailableSolverTypes(
           {SparseLinearSolverType::cuDSS, SparseLinearSolverType::DenseLDLT,
            SparseLinearSolverType::DenseCholesky, SparseLinearSolverType::DenseQR,
            SparseLinearSolverType::BlockSparsePCG})) {
    SCOPED_TRACE(static_cast<int>(type));
    LinearProblem lp(3);
    LevenbergMarquardtMinimizerOptions options;
    options.base_options.sparse_linear_solver_type = type;
    LevenbergMarquardtMinimizer lm(options);
    ExpectLinearGradients(lp, lm);
  }
}

// x and c both free, joined by the between only: H is singular (a gauge
// freedom). BlockSparseCholesky pins the unknown of a zero pivot, so the
// backward solve returns a particular solution, which gives the exact gradient
// of any gauge-invariant loss: here L = a · (x* - c*), dL/dd = -a. With
// SolutionGradientOptions::damping the system is regular and the result the same.
TEST(Backward, GaugeInvariantLossOnAGaugeFreeProblem) {
  for (const float damping : {0.f, 1e-3f}) {
    SCOPED_TRACE(damping);
    LinearProblem lp(1, /*prior=*/false);
    LevenbergMarquardtMinimizerOptions options;
    LevenbergMarquardtMinimizer lm(options);
    CudaStream stream;
    lm.Minimize(stream.GetStream(), lp.problem);
    SolutionGradient gradient(lm, {damping});
    gradient.Initialize(stream.GetStream(), lp.problem);
    SetCotangent(gradient, 0, {1.f, 2.f, -1.f, -2.f});  // a on x, -a on c
    const auto back = gradient.Backward(stream.GetStream(), lp.problem);
    EXPECT_EQ(back.status, BackwardStatus::kOk) << back.message;
    const auto r = Read(gradient.ResidualCotangents(0), 2);
    EXPECT_NEAR(r[0], 1.f, 1e-3f);  // dL/dd = (∂r/∂d)ᵀ r̄ = -r̄ = -a
    EXPECT_NEAR(r[1], 2.f, 1e-3f);
  }
}

TEST(Backward, IterationCapIsNotConverged) {
  LinearProblem lp(2);
  LevenbergMarquardtMinimizerOptions options;
  options.base_options.max_num_iterations = 1;
  options.initial_lambda = 1e5f;  // a tiny first step: not converged after one
  options.base_options.state_tolerance = 0.f;
  options.base_options.cost_tolerance = 0.f;
  options.relative_reduction_tolerance = 0.f;
  LevenbergMarquardtMinimizer lm(options);
  CudaStream stream;
  const auto forward = lm.Minimize(stream.GetStream(), lp.problem);
  ASSERT_EQ(forward.termination_reason, TerminationReason::MaxIterations) << forward.message;
  SolutionGradient gradient(lm);
  gradient.Initialize(stream.GetStream(), lp.problem);
  SetCotangent(gradient, 0, LinearProblem::Cotangent(2));
  const auto back = gradient.Backward(stream.GetStream(), lp.problem);
  EXPECT_EQ(back.status, BackwardStatus::kNotConverged) << back.message;
  EXPECT_NE(back.message.find("max_num_iterations"), std::string::npos) << back.message;
}

TEST(Backward, RequiresTheProblemSetUpAndLastSolved) {
  LinearProblem lp(1), other(1);
  GaussNewtonMinimizer gn;
  CudaStream stream;
  gn.Minimize(stream.GetStream(), lp.problem);
  SolutionGradient gradient(gn);
  EXPECT_THROW(gradient.Backward(stream.GetStream(), lp.problem), std::invalid_argument);
  gradient.Initialize(stream.GetStream(), other.problem);
  EXPECT_THROW(gradient.Backward(stream.GetStream(), other.problem), std::invalid_argument);
  gradient.Initialize(stream.GetStream(), lp.problem);
  EXPECT_EQ(gradient.Backward(stream.GetStream(), lp.problem).status, BackwardStatus::kOk);
}

TEST(Backward, RejectsSizesChangedSinceInitialize) {
  LinearProblem lp(2);
  GaussNewtonMinimizer gn;
  CudaStream stream;
  gn.Minimize(stream.GetStream(), lp.problem);
  SolutionGradient gradient(gn);
  gradient.Initialize(stream.GetStream(), lp.problem);
  EXPECT_TRUE(gradient.SizesMatch());
  lp.priors.SetNumActiveFactors(1);  // the free columns stay the same, the factors do not
  EXPECT_THROW(gradient.Backward(stream.GetStream(), lp.problem), std::invalid_argument);
  EXPECT_FALSE(gradient.SizesMatch());
}

/** Every state constant: nothing to solve, and every output is zero (not stale). */
TEST(Backward, NoFreeStatesGivesZeroOutputs) {
  CudaStream stream;
  DeviceVector<float> x(std::vector<float>{1.f, 2.f}), z(std::vector<float>{0.f, 0.f});
  DeviceVector<int> constant(std::vector<int>{0});
  VectorStateBatch<2> batch(x.data(), 1, constant.data(), 1);
  batch.SetNumActiveStates(1, 1);
  PriorVectorFactorBatch<2> prior(reinterpret_cast<const Vector<2> *>(z.data()), 1);
  prior.SetNumActiveFactors(1);
  Problem problem;
  problem.AddStateBatch(&batch);
  problem.AddFactorBatch(&prior, {x.data()});
  GaussNewtonMinimizer gn;
  gn.Minimize(stream.GetStream(), problem);
  SolutionGradient gradient(gn);
  gradient.Initialize(stream.GetStream(), problem);
  for (const float *out : {gradient.ResidualCotangents(0), gradient.ConstantStateGradients(0),
                           gradient.Adjoints(0)}) {  // stale values from an earlier call
    THROW_ON_CUDA_ERROR(cudaMemset(const_cast<float *>(out), 0x7f, 2 * sizeof(float)));
  }
  const auto back = gradient.Backward(stream.GetStream(), problem);
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
  EXPECT_EQ(back.status, BackwardStatus::kNoFreeStates) << back.message;
  EXPECT_EQ(Read(gradient.ResidualCotangents(0), 2), (std::vector<float>{0.f, 0.f}));
  EXPECT_EQ(Read(gradient.ConstantStateGradients(0), 2), (std::vector<float>{0.f, 0.f}));
  EXPECT_EQ(Read(gradient.Adjoints(0), 2), (std::vector<float>{0.f, 0.f}));
}

/**
 * x pulled by a Cauchy-robust prior (b = c = 1: ρ' = 1 / (1 + s)) to z_a and a
 * plain prior to z_b. The forward system drops the loss's negative curvature
 * (as Ceres), so the backward pass gives the gradient with the robust weight
 * frozen at the solution, w = ρ'(‖x* - z_a‖²): dL/dz_a = w / (w + 1) a.
 */
TEST(Backward, RobustLossFreezesTheWeightsAtTheSolution) {
  CudaStream stream;
  const std::vector<float> a{0.7f, -1.3f};
  DeviceVector<float> x(std::vector<float>{0.f, 0.f}), za(std::vector<float>{2.f, -1.f}),
      zb(std::vector<float>{0.f, 0.5f});
  VectorStateBatch<2> batch(x.data(), 1);
  batch.SetNumActiveStates(1);
  PriorVectorFactorBatch<2> pa(reinterpret_cast<const Vector<2> *>(za.data()), 1);
  PriorVectorFactorBatch<2> pb(reinterpret_cast<const Vector<2> *>(zb.data()), 1);
  pa.SetNumActiveFactors(1);
  pb.SetNumActiveFactors(1);
  CauchyLossFunctionBatch cauchy(1.f, 1.f);
  Problem problem;
  problem.AddStateBatch(&batch);
  problem.AddFactorBatch(&pa, &cauchy, {x.data()});
  problem.AddFactorBatch(&pb, {x.data()});
  auto lm = test_utils::MakeLevenbergMarquardt(test_utils::ConvergedSolveOptions(), 1e-12f);
  ASSERT_TRUE(lm->Minimize(stream.GetStream(), problem).Converged());
  SolutionGradient gradient(*lm);
  gradient.Initialize(stream.GetStream(), problem);
  SetCotangent(gradient, 0, a);
  EXPECT_EQ(gradient.Backward(stream.GetStream(), problem).status, BackwardStatus::kOk);
  const auto xs = Host(x);
  const float s = (xs[0] - 2.f) * (xs[0] - 2.f) + (xs[1] + 1.f) * (xs[1] + 1.f);
  const float w = 1.f / (1.f + s);
  const auto rb = Read(gradient.ResidualCotangents(0), 2);
  for (int k = 0; k < 2; ++k) EXPECT_NEAR(-rb[k], w / (w + 1.f) * a[k], 1e-4f) << k;
}

/** x pulled to z = (2, 0.5) inside [-1, 1]²: x* = (1, 0.5); dL/dz = (0, a_1). */
TEST(Backward, ActiveBoundsHaveZeroSensitivity) {
  CudaStream stream;
  DeviceVector<float> x(std::vector<float>{0.f, 0.f}), z(std::vector<float>{2.f, 0.5f});
  DeviceVector<float> lower(std::vector<float>{-1.f, -1.f}), upper(std::vector<float>{1.f, 1.f});
  VectorStateBatch<2> batch(x.data(), 1);
  batch.SetNumActiveStates(1);
  batch.SetBounds(lower.data(), upper.data());
  PriorVectorFactorBatch<2> prior(reinterpret_cast<const Vector<2> *>(z.data()), 1);
  prior.SetNumActiveFactors(1);
  Problem problem;
  problem.AddStateBatch(&batch);
  problem.AddFactorBatch(&prior, {x.data()});
  AugmentedLagrangianMinimizerOptions options;
  options.base_options = test_utils::ConvergedSolveOptions();
  AugmentedLagrangianMinimizer al(options);
  al.Minimize(stream.GetStream(), problem);
  const auto xs = Host(x);
  EXPECT_NEAR(xs[0], 1.f, 1e-5f);
  EXPECT_NEAR(xs[1], 0.5f, 1e-5f);
  SolutionGradient gradient(al);
  gradient.Initialize(stream.GetStream(), problem);
  SetCotangent(gradient, 0, {0.7f, -1.3f});
  EXPECT_EQ(gradient.Backward(stream.GetStream(), problem).status, BackwardStatus::kOk);
  const auto rb = Read(gradient.ResidualCotangents(0), 2);
  EXPECT_NEAR(-rb[0], 0.f, 1e-6f);    // held at the bound
  EXPECT_NEAR(-rb[1], -1.3f, 1e-5f);  // free: dx*/dz = 1
}

/**
 * x pulled to z under the equality aᵀx = b (a = (1, 1)):
 * x* = z - a (aᵀz - b) / 2, so for L = w · x*: dL/dz = (I - a aᵀ / 2) w and
 * dL/db = aᵀw / 2. With c = aᵀx - b: dL/db = -r̄_c, dL/dz = -r̄_prior.
 */
TEST(Backward, EqualityConstraintMatchesKkt) {
  CudaStream stream;
  DeviceVector<float> x(std::vector<float>{0.f, 0.f}), z(std::vector<float>{2.f, 0.5f});
  DeviceVector<float> normal(std::vector<float>{1.f, 1.f}), offset(std::vector<float>{1.f});
  VectorStateBatch<2> batch(x.data(), 1);
  batch.SetNumActiveStates(1);
  PriorVectorFactorBatch<2> prior(reinterpret_cast<const Vector<2> *>(z.data()), 1);
  prior.SetNumActiveFactors(1);
  HalfspaceFactorBatch<2> plane(normal.data(), offset.data(), 1);
  plane.SetNumActiveFactors(1);
  ConstraintFactorBatch constraint(&plane, ConstraintKind::kEquality);
  Problem problem;
  problem.AddStateBatch(&batch);
  problem.AddFactorBatch(&prior, {x.data()});
  problem.AddFactorBatch(&constraint, {x.data()});
  AugmentedLagrangianMinimizerOptions options;
  options.base_options = test_utils::ConvergedSolveOptions();
  options.constraint_tolerance = 1e-6f;
  AugmentedLagrangianMinimizer al(options);
  al.Minimize(stream.GetStream(), problem);
  const auto xs = Host(x);
  EXPECT_NEAR(xs[0], 2.f - 0.75f, 1e-4f);
  EXPECT_NEAR(xs[1], 0.5f - 0.75f, 1e-4f);
  const std::vector<float> w{0.7f, -1.3f};
  SolutionGradient gradient(al);
  gradient.Initialize(stream.GetStream(), problem);
  SetCotangent(gradient, 0, w);
  EXPECT_EQ(gradient.Backward(stream.GetStream(), problem).status, BackwardStatus::kOk);
  const auto p = Read(gradient.ResidualCotangents(0), 2);
  const auto c = Read(gradient.ResidualCotangents(1), 1);
  const float aw = w[0] + w[1];
  // O(1/ρ) of the AL penalty: a loose tolerance.
  EXPECT_NEAR(-p[0], w[0] - aw / 2, 2e-2f);
  EXPECT_NEAR(-p[1], w[1] - aw / 2, 2e-2f);
  EXPECT_NEAR(-c[0], aw / 2, 2e-2f);
}

/** Two parallel planes as equalities: every inner solve converges, the outer loop cannot. */
TEST(Backward, StatusIsThatOfTheOuterAugmentedLagrangianLoop) {
  CudaStream stream;
  DeviceVector<float> x(std::vector<float>{0.f, 0.f}), z(std::vector<float>{2.f, 0.5f});
  DeviceVector<float> normals(std::vector<float>{1.f, 1.f, 1.f, 1.f});
  DeviceVector<float> offsets(std::vector<float>{1.f, 3.f});
  VectorStateBatch<2> batch(x.data(), 1);
  batch.SetNumActiveStates(1);
  PriorVectorFactorBatch<2> prior(reinterpret_cast<const Vector<2> *>(z.data()), 1);
  prior.SetNumActiveFactors(1);
  HalfspaceFactorBatch<2> planes(normals.data(), offsets.data(), 2);
  planes.SetNumActiveFactors(2);
  ConstraintFactorBatch constraint(&planes, ConstraintKind::kEquality);
  Problem problem;
  problem.AddStateBatch(&batch);
  problem.AddFactorBatch(&prior, {x.data()});
  problem.AddFactorBatch(&constraint, {x.data(), x.data()});
  AugmentedLagrangianMinimizerOptions options;
  options.base_options.max_num_iterations = 100;
  options.max_outer_iterations = 3;
  AugmentedLagrangianMinimizer al(options);
  const auto summary = al.Minimize(stream.GetStream(), problem);
  ASSERT_FALSE(summary.Converged()) << summary.message;
  SolutionGradient gradient(al);
  gradient.Initialize(stream.GetStream(), problem);
  const auto back = gradient.Backward(stream.GetStream(), problem);
  EXPECT_EQ(back.status, BackwardStatus::kNotConverged) << back.message;
}

/**
 * Three subproblems x_b ≈ c_b - d_b with c_b constant, the middle one with an infinite weight (an
 * infinite Jacobian: its system cannot be factored). Its gradients are zero, not Inf * 0 = NaN,
 * and the others' are exact: dL/dc_b = r̄_b = a_b. With the safety checks the linear solver reports
 * the failure of the whole call: the status is still per subproblem.
 */
TEST(Backward, ASingularSubproblemLeavesTheOthersAlone) {
  for (const bool safety_checks : {false, true}) {
    for (const bool robust : {false, true}) {
      SCOPED_TRACE(testing::Message() << "safety_checks " << safety_checks << " robust " << robust);
      CudaStream stream;
      DeviceVector<float> x(
          std::vector<float>{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 2.f, 1.f, 2.f, 1.f, 2.f});
      DeviceVector<float> d(std::vector<float>(6, 0.5f));
      DeviceVector<float> weights(std::vector<float>{1.f, INFINITY, 1.f});
      DeviceVector<int> constant(std::vector<int>{3, 4, 5});
      DeviceVector<int> problem_ids(std::vector<int>{0, 1, 2, 0, 1, 2});
      VectorStateBatch<2> batch(x.data(), 6, constant.data(), 3);
      batch.SetNumActiveStates(6, 3);
      WeightedFactorBatch<VectorBetweenFactorBatch<2>> weighted(
          weights.data(), 3, reinterpret_cast<const Vector<2> *>(d.data()), 3);
      weighted.SetNumActiveFactors(3);
      CauchyLossFunctionBatch loss(1.f, 1.f);
      std::vector<float *> pointers;
      for (int b = 0; b < 3; ++b) {
        pointers.push_back(x.data() + 6 + 2 * b);
        pointers.push_back(x.data() + 2 * b);
      }
      Problem problem;
      problem.AddStateBatch(&batch);
      if (robust) {
        problem.AddFactorBatch(&weighted, &loss, pointers);
      } else {
        problem.AddFactorBatch(&weighted, pointers);
      }
      problem.SetProblemPartition(3, {problem_ids.data()});
      LevenbergMarquardtMinimizerOptions options;
      options.base_options = test_utils::ConvergedSolveOptions();
      // (A dense factorization is one for every subproblem: it cannot isolate a failure.)
      options.base_options.sparse_linear_solver_type = SparseLinearSolverType::BlockSparseCholesky;
      options.base_options.disable_safety_checks = !safety_checks;
      LevenbergMarquardtMinimizer lm(options);
      lm.Minimize(stream.GetStream(), problem);
      SolutionGradient gradient(lm);
      gradient.Initialize(stream.GetStream(), problem);
      SetCotangent(gradient, 0, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
      const auto back = gradient.Backward(stream.GetStream(), problem);
      EXPECT_EQ(back.status, BackwardStatus::kSingularSystem) << back.message;
      EXPECT_EQ(back.num_problems_by_status[static_cast<int>(BackwardStatus::kSingularSystem)], 1u);
      std::vector<int> status(3);
      THROW_ON_CUDA_ERROR(cudaMemcpy(status.data(), gradient.SubproblemStatuses(), 3 * sizeof(int),
                                     cudaMemcpyDeviceToHost));
      EXPECT_NE(status[0], static_cast<int>(BackwardStatus::kSingularSystem));
      EXPECT_EQ(status[1], static_cast<int>(BackwardStatus::kSingularSystem));
      EXPECT_NE(status[2], static_cast<int>(BackwardStatus::kSingularSystem));
      const auto g = Read(gradient.ConstantStateGradients(0), 12);
      const auto r = Read(gradient.ResidualCotangents(0), 6);
      const std::vector<float> expected{1.f, 2.f, 0.f, 0.f, 5.f, 6.f};
      for (size_t k = 0; k < r.size(); ++k) {
        EXPECT_NEAR(r[k], expected[k], 1e-3f) << k;
        EXPECT_NEAR(g[6 + k], expected[k], 1e-3f) << k;
      }
    }
  }
}

/** A fixed iteration budget does not determine convergence: the status says so. */
TEST(Backward, RealTimeStatusIsNotDetermined) {
  LinearProblem lp(2);
  LevenbergMarquardtMinimizerOptions options;
  options.base_options.real_time = true;
  options.base_options.max_num_iterations = 5;
  LevenbergMarquardtMinimizer lm(options);
  CudaStream stream;
  lm.Minimize(stream.GetStream(), lp.problem);
  SolutionGradient gradient(lm);
  gradient.Initialize(stream.GetStream(), lp.problem);
  const auto back = gradient.Backward(stream.GetStream(), lp.problem);
  EXPECT_EQ(back.status, BackwardStatus::kNotDetermined) << back.message;
  EXPECT_TRUE(back.num_problems_by_status.empty());
}

TEST(Backward, RejectsNegativeAndNonFiniteDamping) {
  LevenbergMarquardtMinimizer lm;
  for (const float damping : {-1.f, INFINITY, NAN}) {
    SCOPED_TRACE(damping);
    EXPECT_THROW(SolutionGradient(lm, {damping}), std::invalid_argument);
  }
}

TEST(Backward, RejectsAMinimizerWithoutABackwardPass) {
  SequentialQuadraticMinimizer sqp;
  try {
    SolutionGradient gradient(sqp);
    FAIL() << "expected std::invalid_argument";
  } catch (const std::invalid_argument &e) {
    EXPECT_NE(std::string(e.what()).find("Fix:"), std::string::npos) << e.what();
  }
}

}  // namespace
}  // namespace cunls
