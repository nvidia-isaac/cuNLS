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

// SequentialQuadraticMinimizer on problems with closed-form solutions:
// projections onto a box (bound constraint batches and box-bounded states), an
// affine subspace (KKT), a batch with one infeasible subproblem, nonlinear
// Hock-Schittkowski problems, an unconstrained problem, and real-time calls
// (fixed budget, CUDA graph capture).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/helper.h"
#include "cunls/common/types.h"
#include "cunls/factor/between/vector_between_factor_batch.h"
#include "cunls/factor/bound_factor_batch.h"
#include "cunls/factor/clearance/se3_sphere_clearance_factor_batch.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/factor/halfspace_factor_batch.h"
#include "cunls/factor/kinematics/link_frame_factor_batch.h"
#include "cunls/factor/kinematics/posture_factor_batch.h"
#include "cunls/factor/prior/prior_vector_factor_batch.h"
#include "cunls/factor/prior/se3_prior_factor_batch.h"
#include "cunls/factor/weighted_factor_batch.h"
#include "cunls/minimizer/constrained/sequential_quadratic_minimizer.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/robustifier/huber_loss_function_batch.h"
#include "cunls/state/articulation_state_batch.h"
#include "cunls/state/articulation_topology.h"
#include "cunls/state/se3_state_batch.h"
#include "cunls/state/vector_state_batch.h"
#include "tests/utils.h"

namespace cunls {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

/** SQP options for converged solves on small problems. */
SequentialQuadraticMinimizerOptions Options() {
  SequentialQuadraticMinimizerOptions options;
  options.base_options.sparse_linear_solver_type = SparseLinearSolverType::DenseLDLT;
  options.base_options.state_tolerance = 1e-10f;
  options.constraint_tolerance = 1e-5f;
  return options;
}

std::vector<int> ToHostInts(const int *device, size_t n) {
  std::vector<int> out(n);
  THROW_ON_CUDA_ERROR(cudaMemcpy(out.data(), device, n * sizeof(int), cudaMemcpyDeviceToHost));
  return out;
}

std::vector<float> ToHostFloats(const float *device, size_t n) {
  std::vector<float> out(n);
  THROW_ON_CUDA_ERROR(cudaMemcpy(out.data(), device, n * sizeof(float), cudaMemcpyDeviceToHost));
  return out;
}

/**
 * min ½‖x - t‖² s.t. lower <= x <= upper over target.size() / Dim states,
 * starting at 0. The bounds are a BoundFactorBatch (constraint rows) or, with
 * `state_bounds`, the states' own box (BoxBoundedStates); with `partitioned`
 * every state is its own subproblem.
 */
template <int Dim>
struct BoxProblem {
  BoxProblem(const std::vector<float> &target, const std::vector<float> &lower,
             const std::vector<float> &upper, bool partitioned, bool state_bounds)
      : target_host(target),
        lower_host(lower),
        upper_host(upper),
        n(target.size() / Dim),
        x(std::vector<float>(target.size(), 0.f)),
        t(target),
        lo(lower),
        hi(upper),
        states(x.data(), n),
        prior(reinterpret_cast<const Vector<Dim> *>(t.data()), n),
        bounds(lo.data(), hi.data(), n) {
    states.SetNumActiveStates(n);
    prior.SetNumActiveFactors(n);
    bounds.SetNumActiveFactors(n);
    std::vector<float *> ptrs;
    std::vector<int> ids_host;
    for (size_t s = 0; s < n; ++s) {
      ptrs.push_back(states.StateDevicePtr(s));
      ids_host.push_back(static_cast<int>(s));
    }
    problem.AddStateBatch(&states);
    problem.AddFactorBatch(&prior, ptrs);
    if (state_bounds) {
      states.SetBounds(lo.data(), hi.data());
    } else {
      problem.AddFactorBatch(&bounds, ptrs);
    }
    if (partitioned) {
      ids = dvector<int>(ids_host);
      problem.SetProblemPartition(n, {ids.data()});
    }
  }

  float Projection(size_t i) const {
    return std::min(std::max(target_host[i], lower_host[i]), upper_host[i]);
  }

  std::vector<float> target_host, lower_host, upper_host;
  size_t n;
  dvector<float> x, t, lo, hi;
  dvector<int> ids;
  VectorStateBatch<Dim> states;
  PriorVectorFactorBatch<Dim> prior;
  BoundFactorBatch<Dim> bounds;
  Problem problem;
};

/** Targets and bounds of the two-state box test (some sides unbounded). */
struct MixedBox {
  std::vector<float> target = {2.f, -3.f, 0.5f, 7.f, -4.f, 0.25f};
  std::vector<float> lower = {-1.f, -1.f, -1.f, -kInf, -2.f, 0.5f};
  std::vector<float> upper = {1.f, 1.f, 1.f, 3.f, kInf, kInf};
};

class SqpBoxTest : public ::testing::TestWithParam<std::tuple<bool, bool>> {};

// x = clamp(t, lo, hi), with the bounds as constraint rows or as state bounds,
// one problem or one subproblem per state.
TEST_P(SqpBoxTest, ProjectsOntoTheBox) {
  const auto [partitioned, state_bounds] = GetParam();
  MixedBox box;
  BoxProblem<3> b(box.target, box.lower, box.upper, partitioned, state_bounds);
  CudaStream stream;
  SequentialQuadraticMinimizer solver(Options());
  const auto summary = solver.Minimize(stream.GetStream(), b.problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  EXPECT_LE(summary.max_violation, 1e-5f);
  const auto result = test_utils::ToHost(b.x);
  for (size_t i = 0; i < result.size(); ++i) {
    EXPECT_NEAR(result[i], b.Projection(i), 1e-4f) << "component " << i;
  }
  const auto status = ToHostInts(solver.SubproblemTerminationReasons(), solver.NumSubproblems());
  for (int s : status) EXPECT_TRUE(IsConvergence(static_cast<TerminationReason>(s)));
}

INSTANTIATE_TEST_SUITE_P(Variants, SqpBoxTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()));

// min ½‖x - t‖² s.t. A x = c (two rows in R^4): x = t - Aᵀ(AAᵀ)⁻¹(At - c).
TEST(SequentialQuadraticMinimizerTest, AffineEqualityMatchesKkt) {
  const std::array<double, 8> A = {1, 2, 0, -1, 0, 1, 3, 1};
  const std::array<double, 2> c = {1, -2};
  const std::array<double, 4> target = {0.3, -1.2, 2.0, 0.7};
  std::array<double, 2> residual{};
  std::array<double, 4> aat{};
  for (int i = 0; i < 2; ++i) {
    residual[i] = -c[i];
    for (int k = 0; k < 4; ++k) residual[i] += A[i * 4 + k] * target[k];
    for (int j = 0; j < 2; ++j) {
      for (int k = 0; k < 4; ++k) aat[i * 2 + j] += A[i * 4 + k] * A[j * 4 + k];
    }
  }
  const double det = aat[0] * aat[3] - aat[1] * aat[2];
  const std::array<double, 2> y = {(aat[3] * residual[0] - aat[1] * residual[1]) / det,
                                   (-aat[2] * residual[0] + aat[0] * residual[1]) / det};
  std::array<double, 4> expected{};
  for (int k = 0; k < 4; ++k) expected[k] = target[k] - A[k] * y[0] - A[4 + k] * y[1];

  CudaStream stream;
  dvector<float> x(std::vector<float>(4, 0.f));
  dvector<float> t(std::vector<float>(target.begin(), target.end()));
  dvector<float> normals(std::vector<float>(A.begin(), A.end()));
  dvector<float> offsets(std::vector<float>(c.begin(), c.end()));
  VectorStateBatch<4> states(x.data(), 1);
  states.SetNumActiveStates(1);
  PriorVectorFactorBatch<4> prior(reinterpret_cast<const Vector<4> *>(t.data()), 1);
  prior.SetNumActiveFactors(1);
  HalfspaceFactorBatch<4> rows(normals.data(), offsets.data(), 2);
  rows.SetNumActiveFactors(2);
  ConstraintFactorBatch constraint(&rows, ConstraintKind::kEquality);
  Problem problem;
  problem.AddStateBatch(&states);
  problem.AddFactorBatch(&prior, {states.StateDevicePtr(0)});
  problem.AddFactorBatch(&constraint, {states.StateDevicePtr(0), states.StateDevicePtr(0)});

  SequentialQuadraticMinimizer solver(Options());
  const auto summary = solver.Minimize(stream.GetStream(), problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  EXPECT_LE(summary.max_violation, 1e-5f);
  // A linear problem: the first QP is exact.
  EXPECT_LE(summary.num_iterations, 3u);
  const auto result = test_utils::ToHost(x);
  for (int k = 0; k < 4; ++k) EXPECT_NEAR(result[k], expected[k], 1e-4) << "component " << k;
}

// A batch where one subproblem is infeasible (lower bound above the upper
// one): it stops as infeasible, and every other subproblem converges to its
// projection.
TEST(SequentialQuadraticMinimizerTest, BatchFinishesBesideAnInfeasibleSubproblem) {
  constexpr int kBatch = 25, kInfeasible = 12;
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> uniform(-3.f, 3.f);
  std::vector<float> target(kBatch), lower(kBatch), upper(kBatch);
  for (int i = 0; i < kBatch; ++i) {
    target[i] = uniform(rng);
    lower[i] = -1.f + 0.02f * i;
    upper[i] = 1.f + 0.02f * i;
  }
  lower[kInfeasible] = 1.f;
  upper[kInfeasible] = -1.f;
  BoxProblem<1> b(target, lower, upper, /*partitioned=*/true, /*state_bounds=*/false);
  CudaStream stream;
  SequentialQuadraticMinimizer solver(Options());
  const auto summary = solver.Minimize(stream.GetStream(), b.problem);
  EXPECT_EQ(summary.termination_reason, TerminationReason::Infeasible) << summary.message;
  EXPECT_EQ(test_utils::NumConverged(summary), static_cast<size_t>(kBatch - 1));
  EXPECT_EQ(summary.NumProblems(TerminationReason::Infeasible), 1u);
  const auto result = test_utils::ToHost(b.x);
  const auto status = ToHostInts(solver.SubproblemTerminationReasons(), kBatch);
  const auto violation = ToHostFloats(solver.SubproblemViolations(), kBatch);
  for (int i = 0; i < kBatch; ++i) {
    if (i == kInfeasible) {
      EXPECT_EQ(status[i], static_cast<int>(TerminationReason::Infeasible));
      EXPECT_GT(violation[i], 0.5f);
      continue;
    }
    EXPECT_TRUE(IsConvergence(static_cast<TerminationReason>(status[i]))) << "subproblem " << i;
    EXPECT_LE(violation[i], 1e-5f) << "subproblem " << i;
    EXPECT_NEAR(result[i], b.Projection(i), 1e-4f) << "subproblem " << i;
  }
}

// Rows of the HS1/HS2/HS6 functions of x = (x1, x2):
//   kind 0: 10 (x2 - x1²)    kind 1: 1 - x1    kind 2: both rows
__global__ void HsRowsKernel(int kind, float const *const *ptrs, float *res, float *jac, int n) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const float *x = ptrs[t];
  const int rows = kind == 2 ? 2 : 1;
  int r = t * rows;
  if (kind != 1) {
    res[r] = 10.f * (x[1] - x[0] * x[0]);
    if (jac) {
      jac[2 * r] = -20.f * x[0];
      jac[2 * r + 1] = 10.f;
    }
    ++r;
  }
  if (kind != 0) {
    res[r] = 1.f - x[0];
    if (jac) {
      jac[2 * r] = -1.f;
      jac[2 * r + 1] = 0.f;
    }
  }
}

class HsRows : public FactorBatch {
 public:
  explicit HsRows(int kind) : FactorBatch(1), kind_(kind) {}
  size_t ResidualsSize() const override { return kind_ == 2 ? 2 : 1; }
  std::vector<size_t> StateSizes() const override { return {2}; }
  bool Evaluate(float *residuals, float *jacobians, float const *const *state_pointers,
                cudaStream_t stream, const int *, size_t num_factor_ids) const override {
    const int n = static_cast<int>(num_factor_ids == 0 ? NumActiveFactors() : num_factor_ids);
    HsRowsKernel<<<1, 32, 0, stream>>>(kind_, state_pointers, residuals, jacobians, n);
    return cudaGetLastError() == cudaSuccess;
  }

 private:
  int kind_;
};

// HS6: min (1 - x1)²  s.t.  10 (x2 - x1²) = 0, from (-1.2, 1); x* = (1, 1).
TEST(SequentialQuadraticMinimizerTest, Hs6NonlinearEquality) {
  CudaStream stream;
  dvector<float> x(std::vector<float>{-1.2f, 1.f});
  VectorStateBatch<2> states(x.data(), 1);
  states.SetNumActiveStates(1);
  HsRows objective(1), curve(0);
  objective.SetNumActiveFactors(1);
  curve.SetNumActiveFactors(1);
  ConstraintFactorBatch constraint(&curve, ConstraintKind::kEquality);
  Problem problem;
  problem.AddStateBatch(&states);
  problem.AddFactorBatch(&objective, {states.StateDevicePtr(0)});
  problem.AddFactorBatch(&constraint, {states.StateDevicePtr(0)});
  const auto summary =
      SequentialQuadraticMinimizer(Options()).Minimize(stream.GetStream(), problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  EXPECT_LE(summary.max_violation, 1e-5f);
  const auto result = test_utils::ToHost(x);
  EXPECT_NEAR(result[0], 1.f, 1e-3f);
  EXPECT_NEAR(result[1], 1.f, 1e-3f);
}

// HS2: min 100 (x2 - x1²)² + (1 - x1)²  s.t.  x2 >= 1.5; x* = (1.2243707, 1.5),
// with the bound as a constraint batch and as a state bound.
TEST(SequentialQuadraticMinimizerTest, Hs2ActiveBound) {
  for (bool state_bounds : {false, true}) {
    CudaStream stream;
    dvector<float> x(std::vector<float>{2.f, 1.f});
    dvector<float> lo(std::vector<float>{-kInf, 1.5f}), hi(std::vector<float>{kInf, kInf});
    VectorStateBatch<2> states(x.data(), 1);
    states.SetNumActiveStates(1);
    HsRows objective(2);
    objective.SetNumActiveFactors(1);
    BoundFactorBatch<2> bounds(lo.data(), hi.data(), 1);
    bounds.SetNumActiveFactors(1);
    Problem problem;
    problem.AddStateBatch(&states);
    problem.AddFactorBatch(&objective, {states.StateDevicePtr(0)});
    if (state_bounds) {
      states.SetBounds(lo.data(), hi.data());
    } else {
      problem.AddFactorBatch(&bounds, {states.StateDevicePtr(0)});
    }
    const auto summary =
        SequentialQuadraticMinimizer(Options()).Minimize(stream.GetStream(), problem);
    EXPECT_TRUE(summary.Converged()) << summary.message << " (state_bounds " << state_bounds << ")";
    const auto result = test_utils::ToHost(x);
    EXPECT_NEAR(result[0], 1.2243707f, 2e-4f) << "state_bounds " << state_bounds;
    EXPECT_NEAR(result[1], 1.5f, 2e-4f) << "state_bounds " << state_bounds;
  }
}

// The warm-started interior point (qp_warm_start) reaches the same solutions:
// HS6 (curved equality), HS2 (active bound) and a partitioned box projection.
TEST(SequentialQuadraticMinimizerTest, WarmStartedQpReachesTheSameSolutions) {
  SequentialQuadraticMinimizerOptions options = Options();
  options.qp_warm_start = true;
  {
    CudaStream stream;
    dvector<float> x(std::vector<float>{-1.2f, 1.f});
    VectorStateBatch<2> states(x.data(), 1);
    states.SetNumActiveStates(1);
    HsRows objective(1), curve(0);
    objective.SetNumActiveFactors(1);
    curve.SetNumActiveFactors(1);
    ConstraintFactorBatch constraint(&curve, ConstraintKind::kEquality);
    Problem problem;
    problem.AddStateBatch(&states);
    problem.AddFactorBatch(&objective, {states.StateDevicePtr(0)});
    problem.AddFactorBatch(&constraint, {states.StateDevicePtr(0)});
    const auto summary =
        SequentialQuadraticMinimizer(options).Minimize(stream.GetStream(), problem);
    EXPECT_TRUE(summary.Converged()) << summary.message;
    const auto result = test_utils::ToHost(x);
    EXPECT_NEAR(result[0], 1.f, 1e-3f);
    EXPECT_NEAR(result[1], 1.f, 1e-3f);
  }
  {
    CudaStream stream;
    dvector<float> x(std::vector<float>{2.f, 1.f});
    dvector<float> lo(std::vector<float>{-kInf, 1.5f}), hi(std::vector<float>{kInf, kInf});
    VectorStateBatch<2> states(x.data(), 1);
    states.SetNumActiveStates(1);
    states.SetBounds(lo.data(), hi.data());
    HsRows objective(2);
    objective.SetNumActiveFactors(1);
    Problem problem;
    problem.AddStateBatch(&states);
    problem.AddFactorBatch(&objective, {states.StateDevicePtr(0)});
    const auto summary =
        SequentialQuadraticMinimizer(options).Minimize(stream.GetStream(), problem);
    EXPECT_TRUE(summary.Converged()) << summary.message;
    const auto result = test_utils::ToHost(x);
    EXPECT_NEAR(result[0], 1.2243707f, 2e-4f);
    EXPECT_NEAR(result[1], 1.5f, 2e-4f);
  }
  {
    MixedBox box;
    BoxProblem<3> b(box.target, box.lower, box.upper, /*partitioned=*/true,
                    /*state_bounds=*/false);
    CudaStream stream;
    // The second call reuses the structure, so its first QP starts from the rows of the last
    // QP of the first call (at the solution): it needs no more interior-point iterations.
    SequentialQuadraticMinimizerOptions reused = options;
    reused.base_options.reuse_structure = true;
    SequentialQuadraticMinimizer solver(reused);
    size_t first_qp_iterations = 0;
    for (int call = 0; call < 2; ++call) {
      const auto summary = solver.Minimize(stream.GetStream(), b.problem);
      EXPECT_TRUE(summary.Converged()) << summary.message;
      if (call == 0) {
        first_qp_iterations = summary.num_inner_iterations;
      } else {
        EXPECT_LE(summary.num_inner_iterations, first_qp_iterations);
      }
      const auto result = test_utils::ToHost(b.x);
      for (size_t i = 0; i < result.size(); ++i) {
        EXPECT_NEAR(result[i], b.Projection(i), 1e-4f) << "call " << call << ", component " << i;
      }
    }
  }
}

// Without constraints the method is Gauss-Newton with a line search.
TEST(SequentialQuadraticMinimizerTest, UnconstrainedProblem) {
  CudaStream stream;
  dvector<float> x(std::vector<float>{-1.2f, 1.f});
  VectorStateBatch<2> states(x.data(), 1);
  states.SetNumActiveStates(1);
  HsRows rosenbrock(2);
  rosenbrock.SetNumActiveFactors(1);
  Problem problem;
  problem.AddStateBatch(&states);
  problem.AddFactorBatch(&rosenbrock, {states.StateDevicePtr(0)});
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.max_num_iterations = 100;
  options.base_options.max_line_search_steps = 20;
  const auto summary = SequentialQuadraticMinimizer(options).Minimize(stream.GetStream(), problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  const auto result = test_utils::ToHost(x);
  EXPECT_NEAR(result[0], 1.f, 1e-3f);
  EXPECT_NEAR(result[1], 1.f, 1e-3f);
}

// Real time: a fixed budget reads nothing back until the end, reaches the
// converged answer, and is capturable in a CUDA graph after Initialize().
TEST(SequentialQuadraticMinimizerTest, RealTimeBudgetAndGraphCapture) {
  MixedBox box;
  BoxProblem<3> b(box.target, box.lower, box.upper, /*partitioned=*/true,
                  /*state_bounds=*/false);
  CudaStream stream;
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.real_time = true;
  options.base_options.reuse_structure = true;
  options.base_options.max_num_iterations = 4;
  SequentialQuadraticMinimizer solver(options);
  solver.Initialize(stream.GetStream(), b.problem);
  cudaGraph_t graph;
  THROW_ON_CUDA_ERROR(cudaStreamBeginCapture(stream.GetStream(), cudaStreamCaptureModeThreadLocal));
  const auto summary = solver.Minimize(stream.GetStream(), b.problem);
  THROW_ON_CUDA_ERROR(cudaStreamEndCapture(stream.GetStream(), &graph));
  EXPECT_EQ(summary.termination_reason, TerminationReason::NotDetermined);
  cudaGraphExec_t exec;
  THROW_ON_CUDA_ERROR(cudaGraphInstantiate(&exec, graph, 0));
  THROW_ON_CUDA_ERROR(cudaGraphLaunch(exec, stream.GetStream()));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
  const auto result = test_utils::ToHost(b.x);
  for (size_t i = 0; i < result.size(); ++i) {
    EXPECT_NEAR(result[i], b.Projection(i), 1e-4f) << "component " << i;
  }
  THROW_ON_CUDA_ERROR(cudaGraphExecDestroy(exec));
  THROW_ON_CUDA_ERROR(cudaGraphDestroy(graph));
}

/**
 * B chains of n 2-D states (stage k = state k, one subproblem per chain):
 * pulled to random targets and smoothed; component 0 within [-1, 1] (state
 * bounds); steps x_{k+1} - x_k <= 0.4 per component (linear inequalities);
 * the last state's components equal to 0.3 (an equality). Starts at 0.
 */
struct ConstrainedChains {
  ConstrainedChains(int B, int n)
      : total(B * n),
        x(std::vector<float>(2 * total, 0.f)),
        t(Targets(2 * total)),
        lo(Bound(total, -1.f)),
        hi(Bound(total, 1.f)),
        step_limit(std::vector<float>(2 * total, 0.4f)),
        end(std::vector<float>(2 * B, 0.3f)),
        zero(std::vector<float>(2 * total, 0.f)),
        states(x.data(), total),
        prior(reinterpret_cast<const Vector<2> *>(t.data()), total),
        smooth(3.f, reinterpret_cast<const Vector<2> *>(zero.data()), total),
        steps(reinterpret_cast<const Vector<2> *>(step_limit.data()), total),
        last(reinterpret_cast<const Vector<2> *>(end.data()), B),
        step_rows(&steps, ConstraintKind::kInequality),
        end_rows(&last, ConstraintKind::kEquality) {
    states.SetNumActiveStates(total);
    states.SetBounds(lo.data(), hi.data());
    prior.SetNumActiveFactors(total);
    smooth.SetNumActiveFactors(B * (n - 1));
    steps.SetNumActiveFactors(B * (n - 1));
    last.SetNumActiveFactors(B);
    std::vector<float *> all, pairs, forward, ends;
    std::vector<int> ids, stages;
    for (int b = 0; b < B; ++b) {
      for (int k = 0; k < n; ++k) {
        all.push_back(states.StateDevicePtr(b * n + k));
        ids.push_back(b);
        stages.push_back(k);
        if (k + 1 < n) {
          pairs.push_back(states.StateDevicePtr(b * n + k));
          pairs.push_back(states.StateDevicePtr(b * n + k + 1));
          forward.push_back(states.StateDevicePtr(b * n + k + 1));
          forward.push_back(states.StateDevicePtr(b * n + k));
        }
      }
      ends.push_back(states.StateDevicePtr(b * n + n - 1));
    }
    problem.AddStateBatch(&states);
    problem.AddFactorBatch(&prior, all);
    problem.AddFactorBatch(&smooth, pairs);
    problem.AddFactorBatch(&step_rows, forward);
    problem.AddFactorBatch(&end_rows, ends);
    d_ids = dvector<int>(ids);
    d_stages = dvector<int>(stages);
    problem.SetProblemPartition(B, {d_ids.data()});
    problem.SetStateStages({d_stages.data()});
  }

  static std::vector<float> Targets(int n) {
    std::mt19937 rng(3);
    std::normal_distribution<float> normal(0.f, 1.5f);
    std::vector<float> v(n);
    for (float &e : v) {
      e = normal(rng);
    }
    return v;
  }

  static std::vector<float> Bound(int total, float value) {
    std::vector<float> v(2 * total, value > 0 ? kInf : -kInf);
    for (int s = 0; s < total; ++s) {
      v[2 * s] = value;
    }
    return v;
  }

  int total;
  dvector<float> x, t, lo, hi, step_limit, end, zero;
  dvector<int> d_ids, d_stages;
  VectorStateBatch<2> states;
  PriorVectorFactorBatch<2> prior;
  WeightedFactorBatch<VectorBetweenFactorBatch<2>> smooth;
  VectorBetweenFactorBatch<2> steps;
  PriorVectorFactorBatch<2> last;
  ConstraintFactorBatch step_rows, end_rows;
  Problem problem;
};

class SqpSolverTest : public ::testing::TestWithParam<SparseLinearSolverType> {};

// The same constrained chains with every linear solver: the solutions agree
// with the dense LDLT reference, whatever each backend's factorization and
// second solve per interior-point iteration (predictor and corrector).
TEST_P(SqpSolverTest, SolutionsAgreeWithTheDenseReference) {
  const SparseLinearSolverType type = GetParam();
  if (type == SparseLinearSolverType::cuDSS && !test_utils::kCuDSSEnabled) {
    GTEST_SKIP() << "built without cuDSS";
  }
  constexpr int B = 6, n = 12;
  CudaStream stream;
  ConstrainedChains reference(B, n);
  const auto ref_summary =
      SequentialQuadraticMinimizer(Options()).Minimize(stream.GetStream(), reference.problem);
  ASSERT_TRUE(ref_summary.Converged()) << ref_summary.message;
  const auto expected = test_utils::ToHost(reference.x);

  ConstrainedChains chains(B, n);
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.sparse_linear_solver_type = type;
  SequentialQuadraticMinimizer solver(options);
  const auto summary = solver.Minimize(stream.GetStream(), chains.problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  EXPECT_LE(summary.max_violation, 1e-4f);
  const auto result = test_utils::ToHost(chains.x);
  // A looser tolerance for the iterative solver.
  const float tolerance = type == SparseLinearSolverType::BlockSparsePCG ? 2e-2f : 2e-3f;
  for (size_t i = 0; i < result.size(); ++i) {
    EXPECT_NEAR(result[i], expected[i], tolerance) << "entry " << i;
  }
}

INSTANTIATE_TEST_SUITE_P(Solvers, SqpSolverTest,
                         ::testing::Values(SparseLinearSolverType::BlockSparseCholesky,
                                           SparseLinearSolverType::BlockTridiagonal,
                                           SparseLinearSolverType::DenseCholesky,
                                           SparseLinearSolverType::DenseQR,
                                           SparseLinearSolverType::cuDSS,
                                           SparseLinearSolverType::BlockSparsePCG));

/** min ½‖x - t‖² s.t. A x = c in R^4 (two rows): its states, factors and closed form. */
struct AffineEquality {
  /** @param scale The constraint batch's row scale s (the rows s (A x - c) = 0). */
  explicit AffineEquality(float scale = 1.f)
      : x(std::vector<float>(4, 0.f)),
        t(std::vector<float>(target.begin(), target.end())),
        normals(std::vector<float>(A.begin(), A.end())),
        offsets(std::vector<float>(c.begin(), c.end())),
        states(x.data(), 1),
        prior(reinterpret_cast<const Vector<4> *>(t.data()), 1),
        rows(normals.data(), offsets.data(), 2),
        constraint(&rows, ConstraintKind::kEquality, scale) {
    states.SetNumActiveStates(1);
    prior.SetNumActiveFactors(1);
    rows.SetNumActiveFactors(2);
    problem.AddStateBatch(&states);
  }

  /** The KKT multipliers y = (A Aᵀ)⁻¹ (A t - c) and the solution t - Aᵀ y. */
  void Solution(std::array<double, 2> &y, std::array<double, 4> &solution) const {
    std::array<double, 2> residual{};
    std::array<double, 4> aat{};
    for (int i = 0; i < 2; ++i) {
      residual[i] = -c[i];
      for (int k = 0; k < 4; ++k) {
        residual[i] += A[i * 4 + k] * target[k];
      }
      for (int j = 0; j < 2; ++j) {
        for (int k = 0; k < 4; ++k) {
          aat[i * 2 + j] += A[i * 4 + k] * A[j * 4 + k];
        }
      }
    }
    const double det = aat[0] * aat[3] - aat[1] * aat[2];
    y = {(aat[3] * residual[0] - aat[1] * residual[1]) / det,
         (-aat[2] * residual[0] + aat[0] * residual[1]) / det};
    for (int k = 0; k < 4; ++k) {
      solution[k] = target[k] - A[k] * y[0] - A[4 + k] * y[1];
    }
  }

  const std::array<double, 8> A = {1, 2, 0, -1, 0, 1, 3, 1};
  const std::array<double, 2> c = {1, -2};
  const std::array<double, 4> target = {0.3, -1.2, 2.0, 0.7};
  dvector<float> x, t, normals, offsets;
  VectorStateBatch<4> states;
  PriorVectorFactorBatch<4> prior;
  HalfspaceFactorBatch<4> rows;
  ConstraintFactorBatch constraint;
  Problem problem;
};

// The multipliers written to the constraint batch are the KKT multipliers of
// L = f + λᵀc, for the constraint rows as evaluated (here r = aᵀx - b).
TEST(SequentialQuadraticMinimizerTest, MultipliersAreTheKktMultipliers) {
  AffineEquality p;
  p.problem.AddFactorBatch(&p.prior, {p.states.StateDevicePtr(0)});
  p.problem.AddFactorBatch(&p.constraint, {p.states.StateDevicePtr(0), p.states.StateDevicePtr(0)});
  CudaStream stream;
  const auto summary =
      SequentialQuadraticMinimizer(Options()).Minimize(stream.GetStream(), p.problem);
  ASSERT_TRUE(summary.Converged()) << summary.message;
  std::array<double, 2> y{};
  std::array<double, 4> expected{};
  p.Solution(y, expected);
  const auto lambda = ToHostFloats(p.constraint.Multipliers(), 2);
  for (int i = 0; i < 2; ++i) {
    EXPECT_NEAR(lambda[i], y[i], 1e-3) << "row " << i;
  }
}

// Numeric Jacobians of a constraint batch (its scaled rows differentiated by
// finite differences) and a robust loss on the objective (Huber, quadratic
// here) give the closed-form solution.
TEST(SequentialQuadraticMinimizerTest, NumericConstraintJacobiansAndRobustObjective) {
  AffineEquality p;
  HuberLossFunctionBatch huber(100.f);
  p.problem.AddFactorBatch(&p.prior, &huber, {p.states.StateDevicePtr(0)});
  p.problem.AddFactorBatch(&p.constraint, {p.states.StateDevicePtr(0), p.states.StateDevicePtr(0)},
                           JacobianMode::kNumeric);
  CudaStream stream;
  const auto summary =
      SequentialQuadraticMinimizer(Options()).Minimize(stream.GetStream(), p.problem);
  ASSERT_TRUE(summary.Converged()) << summary.message;
  std::array<double, 2> y{};
  std::array<double, 4> expected{};
  p.Solution(y, expected);
  const auto result = test_utils::ToHost(p.x);
  for (int k = 0; k < 4; ++k) {
    EXPECT_NEAR(result[k], expected[k], 2e-3) << "component " << k;
  }
}

// Numeric Jacobians of scaled constraint rows: the scale s is differentiated
// with the rows (the same solution), and the multipliers are those of the
// scaled rows, y / s.
TEST(SequentialQuadraticMinimizerTest, NumericJacobiansOfScaledConstraintRows) {
  constexpr float kScale = 4.f;
  AffineEquality p(kScale);
  p.problem.AddFactorBatch(&p.prior, {p.states.StateDevicePtr(0)});
  p.problem.AddFactorBatch(&p.constraint, {p.states.StateDevicePtr(0), p.states.StateDevicePtr(0)},
                           JacobianMode::kNumeric);
  CudaStream stream;
  const auto summary =
      SequentialQuadraticMinimizer(Options()).Minimize(stream.GetStream(), p.problem);
  ASSERT_TRUE(summary.Converged()) << summary.message;
  std::array<double, 2> y{};
  std::array<double, 4> expected{};
  p.Solution(y, expected);
  const auto result = test_utils::ToHost(p.x);
  for (int k = 0; k < 4; ++k) {
    EXPECT_NEAR(result[k], expected[k], 2e-3) << "component " << k;
  }
  const auto lambda = ToHostFloats(p.constraint.Multipliers(), 2);
  for (int i = 0; i < 2; ++i) {
    EXPECT_NEAR(lambda[i], y[i] / kScale, 2e-3) << "row " << i;
  }
}

// A captured call that would synchronize throws before any work, leaving the
// capture valid: a numerically differentiated objective or constraint batch,
// and solver safety checks (they read failures back after every solve).
TEST(SequentialQuadraticMinimizerTest, CaptureRejectsCallsThatSynchronize) {
  enum Case { kNumericObjective, kNumericConstraint, kSafetyChecks };
  for (Case c : {kNumericObjective, kNumericConstraint, kSafetyChecks}) {
    AffineEquality p;
    p.problem.AddFactorBatch(
        &p.prior, {p.states.StateDevicePtr(0)},
        c == kNumericObjective ? JacobianMode::kNumeric : JacobianMode::kAnalytic);
    p.problem.AddFactorBatch(
        &p.constraint, {p.states.StateDevicePtr(0), p.states.StateDevicePtr(0)},
        c == kNumericConstraint ? JacobianMode::kNumeric : JacobianMode::kAnalytic);
    SequentialQuadraticMinimizerOptions options = Options();
    options.base_options.real_time = true;
    options.base_options.reuse_structure = true;
    options.base_options.disable_safety_checks = c != kSafetyChecks;
    SequentialQuadraticMinimizer solver(options);
    CudaStream stream;
    solver.Initialize(stream.GetStream(), p.problem);
    ASSERT_EQ(cudaStreamBeginCapture(stream.GetStream(), cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    EXPECT_THROW(solver.Minimize(stream.GetStream(), p.problem), std::invalid_argument)
        << "case " << c;
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamEndCapture(stream.GetStream(), &graph), cudaSuccess)
        << "the rejected call must not have invalidated the capture (case " << c << ")";
    cudaGraphDestroy(graph);
  }
}

// The QP warm start is decided on the device: replays of a captured call
// warm-start from the previous replay's rows, exactly as direct calls do.
TEST(SequentialQuadraticMinimizerTest, ReplayedGraphWarmStartsLikeDirectCalls) {
  MixedBox box;
  BoxProblem<3> b(box.target, box.lower, box.upper, /*partitioned=*/true,
                  /*state_bounds=*/false);
  const std::vector<float> initial = test_utils::ToHost(b.x);
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.real_time = true;
  options.base_options.reuse_structure = true;
  options.base_options.max_num_iterations = 1;
  options.qp_iterations = 2;  // a short budget: the start matters
  options.qp_warm_start = true;
  CudaStream stream;
  auto restore = [&]() {
    THROW_ON_CUDA_ERROR(cudaMemcpy(b.x.data(), initial.data(), initial.size() * sizeof(float),
                                   cudaMemcpyHostToDevice));
  };
  // Direct calls, warm and cold started.
  auto direct_calls = [&](bool warm) {
    restore();
    SequentialQuadraticMinimizerOptions direct_options = options;
    direct_options.qp_warm_start = warm;
    SequentialQuadraticMinimizer solver(direct_options);
    solver.Initialize(stream.GetStream(), b.problem);
    std::vector<std::vector<float>> results;
    for (int call = 0; call < 3; ++call) {
      solver.Minimize(stream.GetStream(), b.problem);
      results.push_back(test_utils::ToHost(b.x));
    }
    return results;
  };
  const std::vector<std::vector<float>> direct = direct_calls(true);
  const std::vector<std::vector<float>> cold = direct_calls(false);
  // The test needs the start to matter: warm and cold calls differ after the first.
  float start_effect = 0.f;
  for (size_t i = 0; i < direct[2].size(); ++i) {
    start_effect = std::max(start_effect, std::abs(direct[2][i] - cold[2][i]));
  }
  ASSERT_GT(start_effect, 1e-4f) << "the warm start does not change this problem's steps";
  // Replays of one captured call.
  restore();
  SequentialQuadraticMinimizer solver(options);
  solver.Initialize(stream.GetStream(), b.problem);
  cudaGraph_t graph = nullptr;
  THROW_ON_CUDA_ERROR(cudaStreamBeginCapture(stream.GetStream(), cudaStreamCaptureModeThreadLocal));
  solver.Minimize(stream.GetStream(), b.problem);
  THROW_ON_CUDA_ERROR(cudaStreamEndCapture(stream.GetStream(), &graph));
  cudaGraphExec_t exec = nullptr;
  THROW_ON_CUDA_ERROR(cudaGraphInstantiate(&exec, graph, 0));
  for (int call = 0; call < 3; ++call) {
    THROW_ON_CUDA_ERROR(cudaGraphLaunch(exec, stream.GetStream()));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
    const std::vector<float> replayed = test_utils::ToHost(b.x);
    for (size_t i = 0; i < replayed.size(); ++i) {
      EXPECT_NEAR(replayed[i], direct[call][i], 1e-6f) << "call " << call << ", component " << i;
    }
  }
  THROW_ON_CUDA_ERROR(cudaGraphExecDestroy(exec));
  THROW_ON_CUDA_ERROR(cudaGraphDestroy(graph));
}

// A constraint batch with a robust loss is rejected (constraints are hard).
TEST(SequentialQuadraticMinimizerTest, RejectsARobustLossOnAConstraint) {
  AffineEquality p;
  HuberLossFunctionBatch huber(1.f);
  p.problem.AddFactorBatch(&p.prior, {p.states.StateDevicePtr(0)});
  p.problem.AddFactorBatch(&p.constraint, &huber,
                           {p.states.StateDevicePtr(0), p.states.StateDevicePtr(0)});
  CudaStream stream;
  SequentialQuadraticMinimizer solver(Options());
  EXPECT_THROW(solver.Minimize(stream.GetStream(), p.problem), std::invalid_argument);
}

/** Row-major 4x4 SE(3) matrix of a rotation about z by `angle` and translation `t`. */
std::array<float, 16> Pose3(float angle, std::array<float, 3> t) {
  const float c = std::cos(angle), s = std::sin(angle);
  return {c, -s, 0, t[0], s, c, 0, t[1], 0, 0, 1, t[2], 0, 0, 0, 1};
}

// SE(3) poses pulled to targets inside spheres they must stay out of: each
// ends on the sphere (radius + margin) along the ray from the centre to its
// target, with the target's rotation; one subproblem per pose, one pose's
// target outside its sphere (inactive constraint).
TEST(SequentialQuadraticMinimizerTest, SE3PosesLeaveTheirSpheres) {
  constexpr int n = 3;
  const std::array<std::array<float, 3>, n> targets = {
      {{0.1f, 0.05f, 0.f}, {1.f, 2.f, 3.f}, {-0.2f, 0.1f, 0.15f}}};
  const std::array<std::array<float, 4>, n> spheres = {
      {{0.f, 0.f, 0.f, 0.5f}, {1.f, 2.f, 2.f, 0.5f}, {0.f, 0.f, 0.f, 0.4f}}};
  constexpr float margin = 0.1f;
  std::vector<float> x0, t, o;
  for (int i = 0; i < n; ++i) {
    const auto start = Pose3(0.f, {0.f, 0.f, 0.f});
    const auto goal = Pose3(0.3f * (i + 1), targets[i]);
    x0.insert(x0.end(), start.begin(), start.end());
    t.insert(t.end(), goal.begin(), goal.end());
    o.insert(o.end(), spheres[i].begin(), spheres[i].end());
  }
  // Start next to (not at) the centre, where the clearance has a gradient.
  x0[3] = 0.01f;
  x0[16 + 3] = 0.6f, x0[16 + 7] = 1.8f, x0[16 + 11] = 2.9f;
  x0[32 + 7] = 0.01f;
  dvector<float> x(x0), d_t(t), d_o(o);
  SE3StateBatch states(x.data(), n);
  states.SetNumActiveStates(n);
  SE3PriorFactorBatch prior(reinterpret_cast<const SE3Transform *>(d_t.data()), n);
  prior.SetNumActiveFactors(n);
  SE3SphereClearanceFactorBatch clearance(d_o.data(), margin, n);
  clearance.SetNumActiveFactors(n);
  ConstraintFactorBatch keep_out(&clearance, ConstraintKind::kInequality);
  Problem problem;
  problem.AddStateBatch(&states);
  std::vector<float *> ptrs;
  for (int i = 0; i < n; ++i) {
    ptrs.push_back(states.StateDevicePtr(i));
  }
  problem.AddFactorBatch(&prior, ptrs);
  problem.AddFactorBatch(&keep_out, ptrs);
  dvector<int> ids(std::vector<int>{0, 1, 2});
  problem.SetProblemPartition(n, {ids.data()});
  CudaStream stream;
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.sparse_linear_solver_type = SparseLinearSolverType::BlockSparseCholesky;
  const auto summary = SequentialQuadraticMinimizer(options).Minimize(stream.GetStream(), problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  const auto result = test_utils::ToHost(x);
  for (int i = 0; i < n; ++i) {
    std::array<double, 3> expected{};
    double dist = 0;
    for (int k = 0; k < 3; ++k) {
      dist += std::pow(targets[i][k] - spheres[i][k], 2);
    }
    dist = std::sqrt(dist);
    const double r = spheres[i][3] + margin;
    for (int k = 0; k < 3; ++k) {
      const double d = targets[i][k] - spheres[i][k];
      expected[k] = dist >= r ? targets[i][k] : spheres[i][k] + r * d / dist;
    }
    for (int k = 0; k < 3; ++k) {
      EXPECT_NEAR(result[16 * i + 4 * k + 3], expected[k], 2e-3) << "pose " << i << " axis " << k;
    }
    // The rotation is the target's.
    for (int e : {0, 1, 4, 5}) {
      EXPECT_NEAR(result[16 * i + e], t[16 * i + e], 2e-3) << "pose " << i << " entry " << e;
    }
  }
}

/** A 7-DOF arm: revolute joints alternating about z and y, 0.3 m links, limits ±(2.4, 1.6). */
ArticulationDescription Arm() {
  ArticulationDescription d;
  d.joint_q_start = d.joint_qd_start = {0};
  for (int j = 0; j < 7; ++j) {
    const bool z = j % 2 == 0;
    d.joint_type.push_back(static_cast<int>(ArticulationJointType::kRevolute));
    d.joint_parent.push_back(j - 1);
    d.joint_child.push_back(j);
    const std::array<float, 7> xp = {0.f, 0.f, j == 0 ? 0.1f : 0.3f, 0.f, 0.f, 0.f, 1.f};
    const std::array<float, 7> xc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f};
    d.joint_X_p.insert(d.joint_X_p.end(), xp.begin(), xp.end());
    d.joint_X_c.insert(d.joint_X_c.end(), xc.begin(), xc.end());
    d.joint_dof_dim.push_back(0);
    d.joint_dof_dim.push_back(0);
    d.joint_q_start.push_back(j + 1);
    d.joint_qd_start.push_back(j + 1);
    d.joint_axis.insert(d.joint_axis.end(), {0.f, z ? 0.f : 1.f, z ? 1.f : 0.f});
    d.limit_lower.push_back(z ? -2.4f : -1.6f);
    d.limit_upper.push_back(z ? 2.4f : 1.6f);
  }
  return d;
}

/** End-effector position of Arm() at q (float64 forward kinematics). */
std::array<double, 3> ArmTip(const ArticulationDescription &d, const float *q) {
  using M = std::array<double, 16>;
  auto mul = [](const M &a, const M &b) {
    M c{};
    for (int r = 0; r < 4; ++r) {
      for (int k = 0; k < 4; ++k) {
        for (int i = 0; i < 4; ++i) {
          c[4 * r + k] += a[4 * r + i] * b[4 * i + k];
        }
      }
    }
    return c;
  };
  M T = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  for (size_t j = 0; j < d.joint_type.size(); ++j) {
    M X = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    X[3] = d.joint_X_p[7 * j];
    X[7] = d.joint_X_p[7 * j + 1];
    X[11] = d.joint_X_p[7 * j + 2];
    const float *a = d.joint_axis.data() + 3 * j;
    const double c = std::cos(q[j]), s = std::sin(q[j]), k = 1 - c;
    const M R = {c + k * a[0] * a[0],
                 k * a[0] * a[1] - s * a[2],
                 k * a[0] * a[2] + s * a[1],
                 0,
                 k * a[0] * a[1] + s * a[2],
                 c + k * a[1] * a[1],
                 k * a[1] * a[2] - s * a[0],
                 0,
                 k * a[0] * a[2] - s * a[1],
                 k * a[1] * a[2] + s * a[0],
                 c + k * a[2] * a[2],
                 0,
                 0,
                 0,
                 0,
                 1};
    T = mul(mul(T, X), R);
  }
  return {T[3], T[7], T[11]};
}

// An articulated arm (joint limits as state bounds) whose end effector must
// reach a point exactly (an equality through LinkFrameFactorBatch), with a
// posture term whose nominal joint 1 lies beyond its limit. The point is the
// tip of q* (joint 1 at its limit, the others nominal): q* minimizes the
// posture over the box and reaches the point, so it is the solution, with
// the bound active and the equality's multiplier 0.
TEST(SequentialQuadraticMinimizerTest, ArmReachesAPointWithAnActiveLimit) {
  const ArticulationDescription d = Arm();
  ArticulationTopology topo(d);
  constexpr int n = 4;
  const int C = topo.CoordCount(), T = topo.DofCount();
  ArticulationStateBatch states(topo, n);
  states.SetNumActiveStates(n);
  std::vector<float> nominal, solution, points;
  for (int s = 0; s < n; ++s) {
    std::vector<float> q(C);
    for (int k = 0; k < C; ++k) {
      q[k] = 0.2f + 0.1f * ((k + s) % 3);
    }
    std::vector<float> star = q;
    q[1] = 2.5f;  // beyond joint 1's limit 1.6
    star[1] = 1.6f;
    nominal.insert(nominal.end(), q.begin(), q.end());
    solution.insert(solution.end(), star.begin(), star.end());
    const auto tip = ArmTip(d, star.data());
    points.insert(points.end(), {float(tip[0]), float(tip[1]), float(tip[2])});
  }
  dvector<float> d_points(points), d_nominal(nominal),
      weights(std::vector<float>(size_t(n) * T, 1.f)), q0(std::vector<float>(size_t(n) * C, 0.1f));
  dvector<int> links(std::vector<int>(n, 6));
  CudaStream stream;
  states.SetJointQ(q0.data(), n, stream.GetStream());
  PostureFactorBatch posture(topo, d_nominal.data(), weights.data(), n);
  posture.SetNumActiveFactors(n);
  PriorVectorFactorBatch<3> at_point(reinterpret_cast<const Vector<3> *>(d_points.data()), n);
  LinkFrameFactorBatch ee(topo, &at_point, {{0, FrameView::kPosition}}, links.data());
  ee.SetNumActiveFactors(n);
  ConstraintFactorBatch reach(&ee, ConstraintKind::kEquality);
  Problem problem;
  problem.AddStateBatch(&states);
  std::vector<float *> ptrs(n);
  std::vector<int> ids(n);
  for (int s = 0; s < n; ++s) {
    ptrs[s] = states.StateDevicePtr(s);
    ids[s] = s;
  }
  problem.AddFactorBatch(&posture, ptrs);
  problem.AddFactorBatch(&reach, ptrs);
  dvector<int> d_ids(ids);
  problem.SetProblemPartition(n, {d_ids.data()});
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.sparse_linear_solver_type = SparseLinearSolverType::BlockSparseCholesky;
  options.base_options.max_num_iterations = 60;
  const auto summary = SequentialQuadraticMinimizer(options).Minimize(stream.GetStream(), problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  dvector<float> q(size_t(n) * C);
  states.GetJointQ(q.data(), n, stream.GetStream());
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
  const auto hq = test_utils::ToHost(q);
  for (int s = 0; s < n; ++s) {
    for (int k = 0; k < C; ++k) {
      EXPECT_NEAR(hq[s * C + k], solution[s * C + k], 2e-3f) << "state " << s << " joint " << k;
      EXPECT_LE(hq[s * C + k], topo.UpperLimits()[k] + 1e-6f) << "state " << s << " joint " << k;
    }
    const auto tip = ArmTip(d, hq.data() + s * C);
    for (int a = 0; a < 3; ++a) {
      EXPECT_NEAR(tip[a], points[3 * s + a], 1e-4) << "state " << s << " axis " << a;
    }
  }
}

// One problem with subproblems of different structure: box projections
// (bounds only), affine equalities (constraint rows) and an unconstrained
// prior, each converging to its own closed form in the same call.
TEST(SequentialQuadraticMinimizerTest, MixedStructuresInOneProblem) {
  AffineEquality eq;  // subproblem 0
  MixedBox box;       // subproblems 1, 2 (two 3-D states with state bounds)
  dvector<float> bx(std::vector<float>(box.target.size(), 0.f)), bt(box.target), lo(box.lower),
      hi(box.upper);
  VectorStateBatch<3> box_states(bx.data(), 2);
  box_states.SetNumActiveStates(2);
  box_states.SetBounds(lo.data(), hi.data());
  PriorVectorFactorBatch<3> box_prior(reinterpret_cast<const Vector<3> *>(bt.data()), 2);
  box_prior.SetNumActiveFactors(2);
  dvector<float> fx(std::vector<float>{5.f}), ft(std::vector<float>{-2.f});  // subproblem 3
  VectorStateBatch<1> free_states(fx.data(), 1);
  free_states.SetNumActiveStates(1);
  PriorVectorFactorBatch<1> free_prior(reinterpret_cast<const Vector<1> *>(ft.data()), 1);
  free_prior.SetNumActiveFactors(1);
  eq.problem.AddStateBatch(&box_states);
  eq.problem.AddStateBatch(&free_states);
  eq.problem.AddFactorBatch(&eq.prior, {eq.states.StateDevicePtr(0)});
  eq.problem.AddFactorBatch(&eq.constraint,
                            {eq.states.StateDevicePtr(0), eq.states.StateDevicePtr(0)});
  eq.problem.AddFactorBatch(&box_prior,
                            {box_states.StateDevicePtr(0), box_states.StateDevicePtr(1)});
  eq.problem.AddFactorBatch(&free_prior, {free_states.StateDevicePtr(0)});
  dvector<int> id_eq(std::vector<int>{0}), id_box(std::vector<int>{1, 2}),
      id_free(std::vector<int>{3});
  eq.problem.SetProblemPartition(4, {id_eq.data(), id_box.data(), id_free.data()});
  CudaStream stream;
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.sparse_linear_solver_type = SparseLinearSolverType::BlockSparseCholesky;
  SequentialQuadraticMinimizer solver(options);
  const auto summary = solver.Minimize(stream.GetStream(), eq.problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  std::array<double, 2> y{};
  std::array<double, 4> expected{};
  eq.Solution(y, expected);
  const auto r_eq = test_utils::ToHost(eq.x);
  for (int k = 0; k < 4; ++k) {
    EXPECT_NEAR(r_eq[k], expected[k], 1e-3) << "affine component " << k;
  }
  const auto r_box = test_utils::ToHost(bx);
  for (size_t i = 0; i < r_box.size(); ++i) {
    const float projection = std::min(std::max(box.target[i], box.lower[i]), box.upper[i]);
    EXPECT_NEAR(r_box[i], projection, 1e-4f) << "box component " << i;
  }
  EXPECT_NEAR(test_utils::ToHost(fx)[0], -2.f, 1e-4f);
  const auto status = ToHostInts(solver.SubproblemTerminationReasons(), 4);
  for (int s : status) {
    EXPECT_TRUE(IsConvergence(static_cast<TerminationReason>(s)));
  }
}

// reuse_structure: a second call with fewer active factors and states sets the
// structure up again and solves the smaller problem.
TEST(SequentialQuadraticMinimizerTest, ReuseStructureFollowsChangedCounts) {
  const std::vector<float> target = {2.f, -3.f, 0.5f, 0.2f, 4.f, -0.3f};
  const std::vector<float> lower(6, -1.f), upper(6, 1.f);
  BoxProblem<3> b(target, lower, upper, /*partitioned=*/false, /*state_bounds=*/false);
  CudaStream stream;
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.reuse_structure = true;
  SequentialQuadraticMinimizer solver(options);
  ASSERT_TRUE(solver.Minimize(stream.GetStream(), b.problem).Converged());
  // Restart from 0 with only the first state and its factors.
  THROW_ON_CUDA_ERROR(cudaMemset(b.x.data(), 0, 6 * sizeof(float)));
  b.states.SetNumActiveStates(1);
  b.prior.SetNumActiveFactors(1);
  b.bounds.SetNumActiveFactors(1);
  const auto summary = solver.Minimize(stream.GetStream(), b.problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  const auto result = test_utils::ToHost(b.x);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(result[i], b.Projection(i), 1e-4f) << "component " << i;
  }
  for (int i = 3; i < 6; ++i) {
    EXPECT_EQ(result[i], 0.f) << "inactive component " << i;
  }
}

// A constraint linking a free state to a constant one: x_free - x_const <= 0.5
// with x_const = 2 fixed and the free state pulled to 4.
TEST(SequentialQuadraticMinimizerTest, ConstantStateInAConstraint) {
  dvector<float> x(std::vector<float>{2.f, 0.f}), t(std::vector<float>{0.f, 4.f}),
      limit(std::vector<float>{0.5f});
  dvector<int> constant(std::vector<int>{0});
  VectorStateBatch<1> states(x.data(), 2, constant.data(), 1);
  states.SetNumActiveStates(2, 1);
  PriorVectorFactorBatch<1> prior(reinterpret_cast<const Vector<1> *>(t.data()), 2);
  prior.SetNumActiveFactors(2);
  VectorBetweenFactorBatch<1> difference(reinterpret_cast<const Vector<1> *>(limit.data()), 1);
  difference.SetNumActiveFactors(1);
  ConstraintFactorBatch at_most(&difference, ConstraintKind::kInequality);
  Problem problem;
  problem.AddStateBatch(&states);
  problem.AddFactorBatch(&prior, {states.StateDevicePtr(0), states.StateDevicePtr(1)});
  problem.AddFactorBatch(&at_most, {states.StateDevicePtr(1), states.StateDevicePtr(0)});
  CudaStream stream;
  const auto summary =
      SequentialQuadraticMinimizer(Options()).Minimize(stream.GetStream(), problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  const auto result = test_utils::ToHost(x);
  EXPECT_EQ(result[0], 2.f);
  EXPECT_NEAR(result[1], 2.5f, 1e-4f);
}

// reuse_structure across calls that add and remove state bounds: the bound
// rows follow (a removed bound is not read, an added one holds).
TEST(SequentialQuadraticMinimizerTest, ReusedStructureFollowsBoundChanges) {
  dvector<float> x(std::vector<float>{0.f}), target(std::vector<float>{5.f});
  dvector<float> lower(std::vector<float>{-1.f}), upper(std::vector<float>{1.f});
  VectorStateBatch<1> states(x.data(), 1);
  states.SetNumActiveStates(1);
  states.SetBounds(lower.data(), upper.data());
  PriorVectorFactorBatch<1> prior(reinterpret_cast<const Vector<1> *>(target.data()), 1);
  prior.SetNumActiveFactors(1);
  Problem problem;
  problem.AddStateBatch(&states);
  problem.AddFactorBatch(&prior, {states.StateDevicePtr(0)});
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.reuse_structure = true;
  SequentialQuadraticMinimizer solver(options);
  CudaStream stream;
  for (bool bounded : {true, false, true}) {
    states.SetBounds(bounded ? lower.data() : nullptr, bounded ? upper.data() : nullptr);
    const MinimizerSummary summary = solver.Minimize(stream.GetStream(), problem);
    EXPECT_TRUE(summary.Converged()) << summary.message;
    EXPECT_NEAR(test_utils::ToHost(x)[0], bounded ? 1.f : 5.f, 1e-4f) << "bounded " << bounded;
  }
}

// Every state constant: nothing to optimize, but the constraints are still
// checked (x - 1 = 0 holds at x = 1, not at x = 0); also in real time, which
// reads nothing back.
TEST(SequentialQuadraticMinimizerTest, ConstantProblemIsCheckedForFeasibility) {
  for (float value : {1.f, 0.f}) {
    dvector<float> x(std::vector<float>{value}), target(std::vector<float>{1.f});
    dvector<int> constant(std::vector<int>{0});
    VectorStateBatch<1> states(x.data(), 1, constant.data(), 1);
    states.SetNumActiveStates(1, 1);
    PriorVectorFactorBatch<1> prior(reinterpret_cast<const Vector<1> *>(target.data()), 1);
    prior.SetNumActiveFactors(1);
    ConstraintFactorBatch equal(&prior, ConstraintKind::kEquality);
    Problem problem;
    problem.AddStateBatch(&states);
    problem.AddFactorBatch(&equal, {states.StateDevicePtr(0)});
    CudaStream stream;
    SequentialQuadraticMinimizer solver(Options());
    const MinimizerSummary summary = solver.Minimize(stream.GetStream(), problem);
    if (value == 1.f) {
      EXPECT_EQ(summary.termination_reason, TerminationReason::NoFreeStates) << summary.message;
      EXPECT_TRUE(summary.Converged());
    } else {
      EXPECT_EQ(summary.termination_reason, TerminationReason::Infeasible) << summary.message;
      EXPECT_FALSE(summary.Converged());
      EXPECT_NEAR(summary.max_violation, 1.f, 1e-5f);
    }
    SequentialQuadraticMinimizerOptions real_time = Options();
    real_time.base_options.real_time = true;
    real_time.base_options.reuse_structure = true;
    SequentialQuadraticMinimizer fixed(real_time);
    fixed.Initialize(stream.GetStream(), problem);
    cudaGraph_t graph = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(stream.GetStream(), cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    fixed.Minimize(stream.GetStream(), problem);
    ASSERT_EQ(cudaStreamEndCapture(stream.GetStream(), &graph), cudaSuccess)
        << "the real-time call synchronized";
    // The replay writes the status on the device (cleared first, so it is the replay's).
    int *status = const_cast<int *>(fixed.SubproblemTerminationReasons());
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(status, 0xff, sizeof(int), stream.GetStream()));
    cudaGraphExec_t exec = nullptr;
    THROW_ON_CUDA_ERROR(cudaGraphInstantiate(&exec, graph, 0));
    THROW_ON_CUDA_ERROR(cudaGraphLaunch(exec, stream.GetStream()));
    int host_status = -1;
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(&host_status, status, sizeof(int), cudaMemcpyDeviceToHost,
                                        stream.GetStream()));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
    EXPECT_EQ(host_status, static_cast<int>(value == 1.f ? TerminationReason::NoFreeStates
                                                         : TerminationReason::Infeasible));
    THROW_ON_CUDA_ERROR(cudaGraphExecDestroy(exec));
    THROW_ON_CUDA_ERROR(cudaGraphDestroy(graph));
  }
}

// One large problem: a single chain of 50,000 2-D states (100,000 unknowns)
// with bounds, inequalities and an equality, solved to feasibility with the
// default solver.
TEST(SequentialQuadraticMinimizerTest, LargeSingleChain) {
  ConstrainedChains chain(1, 50000);
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.sparse_linear_solver_type = SparseLinearSolverType::BlockSparseCholesky;
  options.base_options.state_tolerance = 1e-8f;
  CudaStream stream;
  const auto summary =
      SequentialQuadraticMinimizer(options).Minimize(stream.GetStream(), chain.problem);
  EXPECT_TRUE(summary.Converged()) << summary.message;
  EXPECT_LE(summary.max_violation, 1e-4f);
  const auto result = test_utils::ToHost(chain.x);
  bool ok = true;
  for (size_t s = 0; s < result.size() / 2; ++s) {
    ok &= result[2 * s] >= -1.f - 1e-5f && result[2 * s] <= 1.f + 1e-5f;
  }
  EXPECT_TRUE(ok) << "a bounded component left its box";
  EXPECT_NEAR(result[result.size() - 2], 0.3f, 1e-4f);
  EXPECT_NEAR(result[result.size() - 1], 0.3f, 1e-4f);
}

// Configurations the minimizer rejects with a clear error.
TEST(SequentialQuadraticMinimizerTest, RejectsUnsupportedConfigurations) {
  SequentialQuadraticMinimizerOptions schur = Options();
  schur.base_options.linear_system = LinearSystemType::SchurComplement;
  EXPECT_THROW(SequentialQuadraticMinimizer{schur}, std::invalid_argument);
  SequentialQuadraticMinimizerOptions scaled = Options();
  scaled.base_options.column_scaling = ColumnScaling::HessianDiagonal;
  EXPECT_THROW(SequentialQuadraticMinimizer{scaled}, std::invalid_argument);
  SequentialQuadraticMinimizerOptions penalty = Options();
  penalty.max_elastic_penalty = penalty.initial_elastic_penalty / 2;
  EXPECT_THROW(SequentialQuadraticMinimizer{penalty}, std::invalid_argument);

  // A converging call, and a real-time call without Initialize(), inside a capture.
  MixedBox box;
  BoxProblem<3> b(box.target, box.lower, box.upper, false, false);
  CudaStream stream;
  cudaGraph_t graph;
  for (bool real_time : {false, true}) {
    SequentialQuadraticMinimizerOptions options = Options();
    options.base_options.real_time = real_time;
    options.base_options.reuse_structure = true;
    SequentialQuadraticMinimizer solver(options);
    THROW_ON_CUDA_ERROR(
        cudaStreamBeginCapture(stream.GetStream(), cudaStreamCaptureModeThreadLocal));
    EXPECT_THROW(solver.Minimize(stream.GetStream(), b.problem), std::invalid_argument);
    THROW_ON_CUDA_ERROR(cudaStreamEndCapture(stream.GetStream(), &graph));
    THROW_ON_CUDA_ERROR(cudaGraphDestroy(graph));
  }
}

TEST(SequentialQuadraticMinimizerOptions, RejectsInvalidOptions) {
  auto make = [](auto edit) {
    SequentialQuadraticMinimizerOptions options;
    edit(options);
    return SequentialQuadraticMinimizer(options);
  };
  EXPECT_THROW(make([](auto &o) { o.constraint_tolerance = 0.f; }), std::invalid_argument);
  EXPECT_THROW(make([](auto &o) { o.initial_elastic_penalty = -1.f; }), std::invalid_argument);
  EXPECT_THROW(make([](auto &o) { o.qp_iterations = 0; }), std::invalid_argument);
  EXPECT_THROW(make([](auto &o) { o.qp_tolerance = -1.f; }), std::invalid_argument);
  EXPECT_THROW(make([](auto &o) { o.qp_tolerance = std::nanf(""); }), std::invalid_argument);
  EXPECT_THROW(make([](auto &o) { o.initial_lambda = -1.f; }), std::invalid_argument);
  EXPECT_THROW(make([](auto &o) { o.relative_reduction_tolerance = -1.f; }), std::invalid_argument);
  EXPECT_THROW(
      make([](auto &o) { o.base_options.column_scaling = ColumnScaling::HessianDiagonal; }),
      std::invalid_argument);
  EXPECT_THROW(
      make([](auto &o) { o.base_options.linear_system = LinearSystemType::SchurComplement; }),
      std::invalid_argument);
}

// max_consecutive_rejected_steps = 0 disables the stall stop (as for the
// other minimizers): the infeasible subproblem iterates to the cap instead of
// stopping as Infeasible, and the others still converge.
TEST(SequentialQuadraticMinimizerTest, ZeroRejectionCapNeverStopsASubproblem) {
  constexpr int kBatch = 5, kInfeasible = 2;
  std::vector<float> target(kBatch, 0.5f), lower(kBatch, -1.f), upper(kBatch, 1.f);
  lower[kInfeasible] = 1.f;
  upper[kInfeasible] = -1.f;
  BoxProblem<1> b(target, lower, upper, /*partitioned=*/true, /*state_bounds=*/false);
  CudaStream stream;
  SequentialQuadraticMinimizerOptions options = Options();
  options.base_options.max_consecutive_rejected_steps = 0;
  options.base_options.max_num_iterations = 25;  // above the 12-step damping escalation
  SequentialQuadraticMinimizer solver(options);
  const auto summary = solver.Minimize(stream.GetStream(), b.problem);
  EXPECT_EQ(summary.NumProblems(TerminationReason::Infeasible), 0u) << summary.message;
  EXPECT_EQ(summary.NumProblems(TerminationReason::MaxIterations), 1u) << summary.message;
  EXPECT_EQ(test_utils::NumConverged(summary), static_cast<size_t>(kBatch - 1));
  const auto status = ToHostInts(solver.SubproblemTerminationReasons(), kBatch);
  EXPECT_EQ(status[kInfeasible], static_cast<int>(TerminationReason::MaxIterations));
}

// A QP cut off by its iteration budget gives a partial step, which says
// nothing about stationarity: with one interior-point iteration per QP no
// subproblem may stop on a small step or a small predicted decrease.
TEST(SequentialQuadraticMinimizerTest, QpCutOffByItsBudgetIsNoConvergence) {
  ConstrainedChains chains(8, 6);
  CudaStream stream;
  SequentialQuadraticMinimizerOptions options;
  options.base_options.sparse_linear_solver_type = SparseLinearSolverType::DenseLDLT;
  options.base_options.max_num_iterations = 10;
  options.qp_iterations = 1;
  SequentialQuadraticMinimizer solver(options);
  const auto summary = solver.Minimize(stream.GetStream(), chains.problem);
  EXPECT_EQ(summary.NumProblems(TerminationReason::StateTolerance), 0u) << summary.message;
  EXPECT_EQ(summary.NumProblems(TerminationReason::RelativeReductionTolerance), 0u)
      << summary.message;
}

// One SQP iteration (one QP, no line search) on the affine-equality problem:
// the interior point reaches the KKT point in a few iterations and stays
// there as its complementarity goes to 0 (the direction's right-hand side
// -r_d + Aᵀ(rhl / Q) stays well scaled when the row weights 1/Q grow).
TEST(SequentialQuadraticMinimizerTest, OneQpStaysAtTheKktPoint) {
  const std::array<float, 8> A = {1, 2, 0, -1, 0, 1, 3, 1};
  const std::array<float, 2> c = {1, -2};
  const std::array<float, 4> target = {0.3f, -1.2f, 2.0f, 0.7f};
  const std::array<float, 4> expected = {1.0584615f, -0.4338462f, -0.2523077f, -0.8092308f};
  for (size_t qp_iterations : {4, 10, 40}) {
    CudaStream stream;
    dvector<float> x(std::vector<float>(4, 0.f));
    dvector<float> t(std::vector<float>(target.begin(), target.end()));
    dvector<float> normals(std::vector<float>(A.begin(), A.end()));
    dvector<float> offsets(std::vector<float>(c.begin(), c.end()));
    VectorStateBatch<4> states(x.data(), 1);
    states.SetNumActiveStates(1);
    PriorVectorFactorBatch<4> prior(reinterpret_cast<const Vector<4> *>(t.data()), 1);
    prior.SetNumActiveFactors(1);
    HalfspaceFactorBatch<4> rows(normals.data(), offsets.data(), 2);
    rows.SetNumActiveFactors(2);
    ConstraintFactorBatch constraint(&rows, ConstraintKind::kEquality);
    Problem problem;
    problem.AddStateBatch(&states);
    problem.AddFactorBatch(&prior, {states.StateDevicePtr(0)});
    problem.AddFactorBatch(&constraint, {states.StateDevicePtr(0), states.StateDevicePtr(0)});
    SequentialQuadraticMinimizerOptions options = Options();
    options.base_options.max_num_iterations = 1;
    options.base_options.max_line_search_steps = 0;
    options.qp_iterations = qp_iterations;
    options.qp_tolerance = 1e-12f;
    SequentialQuadraticMinimizer(options).Minimize(stream.GetStream(), problem);
    const auto result = test_utils::ToHost(x);
    for (int k = 0; k < 4; ++k) {
      EXPECT_NEAR(result[k], expected[k], 5e-5f)
          << "qp_iterations " << qp_iterations << ", component " << k;
    }
  }
}

}  // namespace
}  // namespace cunls
