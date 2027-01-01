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
 * @file schur_system_test.cpp
 * @brief LinearSystemType::SchurComplement against the assembled normal
 * equations on a small bundle adjustment: the same right-hand side, Hessian
 * diagonal, step (with column scaling, damping and masks) and step
 * curvature, the same minimization, and the setup checks.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/helper.h"
#include "cunls/common/types.h"
#include "cunls/factor/between/se3_between_factor_batch.h"
#include "cunls/factor/between/vector_between_factor_batch.h"
#include "cunls/factor/reprojection_factor_batch.h"
#include "cunls/factor/sized_factor_batch.h"
#include "cunls/minimizer/linear_system/schur_system.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/minimizer/problem_partition.h"
#include "cunls/minimizer/unconstrained/gauss_newton_minimizer.h"
#include "cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h"
#include "cunls/robustifier/cauchy_loss_function_batch.h"
#include "cunls/state/se3_state_batch.h"
#include "cunls/state/vector_state_batch.h"
#include "tests/utils.h"

namespace cunls {
namespace {

/** Row-major 3x4 [R | t] with R a rotation about z by `yaw`. */
SE3Transform Pose(float yaw, float x, float y, float z) {
  const float c = std::cos(yaw), s = std::sin(yaw);
  return {c, -s, 0.f, x, s, c, 0.f, y, 0.f, 0.f, 1.f, z};
}

/** a * b of two rigid transforms (row-major 3x4). */
SE3Transform Compose(const SE3Transform &a, const SE3Transform &b) {
  SE3Transform out{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) {
      float v = c == 3 ? a[r * 4 + 3] : 0.f;
      for (int k = 0; k < 3; ++k) v += a[r * 4 + k] * b[k * 4 + c];
      out[r * 4 + c] = v;
    }
  }
  return out;
}

/** The inverse of a rigid transform. */
SE3Transform Inverse(const SE3Transform &t) {
  SE3Transform out{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) out[r * 4 + c] = t[c * 4 + r];
    out[r * 4 + 3] = -(t[r] * t[3] + t[4 + r] * t[7] + t[8 + r] * t[11]);
  }
  return out;
}

/** world_from_rig of ring position k (rig z axis toward the center, y down). */
SE3Transform RingPose(int k, int num_poses, float radius) {
  const float a = 2.f * static_cast<float>(M_PI) * k / num_poses;
  return {-std::sin(a), 0.f,  -std::cos(a), radius * std::cos(a),  //
          std::cos(a),  0.f,  -std::sin(a), radius * std::sin(a),  //
          0.f,          -1.f, 0.f,          0.f};
}

/** Variants of SmallBundle. */
struct BundleOptions {
  /// Independent rings, declared as subproblems (Problem::SetProblemPartition).
  int rings = 1;
  /// Points per ring in a second, retained point batch (reprojection factors
  /// between retained states only: blocks of S of sizes 6 and 3).
  int retained_points = 0;
  /// Adds a landmark seen once, on the optical axis of an axis-aligned camera
  /// of a constant pose: its Jacobian has an exactly zero column, so its
  /// block of the Hessian is singular however it is damped.
  bool singular_landmark = false;
};

/**
 * Rings of cameras (world_from_rig, rig z axis toward the ring center, y
 * down) around point clouds, seen through two cameras of a stereo rig (two
 * reprojection batches, one with a Cauchy loss), plus SE3 between factors
 * along each ring (factors between retained states only). The first pose and
 * the first point of each ring are constant, so some reprojection factors
 * touch no free pose.
 */
class SmallBundle {
 public:
  static constexpr int kNumPoses = 12;    ///< Per ring.
  static constexpr int kNumPoints = 300;  ///< Per ring.
  static constexpr float kRadius = 6.f;
  static constexpr float kRingSpacing = 40.f;

  explicit SmallBundle(const BundleOptions &options = BundleOptions()) {
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.f, 1.f);
    std::uniform_real_distribution<float> cube(-2.f, 2.f);
    const int rings = options.rings;
    std::vector<SE3Transform> poses, ring;
    std::vector<Vector<3>> points, truth, retained, retained_truth;
    std::vector<int> pose_problem, point_problem, retained_problem, pose_const, point_const;
    for (int g = 0; g < rings; ++g) {
      for (int k = 0; k < kNumPoses; ++k) {
        ring.push_back(RingPose(k, kNumPoses, kRadius));
        ring.back()[3] += kRingSpacing * g;
        poses.push_back(ring.back());
        if (k > 0) {
          for (int r = 0; r < 3; ++r) poses.back()[r * 4 + 3] += 0.05f * noise(rng);
        }
        pose_problem.push_back(g);
      }
      pose_const.push_back(g * kNumPoses);
      point_const.push_back(g * kNumPoints);
      for (int i = 0; i < kNumPoints; ++i) {
        truth.push_back({kRingSpacing * g + cube(rng), cube(rng), cube(rng)});
        points.push_back({truth.back()[0] + 0.05f * noise(rng),
                          truth.back()[1] + 0.05f * noise(rng),
                          truth.back()[2] + 0.05f * noise(rng)});
        point_problem.push_back(g);
      }
      for (int i = 0; i < options.retained_points; ++i) {
        retained_truth.push_back({kRingSpacing * g + cube(rng), cube(rng), cube(rng)});
        retained.push_back({retained_truth.back()[0] + 0.05f * noise(rng),
                            retained_truth.back()[1] + 0.05f * noise(rng),
                            retained_truth.back()[2] + 0.05f * noise(rng)});
        retained_problem.push_back(g);
      }
    }
    if (options.singular_landmark) {
      // Ring pose 0 has an axis-aligned rotation, and camera 0 sits at rig
      // x = 0.1 (camera_from_rig translation -0.1): the rig point (0.1, 0, 3)
      // lies exactly on its optical axis.
      const SE3Transform &t = ring[0];
      const float pr[3] = {0.1f, 0.f, 3.f};
      Vector<3> p{};
      for (int r = 0; r < 3; ++r) {
        p[r] = t[r * 4 + 3];
        for (int c = 0; c < 3; ++c) p[r] += t[r * 4 + c] * pr[c];
      }
      truth.push_back(p);
      points.push_back(p);
      point_problem.push_back(0);
    }
    const int num_poses = static_cast<int>(poses.size());
    const int num_points = static_cast<int>(points.size());
    poses_ = dvector<SE3Transform>(poses);
    points_ = dvector<Vector<3>>(points);
    pose_const_ = dvector<int>(pose_const);
    point_const_ = dvector<int>(point_const);
    pose_batch_ = std::make_unique<SE3StateBatch>(reinterpret_cast<const float *>(poses_.data()),
                                                  num_poses, pose_const_.data(), rings);
    pose_batch_->SetNumActiveStates(num_poses, rings);
    point_batch_ = std::make_unique<VectorStateBatch<3>>(
        reinterpret_cast<const float *>(points_.data()), num_points, point_const_.data(), rings);
    point_batch_->SetNumActiveStates(num_points, rings);
    problem_.AddStateBatch(pose_batch_.get());
    problem_.AddStateBatch(point_batch_.get());
    if (!retained.empty()) {
      retained_ = dvector<Vector<3>>(retained);
      retained_batch_ = std::make_unique<VectorStateBatch<3>>(
          reinterpret_cast<const float *>(retained_.data()), retained.size());
      retained_batch_->SetNumActiveStates(retained.size());
      problem_.AddStateBatch(retained_batch_.get());
    }

    // Two cameras 0.2 m apart on the rig; observations of the true points from
    // the true rings (the initial poses are slightly off).
    auto observe = [&](const SE3Transform &camera_from_world, const Vector<3> &x, bool exact) {
      float pc[3];
      for (int r = 0; r < 3; ++r) {
        pc[r] = camera_from_world[r * 4 + 3];
        for (int c = 0; c < 3; ++c) pc[r] += camera_from_world[r * 4 + c] * x[c];
      }
      const float sigma = exact ? 0.f : 1e-3f;
      return Vector<2>{pc[0] / pc[2] + sigma * noise(rng), pc[1] / pc[2] + sigma * noise(rng)};
    };
    for (int camera = 0; camera < 3; ++camera) {
      // Batch 2: camera 0 seeing the retained points.
      if (camera == 2 && retained.empty()) break;
      const int lens = camera == 2 ? 0 : camera;
      const SE3Transform camera_from_rig = Pose(0.f, lens == 0 ? -0.1f : 0.1f, 0.f, 0.f);
      std::vector<Vector<2>> observations;
      std::vector<SE3Transform> extrinsics;
      std::vector<float *> states;
      for (int k = 0; k < num_poses; ++k) {
        const int g = k / kNumPoses;
        const SE3Transform camera_from_world = Compose(camera_from_rig, Inverse(ring[k]));
        const int count = camera == 2 ? options.retained_points : kNumPoints;
        for (int j = 0; j < count; ++j) {
          if ((j + k + camera) % 3 == 0) continue;  // not every camera sees every point
          if (camera == 2) {
            const int i = g * options.retained_points + j;
            observations.push_back(observe(camera_from_world, retained_truth[i], false));
            states.push_back(retained_batch_->StateDevicePtr(i));
          } else {
            const int i = g * kNumPoints + j;
            observations.push_back(observe(camera_from_world, truth[i], false));
            states.push_back(point_batch_->StateDevicePtr(i));
          }
          extrinsics.push_back(camera_from_rig);
          states.insert(states.end() - 1, pose_batch_->StateDevicePtr(k));
        }
        if (camera == 0 && k == 0 && options.singular_landmark) {
          observations.push_back(observe(camera_from_world, truth.back(), true));
          extrinsics.push_back(camera_from_rig);
          states.push_back(pose_batch_->StateDevicePtr(0));
          states.push_back(point_batch_->StateDevicePtr(num_points - 1));
        }
      }
      const size_t n = observations.size();
      observations_[camera] = dvector<Vector<2>>(observations);
      extrinsics_[camera] = dvector<SE3Transform>(extrinsics);
      reprojection_[camera] = std::make_unique<ReprojectionFactorBatch>(
          observations_[camera].data(), extrinsics_[camera].data(), n);
      reprojection_[camera]->SetNumActiveFactors(n);
      problem_.AddFactorBatch(reprojection_[camera].get(), camera == 1 ? &cauchy_ : nullptr,
                              states);
    }

    // Relative poses along each ring (the measured deltas of the true ring).
    std::vector<SE3Transform> deltas;
    std::vector<float *> between_states;
    for (int k = 0; k < num_poses; ++k) {
      const int next = (k / kNumPoses) * kNumPoses + (k + 1) % kNumPoses;
      // residual = Log(Δ T_k⁻¹ T_next): Δ = T_next⁻¹ T_k.
      deltas.push_back(Compose(Inverse(ring[next]), ring[k]));
      between_states.push_back(pose_batch_->StateDevicePtr(k));
      between_states.push_back(pose_batch_->StateDevicePtr(next));
    }
    deltas_ = dvector<SE3Transform>(deltas);
    between_ = std::make_unique<SE3BetweenFactorBatch>(deltas_.data(), deltas.size());
    between_->SetNumActiveFactors(deltas.size());
    problem_.AddFactorBatch(between_.get(), between_states);

    if (rings > 1) {
      pose_problem_ = dvector<int>(pose_problem);
      point_problem_ = dvector<int>(point_problem);
      std::vector<const int *> ids = {pose_problem_.data(), point_problem_.data()};
      if (!retained.empty()) {
        retained_problem_ = dvector<int>(retained_problem);
        ids.push_back(retained_problem_.data());
      }
      problem_.SetProblemPartition(rings, ids);
    }
  }

  Problem &GetProblem() { return problem_; }
  const StateBatch *Points() const { return point_batch_.get(); }
  VectorStateBatch<3> *PointBatch() { return point_batch_.get(); }
  /** The free tangent columns (poses, points, retained points). */
  size_t NumColumns() const {
    size_t n = (pose_batch_->NumActiveStates() - pose_batch_->NumConstStates()) * 6 +
               (point_batch_->NumActiveStates() - point_batch_->NumConstStates()) * 3;
    return retained_batch_ ? n + retained_batch_->NumActiveStates() * 3 : n;
  }

 private:
  dvector<SE3Transform> poses_;
  dvector<Vector<3>> points_, retained_;
  dvector<int> pose_const_, point_const_;
  dvector<int> pose_problem_, point_problem_, retained_problem_;
  std::unique_ptr<SE3StateBatch> pose_batch_;
  std::unique_ptr<VectorStateBatch<3>> point_batch_, retained_batch_;
  dvector<Vector<2>> observations_[3];
  dvector<SE3Transform> extrinsics_[3];
  std::unique_ptr<ReprojectionFactorBatch> reprojection_[3];
  CauchyLossFunctionBatch cauchy_{1.f, 0.01f};
  dvector<SE3Transform> deltas_;
  std::unique_ptr<SE3BetweenFactorBatch> between_;
  Problem problem_;
};

using test_utils::ToHost;

/** ‖a - b‖ / ‖b‖. */
double RelativeError(const std::vector<float> &a, const std::vector<float> &b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < b.size(); ++i) {
    num += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
    den += static_cast<double>(b[i]) * b[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

/** One structure setup and system build of the minimizer for `type`. */
struct BuiltSystem {
  BuiltSystem(cudaStream_t stream, Problem &problem, LinearSystemType type, ColumnScaling scaling) {
    options.linear_system = type;
    // The exact reference solve for Assembled (SchurComplement has its own solver).
    options.sparse_linear_solver_type = SparseLinearSolverType::DenseCholesky;
    options.column_scaling = scaling;
    system.linear_system = internal::CreateLinearSystem(options);
    internal::SetUpStructure(stream, problem, options, state_ops, system);
    state.Recreate(stream, problem);
    internal::BuildSystem(stream, problem, state, options, system, scratch);
    system.step.resize(system.rhs.size());
  }

  MinimizerOptions options;
  StateBatchOps state_ops;
  internal::MinimizerSystem system;
  internal::MinimizerScratch scratch;
  MinimizerState state;
};

/** A bundle variant, by name. */
struct Variant {
  const char *name;
  BundleOptions options;
};

const Variant kVariants[] = {
    {"Plain", {}},
    {"TwoSubproblems", {2, 0, false}},
    {"RetainedPoints", {1, 30, false}},
};

class SchurSystemTest : public ::testing::TestWithParam<std::tuple<Variant, ColumnScaling>> {};

/**
 * Same rhs, Hessian diagonal and damped (and masked) step as the assembled
 * system (also from a second Solve() with the same factorization), and the
 * same H x.
 */
TEST_P(SchurSystemTest, MatchesAssembledSystem) {
  const auto [variant, scaling] = GetParam();
  SmallBundle bundle(variant.options);
  Problem &problem = bundle.GetProblem();
  ASSERT_TRUE(problem.CheckConsistency());
  problem.SetEliminatedStateBatches({bundle.Points()});
  CudaStream cuda_stream;
  cudaStream_t stream = cuda_stream.GetStream();
  BuiltSystem assembled(stream, problem, LinearSystemType::Assembled, scaling);
  BuiltSystem schur(stream, problem, LinearSystemType::SchurComplement, scaling);
  const size_t n = assembled.system.rhs.size();
  ASSERT_EQ(n, schur.system.rhs.size());
  ASSERT_EQ(n, bundle.NumColumns());
  EXPECT_LT(RelativeError(ToHost(schur.system.rhs), ToHost(assembled.system.rhs)), 1e-5);
  dvector<float> diagonal_a, diagonal_s;
  assembled.system.linear_system->HessianDiagonal(stream, diagonal_a);
  schur.system.linear_system->HessianDiagonal(stream, diagonal_s);
  // diag(S H S), as Levenberg-Marquardt damps it.
  std::vector<float> diagonal = ToHost(diagonal_a);
  EXPECT_LT(RelativeError(ToHost(diagonal_s), diagonal), 1e-5);
  if (scaling != ColumnScaling::None) {
    const std::vector<float> scale = ToHost(assembled.system.column_scale);
    for (size_t i = 0; i < n; ++i) diagonal[i] *= scale[i] * scale[i];
  }

  // LM-like damping, and a mask holding a few pose and point coordinates.
  std::vector<float> damping(n), mask(n, 1.f);
  for (size_t i = 0; i < n; ++i) damping[i] = 1e-3f * diagonal[i] + 1e-6f;
  for (size_t i : {size_t(3), size_t(20), size_t(66 + 4), size_t(66 + 100)}) mask[i] = 0.f;
  dvector<float> d_damping(damping), d_mask(mask);
  for (bool masked : {false, true}) {
    std::vector<std::vector<float>> steps;
    for (BuiltSystem *built : {&assembled, &schur}) {
      LinearSystem &system = *built->system.linear_system;
      SystemModifications modifications = built->system.modifications;  // the column scale
      modifications.damping = &d_damping;
      modifications.mask = masked ? &d_mask : nullptr;
      dvector<float> rhs(n);
      std::vector<float> host_rhs = ToHost(built->system.rhs);
      if (masked) {
        for (size_t i = 0; i < n; ++i) host_rhs[i] *= mask[i];
      }
      rhs.CopyFromHost(host_rhs.data(), n);
      dvector<float> step(n), again(n);
      ASSERT_TRUE(system.Factorize(stream, modifications));
      ASSERT_TRUE(system.Solve(stream, rhs, step));
      ASSERT_TRUE(system.Solve(stream, rhs, again));
      THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
      steps.push_back(ToHost(step));
      // The Schur complement forms S again (atomics, so not bitwise).
      EXPECT_LT(RelativeError(ToHost(again), steps.back()), 1e-5) << "masked " << masked;
    }
    EXPECT_LT(RelativeError(steps[1], steps[0]), 2e-3) << "masked " << masked;
    if (masked) {
      for (size_t i = 0; i < n; ++i) {
        if (mask[i] == 0.f) {
          EXPECT_EQ(steps[1][i], 0.f) << "held column " << i;
        }
      }
    }
  }

  // H x.
  std::vector<float> host_x(n);
  std::mt19937 rng(3);
  std::normal_distribution<float> g;
  for (float &v : host_x) v = g(rng);
  dvector<float> x(host_x), y_a, y_s;
  assembled.system.linear_system->MultiplyHessian(stream, x, y_a);
  schur.system.linear_system->MultiplyHessian(stream, x, y_s);
  EXPECT_LT(RelativeError(ToHost(y_s), ToHost(y_a)), 1e-5);
}

INSTANTIATE_TEST_SUITE_P(Variants, SchurSystemTest,
                         ::testing::Combine(::testing::ValuesIn(kVariants),
                                            ::testing::Values(ColumnScaling::None,
                                                              ColumnScaling::HessianDiagonal)),
                         [](const ::testing::TestParamInfo<SchurSystemTest::ParamType> &info) {
                           return std::string(std::get<0>(info.param).name) +
                                  (std::get<1>(info.param) == ColumnScaling::None ? "Unscaled"
                                                                                  : "Scaled");
                         });

class SchurSystemMinimizeTest : public ::testing::TestWithParam<Variant> {};

/** The same minimization as the assembled system. */
TEST_P(SchurSystemMinimizeTest, ConvergesLikeAssembled) {
  std::vector<float> final_costs;
  for (LinearSystemType type : {LinearSystemType::Assembled, LinearSystemType::SchurComplement}) {
    SmallBundle bundle(GetParam().options);
    Problem &problem = bundle.GetProblem();
    problem.SetEliminatedStateBatches({bundle.Points()});
    LevenbergMarquardtMinimizerOptions options;
    options.base_options.max_num_iterations = 30;
    options.base_options.linear_system = type;
    options.base_options.sparse_linear_solver_type = SparseLinearSolverType::DenseCholesky;
    options.base_options.column_scaling = ColumnScaling::HessianDiagonal;
    LevenbergMarquardtMinimizer minimizer(options);
    CudaStream stream;
    const MinimizerSummary summary = minimizer.Minimize(stream.GetStream(), problem);
    EXPECT_LT(summary.final_cost, 1e-2f * summary.initial_cost);
    final_costs.push_back(summary.final_cost);
  }
  EXPECT_NEAR(final_costs[1], final_costs[0], 1e-3f * final_costs[0]);
}

INSTANTIATE_TEST_SUITE_P(Variants, SchurSystemMinimizeTest, ::testing::ValuesIn(kVariants),
                         [](const ::testing::TestParamInfo<Variant> &info) {
                           return std::string(info.param.name);
                         });

/**
 * Runs `minimizer` on a bundle with a singular landmark. Returns whether all
 * points stay finite; `moved` receives how far the singular landmark moved.
 */
bool MinimizeSingular(Minimizer &minimizer, MinimizerSummary *summary, float *moved) {
  BundleOptions options;
  options.singular_landmark = true;
  SmallBundle bundle(options);
  Problem &problem = bundle.GetProblem();
  problem.SetEliminatedStateBatches({bundle.Points()});
  const VectorStateBatch<3> *points = bundle.PointBatch();
  std::vector<float> before(points->NumActiveStates() * 3), after(before.size());
  THROW_ON_CUDA_ERROR(cudaMemcpy(before.data(), points->StateDevicePtr(0),
                                 before.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CudaStream stream;
  *summary = minimizer.Minimize(stream.GetStream(), problem);
  THROW_ON_CUDA_ERROR(cudaMemcpy(after.data(), points->StateDevicePtr(0),
                                 after.size() * sizeof(float), cudaMemcpyDeviceToHost));
  *moved = 0.f;
  for (size_t i = after.size() - 3; i < after.size(); ++i) {
    *moved = std::max(*moved, std::fabs(after[i] - before[i]));
  }
  return std::all_of(after.begin(), after.end(), [](float v) { return std::isfinite(v); });
}

MinimizerOptions SingularOptions(LinearSystemType type, bool safety_checks) {
  MinimizerOptions options;
  options.max_num_iterations = 10;
  options.linear_system = type;
  options.sparse_linear_solver_type = SparseLinearSolverType::DenseCholesky;
  options.disable_safety_checks = !safety_checks;
  return options;
}

/**
 * A landmark whose Hessian block is singular (an exactly zero Jacobian
 * column, which no damping of the form λ diag(H) fixes) makes the full
 * system singular: with safety checks Gauss-Newton throws; Levenberg-Marquardt
 * rejects the failed step instead of throwing (with or without checks), and
 * the states stay finite.
 */
TEST(SchurSystemFailureTest, AssembledFailedSolveIsRejected) {
  MinimizerSummary summary;
  float moved = 0.f;
  {
    GaussNewtonMinimizer gn(SingularOptions(LinearSystemType::Assembled, true));
    EXPECT_THROW(MinimizeSingular(gn, &summary, &moved), std::runtime_error);
  }
  for (bool checks : {true, false}) {
    LevenbergMarquardtMinimizerOptions options;
    options.base_options = SingularOptions(LinearSystemType::Assembled, checks);
    LevenbergMarquardtMinimizer lm(options);
    bool finite = false;
    ASSERT_NO_THROW(finite = MinimizeSingular(lm, &summary, &moved)) << "checks " << checks;
    EXPECT_TRUE(finite) << "checks " << checks;
    EXPECT_TRUE(std::isfinite(summary.final_cost));
    EXPECT_LE(summary.final_cost, summary.initial_cost);
  }
}

/**
 * The Schur complement factors a singular landmark block with a small
 * diagonal shift (as Ceres uses a pseudo-inverse): the unobservable landmark
 * stays where it is, and both methods converge on the rest of the problem.
 */
TEST(SchurSystemFailureTest, SchurRegularizesSingularLandmarks) {
  for (bool checks : {true, false}) {
    MinimizerSummary summary;
    float moved = 1.f;
    GaussNewtonMinimizer gn(SingularOptions(LinearSystemType::SchurComplement, checks));
    ASSERT_NO_THROW(EXPECT_TRUE(MinimizeSingular(gn, &summary, &moved))) << "checks " << checks;
    EXPECT_LT(summary.final_cost, 1e-2f * summary.initial_cost);
    EXPECT_LT(moved, 1e-3f);
    LevenbergMarquardtMinimizerOptions options;
    options.base_options = SingularOptions(LinearSystemType::SchurComplement, checks);
    LevenbergMarquardtMinimizer lm(options);
    ASSERT_NO_THROW(EXPECT_TRUE(MinimizeSingular(lm, &summary, &moved))) << "checks " << checks;
    EXPECT_LT(summary.final_cost, 1e-2f * summary.initial_cost);
    EXPECT_LT(moved, 1e-3f);
  }
}

/** Setup errors name what to fix. */
TEST(SchurSystemSetupTest, RejectsInvalidPartitions) {
  CudaStream stream;
  LevenbergMarquardtMinimizerOptions options;
  options.base_options.linear_system = LinearSystemType::SchurComplement;
  {
    SmallBundle bundle;  // no eliminated batches declared
    LevenbergMarquardtMinimizer minimizer(options);
    EXPECT_THROW(minimizer.Minimize(stream.GetStream(), bundle.GetProblem()),
                 std::invalid_argument);
  }
  {
    // A factor between two points: they cannot both be eliminated.
    SmallBundle bundle;
    Problem &problem = bundle.GetProblem();
    dvector<Vector<3>> delta(std::vector<Vector<3>>{{0.f, 0.f, 0.f}});
    VectorBetweenFactorBatch<3> between(delta.data(), 1);
    between.SetNumActiveFactors(1);
    VectorStateBatch<3> *points = bundle.PointBatch();
    problem.AddFactorBatch(&between, {points->StateDevicePtr(1), points->StateDevicePtr(2)});
    problem.SetEliminatedStateBatches({bundle.Points()});
    LevenbergMarquardtMinimizer minimizer(options);
    EXPECT_THROW(minimizer.Minimize(stream.GetStream(), problem), std::invalid_argument);
  }
}

/** The Schur complement has its own reduced solver: sparse_linear_solver_type is not read. */
TEST(SchurSystemSetupTest, IgnoresSparseLinearSolverType) {
  MinimizerOptions options;
  options.linear_system = LinearSystemType::SchurComplement;
  options.sparse_linear_solver_type = SparseLinearSolverType::BlockTridiagonal;
  EXPECT_NO_THROW(internal::CreateLinearSystem(options));
}

/** Matrix-free ImplicitSchur step matches explicit SchurComplement under column scaling,
 * damping, properly masked RHS (both retained and eliminated coordinates), and heterogeneous
 * retained blocks. */
TEST(ImplicitSchurTest, StepMatchesExplicitSchur) {
  CudaStream stream;
  SmallBundle bundle({/*rings=*/1, /*retained_points=*/15});
  Problem &problem = bundle.GetProblem();
  problem.SetEliminatedStateBatches({bundle.Points()});

  auto solve_one = [&](LinearSystemType type, size_t *elim_col_out) {
    BuiltSystem built(stream.GetStream(), problem, type, ColumnScaling::HessianDiagonal);
    if (type == LinearSystemType::ImplicitSchur) {
      MinimizerOptions opts = built.options;
      opts.sparse_linear_solver_config.block_sparse_pcg_options.max_iterations = 500;
      opts.sparse_linear_solver_config.block_sparse_pcg_options.relative_tolerance = 1e-6f;
      built.system.linear_system = internal::CreateLinearSystem(opts);
      internal::SetUpStructure(stream.GetStream(), problem, opts, built.state_ops, built.system);
      built.state.Recreate(stream.GetStream(), problem);
      internal::BuildSystem(stream.GetStream(), problem, built.state, opts, built.system,
                            built.scratch);
      built.system.step.resize(built.system.rhs.size());
    }
    const size_t n = built.system.rhs.size();
    // Poses (66 cols), then eliminated landmarks (897 cols), then retained points (45 cols).
    const size_t elim_col = 66;
    *elim_col_out = elim_col;
    std::vector<float> h_damp(n, 0.25f), h_mask(n, 1.f);
    h_mask[0] = 0.f;         // held retained pose coordinate
    h_mask[elim_col] = 0.f;  // held eliminated landmark coordinate
    h_mask[n - 1] = 0.f;     // held retained point coordinate
    std::vector<float> h_rhs = ToHost(built.system.rhs);
    for (size_t i = 0; i < n; ++i) {
      h_rhs[i] *= h_mask[i];
    }
    dvector<float> d_damp(h_damp), d_mask(h_mask), d_rhs(h_rhs);
    built.system.modifications.damping = &d_damp;
    built.system.modifications.mask = &d_mask;
    EXPECT_TRUE(
        built.system.linear_system->Factorize(stream.GetStream(), built.system.modifications));
    EXPECT_TRUE(built.system.linear_system->Solve(stream.GetStream(), d_rhs, built.system.step));
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
    return ToHost(built.system.step);
  };

  size_t elim_col = 0;
  const std::vector<float> step_exp = solve_one(LinearSystemType::SchurComplement, &elim_col);
  const std::vector<float> step_imp = solve_one(LinearSystemType::ImplicitSchur, &elim_col);
  EXPECT_EQ(step_imp[0], 0.f);
  EXPECT_EQ(step_imp[elim_col], 0.f);
  EXPECT_EQ(step_imp.back(), 0.f);
  EXPECT_LT(RelativeError(step_imp, step_exp), 1e-3);
}

/** Direct MultiplyReduced matches explicit Schur S*x on random vectors and rejects aliasing. */
TEST(ImplicitSchurTest, DirectMultiplyReducedMatchesExplicit) {
  CudaStream stream;
  SmallBundle bundle({/*rings=*/1, /*retained_points=*/15});
  Problem &problem = bundle.GetProblem();
  problem.SetEliminatedStateBatches({bundle.Points()});

  auto run_sys = [&](LinearSystemType type, const dvector<float> &x_in,
                     std::vector<float> *y_out) {
    BuiltSystem built(stream.GetStream(), problem, type, ColumnScaling::HessianDiagonal);
    const size_t n = built.system.rhs.size();
    std::vector<float> h_damp(n, 0.1f), h_mask(n, 1.f);
    h_mask[0] = 0.f;
    h_mask[66] = 0.f;
    std::vector<float> h_rhs = ToHost(built.system.rhs);
    for (size_t i = 0; i < n; ++i) h_rhs[i] *= h_mask[i];
    dvector<float> d_damp(h_damp), d_mask(h_mask), d_rhs(h_rhs);
    built.system.modifications.damping = &d_damp;
    built.system.modifications.mask = &d_mask;
    ASSERT_TRUE(
        built.system.linear_system->Factorize(stream.GetStream(), built.system.modifications));
    ASSERT_TRUE(built.system.linear_system->Solve(stream.GetStream(), d_rhs, built.system.step));
    auto *schur = dynamic_cast<SchurSystem *>(built.system.linear_system.get());
    ASSERT_NE(schur, nullptr);
    dvector<float> y_dev;
    schur->MultiplyReduced(stream.GetStream(), x_in, y_dev);
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
    *y_out = ToHost(y_dev);
    if (type == LinearSystemType::ImplicitSchur) {
      EXPECT_THROW(schur->MultiplyReduced(stream.GetStream(), y_dev, y_dev), std::invalid_argument);
    }
  };

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  std::vector<float> hx(111);  // 66 pose cols + 45 retained point cols
  for (float &v : hx) v = dist(rng);
  dvector<float> dx(hx);
  std::vector<float> y_exp, y_imp;
  run_sys(LinearSystemType::SchurComplement, dx, &y_exp);
  run_sys(LinearSystemType::ImplicitSchur, dx, &y_imp);
  EXPECT_LT(RelativeError(y_imp, y_exp), 1e-5);
}

/** Rejects invalid ImplicitSchur options and CUDA graph capture before enqueueing GPU work. */
TEST(ImplicitSchurTest, RejectsInvalidOptionsAndCapturedCall) {
  {
    MinimizerOptions opts;
    opts.linear_system = LinearSystemType::ImplicitSchur;
    opts.sparse_linear_solver_config.block_sparse_pcg_options.deterministic_mode = true;
    EXPECT_THROW(internal::CreateLinearSystem(opts), std::invalid_argument);
  }
  {
    MinimizerOptions opts;
    opts.linear_system = LinearSystemType::ImplicitSchur;
    opts.sparse_linear_solver_config.block_sparse_pcg_options.pivot_floor = 0.f;
    EXPECT_THROW(internal::CreateLinearSystem(opts), std::invalid_argument);
  }
  {
    MinimizerOptions opts;
    opts.linear_system = LinearSystemType::ImplicitSchur;
    opts.sparse_linear_solver_config.block_sparse_pcg_options.check_period = 0;
    EXPECT_THROW(internal::CreateLinearSystem(opts), std::invalid_argument);
  }
  // CUDA graph capture must throw before any GPU work.
  CudaStream stream;
  SmallBundle bundle;
  Problem &problem = bundle.GetProblem();
  problem.SetEliminatedStateBatches({bundle.Points()});
  LevenbergMarquardtMinimizerOptions options;
  options.base_options.linear_system = LinearSystemType::ImplicitSchur;
  options.base_options.real_time = true;
  options.base_options.reuse_structure = true;
  options.base_options.disable_safety_checks = true;
  options.base_options.max_num_iterations = 2;
  LevenbergMarquardtMinimizer lm(options);
  lm.Initialize(stream.GetStream(), problem);

  THROW_ON_CUDA_ERROR(cudaStreamBeginCapture(stream.GetStream(), cudaStreamCaptureModeThreadLocal));
  EXPECT_THROW(lm.Minimize(stream.GetStream(), problem), std::invalid_argument);
  cudaGraph_t graph = nullptr;
  EXPECT_EQ(cudaStreamEndCapture(stream.GetStream(), &graph), cudaSuccess);
  if (graph != nullptr) {
    cudaGraphDestroy(graph);
  }
}

/** Non-finite RHS returns false and poisons step with NaN so LM rejects the step;
 * large finite RHS (||b|| ~ 1e20, overflowing float32 norm^2) still solves cleanly in double. */
TEST(ImplicitSchurTest, HandlesOverflowingNormAndFailureNanContract) {
  CudaStream stream;
  SmallBundle bundle;
  Problem &problem = bundle.GetProblem();
  problem.SetEliminatedStateBatches({bundle.Points()});
  BuiltSystem built(stream.GetStream(), problem, LinearSystemType::ImplicitSchur,
                    ColumnScaling::None);
  ASSERT_TRUE(
      built.system.linear_system->Factorize(stream.GetStream(), built.system.modifications));

  // Case 1: Large finite RHS whose float32 squared norm would overflow to Inf.
  std::vector<float> h_rhs = ToHost(built.system.rhs);
  const float scale = 1e19f;
  for (float &v : h_rhs) v = (v >= 0.f ? scale : -scale);
  dvector<float> d_big_rhs(h_rhs);
  EXPECT_TRUE(built.system.linear_system->Solve(stream.GetStream(), d_big_rhs, built.system.step));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
  const std::vector<float> big_step = ToHost(built.system.step);
  EXPECT_TRUE(std::all_of(big_step.begin(), big_step.end(),
                          [](float v) { return std::isfinite(v); }));

  // Case 2: Non-finite RHS must return false AND write NaN into step (not finite zeros).
  h_rhs[0] = std::numeric_limits<float>::quiet_NaN();
  dvector<float> d_nan_rhs(h_rhs);
  EXPECT_FALSE(built.system.linear_system->Solve(stream.GetStream(), d_nan_rhs, built.system.step));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
  const std::vector<float> nan_step = ToHost(built.system.step);
  EXPECT_TRUE(std::any_of(nan_step.begin(), nan_step.end(),
                          [](float v) { return !std::isfinite(v); }));
}

/** Eliminates FP32 large-minus-large diagonal cancellation (r1 = 8192*(x+e), r2 = x-1). */
TEST(ImplicitSchurTest, AvoidsLargeMinusLargeDiagonalCancellation) {
  CudaStream stream;
  // 1 retained 6-DOF state (VectorStateBatch<6>) and 1 eliminated 1-DOF state (VectorStateBatch<1>).
  dvector<float> x_vals(std::vector<float>(6, 0.f));
  dvector<float> e_vals(std::vector<float>(1, 0.f));
  VectorStateBatch<6> x_batch(x_vals.data(), 1);
  x_batch.SetNumActiveStates(1);
  VectorStateBatch<1> e_batch(e_vals.data(), 1);
  e_batch.SetNumActiveStates(1);

  // Use a tiny local analytic factor: r = 8192 * (x_0 + e_0) and prior r = x - (1, 0, ..., 0).
  class CouplingBatch : public SizedFactorBatch<1, 6, 1> {
   public:
    CouplingBatch() : SizedFactorBatch<1, 6, 1>(1) { SetNumActiveFactors(1); }
    bool Evaluate(float *residuals, float *jacobians, const float *const *states,
                  cudaStream_t s, const int *, size_t) const override {
      float hx[6], he[1];
      const float *ptrs[2];
      THROW_ON_CUDA_ERROR(cudaMemcpyAsync(ptrs, states, sizeof(ptrs), cudaMemcpyDeviceToHost, s));
      THROW_ON_CUDA_ERROR(cudaStreamSynchronize(s));
      THROW_ON_CUDA_ERROR(cudaMemcpy(hx, ptrs[0], sizeof(hx), cudaMemcpyDeviceToHost));
      THROW_ON_CUDA_ERROR(cudaMemcpy(he, ptrs[1], sizeof(he), cudaMemcpyDeviceToHost));
      if (residuals != nullptr) {
        const float r = 8192.f * (hx[0] + he[0]);
        THROW_ON_CUDA_ERROR(cudaMemcpy(residuals, &r, sizeof(r), cudaMemcpyHostToDevice));
      }
      if (jacobians != nullptr) {
        const float J[7] = {8192.f, 0.f, 0.f, 0.f, 0.f, 0.f, 8192.f};
        THROW_ON_CUDA_ERROR(cudaMemcpy(jacobians, J, sizeof(J), cudaMemcpyHostToDevice));
      }
      return true;
    }
  };
  class PriorBatch : public SizedFactorBatch<6, 6> {
   public:
    PriorBatch() : SizedFactorBatch<6, 6>(1) { SetNumActiveFactors(1); }
    bool Evaluate(float *residuals, float *jacobians, const float *const *states,
                  cudaStream_t s, const int *, size_t) const override {
      float hx[6];
      const float *ptr = nullptr;
      THROW_ON_CUDA_ERROR(cudaMemcpyAsync(&ptr, states, sizeof(ptr), cudaMemcpyDeviceToHost, s));
      THROW_ON_CUDA_ERROR(cudaStreamSynchronize(s));
      THROW_ON_CUDA_ERROR(cudaMemcpy(hx, ptr, sizeof(hx), cudaMemcpyDeviceToHost));
      if (residuals != nullptr) {
        float r[6] = {hx[0] - 1.f, hx[1], hx[2], hx[3], hx[4], hx[5]};
        THROW_ON_CUDA_ERROR(cudaMemcpy(residuals, r, sizeof(r), cudaMemcpyHostToDevice));
      }
      if (jacobians != nullptr) {
        float J[36] = {};
        for (int i = 0; i < 6; ++i) J[i * 6 + i] = 1.f;
        THROW_ON_CUDA_ERROR(cudaMemcpy(jacobians, J, sizeof(J), cudaMemcpyHostToDevice));
      }
      return true;
    }
  };

  CouplingBatch coupling;
  PriorBatch prior;
  Problem problem;
  problem.AddStateBatch(&x_batch);
  problem.AddStateBatch(&e_batch);
  problem.AddFactorBatch(&coupling, {x_batch.StateDevicePtr(0), e_batch.StateDevicePtr(0)});
  problem.AddFactorBatch(&prior, {x_batch.StateDevicePtr(0)});
  problem.SetEliminatedStateBatches({&e_batch});

  BuiltSystem built(stream.GetStream(), problem, LinearSystemType::ImplicitSchur,
                    ColumnScaling::None);
  ASSERT_TRUE(
      built.system.linear_system->Factorize(stream.GetStream(), built.system.modifications));
  ASSERT_TRUE(built.system.linear_system->Solve(stream.GetStream(), built.system.rhs,
                                                built.system.step));
  auto *schur = dynamic_cast<SchurSystem *>(built.system.linear_system.get());
  ASSERT_NE(schur, nullptr);
  dvector<float> e0(std::vector<float>{1.f, 0.f, 0.f, 0.f, 0.f, 0.f});
  dvector<float> Se0;
  schur->MultiplyReduced(stream.GetStream(), e0, Se0);
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
  const std::vector<float> h_Se0 = ToHost(Se0);
  const std::vector<float> h_step = ToHost(built.system.step);
  // Exact Schur diagonal S_00 = (2^26 - 2^26) + 1 = 1, step_0 = 1.
  EXPECT_NEAR(h_Se0[0], 1.f, 1e-5f);
  EXPECT_NEAR(h_step[0], 1.f, 1e-4f);
}

/** ImplicitSchur converges to the same cost as SchurComplement across standard, heterogeneous,
 * and partitioned bundle adjustment problems. */
TEST(ImplicitSchurTest, MatchesExplicitSchurOnSmallBundle) {
  CudaStream stream;
  auto run = [&](LinearSystemType type, const BundleOptions &bundle_opts) {
    SmallBundle bundle(bundle_opts);
    Problem &problem = bundle.GetProblem();
    problem.SetEliminatedStateBatches({bundle.Points()});
    LevenbergMarquardtMinimizerOptions options;
    options.base_options.linear_system = type;
    options.base_options.column_scaling = ColumnScaling::HessianDiagonal;
    options.base_options.max_num_iterations = 30;
    options.base_options.sparse_linear_solver_config.block_sparse_pcg_options.max_iterations = 200;
    options.base_options.sparse_linear_solver_config.block_sparse_pcg_options.relative_tolerance =
        1e-4f;
    LevenbergMarquardtMinimizer lm(options);
    return lm.Minimize(stream.GetStream(), problem);
  };

  for (const BundleOptions &bundle_opts :
       std::vector<BundleOptions>{{/*rings=*/1, /*retained_points=*/0},
                                  {/*rings=*/1, /*retained_points=*/20},
                                  {/*rings=*/2, /*retained_points=*/0}}) {
    const MinimizerSummary exp = run(LinearSystemType::SchurComplement, bundle_opts);
    const MinimizerSummary imp = run(LinearSystemType::ImplicitSchur, bundle_opts);
    ASSERT_TRUE(exp.Converged());
    ASSERT_TRUE(imp.Converged()) << imp.message;
    EXPECT_LT(imp.final_cost, 1e-2f * imp.initial_cost);
    EXPECT_NEAR(imp.final_cost, exp.final_cost, std::max(1e-2f, 5e-2f * exp.final_cost));
  }
}

/** GaussNewtonMinimizer also converges with LinearSystemType::ImplicitSchur. */
TEST(ImplicitSchurTest, GaussNewtonWithImplicitSchur) {
  CudaStream stream;
  SmallBundle bundle;
  Problem &problem = bundle.GetProblem();
  problem.SetEliminatedStateBatches({bundle.Points()});
  MinimizerOptions options;
  options.linear_system = LinearSystemType::ImplicitSchur;
  options.column_scaling = ColumnScaling::HessianDiagonal;
  options.max_num_iterations = 20;
  options.sparse_linear_solver_config.block_sparse_pcg_options.max_iterations = 200;
  options.sparse_linear_solver_config.block_sparse_pcg_options.relative_tolerance = 1e-4f;
  GaussNewtonMinimizer gn(options);
  const MinimizerSummary summary = gn.Minimize(stream.GetStream(), problem);
  ASSERT_TRUE(summary.Converged()) << summary.message;
  EXPECT_LT(summary.final_cost, 1e-2f * summary.initial_cost);
}

}  // namespace
}  // namespace cunls
