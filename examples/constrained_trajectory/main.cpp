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

// Constrained trajectory optimization of a batch of differential-drive robots
// with SequentialQuadraticMinimizer (and AugmentedLagrangianMinimizer for
// comparison): 256 robots plan 40 steps each to follow a straight path past
// two disk obstacles, with
//   - the dynamics as equality constraints (SE2DifferentialDriveFactorBatch
//     wrapped in ConstraintFactorBatch),
//   - the obstacles as inequality constraints (SE2DiskClearanceFactorBatch),
//   - wheel speeds within +-12 rad/s (state bounds),
//   - wheel accelerations within +-3 rad/s per step (linear inequalities:
//     VectorBetweenFactorBatch rows),
// and a tracking + effort objective. One subproblem per robot.

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/helper.h"
#include "cunls/common/types.h"
#include "cunls/factor/between/vector_between_factor_batch.h"
#include "cunls/factor/clearance/se2_disk_clearance_factor_batch.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/factor/dynamics/se2_differential_drive_factor_batch.h"
#include "cunls/factor/prior/prior_vector_factor_batch.h"
#include "cunls/factor/prior/se2_prior_factor_batch.h"
#include "cunls/factor/weighted_factor_batch.h"
#include "cunls/minimizer/constrained/augmented_lagrangian_minimizer.h"
#include "cunls/minimizer/constrained/sequential_quadratic_minimizer.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/state/se2_state_batch.h"
#include "cunls/state/vector_state_batch.h"
#include "utils/report.h"

using cunls::dvector;

namespace {

constexpr int kRobots = 256, kSteps = 40;
constexpr float kDt = 0.1f, kRadius = 0.15f, kMargin = 0.05f;

/** Row-major 3x3 SE(2) matrix. */
std::vector<float> Pose(float x, float y, float theta) {
  const float c = std::cos(theta), s = std::sin(theta);
  return {c, -s, x, s, c, y, 0, 0, 1};
}

/** The scene's data: start poses, reference poses and obstacles per robot. */
struct Scene {
  std::vector<float> poses, references, obstacles;
  std::vector<int> pose_ids, control_ids, constant;
  std::vector<int> clear_pose;  // pose of each clearance factor
};

Scene MakeScene() {
  Scene scene;
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  for (int b = 0; b < kRobots; ++b) {
    const float heading = 0.2f * u(rng);
    for (int k = 0; k <= kSteps; ++k) {
      const auto start = Pose(0.f, 0.f, heading);  // every pose starts at the robot's position
      scene.poses.insert(scene.poses.end(), start.begin(), start.end());
      scene.pose_ids.push_back(b);
    }
    scene.constant.push_back(b * (kSteps + 1));
    for (int k = 0; k < kSteps; ++k) {
      const float s = 0.1f * (k + 1);  // 1 m/s along the heading
      const auto ref = Pose(s * std::cos(heading), s * std::sin(heading), heading);
      scene.references.insert(scene.references.end(), ref.begin(), ref.end());
      scene.control_ids.push_back(b);
    }
    // Two obstacles on the path, at steps 13 and 27; every pose of the trajectory keeps clear.
    for (int at : {13, 27}) {
      const float s = 0.1f * at;
      const float x = s * std::cos(heading) + 0.03f * u(rng);
      const float y = s * std::sin(heading) + 0.05f * u(rng);
      for (int k = 1; k <= kSteps; ++k) {
        scene.obstacles.insert(scene.obstacles.end(), {x, y, kRadius});
        scene.clear_pose.push_back(b * (kSteps + 1) + k);
      }
    }
  }
  return scene;
}

/** Solves the scene with `solve` (SQP or AL) and reports the outcome; true when all is feasible. */
template <typename Solve>
bool Run(const char *name, const Scene &scene, Solve &&solve) {
  const int poses_n = kRobots * (kSteps + 1), controls_n = kRobots * kSteps;
  const int rates_n = kRobots * (kSteps - 1), clears_n = static_cast<int>(scene.clear_pose.size());
  dvector<float> poses(scene.poses), references(scene.references), obstacles(scene.obstacles);
  dvector<float> controls(std::vector<float>(2 * controls_n, 0.f));
  dvector<float> zeros(std::vector<float>(2 * controls_n, 0.f));
  dvector<float> rate_limit(std::vector<float>(2 * rates_n, 3.f));
  dvector<float> dts(std::vector<float>(controls_n, kDt));
  dvector<float> lower(std::vector<float>(2 * controls_n, -12.f));
  dvector<float> upper(std::vector<float>(2 * controls_n, 12.f));
  dvector<int> constant(scene.constant), pose_ids(scene.pose_ids), control_ids(scene.control_ids);

  // States: poses (the first of each robot constant) and wheel speeds within their bounds.
  cunls::SE2StateBatch pose_states(poses.data(), poses_n, constant.data(), kRobots);
  pose_states.SetNumActiveStates(poses_n, kRobots);
  cunls::VectorStateBatch<2> control_states(controls.data(), controls_n);
  control_states.SetNumActiveStates(controls_n);
  control_states.SetBounds(lower.data(), upper.data());

  // Objective: follow the reference, small effort.
  cunls::SE2PriorFactorBatch track(reinterpret_cast<const cunls::SE2Transform *>(references.data()),
                                   controls_n);
  track.SetNumActiveFactors(controls_n);
  cunls::WeightedFactorBatch<cunls::PriorVectorFactorBatch<2>> effort(
      0.05f, reinterpret_cast<const cunls::Vector<2> *>(zeros.data()),
      static_cast<size_t>(controls_n));
  effort.SetNumActiveFactors(controls_n);

  // Constraints: dynamics (equalities), wheel accelerations and obstacles (inequalities).
  cunls::SE2DifferentialDriveFactorBatch dynamics(dts.data(), 0.125f, 0.5f, controls_n);
  dynamics.SetNumActiveFactors(controls_n);
  cunls::ConstraintFactorBatch hard_dynamics(&dynamics, cunls::ConstraintKind::kEquality);
  // VectorBetween: u_a - u_b - 3; with (a, b) = (k + 1, k) and (k, k + 1): |u_{k+1} - u_k| <= 3.
  cunls::VectorBetweenFactorBatch<2> rise(
      reinterpret_cast<const cunls::Vector<2> *>(rate_limit.data()), rates_n);
  cunls::VectorBetweenFactorBatch<2> fall(
      reinterpret_cast<const cunls::Vector<2> *>(rate_limit.data()), rates_n);
  rise.SetNumActiveFactors(rates_n);
  fall.SetNumActiveFactors(rates_n);
  cunls::ConstraintFactorBatch rise_limit(&rise, cunls::ConstraintKind::kInequality);
  cunls::ConstraintFactorBatch fall_limit(&fall, cunls::ConstraintKind::kInequality);
  cunls::SE2DiskClearanceFactorBatch clearance(obstacles.data(), kMargin, clears_n);
  clearance.SetNumActiveFactors(clears_n);
  cunls::ConstraintFactorBatch keep_out(&clearance, cunls::ConstraintKind::kInequality);

  cunls::Problem problem;
  problem.AddStateBatch(&pose_states);
  problem.AddStateBatch(&control_states);
  std::vector<float *> dyn, trk, eff, up, down, clr;
  for (int b = 0; b < kRobots; ++b) {
    for (int k = 0; k < kSteps; ++k) {
      dyn.push_back(pose_states.StateDevicePtr(b * (kSteps + 1) + k));
      dyn.push_back(control_states.StateDevicePtr(b * kSteps + k));
      dyn.push_back(pose_states.StateDevicePtr(b * (kSteps + 1) + k + 1));
      trk.push_back(pose_states.StateDevicePtr(b * (kSteps + 1) + k + 1));
      eff.push_back(control_states.StateDevicePtr(b * kSteps + k));
    }
    for (int k = 0; k + 1 < kSteps; ++k) {
      up.push_back(control_states.StateDevicePtr(b * kSteps + k + 1));
      up.push_back(control_states.StateDevicePtr(b * kSteps + k));
      down.push_back(control_states.StateDevicePtr(b * kSteps + k));
      down.push_back(control_states.StateDevicePtr(b * kSteps + k + 1));
    }
  }
  for (int p : scene.clear_pose) {
    clr.push_back(pose_states.StateDevicePtr(p));
  }
  problem.AddFactorBatch(&track, trk);
  problem.AddFactorBatch(&effort, eff);
  problem.AddFactorBatch(&hard_dynamics, dyn);
  problem.AddFactorBatch(&rise_limit, up);
  problem.AddFactorBatch(&fall_limit, down);
  problem.AddFactorBatch(&keep_out, clr);
  // One subproblem per robot.
  problem.SetProblemPartition(kRobots, {pose_ids.data(), control_ids.data()});

  cunls::CudaStream stream;
  const auto start = std::chrono::steady_clock::now();
  const bool all_feasible = solve(stream.GetStream(), problem);
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  examples::PrintValue(std::string(name) + " wall time [ms] (incl. setup)", ms);
  return all_feasible;
}

}  // namespace

int main() {
  examples::PrintTitle("Constrained trajectories: " + std::to_string(kRobots) + " robots x " +
                       std::to_string(kSteps) + " steps (dynamics, obstacles, wheel limits)");
  const Scene scene = MakeScene();

  const bool sqp_ok = Run("SQP", scene, [](cudaStream_t stream, cunls::Problem &problem) {
    cunls::SequentialQuadraticMinimizerOptions options;  // defaults: 30 SQP iterations
    options.base_options.max_num_iterations = 50;
    cunls::SequentialQuadraticMinimizer solver(options);
    const auto summary = solver.Minimize(stream, problem);
    examples::PrintValue("SQP", summary.message);
    examples::PrintValue("SQP termination", cunls::ToString(summary.termination_reason));
    examples::PrintValue("SQP max violation", summary.max_violation);
    examples::PrintValue("SQP objective", summary.final_cost);
    return summary.max_violation <= 1e-3f &&
           summary.termination_reason < cunls::TerminationReason::NonFiniteStep;
  });

  Run("AL", scene, [](cudaStream_t stream, cunls::Problem &problem) {
    cunls::AugmentedLagrangianMinimizerOptions options;
    cunls::AugmentedLagrangianMinimizer solver(options);
    const auto summary = solver.Minimize(stream, problem);
    examples::PrintValue("AL", summary.message);
    examples::PrintValue("AL max violation", summary.max_violation);
    examples::PrintValue("AL objective", summary.final_cost);
    return summary.max_violation <= 1e-3f;
  });

  return examples::QualityExitCode(sqp_ok);
}
