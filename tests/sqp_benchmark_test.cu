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

// Benchmarks of the constrained minimizers (SequentialQuadraticMinimizer and
// AugmentedLagrangianMinimizer) on the problem shapes they must handle:
//
//   ik_<B>          batched 7-DOF inverse kinematics: link pose target, posture,
//                   joint limits (state bounds), two sphere obstacles around
//                   links (inequalities through LinkFrameFactorBatch)
//   car_<B>x<N>     batched differential-drive trajectories: dynamics
//                   equalities, wheel-speed bounds, wheel-acceleration limits
//                   (linear inequalities), disk obstacles on the path
//   long_<N>        one car trajectory of N steps (one large problem)
//   mixed_<B>       IK and car instances in one problem (different structures)
//   hs_<B>          Hock-Schittkowski HS6 / HS2 instances from random starts
//
// Each case is solved from the same start by every method in SQP_BENCH_METHODS
// (default "sqp,al"; also "sqp_rt", "al_rt": fixed real-time budgets). The
// quality is measured independently of the minimizers: the objective and the
// largest scaled constraint violation of every subproblem from the factors
// themselves. Output lines:
//
//   BENCH <case> <method> <solver> setup_ms=.. median_ms=.. iterations=.. feasible=..%
//         max_violation=.. objective=..
//   COMPARE <case> <method> vs <reference>: median / p90 relative objective
//         difference over the instances feasible in both
//
// Run: nls_tests --gtest_also_run_disabled_tests --gtest_filter='SqpBenchmark.*'
// with SQP_BENCH_CASES (comma separated prefixes, default all), SQP_BENCH_REPS.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/helper.h"
#include "cunls/common/types.h"
#include "cunls/cunls.h"
#include "tests/utils.h"

namespace cunls {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kFeasibleTolerance = 1e-3f;  ///< Scaled violation counted as feasible.

std::vector<std::string> EnvList(const char *name, const std::string &fallback) {
  const char *env = std::getenv(name);
  const std::string list = env != nullptr ? env : fallback;
  std::vector<std::string> out;
  for (size_t at = 0; at <= list.size();) {
    const size_t comma = std::min(list.find(',', at), list.size());
    if (comma > at) {
      out.push_back(list.substr(at, comma - at));
    }
    at = comma + 1;
  }
  return out;
}

bool CaseEnabled(const std::string &name) {
  const auto cases = EnvList("SQP_BENCH_CASES", "");
  if (cases.empty()) {
    return true;
  }
  for (const std::string &c : cases) {
    if (name.rfind(c, 0) == 0) {
      return true;
    }
  }
  return false;
}

int Reps(int fallback) {
  const char *env = std::getenv("SQP_BENCH_REPS");
  return env != nullptr ? std::atoi(env) : fallback;
}

const char *SolverName(SparseLinearSolverType t) {
  switch (t) {
    case SparseLinearSolverType::BlockSparseCholesky:
      return "chol";
    case SparseLinearSolverType::BlockTridiagonal:
      return "tridiag";
    case SparseLinearSolverType::cuDSS:
      return "cudss";
    case SparseLinearSolverType::DenseLDLT:
      return "ldlt";
    case SparseLinearSolverType::DenseCholesky:
      return "dense_chol";
    case SparseLinearSolverType::BlockSparsePCG:
      return "pcg";
    default:
      return "other";
  }
}

// ---------------------------------------------------------------------------
// Scene: a problem assembled from several builders, with the bookkeeping for
// resets, the subproblem partition and the independent quality check.
// ---------------------------------------------------------------------------

/** A factor batch tracked for the quality check: its pointers and subproblems. */
struct Tracked {
  const FactorBatch *batch = nullptr;
  const ConstraintFactorBatchBase *constraint = nullptr;  ///< Non-null for constraint rows.
  std::shared_ptr<dvector<float *>> pointers;
  std::vector<int> problem_of_factor;
};

class Scene {
 public:
  template <typename T, typename... Args>
  T *Make(Args &&...args) {
    auto p = std::make_shared<T>(std::forward<Args>(args)...);
    keep_.push_back(p);
    return p.get();
  }

  /** Adds a state batch whose state i belongs to subproblem ids[i] (stage stages[i]). */
  void AddStates(StateBatch *batch, std::vector<int> ids, std::vector<int> stages) {
    problem.AddStateBatch(batch);
    ids_.push_back(std::move(ids));
    stages_.push_back(std::move(stages));
  }

  /** Adds a factor batch; `problem_of_factor` names each factor's subproblem. */
  void AddFactors(FactorBatch *batch, const std::vector<float *> &pointers,
                  std::vector<int> problem_of_factor) {
    problem.AddFactorBatch(batch, pointers);
    Tracked t;
    t.batch = batch;
    t.constraint = dynamic_cast<const ConstraintFactorBatchBase *>(batch);
    t.pointers = std::make_shared<dvector<float *>>(pointers);
    t.problem_of_factor = std::move(problem_of_factor);
    tracked_.push_back(std::move(t));
  }

  /** A new subproblem id. */
  int NewProblem() { return num_problems_++; }
  int NumProblems() const { return num_problems_; }

  void OnReset(std::function<void(cudaStream_t)> f) { resets_.push_back(std::move(f)); }

  /** Sets the partition (and the stages when `stages`) once every batch is added. */
  void Finish(bool stages) {
    std::vector<const int *> id_ptrs, stage_ptrs;
    for (size_t b = 0; b < ids_.size(); ++b) {
      d_ids_.push_back(std::make_shared<dvector<int>>(ids_[b]));
      d_stages_.push_back(std::make_shared<dvector<int>>(stages_[b]));
      id_ptrs.push_back(d_ids_.back()->data());
      stage_ptrs.push_back(d_stages_.back()->data());
    }
    if (num_problems_ > 1) {
      problem.SetProblemPartition(num_problems_, id_ptrs);
    }
    if (stages) {
      problem.SetStateStages(stage_ptrs);
    }
  }

  void Reset(cudaStream_t stream) {
    for (auto &f : resets_) {
      f(stream);
    }
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  }

  /** Per subproblem: objective ½Σ‖r‖² and the largest scaled violation. */
  void Evaluate(cudaStream_t stream, std::vector<double> &objective,
                std::vector<double> &violation) const {
    objective.assign(num_problems_, 0.0);
    violation.assign(num_problems_, 0.0);
    for (const Tracked &t : tracked_) {
      const size_t n = t.batch->NumActiveFactors(), m = t.batch->ResidualsSize();
      if (n == 0) {
        continue;
      }
      dvector<float> values(n * m);
      bool ok =
          t.constraint != nullptr
              ? t.constraint->EvaluateConstraint(values.data(), nullptr, t.pointers->data(), stream)
              : t.batch->Evaluate(values.data(), nullptr, t.pointers->data(), stream);
      THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
      EXPECT_TRUE(ok);
      const auto h = test_utils::ToHost(values);
      double batch_worst = 0;
      size_t worst_factor = 0;
      for (size_t f = 0; f < n; ++f) {
        const int p = t.problem_of_factor[f];
        for (size_t r = 0; r < m; ++r) {
          const double v = h[f * m + r];
          if (t.constraint == nullptr) {
            objective[p] += 0.5 * v * v;
            continue;
          }
          const bool equality = t.constraint->Kind() == ConstraintKind::kEquality;
          const double viol = equality ? std::fabs(v) : std::max(v, 0.0);
          // NaN sticks: a NaN row is not overwritten by a later finite one.
          if (!std::isnan(violation[p]) && !(viol <= violation[p])) {
            violation[p] = viol;
          }
          if (!(viol <= batch_worst)) {
            batch_worst = viol;
            worst_factor = f;
          }
        }
      }
      if (t.constraint != nullptr && std::getenv("SQP_BENCH_LOG") != nullptr) {
        std::printf(
            "  constraint batch (%zu rows/factor, %zu factors): max violation %.3e at "
            "factor %zu\n",
            m, n, batch_worst, worst_factor);
      }
    }
  }

  Problem problem;

 private:
  std::vector<std::shared_ptr<void>> keep_;
  std::vector<std::vector<int>> ids_, stages_;
  std::vector<std::shared_ptr<dvector<int>>> d_ids_, d_stages_;
  std::vector<Tracked> tracked_;
  std::vector<std::function<void(cudaStream_t)>> resets_;
  int num_problems_ = 0;
};

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

using JT = ArticulationJointType;
using M4 = std::array<double, 16>;

/** A 7-DOF arm: revolute joints alternating about z and y, 0.3 m links, limits ±(2.4, 1.6). */
ArticulationDescription Arm() {
  ArticulationDescription d;
  d.joint_q_start = d.joint_qd_start = {0};
  for (int j = 0; j < 7; ++j) {
    const bool z = j % 2 == 0;
    d.joint_type.push_back(static_cast<int>(JT::kRevolute));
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

M4 Mul(const M4 &a, const M4 &b) {
  M4 c{};
  for (int r = 0; r < 4; ++r) {
    for (int k = 0; k < 4; ++k) {
      for (int i = 0; i < 4; ++i) {
        c[4 * r + k] += a[4 * r + i] * b[4 * i + k];
      }
    }
  }
  return c;
}

/** World pose of every link of Arm() at q (float64). */
std::vector<M4> ArmFk(const ArticulationDescription &d, const float *q) {
  std::vector<M4> out;
  M4 T = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  for (size_t j = 0; j < d.joint_type.size(); ++j) {
    M4 X = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    X[3] = d.joint_X_p[7 * j];
    X[7] = d.joint_X_p[7 * j + 1];
    X[11] = d.joint_X_p[7 * j + 2];
    const float *a = d.joint_axis.data() + 3 * j;
    const double c = std::cos(q[j]), s = std::sin(q[j]), k = 1 - c;
    const double x = a[0], y = a[1], z = a[2];
    const M4 R = {c + k * x * x,
                  k * x * y - s * z,
                  k * x * z + s * y,
                  0,
                  k * x * y + s * z,
                  c + k * y * y,
                  k * y * z - s * x,
                  0,
                  k * x * z - s * y,
                  k * y * z + s * x,
                  c + k * z * z,
                  0,
                  0,
                  0,
                  0,
                  1};
    T = Mul(Mul(T, X), R);
    out.push_back(T);
  }
  return out;
}

std::array<float, 7> PoseOf(const M4 &T) {
  const double tr = T[0] + T[5] + T[10];
  double x, y, z, w;
  if (tr > 0) {
    const double s = std::sqrt(tr + 1.0) * 2;
    w = 0.25 * s, x = (T[9] - T[6]) / s, y = (T[2] - T[8]) / s, z = (T[4] - T[1]) / s;
  } else if (T[0] > T[5] && T[0] > T[10]) {
    const double s = std::sqrt(1.0 + T[0] - T[5] - T[10]) * 2;
    w = (T[9] - T[6]) / s, x = 0.25 * s, y = (T[1] + T[4]) / s, z = (T[2] + T[8]) / s;
  } else if (T[5] > T[10]) {
    const double s = std::sqrt(1.0 + T[5] - T[0] - T[10]) * 2;
    w = (T[2] - T[8]) / s, x = (T[1] + T[4]) / s, y = 0.25 * s, z = (T[6] + T[9]) / s;
  } else {
    const double s = std::sqrt(1.0 + T[10] - T[0] - T[5]) * 2;
    w = (T[4] - T[1]) / s, x = (T[2] + T[8]) / s, y = (T[6] + T[9]) / s, z = 0.25 * s;
  }
  return {float(T[3]), float(T[7]), float(T[11]), float(x), float(y), float(z), float(w)};
}

/**
 * B IK instances of Arm(): reach the end-effector pose of a random in-limit
 * configuration from that configuration perturbed by ±0.4 rad, with a small
 * posture term, joint limits as state bounds, and spheres (radius 0.08, margin
 * 0.02) that links 3 and 5 must avoid, centred near where those links start.
 */
void AddIk(Scene &scene, int B, unsigned seed) {
  static const ArticulationDescription d = Arm();
  auto *topo = scene.Make<ArticulationTopology>(d);
  const int C = topo->CoordCount(), T = topo->DofCount(), ee = 6;
  auto *states = scene.Make<ArticulationStateBatch>(*topo, B);
  states->SetNumActiveStates(B);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::vector<float> targets, q0, spheres;
  std::vector<int> ids, problems, sphere_links, sphere_problems;
  for (int s = 0; s < B; ++s) {
    std::vector<float> q(C);
    for (int k = 0; k < C; ++k) {
      q[k] = 0.9f * d.limit_upper[k] * u(rng);
    }
    const auto p = PoseOf(ArmFk(d, q.data())[ee]);
    targets.insert(targets.end(), p.begin(), p.end());
    std::vector<float> start(C);
    for (int k = 0; k < C; ++k) {
      start[k] = q[k] + 0.4f * u(rng);
    }
    q0.insert(q0.end(), start.begin(), start.end());
    const auto fk0 = ArmFk(d, start.data());
    const int pid = scene.NewProblem();
    ids.push_back(pid);
    problems.push_back(pid);
    for (int link : {3, 5}) {
      const M4 &X = fk0[link];
      spheres.insert(spheres.end(), {float(X[3]) + 0.05f * u(rng), float(X[7]) + 0.05f * u(rng),
                                     float(X[11]) + 0.05f * u(rng), 0.08f});
      sphere_links.push_back(link);
      sphere_problems.push_back(pid);
    }
  }
  auto *d_targets = scene.Make<dvector<float>>(targets);
  auto *d_q0 = scene.Make<dvector<float>>(q0);
  auto *d_links = scene.Make<dvector<int>>(std::vector<int>(B, ee));
  auto *d_spheres = scene.Make<dvector<float>>(spheres);
  auto *d_sphere_links = scene.Make<dvector<int>>(sphere_links);
  auto *d_nominal = scene.Make<dvector<float>>(std::vector<float>(size_t(B) * C, 0.f));
  auto *d_weights = scene.Make<dvector<float>>(std::vector<float>(size_t(B) * T, 1e-2f));
  auto *pose = scene.Make<LinkPoseFactorBatch>(*topo, d_links->data(), nullptr, d_targets->data(),
                                               nullptr, B);
  pose->SetNumActiveFactors(B);
  auto *posture = scene.Make<PostureFactorBatch>(*topo, d_nominal->data(), d_weights->data(), B);
  posture->SetNumActiveFactors(B);
  auto *clearance = scene.Make<SE3SphereClearanceFactorBatch>(d_spheres->data(), 0.02f, 2 * B);
  auto *view = scene.Make<LinkFrameFactorBatch>(
      *topo, clearance, std::vector<LinkFrameSlot>{{0, FrameView::kPose}}, d_sphere_links->data());
  view->SetNumActiveFactors(2 * B);
  auto *keep_out = scene.Make<ConstraintFactorBatch>(view, ConstraintKind::kInequality);

  scene.AddStates(states, ids, std::vector<int>(B, 0));
  std::vector<float *> ptrs(B), sphere_ptrs;
  for (int s = 0; s < B; ++s) {
    ptrs[s] = states->StateDevicePtr(s);
    sphere_ptrs.push_back(ptrs[s]);
    sphere_ptrs.push_back(ptrs[s]);
  }
  scene.AddFactors(pose, ptrs, problems);
  scene.AddFactors(posture, ptrs, problems);
  scene.AddFactors(keep_out, sphere_ptrs, sphere_problems);
  scene.OnReset([=](cudaStream_t stream) { states->SetJointQ(d_q0->data(), B, stream); });
}

/**
 * B differential-drive trajectories of N steps (dt 0.1 s): poses (the first
 * constant at the origin) and wheel speeds; dynamics as equality constraints;
 * wheel speeds within ±12 rad/s (state bounds); wheel accelerations within
 * ±3 rad/s per step (linear inequalities); tracking of a straight line along x
 * at 1 m/s and small effort; disk obstacles (radius 0.15) near the line every
 * `spacing` steps, each a clearance inequality for the poses within ±window
 * steps of it.
 */
void AddCars(Scene &scene, int B, int N, int spacing, int window, unsigned seed,
             float loop_radius = 0.f, bool start_on_path = false) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  const float dt = 0.1f;
  std::vector<float> poses, targets, obstacles;
  std::vector<int> pose_const, pose_ids, pose_stages, control_ids, control_stages;
  std::vector<int> step_problem, rate_problem;
  std::vector<std::pair<int, int>> clear_pairs;  // (pose index, obstacle index)
  std::vector<int> clear_problem;
  for (int b = 0; b < B; ++b) {
    const int pid = scene.NewProblem();
    const float heading = 0.15f * u(rng);
    // Pose of the reference path after k steps of 0.1 m: a line, or loops of loop_radius
    // (keeps long paths within float32 resolution).
    auto along = [&](int k) {
      const float s = 0.1f * k;
      if (loop_radius <= 0.f) {
        return std::array<float, 3>{s * std::cos(heading), s * std::sin(heading), heading};
      }
      const float a = s / loop_radius;
      return std::array<float, 3>{loop_radius * std::sin(a), loop_radius * (1.f - std::cos(a)), a};
    };
    // SQP_BENCH_CAR=origin_start: every pose starts at the origin (a hard start).
    const auto car_flags = EnvList("SQP_BENCH_CAR", "");
    const bool on_path = start_on_path && std::find(car_flags.begin(), car_flags.end(),
                                                    "origin_start") == car_flags.end();
    for (int k = 0; k <= N; ++k) {
      if (on_path) {
        const auto [x, y, theta] = along(k);
        const float c = std::cos(theta), s = std::sin(theta);
        poses.insert(poses.end(), {c, -s, x, s, c, y, 0, 0, 1});
      } else {
        poses.insert(poses.end(), {1, 0, 0, 0, 1, 0, 0, 0, 1});
      }
      pose_ids.push_back(pid);
      pose_stages.push_back(k);
    }
    pose_const.push_back(b * (N + 1));
    for (int k = 0; k < N; ++k) {
      const auto [x, y, theta] = along(k + 1);
      const float c = std::cos(theta), s = std::sin(theta);
      targets.insert(targets.end(), {c, -s, x, s, c, y, 0, 0, 1});
      control_ids.push_back(pid);
      control_stages.push_back(k);
      step_problem.push_back(pid);
    }
    for (int k = 0; k + 1 < N; ++k) {
      rate_problem.push_back(pid);
    }
    for (int k = spacing; k <= N - 2; k += spacing) {
      const int o = static_cast<int>(obstacles.size() / 3);
      const auto [x, y, theta] = along(k);
      obstacles.insert(obstacles.end(), {x + 0.03f * u(rng), y + 0.06f * u(rng), 0.15f});
      for (int j = std::max(1, k - window); j <= std::min(N, k + window); ++j) {
        clear_pairs.push_back({b * (N + 1) + j, o});
        clear_problem.push_back(pid);
      }
    }
  }
  const int steps = B * N, rates = B * (N - 1), clears = static_cast<int>(clear_pairs.size());
  auto *d_poses = scene.Make<dvector<float>>(poses);
  auto *d_init_poses = scene.Make<dvector<float>>(poses);
  auto *d_targets = scene.Make<dvector<float>>(targets);
  auto *d_controls = scene.Make<dvector<float>>(std::vector<float>(2 * steps, 0.f));
  auto *d_zeros = scene.Make<dvector<float>>(std::vector<float>(2 * steps, 0.f));
  auto *d_rates = scene.Make<dvector<float>>(std::vector<float>(2 * std::max(rates, 1), 3.f));
  auto *d_dts = scene.Make<dvector<float>>(std::vector<float>(steps, dt));
  auto *d_lower = scene.Make<dvector<float>>(std::vector<float>(2 * steps, -12.f));
  auto *d_upper = scene.Make<dvector<float>>(std::vector<float>(2 * steps, 12.f));
  auto *d_const = scene.Make<dvector<int>>(pose_const);
  std::vector<float> clear_obstacles;
  for (const auto &[pose_index, o] : clear_pairs) {
    clear_obstacles.insert(clear_obstacles.end(), obstacles.begin() + 3 * o,
                           obstacles.begin() + 3 * o + 3);
  }
  auto *d_obstacles = scene.Make<dvector<float>>(
      clear_obstacles.empty() ? std::vector<float>(3, 0.f) : clear_obstacles);

  auto *pose_states =
      scene.Make<SE2StateBatch>(d_poses->data(), B * (N + 1), d_const->data(), size_t(B));
  pose_states->SetNumActiveStates(B * (N + 1), B);
  auto *control_states = scene.Make<VectorStateBatch<2>>(d_controls->data(), steps);
  control_states->SetNumActiveStates(steps);
  control_states->SetBounds(d_lower->data(), d_upper->data());
  auto *dynamics = scene.Make<SE2DifferentialDriveFactorBatch>(d_dts->data(), 0.125f, 0.5f, steps);
  dynamics->SetNumActiveFactors(steps);
  auto *hard_dynamics = scene.Make<ConstraintFactorBatch>(dynamics, ConstraintKind::kEquality);
  auto *track = scene.Make<SE2PriorFactorBatch>(
      reinterpret_cast<const SE2Transform *>(d_targets->data()), steps);
  track->SetNumActiveFactors(steps);
  auto *effort = scene.Make<WeightedFactorBatch<PriorVectorFactorBatch<2>>>(
      0.05f, reinterpret_cast<const Vector<2> *>(d_zeros->data()), static_cast<size_t>(steps));
  effort->SetNumActiveFactors(steps);
  // u_{k+1} - u_k - 3 <= 0 and u_k - u_{k+1} - 3 <= 0.
  auto *rise = scene.Make<VectorBetweenFactorBatch<2>>(
      reinterpret_cast<const Vector<2> *>(d_rates->data()), std::max(rates, 1));
  auto *fall = scene.Make<VectorBetweenFactorBatch<2>>(
      reinterpret_cast<const Vector<2> *>(d_rates->data()), std::max(rates, 1));
  rise->SetNumActiveFactors(rates);
  fall->SetNumActiveFactors(rates);
  auto *rise_limit = scene.Make<ConstraintFactorBatch>(rise, ConstraintKind::kInequality);
  auto *fall_limit = scene.Make<ConstraintFactorBatch>(fall, ConstraintKind::kInequality);
  auto *clearance =
      scene.Make<SE2DiskClearanceFactorBatch>(d_obstacles->data(), 0.05f, std::max(clears, 1));
  clearance->SetNumActiveFactors(clears);
  auto *keep_out = scene.Make<ConstraintFactorBatch>(clearance, ConstraintKind::kInequality);

  scene.AddStates(pose_states, pose_ids, pose_stages);
  scene.AddStates(control_states, control_ids, control_stages);
  std::vector<float *> dyn, trk, eff, up, down, clr;
  for (int b = 0; b < B; ++b) {
    for (int k = 0; k < N; ++k) {
      dyn.push_back(pose_states->StateDevicePtr(b * (N + 1) + k));
      dyn.push_back(control_states->StateDevicePtr(b * N + k));
      dyn.push_back(pose_states->StateDevicePtr(b * (N + 1) + k + 1));
      trk.push_back(pose_states->StateDevicePtr(b * (N + 1) + k + 1));
      eff.push_back(control_states->StateDevicePtr(b * N + k));
    }
    for (int k = 0; k + 1 < N; ++k) {
      up.push_back(control_states->StateDevicePtr(b * N + k + 1));
      up.push_back(control_states->StateDevicePtr(b * N + k));
      down.push_back(control_states->StateDevicePtr(b * N + k));
      down.push_back(control_states->StateDevicePtr(b * N + k + 1));
    }
  }
  for (const auto &[pose_index, o] : clear_pairs) {
    clr.push_back(pose_states->StateDevicePtr(pose_index));
  }
  scene.AddFactors(hard_dynamics, dyn, step_problem);
  scene.AddFactors(track, trk, step_problem);
  scene.AddFactors(effort, eff, step_problem);
  // SQP_BENCH_CAR: "no_rates", "no_obstacles", "no_bounds" (experiments).
  const auto flags = EnvList("SQP_BENCH_CAR", "");
  auto has = [&](const char *f) { return std::find(flags.begin(), flags.end(), f) != flags.end(); };
  if (has("no_bounds")) {
    control_states->SetBounds(nullptr, nullptr);
  }
  if (rates > 0 && !has("no_rates")) {
    scene.AddFactors(rise_limit, up, rate_problem);
    scene.AddFactors(fall_limit, down, rate_problem);
  }
  if (clears > 0 && !has("no_obstacles")) {
    scene.AddFactors(keep_out, clr, clear_problem);
  }
  const size_t pose_floats = poses.size(), control_floats = 2 * size_t(steps);
  scene.OnReset([=](cudaStream_t stream) {
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(d_poses->data(), d_init_poses->data(),
                                        pose_floats * sizeof(float), cudaMemcpyDeviceToDevice,
                                        stream));
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(d_controls->data(), d_zeros->data(),
                                        control_floats * sizeof(float), cudaMemcpyDeviceToDevice,
                                        stream));
  });
}

// HS6 / HS2 rows of x = (x1, x2): kind 0: 10 (x2 - x1²); kind 1: 1 - x1; kind 2: both.
__global__ void HsRowsKernel(int kind, float const *const *ptrs, float *res, float *jac, int n) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) {
    return;
  }
  const float *x = ptrs[t];
  const int rows = kind == 2 ? 2 : 1;
  int r = t * rows;
  if (kind != 1) {
    res[r] = 10.f * (x[1] - x[0] * x[0]);
    if (jac != nullptr) {
      jac[2 * r] = -20.f * x[0];
      jac[2 * r + 1] = 10.f;
    }
    ++r;
  }
  if (kind != 0) {
    res[r] = 1.f - x[0];
    if (jac != nullptr) {
      jac[2 * r] = -1.f;
      jac[2 * r + 1] = 0.f;
    }
  }
}

class HsRows : public FactorBatch {
 public:
  HsRows(int kind, size_t capacity) : FactorBatch(capacity), kind_(kind) {}
  size_t ResidualsSize() const override { return kind_ == 2 ? 2 : 1; }
  std::vector<size_t> StateSizes() const override { return {2}; }
  bool Evaluate(float *residuals, float *jacobians, float const *const *state_pointers,
                cudaStream_t stream, const int *, size_t num_factor_ids) const override {
    const int n = static_cast<int>(num_factor_ids == 0 ? NumActiveFactors() : num_factor_ids);
    if (n > 0) {
      HsRowsKernel<<<(n + 127) / 128, 128, 0, stream>>>(kind_, state_pointers, residuals, jacobians,
                                                        n);
    }
    return cudaGetLastError() == cudaSuccess;
  }

 private:
  int kind_;
};

/**
 * B instances, half HS6 (min (1 - x1)² s.t. 10 (x2 - x1²) = 0) and half HS2
 * (Rosenbrock s.t. x2 >= 1.5, as a state bound), from random starts.
 */
void AddHs(Scene &scene, int B, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  const int h6 = B / 2, h2 = B - h6;
  std::vector<float> x6, x2, lo, hi;
  std::vector<int> ids6, ids2;
  for (int i = 0; i < h6; ++i) {
    x6.insert(x6.end(), {-1.2f + 0.5f * u(rng), 1.f + 0.5f * u(rng)});
    ids6.push_back(scene.NewProblem());
  }
  for (int i = 0; i < h2; ++i) {
    x2.insert(x2.end(), {1.5f + 0.5f * u(rng), 1.f + 0.4f * u(rng)});
    lo.insert(lo.end(), {-kInf, 1.5f});
    hi.insert(hi.end(), {kInf, kInf});
    ids2.push_back(scene.NewProblem());
  }
  auto *d_x6 = scene.Make<dvector<float>>(x6), *d_i6 = scene.Make<dvector<float>>(x6);
  auto *d_x2 = scene.Make<dvector<float>>(x2), *d_i2 = scene.Make<dvector<float>>(x2);
  auto *d_lo = scene.Make<dvector<float>>(lo), *d_hi = scene.Make<dvector<float>>(hi);
  auto *s6 = scene.Make<VectorStateBatch<2>>(d_x6->data(), h6);
  s6->SetNumActiveStates(h6);
  auto *s2 = scene.Make<VectorStateBatch<2>>(d_x2->data(), h2);
  s2->SetNumActiveStates(h2);
  s2->SetBounds(d_lo->data(), d_hi->data());
  auto *objective6 = scene.Make<HsRows>(1, h6);
  auto *curve = scene.Make<HsRows>(0, h6);
  auto *objective2 = scene.Make<HsRows>(2, h2);
  objective6->SetNumActiveFactors(h6);
  curve->SetNumActiveFactors(h6);
  objective2->SetNumActiveFactors(h2);
  auto *on_curve = scene.Make<ConstraintFactorBatch>(curve, ConstraintKind::kEquality);
  scene.AddStates(s6, ids6, std::vector<int>(h6, 0));
  scene.AddStates(s2, ids2, std::vector<int>(h2, 0));
  std::vector<float *> p6, p2;
  for (int i = 0; i < h6; ++i) {
    p6.push_back(s6->StateDevicePtr(i));
  }
  for (int i = 0; i < h2; ++i) {
    p2.push_back(s2->StateDevicePtr(i));
  }
  scene.AddFactors(objective6, p6, ids6);
  scene.AddFactors(on_curve, p6, ids6);
  scene.AddFactors(objective2, p2, ids2);
  scene.OnReset([=](cudaStream_t stream) {
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(d_x6->data(), d_i6->data(), d_x6->size() * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
    THROW_ON_CUDA_ERROR(cudaMemcpyAsync(d_x2->data(), d_i2->data(), d_x2->size() * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream));
  });
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

struct Outcome {
  double setup_ms = 0, median_ms = 0;
  size_t iterations = 0;
  std::vector<double> objective, violation;
};

/** A minimizer call returning its iteration count. */
using Solve = std::function<size_t(cudaStream_t)>;

Outcome Run(Scene &scene, const Solve &solve, int reps) {
  CudaStream stream;
  Outcome out;
  scene.Reset(stream.GetStream());
  auto t0 = std::chrono::steady_clock::now();
  solve(stream.GetStream());
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
  const double first =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::vector<double> ms;
  for (int r = 0; r < reps; ++r) {
    scene.Reset(stream.GetStream());
    t0 = std::chrono::steady_clock::now();
    out.iterations = solve(stream.GetStream());
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
    ms.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  out.median_ms = ms[ms.size() / 2];
  out.setup_ms = std::max(0.0, first - out.median_ms);
  scene.Evaluate(stream.GetStream(), out.objective, out.violation);
  return out;
}

void Report(const std::string &name, const std::string &method, SparseLinearSolverType solver,
            const Outcome &o) {
  size_t feasible = 0;
  double worst = 0, total = 0;
  for (size_t p = 0; p < o.violation.size(); ++p) {
    feasible += o.violation[p] <= kFeasibleTolerance ? 1 : 0;
    worst = std::isfinite(o.violation[p]) ? std::max(worst, o.violation[p]) : INFINITY;
    total += o.objective[p];
  }
  std::printf(
      "BENCH %-14s %-7s %-8s setup_ms=%9.2f median_ms=%9.3f iterations=%4zu feasible=%6.2f%% "
      "max_violation=%9.2e objective=%.6g\n",
      name.c_str(), method.c_str(), SolverName(solver), o.setup_ms, o.median_ms, o.iterations,
      100.0 * feasible / o.violation.size(), worst, total);
  std::fflush(stdout);
}

/** Relative objective difference of `a` against `b` over the instances feasible in both. */
void Compare(const std::string &name, const std::string &a_name, const Outcome &a,
             const std::string &b_name, const Outcome &b) {
  std::vector<double> rel;
  double worst = -INFINITY;
  size_t worst_p = 0;
  for (size_t p = 0; p < a.objective.size(); ++p) {
    // Feasible in both, with finite objectives (std::sort needs an ordering).
    if (a.violation[p] <= kFeasibleTolerance && b.violation[p] <= kFeasibleTolerance &&
        std::isfinite(a.objective[p]) && std::isfinite(b.objective[p])) {
      rel.push_back((a.objective[p] - b.objective[p]) / std::max(std::fabs(b.objective[p]), 1e-6));
      if (rel.back() > worst) {
        worst = rel.back();
        worst_p = p;
      }
    }
  }
  if (rel.empty()) {
    return;
  }
  std::sort(rel.begin(), rel.end());
  std::printf(
      "COMPARE %-14s %-7s vs %-7s n=%zu median=%+.2e p10=%+.2e p90=%+.2e max=%+.2e (subproblem "
      "%zu: %.6g vs %.6g)\n",
      name.c_str(), a_name.c_str(), b_name.c_str(), rel.size(), rel[rel.size() / 2],
      rel[rel.size() / 10], rel[rel.size() * 9 / 10], worst, worst_p, a.objective[worst_p],
      b.objective[worst_p]);
  std::fflush(stdout);
}

SequentialQuadraticMinimizerOptions SqpOptions(SparseLinearSolverType solver, bool real_time) {
  SequentialQuadraticMinimizerOptions o;
  o.base_options.sparse_linear_solver_type = solver;
  o.base_options.reuse_structure = true;
  if (real_time) {
    o.base_options.real_time = true;
    o.base_options.max_num_iterations = 5;
    o.base_options.max_line_search_steps = 2;
    o.qp_iterations = 10;
  }
  // SQP_BENCH_SQP="name=value,...": overrides for experiments.
  for (const std::string &kv : EnvList("SQP_BENCH_SQP", "")) {
    const size_t eq = kv.find('=');
    const std::string k = kv.substr(0, eq);
    const double v = std::atof(kv.substr(eq + 1).c_str());
    if (k == "iterations") {
      o.base_options.max_num_iterations = static_cast<size_t>(v);
    } else if (k == "line_search") {
      o.base_options.max_line_search_steps = static_cast<size_t>(v);
    } else if (k == "state_tolerance") {
      o.base_options.state_tolerance = static_cast<float>(v);
    } else if (k == "rejected") {
      o.base_options.max_consecutive_rejected_steps = static_cast<size_t>(v);
    } else if (k == "qp_iterations") {
      o.qp_iterations = static_cast<size_t>(v);
    } else if (k == "qp_tolerance") {
      o.qp_tolerance = static_cast<float>(v);
    } else if (k == "initial_elastic_penalty") {
      o.initial_elastic_penalty = static_cast<float>(v);
    } else if (k == "max_elastic_penalty") {
      o.max_elastic_penalty = static_cast<float>(v);
    } else if (k == "relative_reduction_tolerance") {
      o.relative_reduction_tolerance = static_cast<float>(v);
    } else if (k == "initial_lambda") {
      o.initial_lambda = static_cast<float>(v);
    } else {
      ADD_FAILURE() << "unknown SQP_BENCH_SQP key " << k;
    }
  }
  return o;
}

AugmentedLagrangianMinimizerOptions AlOptions(SparseLinearSolverType solver, bool real_time) {
  AugmentedLagrangianMinimizerOptions o;
  o.base_options.sparse_linear_solver_type = solver;
  o.base_options.reuse_structure = true;
  if (real_time) {
    o.base_options.real_time = true;
    o.base_options.max_num_iterations = 10;
    o.base_options.max_line_search_steps = 2;
    o.max_outer_iterations = 5;
    o.inner_iterations = 2;
  }
  return o;
}

/** Builds the case with `build`, runs every method in SQP_BENCH_METHODS with `solver`. */
void Bench(const std::string &name, SparseLinearSolverType solver, bool stages,
           const std::function<void(Scene &)> &build, int reps) {
  if (!CaseEnabled(name)) {
    return;
  }
  if (std::getenv("SQP_BENCH_LOG") != nullptr) {
    SetLoggerOptions(Verbosity::Message);
  }
  std::map<std::string, Outcome> outcomes;
  for (const std::string &method : EnvList("SQP_BENCH_METHODS", "sqp,al")) {
    Scene scene;
    build(scene);
    scene.Finish(stages);
    const bool real_time = method.size() > 3 && method.substr(method.size() - 3) == "_rt";
    Outcome o;
    if (method == "al>sqp" || method == "sqp>al" || method == "sqp>al+") {
      // Chained: the first method's solution is the second's start (is it a KKT point of both?).
      // "sqp>al+" starts the AL at a large penalty, so that it cannot cross an obstacle.
      SequentialQuadraticMinimizer sqp(SqpOptions(solver, false));
      AugmentedLagrangianMinimizerOptions al_options = AlOptions(solver, false);
      if (method == "sqp>al+") {
        al_options.initial_penalty = 1e4f;
      }
      AugmentedLagrangianMinimizer al(al_options);
      const bool al_first = method == "al>sqp";
      o = Run(
          scene,
          [&](cudaStream_t s) {
            if (al_first) {
              al.Minimize(s, scene.problem);
              return sqp.Minimize(s, scene.problem).num_iterations;
            }
            sqp.Minimize(s, scene.problem);
            return al.Minimize(s, scene.problem).num_inner_iterations;
          },
          reps);
    } else if (method.rfind("sqp", 0) == 0) {
      SequentialQuadraticMinimizer sqp(SqpOptions(solver, real_time));
      o = Run(
          scene, [&](cudaStream_t s) { return sqp.Minimize(s, scene.problem).num_iterations; },
          reps);
    } else {
      AugmentedLagrangianMinimizer al(AlOptions(solver, real_time));
      o = Run(
          scene, [&](cudaStream_t s) { return al.Minimize(s, scene.problem).num_inner_iterations; },
          reps);
    }
    Report(name, method, solver, o);
    outcomes[method] = std::move(o);
  }
  if (outcomes.count("sqp") && outcomes.count("al")) {
    Compare(name, "sqp", outcomes["sqp"], "al", outcomes["al"]);
  }
  for (const char *chained : {"al>sqp", "sqp>al", "sqp>al+"}) {
    if (outcomes.count(chained) && outcomes.count("al")) {
      Compare(name, chained, outcomes[chained], "al", outcomes["al"]);
    }
  }
  if (outcomes.count("sqp_rt") && outcomes.count("sqp")) {
    Compare(name, "sqp_rt", outcomes["sqp_rt"], "sqp", outcomes["sqp"]);
  }
}

using S = SparseLinearSolverType;

TEST(SqpBenchmark, DISABLED_InverseKinematics) {
  for (int B : {1, 64, 1024, 16384}) {
    Bench(
        "ik_" + std::to_string(B), S::BlockSparseCholesky, false,
        [&](Scene &s) { AddIk(s, B, 11); }, Reps(B >= 16384 ? 5 : 11));
  }
}

TEST(SqpBenchmark, DISABLED_CarTrajectories) {
  const std::vector<std::pair<int, int>> sizes = {{1, 20}, {64, 20}, {1024, 20}, {256, 50}};
  for (const auto &[B, N] : sizes) {
    const std::string name = "car_" + std::to_string(B) + "x" + std::to_string(N);
    for (S solver : {S::BlockSparseCholesky, S::BlockTridiagonal}) {
      Bench(
          name, solver, solver == S::BlockTridiagonal,
          [&](Scene &s) { AddCars(s, B, N, N / 3, 3, 21); }, Reps(7));
    }
  }
}

TEST(SqpBenchmark, DISABLED_LongTrajectory) {
  for (int N : {1000, 10000, 100000}) {
    for (S solver : {S::BlockSparseCholesky, S::cuDSS}) {
      if (solver == S::cuDSS && !test_utils::kCuDSSEnabled) {
        continue;  // a build without cuDSS
      }
      Bench(
          "long_" + std::to_string(N), solver, false,
          [&](Scene &s) { AddCars(s, 1, N, 25, 4, 31, 15.f, true); }, Reps(N >= 100000 ? 2 : 3));
    }
  }
}

TEST(SqpBenchmark, DISABLED_MixedBatch) {
  for (int B : {256, 2048}) {
    Bench(
        "mixed_" + std::to_string(B), S::BlockSparseCholesky, false,
        [&](Scene &s) {
          AddIk(s, B / 2, 41);
          AddCars(s, B / 4, 20, 7, 3, 42);
          AddCars(s, B / 4, 40, 13, 3, 43);
        },
        Reps(7));
  }
}

TEST(SqpBenchmark, DISABLED_HockSchittkowski) {
  for (int B : {2, 1024}) {
    Bench(
        "hs_" + std::to_string(B), S::BlockSparseCholesky, false,
        [&](Scene &s) { AddHs(s, B, 51); }, Reps(11));
  }
}

}  // namespace
}  // namespace cunls
