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

// Factor evaluation throughput, group c (see factor_benchmark_test.cpp for the format): the IMU
// factor, the kinematic factors on articulated robots, and the wrappers and constraint rows
// (weighted, constraint, bound, half-space). Uses only the public factor API, so the same file
// benchmarks any two cuNLS versions against each other.
// Run: nls_tests --gtest_also_run_disabled_tests --gtest_filter='FactorBenchmarkC.*'
//   BENCH factor_eval <factor> min_us=... median_us=... items=...

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/helper.h"
#include "cunls/common/types.h"
#include "cunls/factor/bound_factor_batch.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/factor/halfspace_factor_batch.h"
#include "cunls/factor/imu_factor_batch.h"
#include "cunls/factor/kinematics/link_frame_factor_batch.h"
#include "cunls/factor/kinematics/link_target_factor_batch.h"
#include "cunls/factor/kinematics/mimic_joint_factor_batch.h"
#include "cunls/factor/kinematics/posture_factor_batch.h"
#include "cunls/factor/prior/prior_vector_factor_batch.h"
#include "cunls/factor/prior/se3_prior_factor_batch.h"
#include "cunls/factor/weighted_factor_batch.h"
#include "cunls/state/articulation_state_batch.h"
#include "cunls/state/articulation_topology.h"
#include "factor_bandwidth.h"

namespace cunls {
namespace {

constexpr int kItems = 1 << 18;

std::mt19937 &Rng() {
  static std::mt19937 rng(13);
  return rng;
}

float Uniform(float a) { return std::uniform_real_distribution<float>(-a, a)(Rng()); }

std::vector<float> Randoms(size_t count, float a) {
  std::vector<float> v(count);
  for (float &x : v) {
    x = Uniform(a);
  }
  return v;
}

/** Row-major R = Exp([w]x) (Rodrigues) for a random w of angle up to 1 rad. */
std::vector<float> Rotation3() {
  float w[3] = {Uniform(0.6f), Uniform(0.6f), Uniform(0.6f)};
  const float t = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
  const float k[3] = {w[0] / t, w[1] / t, w[2] / t};
  const float c = std::cos(t), s = std::sin(t), v = 1 - c;
  return {c + k[0] * k[0] * v,        k[0] * k[1] * v - k[2] * s, k[0] * k[2] * v + k[1] * s,
          k[1] * k[0] * v + k[2] * s, c + k[1] * k[1] * v,        k[1] * k[2] * v - k[0] * s,
          k[2] * k[0] * v - k[1] * s, k[2] * k[1] * v + k[0] * s, c + k[2] * k[2] * v};
}

/** A random rigid transform, row-major 4 x 4. */
std::vector<float> Spatial() {
  const std::vector<float> r = Rotation3();
  return {r[0], r[1], r[2], Uniform(2.f), r[3], r[4], r[5], Uniform(2.f),
          r[6], r[7], r[8], Uniform(2.f), 0,    0,    0,    1};
}

/** A random unit quaternion (x, y, z, w) near the identity. */
std::array<float, 4> Quaternion() {
  std::array<float, 4> q = {Uniform(0.5f), Uniform(0.5f), Uniform(0.5f), 1.f};
  const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  for (float &x : q) {
    x /= n;
  }
  return q;
}

/** Item t's pointers into `pool`: element (t * per_item + b) for slot b, `ambient` floats each. */
std::vector<const float *> PoolPointers(const dvector<float> &pool, int ambient, int per_item,
                                        int items) {
  std::vector<const float *> host(static_cast<size_t>(items) * per_item);
  for (size_t i = 0; i < host.size(); ++i) {
    host[i] = pool.data() + i * ambient;
  }
  return host;
}

/** Times Evaluate (residuals and Jacobians) of `items` items and prints a BENCH line. */
void Bench(const std::string &name, const FactorBatch &batch, const dvector<const float *> &ptrs,
           int items = kItems) {
  CudaStream stream;
  size_t cols = 0;
  for (size_t s : batch.StateSizes()) {
    cols += s;
  }
  const size_t m = batch.ResidualsSize();
  dvector<float> residuals(static_cast<size_t>(items) * m), jacobians(items * m * cols);
  cudaEvent_t start, stop;
  THROW_ON_CUDA_ERROR(cudaEventCreate(&start));
  THROW_ON_CUDA_ERROR(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int rep = 0; rep < 33; ++rep) {
    THROW_ON_CUDA_ERROR(cudaEventRecord(start, stream.GetStream()));
    ASSERT_TRUE(
        batch.Evaluate(residuals.data(), jacobians.data(), ptrs.data(), stream.GetStream()));
    THROW_ON_CUDA_ERROR(cudaEventRecord(stop, stream.GetStream()));
    THROW_ON_CUDA_ERROR(cudaEventSynchronize(stop));
    float ms = 0.f;
    THROW_ON_CUDA_ERROR(cudaEventElapsedTime(&ms, start, stop));
    if (rep >= 3) {
      times.push_back(1e3f * ms);
    }
  }
  std::sort(times.begin(), times.end());
  std::printf("BENCH factor_eval %-28s min_us=%9.1f median_us=%9.1f items=%d%s\n", name.c_str(),
              times.front(), times[times.size() / 2], items,
              bench::OutputBandwidth(items, m, cols, times[times.size() / 2]).c_str());
  THROW_ON_CUDA_ERROR(cudaEventDestroy(start));
  THROW_ON_CUDA_ERROR(cudaEventDestroy(stop));
}

// ---------------------------------------------------------------------------
// IMU
// ---------------------------------------------------------------------------

/**
 * `items` IMU factors of `samples` samples each (200 Hz, rotating and accelerating), at generic
 * keyframe states: poses T_a, T_b, velocities, biases.
 */
void BenchImu(const std::string &name, int items, int samples) {
  std::vector<float> host_samples;
  std::vector<int> offsets = {0};
  for (int f = 0; f < items; ++f) {
    for (int k = 0; k < samples; ++k) {
      const float s[7] = {Uniform(1.f), Uniform(1.f),        Uniform(1.f), Uniform(2.f),
                          Uniform(2.f), 9.8f + Uniform(1.f), 0.005f};
      host_samples.insert(host_samples.end(), s, s + 7);
    }
    offsets.push_back(offsets.back() + samples);
  }
  const dvector<float> d_samples(host_samples);
  const dvector<int> d_offsets(offsets);
  ImuParameters parameters;
  parameters.body_from_imu = {1.f, 0.f, 0.f, 0.05f, 0.f, 1.f, 0.f, -0.02f,
                              0.f, 0.f, 1.f, 0.01f, 0.f, 0.f, 0.f, 1.f};
  ImuFactorBatch batch(d_samples.data(), d_offsets.data(), host_samples.size() / 7, parameters,
                       items);
  batch.SetNumActiveFactors(items);

  // Per item: T_a, v_a, b_a, T_b, v_b, b_b, from three pools (2 per item each).
  std::vector<float> poses;
  for (int i = 0; i < 2 * items; ++i) {
    const std::vector<float> p = Spatial();
    poses.insert(poses.end(), p.begin(), p.end());
  }
  const dvector<float> d_poses(poses), d_velocities(Randoms(2 * 3 * size_t(items), 3.f)),
      d_biases(Randoms(2 * 6 * size_t(items), 0.05f));
  std::vector<const float *> ptrs(6 * static_cast<size_t>(items));
  for (int t = 0; t < items; ++t) {
    for (int k = 0; k < 2; ++k) {
      ptrs[6 * t + 3 * k + 0] = d_poses.data() + (2 * t + k) * 16;
      ptrs[6 * t + 3 * k + 1] = d_velocities.data() + (2 * t + k) * 3;
      ptrs[6 * t + 3 * k + 2] = d_biases.data() + (2 * t + k) * 6;
    }
  }
  Bench(name, batch, dvector<const float *>(ptrs), items);
}

TEST(FactorBenchmarkC, DISABLED_Imu) {
  BenchImu("imu_65536x20", 1 << 16, 20);  // one lane per factor
  BenchImu("imu_512x200", 512, 200);      // lane groups per factor
}

// ---------------------------------------------------------------------------
// Kinematics
// ---------------------------------------------------------------------------

using JT = ArticulationJointType;

/** Appends a revolute joint (frames as position + quaternion xyzw) to `d`. */
void AddRevolute(ArticulationDescription &d, int parent, float z, std::array<float, 3> axis) {
  const int j = static_cast<int>(d.joint_type.size());
  if (d.joint_q_start.empty()) {
    d.joint_q_start = d.joint_qd_start = {0};
  }
  d.joint_type.push_back(static_cast<int>(JT::kRevolute));
  d.joint_parent.push_back(parent);
  d.joint_child.push_back(j);
  const float X_p[7] = {0.f, 0.f, z, 0.f, 0.f, 0.f, 1.f}, X_c[7] = {0, 0, 0, 0, 0, 0, 1};
  d.joint_X_p.insert(d.joint_X_p.end(), X_p, X_p + 7);
  d.joint_X_c.insert(d.joint_X_c.end(), X_c, X_c + 7);
  d.joint_dof_dim.push_back(0);
  d.joint_dof_dim.push_back(0);
  d.joint_q_start.push_back(d.joint_q_start.back() + 1);
  d.joint_qd_start.push_back(d.joint_qd_start.back() + 1);
  d.joint_axis.insert(d.joint_axis.end(), axis.begin(), axis.end());
  d.limit_lower.push_back(-3.f);
  d.limit_upper.push_back(3.f);
}

/** An arm of `joints` revolute joints alternating about z and y, 0.3 m links. */
ArticulationDescription Arm(int joints) {
  ArticulationDescription d;
  for (int j = 0; j < joints; ++j) {
    const bool z = j % 2 == 0;
    AddRevolute(d, j - 1, j == 0 ? 0.1f : 0.3f, {0.f, z ? 0.f : 1.f, z ? 1.f : 0.f});
  }
  return d;
}

/** kItems instances of an arm at random joint angles, with their kinematic cache. */
struct ArmInstances {
  ArticulationDescription description;
  ArticulationTopology topology;
  ArticulationStateBatch states;
  dvector<const float *> pointers;

  explicit ArmInstances(int joints)
      : description(Arm(joints)), topology(description), states(topology, kItems, false) {
    states.SetNumActiveStates(kItems);
    const dvector<float> q(Randoms(static_cast<size_t>(kItems) * topology.CoordCount(), 1.5f));
    CudaStream stream;
    states.SetJointQ(q.data(), kItems, stream.GetStream());
    THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream.GetStream()));
    std::vector<const float *> host(kItems);
    for (int t = 0; t < kItems; ++t) {
      host[t] = states.StateDevicePtr(t);
    }
    pointers = dvector<const float *>(host);
  }

  int Links() const { return topology.LinkCount(); }
};

/** Link targets (position, orientation, pose) on every link in turn, with weights. */
void BenchLinkTargets(const std::string &suffix, ArmInstances &arm) {
  std::vector<int> links(kItems);
  std::vector<float> points, quats, poses;
  for (int t = 0; t < kItems; ++t) {
    links[t] = t % arm.Links();
    const std::array<float, 4> q = Quaternion(), r = Quaternion();
    const float p[3] = {Uniform(0.1f), Uniform(0.1f), Uniform(0.1f)};
    points.insert(points.end(), p, p + 3);
    quats.insert(quats.end(), q.begin(), q.end());
    poses.insert(poses.end(), p, p + 3);
    poses.insert(poses.end(), r.begin(), r.end());
  }
  const dvector<int> d_links(links);
  const dvector<float> d_points(points), d_quats(quats), d_poses(poses);
  const dvector<float> d_pos_targets(Randoms(3 * size_t(kItems), 1.f));
  const dvector<float> d_weights(Randoms(6 * size_t(kItems), 1.f));
  LinkPositionFactorBatch position(arm.topology, d_links.data(), d_points.data(),
                                   d_pos_targets.data(), d_weights.data(), kItems);
  position.SetNumActiveFactors(kItems);
  Bench("link_position" + suffix, position, arm.pointers);
  LinkOrientationFactorBatch orientation(arm.topology, d_links.data(), d_quats.data(),
                                         d_quats.data(), d_weights.data(), kItems);
  orientation.SetNumActiveFactors(kItems);
  Bench("link_orientation" + suffix, orientation, arm.pointers);
  LinkPoseFactorBatch pose(arm.topology, d_links.data(), d_poses.data(), d_poses.data(),
                           d_weights.data(), kItems);
  pose.SetNumActiveFactors(kItems);
  Bench("link_pose" + suffix, pose, arm.pointers);
}

/** Posture and mimic-joint factors. */
void BenchJointFactors(const std::string &suffix, ArmInstances &arm) {
  const int C = arm.topology.CoordCount(), T = arm.topology.DofCount();
  const dvector<float> targets(Randoms(static_cast<size_t>(kItems) * C, 1.f));
  const dvector<float> weights(Randoms(static_cast<size_t>(kItems) * T, 1.f));
  PostureFactorBatch posture(arm.topology, targets.data(), weights.data(), kItems);
  posture.SetNumActiveFactors(kItems);
  Bench("posture" + suffix, posture, arm.pointers);

  std::vector<int> mimic(kItems), reference(kItems);
  for (int t = 0; t < kItems; ++t) {
    mimic[t] = t % T;
    reference[t] = (t + 1) % T;
  }
  const dvector<int> d_mimic(mimic), d_reference(reference);
  const dvector<float> coefficients(Randoms(2 * size_t(kItems), 1.f));
  MimicJointFactorBatch factor(arm.topology, d_mimic.data(), d_reference.data(),
                               coefficients.data(), kItems);
  factor.SetNumActiveFactors(kItems);
  Bench("mimic_joint" + suffix, factor, arm.pointers);
}

/** An SE(3) prior fed with a link frame (one frame slot, kPose, with a frame offset). */
void BenchLinkFrame(const std::string &suffix, ArmInstances &arm) {
  std::vector<float> measurements, offsets;
  std::vector<int> links(kItems);
  for (int t = 0; t < kItems; ++t) {
    const std::vector<float> m = Spatial();
    measurements.insert(measurements.end(), m.begin(), m.end());
    const std::array<float, 4> q = Quaternion();
    const float p[3] = {Uniform(0.1f), Uniform(0.1f), Uniform(0.1f)};
    offsets.insert(offsets.end(), p, p + 3);
    offsets.insert(offsets.end(), q.begin(), q.end());
    links[t] = t % arm.Links();
  }
  const dvector<float> d_measurements(measurements), d_offsets(offsets);
  const dvector<int> d_links(links);
  SE3PriorFactorBatch prior(reinterpret_cast<const SE3Transform *>(d_measurements.data()), kItems);
  LinkFrameFactorBatch frame(arm.topology, &prior, {LinkFrameSlot{0, FrameView::kPose}},
                             d_links.data(), d_offsets.data());
  frame.SetNumActiveFactors(kItems);
  Bench("link_frame_se3_prior" + suffix, frame, arm.pointers);
}

TEST(FactorBenchmarkC, DISABLED_Kinematics) {
  {
    ArmInstances arm(7);  // 7 DOFs: 8 lanes per item
    BenchLinkTargets("_arm7", arm);
    BenchJointFactors("_arm7", arm);
    BenchLinkFrame("_arm7", arm);
  }
  {
    ArmInstances arm(24);  // 24 DOFs: 32 lanes per item
    BenchLinkTargets("_arm24", arm);
    BenchJointFactors("_arm24", arm);
    BenchLinkFrame("_arm24", arm);
  }
}

// ---------------------------------------------------------------------------
// Wrappers and constraint rows
// ---------------------------------------------------------------------------

TEST(FactorBenchmarkC, DISABLED_Wrappers) {
  const dvector<float> states(Randoms(6 * size_t(kItems), 1.f));
  const dvector<float> observations(Randoms(6 * size_t(kItems), 1.f));
  const dvector<const float *> ptrs(PoolPointers(states, 6, 1, kItems));
  const auto *obs = reinterpret_cast<const Vector<6> *>(observations.data());

  WeightedFactorBatch<PriorVectorFactorBatch<6>> uniform(2.5f, obs, kItems);
  uniform.SetNumActiveFactors(kItems);
  Bench("weighted_uniform_vector6", uniform, ptrs);
  std::vector<float> w(kItems);
  for (float &x : w) {
    x = 1.f + Uniform(0.5f);
  }
  const dvector<float> weights(w);
  WeightedFactorBatch<PriorVectorFactorBatch<6>> per_factor(weights.data(), kItems, obs, kItems);
  per_factor.SetNumActiveFactors(kItems);
  Bench("weighted_per_factor_vector6", per_factor, ptrs);

  PriorVectorFactorBatch<6> inner(obs, kItems);
  ConstraintFactorBatch equality(&inner, ConstraintKind::kEquality, 2.f);
  equality.SetNumActiveFactors(kItems);
  Bench("constraint_eq_vector6", equality, ptrs);
  ConstraintFactorBatch inequality(&inner, ConstraintKind::kInequality, 2.f);
  inequality.SetNumActiveFactors(kItems);
  Bench("constraint_ineq_vector6", inequality, ptrs);

  std::vector<float> lower(6 * size_t(kItems)), upper(6 * size_t(kItems));
  for (size_t i = 0; i < lower.size(); ++i) {
    lower[i] = -0.5f + Uniform(0.2f);
    upper[i] = 0.5f + Uniform(0.2f);
  }
  const dvector<float> d_lower(lower), d_upper(upper);
  BoundFactorBatch<6> bound(d_lower.data(), d_upper.data(), kItems);
  bound.SetNumActiveFactors(kItems);
  Bench("bound_vector6", bound, ptrs);

  const dvector<float> normals(Randoms(6 * size_t(kItems), 1.f)), offsets(Randoms(kItems, 1.f));
  HalfspaceFactorBatch<6> halfspace(normals.data(), offsets.data(), kItems);
  halfspace.SetNumActiveFactors(kItems);
  Bench("halfspace_vector6", halfspace, ptrs);
}

}  // namespace
}  // namespace cunls
