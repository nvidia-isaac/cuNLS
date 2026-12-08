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

// Factor evaluation throughput, group b: dynamics, clearance, joint-axis, registration and
// projection factors (see factor_benchmark_test.cpp for the format). Uses only the public factor
// API, so the same file benchmarks any two cuNLS versions against each other.
// Run: nls_tests --gtest_also_run_disabled_tests --gtest_filter='FactorBenchmarkB.*'

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/helper.h"
#include "cunls/common/types.h"
#include "cunls/factor/clearance/se2_disk_clearance_factor_batch.h"
#include "cunls/factor/clearance/se3_sphere_clearance_factor_batch.h"
#include "cunls/factor/dynamics/quadrotor_factor_batch.h"
#include "cunls/factor/dynamics/quadruped_factor_batch.h"
#include "cunls/factor/dynamics/se2_differential_drive_factor_batch.h"
#include "cunls/factor/dynamics/se2_kinematic_bicycle_factor_batch.h"
#include "cunls/factor/dynamics/se2_kinematics_factor_batch.h"
#include "cunls/factor/dynamics/se3_differential_drive_factor_batch.h"
#include "cunls/factor/dynamics/se3_kinematic_bicycle_factor_batch.h"
#include "cunls/factor/dynamics/se3_kinematics_factor_batch.h"
#include "cunls/factor/dynamics/so3_kinematics_factor_batch.h"
#include "cunls/factor/pnp_factor_batch.h"
#include "cunls/factor/point_to_plane_factor_batch.h"
#include "cunls/factor/point_to_point_factor_batch.h"
#include "cunls/factor/reprojection_factor_batch.h"
#include "cunls/factor/se3_joint_axis_factor_batch.h"
#include "cunls/factor/symmetric_point_to_plane_factor_batch.h"
#include "factor_bandwidth.h"

namespace cunls {
namespace {

constexpr int kItems = 1 << 18;

std::mt19937 &Rng() {
  static std::mt19937 rng(11);
  return rng;
}

float Uniform(float a) { return std::uniform_real_distribution<float>(-a, a)(Rng()); }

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

/** [s R t; 0 1] (3 x 3) for a random planar rotation and translation, scale s. */
std::vector<float> Planar(float scale) {
  const float a = Uniform(1.5f), c = std::cos(a), s = std::sin(a);
  return {scale * c, -scale * s, Uniform(2.f), scale * s, scale * c, Uniform(2.f), 0, 0, 1};
}

/** [s R t; 0 1] (4 x 4). */
std::vector<float> Spatial(float scale) {
  const std::vector<float> r = Rotation3();
  return {scale * r[0],
          scale * r[1],
          scale * r[2],
          Uniform(2.f),
          scale * r[3],
          scale * r[4],
          scale * r[5],
          Uniform(2.f),
          scale * r[6],
          scale * r[7],
          scale * r[8],
          Uniform(2.f),
          0,
          0,
          0,
          1};
}

/** Device copies of `count` elements made by `make`, one after another. */
dvector<float> Elements(int count, const std::function<std::vector<float>()> &make) {
  std::vector<float> host;
  for (int i = 0; i < count; ++i) {
    const std::vector<float> e = make();
    host.insert(host.end(), e.begin(), e.end());
  }
  return dvector<float>(host);
}

/** Times Evaluate (residuals and Jacobians) and prints a BENCH line. */
void Bench(const std::string &name, const FactorBatch &batch, const dvector<const float *> &ptrs) {
  CudaStream stream;
  size_t cols = 0;
  for (size_t s : batch.StateSizes()) {
    cols += s;
  }
  const size_t m = batch.ResidualsSize();
  dvector<float> residuals(static_cast<size_t>(kItems) * m), jacobians(kItems * m * cols);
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
              times.front(), times[times.size() / 2], kItems,
              bench::OutputBandwidth(kItems, m, cols, times[times.size() / 2]).c_str());
  THROW_ON_CUDA_ERROR(cudaEventDestroy(start));
  THROW_ON_CUDA_ERROR(cudaEventDestroy(stop));
}

/** A random vector of `dim` entries in [-a, a]. */
std::function<std::vector<float>()> Vec(int dim, float a = 1.f) {
  return [dim, a] {
    std::vector<float> v(dim);
    for (float &x : v) {
      x = Uniform(a);
    }
    return v;
  };
}

/** kItems generic elements of one state type and their ambient size. */
struct StateArray {
  dvector<float> values;
  int ambient;
};

StateArray Make(int ambient, const std::function<std::vector<float>()> &make) {
  return {Elements(kItems, make), ambient};
}

/** Item t's state b: arrays[b] element t (each item reads its own states). */
dvector<const float *> Pointers(const std::vector<const StateArray *> &arrays) {
  const size_t b = arrays.size();
  std::vector<const float *> host(static_cast<size_t>(kItems) * b);
  for (size_t t = 0; t < static_cast<size_t>(kItems); ++t) {
    for (size_t s = 0; s < b; ++s) {
      host[t * b + s] = arrays[s]->values.data() + t * arrays[s]->ambient;
    }
  }
  return dvector<const float *>(host);
}

StateArray SE2States() {
  return Make(9, [] { return Planar(1.f); });
}
StateArray SE3States() {
  return Make(16, [] { return Spatial(1.f); });
}

/** Positive time steps around 0.05 s. */
dvector<float> TimeSteps() {
  return Elements(kItems, [] { return std::vector<float>{0.05f + 0.01f * Uniform(1.f)}; });
}

TEST(FactorBenchmarkB, DISABLED_Dynamics) {
  const dvector<float> dt = TimeSteps();
  {
    const StateArray X = SE2States(), Y = SE2States(), xi = Make(3, Vec(3));
    SE2KinematicsFactorBatch batch(dt.data(), kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("se2_kinematics", batch, Pointers({&X, &xi, &Y}));
  }
  {
    const StateArray X = SE2States(), Y = SE2States(), u = Make(2, Vec(2, 5.f));
    SE2DifferentialDriveFactorBatch batch(dt.data(), 0.1f, 0.5f, kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("se2_differential_drive", batch, Pointers({&X, &u, &Y}));
  }
  {
    const StateArray X = SE2States(), Y = SE2States(), z = Make(2, Vec(2, 0.4f)),
                     u = Make(2, Vec(2)), zn = Make(2, Vec(2, 0.4f));
    SE2KinematicBicycleFactorBatch batch(dt.data(), 2.5f, kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("se2_kinematic_bicycle", batch, Pointers({&X, &z, &u, &Y, &zn}));
  }
  {
    const StateArray X = SE3States(), Y = SE3States(), xi = Make(6, Vec(6));
    SE3KinematicsFactorBatch batch(dt.data(), kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("se3_kinematics", batch, Pointers({&X, &xi, &Y}));
  }
  {
    const StateArray X = SE3States(), Y = SE3States(), u = Make(2, Vec(2, 5.f));
    SE3DifferentialDriveFactorBatch batch(dt.data(), 0.1f, 0.5f, kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("se3_differential_drive", batch, Pointers({&X, &u, &Y}));
  }
  {
    const StateArray X = SE3States(), Y = SE3States(), z = Make(2, Vec(2, 0.4f)),
                     u = Make(2, Vec(2)), zn = Make(2, Vec(2, 0.4f));
    SE3KinematicBicycleFactorBatch batch(dt.data(), 2.5f, kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("se3_kinematic_bicycle", batch, Pointers({&X, &z, &u, &Y, &zn}));
  }
  {
    const StateArray X = Make(9, Rotation3), Y = Make(9, Rotation3), w = Make(3, Vec(3));
    SO3KinematicsFactorBatch batch(dt.data(), kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("so3_kinematics", batch, Pointers({&X, &w, &Y}));
  }
  {
    const StateArray X = SE3States(), Y = SE3States(), v = Make(3, Vec(3)), w = Make(3, Vec(3)),
                     f = Make(4, Vec(4, 3.f)), vn = Make(3, Vec(3)), wn = Make(3, Vec(3));
    QuadrotorParameters parameters;
    parameters.linear_drag = 0.1f;
    QuadrotorFactorBatch batch(dt.data(), parameters, kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("quadrotor", batch, Pointers({&X, &v, &w, &f, &Y, &vn, &wn}));
  }
  {
    const StateArray X = SE3States(), Y = SE3States(), v = Make(3, Vec(3)), w = Make(3, Vec(3)),
                     F = Make(12, Vec(12, 30.f)), vn = Make(3, Vec(3)), wn = Make(3, Vec(3));
    const dvector<float> contacts = Elements(kItems, [] {
      std::vector<float> c(4);
      for (float &x : c) {
        x = Uniform(1.f) > 0.f ? 1.f : 0.f;
      }
      return c;
    });
    const dvector<float> feet = Elements(kItems, Vec(12));
    QuadrupedFactorBatch batch(dt.data(), contacts.data(), feet.data(), QuadrupedParameters{},
                               kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("quadruped", batch, Pointers({&X, &v, &w, &F, &Y, &vn, &wn}));
  }
}

TEST(FactorBenchmarkB, DISABLED_Clearance) {
  {
    const StateArray X = SE2States();
    const dvector<float> obstacles = Elements(kItems, [] {
      return std::vector<float>{Uniform(2.f), Uniform(2.f), 0.5f + 0.2f * Uniform(1.f)};
    });
    SE2DiskClearanceFactorBatch batch(obstacles.data(), 0.1f, kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("se2_disk_clearance", batch, Pointers({&X}));
  }
  {
    const StateArray X = SE3States();
    const dvector<float> obstacles = Elements(kItems, [] {
      return std::vector<float>{Uniform(2.f), Uniform(2.f), Uniform(2.f),
                                0.5f + 0.2f * Uniform(1.f)};
    });
    SE3SphereClearanceFactorBatch batch(obstacles.data(), 0.1f, kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("se3_sphere_clearance", batch, Pointers({&X}));
  }
}

TEST(FactorBenchmarkB, DISABLED_JointAxis) {
  const StateArray X0 = SE3States(), X1 = SE3States();
  const dvector<float> axes = Elements(kItems, Vec(3));
  SE3AxisAlignmentFactorBatch alignment(axes.data(), kItems);
  alignment.SetNumActiveFactors(kItems);
  Bench("se3_axis_alignment", alignment, Pointers({&X0, &X1}));
  SE3AxisOffsetFactorBatch offset(axes.data(), kItems);
  offset.SetNumActiveFactors(kItems);
  Bench("se3_axis_offset", offset, Pointers({&X0, &X1}));
}

TEST(FactorBenchmarkB, DISABLED_Registration) {
  const StateArray X = SE3States();
  const dvector<float> p = Elements(kItems, Vec(3, 3.f)), q = Elements(kItems, Vec(3, 3.f));
  const dvector<float> np = Elements(kItems, Vec(3)), nq = Elements(kItems, Vec(3));
  const auto *p3 = reinterpret_cast<const Vector<3> *>(p.data());
  const auto *q3 = reinterpret_cast<const Vector<3> *>(q.data());
  const auto *np3 = reinterpret_cast<const Vector<3> *>(np.data());
  const auto *nq3 = reinterpret_cast<const Vector<3> *>(nq.data());
  const dvector<const float *> ptrs = Pointers({&X});
  PointToPointFactorBatch point_to_point(p3, q3, kItems);
  point_to_point.SetNumActiveFactors(kItems);
  Bench("point_to_point", point_to_point, ptrs);
  PointToPlaneFactorBatch point_to_plane(p3, q3, nq3, kItems);
  point_to_plane.SetNumActiveFactors(kItems);
  Bench("point_to_plane", point_to_plane, ptrs);
  SymmetricPointToPlaneFactorBatch symmetric(p3, q3, np3, nq3, kItems);
  symmetric.SetNumActiveFactors(kItems);
  Bench("symmetric_point_to_plane", symmetric, ptrs);
}

/** [I + a (R - I), b u; 0 1] for a random rotation R and u in [-1, 1]^3: near the identity. */
std::vector<float> NearIdentity(float a, float b) {
  std::vector<float> T = Spatial(1.f);
  const std::vector<float> R = Rotation3();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const float identity = i == j ? 1.f : 0.f;
      T[4 * i + j] = identity + a * (R[3 * i + j] - identity);
    }
    T[4 * i + 3] = b * Uniform(1.f);
  }
  return T;
}

TEST(FactorBenchmarkB, DISABLED_Projection) {
  // Poses near identity looking down +z at points 4-6 m away: every projection is valid.
  const StateArray X = Make(16, [] { return NearIdentity(0.1f, 0.2f); });
  const auto point = [] {
    return std::vector<float>{Uniform(1.f), Uniform(1.f), 5.f + Uniform(1.f)};
  };
  const StateArray P = Make(3, point);
  const dvector<float> points = Elements(kItems, point);
  const dvector<float> observations = Elements(kItems, Vec(2, 0.2f));
  const dvector<float> camera_from_rig =
      Elements(kItems, [] { return NearIdentity(0.05f, 0.05f); });
  const auto *obs = reinterpret_cast<const Vector<2> *>(observations.data());
  const auto *pts = reinterpret_cast<const Vector<3> *>(points.data());
  const auto *ext = reinterpret_cast<const SE3Transform *>(camera_from_rig.data());
  ReprojectionFactorBatch reprojection(obs, kItems);
  reprojection.SetNumActiveFactors(kItems);
  Bench("reprojection", reprojection, Pointers({&X, &P}));
  ReprojectionFactorBatch reprojection_rig(obs, ext, kItems);
  reprojection_rig.SetNumActiveFactors(kItems);
  Bench("reprojection_rig", reprojection_rig, Pointers({&X, &P}));
  PnPFactorBatch pnp(obs, pts, kItems);
  pnp.SetNumActiveFactors(kItems);
  Bench("pnp", pnp, Pointers({&X}));
  PnPFactorBatch pnp_rig(obs, ext, pts, kItems);
  pnp_rig.SetNumActiveFactors(kItems);
  Bench("pnp_rig", pnp_rig, Pointers({&X}));
}

}  // namespace
}  // namespace cunls
