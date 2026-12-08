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

// Factor evaluation throughput, group a (see factor_benchmark_test.cpp for the format): between
// factors, motion priors and sqrt-information weighting, residuals and Jacobians at generic
// (non-identity) states. Uses only the public factor API, so the same file benchmarks any two
// cuNLS versions against each other.
// Run: nls_tests --gtest_also_run_disabled_tests --gtest_filter='FactorBenchmarkA.*'
//   BENCH factor_eval <factor> min_us=... median_us=... items=...

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/helper.h"
#include "cunls/common/types.h"
#include "cunls/factor/between/se2_between_factor_batch.h"
#include "cunls/factor/between/se3_between_factor_batch.h"
#include "cunls/factor/between/similarity2_between_factor_batch.h"
#include "cunls/factor/between/similarity3_between_factor_batch.h"
#include "cunls/factor/between/sl4_between_factor_batch.h"
#include "cunls/factor/between/so2_between_factor_batch.h"
#include "cunls/factor/between/so3_between_factor_batch.h"
#include "cunls/factor/between/vector_between_factor_batch.h"
#include "cunls/factor/information/information_factor_batch.h"
#include "cunls/factor/information/motion_prior_information.h"
#include "cunls/factor/motion/constant_acceleration_se2_factor_batch.h"
#include "cunls/factor/motion/constant_acceleration_se3_factor_batch.h"
#include "cunls/factor/motion/constant_acceleration_so2_factor_batch.h"
#include "cunls/factor/motion/constant_acceleration_so3_factor_batch.h"
#include "cunls/factor/motion/constant_velocity_se2_factor_batch.h"
#include "cunls/factor/motion/constant_velocity_se3_factor_batch.h"
#include "cunls/factor/motion/constant_velocity_so2_factor_batch.h"
#include "cunls/factor/motion/constant_velocity_so3_factor_batch.h"
#include "factor_bandwidth.h"

namespace cunls {
namespace {

constexpr int kItems = 1 << 18;

std::mt19937 &Rng() {
  static std::mt19937 rng(13);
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

/** A random planar rotation (2 x 2). */
std::vector<float> Rotation2() {
  const float a = Uniform(3.f);
  return {std::cos(a), -std::sin(a), std::sin(a), std::cos(a)};
}

/** [R t; 0 w] (3 x 3) for a random planar rotation and translation (w = 1: SE(2), 1/s: Sim(2)). */
std::vector<float> Planar(float w) {
  const std::vector<float> r = Rotation2();
  return {r[0], r[1], Uniform(2.f), r[2], r[3], Uniform(2.f), 0, 0, w};
}

/** [R t; 0 w] (4 x 4) (w = 1: SE(3), 1/s: Sim(3)). */
std::vector<float> Spatial(float w) {
  const std::vector<float> r = Rotation3();
  return {r[0], r[1], r[2], Uniform(2.f), r[3], r[4], r[5], Uniform(2.f),
          r[6], r[7], r[8], Uniform(2.f), 0,    0,    0,    w};
}

/** A random 4 x 4 matrix of determinant 1 near a rigid transform. */
std::vector<float> SL4() {
  std::vector<float> m = Spatial(1.f);
  for (int i = 0; i < 12; ++i) {
    m[i] += Uniform(0.05f);
  }
  // Scale the first row to make det = 1 (det is linear in a row).
  const auto det3 = [&](int r0, int r1, int r2, int c0, int c1, int c2) {
    return m[r0 * 4 + c0] * (m[r1 * 4 + c1] * m[r2 * 4 + c2] - m[r1 * 4 + c2] * m[r2 * 4 + c1]) -
           m[r0 * 4 + c1] * (m[r1 * 4 + c0] * m[r2 * 4 + c2] - m[r1 * 4 + c2] * m[r2 * 4 + c0]) +
           m[r0 * 4 + c2] * (m[r1 * 4 + c0] * m[r2 * 4 + c1] - m[r1 * 4 + c1] * m[r2 * 4 + c0]);
  };
  float det = 0;
  for (int c = 0; c < 4; ++c) {
    int cols[3], k = 0;
    for (int j = 0; j < 4; ++j) {
      if (j != c) {
        cols[k++] = j;
      }
    }
    det += ((c % 2) ? -1.f : 1.f) * m[c] * det3(1, 2, 3, cols[0], cols[1], cols[2]);
  }
  for (int c = 0; c < 4; ++c) {
    m[c] /= det;
  }
  return m;
}

/** A random vector of n entries in [-a, a]. */
std::function<std::vector<float>()> RandomVector(int n, float a) {
  return [n, a] {
    std::vector<float> v(n);
    for (float &x : v) {
      x = Uniform(a);
    }
    return v;
  };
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

/**
 * State pointers of `items` items: state b of item t is element t of slot b,
 * slots[b].first + t * slots[b].second (ambient floats).
 */
dvector<const float *> Pointers(const std::vector<std::pair<const float *, int>> &slots,
                                int items) {
  const size_t num_slots = slots.size();
  std::vector<const float *> host(static_cast<size_t>(items) * num_slots);
  for (int t = 0; t < items; ++t) {
    for (size_t b = 0; b < num_slots; ++b) {
      host[t * num_slots + b] = slots[b].first + static_cast<size_t>(t) * slots[b].second;
    }
  }
  return dvector<const float *>(host);
}

/** Times `run` (33 runs, the first 3 discarded) and prints a BENCH line. */
void Time(const std::string &name, int items, const std::function<void(cudaStream_t)> &run,
          size_t m = 0, size_t cols = 0) {
  CudaStream stream;
  cudaEvent_t start, stop;
  THROW_ON_CUDA_ERROR(cudaEventCreate(&start));
  THROW_ON_CUDA_ERROR(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int rep = 0; rep < 33; ++rep) {
    THROW_ON_CUDA_ERROR(cudaEventRecord(start, stream.GetStream()));
    run(stream.GetStream());
    THROW_ON_CUDA_ERROR(cudaEventRecord(stop, stream.GetStream()));
    THROW_ON_CUDA_ERROR(cudaEventSynchronize(stop));
    float ms = 0.f;
    THROW_ON_CUDA_ERROR(cudaEventElapsedTime(&ms, start, stop));
    if (rep >= 3) {
      times.push_back(1e3f * ms);
    }
  }
  std::sort(times.begin(), times.end());
  // m = 0: not a factor evaluation (no output bandwidth to report).
  std::printf(
      "BENCH factor_eval %-28s min_us=%9.1f median_us=%9.1f items=%d%s\n", name.c_str(),
      times.front(), times[times.size() / 2], items,
      m == 0 ? "" : bench::OutputBandwidth(items, m, cols, times[times.size() / 2]).c_str());
  THROW_ON_CUDA_ERROR(cudaEventDestroy(start));
  THROW_ON_CUDA_ERROR(cudaEventDestroy(stop));
}

/** Times Evaluate (residuals and Jacobians) of `items` items. */
void Bench(const std::string &name, const FactorBatch &batch, const dvector<const float *> &ptrs,
           int items = kItems) {
  size_t cols = 0;
  for (size_t s : batch.StateSizes()) {
    cols += s;
  }
  const size_t m = batch.ResidualsSize();
  dvector<float> residuals(static_cast<size_t>(items) * m), jacobians(items * m * cols);
  Time(
      name, items,
      [&](cudaStream_t stream) {
        ASSERT_TRUE(batch.Evaluate(residuals.data(), jacobians.data(), ptrs.data(), stream));
      },
      m, cols);
}

/** A between batch over kItems pairs of generic states. */
template <typename Batch, typename Element>
void BenchBetween(const std::string &name, int ambient,
                  const std::function<std::vector<float>()> &make) {
  const dvector<float> left = Elements(kItems, make), right = Elements(kItems, make),
                       deltas = Elements(kItems, make);
  Batch batch(reinterpret_cast<const Element *>(deltas.data()), kItems);
  batch.SetNumActiveFactors(kItems);
  Bench(name, batch, Pointers({{left.data(), ambient}, {right.data(), ambient}}, kItems));
}

TEST(FactorBenchmarkA, DISABLED_Between) {
  BenchBetween<VectorBetweenFactorBatch<6>, Vector<6>>("between_vector6", 6, RandomVector(6, 1));
  BenchBetween<SO2BetweenFactorBatch, SO2Rotation>("between_so2", 4, Rotation2);
  BenchBetween<SO3BetweenFactorBatch, SO3Rotation>("between_so3", 9, Rotation3);
  BenchBetween<SE2BetweenFactorBatch, SE2Transform>("between_se2", 9, [] { return Planar(1.f); });
  BenchBetween<SE3BetweenFactorBatch, SE3Transform>("between_se3", 16, [] { return Spatial(1.f); });
  BenchBetween<Similarity2BetweenFactorBatch, Similarity2Transform>(
      "between_sim2", 9, [] { return Planar(1.f / (1.f + Uniform(0.3f))); });
  BenchBetween<Similarity3BetweenFactorBatch, Similarity3Transform>(
      "between_sim3", 16, [] { return Spatial(1.f / (1.f + Uniform(0.3f))); });
  BenchBetween<SL4BetweenFactorBatch, SL4Transform>("between_sl4", 16, SL4);
}

/** Time steps in [0.05, 0.15] s, one per factor. */
dvector<float> TimeSteps(int count) {
  return Elements(count, [] { return std::vector<float>{0.1f + Uniform(0.05f)}; });
}

/**
 * State slots of kItems motion-prior items of order kOrder: pose_k, pose_{k+1}, then pairs of
 * D-vectors (velocity, acceleration); `buffers` keeps the device memory alive.
 */
std::vector<std::pair<const float *, int>> MotionSlots(
    int order, int ambient, int dim, const std::function<std::vector<float>()> &make_pose,
    std::vector<dvector<float>> *buffers) {
  buffers->clear();
  buffers->reserve(2 * order);
  std::vector<std::pair<const float *, int>> slots;
  for (int b = 0; b < 2 * order; ++b) {
    buffers->push_back(b < 2 ? Elements(kItems, make_pose)
                             : Elements(kItems, RandomVector(dim, 1)));
    slots.push_back({buffers->back().data(), b < 2 ? ambient : dim});
  }
  return slots;
}

/** A motion-prior batch over kItems generic items. */
template <typename Batch>
void BenchMotion(const std::string &name, int order, int ambient, int dim,
                 const std::function<std::vector<float>()> &make_pose) {
  std::vector<dvector<float>> buffers;
  const auto slots = MotionSlots(order, ambient, dim, make_pose, &buffers);
  const dvector<float> dt = TimeSteps(kItems);
  Batch batch(dt.data(), kItems);
  batch.SetNumActiveFactors(kItems);
  Bench(name, batch, Pointers(slots, kItems));
}

TEST(FactorBenchmarkA, DISABLED_Motion) {
  const auto se2 = [] { return Planar(1.f); };
  const auto se3 = [] { return Spatial(1.f); };
  BenchMotion<ConstantVelocitySO2FactorBatch>("motion_cv_so2", 2, 4, 1, Rotation2);
  BenchMotion<ConstantVelocitySO3FactorBatch>("motion_cv_so3", 2, 9, 3, Rotation3);
  BenchMotion<ConstantVelocitySE2FactorBatch>("motion_cv_se2", 2, 9, 3, se2);
  BenchMotion<ConstantVelocitySE3FactorBatch>("motion_cv_se3", 2, 16, 6, se3);
  BenchMotion<ConstantAccelerationSO2FactorBatch>("motion_ca_so2", 3, 4, 1, Rotation2);
  BenchMotion<ConstantAccelerationSO3FactorBatch>("motion_ca_so3", 3, 9, 3, Rotation3);
  BenchMotion<ConstantAccelerationSE2FactorBatch>("motion_ca_se2", 3, 9, 3, se2);
  BenchMotion<ConstantAccelerationSE3FactorBatch>("motion_ca_se3", 3, 16, 6, se3);
}

/** A motion prior with its closed-form information, and the recomputation of the matrices. */
template <typename Batch>
void BenchMotionInformation(const std::string &name, int order, int dim) {
  std::vector<dvector<float>> buffers;
  const auto slots = MotionSlots(
      order, 16, dim, [] { return Spatial(1.f); }, &buffers);
  const dvector<float> dt = TimeSteps(kItems), qc = Elements(1, [dim] {
                                                 std::vector<float> q(dim);
                                                 for (float &x : q) {
                                                   x = 0.5f + Uniform(0.4f);
                                                 }
                                                 return q;
                                               });
  CudaStream stream;
  Batch batch(stream.GetStream(), dt.data(), qc.data(), kItems);
  batch.SetNumActiveFactors(kItems);
  Bench(name, batch, Pointers(slots, kItems));
  Time(name + "_update", kItems, [&](cudaStream_t s) { batch.Update(s, kItems); });
}

TEST(FactorBenchmarkA, DISABLED_Information) {
  // Generic per-factor sqrt information around an SE(3) between factor (6 x 6, staged path).
  {
    const auto make = [] { return Spatial(1.f); };
    const dvector<float> left = Elements(kItems, make), right = Elements(kItems, make),
                         deltas = Elements(kItems, make),
                         info = Elements(kItems, RandomVector(36, 1));
    InformationFactorBatch<SE3BetweenFactorBatch> batch(
        reinterpret_cast<const Matrix<6> *>(info.data()), kItems,
        reinterpret_cast<const SE3Transform *>(deltas.data()), kItems);
    batch.SetNumActiveFactors(kItems);
    Bench("information_se3_between", batch,
          Pointers({{left.data(), 16}, {right.data(), 16}}, kItems));
  }
  // Residual size 100: too large for shared-memory staging (direct path).
  {
    constexpr int kDim = 100, kLargeItems = 4096;
    const dvector<float> left = Elements(kLargeItems, RandomVector(kDim, 1)),
                         right = Elements(kLargeItems, RandomVector(kDim, 1)),
                         deltas = Elements(kLargeItems, RandomVector(kDim, 1)),
                         info = Elements(kLargeItems, RandomVector(kDim * kDim, 1));
    InformationFactorBatch<VectorBetweenFactorBatch<kDim>> batch(
        reinterpret_cast<const Matrix<kDim> *>(info.data()), kLargeItems,
        reinterpret_cast<const Vector<kDim> *>(deltas.data()), kLargeItems);
    batch.SetNumActiveFactors(kLargeItems);
    Bench("information_vector100", batch,
          Pointers({{left.data(), kDim}, {right.data(), kDim}}, kLargeItems), kLargeItems);
  }
  BenchMotionInformation<ConstantVelocityInformationSE3FactorBatch>("information_cv_se3", 2, 6);
  BenchMotionInformation<ConstantAccelerationInformationSE3FactorBatch>("information_ca_se3", 3, 6);
}

}  // namespace
}  // namespace cunls
