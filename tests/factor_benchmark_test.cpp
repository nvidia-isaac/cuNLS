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

// Factor evaluation throughput: residuals and Jacobians of one batch of each built-in factor
// type at generic (non-identity) states. Uses only the public factor API, so the same file
// benchmarks any two cuNLS versions against each other.
// Run: nls_tests --gtest_also_run_disabled_tests --gtest_filter='FactorBenchmark.*'
//   BENCH factor_eval <factor> min_us=... median_us=... items=...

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
#include "cunls/factor/prior/prior_vector_factor_batch.h"
#include "cunls/factor/prior/se2_prior_factor_batch.h"
#include "cunls/factor/prior/se3_prior_factor_batch.h"
#include "cunls/factor/prior/similarity2_prior_factor_batch.h"
#include "cunls/factor/prior/similarity3_prior_factor_batch.h"
#include "cunls/factor/prior/sl4_prior_factor_batch.h"
#include "cunls/factor/prior/so2_prior_factor_batch.h"
#include "cunls/factor/prior/so3_prior_factor_batch.h"
#include "cunls/state/se2_state_batch.h"
#include "cunls/state/se3_state_batch.h"
#include "cunls/state/similarity2_state_batch.h"
#include "cunls/state/similarity3_state_batch.h"
#include "cunls/state/sl4_state_batch.h"
#include "cunls/state/so2_state_batch.h"
#include "cunls/state/so3_state_batch.h"
#include "cunls/state/vector_state_batch.h"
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

/** A random 4 x 4 matrix of determinant 1 near a rigid transform. */
std::vector<float> SL4() {
  std::vector<float> m = Spatial(1.f);
  for (int i = 0; i < 12; ++i) m[i] += Uniform(0.05f);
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
      if (j != c) cols[k++] = j;
    }
    det += ((c % 2) ? -1.f : 1.f) * m[c] * det3(1, 2, 3, cols[0], cols[1], cols[2]);
  }
  for (int c = 0; c < 4; ++c) m[c] /= det;
  return m;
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

/** Item t's state pointers: states + (t * states_per_item + b) * ambient. */
dvector<const float *> Pointers(const dvector<float> &states, int ambient, int states_per_item) {
  std::vector<const float *> host(static_cast<size_t>(kItems) * states_per_item);
  for (size_t i = 0; i < host.size(); ++i) host[i] = states.data() + i * ambient;
  return dvector<const float *>(host);
}

/** Times Evaluate (residuals and Jacobians) and prints a BENCH line. */
void Bench(const std::string &name, const FactorBatch &batch, const dvector<const float *> &ptrs) {
  CudaStream stream;
  size_t cols = 0;
  for (size_t s : batch.StateSizes()) cols += s;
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
    if (rep >= 3) times.push_back(1e3f * ms);
  }
  std::sort(times.begin(), times.end());
  std::printf("BENCH factor_eval %-28s min_us=%9.1f median_us=%9.1f items=%d%s\n", name.c_str(),
              times.front(), times[times.size() / 2], kItems,
              bench::OutputBandwidth(kItems, m, cols, times[times.size() / 2]).c_str());
  THROW_ON_CUDA_ERROR(cudaEventDestroy(start));
  THROW_ON_CUDA_ERROR(cudaEventDestroy(stop));
}

/** A prior batch over kItems generic states. */
template <typename Batch, typename Element>
void BenchPrior(const std::string &name, int ambient,
                const std::function<std::vector<float>()> &make) {
  const dvector<float> states = Elements(kItems, make), measurements = Elements(kItems, make);
  Batch batch(reinterpret_cast<const Element *>(measurements.data()), kItems);
  batch.SetNumActiveFactors(kItems);
  Bench(name, batch, Pointers(states, ambient, 1));
}

TEST(FactorBenchmark, DISABLED_Priors) {
  BenchPrior<PriorVectorFactorBatch<6>, Vector<6>>("prior_vector6", 6, [] {
    return std::vector<float>{Uniform(1), Uniform(1), Uniform(1),
                              Uniform(1), Uniform(1), Uniform(1)};
  });
  BenchPrior<SO2PriorFactorBatch, SO2Rotation>("prior_so2", 4, [] {
    const float a = Uniform(3.f);
    return std::vector<float>{std::cos(a), -std::sin(a), std::sin(a), std::cos(a)};
  });
  BenchPrior<SO3PriorFactorBatch, SO3Rotation>("prior_so3", 9, Rotation3);
  BenchPrior<SE2PriorFactorBatch, SE2Transform>("prior_se2", 9, [] { return Planar(1.f); });
  BenchPrior<SE3PriorFactorBatch, SE3Transform>("prior_se3", 16, [] { return Spatial(1.f); });
  BenchPrior<Similarity2PriorFactorBatch, Similarity2Transform>(
      "prior_sim2", 9, [] { return Planar(1.f + Uniform(0.3f)); });
  BenchPrior<Similarity3PriorFactorBatch, Similarity3Transform>(
      "prior_sim3", 16, [] { return Spatial(1.f + Uniform(0.3f)); });
  BenchPrior<SL4PriorFactorBatch, SL4Transform>("prior_sl4", 16, SL4);
}

/** Times StateBatch::Plus over kItems generic states and random steps. */
template <typename Batch>
void BenchPlus(const std::string &name, Batch &batch, const dvector<float> &states, int tangent) {
  CudaStream stream;
  batch.SetNumActiveStates(kItems);
  std::vector<float> host(static_cast<size_t>(kItems) * tangent);
  for (float &v : host) v = Uniform(0.3f);
  const dvector<float> delta(host);
  dvector<float> out(states.size());
  cudaEvent_t start, stop;
  THROW_ON_CUDA_ERROR(cudaEventCreate(&start));
  THROW_ON_CUDA_ERROR(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int rep = 0; rep < 33; ++rep) {
    THROW_ON_CUDA_ERROR(cudaEventRecord(start, stream.GetStream()));
    batch.Plus(states.data(), delta.data(), out.data(), stream.GetStream(), 1);
    THROW_ON_CUDA_ERROR(cudaEventRecord(stop, stream.GetStream()));
    THROW_ON_CUDA_ERROR(cudaEventSynchronize(stop));
    float ms = 0.f;
    THROW_ON_CUDA_ERROR(cudaEventElapsedTime(&ms, start, stop));
    if (rep >= 3) times.push_back(1e3f * ms);
  }
  std::sort(times.begin(), times.end());
  std::printf("BENCH state_plus %-29s min_us=%9.1f median_us=%9.1f items=%d\n", name.c_str(),
              times.front(), times[times.size() / 2], kItems);
  THROW_ON_CUDA_ERROR(cudaEventDestroy(start));
  THROW_ON_CUDA_ERROR(cudaEventDestroy(stop));
}

template <typename Batch>
void BenchStates(const std::string &name, int tangent,
                 const std::function<std::vector<float>()> &make) {
  const dvector<float> states = Elements(kItems, make);
  Batch batch(states.data(), kItems);
  BenchPlus(name, batch, states, tangent);
}

TEST(FactorBenchmark, DISABLED_StatePlus) {
  {
    const dvector<float> states = Elements(kItems, [] {
      return std::vector<float>{Uniform(1), Uniform(1), Uniform(1),
                                Uniform(1), Uniform(1), Uniform(1)};
    });
    VectorStateBatch<6> batch(states.data(), kItems);
    BenchPlus("vector6", batch, states, 6);
  }
  BenchStates<SO2StateBatch>("so2", 1, [] {
    const float a = Uniform(3.f);
    return std::vector<float>{std::cos(a), -std::sin(a), std::sin(a), std::cos(a)};
  });
  BenchStates<SO3StateBatch>("so3", 3, Rotation3);
  BenchStates<SE2StateBatch>("se2", 3, [] { return Planar(1.f); });
  BenchStates<SE3StateBatch>("se3", 6, [] { return Spatial(1.f); });
  BenchStates<Similarity2StateBatch>("sim2", 4, [] { return Planar(1.f + Uniform(0.3f)); });
  BenchStates<Similarity3StateBatch>("sim3", 7, [] { return Spatial(1.f + Uniform(0.3f)); });
  BenchStates<SL4StateBatch>("sl4", 15, SL4);
}

}  // namespace
}  // namespace cunls
