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

// Benchmark of the per-element primitives, one element per thread over 4M elements stored one
// after another (the layout of cuNLS's batches): Lie maps (lie/), x ⊞ δ (manifold/), robust
// losses (loss/), the step decisions (step/) and the augmented-Lagrangian row and subproblem
// rules (al/). Each kernel reads its inputs and writes its outputs once, so the bound is the
// memory bandwidth: bytes are the inputs read plus the outputs written.
// (Factor families are benchmarked through cuNLS: tests/factor_benchmark*_test.cpp.)

#include <cstdio>
#include <random>
#include <vector>

#include "bench_util.h"
#include "cunlsdx/al/multipliers.cuh"
#include "cunlsdx/al/penalty.cuh"
#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/lie.cuh"
#include "cunlsdx/loss/robust_loss.cuh"
#include "cunlsdx/manifold/plus.cuh"
#include "cunlsdx/step/lm_gn.cuh"

namespace {

using bench::Buffer;
using namespace cunlsdx;

constexpr int kN = 1 << 22;
constexpr int kThreads = 256;
constexpr unsigned kBlocks = (kN + kThreads - 1) / kThreads;

/** A kernel over kN elements: `...` is the body for element t (inputs in, in2; output out). */
#define ELEMENT_KERNEL(name, ...)                                       \
  __global__ void name(const float *in, const float *in2, float *out) { \
    const int t = blockIdx.x * blockDim.x + threadIdx.x;                \
    if (t >= kN) return;                                                \
    __VA_ARGS__                                                         \
  }

ELEMENT_KERNEL(ExpSO3Kernel, { lie::ExpSO3(in + 3 * t, out + 9 * t, 3); })
ELEMENT_KERNEL(LogSO3Kernel, { lie::LogSO3(in + 9 * t, 3, out + 3 * t); })
ELEMENT_KERNEL(ExpSE2Kernel, { lie::ExpSE2(in + 3 * t, out + 9 * t); })
ELEMENT_KERNEL(LogSE2Kernel, { lie::LogSE2(in + 9 * t, out + 3 * t); })
ELEMENT_KERNEL(ExpSE3Kernel, { lie::ExpSE3(in + 6 * t, out + 16 * t, 4); })
ELEMENT_KERNEL(LogSE3Kernel, { lie::LogSE3(in + 16 * t, 4, out + 6 * t); })
// The same, written the recommended way: the map into registers, then 16-byte vector stores.
ELEMENT_KERNEL(ExpSE3RegistersKernel, {
  float T[16];
  lie::ExpSE3(in + 6 * t, T, 4);
  Store16(out + 16 * t, T);
})
// 9-float outputs cannot use 16-byte stores: stage the warp's rows in shared memory, then store
// them coalesced (WriteWarpRows). kN is a multiple of 32, so every warp is full.
__global__ void ExpSO3WarpRowsKernel(const float *in, const float *, float *out) {
  __shared__ float stage[kThreads / 32][32 * 9];
  const int t = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32;
  float R[9];
  lie::ExpSO3(in + 3 * t, R, 3);
  WriteWarpRows<9, 9>(stage[threadIdx.x / 32], lane, R, 9, 32, out + 9 * (t - lane), 9);
}
__global__ void ExpSE2WarpRowsKernel(const float *in, const float *, float *out) {
  __shared__ float stage[kThreads / 32][32 * 9];
  const int t = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32;
  float T[9];
  lie::ExpSE2(in + 3 * t, T);
  WriteWarpRows<9, 9>(stage[threadIdx.x / 32], lane, T, 9, 32, out + 9 * (t - lane), 9);
}
ELEMENT_KERNEL(SE3PlusRegistersKernel, {
  float x[16], T[16];
  Load16(in + 16 * t, x);
  manifold::SE3Plus(x, in2 + 6 * t, T);
  Store16(out + 16 * t, T);
})
ELEMENT_KERNEL(Sim3PlusRegistersKernel, {
  float x[16], T[16];
  Load16(in + 16 * t, x);
  manifold::Sim3Plus(x, in2 + 7 * t, T);
  Store16(out + 16 * t, T);
})
ELEMENT_KERNEL(SO3PlusKernel, { manifold::SO3Plus(in + 9 * t, in2 + 3 * t, out + 9 * t); })
ELEMENT_KERNEL(SE3PlusKernel, { manifold::SE3Plus(in + 16 * t, in2 + 6 * t, out + 16 * t); })
ELEMENT_KERNEL(Sim3PlusKernel, { manifold::Sim3Plus(in + 16 * t, in2 + 7 * t, out + 16 * t); })
ELEMENT_KERNEL(VectorPlusKernel, {
  manifold::VectorPlus(in + 6 * t, in2 + 6 * t, out + 6 * t, t, 6, nullptr, nullptr, 1);
})
ELEMENT_KERNEL(CauchyKernel, {
  const loss::LossValue v = loss::Cauchy{1.f, 1.f}(in[t]);
  out[3 * t] = v.rho;
  out[3 * t + 1] = v.first;
  out[3 * t + 2] = v.second;
})
// AL multiplier pass: read c, λ (and ρ per 64 rows), write λ; the violation into a max.
ELEMENT_KERNEL(MultiplierKernel, {
  const float c = in[t];
  out[t] = al::UpdatedMultiplier(in2[t], in2[kN + t / 64], c, t % 2 == 0);
  const float v = al::RowViolation(c, t % 2 == 0);
  if (v > 1e30f) out[kN] = v;
})
// LM step classification per subproblem: read cost, new cost, |δ|², δᵀDδ, δᵀHδ, λ; write ρ.
ELEMENT_KERNEL(ClassifyKernel, {
  const step::StepTolerances tol{1e-10f, 1e-10f, 1e-8f, 1e-3f};
  const step::StepDecision d = step::ClassifyLmStep(in[t], in[kN + t], in[2 * kN + t], in2[t],
                                                    in2[kN + t], in2[2 * kN + t], tol);
  out[t] = d.quality + d.reject + d.converged;
})
// AL penalty update per constraint group: read violation, previous violation, penalty; write
// penalty and whether it stalled.
ELEMENT_KERNEL(PenaltyKernel, {
  const al::PenaltyRule rule{0.25f, 10.f, 1e8f, 0.9f};
  bool stalled = false;
  const float v = in[t];
  out[t] = al::UpdatedPenalty(rule, v, in[kN + t], in2[t], 1e-6f, false, &stalled);
  out[kN + t] = stalled;
})

struct Case {
  const char *name;
  void (*kernel)(const float *, const float *, float *);
  int in_floats, in2_floats, out_floats;  // per element
};

}  // namespace

int main() {
  const double copy_bw = bench::PrintDevice();
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  // Inputs: small tangents and near-identity group elements (valid for every map below).
  std::vector<float> host(static_cast<size_t>(kN) * 16);
  for (size_t i = 0; i < host.size(); ++i) host[i] = u(rng);
  for (size_t e = 0; e < static_cast<size_t>(kN); ++e) {
    float *m = host.data() + 16 * e;
    for (int i = 0; i < 16; ++i) m[i] = (i % 5 == 0 ? 1.f : 0.f) + 0.01f * m[i];
  }
  Buffer<float> in(host), in2(host), out(static_cast<size_t>(kN) * 16 + 1);
  const Case cases[] = {
      {"lie_exp_so3", ExpSO3Kernel, 3, 0, 9},
      {"lie_log_so3", LogSO3Kernel, 9, 0, 3},
      {"lie_exp_so3 (registers + WriteWarpRows)", ExpSO3WarpRowsKernel, 3, 0, 9},
      {"lie_exp_se2", ExpSE2Kernel, 3, 0, 9},
      {"lie_exp_se2 (registers + WriteWarpRows)", ExpSE2WarpRowsKernel, 3, 0, 9},
      {"lie_log_se2", LogSE2Kernel, 9, 0, 3},
      {"lie_exp_se3", ExpSE3Kernel, 6, 0, 16},
      {"lie_log_se3", LogSE3Kernel, 16, 0, 6},
      {"lie_exp_se3 (registers + Store16)", ExpSE3RegistersKernel, 6, 0, 16},
      {"manifold_plus_so3", SO3PlusKernel, 9, 3, 9},
      {"manifold_plus_se3", SE3PlusKernel, 16, 6, 16},
      {"manifold_plus_se3 (registers + Store16)", SE3PlusRegistersKernel, 16, 6, 16},
      {"manifold_plus_sim3", Sim3PlusKernel, 16, 7, 16},
      {"manifold_plus_sim3 (registers + Store16)", Sim3PlusRegistersKernel, 16, 7, 16},
      {"manifold_plus_vector6", VectorPlusKernel, 6, 6, 6},
      {"loss_cauchy", CauchyKernel, 1, 0, 3},
      {"al_multiplier_row", MultiplierKernel, 1, 1, 1},
      {"step_classify_lm", ClassifyKernel, 3, 3, 1},
      {"al_penalty", PenaltyKernel, 2, 1, 2},
  };
  for (const Case &c : cases) {
    const double us = bench::MedianMicroseconds(
        [&] { c.kernel<<<kBlocks, kThreads>>>(in.ptr, in2.ptr, out.ptr); }, bench::FlushL2);
    const double bytes = 4.0 * kN * (c.in_floats + c.in2_floats + c.out_floats);
    bench::Report(c.name, us, kN, bytes, copy_bw);
  }
  return 0;
}
