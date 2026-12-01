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

// Tests of the one-call per-item functions an engine composes: the vector and SO(2) factors,
// loss::WeightItem, manifold::SL4Plus, and the pointer forms of normal::ScatterItem. Self-contained
// (no test framework): each test prints its name and PASS / FAIL; the exit code counts failures.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cunlsdx/factor/between.cuh"
#include "cunlsdx/factor/prior.cuh"
#include "cunlsdx/loss/robust_loss.cuh"
#include "cunlsdx/manifold/plus.cuh"
#include "cunlsdx/normal/assembly.cuh"

#define CHECK_CUDA(call)                                                               \
  do {                                                                                 \
    const cudaError_t _e = (call);                                                     \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

namespace {

int g_failures = 0;

void Report(const char *name, bool ok) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) ++g_failures;
}

bool Near(float a, float b, float tol = 1e-5f) {
  return std::fabs(a - b) <= tol * (1.f + std::fabs(b));
}

constexpr int kOut = 256;

__global__ void Kernel(float *out) {
  using namespace cunlsdx;
  // Vector prior and between (dim 2).
  const float x[2] = {1.f, 2.f}, z[2] = {0.5f, -1.f}, d[2] = {0.25f, 0.5f};
  factor::VectorPriorLinearize(x, z, 2, out, out + 2);           // r 0..1, J 2..5
  factor::VectorBetweenLinearize(x, z, d, 2, out + 6, out + 8);  // r 6..7, J 8..15
  // SO(2) prior: X rotates by 0.3, Z by 0.1 -> r = 0.2.
  const float X[4] = {cosf(0.3f), -sinf(0.3f), sinf(0.3f), cosf(0.3f)};
  const float Z[4] = {cosf(0.1f), -sinf(0.1f), sinf(0.1f), cosf(0.1f)};
  factor::SO2PriorLinearize(X, Z, out + 16, out + 17);
  // WeightItem: Huber with delta 1 on r = (3, 4) (|r| = 5, beyond the knee) and J = [1 0; 0 1].
  float r[2] = {3.f, 4.f}, J[4] = {1.f, 0.f, 0.f, 1.f};
  const loss::LossValue v = loss::WeightItem(loss::Huber{1.f}, r, J, 2, 2);
  out[20] = v.rho;
  out[21] = r[0];
  out[22] = r[1];
  for (int k = 0; k < 4; ++k) out[23 + k] = J[k];
  // Trivial leaves the item unchanged.
  float r2[2] = {3.f, 4.f}, J2[4] = {1.f, 2.f, 3.f, 4.f};
  const loss::LossValue v2 = loss::WeightItem(loss::Trivial{}, r2, J2, 2, 2);
  out[27] = v2.rho;
  out[28] = r2[0] + r2[1] + J2[0] + J2[1] + J2[2] + J2[3];
  // SL4Plus equals ExpSL4 then SL4Multiply.
  float S[16] = {}, delta[15], A[16], B[16], E[16];
  for (int k = 0; k < 4; ++k) S[k * 5] = 1.f;
  S[1] = 0.2f;
  for (int k = 0; k < 15; ++k) delta[k] = 0.01f * (k + 1);
  manifold::SL4Plus(S, delta, A);
  lie::ExpSL4(delta, E);
  manifold::SL4Multiply(S, E, B);
  float diff = 0.f;  // squared norm of the difference (a NaN propagates)
  for (int k = 0; k < 16; ++k) diff += (A[k] - B[k]) * (A[k] - B[k]);
  out[29] = diff;
  // ScatterItem on pointers equals the items form.
  const int dims[1] = {2}, columns[1] = {0};
  float H1[4] = {}, g1[2] = {}, H2[4] = {}, g2[2] = {};
  const float Jp[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, rp[3] = {1.f, -1.f, 2.f};
  normal::ScatterItem<false>(Jp, rp, 3, 1, dims, normal::DenseStorage{columns, H1, 2, g1});
  FactorItems items;
  items.num_items = 1;
  items.num_factors = 1;
  items.jacobians = const_cast<float *>(Jp);
  items.residuals = const_cast<float *>(rp);
  normal::ScatterItem<false>(items, 0, 3, 1, dims, normal::DenseStorage{columns, H2, 2, g2});
  float sdiff = 0.f;  // squared norm of the difference (a NaN propagates)
  for (int k = 0; k < 4; ++k) sdiff += (H1[k] - H2[k]) * (H1[k] - H2[k]);
  for (int k = 0; k < 2; ++k) sdiff += (g1[k] - g2[k]) * (g1[k] - g2[k]);
  out[30] = sdiff;
  out[31] = H1[0];  // 1 + 9 + 25
  out[32] = g1[1];  // 2 - 4 + 12
}

/**
 * Every Lie prior and between from local arrays (registers / local memory): the functions must
 * not assume global memory (a read-only global load on a local address is CUDA error 717).
 * X = Z = identity-like elements: r = 0, and the prior Jacobian is the identity.
 */
__global__ void LocalMemoryKernel(float *out) {
  using namespace cunlsdx::factor;
  float I3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, I4[16] = {};
  for (int k = 0; k < 4; ++k) I4[5 * k] = 1.f;
  float r[15], J[15 * 30], residual2 = 0.f, jdiag = 0.f;  // squared residual norm (NaN propagates)
  auto check = [&](int m) {
    for (int i = 0; i < m; ++i) residual2 += r[i] * r[i];
  };
  SO3PriorLinearize(I3, I3, r, J), check(3), jdiag += J[0] + J[4] + J[8];
  SE2PriorLinearize(I3, I3, r, J), check(3);
  Sim2PriorLinearize(I3, I3, r, J), check(4);
  SE3PriorLinearize(I4, I4, r, J), check(6), jdiag += J[0] + J[7] + J[35];
  Sim3PriorLinearize(I4, I4, r, J), check(7);
  SL4PriorLinearize(I4, I4, r, J), check(15);
  SO3BetweenLinearize(I3, I3, I3, r, J), check(3);
  SE2BetweenLinearize(I3, I3, I3, r, J), check(3);
  Sim2BetweenLinearize(I3, I3, I3, r, J), check(4);
  SE3BetweenLinearize(I4, I4, I4, r, J), check(6);
  Sim3BetweenLinearize(I4, I4, I4, r, J), check(7);
  SL4BetweenLinearize(I4, I4, I4, r, J), check(15);
  out[0] = residual2;
  out[1] = jdiag;
}

}  // namespace

int main() {
  float *d_out;
  CHECK_CUDA(cudaMalloc(&d_out, kOut * sizeof(float)));
  Kernel<<<1, 1>>>(d_out);
  std::vector<float> o(kOut);
  CHECK_CUDA(cudaMemcpy(o.data(), d_out, kOut * sizeof(float), cudaMemcpyDeviceToHost));
  Report("vector_prior_linearize",
         o[0] == 0.5f && o[1] == 3.f && o[2] == 1.f && o[3] == 0.f && o[4] == 0.f && o[5] == 1.f);
  Report("vector_between_linearize", o[6] == 0.25f && o[7] == 2.5f && o[8] == 1.f &&
                                         o[10] == -1.f && o[9] == 0.f && o[13] == 1.f &&
                                         o[15] == -1.f);
  Report("so2_prior_linearize", Near(o[16], 0.2f) && o[17] == 1.f);
  // Huber at s = 25, delta 1: rho = 2 * 5 - 1 = 9, rho' = 1/5, rho'' < 0 (no Triggs term):
  // r scaled by sqrt(1/5), J by sqrt(1/5).
  const float w = std::sqrt(0.2f);
  Report("weight_item_huber", Near(o[20], 9.f) && Near(o[21], 3.f * w) && Near(o[22], 4.f * w) &&
                                  Near(o[23], w) && Near(o[24], 0.f) && Near(o[26], w));
  Report("weight_item_trivial_is_identity", Near(o[27], 25.f) && Near(o[28], 17.f));
  Report("sl4_plus_is_exp_then_multiply", o[29] < 1e-12f);
  Report("scatter_item_pointer_form", o[30] == 0.f && Near(o[31], 35.f) && Near(o[32], 10.f));
  LocalMemoryKernel<<<1, 1>>>(d_out);
  std::vector<float> lm(2);
  CHECK_CUDA(cudaMemcpy(lm.data(), d_out, 2 * sizeof(float), cudaMemcpyDeviceToHost));
  Report("factors_take_inputs_in_local_memory", lm[0] < 1e-10f && Near(lm[1], 6.f));
  CHECK_CUDA(cudaFree(d_out));
  std::printf("%d failure(s)\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
