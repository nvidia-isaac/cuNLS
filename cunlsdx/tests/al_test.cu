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

// Tests of the augmented-Lagrangian module (cunlsdx/al/): residual rows, violations, multiplier
// and penalty updates, the outer step. Self-contained (no test
// framework): each test prints its name and PASS / FAIL; the exit code counts failures.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cunlsdx/al/outer.cuh"
#include "cunlsdx/al/residual.cuh"

#define CHECK_CUDA(call)                                                               \
  do {                                                                                 \
    const cudaError_t _e = (call);                                                     \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

namespace {

using namespace cunlsdx::al;

int g_failures = 0;

void Report(const char *name, bool ok) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) ++g_failures;
}

constexpr int kOut = 32;

/** Every rule on fixed inputs; results into out[] (one slot per check). */
__global__ void RulesKernel(float *out) {
  out[0] = RowViolation(-2.f, false);               // |c| = 2
  out[1] = RowViolation(-2.f, true);                // satisfied inequality: 0
  out[2] = RowViolation(3.f, true);                 // 3
  out[3] = RowViolation(NAN, false);                // inf
  out[4] = NextMultiplier(1.f, 10.f, 0.5f, false);  // 6
  out[5] = NextMultiplier(1.f, 10.f, -0.5f, true);  // max(-4, 0) = 0

  const PenaltyRule rule{0.25f, 10.f, 1000.f, 0.9f};
  bool stalled = false;
  // Insufficient decrease (0.5 > 0.25 · 1): grows.
  out[6] = NextPenalty(rule, 0.5f, 1.f, 10.f, 1e-6f, false, stalled);  // 100
  // Sufficient decrease: kept.
  out[7] = NextPenalty(rule, 0.1f, 1.f, 10.f, 1e-6f, false, stalled);  // 10
  // Feasible: kept.
  out[8] = NextPenalty(rule, 1e-7f, 1.f, 10.f, 1e-6f, false, stalled);  // 10
  // At the cap, still falling (0.5 <= 0.9): kept, not stagnating.
  out[9] = NextPenalty(rule, 0.5f, 1.f, 10.f, 1e-6f, true, stalled);  // 10
  // Capped at max_penalty.
  out[10] = NextPenalty(rule, 0.5f, 1.f, 500.f, 1e-6f, false, stalled);  // 1000
  out[11] = stalled;                                                     // 0 so far
  // At max_penalty and stagnating: stalls.
  out[12] = NextPenalty(rule, 0.95f, 1.f, 1000.f, 1e-6f, false, stalled);  // 1000
  out[13] = stalled;                                                       // 1
  out[14] = RowViolation(-INFINITY, true);  // an unbounded side of a box bound: satisfied, 0
}

/** AugmentedLagrangianItem on the same rows as ResidualKernel; inequality rows c = (0.5, -2). */
__global__ void ItemKernel(float *out) {
  float c[2] = {0.5f, 2.f}, J[4] = {1.f, 2.f, 3.f, 4.f};
  const float lambda[2] = {1.f, 0.f};
  AugmentedLagrangianItem(c, J, 2, 2, lambda, 4.f, 1.f, false);
  float ci[2] = {0.5f, -2.f}, Ji[4] = {1.f, 2.f, 3.f, 4.f};
  AugmentedLagrangianItem(ci, Ji, 2, 2, lambda, 4.f, 1.f, true);
  out[0] = c[0];
  out[1] = c[1];
  out[2] = J[0];
  out[3] = J[3];
  out[4] = ci[0];  // active: 1.5
  out[5] = ci[1];  // z = -2 <= 0: inactive, 0
  out[6] = Ji[2] + Ji[3];
}

/** One item, two rows (one equality, one inequality), Jacobian pitch 2. */
__global__ void ResidualKernel(float *values, float *jacobians, const float *lambda,
                               const float *rho) {
  cunlsdx::FactorItems items;
  items.num_items = 1;
  items.num_factors = 1;
  items.residuals = values;
  items.jacobians = jacobians;
  AugmentedLagrangianRow(items, 2, 2, false, 1.f, lambda, rho, threadIdx.x);
}

/**
 * UpdateRow and UpdateGroup: a non-finite value keeps the multiplier; update = false keeps it;
 * the group remembers its violation.
 */
__global__ void OuterKernel(float *out) {
  float lambda = 1.f;
  out[0] = UpdateRow(0.5f, false, 10.f, true, lambda);  // violation 0.5
  out[1] = lambda;                                      // 1 + 10·0.5 = 6
  out[2] = UpdateRow(NAN, false, 10.f, true, lambda);   // +inf, λ kept
  out[3] = lambda;
  out[4] = UpdateRow(-3.f, true, 10.f, false, lambda);  // satisfied: 0; not updated
  out[5] = lambda;
  const PenaltyRule rule{0.25f, 10.f, 1000.f, 0.9f};
  float prev = 1.f, penalty = 10.f;
  bool stalled = false;
  UpdateGroup(rule, 0.5f, 1e-6f, false, prev, penalty, stalled);
  out[6] = penalty;  // insufficient decrease: 100
  out[7] = prev;     // 0.5
}

/**
 * The method on min ½ (x - a)² subject to c = x - b (= 0, or <= 0 for an inequality), with the
 * inner solve exact: x = argmin ½ (x - a)² + ½ ρ (c + λ/ρ)² (an inactive inequality row drops
 * out). The outer step is UpdateRow then UpdateGroup, at most 40 times, until the violation is
 * within 1e-6. Writes x, λ, ρ and the outer steps taken.
 */
__global__ void OuterLoopKernel(float a, float b, bool inequality, float *out) {
  const PenaltyRule rule{0.25f, 4.f, 1e8f, 0.9f};
  float lambda = 0.f, penalty = 10.f, prev = __int_as_float(0x7f800000), x = a;
  int steps = 0;
  for (; steps < 40; ++steps) {
    const bool active = !inequality || (a - b) + lambda / penalty > 0.f;  // z = c(x=a) + λ/ρ
    x = active ? (a + penalty * b - lambda) / (1.f + penalty) : a;
    const float violation = UpdateRow(x - b, inequality, penalty, true, lambda);
    bool stalled = false;
    UpdateGroup(rule, violation, 1e-6f, false, prev, penalty, stalled);
    if (violation <= 1e-6f || stalled) break;
  }
  out[0] = x;
  out[1] = lambda;
  out[2] = penalty;
  out[3] = steps;
}

}  // namespace

int main() {
  float *d_out;
  CHECK_CUDA(cudaMalloc(&d_out, kOut * sizeof(float)));
  RulesKernel<<<1, 1>>>(d_out);
  std::vector<float> o(kOut);
  CHECK_CUDA(cudaMemcpy(o.data(), d_out, kOut * sizeof(float), cudaMemcpyDeviceToHost));
  Report("violation_of_equality_inequality_nan_and_unbounded",
         o[0] == 2.f && o[1] == 0.f && o[2] == 3.f && std::isinf(o[3]) && o[14] == 0.f);
  Report("multiplier_update_and_projection", o[4] == 6.f && o[5] == 0.f);
  Report("penalty_grows_on_insufficient_decrease_only",
         o[6] == 100.f && o[7] == 10.f && o[8] == 10.f);
  Report("penalty_kept_when_capped_solve_still_falls", o[9] == 10.f);
  Report("penalty_capped_and_stalls_only_when_stagnating",
         o[10] == 1000.f && o[11] == 0.f && o[12] == 1000.f && o[13] == 1.f);
  // Residual rows: c = (0.5, 2), λ = (1, 0), ρ = 4: z = c + λ/ρ = (0.75, 2), r = √ρ z = (1.5, 4).
  const std::vector<float> values = {0.5f, 2.f}, jac = {1.f, 2.f, 3.f, 4.f};
  const std::vector<float> lambda = {1.f, 0.f}, rho = {4.f};
  float *d_values, *d_jac, *d_lambda, *d_rho;
  CHECK_CUDA(cudaMalloc(&d_values, 2 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_jac, 4 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_lambda, 2 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_rho, sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_values, values.data(), 2 * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_jac, jac.data(), 4 * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_lambda, lambda.data(), 2 * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_rho, rho.data(), sizeof(float), cudaMemcpyHostToDevice));
  ResidualKernel<<<1, 2>>>(d_values, d_jac, d_lambda, d_rho);
  std::vector<float> r(2), j(4);
  CHECK_CUDA(cudaMemcpy(r.data(), d_values, 2 * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(j.data(), d_jac, 4 * sizeof(float), cudaMemcpyDeviceToHost));
  Report("residual_rows_scaled_by_sqrt_penalty", std::fabs(r[0] - 1.5f) < 1e-6f &&
                                                     std::fabs(r[1] - 4.f) < 1e-6f && j[0] == 2.f &&
                                                     j[3] == 8.f);
  ItemKernel<<<1, 1>>>(d_out);
  std::vector<float> it(7);
  CHECK_CUDA(cudaMemcpy(it.data(), d_out, 7 * sizeof(float), cudaMemcpyDeviceToHost));
  Report("item_form_matches_rows_and_drops_inactive_inequalities",
         std::fabs(it[0] - 1.5f) < 1e-6f && std::fabs(it[1] - 4.f) < 1e-6f && it[2] == 2.f &&
             it[3] == 8.f && std::fabs(it[4] - 1.5f) < 1e-6f && it[5] == 0.f && it[6] == 0.f);
  OuterKernel<<<1, 1>>>(d_out);
  std::vector<float> ou(8);
  CHECK_CUDA(cudaMemcpy(ou.data(), d_out, 8 * sizeof(float), cudaMemcpyDeviceToHost));
  Report("row_update_violation_and_multiplier", ou[0] == 0.5f && ou[1] == 6.f &&
                                                    std::isinf(ou[2]) && ou[3] == 6.f &&
                                                    ou[4] == 0.f && ou[5] == 6.f);
  Report("group_update_grows_penalty_and_remembers_violation", ou[6] == 100.f && ou[7] == 0.5f);
  // Equality x = 1 with the objective's minimum at 3: λ* = a - b = 2, reached at a moderate
  // penalty (the multipliers converge; the penalty does not run to its cap).
  struct Case {
    const char *name;
    float a, b, x, lambda;
    bool inequality;
  };
  const Case cases[] = {
      {"outer_loop_equality_converges_multiplier", 3.f, 1.f, 1.f, 2.f, false},
      {"outer_loop_active_inequality_converges_multiplier", 3.f, 1.f, 1.f, 2.f, true},
      {"outer_loop_inactive_inequality_keeps_zero_multiplier", 0.f, 1.f, 0.f, 0.f, true},
  };
  for (const Case &c : cases) {
    OuterLoopKernel<<<1, 1>>>(c.a, c.b, c.inequality, d_out);
    std::vector<float> l(4);
    CHECK_CUDA(cudaMemcpy(l.data(), d_out, 4 * sizeof(float), cudaMemcpyDeviceToHost));
    Report(c.name, std::fabs(l[0] - c.x) < 1e-5f && std::fabs(l[1] - c.lambda) < 1e-4f &&
                       l[2] < 1e5f && l[3] < 40.f);
  }
  for (void *p :
       {(void *)d_out, (void *)d_values, (void *)d_jac, (void *)d_lambda, (void *)d_rho}) {
    CHECK_CUDA(cudaFree(p));
  }
  std::printf("%d failure(s)\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
