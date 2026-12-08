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

// Tests of step control over a solve (cunlsdx/step/control.cuh) and of the box-bound rules
// (cunlsdx/manifold/bounds.cuh). Self-contained (no test framework): each test prints its name
// and PASS / FAIL; the exit code counts failures.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cunlsdx/manifold/bounds.cuh"
#include "cunlsdx/step/control.cuh"

#define CHECK_CUDA(call)                                                               \
  do {                                                                                 \
    const cudaError_t _e = (call);                                                     \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

namespace {

using namespace cunlsdx::step;

int g_failures = 0;

void Report(const char *name, bool ok) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) {
    ++g_failures;
  }
}

constexpr int kOut = 64;

__device__ void Put(float *out, int k, const State &s) {
  out[k] = s.active;
  out[k + 1] = s.termination;
  out[k + 2] = s.outcome;
  out[k + 3] = s.consecutive_rejections;
}

/** Begin, Advance and Finish on fixed inputs; four slots per State (Put). */
__global__ void AdvanceKernel(float *out) {
  Put(out, 0, Begin(2.f, 1e-6f, false));    // active
  Put(out, 4, Begin(1e-9f, 1e-6f, false));  // cost tolerance at the start
  Put(out, 8, Begin(NAN, 1e-6f, false));    // non-finite cost
  Put(out, 12, Begin(2.f, 1e-6f, true));    // frozen: inactive, not determined
  const Policy policy{3, 0, false};
  // Three rejections in a row stop it (kMaxRejectedSteps).
  State s = Begin(2.f, 0.f, false);
  const StepDecision reject{0.f, true, kNotConverged};
  bool taken = false;
  for (int k = 0; k < 3; ++k) {
    taken |= Advance(reject, 3.f, 1.f, false, policy, s);
  }
  Put(out, 16, s);
  out[20] = taken;
  // A non-finite step counts as rejected and ends with kNonFiniteStep.
  s = Begin(2.f, 0.f, false);
  const StepDecision accept{1.f, false, kNotConverged};
  for (int k = 0; k < 3; ++k) {
    Advance(accept, NAN, 1.f, false, policy, s);
  }
  Put(out, 21, s);
  // A taken step resets the rejection count and sets the cost.
  s = Begin(2.f, 0.f, false);
  Advance(reject, 3.f, 1.f, false, policy, s);
  out[25] = Advance(accept, 1.f, 1.f, false, policy, s);
  out[26] = s.cost;
  out[27] = s.consecutive_rejections;
  // Converged: taken if accepted, or if it did not raise the cost.
  s = Begin(2.f, 0.f, false);
  out[28] = Advance({0.f, true, kStateTolerance}, 2.5f, 1e-14f, false, policy, s);  // raised: no
  out[29] = s.termination;
  out[30] = s.active;
  s = Begin(2.f, 0.f, false);
  out[31] = Advance({0.f, true, kStateTolerance}, 2.f, 1e-14f, false, policy, s);  // equal: yes
  // Line search: a rejected step that lowers the cost is taken.
  s = Begin(2.f, 0.f, false);
  out[32] = Advance(reject, 1.5f, 1.f, false, {3, 0, true}, s);
  out[33] = s.outcome;
  // Iteration cap.
  s = Begin(2.f, 0.f, false);
  Advance(accept, 1.f, 1.f, false, {0, 2, false}, s);
  out[34] = s.active;
  Advance(accept, 0.5f, 1.f, false, {0, 2, false}, s);
  out[35] = s.active;
  out[36] = s.termination;
  out[37] = s.iterations;
  // Finish: still active means out of iterations; a converged state keeps its reason.
  s = Begin(2.f, 0.f, false);
  Finish(s);
  out[38] = s.termination;
  // An inactive state is never advanced.
  s = Begin(1e-9f, 1e-6f, false);
  out[39] = Advance(accept, 0.f, 1.f, false, policy, s);
  out[40] = s.iterations;
}

/** Decide: LM damping follows the outcome; the float32 rule below the cost's resolution. */
__global__ void DecideKernel(float *out) {
  const DampingRule rule{1e-4f, 1e-10f, 1e10f, 2.f, 1.f / 3.f, 0.25f, 1e-6f};
  const StepTolerances tol{1e-12f, 1e-10f, 1e-12f, 1e-3f};
  const Policy policy{10, 0, false};
  // A good LM step (actual = predicted): taken, λ shrinks by decrease_factor.
  State s = Begin(10.f, 0.f, false);
  float lambda = 1e-2f;
  StepMeasurements m{9.f, 1.f, 1.f, 0.f, 2.f, 4.f, 1.f};  // predicted ½·2 = 1
  out[0] = Decide(kLevenbergMarquardt, rule, tol, policy, m, lambda, s);
  out[1] = lambda;
  out[2] = s.cost;
  // A step that raises the cost: rejected, λ grows by increase_factor.
  m = {11.f, -1.f, 1.f, 0.f, 2.f, 4.f, 5.f};
  out[3] = Decide(kLevenbergMarquardt, rule, tol, policy, m, lambda, s);
  out[4] = lambda;
  out[5] = s.consecutive_rejections;
  // Below the cost's resolution (an irreducible cost of 1000, the reduction lost in float32
  // rounding: actual 0): taken iff it lowers |g|². ClassifyLmStepByCost would reject it.
  s = Begin(1000.f, 0.f, false);
  lambda = 1e-4f;
  m = {1000.f, 0.f, 1e-6f, 0.f, 2e-6f, 1e-4f, 1e-6f};
  out[6] = Decide(kLevenbergMarquardt, rule, tol, policy, m, lambda, s);
  m = {1000.f, 0.f, 1e-6f, 0.f, 2e-6f, 1e-4f, 1e-3f};
  out[7] = Decide(kLevenbergMarquardt, rule, tol, policy, m, lambda, s);
  out[8] = ClassifyLmStepByCost(1000.f, {1000.f, 0.f, 1e-6f, 0.f, 2e-6f, 0.f, 0.f}, lambda, tol)
               .rejected;
  // Gauss-Newton: taken iff the cost fell; λ untouched.
  s = Begin(10.f, 0.f, false);
  lambda = 7.f;
  m = {9.f, 1.f, 1.f, 0.f, 0.f, 4.f, 1.f};
  out[9] = Decide(kGaussNewton, rule, tol, policy, m, lambda, s);
  out[10] = lambda;
}

/** HeldAtBound and ProjectToBox. */
__global__ void BoundsKernel(float *out) {
  using cunlsdx::manifold::HeldAtBound;
  using cunlsdx::manifold::ProjectToBox;
  const float inf = __int_as_float(0x7f800000);
  out[0] = HeldAtBound(1.f, -1.f, 1.f, 0.5f);           // at upper, pushed out: held
  out[1] = HeldAtBound(1.f, -1.f, 1.f, -0.5f);          // at upper, pushed in: free
  out[2] = HeldAtBound(-1.f + 1e-7f, -1.f, 1.f, -1.f);  // at lower within round-off: held
  out[3] = HeldAtBound(0.f, -1.f, 1.f, 1.f);            // inside: free
  out[4] = HeldAtBound(5.f, -inf, inf, 1.f);            // unbounded: free
  out[5] = ProjectToBox(2.f, -1.f, 1.f);
  out[6] = ProjectToBox(-2.f, -1.f, 1.f);
  out[7] = ProjectToBox(0.25f, -inf, inf);
}

std::vector<float> Run(void (*kernel)(float *)) {
  float *d_out;
  CHECK_CUDA(cudaMalloc(&d_out, kOut * sizeof(float)));
  CHECK_CUDA(cudaMemset(d_out, 0, kOut * sizeof(float)));
  kernel<<<1, 1>>>(d_out);
  std::vector<float> o(kOut);
  CHECK_CUDA(cudaMemcpy(o.data(), d_out, kOut * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(d_out));
  return o;
}

bool Near(float a, float b) { return std::fabs(a - b) <= 1e-6f * (1.f + std::fabs(b)); }

}  // namespace

int main() {
  const std::vector<float> a = Run(AdvanceKernel);
  Report("begin_active_cost_tolerance_nonfinite_frozen",
         a[0] == 1.f && a[1] == kNotDetermined && a[4] == 0.f && a[5] == kCostTolerance &&
             a[8] == 0.f && a[9] == kNonFiniteCost && a[12] == 0.f && a[13] == kNotDetermined);
  Report("consecutive_rejections_stop", a[16] == 0.f && a[17] == kMaxRejectedSteps &&
                                            a[18] == kStepRejected && a[19] == 3.f && a[20] == 0.f);
  Report("nonfinite_step_never_taken_and_stops", a[21] == 0.f && a[22] == kNonFiniteStep);
  Report("taken_step_sets_cost_and_resets_rejections",
         a[25] == 1.f && a[26] == 1.f && a[27] == 0.f);
  Report("converged_step_kept_unless_cost_rose",
         a[28] == 0.f && a[29] == kStateTolerance && a[30] == 0.f && a[31] == 1.f);
  Report("line_search_takes_a_lowering_step", a[32] == 1.f && a[33] == kStepLineSearched);
  Report("iteration_cap_stops",
         a[34] == 1.f && a[35] == 0.f && a[36] == kMaxIterations && a[37] == 2.f);
  Report("finish_and_inactive", a[38] == kMaxIterations && a[39] == 0.f && a[40] == 0.f);

  const std::vector<float> d = Run(DecideKernel);
  Report("lm_good_step_taken_damping_shrinks",
         d[0] == 1.f && Near(d[1], 1e-2f / 3.f) && d[2] == 9.f);
  Report("lm_bad_step_rejected_damping_grows",
         d[3] == 0.f && Near(d[4], 1e-2f / 3.f * 2.f) && d[5] == 1.f);
  Report("below_cost_resolution_judged_by_gradient", d[6] == 1.f && d[7] == 0.f && d[8] == 1.f);
  Report("gauss_newton_takes_a_lowering_step", d[9] == 1.f && d[10] == 7.f);

  const std::vector<float> b = Run(BoundsKernel);
  Report("held_at_bound_only_when_pushed_out",
         b[0] == 1.f && b[1] == 0.f && b[2] == 1.f && b[3] == 0.f && b[4] == 0.f);
  Report("project_to_box", b[5] == 1.f && b[6] == -1.f && b[7] == 0.25f);

  std::printf("%d failure(s)\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
