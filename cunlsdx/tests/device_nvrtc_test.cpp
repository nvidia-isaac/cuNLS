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

// cuNLSDx must compile with NVRTC, the run-time compiler that JIT systems such as Warp use: no
// host code, no CUDA runtime calls, no host-only headers. This test compiles
//   - every header on its own (each module includes what it uses), found by walking the include
//     directory, so a new header is covered without editing this file;
//   - kernels that call each module through the umbrella header cunlsdx/cunlsdx.cuh.

#include <nvrtc.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

const char *kKernels = R"(
#include "cunlsdx/cunlsdx.cuh"
using namespace cunlsdx;
extern "C" __global__ void state_and_step(const float *x, const float *d, float *out, float *l) {
  manifold::SE3Plus(x, d, out);
  manifold::Sim3Plus(x, d, out);
  const step::DampingRule rule{1e-3f, 1e-6f, 1e6f, 2.f, 0.5f, 0.75f, 1e-6f};
  l[threadIdx.x] = step::NextDampingFactor(rule, l[0], step::kStepRejected, 2, 0.f) +
                   loss::TriggsResidualScale(1.f, loss::Cauchy{1.f, 1.f}(1.f));
}
extern "C" __global__ void per_item(const float *xi, float *T, float *s, float *w) {
  float t[16], back[6];
  lie::SE3Exp(xi, t, 4);
  lie::SE3Log(t, 4, back);
  T[threadIdx.x] = back[threadIdx.x % 6];
  const loss::LossValue v = loss::Huber{1.0f}(s[threadIdx.x]);
  w[threadIdx.x] = v.derivative + loss::Cauchy{1.0f, 1.0f}(s[threadIdx.x]).derivative;
}
extern "C" __global__ void normal_equations(float *jacobians, float *residuals,
                                            const float *deltas, float *H, float *g, float *delta,
                                            float *out) {
  const int dims[2] = {3, 3}, columns[2] = {0, 3};
  __shared__ float stage[normal::WarpStageFloats(3, 6)];
  normal::AddToNormalEquations<true>(jacobians, residuals, 3, 2, dims,
                                     normal::DenseStorage{columns, H, 6, g, normal::View::kLower});
  int offsets[4];
  normal::FindWriteOffsets(2, columns, 3, (const long long *)deltas, (const int *)deltas, offsets);
  normal::AddToNormalEquationsWarp(jacobians, residuals, 3, 2, dims, stage, threadIdx.x % 32,
                                   normal::BsrStorage<long long>{columns, 2, 3,
                                                                 (const long long *)deltas,
                                                                 offsets, H, g,
                                                                 normal::View::kLower});
  normal::AddToNormalEquationsWarp(jacobians, residuals, 3, 2, dims, stage, threadIdx.x % 32,
                                   normal::CsrStorage(columns, 2, (const int *)deltas, offsets, H,
                                                      g));
  normal::AddToNormalEquationsWarp(jacobians, residuals, 3, 2, dims, stage, threadIdx.x % 32,
                                   normal::DenseStorage{columns, H, 6, g});
  factor::VectorPriorLinearize(deltas, deltas + 3, 3, out, H);
  factor::VectorBetweenLinearize(deltas, deltas + 3, deltas + 6, 3, out, H);
  factor::SO2PriorLinearize(deltas, deltas + 4, out, H);
  const loss::LossValue lv = loss::ApplyLoss(loss::Cauchy{1.f, 1.f}, out, H, 3, 6);
  manifold::SL4Plus(H, deltas, g);
  out[0] += lv.value;
  const normal::StepCurvature c = normal::StepCurvatureRow(H + 6 * threadIdx.x, 6, delta, threadIdx.x);
  H[threadIdx.x * 7] += step::DiagonalDampingTerm(H[threadIdx.x * 7], 1e-3f, 1e-6f);
  const step::StepTolerances tol{1e-10f, 0.f, 1e-10f, 0.f};
  const step::StepMeasurements m{1.f, 1.f, 1e-2f, c.diagonal_curvature, c.curvature, 1.f, 0.5f};
  out[threadIdx.x] = step::ClassifyLmStepByCost(2.f, m, 1e-3f, tol).gain_ratio +
                     step::ClassifyLmStep(2.f, m, 1e-3f, tol).gain_ratio +
                     step::ClassifyGnStep(2.f, m, tol).gain_ratio +
                     step::ClassifyGnStepByCost(2.f, m, tol).gain_ratio;
}
extern "C" __global__ void augmented_lagrangian(float *c, float *lambda, float *rho, int *status,
                                                float *x) {
  const int i = threadIdx.x;
  al::ApplyAugmentedLagrangian(c, x, 2, 1, lambda, rho[0], 1.f, false);
  const float v = al::RowViolation(c[i], i % 2 == 0);
  lambda[i] = al::NextMultiplier(lambda[i], rho[0], c[i], i % 2 == 0);
  bool stalled = false;
  const al::PenaltyRule rule{0.25f, 10.f, 1e8f, 0.9f};
  rho[i] = al::NextPenalty(rule, v, c[0], rho[i], 1e-6f, false, stalled);
  status[i] = stalled ? 1 : 0;
  x[i] = v;
}
// Every factor, one factor per call (the templates are instantiated here).
extern "C" __global__ void factors(float const *const *states, const float *in, float *r,
                                   float *J) {
  factor::SE2BetweenLinearize(in, in + 9, in + 18, r, J);
  factor::SL4BetweenLinearize(in, in + 16, in + 32, r, J);
  factor::SE3PriorLinearize(in, in + 16, r, J);
  factor::BoxBoundLinearize(in, in + 3, in + 6, 3, r, J);
  factor::HalfspaceLinearize(in, in + 3, 1.f, 3, r, J);
  factor::PointToPointLinearize(in, in + 16, in + 19, r, J);
  factor::PointToPlaneLinearize(in, in + 16, in + 19, in + 22, r, J);
  factor::SymmetricPointToPlaneLinearize(in, in + 16, in + 19, in + 22, in + 25, r, J);
  factor::ProjectionLinearize<true>(in, in + 16, nullptr, in + 19, 1e-3f, r, J);
  factor::ProjectionLinearize<false>(in, in + 16, in + 32, in + 19, 1e-3f, r, J);
  factor::SE3AxisAlignmentLinearize(in, in + 16, in + 32, r, J);
  factor::SE3AxisOffsetLinearize(in, in + 16, in + 32, r, J);
  factor::SE2DiskClearance{0.1f}.Linearize(in, in + 9, r, J);
  factor::SE3SphereClearance{0.1f}.Linearize(in, in + 16, r, J);
  factor::SE2Kinematics{}.Linearize(states, 0.1f, r, J);
  factor::SE2DifferentialDrive{0.1f, 0.5f}.Linearize(states, 0.1f, r, J);
  factor::SE2KinematicBicycle{1.f}.Linearize(states, 0.1f, r, J);
  factor::SE3Kinematics{}.Linearize(states, 0.1f, r, J);
  factor::SE3DifferentialDrive{0.1f, 0.5f}.Linearize(states, 0.1f, r, J);
  factor::SE3KinematicBicycle{1.f}.Linearize(states, 0.1f, r, J);
  factor::SO3Kinematics{}.Linearize(states, 0.1f, r, J);
  factor::Quadrotor{}.Linearize(states, 0.1f, r, J);
  factor::Quadruped{}.Linearize(states, 0.1f, in, in + 4, r, J);
  factor::MotionPriorLinearize<factor::MotionSE3, 3>(states, 0.1f, r, J);
  factor::MotionPriorLinearize<factor::MotionSO2, 2>(states, 0.1f, r, nullptr);
  factor::ConstantVelocitySqrtInformation<6>(0.1f, in, J);
  factor::ConstantAccelerationSqrtInformation<3>(0.1f, in, J);
}
)";

/** Compiles `source` with NVRTC; prints the log and returns false on failure. */
bool Compiles(const std::string &source, const std::string &name) {
  nvrtcProgram program;
  if (nvrtcCreateProgram(&program, source.c_str(), name.c_str(), 0, nullptr, nullptr) !=
      NVRTC_SUCCESS) {
    std::printf("[FAIL] nvrtcCreateProgram %s\n", name.c_str());
    return false;
  }
  std::vector<std::string> options = {"-std=c++17", "-default-device",
                                      std::string("-I") + CUNLSDX_INCLUDE_DIR};
  for (const char *dir : {CUDA_INCLUDE_DIR, CUDA_INCLUDE_DIR "/cccl"}) {
    options.push_back(std::string("-I") + dir);
  }
  std::vector<const char *> argv;
  for (const std::string &o : options) {
    argv.push_back(o.c_str());
  }
  const nvrtcResult result =
      nvrtcCompileProgram(program, static_cast<int>(argv.size()), argv.data());
  size_t log_size = 0;
  nvrtcGetProgramLogSize(program, &log_size);
  std::string log(log_size, '\0');
  nvrtcGetProgramLog(program, log.data());
  nvrtcDestroyProgram(&program);
  if (result != NVRTC_SUCCESS) {
    std::printf("%s\n[FAIL] %s does not compile with NVRTC: %s\n", log.c_str(), name.c_str(),
                nvrtcGetErrorString(result));
    return false;
  }
  return true;
}

}  // namespace

int main() {
  namespace fs = std::filesystem;
  const fs::path root = fs::path(CUNLSDX_INCLUDE_DIR);
  std::vector<std::string> headers;
  for (const auto &entry : fs::recursive_directory_iterator(root / "cunlsdx")) {
    const std::string ext = entry.path().extension().string();
    if (entry.is_regular_file() && (ext == ".cuh" || ext == ".h")) {
      headers.push_back(fs::relative(entry.path(), root).generic_string());
    }
  }
  std::sort(headers.begin(), headers.end());
  int failures = 0;
  for (const std::string &h : headers) {
    if (!Compiles("#include \"" + h + "\"\n",
                  "alone_" + std::to_string(&h - headers.data()) + ".cu")) {
      std::printf("    (%s)\n", h.c_str());
      ++failures;
    }
  }
  std::printf("[%s] every_header_compiles_alone (%zu headers)\n", failures ? "FAIL" : "PASS",
              headers.size());
  const bool kernels = Compiles(kKernels, "kernels.cu");
  std::printf("[%s] kernels_compile_with_nvrtc\n", kernels ? "PASS" : "FAIL");
  return failures == 0 && kernels ? 0 : 1;
}
