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
  l[threadIdx.x] = step::UpdatedLambda(rule, false, l[0], step::kStepRejected, 2, 0.f) +
                   loss::ResidualScaling(1.f, loss::Cauchy{1.f, 1.f}(1.f));
}
extern "C" __global__ void per_item(const float *xi, float *T, float *s, float *w) {
  float t[16], back[6];
  lie::ExpSE3(xi, t, 4);
  lie::LogSE3(t, 4, back);
  T[threadIdx.x] = back[threadIdx.x % 6];
  const loss::LossValue v = loss::Huber{1.0f}(s[threadIdx.x]);
  w[threadIdx.x] = v.first + loss::Cauchy{1.0f, 1.0f}(s[threadIdx.x]).first;
}
extern "C" __global__ void normal_equations(FactorItems items, const float *deltas, float *H,
                                            float *g, float *delta, float *out) {
  factor::VectorBetweenItem(items, threadIdx.x, deltas, 3);
  const int dims[2] = {3, 3}, columns[2] = {0, 3};
  __shared__ float stage[normal::WarpStageFloats(3, 6)];
  normal::ScatterItem<true>(items, threadIdx.x, 3, 2, dims,
                            normal::DenseStorage{columns, H, 6, g, normal::View::kLower});
  int offsets[4];
  normal::FindWriteOffsets(2, columns, 3, (const long long *)deltas, (const int *)deltas, offsets);
  normal::ScatterItemWarp(items, 0, 3, 2, dims, stage, threadIdx.x % 32,
                          normal::BsrStorage<long long>{columns, 2, 3, (const long long *)deltas,
                                                        offsets, H, g, normal::View::kLower});
  normal::ScatterItemWarp(items, 0, 3, 2, dims, stage, threadIdx.x % 32,
                          normal::CsrStorage(columns, 2, (const int *)deltas, offsets, H, g));
  normal::ScatterItemWarp(items.jacobians, items.residuals, 3, 2, dims, stage, threadIdx.x % 32,
                          normal::DenseStorage{columns, H, 6, g});
  factor::VectorPriorLinearize(deltas, deltas + 3, 3, out, H);
  factor::VectorBetweenLinearize(deltas, deltas + 3, deltas + 6, 3, out, H);
  factor::SO2PriorLinearize(deltas, deltas + 4, out, H);
  const loss::LossValue lv = loss::WeightItem(loss::Cauchy{1.f, 1.f}, out, H, 3, 6);
  manifold::SL4Plus(H, deltas, g);
  out[0] += lv.rho;
  const normal::Curvature c = normal::DenseCurvatureRow(H + 6 * threadIdx.x, 6, delta, threadIdx.x);
  H[threadIdx.x * 7] += step::DampingEntry(1e-3f, H[threadIdx.x * 7], 1e-6f);
  const step::StepTolerances tol{1e-10f, 0.f, 1e-10f, 0.f};
  out[threadIdx.x] = step::ClassifyLmStep(2.f, 1.f, 1e-2f, c.diagonal, c.matrix, 1e-3f, tol).quality +
                     step::ClassifyLmReduction(2.f, 1.f, 1.f, 1e-2f, c.diagonal, c.matrix, 1e-3f, 1.f, 0.5f, tol).quality +
                     step::ClassifyGnReduction(2.f, 1.f, 1.f, 1e-2f, 1.f, 0.5f, tol).quality +
                     step::ClassifyGnStep(2.f, 1.f, 1e-2f, tol).quality;
}
extern "C" __global__ void augmented_lagrangian(FactorItems items, float *c, float *lambda,
                                                float *rho, int *status, float *x) {
  const int i = threadIdx.x;
  al::AugmentedLagrangianRow(items, 2, 6, true, 1.f, lambda, rho, i);
  al::AugmentedLagrangianItem(c, x, 2, 1, lambda, rho[0], 1.f, false);
  const float v = al::RowViolation(c[i], i % 2 == 0);
  lambda[i] = al::UpdatedMultiplier(lambda[i], rho[0], c[i], i % 2 == 0);
  bool stalled = false;
  const al::PenaltyRule rule{0.25f, 10.f, 1e8f, 0.9f};
  rho[i] = al::UpdatedPenalty(rule, v, c[0], rho[i], 1e-6f, false, &stalled);
  status[i] = stalled ? 1 : 0;
  x[i] = v;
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
  for (const std::string &o : options) argv.push_back(o.c_str());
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
