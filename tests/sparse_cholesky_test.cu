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

// Tests of the sparse Cholesky kernels behind BlockSparseCholeskySolver
// (cunls/linear_solver/sparse_cholesky.cuh). Each case prints its name and PASS / FAIL; the
// gtest case fails if any of them does.

#include <gtest/gtest.h>

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "cunls/linear_solver/sparse_cholesky.cuh"
#include "sparse_cholesky_systems.h"

namespace {

using cunls::kernels::Status;
using namespace sparse_cholesky_test;

int g_failures = 0;

#define EXPECT(cond)                                                      \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::printf("    %s:%d: expected %s\n", __FILE__, __LINE__, #cond); \
      ok = false;                                                         \
    }                                                                     \
  } while (0)

void Run(const char *name, const std::function<bool()> &test) {
  const bool ok = test();
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) {
    ++g_failures;
  }
}

/** Everything one solve needs: the matrix on the device, the plan, the workspace. */
struct Solver {
  DeviceCsr a;
  cunls::kernels::SparseCholeskyPlan plan;
  DeviceBuffer<char> workspace;
  cunls::kernels::SparseCholesky chol;
  explicit Solver(const HostCsr &host, cudaStream_t stream, bool from_blocks = false) : a(host) {
    const cunls::kernels::CsrPattern pattern{a.n, a.nnz, a.row_offsets.ptr, a.col_ids.ptr};
    Status s;
    if (from_blocks) {
      s = cunls::kernels::AnalyzeSparseCholeskyBlocks(
          host.n, static_cast<int>(host.block_start.size()) - 1, host.block_start.data(),
          host.block_adj_offsets.data(), host.block_adj.data(), &plan);
    } else {
      DeviceBuffer<char> scratch(cunls::kernels::AnalysisScratchBytes(pattern));
      s = cunls::kernels::AnalyzeSparseCholesky(pattern, scratch.ptr, scratch.count, stream, &plan);
    }
    if (s != Status::kSuccess) {
      std::printf("    analysis: %s\n", cunls::kernels::StatusString(s));
    }
    workspace = DeviceBuffer<char>(plan.WorkspaceBytes(a.nnz));
    s = cunls::kernels::SparseCholesky::Create(plan, pattern, workspace.ptr, workspace.count,
                                               stream, &chol);
    if (s != Status::kSuccess) {
      std::printf("    create: %s\n", cunls::kernels::StatusString(s));
    }
  }
};

std::vector<float> Ones(int n) { return std::vector<float>(n, 1.f); }

std::vector<float> Ramp(int n) {
  std::vector<float> b(n);
  for (int i = 0; i < n; ++i) {
    b[i] = 1.f + 0.01f * static_cast<float>(i % 97);
  }
  return b;
}

/** Assemble from CSR values, factor and solve; returns x. */
std::vector<float> Solve(Solver &s, const std::vector<float> &b, cudaStream_t stream,
                         const int *row_active = nullptr) {
  DeviceBuffer<float> d_b(b), d_x(b.size());
  s.chol.Clear(stream);
  s.chol.Assemble(s.a.values.ptr, stream);
  s.chol.FactorAndSolve(d_b.ptr, d_x.ptr, stream, row_active);
  CHECK_CUDA(cudaStreamSynchronize(stream));
  return d_x.ToHost();
}

int Failure(const Solver &s) {
  int f = 0;
  CHECK_CUDA(cudaMemcpy(&f, s.chol.Failure(), sizeof(int), cudaMemcpyDeviceToHost));
  return f;
}

/** Copies A's CSR values into the factor through EntryMap(): what an engine's kernel does. */
__global__ void WriteThroughEntryMap(int64_t nnz, const int *map, const float *values,
                                     float *factor) {
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e < nnz && map[e] >= 0) {
    factor[map[e]] = values[e];
  }
}

int RunAllCases() {
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreate(&stream));

  struct Case {
    const char *name;
    BlockGraph graph;
  };
  const std::vector<Case> cases = {
      {"chain_6x500", Chain(500, 6)},
      {"grid_3_40x40", Grid(40, 40, 3)},
      {"random_6x400", Random(400, 0.01, 6)},
      {"dense_6x60", Random(60, 1.0, 6)},
      {"wide_blocks_70x20", Chain(20, 70)},  // blocks wider than a panel
      {"batch_7x2048", Replicate(Chain(1, 7), 2048)},
      {"batch_chain_12x3x512", Replicate(Chain(12, 3), 512)},
      {"batch_36x300", Replicate(Chain(1, 36), 300)},
  };
  for (const Case &c : cases) {
    Run((std::string("solves_") + c.name).c_str(), [&] {
      bool ok = true;
      const HostCsr a = MakeSystem(c.graph);
      Solver s(a, stream);
      const std::vector<float> b = Ramp(a.n);
      const double residual = RelativeResidual(a, Solve(s, b, stream), b);
      EXPECT(residual < 1e-4);
      EXPECT(Failure(s) == 0);
      if (!ok) {
        std::printf("    residual %.3g\n", residual);
      }
      return ok;
    });
  }

  Run("block_analysis_matches_csr_analysis", [&] {
    bool ok = true;
    const HostCsr a = MakeSystem(Random(300, 0.02, 3));
    Solver from_csr(a, stream), from_blocks(a, stream, /*from_blocks=*/true);
    EXPECT(from_csr.plan.Detail().perm == from_blocks.plan.Detail().perm);
    EXPECT(from_csr.plan.NumPanels() == from_blocks.plan.NumPanels());
    const std::vector<float> b = Ramp(a.n);
    EXPECT(RelativeResidual(a, Solve(from_blocks, b, stream), b) < 1e-4);
    return ok;
  });

  Run("custom_kernel_writes_through_entry_map", [&] {
    bool ok = true;
    const HostCsr a = MakeSystem(Grid(20, 20, 6));
    Solver s(a, stream);
    const std::vector<float> b = Ramp(a.n);
    DeviceBuffer<float> d_b(b), d_x(a.n);
    s.chol.Clear(stream);
    WriteThroughEntryMap<<<static_cast<unsigned>((s.a.nnz + 255) / 256), 256, 0, stream>>>(
        s.a.nnz, s.chol.EntryMap(), s.a.values.ptr, s.chol.FactorValues());
    s.chol.FactorAndSolve(d_b.ptr, d_x.ptr, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    EXPECT(RelativeResidual(a, d_x.ToHost(), b) < 1e-4);
    return ok;
  });

  Run("rhs_may_alias_the_solution", [&] {
    bool ok = true;
    const HostCsr a = MakeSystem(Chain(100, 6));
    Solver s(a, stream);
    const std::vector<float> b = Ramp(a.n);
    DeviceBuffer<float> d_bx(b);
    s.chol.Clear(stream);
    s.chol.Assemble(s.a.values.ptr, stream);
    s.chol.FactorAndSolve(d_bx.ptr, d_bx.ptr, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    EXPECT(RelativeResidual(a, d_bx.ToHost(), b) < 1e-4);
    return ok;
  });

  Run("row_activity_skips_idle_subproblems", [&] {
    bool ok = true;
    constexpr int kCopies = 512, kSize = 6;
    const HostCsr a = MakeSystem(Replicate(Chain(3, kSize), kCopies));
    Solver s(a, stream);
    std::vector<int> active(a.n);
    for (int r = 0; r < a.n; ++r) {
      active[r] = (r / (3 * kSize)) % 2;  // odd subproblems
    }
    DeviceBuffer<int> d_active(active);
    const std::vector<float> b = Ramp(a.n);
    const std::vector<float> x = Solve(s, b, stream, d_active.ptr);
    const std::vector<float> full = Solve(s, b, stream);
    for (int r = 0; r < a.n && ok; ++r) {
      if (active[r]) {
        EXPECT(std::fabs(x[r] - full[r]) <= 1e-5f * (1.f + std::fabs(full[r])));
      } else {
        EXPECT(x[r] == 0.f);
      }
    }
    return ok;
  });

  Run("reports_a_negative_pivot", [&] {
    bool ok = true;
    HostCsr a = MakeSystem(Chain(50, 6));
    for (int e = a.row_offsets[17]; e < a.row_offsets[18]; ++e) {
      if (a.col_ids[e] == 17) {
        a.values[e] = -a.values[e];
      }
    }
    Solver s(a, stream);
    Solve(s, Ones(a.n), stream);
    EXPECT(Failure(s) != 0);
    s.chol.ResetFailure(stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    EXPECT(Failure(s) == 0);
    return ok;
  });

  Run("solves_inside_a_cuda_graph", [&] {
    bool ok = true;
    const HostCsr a = MakeSystem(Random(200, 0.02, 6));
    Solver s(a, stream);
    const std::vector<float> b = Ramp(a.n);
    DeviceBuffer<float> d_b(b), d_x(a.n);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    s.chol.Clear(stream);
    s.chol.Assemble(s.a.values.ptr, stream);
    s.chol.FactorAndSolve(d_b.ptr, d_x.ptr, stream);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int rep = 0; rep < 3; ++rep) {
      CHECK_CUDA(cudaGraphLaunch(exec, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));
    EXPECT(RelativeResidual(a, d_x.ToHost(), b) < 1e-4);
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    return ok;
  });

  Run("rejects_bad_arguments", [&] {
    bool ok = true;
    const HostCsr a = MakeSystem(Chain(10, 3));
    DeviceCsr d(a);
    const cunls::kernels::CsrPattern pattern{d.n, d.nnz, d.row_offsets.ptr, d.col_ids.ptr};
    cunls::kernels::SparseCholeskyPlan plan;
    EXPECT(cunls::kernels::AnalyzeSparseCholesky(pattern, nullptr, 0, stream, &plan) ==
           Status::kWorkspaceTooSmall);
    DeviceBuffer<char> scratch(cunls::kernels::AnalysisScratchBytes(pattern));
    EXPECT(cunls::kernels::AnalyzeSparseCholesky(pattern, scratch.ptr, scratch.count, stream,
                                                 &plan) == Status::kSuccess);
    cunls::kernels::SparseCholesky chol;
    DeviceBuffer<char> small(plan.WorkspaceBytes(d.nnz) / 2);
    EXPECT(cunls::kernels::SparseCholesky::Create(plan, pattern, small.ptr, small.count, stream,
                                                  &chol) == Status::kWorkspaceTooSmall);
    cunls::kernels::CsrPattern other = pattern;
    other.n += 1;
    DeviceBuffer<char> workspace(plan.WorkspaceBytes(d.nnz));
    EXPECT(cunls::kernels::SparseCholesky::Create(plan, other, workspace.ptr, workspace.count,
                                                  stream, &chol) == Status::kInvalidValue);
    return ok;
  });

  Run("empty_system", [&] {
    bool ok = true;
    cunls::kernels::SparseCholeskyPlan plan;
    const cunls::kernels::CsrPattern empty{};
    EXPECT(cunls::kernels::AnalyzeSparseCholesky(empty, nullptr, 0, stream, &plan) ==
           Status::kSuccess);
    EXPECT(plan.Size() == 0);
    DeviceBuffer<char> workspace(plan.WorkspaceBytes(0));
    cunls::kernels::SparseCholesky chol;
    EXPECT(cunls::kernels::SparseCholesky::Create(plan, empty, workspace.ptr, workspace.count,
                                                  stream, &chol) == Status::kSuccess);
    EXPECT(chol.FactorAndSolve(nullptr, nullptr, stream) == Status::kSuccess);
    return ok;
  });

  CHECK_CUDA(cudaStreamDestroy(stream));
  std::printf("%d failure(s)\n", g_failures);
  return g_failures;
}

}  // namespace

TEST(SparseCholeskyKernelsTest, SolvesAndChecksArguments) { EXPECT_EQ(RunAllCases(), 0); }
