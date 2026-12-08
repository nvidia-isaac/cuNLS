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

// Benchmark of the normal equations (cunlsdx/normal/): H += JᵀJ, g += Jᵀr from linearized factors.
//
//   - sparse: a pose graph (6-DOF states, between factors of m = 6, J = 12) into CSR and BSR
//     (tiles 3 and 6), full and lower views; one thread per factor (AddToNormalEquations) and one
//     warp per factor (AddToNormalEquationsWarp);
//   - dense: many small systems in shared memory, one block per system (the Warp tile case);
//   - the pattern lookup (FindWriteOffsets), once per pattern.
//
// Bandwidth counts the bytes a factor must read (its Jacobian and residuals) and the H / g
// entries it adds (read + write of each accumulated float), against the copy bandwidth.

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "bench_util.h"
#include "cunlsdx/normal/assembly.cuh"

namespace {

using bench::Buffer;
using cunlsdx::normal::View;

constexpr int kDim = 6;       // state tangent size
constexpr int kM = 6;         // residuals per factor
constexpr int kJ = 2 * kDim;  // Jacobian columns per factor
constexpr int kWarpsPerBlock = 8;

/** The linearized factors: kM residuals and a row-major kM x kJ Jacobian each. */
struct Factors {
  int count;               ///< Factors.
  const float *jacobians;  ///< kM kJ floats per factor.
  const float *residuals;  ///< kM floats per factor.
  __device__ const float *Jacobian(int t) const {
    return jacobians + static_cast<size_t>(t) * kM * kJ;
  }
  __device__ const float *Residual(int t) const { return residuals + static_cast<size_t>(t) * kM; }
};

// ---------------------------------------------------------------- sparse

struct Graph {
  int num_states = 0;
  std::vector<int> item_states;  // 2 per factor
};

/** A pose graph: odometry chain plus random loop closures to nearby states. */
Graph MakeGraph(int num_states, int num_items) {
  Graph g;
  g.num_states = num_states;
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> state(0, num_states - 1), near(1, 64);
  for (int t = 0; t < num_items; ++t) {
    const int a = t < num_states - 1 ? t : state(rng);
    const int b = t < num_states - 1 ? t + 1 : std::min(num_states - 1, a + near(rng));
    g.item_states.push_back(a);
    g.item_states.push_back(b == a ? (a + 1) % num_states : b);
  }
  return g;
}

struct HostPattern {
  std::vector<int> row_offsets, col_indices;
};

/** Tile pattern (tile size s) of the graph in a view: every state's tiles x its neighbours'. */
HostPattern MakePattern(const Graph &g, int s, View view) {
  std::vector<std::set<int>> neighbours(g.num_states);
  for (int a = 0; a < g.num_states; ++a) {
    neighbours[a].insert(a);
  }
  for (size_t t = 0; t < g.item_states.size() / 2; ++t) {
    neighbours[g.item_states[2 * t]].insert(g.item_states[2 * t + 1]);
    neighbours[g.item_states[2 * t + 1]].insert(g.item_states[2 * t]);
  }
  const int tiles_per_state = kDim / s;
  HostPattern p;
  p.row_offsets.push_back(0);
  for (int a = 0; a < g.num_states; ++a) {
    for (int i = 0; i < tiles_per_state; ++i) {
      const int row = a * tiles_per_state + i;
      for (int b : neighbours[a]) {
        for (int j = 0; j < tiles_per_state; ++j) {
          const int col = b * tiles_per_state + j;
          if ((view == View::kLower && row < col) || (view == View::kUpper && row > col)) {
            continue;
          }
          p.col_indices.push_back(col);
        }
      }
      p.row_offsets.push_back(static_cast<int>(p.col_indices.size()));
    }
  }
  return p;
}

__global__ void WriteOffsetsKernel(int num_items, const int *columns, int s, const int *rows,
                                   const int *cols, int *write_offsets) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_items) {
    return;
  }
  cunlsdx::normal::FindWriteOffsets(2, columns + 2 * t, s, rows, cols, write_offsets + 4 * t);
}

__global__ void BsrThreadKernel(Factors items, const int *columns, int s, const int *rows,
                                const int *write_offsets, float *values, float *g, View view) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= items.count) {
    return;
  }
  const int dims[2] = {kDim, kDim};
  cunlsdx::normal::AddToNormalEquations<true>(
      items.Jacobian(t), items.Residual(t), kM, 2, dims,
      cunlsdx::normal::BsrStorage<int>{columns + 2 * t, 2, s, rows, write_offsets + 4 * t, values,
                                       g, view});
}

__global__ void BsrWarpKernel(Factors items, const int *columns, int s, const int *rows,
                              const int *write_offsets, float *values, float *g, View view) {
  __shared__ float stage[kWarpsPerBlock][cunlsdx::normal::WarpStageFloats(kM, kJ)];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int t = blockIdx.x * kWarpsPerBlock + warp;
  if (t >= items.count) {
    return;
  }
  const int dims[2] = {kDim, kDim};
  cunlsdx::normal::AddToNormalEquationsWarp(
      items.Jacobian(t), items.Residual(t), kM, 2, dims, stage[warp], lane,
      cunlsdx::normal::BsrStorage<int>{columns + 2 * t, 2, s, rows, write_offsets + 4 * t, values,
                                       g, view});
}

/** Reads every factor's Jacobian and residuals once (the memory floor of any assembly). */
__global__ void ReadFloorKernel(const float *data, size_t n, float *sink) {
  float acc = 0.f;
  for (size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; k < n;
       k += static_cast<size_t>(gridDim.x) * blockDim.x) {
    acc += data[k];
  }
  if (acc == 12345.f) {
    *sink = acc;
  }
}

void BenchSparse(double copy_bw) {
  const int num_states = 50000, num_items = 500000;
  const Graph graph = MakeGraph(num_states, num_items);
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::vector<float> jac(static_cast<size_t>(num_items) * kM * kJ), res(num_items * kM);
  for (float &v : jac) {
    v = u(rng);
  }
  for (float &v : res) {
    v = u(rng);
  }
  Buffer<float> d_jac(jac), d_res(res);
  std::vector<int> columns;
  for (int s : graph.item_states) {
    columns.push_back(s * kDim);
  }
  Buffer<int> d_columns(columns);
  const Factors items{num_items, d_jac.ptr, d_res.ptr};
  const int n = num_states * kDim;
  Buffer<float> d_g(n);
  const double item_bytes = 4.0 * (kM * kJ + kM);

  {
    Buffer<float> sink(1);
    const double us = bench::MedianMicroseconds(
        [&] { ReadFloorKernel<<<1024, 256>>>(d_jac.ptr, jac.size(), sink.ptr); });
    bench::Report("read_floor (Jacobians only)", us, num_items, 4.0 * jac.size(), copy_bw);
  }

  struct Case {
    const char *name;
    int s;
    View view;
  };
  for (const Case c : {Case{"csr_full", 1, View::kFull}, Case{"csr_lower", 1, View::kLower},
                       Case{"bsr3_full", 3, View::kFull}, Case{"bsr6_full", 6, View::kFull},
                       Case{"bsr6_lower", 6, View::kLower}}) {
    const HostPattern p = MakePattern(graph, c.s, c.view);
    Buffer<int> rows(p.row_offsets), cols(p.col_indices);
    Buffer<int> write_offsets(4 * static_cast<size_t>(num_items));
    Buffer<float> values(p.col_indices.size() * c.s * c.s);
    const double lookup_us = bench::MedianMicroseconds([&] {
      WriteOffsetsKernel<<<(num_items + 255) / 256, 256>>>(num_items, d_columns.ptr, c.s, rows.ptr,
                                                           cols.ptr, write_offsets.ptr);
    });
    bench::Report((std::string("pattern_lookup_") + c.name).c_str(), lookup_us, num_items,
                  4.0 * num_items * (2 + 4), copy_bw);
    // Each factor adds J² Hessian entries (both triangles; about half in a triangle view) and J
    // gradient entries: an atomic read-modify-write of 8 bytes each.
    const double adds = c.view == View::kFull ? kJ * kJ + kJ : kJ * (kJ + 1) / 2 + kJ;
    const double bytes = num_items * (item_bytes + 8.0 * adds);
    auto zero = [&] {
      CHECK_CUDA(cudaMemsetAsync(values.ptr, 0, values.count * sizeof(float)));
      CHECK_CUDA(cudaMemsetAsync(d_g.ptr, 0, d_g.count * sizeof(float)));
    };
    const double thread_us = bench::MedianMicroseconds(
        [&] {
          BsrThreadKernel<<<(num_items + 127) / 128, 128>>>(
              items, d_columns.ptr, c.s, rows.ptr, write_offsets.ptr, values.ptr, d_g.ptr, c.view);
        },
        zero);
    bench::Report((std::string("assemble_thread_") + c.name).c_str(), thread_us, num_items, bytes,
                  copy_bw);
    const std::vector<float> by_thread = values.ToHost();
    const double warp_us = bench::MedianMicroseconds(
        [&] {
          BsrWarpKernel<<<(num_items + kWarpsPerBlock - 1) / kWarpsPerBlock, 32 * kWarpsPerBlock>>>(
              items, d_columns.ptr, c.s, rows.ptr, write_offsets.ptr, values.ptr, d_g.ptr, c.view);
        },
        zero);
    bench::Report((std::string("assemble_warp_") + c.name).c_str(), warp_us, num_items, bytes,
                  copy_bw);
    const std::vector<float> by_warp = values.ToHost();
    double diff = 0.0, norm = 0.0;
    for (size_t k = 0; k < by_warp.size(); ++k) {
      diff = std::max(diff, double(std::fabs(by_warp[k] - by_thread[k])));
      norm = std::max(norm, double(std::fabs(by_thread[k])));
    }
    if (diff > 1e-4 * norm) {
      std::printf("  MISMATCH warp vs thread: %.3g (scale %.3g)\n", diff, norm);
    }
  }
}

// ---------------------------------------------------------------- dense, one block per system

constexpr int kStates = 8;                // per system (state 0 fixed)
constexpr int kN = kDim * (kStates - 1);  // unknowns per system
constexpr int kItemsPerSystem = 24;

__global__ void DenseThreadKernel(Factors items, const int *columns, float *out) {
  __shared__ float H[kN * kN], g[kN];
  for (int k = threadIdx.x; k < kN * kN; k += blockDim.x) {
    H[k] = 0.f;
  }
  for (int k = threadIdx.x; k < kN; k += blockDim.x) {
    g[k] = 0.f;
  }
  __syncthreads();
  const int dims[2] = {kDim, kDim};
  for (int k = threadIdx.x; k < kItemsPerSystem; k += blockDim.x) {
    const int t = blockIdx.x * kItemsPerSystem + k;
    cunlsdx::normal::AddToNormalEquations<true>(
        items.Jacobian(t), items.Residual(t), kM, 2, dims,
        cunlsdx::normal::DenseStorage{columns + 2 * t, H, kN, g});
  }
  __syncthreads();
  for (int k = threadIdx.x; k < kN * kN; k += blockDim.x) {
    out[blockIdx.x * kN * kN + k] = H[k];
  }
}

__global__ void DenseWarpKernel(Factors items, const int *columns, float *out) {
  __shared__ float H[kN * kN], g[kN];
  __shared__ float stage[kWarpsPerBlock][cunlsdx::normal::WarpStageFloats(kM, kJ)];
  for (int k = threadIdx.x; k < kN * kN; k += blockDim.x) {
    H[k] = 0.f;
  }
  for (int k = threadIdx.x; k < kN; k += blockDim.x) {
    g[k] = 0.f;
  }
  __syncthreads();
  const int dims[2] = {kDim, kDim};
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int k = warp; k < kItemsPerSystem; k += kWarpsPerBlock) {
    const int t = blockIdx.x * kItemsPerSystem + k;
    cunlsdx::normal::AddToNormalEquationsWarp(
        items.Jacobian(t), items.Residual(t), kM, 2, dims, stage[warp], lane,
        cunlsdx::normal::DenseStorage{columns + 2 * t, H, kN, g});
  }
  __syncthreads();
  for (int k = threadIdx.x; k < kN * kN; k += blockDim.x) {
    out[blockIdx.x * kN * kN + k] = H[k];
  }
}

void BenchDense(double copy_bw) {
  const int num_systems = 8192, num_items = num_systems * kItemsPerSystem;
  std::mt19937 rng(9);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::uniform_int_distribution<int> state(0, kStates - 1);
  std::vector<float> jac(static_cast<size_t>(num_items) * kM * kJ), res(num_items * kM);
  for (float &v : jac) {
    v = u(rng);
  }
  for (float &v : res) {
    v = u(rng);
  }
  std::vector<int> columns;
  for (int t = 0; t < num_items; ++t) {
    const int a = state(rng), b = (a + 1 + state(rng) % (kStates - 1)) % kStates;
    columns.push_back(a == 0 ? -1 : kDim * (a - 1));
    columns.push_back(b == 0 ? -1 : kDim * (b - 1));
  }
  Buffer<float> d_jac(jac), d_res(res), out(static_cast<size_t>(num_systems) * kN * kN);
  Buffer<int> d_columns(columns);
  const Factors items{num_items, d_jac.ptr, d_res.ptr};
  const double bytes = num_items * 4.0 * (kM * kJ + kM) + 4.0 * out.count;
  const double thread_us = bench::MedianMicroseconds([&] {
    DenseThreadKernel<<<num_systems, 32 * kWarpsPerBlock>>>(items, d_columns.ptr, out.ptr);
  });
  bench::Report("dense_block_thread (42 x 42, 24 items)", thread_us, num_items, bytes, copy_bw);
  const std::vector<float> by_thread = out.ToHost();
  const double warp_us = bench::MedianMicroseconds([&] {
    DenseWarpKernel<<<num_systems, 32 * kWarpsPerBlock>>>(items, d_columns.ptr, out.ptr);
  });
  bench::Report("dense_block_warp (42 x 42, 24 items)", warp_us, num_items, bytes, copy_bw);
  const std::vector<float> by_warp = out.ToHost();
  double diff = 0.0;
  for (size_t k = 0; k < by_warp.size(); ++k) {
    diff = std::max(diff, double(std::fabs(by_warp[k] - by_thread[k])));
  }
  if (diff > 1e-3) {
    std::printf("  MISMATCH warp vs thread: %.3g\n", diff);
  }
}

}  // namespace

int main() {
  const double copy_bw = bench::PrintDevice();
  BenchSparse(copy_bw);
  BenchDense(copy_bw);
  return 0;
}
