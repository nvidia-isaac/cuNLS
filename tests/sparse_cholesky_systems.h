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

// Test systems for the sparse Cholesky tests: block-sparse SPD matrices in CSR form (host), built
// from a block graph, plus small device helpers. Not part of the library.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace sparse_cholesky_test {

#define CHECK_CUDA(call)                                                               \
  do {                                                                                 \
    const cudaError_t _e = (call);                                                     \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

/** A block graph: block sizes and undirected edges between blocks. */
struct BlockGraph {
  std::vector<int> sizes;
  std::set<std::pair<int, int>> edges;  ///< (i, j) with i < j.
  void Add(int i, int j) {
    if (i != j) {
      edges.insert({std::min(i, j), std::max(i, j)});
    }
  }
};

inline BlockGraph Chain(int blocks, int size) {
  BlockGraph g;
  g.sizes.assign(blocks, size);
  for (int i = 0; i + 1 < blocks; ++i) {
    g.Add(i, i + 1);
  }
  return g;
}

inline BlockGraph Grid(int rows, int cols, int size) {
  BlockGraph g;
  g.sizes.assign(rows * cols, size);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      if (c + 1 < cols) {
        g.Add(r * cols + c, r * cols + c + 1);
      }
      if (r + 1 < rows) {
        g.Add(r * cols + c, (r + 1) * cols + c);
      }
    }
  }
  return g;
}

/** A chain plus random long edges with probability p per pair. */
inline BlockGraph Random(int blocks, double p, int size, unsigned seed = 1) {
  BlockGraph g = Chain(blocks, size);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int i = 0; i < blocks; ++i) {
    for (int j = i + 2; j < blocks; ++j) {
      if (u(rng) < p) {
        g.Add(i, j);
      }
    }
  }
  return g;
}

/** `copies` disconnected copies of `one` (independent subproblems). */
inline BlockGraph Replicate(const BlockGraph &one, int copies) {
  BlockGraph g;
  const int nb = static_cast<int>(one.sizes.size());
  for (int c = 0; c < copies; ++c) {
    g.sizes.insert(g.sizes.end(), one.sizes.begin(), one.sizes.end());
    for (const auto &[i, j] : one.edges) {
      g.Add(c * nb + i, c * nb + j);
    }
  }
  return g;
}

/** A symmetric matrix in CSR form (both triangles), host. */
struct HostCsr {
  int n = 0;
  std::vector<int> row_offsets{0}, col_ids;
  std::vector<float> values;
  std::vector<int> block_start{0};        ///< Per block: first row; then n.
  std::vector<int> block_adj_offsets{0};  ///< Block graph (CSR, no self loops).
  std::vector<int> block_adj;
};

/**
 * A random SPD matrix with the pattern of `g`: dense blocks on the diagonal and on every edge,
 * off-diagonal entries in [-1, 1], strictly diagonally dominant rows.
 */
inline HostCsr MakeSystem(const BlockGraph &g, unsigned seed = 7) {
  HostCsr a;
  const int nb = static_cast<int>(g.sizes.size());
  for (int b = 0; b < nb; ++b) {
    a.block_start.push_back(a.block_start.back() + g.sizes[b]);
  }
  a.n = a.block_start.back();
  std::vector<std::vector<int>> adj(nb);
  for (const auto &[i, j] : g.edges) {
    adj[i].push_back(j);
    adj[j].push_back(i);
  }
  for (int b = 0; b < nb; ++b) {
    std::sort(adj[b].begin(), adj[b].end());
    a.block_adj.insert(a.block_adj.end(), adj[b].begin(), adj[b].end());
    a.block_adj_offsets.push_back(static_cast<int>(a.block_adj.size()));
  }
  // Entry values: A(r, c) = A(c, r) from a hash of (min, max) so the matrix is symmetric.
  auto value = [seed](int r, int c) {
    const unsigned lo = static_cast<unsigned>(std::min(r, c)),
                   hi = static_cast<unsigned>(std::max(r, c));
    unsigned h = lo * 2654435761u ^ (hi + 0x9e3779b9u + seed) * 2246822519u;
    h ^= h >> 15;
    h *= 2654435761u;
    h ^= h >> 13;
    return static_cast<float>(h % 2001u) / 1000.f - 1.f;
  };
  std::vector<double> row_sum(a.n, 0.0);
  for (int b = 0; b < nb; ++b) {
    std::vector<int> nbrs = adj[b];
    nbrs.push_back(b);
    std::sort(nbrs.begin(), nbrs.end());
    for (int r = a.block_start[b]; r < a.block_start[b + 1]; ++r) {
      for (int nbk : nbrs) {
        for (int c = a.block_start[nbk]; c < a.block_start[nbk + 1]; ++c) {
          a.col_ids.push_back(c);
          const float v = r == c ? 0.f : value(r, c);
          a.values.push_back(v);
          row_sum[r] += std::fabs(v);
        }
      }
      a.row_offsets.push_back(static_cast<int>(a.col_ids.size()));
    }
  }
  for (int r = 0; r < a.n; ++r) {
    for (int e = a.row_offsets[r]; e < a.row_offsets[r + 1]; ++e) {
      if (a.col_ids[e] == r) {
        a.values[e] = static_cast<float>(row_sum[r] + 1.0);
      }
    }
  }
  return a;
}

/** |A x - b|_2 / |b|_2 (host, double; a NaN in x gives NaN, which fails any tolerance). */
inline double RelativeResidual(const HostCsr &a, const std::vector<float> &x,
                               const std::vector<float> &b) {
  double residual2 = 0.0, scale2 = 0.0;
  for (int r = 0; r < a.n; ++r) {
    double s = 0.0;
    for (int e = a.row_offsets[r]; e < a.row_offsets[r + 1]; ++e) {
      s += static_cast<double>(a.values[e]) * x[a.col_ids[e]];
    }
    residual2 += (s - b[r]) * (s - b[r]);
    scale2 += static_cast<double>(b[r]) * b[r];
  }
  return std::sqrt(residual2 / std::max(scale2, 1e-60));
}

/** A device buffer (cudaMalloc), freed on destruction. */
template <typename T>
struct DeviceBuffer {
  T *ptr = nullptr;
  size_t count = 0;
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t n) : count(n) {
    if (n > 0) {
      CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T)));
    }
  }
  explicit DeviceBuffer(const std::vector<T> &host) : DeviceBuffer(host.size()) {
    if (count > 0) {
      CHECK_CUDA(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
  }
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
  DeviceBuffer(DeviceBuffer &&other) noexcept : ptr(other.ptr), count(other.count) {
    other.ptr = nullptr;
    other.count = 0;
  }
  DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
    std::swap(ptr, other.ptr);
    std::swap(count, other.count);
    return *this;
  }
  ~DeviceBuffer() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
  std::vector<T> ToHost() const {
    std::vector<T> host(count);
    if (count > 0) {
      CHECK_CUDA(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return host;
  }
};

/** A host CSR matrix in device memory. */
struct DeviceCsr {
  DeviceBuffer<int> row_offsets, col_ids;
  DeviceBuffer<float> values;
  int n;
  int64_t nnz;
  explicit DeviceCsr(const HostCsr &a)
      : row_offsets(a.row_offsets),
        col_ids(a.col_ids),
        values(a.values),
        n(a.n),
        nnz(static_cast<int64_t>(a.col_ids.size())) {}
};

}  // namespace sparse_cholesky_test
