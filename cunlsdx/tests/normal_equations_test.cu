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

// Tests of cunlsdx/normal/assembly.cuh and the step decisions of
// cunlsdx/step/lm_gn.cuh against host references. Self-contained (no test framework):
// each test prints its name and PASS / FAIL; the exit code counts failures.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "cunlsdx/normal/assembly.cuh"
#include "cunlsdx/step/lm_gn.cuh"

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
  if (!ok) {
    ++g_failures;
  }
}

template <typename T>
T *ToDevice(const std::vector<T> &host) {
  T *ptr = nullptr;
  CHECK_CUDA(cudaMalloc(&ptr, host.size() * sizeof(T)));
  CHECK_CUDA(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return ptr;
}

template <typename T>
std::vector<T> ToHost(const T *ptr, size_t count) {
  std::vector<T> host(count);
  CHECK_CUDA(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
  return host;
}

// Factors with two states of tangent sizes 3 and 2 (J = 5), m = 4 residuals.
constexpr int kM = 4, kB = 2, kCols = 5;

/** The linearized factors of a test: kM residuals and a row-major kM x J Jacobian each. */
struct Factors {
  int count;               ///< Factors.
  const float *residuals;  ///< kM floats per factor.
  const float *jacobians;  ///< kM J floats per factor.
};

__global__ void AccumulateKernel(Factors factors, const int *columns, float *H, int ld, float *g) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= factors.count) {
    return;
  }
  const int dims[kB] = {3, 2};
  const cunlsdx::normal::DenseStorage storage{columns + kB * t, H, ld, g};
  cunlsdx::normal::AddToNormalEquations<true>(factors.jacobians + t * kM * kCols,
                                              factors.residuals + t * kM, kM, kB, dims, storage);
}

__global__ void CurvatureKernel(const float *H, int n, const float *delta, float *out) {
  const int i = threadIdx.x;
  if (i >= n) {
    return;
  }
  const cunlsdx::normal::StepCurvature c =
      cunlsdx::normal::StepCurvatureRow(H + i * n, n, delta, i);
  atomicAdd(out, c.curvature);
  atomicAdd(out + 1, c.diagonal_curvature);
}

__global__ void DecisionKernel(float *out) {
  using namespace cunlsdx::step;
  const StepTolerances tol{1e-8f, 1e-6f, 1e-7f, 1e-3f};
  // Predicted ½·4 + 0.5·2 = 3 out of cost 10, actual 10 - 8.5 = 1.5: ρ = 0.5.
  const StepDecision lm =
      ClassifyLmStepByCost(10.f, {8.5f, 0.f, 1.f, 2.f, 4.f, 0.f, 0.f}, 0.5f, tol);
  const StepDecision bad =
      ClassifyLmStepByCost(10.f, {11.f, 0.f, 1.f, 2.f, 4.f, 0.f, 0.f}, 0.5f, tol);
  const StepDecision nan =
      ClassifyLmStepByCost(10.f, {NAN, 0.f, 1.f, 2.f, 4.f, 0.f, 0.f}, 0.5f, tol);
  const StepDecision tiny =
      ClassifyLmStepByCost(10.f, {9.f, 0.f, 1e-9f, 2.f, 4.f, 0.f, 0.f}, 0.5f, tol);
  const StepDecision gn = ClassifyGnStepByCost(10.f, {12.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f}, tol);
  out[0] = lm.gain_ratio;
  out[1] = lm.rejected;
  out[2] = bad.rejected;
  out[3] = nan.rejected;
  out[4] = tiny.convergence;
  out[5] = gn.rejected;
  out[6] = gn.convergence;
  out[7] = DiagonalDampingTerm(1e-9f, 0.5f, 1e-6f);
  // A resolved reduction (2e-5 of a cost of 1, as predicted): ρ = 1, taken.
  const float cost = 1.f, change = 2e-5f;
  const StepDecision kept =
      ClassifyLmStep(cost, {cost - change, change, 1.f, 0.f, 2.f * change, 1.f, 2.f}, 0.f, tol);
  // Below the cost's resolution the gradient decides: taken iff |g|² fell.
  const float small = 1e-8f;
  const StepDecision lower_g =
      ClassifyLmStep(cost, {cost, -small, 1.f, 0.f, 2.f * small, 1.f, 0.5f}, 0.f, tol);
  const StepDecision higher_g =
      ClassifyLmStep(cost, {cost, small, 1.f, 0.f, 2.f * small, 1.f, 2.f}, 0.f, tol);
  const StepDecision gn_lower_g =
      ClassifyGnStep(cost, {cost, -small, 1.f, 0.f, 0.f, 1.f, 0.5f}, tol);
  const StepDecision nan_cost =
      ClassifyLmStep(10.f, {NAN, 1.f, 1.f, 2.f, 4.f, 1.f, 0.5f}, 0.5f, tol);
  // An uphill prediction: rejected even though actual / predicted is positive.
  const StepDecision uphill =
      ClassifyLmStep(10.f, {11.f, -1.f, 1.f, 0.f, -2.f, 1.f, 0.5f}, 0.f, tol);
  out[8] = kept.rejected;
  out[9] = kept.gain_ratio;
  out[10] = lower_g.rejected;
  out[11] = higher_g.rejected;
  out[12] = gn_lower_g.rejected;
  out[13] = nan_cost.rejected;
  out[14] = uphill.rejected + 2 * uphill.convergence;
}

void TestDenseAccumulation() {
  // 200 factors over 30 states; state 0 is fixed (no columns).
  const int num_states = 30, num_items = 200;
  const int dims[kB] = {3, 2};
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::uniform_int_distribution<int> pick(0, num_states - 1);
  // Every state has 3 columns in the system (a 2-tangent state uses the first 2).
  const int n = 3 * (num_states - 1);
  auto column = [](int state) { return state == 0 ? -1 : 3 * (state - 1); };

  std::vector<int> item_states(kB * num_items), columns(kB * num_items);
  std::vector<float> jac(num_items * kM * kCols), res(num_items * kM);
  for (int t = 0; t < num_items; ++t) {
    for (int b = 0; b < kB; ++b) {
      item_states[kB * t + b] = pick(rng);
      columns[kB * t + b] = column(item_states[kB * t + b]);
    }
  }
  for (float &v : jac) {
    v = u(rng);
  }
  for (float &v : res) {
    v = u(rng);
  }

  // Host reference.
  std::vector<double> H(n * n, 0.0), g(n, 0.0);
  for (int t = 0; t < num_items; ++t) {
    std::vector<int> global(kCols);
    for (int b = 0, c = 0; b < kB; ++b) {
      for (int k = 0; k < dims[b]; ++k, ++c) {
        global[c] = columns[kB * t + b] < 0 ? -1 : columns[kB * t + b] + k;
      }
    }
    const float *J = jac.data() + t * kM * kCols;
    const float *r = res.data() + t * kM;
    for (int i = 0; i < kCols; ++i) {
      if (global[i] < 0) {
        continue;
      }
      for (int k = 0; k < kM; ++k) {
        g[global[i]] += double(J[k * kCols + i]) * r[k];
      }
      for (int j = 0; j < kCols; ++j) {
        if (global[j] < 0) {
          continue;
        }
        for (int k = 0; k < kM; ++k) {
          H[global[i] * n + global[j]] += double(J[k * kCols + i]) * J[k * kCols + j];
        }
      }
    }
  }

  float *d_jac = ToDevice(jac), *d_res = ToDevice(res);
  int *d_columns = ToDevice(columns);
  float *d_H = ToDevice(std::vector<float>(n * n, 0.f)),
        *d_g = ToDevice(std::vector<float>(n, 0.f));
  const Factors factors{num_items, d_res, d_jac};
  AccumulateKernel<<<(num_items + 63) / 64, 64>>>(factors, d_columns, d_H, n, d_g);
  CHECK_CUDA(cudaDeviceSynchronize());
  const std::vector<float> h_H = ToHost(d_H, n * n), h_g = ToHost(d_g, n);

  // Entry by entry: a NaN entry fails its comparison.
  bool matches = true;
  for (int i = 0; i < n * n; ++i) {
    matches &= std::fabs(h_H[i] - H[i]) < 1e-4;
  }
  for (int i = 0; i < n; ++i) {
    matches &= std::fabs(h_g[i] - g[i]) < 1e-4;
  }
  // Both triangles hold the same sums, added in a different order by the atomics.
  bool symmetric = true;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < i; ++j) {
      symmetric &= std::fabs(h_H[i * n + j] - h_H[j * n + i]) < 1e-5f;
    }
  }
  Report("dense_accumulation_matches_host", matches);
  Report("dense_accumulation_is_symmetric", symmetric);

  // Curvature terms δᵀHδ and δᵀ diag(H) δ.
  std::vector<float> delta(n);
  for (float &v : delta) {
    v = u(rng);
  }
  double dHd = 0.0, dDd = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      dHd += delta[i] * double(h_H[i * n + j]) * delta[j];
    }
    dDd += double(delta[i]) * delta[i] * h_H[i * n + i];
  }
  float *d_delta = ToDevice(delta), *d_out = ToDevice(std::vector<float>(2, 0.f));
  CurvatureKernel<<<1, 128>>>(d_H, n, d_delta, d_out);
  const std::vector<float> curvature = ToHost(d_out, 2);
  Report("curvature_rows_sum_to_quadratic_forms",
         std::fabs(curvature[0] - dHd) < 1e-3 * std::fabs(dHd) &&
             std::fabs(curvature[1] - dDd) < 1e-3 * std::fabs(dDd));

  for (void *p : {(void *)d_jac, (void *)d_res, (void *)d_columns, (void *)d_H, (void *)d_g,
                  (void *)d_delta, (void *)d_out}) {
    CHECK_CUDA(cudaFree(p));
  }
}

void TestStepDecisions() {
  float *d_out = ToDevice(std::vector<float>(15, 0.f));
  DecisionKernel<<<1, 1>>>(d_out);
  const std::vector<float> o = ToHost(d_out, 15);
  using namespace cunlsdx::step;
  Report("lm_quality_is_actual_over_predicted", std::fabs(o[0] - 0.5f) < 1e-6f && o[1] == 0.f);
  Report("lm_rejects_a_cost_increase_and_nan", o[2] == 1.f && o[3] == 1.f);
  Report("lm_converges_on_a_tiny_step", o[4] == kStateTolerance);
  Report("gn_rejects_and_converges_without_decrease", o[5] == 1.f && o[6] == kNoCostDecrease);
  Report("damping_floors_the_diagonal", std::fabs(o[7] - 0.5e-6f) < 1e-12f);
  Report("reduction_is_exact_when_resolved", o[8] == 0.f && std::fabs(o[9] - 1.f) < 1e-6f);
  Report("below_resolution_the_gradient_decides", o[10] == 0.f && o[11] == 1.f && o[12] == 0.f);
  Report("reduction_rejects_a_nan_cost_and_an_uphill_prediction", o[13] == 1.f && o[14] == 1.f);
  CHECK_CUDA(cudaFree(d_out));
}

// ---- Sparse storages: CSR and BSR in every view, against a dense host reference. ----

using cunlsdx::normal::View;

/** A problem of states with tangent 6 or 3 (columns aligned to 3), two of them fixed. */
struct StorageProblem {
  std::vector<int> dim, column;  // per state; column -1: fixed
  int n = 0;                     // free unknowns
  // Two factor batches (one Jacobian width each): slot dims {6, 3} and {3, 3}.
  struct Batch {
    int dims[2];
    std::vector<int> states;  // 2 per factor
    std::vector<float> jac, res;
  } batches[2];
};

StorageProblem MakeStorageProblem() {
  StorageProblem p;
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  const int num_states = 24;
  for (int s = 0; s < num_states; ++s) {
    p.dim.push_back(s % 3 == 0 ? 6 : 3);
    const bool fixed = s == 0 || s == 1;
    p.column.push_back(fixed ? -1 : p.n);
    if (!fixed) {
      p.n += p.dim[s];
    }
  }
  std::vector<int> six, three;
  for (int s = 0; s < num_states; ++s) {
    (p.dim[s] == 6 ? six : three).push_back(s);
  }
  const int m = kM;
  for (int k = 0; k < 2; ++k) {
    StorageProblem::Batch &b = p.batches[k];
    b.dims[0] = k == 0 ? 6 : 3;
    b.dims[1] = 3;
    const std::vector<int> &first = k == 0 ? six : three;
    std::uniform_int_distribution<int> pick_first(0, static_cast<int>(first.size()) - 1);
    std::uniform_int_distribution<int> pick_three(0, static_cast<int>(three.size()) - 1);
    for (int t = 0; t < 60; ++t) {
      const int a = first[pick_first(rng)];
      // Every 7th factor of the 3 + 3 batch puts one state in both slots.
      const int c = (k == 1 && t % 7 == 0) ? a : three[pick_three(rng)];
      b.states.push_back(a);
      b.states.push_back(c);
    }
    const int cols = b.dims[0] + b.dims[1];
    b.jac.resize(b.states.size() / 2 * m * cols);
    b.res.resize(b.states.size() / 2 * m);
    for (float &v : b.jac) {
      v = u(rng);
    }
    for (float &v : b.res) {
      v = u(rng);
    }
  }
  return p;
}

/** Dense reference H (n x n, both triangles) and g. */
void Reference(const StorageProblem &p, std::vector<double> &H, std::vector<double> &g) {
  H.assign(static_cast<size_t>(p.n) * p.n, 0.0);
  g.assign(p.n, 0.0);
  for (const StorageProblem::Batch &b : p.batches) {
    const int cols = b.dims[0] + b.dims[1];
    for (size_t t = 0; t < b.states.size() / 2; ++t) {
      std::vector<int> global(cols);
      for (int slot = 0, c = 0; slot < 2; ++slot) {
        const int col = p.column[b.states[2 * t + slot]];
        for (int k = 0; k < b.dims[slot]; ++k, ++c) {
          global[c] = col < 0 ? -1 : col + k;
        }
      }
      const float *J = b.jac.data() + t * kM * cols;
      const float *r = b.res.data() + t * kM;
      for (int i = 0; i < cols; ++i) {
        if (global[i] < 0) {
          continue;
        }
        for (int k = 0; k < kM; ++k) {
          g[global[i]] += double(J[k * cols + i]) * r[k];
        }
        for (int j = 0; j < cols; ++j) {
          if (global[j] < 0) {
            continue;
          }
          for (int k = 0; k < kM; ++k) {
            H[global[i] * p.n + global[j]] += double(J[k * cols + i]) * J[k * cols + j];
          }
        }
      }
    }
  }
}

/** A sorted tile pattern (tile size s) of the problem's state graph, in a view. */
struct Pattern {
  std::vector<int> row_offsets, col_indices;
};

Pattern MakePattern(const StorageProblem &p, int s, View view) {
  const int tiles = p.n / s;
  std::vector<std::set<int>> rows(tiles);
  auto connect = [&](int a, int b) {
    if (p.column[a] < 0 || p.column[b] < 0) {
      return;
    }
    for (int i = 0; i < p.dim[a] / s; ++i) {
      for (int j = 0; j < p.dim[b] / s; ++j) {
        const int r = p.column[a] / s + i, c = p.column[b] / s + j;
        if ((view == View::kLower && r < c) || (view == View::kUpper && r > c)) {
          continue;
        }
        rows[r].insert(c);
      }
    }
  };
  for (size_t a = 0; a < p.dim.size(); ++a) {
    connect(a, a);
  }
  for (const StorageProblem::Batch &b : p.batches) {
    for (size_t t = 0; t < b.states.size() / 2; ++t) {
      connect(b.states[2 * t], b.states[2 * t + 1]);
      connect(b.states[2 * t + 1], b.states[2 * t]);
    }
  }
  Pattern pattern;
  pattern.row_offsets.push_back(0);
  for (const std::set<int> &row : rows) {
    pattern.col_indices.insert(pattern.col_indices.end(), row.begin(), row.end());
    pattern.row_offsets.push_back(static_cast<int>(pattern.col_indices.size()));
  }
  return pattern;
}

/**
 * Adds every factor to a storage: one thread per factor (kWarp false) or one warp per factor. The
 * sparse storages (s > 0) first find the factor's write offsets in the pattern.
 */
template <bool kWarp>
__global__ void StorageKernel(Factors factors, const int *item_columns, int d0, int d1, int s,
                              const int *row_offsets, const int *col_indices, float *values, int n,
                              float *g, View view) {
  __shared__ float stage[4][cunlsdx::normal::WarpStageFloats(kM, 9)];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int t = kWarp ? blockIdx.x * 4 + warp : blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= factors.count) {
    return;
  }
  const int dims[2] = {d0, d1};
  const int *columns = item_columns + 2 * t;
  const float *jacobian = factors.jacobians + t * kM * (d0 + d1);
  const float *residual = factors.residuals + t * kM;
  int write_offsets[4];
  auto run = [&](const auto &storage) {
    if constexpr (kWarp) {
      cunlsdx::normal::AddToNormalEquationsWarp(jacobian, residual, kM, 2, dims, stage[warp], lane,
                                                storage);
    } else {
      cunlsdx::normal::AddToNormalEquations<true>(jacobian, residual, kM, 2, dims, storage);
    }
  };
  if (s == 0) {
    run(cunlsdx::normal::DenseStorage{columns, values, n, g, view});
    return;
  }
  cunlsdx::normal::FindWriteOffsets(2, columns, s, row_offsets, col_indices, write_offsets);
  if (s == 1) {
    run(cunlsdx::normal::CsrStorage(columns, 2, row_offsets, write_offsets, values, g, view));
  } else {
    run(cunlsdx::normal::BsrStorage<int>{columns, 2, s, row_offsets, write_offsets, values, g,
                                         view});
  }
}

/** Runs both batches into one storage (s = 0: dense) and expands it to dense n x n. */
void Assemble(const StorageProblem &p, int s, View view, bool warp, std::vector<float> &H,
              std::vector<float> &g) {
  const int n = p.n;
  Pattern pattern;
  int *d_rows = nullptr, *d_cols = nullptr;
  size_t num_values = static_cast<size_t>(n) * n;
  if (s > 0) {
    pattern = MakePattern(p, s, view);
    d_rows = ToDevice(pattern.row_offsets);
    d_cols = ToDevice(pattern.col_indices);
    num_values = pattern.col_indices.size() * s * s;
  }
  float *d_values = ToDevice(std::vector<float>(num_values, 0.f));
  float *d_g = ToDevice(std::vector<float>(n, 0.f));
  std::vector<void *> buffers;
  for (const StorageProblem::Batch &b : p.batches) {
    std::vector<int> item_columns;
    for (int state : b.states) {
      item_columns.push_back(p.column[state]);
    }
    float *d_jac = ToDevice(b.jac), *d_res = ToDevice(b.res);
    int *d_item_columns = ToDevice(item_columns);
    const Factors factors{static_cast<int>(b.states.size() / 2), d_res, d_jac};
    if (warp) {
      StorageKernel<true><<<(factors.count + 3) / 4, 128>>>(
          factors, d_item_columns, b.dims[0], b.dims[1], s, d_rows, d_cols, d_values, n, d_g, view);
    } else {
      StorageKernel<false><<<1, 64>>>(factors, d_item_columns, b.dims[0], b.dims[1], s, d_rows,
                                      d_cols, d_values, n, d_g, view);
    }
    buffers.insert(buffers.end(), {(void *)d_jac, (void *)d_res, (void *)d_item_columns});
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  const std::vector<float> values = ToHost(d_values, num_values);
  g = ToHost(d_g, n);
  if (s == 0) {
    H = values;
  } else {
    H.assign(static_cast<size_t>(n) * n, 0.f);
    for (int r = 0; r < n / s; ++r) {
      for (int k = pattern.row_offsets[r]; k < pattern.row_offsets[r + 1]; ++k) {
        const int c = pattern.col_indices[k];
        for (int i = 0; i < s; ++i) {
          for (int j = 0; j < s; ++j) {
            H[(r * s + i) * n + c * s + j] = values[(static_cast<size_t>(k) * s + i) * s + j];
          }
        }
      }
    }
  }
  buffers.insert(buffers.end(), {(void *)d_values, (void *)d_g, (void *)d_rows, (void *)d_cols});
  for (void *ptr : buffers) {
    CHECK_CUDA(cudaFree(ptr));
  }
}

void TestStorages() {
  const StorageProblem p = MakeStorageProblem();
  std::vector<double> H_ref, g_ref;
  Reference(p, H_ref, g_ref);
  const int n = p.n;
  struct Case {
    const char *name;
    int s;  // 0: dense, 1: CSR, 3: BSR with 3 x 3 tiles
  };
  for (const Case c : {Case{"dense", 0}, Case{"csr", 1}, Case{"bsr3", 3}}) {
    for (const View view : {View::kFull, View::kLower, View::kUpper}) {
      for (const bool warp : {false, true}) {
        std::vector<float> H, g;
        Assemble(p, c.s, view, warp, H, g);
        // The entries the view keeps: by entry for dense and CSR, by tile for BSR.
        const int tile = c.s > 1 ? c.s : 1;
        // Entry by entry (a NaN entry fails its comparison); the largest error for the report.
        bool matches = true;
        double err = 0.0;
        auto compare = [&](double e) {
          matches &= e < 1e-4;
          err = std::fmax(err, e);
        };
        for (int r = 0; r < n; ++r) {
          for (int col = 0; col < n; ++col) {
            const int tr = r / tile, tc = col / tile;
            const bool kept = view == View::kFull || (view == View::kLower && tr >= tc) ||
                              (view == View::kUpper && tr <= tc);
            const double expected = kept ? H_ref[r * n + col] : 0.0;
            compare(std::fabs(H[r * n + col] - expected));
          }
          compare(std::fabs(g[r] - g_ref[r]));
        }
        const char *view_name = view == View::kFull    ? "full"
                                : view == View::kLower ? "lower"
                                                       : "upper";
        const std::string name =
            std::string(c.name) + "_" + view_name + (warp ? "_warp" : "_thread") + "_matches_host";
        Report(name.c_str(), matches);
        if (!matches) {
          std::printf("    max error %.3g\n", err);
        }
      }
    }
  }
}

}  // namespace

int main() {
  TestDenseAccumulation();
  TestStepDecisions();
  TestStorages();
  std::printf("%d failure(s)\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
