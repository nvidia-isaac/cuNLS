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

#include <stdexcept>
#include <string>

#include "cunls/common/helper.h"
#include "cunls/minimizer/factor_states.h"
#include "cunls/minimizer/problem.h"

namespace cunls {
namespace internal {
namespace {

/** Where one state batch's states live. */
struct Storage {
  const float *base;
  long long floats;  ///< count * ambient
  int ambient;
};

struct StorageTable {
  Storage batch[kMaxLocatedStateBatches];
  int num_batches;
};

__global__ void LocateKernel(size_t n, float *const *pointers,
                             const __grid_constant__ StorageTable table, int2 *out) {
  const size_t e = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (e >= n) return;
  const float *p = pointers[e];
  int2 located = make_int2(-1, -1);
  for (int k = 0; k < table.num_batches; ++k) {
    const ptrdiff_t offset = p - table.batch[k].base;
    if (offset >= 0 && offset < table.batch[k].floats) {
      located = make_int2(k, static_cast<int>(offset / table.batch[k].ambient));
      break;
    }
  }
  out[e] = located;
}

}  // namespace

std::vector<dvector<int2>> LocateFactorStates(cudaStream_t stream, const Problem &problem) {
  const auto &state_batches = problem.GetStateBatches();
  if (state_batches.size() > static_cast<size_t>(kMaxLocatedStateBatches)) {
    throw std::invalid_argument("the problem has " + std::to_string(state_batches.size()) +
                                " state batches; at most " +
                                std::to_string(kMaxLocatedStateBatches) +
                                " are supported here. Fix: merge state batches of the same type.");
  }
  StorageTable table{};
  table.num_batches = static_cast<int>(state_batches.size());
  for (size_t k = 0; k < state_batches.size(); ++k) {
    const StateBatch *batch = state_batches[k];
    table.batch[k] = {batch->StateDevicePtr(0),
                      static_cast<long long>(batch->NumActiveStates() * batch->AmbientSize()),
                      static_cast<int>(batch->AmbientSize())};
  }
  const auto &residual_batches = problem.GetResidualBatches();
  std::vector<dvector<int2>> located(residual_batches.size());
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    const FactorBatch *fb = residual_batches[i].GetFactorBatch();
    const size_t n = fb->NumActiveFactors() * fb->StateSizes().size();
    located[i].resize(n);
    if (n == 0) continue;
    constexpr int kThreads = 256;
    LocateKernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        n, problem.DeviceStatePointers(i), table, located[i].data());
    THROW_ON_CUDA_ERROR(cudaGetLastError());
  }
  return located;
}

}  // namespace internal
}  // namespace cunls
