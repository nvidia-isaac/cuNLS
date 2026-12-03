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

#include "cunls/linear_solver/stage_layout.h"

#include <algorithm>
#include <cstdint>

#include "cunls/common/helper.h"
#include "cunls/minimizer/problem.h"

namespace cunls {
namespace {

template <typename T>
std::vector<T> Download(const T *device, size_t n) {
  std::vector<T> host(n);
  if (n > 0) {
    THROW_ON_CUDA_ERROR(cudaMemcpy(host.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
  return host;
}

}  // namespace

std::string StageLayout::Build(cudaStream_t stream, const Problem &problem, size_t num_columns,
                               int max_stage_size, StageLayout *layout) {
  const auto &batches = problem.GetStateBatches();
  const auto &stage_ids = problem.StateStages();
  const auto &problem_ids = problem.StateProblemIds();
  if (stage_ids.size() != batches.size()) {
    return "the problem has no state stages (Problem::SetStateStages)";
  }
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  // The free unknowns in the order of the normal equations: state batches in
  // order, their non-constant states in order, tangent components.
  struct Unknown {
    int problem, stage, offset;
  };
  std::vector<Unknown> unknowns;
  unknowns.reserve(num_columns);
  const int P = static_cast<int>(problem.NumProblems());
  std::vector<std::vector<int>> sizes(P);  // [p][k]
  for (size_t b = 0; b < batches.size(); ++b) {
    const StateBatch *batch = batches[b];
    const size_t n = batch->NumActiveStates();
    const int tangent = static_cast<int>(batch->TangentSize());
    std::vector<char> constant(n, 0);
    for (int id : Download(batch->ConstStateIds(), batch->NumConstStates())) {
      if (id >= 0 && static_cast<size_t>(id) < n) constant[id] = 1;
    }
    const std::vector<int> stages = Download(stage_ids[b], n);
    const std::vector<int> ids =
        problem_ids.size() == batches.size() ? Download(problem_ids[b], n) : std::vector<int>(n, 0);
    for (size_t s = 0; s < n; ++s) {
      if (constant[s]) continue;
      const int p = ids[s], k = stages[s];
      if (p < 0 || p >= P || k < 0) {
        return "invalid subproblem id or stage of state " + std::to_string(s) + " of state batch " +
               std::to_string(b);
      }
      if (static_cast<int>(sizes[p].size()) <= k) sizes[p].resize(k + 1, 0);
      for (int c = 0; c < tangent; ++c) unknowns.push_back({p, k, sizes[p][k]++});
    }
  }
  if (unknowns.size() != num_columns) {
    return "the unknowns of the problem do not match the system's columns";
  }
  int K = 1, m = 1;
  for (const auto &s : sizes) {
    K = std::max(K, static_cast<int>(s.size()));
    for (int v : s) m = std::max(m, v);
  }
  if (m > max_stage_size) {
    return "a stage has " + std::to_string(m) + " unknowns; at most " +
           std::to_string(max_stage_size) + " are supported";
  }
  if (2 * static_cast<size_t>(P) * K * m * m > static_cast<size_t>(INT32_MAX)) {
    return "the stage blocks exceed 2^31 floats";
  }
  layout->num_problems = P;
  layout->num_stages = K;
  layout->stage_size = m;
  layout->stage_sizes.assign(static_cast<size_t>(P) * K, 0);
  for (int p = 0; p < P; ++p) {
    for (size_t k = 0; k < sizes[p].size(); ++k) layout->stage_sizes[p * K + k] = sizes[p][k];
  }
  layout->column_slot.resize(num_columns);
  for (size_t c = 0; c < num_columns; ++c) {
    const Unknown &u = unknowns[c];
    layout->column_slot[c] = (u.problem * K + u.stage) * m + u.offset;
  }
  return "";
}

}  // namespace cunls
