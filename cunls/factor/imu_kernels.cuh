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

/**
 * @file imu_kernels.cuh
 * @brief Linearize IMU factors between keyframes (device part:
 * cunlsdx/factor/imu.cuh). LinearizeImu evaluates the items of `items`
 * (cunlsdx/core/items.h) on `stream` without host synchronization and returns a Status.
 *
 * Each factor reads six states, T_a (row-major 4 x 4 world_from_body SE(3) pose), v_a (3, the
 * world velocity of the IMU), b_a = [b_g; b_a] (6), then T_b, v_b, b_b at the next keyframe;
 * it has 15 rows (9 for the chain, whitened by its marginal covariance, then 6 for the bias
 * random walk) and a 15 x 30 Jacobian (tangents 6, 3, 6, 6, 3, 6). Its samples are 7 floats
 * each, (ω_x, ω_y, ω_z, a_x, a_y, a_z, Δt), in the IMU frame; factor f integrates samples
 * [offsets[f], offsets[f + 1]). A factor without duration gets all-zero rows.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "cunls/common/kernel_status.h"
#include "cunlsdx/core/items.h"
#include "cunlsdx/factor/imu.cuh"

namespace cunls {
namespace kernels {
using namespace ::cunlsdx;
namespace factor {
using namespace ::cunlsdx::factor;

/**
 * @brief Lanes per factor for LinearizeImu: enough to fill the current device when the batch
 * alone cannot (one sequential chain per thread leaves most SMs idle below ~10^4 factors), with
 * at least imu::kMinSamplesPerLane samples per lane for the typical chain. A function of the
 * batch size and the buffers only, not of the items of one call, so that item evaluations
 * match plain ones bitwise. Queries device attributes (no synchronization).
 * @param num_factors N, factors in the batch.
 * @param samples_per_factor Typical samples per factor (total samples / N).
 * @param group_size Output: a power of 2 in [1, imu::kMaxGroupSize].
 */
inline Status ImuGroupSize(size_t num_factors, size_t samples_per_factor, int *group_size) {
  if (group_size == nullptr) return Status::kInvalidValue;
  int device = 0, sms = 1;
  CUNLS_KERNELS_CUDA(cudaGetDevice(&device));
  CUNLS_KERNELS_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  const size_t target = static_cast<size_t>(sms) * imu::kTargetThreadsPerSM;
  int size = 1;
  while (size < imu::kMaxGroupSize && num_factors * size * 2 <= target &&
         static_cast<size_t>(size) * 2 * imu::kMinSamplesPerLane <= samples_per_factor) {
    size *= 2;
  }
  *group_size = size;
  return Status::kSuccess;
}

/**
 * @brief IMU factors: residuals (15 per item) and, when items.jacobians is set, Jacobians
 * (15 x 30 per item). No scratch.
 * @param samples 7 floats per sample (see the file comment).
 * @param offsets N + 1 sample offsets: factor f integrates samples [offsets[f], offsets[f + 1]).
 * @param parameters Noise densities, gravity and IMU mounting.
 * @param group_size Lanes per factor, a power of 2 up to imu::kMaxGroupSize (ImuGroupSize).
 */
inline Status LinearizeImu(const FactorItems &items, const float *samples, const int *offsets,
                           const ::cunlsdx::factor::ImuParameters &parameters, int group_size,
                           cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) return Status::kSuccess;
  if (samples == nullptr || offsets == nullptr || group_size < 1 ||
      group_size > imu::kMaxGroupSize || (group_size & (group_size - 1)) != 0) {
    return Status::kInvalidValue;
  }
  const size_t groups_per_block = imu::kBlockSize / group_size;
  const unsigned blocks = cunls::kernels::detail::GridSize(items.num_items, groups_per_block);
  if (items.jacobians != nullptr) {
    const size_t shared = imu::SharedFloats(true, group_size) * sizeof(float);
    imu::ImuKernel<true><<<blocks, imu::kBlockSize, shared, stream>>>(
        samples, offsets, parameters, items.state_pointers, items.residuals, items.jacobians,
        items.num_items, items.factor_ids, items.num_factors, group_size);
  } else {
    const size_t shared = imu::SharedFloats(false, group_size) * sizeof(float);
    imu::ImuKernel<false><<<blocks, imu::kBlockSize, shared, stream>>>(
        samples, offsets, parameters, items.state_pointers, items.residuals, nullptr,
        items.num_items, items.factor_ids, items.num_factors, group_size);
  }
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
