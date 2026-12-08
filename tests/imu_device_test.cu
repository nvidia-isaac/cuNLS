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

/** @file imu_device_test.cu
 * @brief The IMU kernel itself (cunls/factor/imu_device.cuh), launched directly.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "cunls/factor/imu_device.cuh"

namespace cunls {
namespace {

namespace imu = kernels::factor::imu;

// An invalid group_size (3) writes NaN to every output instead of corrupted rows.
TEST(ImuDevice, InvalidGroupSizeWritesNan) {
  constexpr int kItems = 2;
  float *residuals = nullptr, *jacobians = nullptr;
  ASSERT_EQ(cudaMalloc(&residuals, kItems * imu::kRows * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&jacobians, kItems * imu::kRows * imu::kColumns * sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(cudaMemset(residuals, 0, kItems * imu::kRows * sizeof(float)), cudaSuccess);
  ASSERT_EQ(cudaMemset(jacobians, 0, kItems * imu::kRows * imu::kColumns * sizeof(float)),
            cudaSuccess);

  imu::ImuKernel<true><<<1, imu::kBlockSize, imu::SharedFloats(true, 32) * sizeof(float)>>>(
      nullptr, nullptr, kernels::factor::ImuParameters{}, nullptr, residuals, jacobians, kItems,
      nullptr, kItems, /*group_size=*/3);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<float> r(kItems * imu::kRows), j(kItems * imu::kRows * imu::kColumns);
  ASSERT_EQ(cudaMemcpy(r.data(), residuals, r.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(j.data(), jacobians, j.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess);
  for (float v : r) {
    EXPECT_TRUE(std::isnan(v));
  }
  for (float v : j) {
    EXPECT_TRUE(std::isnan(v));
  }
  cudaFree(residuals);
  cudaFree(jacobians);
}

}  // namespace
}  // namespace cunls
