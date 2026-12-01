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
 * @file kernel_status.h
 * @brief Status codes of cuNLS's kernel launchers (the *_kernels.cuh headers and the sparse
 * Cholesky), and their CUDA helpers. Launchers return a Status instead of throwing; the
 * FactorBatch, StateBatch and solver classes turn it into an exception (THROW_ON_KERNEL_ERROR).
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace cunls {
namespace kernels {

/** @brief Outcome of a kernel launcher. Device failures (a non-positive pivot) are device flags. */
enum class Status : int {
  kSuccess = 0,            ///< Done (or enqueued on the stream).
  kInvalidValue = 1,       ///< An argument is wrong: null pointer, size mismatch.
  kWorkspaceTooSmall = 2,  ///< The workspace is smaller than the plan needs.
  kCudaError = 3,          ///< A CUDA call failed; cudaGetLastError() has the reason.
};

/** @brief A short English description of a status. */
inline const char *StatusString(Status status) {
  switch (status) {
    case Status::kSuccess:
      return "success";
    case Status::kInvalidValue:
      return "invalid value";
    case Status::kWorkspaceTooSmall:
      return "workspace too small";
    case Status::kCudaError:
      return "CUDA error";
  }
  return "unknown status";
}

}  // namespace kernels
}  // namespace cunls

namespace cunls {
namespace kernels {
namespace detail {

/** @brief Blocks of `threads` threads covering `count` items. */
inline unsigned GridSize(size_t count, size_t threads) {
  return static_cast<unsigned>((count + threads - 1) / threads);
}

/** @brief kCudaError if a CUDA call failed, else kSuccess. */
inline Status Check(cudaError_t error) {
  return error == cudaSuccess ? Status::kSuccess : Status::kCudaError;
}

}  // namespace detail
}  // namespace kernels
}  // namespace cunls

/** Returns the status of `call` from the enclosing function unless it is kSuccess. */
#define CUNLS_KERNELS_RETURN_IF_ERROR(call)                          \
  do {                                                               \
    const cunls::kernels::Status _status = (call);                   \
    if (_status != cunls::kernels::Status::kSuccess) return _status; \
  } while (0)

/** Returns kCudaError from the enclosing function if the CUDA call fails. */
#define CUNLS_KERNELS_CUDA(call) CUNLS_KERNELS_RETURN_IF_ERROR(cunls::kernels::detail::Check(call))
