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
 * @file memory.cuh
 * @brief Memory helpers of the factor kernels: 16-float vector loads and stores, a
 * barrier that keeps loads together, and coalesced warp row stores. Device code only:
 * compiles with NVRTC.
 */

#pragma once

namespace cunlsdx {

/**
 * *p through the read-only data cache (__ldg) when p points to global memory, else a plain load.
 * Device functions take their inputs in any memory (registers, local, shared or global), and
 * __ldg on a non-global address is an error (CUDA error 717), so every read-only load goes
 * through this.
 *
 * The address-space test costs up to ~20% in latency-bound kernels. An engine whose every input
 * pointer is global memory defines CUNLSDX_INPUTS_IN_GLOBAL_MEMORY (cuNLS does) and gets plain
 * __ldg.
 */
template <typename T>
__device__ __forceinline__ T LoadReadOnly(const T *p) {
#if defined(CUNLSDX_INPUTS_IN_GLOBAL_MEMORY)
  return __ldg(p);
#else
  return __isGlobal(p) ? __ldg(p) : *p;
#endif
}

/**
 * Loads a 4x4 (16-float) matrix: four 16-byte vector loads when `p` is 16-byte
 * aligned (always true for cudaMalloc'd batches of 16-float blocks), scalar
 * loads otherwise. Memory-bound kernels issue 4x fewer load instructions.
 */
__device__ __forceinline__ void Load16(const float *__restrict__ p, float (&v)[16]) {
  if ((reinterpret_cast<unsigned long long>(p) & 15u) == 0) {
    const float4 *q = reinterpret_cast<const float4 *>(p);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float4 a = LoadReadOnly(q + k);
      v[4 * k + 0] = a.x;
      v[4 * k + 1] = a.y;
      v[4 * k + 2] = a.z;
      v[4 * k + 3] = a.w;
    }
  } else {
#pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = p[k];
  }
}

/** Stores a 4x4 matrix; vector stores when `p` is 16-byte aligned (see Load16). */
__device__ __forceinline__ void Store16(float *__restrict__ p, const float (&v)[16]) {
  if ((reinterpret_cast<unsigned long long>(p) & 15u) == 0) {
    float4 *q = reinterpret_cast<float4 *>(p);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      q[k] = make_float4(v[4 * k + 0], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 16; ++k) p[k] = v[k];
  }
}

/**
 * Makes every value in `v` available before this point. Kernels that load a
 * measurement and a state and then branch (e.g. the rarely taken slow path of
 * __frcp_rn or a singularity check) call it after issuing all their loads:
 * otherwise the compiler may sink part of the loads past the branch, turning one
 * memory round trip per thread into two. Emits no instruction.
 */
template <int N>
__device__ __forceinline__ void LoadsBarrier(const float (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) {
    asm volatile("" ::"f"(v[i]));
  }
}

/**
 * Writes one row of n values per item for a warp's `count` items: each lane
 * stages its item's row (rows kRowStride floats apart in `stage`, kMaxColumns
 * >= n), then the warp stores the rows of consecutive items (contiguous runs of
 * n floats, `item_stride` apart) with consecutive lanes on consecutive
 * addresses.
 */
template <int kMaxColumns, int kRowStride>
__device__ __forceinline__ void WriteWarpRows(float *stage, int lane, const float *values, int n,
                                              int count, float *dst, size_t item_stride) {
#pragma unroll
  for (int c = 0; c < kMaxColumns; ++c) {
    if (c < n) stage[lane * kRowStride + c] = values[c];
  }
  __syncwarp();
  for (int k = lane; k < count * n; k += 32) {
    const int item = k / n, c = k % n;
    dst[item * item_stride + c] = stage[item * kRowStride + c];
  }
  __syncwarp();
}

}  // namespace cunlsdx
