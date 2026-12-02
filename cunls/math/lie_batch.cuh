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
 * @file lie_batch.cuh
 * @brief Batched Lie-group maps over arrays of elements (one thread per element):
 * Log / Exp and the Jacobians of SO(2/3), SE(2/3), Sim(2/3) and SL(4). Each function launches
 * one kernel on `stream` (asynchronous) over `size` elements and returns a Status. Inputs and
 * outputs are device arrays; element i starts at `i * *_stride` floats; matrices are row-major
 * with rows `*_pitch` floats apart. Tangent layouts: SO(2) [theta], SE(2) [v_x, v_y, theta],
 * SO(3) [phi], SE(3) [phi, rho], Sim(2) [u, theta, lambda], Sim(3) [w, u, lambda].
 *
 * The per-element math is in cunlsdx/lie/lie.cuh (device part).
 */

#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

#include "cunls/common/kernel_status.h"
#include "cunlsdx/lie/lie.cuh"

namespace cunls {
namespace kernels {
using namespace ::cunlsdx;
namespace lie_batch {

// ============================================================================================
// SO(2), SE(2), SO(3), SE(3)
// ============================================================================================

namespace so_se {

constexpr size_t block_size = 256;  ///< Default thread block size for CUDA kernels.

//-------------------------------- KERNELS --------------------------------

/**
 * @brief CUDA kernel to compute the SO(3) logarithm map for a batch of
 * rotations.
 *
 * Each thread maps one 3x3 rotation matrix to a 3D twist vector.
 *
 * @param rotation_matrix Input rotation matrices (3x3, device pointer).
 * @param rotation_pitch Pitch (stride between rows) of each rotation matrix.
 * @param rotation_stride Stride between consecutive rotation matrices.
 * @param twist_stride Stride between consecutive output twist vectors.
 * @param size Number of rotation matrices to process.
 * @param twist Output twist vectors (3D, device pointer).
 */
template <int kUnused = 0>
__global__ void log_so3_kernel(const float *rotation_matrix, const size_t rotation_pitch,
                               const size_t rotation_stride, const size_t twist_stride, size_t size,
                               float *twist) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= size) {
    return;
  }

  float *twist_ptr = twist + tid * twist_stride;
  const float *rotation_matrix_ptr = rotation_matrix + tid * rotation_stride;

  ::cunlsdx::lie::SO3Log(rotation_matrix_ptr, rotation_pitch, twist_ptr);
}

/**
 * @brief CUDA kernel to compute the SE(3) exponential map for a batch of
 * twists.
 *
 * Each thread maps one 6D twist vector xi = [phi, rho] to a 4x4 homogeneous
 * transformation matrix T using the SO(3) left Jacobian for the translation
 * part.
 *
 * @param twist Input twist vectors (6D, device pointer).
 * @param twist_stride Stride between consecutive twist vectors.
 * @param transform Output transformation matrices (4x4, device pointer).
 * @param transform_pitch Pitch (stride between rows) of each transform matrix.
 * @param transform_stride Stride between consecutive transform matrices.
 * @param size Number of twist vectors to process.
 */
template <int kUnused = 0>
__global__ void exp_se3_kernel(const float *twist, const size_t twist_stride, float *transform,
                               const size_t transform_pitch, const size_t transform_stride,
                               size_t size) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= size) {
    return;
  }
  float xi[6];  // copied first: twist and transform may alias
  memcpy(xi, twist + tid * twist_stride, 6 * sizeof(float));
  ::cunlsdx::lie::SE3Exp(xi, transform + tid * transform_stride, transform_pitch);
}

/**
 * @brief CUDA kernel to compute the inverse right Jacobian of SO(3):
 * J_r^{-1}(phi) = J_l^{-1}(-phi).
 *
 * @param twist Input twist vectors (3D, device pointer).
 * @param twist_stride Stride between consecutive twist vectors.
 * @param jacobian_inv Output inverse Jacobian matrices (3x3, device pointer).
 * @param jacobian_inv_pitch Pitch (stride between rows) of each inverse
 * Jacobian matrix.
 * @param jacobian_inv_stride Stride between consecutive inverse Jacobian
 * matrices.
 * @param size Number of twist vectors to process.
 */
template <int kUnused = 0>
__global__ void __launch_bounds__(256, 4)
    jacobian_right_inverse_so3_kernel(const float *twist, const size_t twist_stride,
                                      float *jacobian_inv, const size_t jacobian_inv_pitch,
                                      const size_t jacobian_inv_stride, size_t size) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= size) {
    return;
  }

  float *jacobian_inv_ptr = jacobian_inv + tid * jacobian_inv_stride;
  const float *twist_ptr = twist + tid * twist_stride;
  const float temp[3] = {-twist_ptr[0], -twist_ptr[1], -twist_ptr[2]};
  ::cunlsdx::lie::SO3LeftJacobianInverse(temp, jacobian_inv_ptr, jacobian_inv_pitch);
}

/**
 * @brief CUDA kernel to compute the SE(3) logarithm map for a batch of
 * transforms.
 *
 * Each thread maps one 4x4 homogeneous transformation matrix T to a 6D twist
 * vector xi = [phi, rho] by computing Log(R) for the rotation part and applying
 * the inverse left Jacobian to the translation part.
 *
 * @param transform Input transformation matrices (4x4, device pointer).
 * @param transform_pitch Pitch (stride between rows) of each transform matrix.
 * @param transform_stride Stride between consecutive transform matrices.
 * @param twist_stride Stride between consecutive output twist vectors.
 * @param size Number of transforms to process.
 * @param twist Output twist vectors (6D, device pointer).
 */
template <int kUnused = 0>
__global__ void log_se3_kernel(const float *transform, const size_t transform_pitch,
                               const size_t transform_stride, const size_t twist_stride,
                               size_t size, float *twist) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= size) {
    return;
  }
  float xi[6];  // written last: twist and transform may alias
  ::cunlsdx::lie::SE3Log(transform + tid * transform_stride, transform_pitch, xi);
  memcpy(twist + tid * twist_stride, xi, 6 * sizeof(float));
}

/**
 * @brief CUDA kernel to compute the left Jacobian J_l(xi) of SE(3): a 6x6
 * matrix with structure [J_l(phi), 0; Q(xi), J_l(phi)].
 *
 * @param twist Input twist vectors (6D, device pointer).
 * @param twist_stride Stride between consecutive twist vectors.
 * @param jacobian Output Jacobian matrices (6x6, device pointer).
 * @param jacobian_pitch Pitch (stride between rows) of each Jacobian matrix.
 * @param jacobian_stride Stride between consecutive Jacobian matrices.
 * @param size Number of twist vectors to process.
 */
template <int kUnused = 0>
__global__ void jacobian_left_se3_kernel(const float *twist, const size_t twist_stride,
                                         float *jacobian, const size_t jacobian_pitch,
                                         const size_t jacobian_stride, size_t size) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= size) {
    return;
  }
  float xi[6];
#pragma unroll
  for (int i = 0; i < 6; i++) xi[i] = twist[tid * twist_stride + i];
  ::cunlsdx::lie::SE3LeftJacobian(xi, jacobian + tid * jacobian_stride, jacobian_pitch);
}

/**
 * @brief CUDA kernel to compute the inverse right Jacobian of SE(3),
 * J_r^{-1}(xi) = J_l^{-1}(-xi), for a batch of 6D twist vectors
 * (::cunlsdx::lie::SE3LeftJacobianInverse):
 *   [ J_l^{-1}(phi)                          |      0          ]
 *   [ -J_l^{-1}(phi) @ Q(xi) @ J_l^{-1}(phi)| J_l^{-1}(phi)  ]
 * evaluated at -xi.
 */
constexpr size_t se3_jac_inv_block_size = 128;  ///< Block size for SE(3) inverse Jacobian kernel
                                                ///< (tuned for register pressure).

template <int kUnused = 0>
__global__ void __launch_bounds__(128, 4)
    jacobian_right_inverse_se3_kernel(const float *__restrict__ twist, const size_t twist_stride,
                                      float *__restrict__ jacobian, const size_t jacobian_pitch,
                                      const size_t jacobian_stride, size_t size) {
  const int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= size) {
    return;
  }
  float xi[6];
#pragma unroll
  for (int i = 0; i < 6; i++) xi[i] = -twist[tid * twist_stride + i];
  ::cunlsdx::lie::SE3LeftJacobianInverse(xi, jacobian + tid * jacobian_stride, jacobian_pitch);
}

//-------------------------------- FUNCTIONS --------------------------------

/** @copydoc ComputeLogSO3 */
inline Status ComputeLogSO3(cudaStream_t stream, const float *rotation, const size_t rotation_pitch,
                            const size_t rotation_stride, const size_t twist_stride, size_t size,
                            float *twist) {
  size_t num_blocks = (size + block_size - 1) / block_size;
  log_so3_kernel<><<<num_blocks, block_size, 0, stream>>>(rotation, rotation_pitch, rotation_stride,
                                                          twist_stride, size, twist);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @copydoc ComputeJacobianRightInverseSO3 */
inline Status ComputeJacobianRightInverseSO3(cudaStream_t stream, const float *twist,
                                             const size_t twist_stride,
                                             const size_t jacobian_inv_pitch,
                                             const size_t jacobian_inv_stride, size_t size,
                                             float *jacobian_inv) {
  size_t num_blocks = (size + block_size - 1) / block_size;
  jacobian_right_inverse_so3_kernel<><<<num_blocks, block_size, 0, stream>>>(
      twist, twist_stride, jacobian_inv, jacobian_inv_pitch, jacobian_inv_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @copydoc ComputeExpSE3 */
inline Status ComputeExpSE3(cudaStream_t stream, const float *twist, const size_t twist_stride,
                            const size_t transform_pitch, const size_t transform_stride,
                            size_t size, float *transform) {
  size_t num_blocks = (size + block_size - 1) / block_size;
  exp_se3_kernel<><<<num_blocks, block_size, 0, stream>>>(twist, twist_stride, transform,
                                                          transform_pitch, transform_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @copydoc ComputeLogSE3 */
inline Status ComputeLogSE3(cudaStream_t stream, const float *transform,
                            const size_t transform_pitch, const size_t transform_stride,
                            const size_t twist_stride, size_t size, float *twist) {
  size_t num_blocks = (size + block_size - 1) / block_size;
  log_se3_kernel<><<<num_blocks, block_size, 0, stream>>>(
      transform, transform_pitch, transform_stride, twist_stride, size, twist);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @copydoc ComputeJacobianLeftSE3 */
inline Status ComputeJacobianLeftSE3(cudaStream_t stream, const float *twist,
                                     const size_t twist_stride, const size_t jacobian_pitch,
                                     const size_t jacobian_stride, size_t size, float *jacobian) {
  size_t num_blocks = (size + block_size - 1) / block_size;
  jacobian_left_se3_kernel<><<<num_blocks, block_size, 0, stream>>>(
      twist, twist_stride, jacobian, jacobian_pitch, jacobian_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @copydoc ComputeJacobianRightInverseSE3 */
inline Status ComputeJacobianRightInverseSE3(cudaStream_t stream, const float *twist,
                                             const size_t twist_stride, const size_t jacobian_pitch,
                                             const size_t jacobian_stride, size_t size,
                                             float *jacobian) {
  size_t num_blocks = (size + se3_jac_inv_block_size - 1) / se3_jac_inv_block_size;
  jacobian_right_inverse_se3_kernel<><<<num_blocks, se3_jac_inv_block_size, 0, stream>>>(
      twist, twist_stride, jacobian, jacobian_pitch, jacobian_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

// ============================================================================
// SO(2) Kernels
// ============================================================================

constexpr size_t kSO2MathBlockSize = 256;

/**
 * @brief SO(2) logarithm map: 2x2 rotation matrix -> angle.
 *
 * Extracts the angle from R via Log(R) = atan2(R[1,0], R[0,0]).
 * For R = [[c,-s],[s,c]], this returns atan2(s, c) = theta.
 */
template <int kUnused = 0>
__global__ void log_so2_kernel(const float *rotations, size_t rotation_stride, float *angles,
                               size_t angle_stride, size_t size) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size) {
    return;
  }

  const float *R = rotations + idx * rotation_stride;
  angles[idx * angle_stride] = atan2f(R[2], R[0]);
}

inline Status ComputeLogSO2(cudaStream_t stream, const float *rotations, size_t rotation_stride,
                            size_t angle_stride, size_t size, float *angles) {
  size_t num_blocks = (size + kSO2MathBlockSize - 1) / kSO2MathBlockSize;
  log_so2_kernel<><<<num_blocks, kSO2MathBlockSize, 0, stream>>>(rotations, rotation_stride, angles,
                                                                 angle_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

// ============================================================================
// SE(2) Kernels
// ============================================================================

constexpr size_t kSE2MathBlockSize = 256;

/**
 * @brief SE(2) logarithm map: 3x3 transform -> tangent vector.
 *
 * For T = [R t; 0 1], computes xi = [v_x, v_y, theta] where:
 *   theta = atan2(sin, cos) from R
 *   [v_x, v_y] = V(theta)^{-1} * t
 *
 * with V^{-1} = [[h, theta/2], [-theta/2, h]], h = (theta/2) cot(theta/2)
 * (float32-safe for all theta, including near 0).
 */
template <int kUnused = 0>
__global__ void log_se2_kernel(const float *transforms, size_t transform_stride, float *tangent,
                               size_t tangent_stride, size_t size) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size) {
    return;
  }

  ::cunlsdx::lie::SE2Log(transforms + idx * transform_stride, tangent + idx * tangent_stride);
}

/**
 * @brief Inverse right Jacobian of SE(2): J_r^{-1}(xi).
 *
 * For xi = [v_x, v_y, theta], computes the 3x3 matrix J_r^{-1}(xi) that
 * relates perturbations in tangent space.
 *
 * For large |alpha|:
 *   J_r^{-1} = [[alpha*cot(alpha/2)/2,  -alpha/2,      v1/alpha - v1*cot/2 +
 * v2/2], [alpha/2,                alpha*cot/2,    v2/alpha - v1/2 - v2*cot/2],
 *               [0,                      0,              1 ]] where cot =
 * sin(alpha)/(1 - cos(alpha)).
 *
 * Evaluated by ::cunlsdx::lie::SE2RightJacobianInverse (float32-safe series near alpha = 0).
 */
template <int kUnused = 0>
__global__ void __launch_bounds__(256, 4)
    jacobian_right_inverse_se2_kernel(const float *tangent, size_t tangent_stride, float *jacobians,
                                      size_t jacobian_stride, size_t size) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size) {
    return;
  }

  const float *xi = tangent + idx * tangent_stride;
  float *J = jacobians + idx * jacobian_stride;

  ::cunlsdx::lie::SE2RightJacobianInverse(xi[0], xi[1], xi[2], J);
}

inline Status ComputeLogSE2(cudaStream_t stream, const float *transforms, size_t transform_stride,
                            size_t tangent_stride, size_t size, float *tangent) {
  size_t num_blocks = (size + kSE2MathBlockSize - 1) / kSE2MathBlockSize;
  log_se2_kernel<><<<num_blocks, kSE2MathBlockSize, 0, stream>>>(transforms, transform_stride,
                                                                 tangent, tangent_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

inline Status ComputeJacobianRightInverseSE2(cudaStream_t stream, const float *tangent,
                                             size_t tangent_stride, size_t jacobian_stride,
                                             size_t size, float *jacobians) {
  size_t num_blocks = (size + kSE2MathBlockSize - 1) / kSE2MathBlockSize;
  jacobian_right_inverse_se2_kernel<><<<num_blocks, kSE2MathBlockSize, 0, stream>>>(
      tangent, tangent_stride, jacobians, jacobian_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace so_se

// ============================================================================================
// Sim(2), Sim(3)
// ============================================================================================

namespace sim {

constexpr size_t kSimMathBlockSize = 256;

// ============================================================================
// Sim(2) Kernels
// ============================================================================

/**
 * @brief Sim(2) logarithm map: 3x3 matrix -> tangent [u_x, u_y, theta, lambda].
 *
 * For T = [R t; 0 0 1/s], extracts theta = atan2(s, c), lambda = log(s),
 * and inverts [u_x, u_y] = V(theta, lambda)^{-1} * [tx, ty].
 *
 * V^{-1} = [[X, thetaY], [-thetaY, X]] / (X^2 + (thetaY)^2).
 */
template <int kUnused = 0>
__global__ void log_sim2_kernel(const float *transforms, size_t transform_stride, float *tangent,
                                size_t tangent_stride, size_t size) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size) {
    return;
  }

  ::cunlsdx::lie::Sim2Log(transforms + idx * transform_stride, tangent + idx * tangent_stride);
}

template <int kUnused = 0>
__global__ void __launch_bounds__(256, 4)
    jacobian_right_inverse_sim2_kernel(const float *tangent, size_t tangent_stride,
                                       float *jacobians, size_t jacobian_stride, size_t size) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size) {
    return;
  }

  const float *xi = tangent + idx * tangent_stride;
  float *J = jacobians + idx * jacobian_stride;
  ::cunlsdx::lie::Sim2RightJacobianInverse(xi[0], xi[1], xi[2], xi[3], J);
}

// ============================================================================
// Sim(2) Host wrappers
// ============================================================================

inline Status ComputeLogSim2(cudaStream_t stream, const float *transforms, size_t transform_stride,
                             size_t tangent_stride, size_t size, float *tangent) {
  size_t num_blocks = (size + kSimMathBlockSize - 1) / kSimMathBlockSize;
  log_sim2_kernel<><<<num_blocks, kSimMathBlockSize, 0, stream>>>(transforms, transform_stride,
                                                                  tangent, tangent_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

inline Status ComputeJacobianRightInverseSim2(cudaStream_t stream, const float *tangent,
                                              size_t tangent_stride, size_t jacobian_stride,
                                              size_t size, float *jacobians) {
  size_t num_blocks = (size + kSimMathBlockSize - 1) / kSimMathBlockSize;
  jacobian_right_inverse_sim2_kernel<><<<num_blocks, kSimMathBlockSize, 0, stream>>>(
      tangent, tangent_stride, jacobians, jacobian_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

// ============================================================================
// Sim(3) Device helpers for 3x3 matrix operations
// ============================================================================

// ============================================================================
// Sim(3) Kernels
// ============================================================================

/**
 * @brief Sim(3) logarithm map: 4x4 matrix -> tangent [w, u, lambda].
 *
 * Extracts w = Log_SO3(R) with the shared ::cunlsdx::lie::SO3Log (accurate at
 * every angle, half-turns included: there the axis comes from the symmetric
 * part of R), lambda = log(s) from the (3,3) entry, and u = V^{-1} * t where V
 * is the Sim(3) V-matrix built from (theta^2 = |w|^2, lambda).
 *
 * V is assembled as V = diag*I + Q*[w]_x + R_c*w*w^T, then inverted
 * via cofactor expansion of the resulting 3x3 matrix.
 */
template <int kUnused = 0>
__global__ void log_sim3_kernel(const float *transforms, size_t transform_stride, float *tangent,
                                size_t tangent_stride, size_t size) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size) {
    return;
  }

  ::cunlsdx::lie::Sim3Log(transforms + idx * transform_stride, tangent + idx * tangent_stride);
}

/** @brief J_r^{-1}(xi) of Sim(3), one element per thread
 * (::cunlsdx::lie::Sim3RightJacobianInverse). */
constexpr size_t kSim3JacBlockSize = 128;

template <int kUnused = 0>
__global__ void __launch_bounds__(128, 5)
    jacobian_right_inverse_sim3_kernel(const float *tangent, size_t tangent_stride,
                                       float *jacobians, size_t jacobian_stride, size_t size) {
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size) {
    return;
  }
  ::cunlsdx::lie::Sim3RightJacobianInverse(tangent + idx * tangent_stride,
                                           jacobians + idx * jacobian_stride);
}

// ============================================================================
// Sim(3) Host wrappers
// ============================================================================

inline Status ComputeLogSim3(cudaStream_t stream, const float *transforms, size_t transform_stride,
                             size_t tangent_stride, size_t size, float *tangent) {
  size_t num_blocks = (size + kSimMathBlockSize - 1) / kSimMathBlockSize;
  log_sim3_kernel<><<<num_blocks, kSimMathBlockSize, 0, stream>>>(transforms, transform_stride,
                                                                  tangent, tangent_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

inline Status ComputeJacobianRightInverseSim3(cudaStream_t stream, const float *tangent,
                                              size_t tangent_stride, size_t jacobian_stride,
                                              size_t size, float *jacobians) {
  size_t num_blocks = (size + kSim3JacBlockSize - 1) / kSim3JacBlockSize;
  jacobian_right_inverse_sim3_kernel<><<<num_blocks, kSim3JacBlockSize, 0, stream>>>(
      tangent, tangent_stride, jacobians, jacobian_stride, size);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace sim

// ============================================================================================
// SL(4)
// ============================================================================================

namespace sl {

namespace detail {

constexpr size_t kBlockSize = 256;

// The per-element SL(4) math (hat, vee, matrix exp / log) is cuNLSDx's
// (cunlsdx/lie/sl4.cuh).
using namespace ::cunlsdx::lie;

// ============================================================================
// CUDA Kernels
// ============================================================================

// xi → T = SL4Project(exp(Hat(xi))).
template <int kUnused = 0>
__global__ void ExpSL4Kernel(const float *twist, size_t twist_stride, size_t transform_pitch,
                             size_t transform_stride, size_t size, float *transform) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= static_cast<int>(size)) {
    return;
  }
  const float *xi = twist + tid * twist_stride;
  float *out = transform + tid * transform_stride;

  float E[16];
  SL4Exp(xi, E);

#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      out[r * transform_pitch + c] = E[r * 4 + c];
    }
  }
}

// T → xi = Vee(log(T)).
template <int kUnused = 0>
__global__ void LogSL4Kernel(const float *transform, size_t transform_pitch,
                             size_t transform_stride, size_t twist_stride, size_t size,
                             float *twist) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= static_cast<int>(size)) {
    return;
  }
  const float *M = transform + tid * transform_stride;
  float *xi = twist + tid * twist_stride;

  float Mrow[16];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      Mrow[r * 4 + c] = M[r * transform_pitch + c];
    }
  }
  SL4Log(Mrow, xi);
}

// Fill 15×15 identity matrices.
template <int kUnused = 0>
__global__ void Identity15x15Kernel(size_t size, float *matrices, size_t pitch, size_t stride) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= static_cast<int>(size)) {
    return;
  }
  float *M = matrices + tid * stride;
#pragma unroll
  for (int r = 0; r < 15; ++r) {
#pragma unroll
    for (int c = 0; c < 15; ++c) {
      M[r * pitch + c] = (r == c) ? 1.f : 0.f;
    }
  }
}

}  // namespace detail
using namespace detail;

// ============================================================================
// Host API
// ============================================================================

inline Status ComputeExpSL4(cudaStream_t stream, const float *twist, const size_t twist_stride,
                            const size_t transform_pitch, const size_t transform_stride,
                            size_t size, float *transform) {
  size_t nb = (size + kBlockSize - 1) / kBlockSize;
  ExpSL4Kernel<><<<nb, kBlockSize, 0, stream>>>(twist, twist_stride, transform_pitch,
                                                transform_stride, size, transform);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

inline Status ComputeLogSL4(cudaStream_t stream, const float *transform,
                            const size_t transform_pitch, const size_t transform_stride,
                            const size_t twist_stride, size_t size, float *twist) {
  size_t nb = (size + kBlockSize - 1) / kBlockSize;
  LogSL4Kernel<><<<nb, kBlockSize, 0, stream>>>(transform, transform_pitch, transform_stride,
                                                twist_stride, size, twist);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

inline Status FillIdentity15x15(cudaStream_t stream, size_t size, float *matrices,
                                const size_t pitch, const size_t stride) {
  size_t nb = (size + kBlockSize - 1) / kBlockSize;
  Identity15x15Kernel<><<<nb, kBlockSize, 0, stream>>>(size, matrices, pitch, stride);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace sl

using namespace so_se;
using namespace sim;
using namespace sl;

}  // namespace lie_batch
}  // namespace kernels
}  // namespace cunls
