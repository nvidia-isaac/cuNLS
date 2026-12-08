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
 * @file robust_loss_kernels.cuh
 * @brief Robust losses over a batch of n items with m residuals each (and J
 * Jacobian columns, FactorItems layout), on `stream` without host synchronization. The usual
 * sequence of an engine, after a factor evaluation:
 *
 *   SquaredNorms(residuals, n, m, s)            s_i = |r_i|^2
 *   EvaluateLoss(loss, s, rho, n)               rho_i = (rho(s_i), rho'(s_i), rho''(s_i))
 *   WeightJacobians(residuals, jac, s, rho, ...) Triggs-corrected Jacobians (before the residuals)
 *   WeightResiduals(residuals, s, rho, n, m)    Triggs-scaled residuals
 *   RobustCost(rho, cost, n)                    cost_i = rho(s_i) / 2
 *
 * or TrivialCost(residuals, cost, n, m) without a loss. Each function returns a Status.
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunlsdx/loss/robust_loss.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace loss {
namespace detail {

constexpr int kLossBlock = 256;

inline unsigned Grid(size_t n) { return cunls::kernels::detail::GridSize(n, kLossBlock); }

template <typename Loss>
__global__ void EvaluateKernel(Loss loss, const float *__restrict__ s,
                               dx::loss::LossValue *__restrict__ out, int num_losses) {
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= num_losses) {
    return;
  }
  out[i] = loss(s[i]);
}

template <int kUnused = 0>
__global__ void ScaleKernel(float a, dx::loss::LossValue *__restrict__ out, int num_losses) {
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= num_losses) {
    return;
  }
  dx::loss::LossValue &rho = out[i];
  rho.value *= a;
  rho.derivative *= a;
  rho.second_derivative *= a;
}

template <int kUnused = 0>
__global__ void TrivialCostKernel(const float *__restrict__ residuals, float *__restrict__ cost,
                                  int num_residuals, int residual_dim) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= num_residuals) {
    return;
  }
  const float *r = residuals + tid * residual_dim;
  float sum = 0.0f;
  for (int i = 0; i < residual_dim; ++i) {
    float v = r[i];
    sum += v * v;
  }
  cost[tid] = 0.5f * sum;
}

template <int kUnused = 0>
__global__ void SquaredNormsKernel(const float *__restrict__ residuals,
                                   float *__restrict__ squared_error, int num_residuals,
                                   int residual_dim) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= num_residuals) {
    return;
  }
  const float *r = residuals + tid * residual_dim;
  float sum = 0.0f;
  for (int i = 0; i < residual_dim; ++i) {
    float v = r[i];
    sum += v * v;
  }
  squared_error[tid] = sum;
}

template <int kUnused = 0>
__global__ void WeightResidualsKernel(float *__restrict__ residuals,
                                      const float *__restrict__ squared_error,
                                      const dx::loss::LossValue *__restrict__ rho,
                                      int num_residuals, int residual_dim) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= num_residuals) {
    return;
  }
  float scaling = dx::loss::TriggsResidualScale(squared_error[tid], rho[tid]);
  float *r = residuals + tid * residual_dim;
  for (int i = 0; i < residual_dim; ++i) {
    r[i] *= scaling;
  }
}

/**
 * S*J_col = sqrt_rho1*(J_col - alpha*(r'*J_col)*r). One thread per (item, Jacobian column): the
 * columns of an item are consecutive threads, so each Jacobian row is read and written coalesced.
 */
template <int kUnused = 0>
__global__ void WeightJacobiansKernel(const float *__restrict__ residuals,
                                      float *__restrict__ jacobians,
                                      const float *__restrict__ squared_error,
                                      const dx::loss::LossValue *__restrict__ rho_coeffs,
                                      int num_residuals, int residual_dim, int num_cols) {
  const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (i >= static_cast<long long>(num_residuals) * num_cols) {
    return;
  }
  const int factor = static_cast<int>(i / num_cols);
  const int col = static_cast<int>(i - static_cast<long long>(factor) * num_cols);
  const dx::loss::LossValue rh = rho_coeffs[factor];
  const float sqrt_rho1 = sqrtf(rh.derivative);
  const float alpha = dx::loss::TriggsJacobianAlpha(squared_error[factor], rh);
  const float *r = residuals + static_cast<long long>(factor) * residual_dim;
  float *J = jacobians + static_cast<long long>(factor) * residual_dim * num_cols + col;
  float dot = 0.0f;
  for (int row = 0; row < residual_dim; ++row) {
    dot += r[row] * J[row * num_cols];
  }
  const float scale = sqrt_rho1 * alpha * dot;
  for (int row = 0; row < residual_dim; ++row) {
    J[row * num_cols] = sqrt_rho1 * J[row * num_cols] - scale * r[row];
  }
}

template <int kUnused = 0>
__global__ void RobustCostKernel(float *__restrict__ cost,
                                 const dx::loss::LossValue *__restrict__ rho, int num_residuals) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= num_residuals) {
    return;
  }
  cost[tid] = 0.5f * rho[tid].value;
}

}  // namespace detail

/** @brief rho_i = loss(s_i) for n squared norms (Loss: a functor of cunlsdx/loss/robust_loss.cuh).
 */
template <typename Loss>
Status EvaluateLoss(const Loss &loss, const float *s, dx::loss::LossValue *rho, int n,
                    cudaStream_t stream) {
  if (n <= 0) {
    return Status::kSuccess;
  }
  detail::EvaluateKernel<<<detail::Grid(n), detail::kLossBlock, 0, stream>>>(loss, s, rho, n);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @brief rho_i *= a (all three components): a scaled loss a rho(s). */
inline Status ScaleLoss(float a, dx::loss::LossValue *rho, int n, cudaStream_t stream) {
  if (n <= 0) {
    return Status::kSuccess;
  }
  detail::ScaleKernel<><<<detail::Grid(n), detail::kLossBlock, 0, stream>>>(a, rho, n);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @brief cost_i = |r_i|^2 / 2 (no robust loss). */
inline Status TrivialCost(const float *residuals, float *cost, int n, int m, cudaStream_t stream) {
  if (n <= 0) {
    return Status::kSuccess;
  }
  detail::TrivialCostKernel<>
      <<<detail::Grid(n), detail::kLossBlock, 0, stream>>>(residuals, cost, n, m);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @brief s_i = |r_i|^2. */
inline Status SquaredNorms(const float *residuals, float *s, int n, int m, cudaStream_t stream) {
  if (n <= 0) {
    return Status::kSuccess;
  }
  detail::SquaredNormsKernel<>
      <<<detail::Grid(n), detail::kLossBlock, 0, stream>>>(residuals, s, n, m);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @brief Triggs-corrected Jacobians (call before WeightResiduals: it reads the raw residuals). */
inline Status WeightJacobians(const float *residuals, float *jacobians, const float *s,
                              const dx::loss::LossValue *rho, int n, int m, int num_cols,
                              cudaStream_t stream) {
  const size_t num_threads = static_cast<size_t>(n) * num_cols;
  if (n <= 0 || num_threads == 0) {
    return Status::kSuccess;
  }
  detail::WeightJacobiansKernel<>
      <<<static_cast<unsigned>((num_threads + detail::kLossBlock - 1) / detail::kLossBlock),
         detail::kLossBlock, 0, stream>>>(residuals, jacobians, s, rho, n, m, num_cols);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @brief Triggs-scaled residuals. */
inline Status WeightResiduals(float *residuals, const float *s, const dx::loss::LossValue *rho,
                              int n, int m, cudaStream_t stream) {
  if (n <= 0) {
    return Status::kSuccess;
  }
  detail::WeightResidualsKernel<>
      <<<detail::Grid(n), detail::kLossBlock, 0, stream>>>(residuals, s, rho, n, m);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @brief cost_i = rho(s_i) / 2. */
inline Status RobustCost(const dx::loss::LossValue *rho, float *cost, int n, cudaStream_t stream) {
  if (n <= 0) {
    return Status::kSuccess;
  }
  detail::RobustCostKernel<><<<detail::Grid(n), detail::kLossBlock, 0, stream>>>(cost, rho, n);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace loss
}  // namespace kernels
}  // namespace cunls
