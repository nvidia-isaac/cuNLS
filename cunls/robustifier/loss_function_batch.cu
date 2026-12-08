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

// The built-in robust losses: one kernel template evaluates any of them; each loss is a
// cuNLSDx functor (cunlsdx/loss/robust_loss.cuh) computing (rho(s), rho'(s), rho''(s)) for one
// squared residual s.

#include <sstream>
#include <stdexcept>

#include "cunls/common/helper.h"
#include "cunls/robustifier/arctan_loss_function_batch.h"
#include "cunls/robustifier/cauchy_loss_function_batch.h"
#include "cunls/robustifier/huber_loss_function_batch.h"
#include "cunls/robustifier/robust_loss_kernels.cuh"
#include "cunls/robustifier/scaled_loss_function_batch.h"
#include "cunls/robustifier/soft_lone_loss_function_batch.h"
#include "cunls/robustifier/tolerant_loss_function_batch.h"
#include "cunls/robustifier/trivial_loss_function_batch.h"
#include "cunls/robustifier/tukey_loss_function_batch.h"

namespace cunls {
namespace {

namespace loss = kernels::loss;

static_assert(sizeof(float3) == sizeof(::cunlsdx::loss::LossValue),
              "rho buffers are float3 in cuNLS");

/** rho(s) of num_losses squared norms on @p stream (cuNLSDx's kernel); nothing for none. */
template <typename Rho>
void LaunchLoss(const Rho &rho, const float *s, float3 *out, int num_losses, cudaStream_t stream) {
  THROW_ON_KERNEL_ERROR(loss::EvaluateLoss(
      rho, s, reinterpret_cast<::cunlsdx::loss::LossValue *>(out), num_losses, stream));
}

}  // namespace

void TrivialLossFunctionBatch::Evaluate(float *s, float3 *out, int num_losses,
                                        cudaStream_t stream) const {
  LaunchLoss(cunlsdx::loss::Trivial{}, s, out, num_losses, stream);
}

HuberLossFunctionBatch::HuberLossFunctionBatch(float delta) : delta_(delta) {}

void HuberLossFunctionBatch::Evaluate(float *s, float3 *out, int num_losses,
                                      cudaStream_t stream) const {
  LaunchLoss(cunlsdx::loss::Huber{delta_}, s, out, num_losses, stream);
}

CauchyLossFunctionBatch::CauchyLossFunctionBatch(float b, float c) : b_(b), c_(c) {}

void CauchyLossFunctionBatch::Evaluate(float *s, float3 *out, int num_losses,
                                       cudaStream_t stream) const {
  LaunchLoss(cunlsdx::loss::Cauchy{b_, c_}, s, out, num_losses, stream);
}

ArctanLossFunctionBatch::ArctanLossFunctionBatch(float a, float b) : a_(a), b_(b) {}

void ArctanLossFunctionBatch::Evaluate(float *s, float3 *out, int num_losses,
                                       cudaStream_t stream) const {
  LaunchLoss(cunlsdx::loss::Arctan{a_, b_}, s, out, num_losses, stream);
}

SoftLOneLossFunctionBatch::SoftLOneLossFunctionBatch(float b, float c) : b_(b), c_(c) {}

void SoftLOneLossFunctionBatch::Evaluate(float *s, float3 *out, int num_losses,
                                         cudaStream_t stream) const {
  LaunchLoss(cunlsdx::loss::SoftL1{b_, c_}, s, out, num_losses, stream);
}

TolerantLossFunctionBatch::TolerantLossFunctionBatch(float a, float b)
    : a_(a), b_(b), c_(b * logf(1.0f + expf(-a / b))) {}

void TolerantLossFunctionBatch::Evaluate(float *s, float3 *out, int num_losses,
                                         cudaStream_t stream) const {
  LaunchLoss(cunlsdx::loss::Tolerant{a_, b_, c_}, s, out, num_losses, stream);
}

TukeyLossFunctionBatch::TukeyLossFunctionBatch(float a) : a_squared_(a * a) {}

void TukeyLossFunctionBatch::Evaluate(float *s, float3 *out, int num_losses,
                                      cudaStream_t stream) const {
  LaunchLoss(cunlsdx::loss::Tukey{a_squared_}, s, out, num_losses, stream);
}

ScaledLossFunctionBatch::ScaledLossFunctionBatch(const LossFunctionBatch &loss_function, float a)
    : loss_function_(loss_function), a_(a) {
  if (!(a_ > 0.0f)) {
    std::ostringstream msg;
    msg << "ScaledLossFunctionBatch::ScaledLossFunctionBatch: the scale factor is not positive "
           "(got a = "
        << a_ << ", expected a > 0). Fix: pass a positive weight for the scaled loss.";
    throw std::invalid_argument(msg.str());
  }
}

void ScaledLossFunctionBatch::Evaluate(float *s, float3 *out, int num_losses,
                                       cudaStream_t stream) const {
  if (num_losses <= 0) {
    return;
  }
  loss_function_.Evaluate(s, out, num_losses, stream);
  THROW_ON_KERNEL_ERROR(
      loss::ScaleLoss(a_, reinterpret_cast<::cunlsdx::loss::LossValue *>(out), num_losses, stream));
}

}  // namespace cunls
