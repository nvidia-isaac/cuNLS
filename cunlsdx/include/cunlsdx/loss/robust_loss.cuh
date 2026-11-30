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
 * @file robust_loss.cuh
 * @brief Robust losses for one residual. Each loss is a small functor; called with
 * the squared residual norm s = |r|^2, it returns rho(s), rho'(s) and rho''(s), which an engine
 * uses to weight the residual and its Jacobian (iteratively reweighted least squares, or the
 * Triggs correction). Device code only: compiles with NVRTC.
 *
 * The parameters are the raw constants of each formula (as in cuNLS's loss classes). In terms of
 * a scale k (the residual norm where the loss starts to bend): Huber{k}, Cauchy{k^2, 1/k^2},
 * SoftLOne{k^2, 1/k^2}, Arctan{k^2, 1/k^4}, Tukey{k^2}, Tolerant(a, b) with its own constant.
 */

#pragma once

namespace cunlsdx {
namespace loss {

/** @brief rho(s) and its first two derivatives at one squared residual norm s. */
struct LossValue {
  float rho;     ///< rho(s): the cost of the residual.
  float first;   ///< rho'(s): the weight of the residual (at least kMinWeight when positive).
  float second;  ///< rho''(s).
};

/** @brief Smallest positive weight: keeps a far outlier's weight from rounding to zero. */
constexpr float kMinWeight = 1.17549435e-38f;  // FLT_MIN

/** @brief No robustness: rho(s) = s. */
struct Trivial {
  __device__ LossValue operator()(float s) const { return {s, 1.0f, 0.0f}; }
};

/** @brief Huber: rho = s for s <= delta^2, else 2 delta sqrt(s) - delta^2. */
struct Huber {
  float delta;  ///< Residual norm where the loss turns linear.
  __device__ LossValue operator()(float s) const {
    const float delta_squared = delta * delta;
    if (s <= delta_squared) return {s, 1.0f, 0.0f};
    const float r = sqrtf(s);
    LossValue v;
    v.rho = 2.0 * delta * r - delta_squared;
    v.first = fmaxf(kMinWeight, delta / r);
    v.second = -v.first / (2.0 * s);
    return v;
  }
};

/** @brief Cauchy: rho = b log(1 + c s). */
struct Cauchy {
  float b, c;
  __device__ LossValue operator()(float s) const {
    const float sum = 1.0f + s * c;
    const float inv = 1.0f / sum;
    return {b * logf(sum), fmaxf(kMinWeight, inv), -c * (inv * inv)};
  }
};

/** @brief Arctan: rho = a atan(s / a), with b = 1 / a^2. */
struct Arctan {
  float a, b;
  __device__ LossValue operator()(float s) const {
    const float sum = 1.0f + s * s * b;
    const float inv = 1.0f / sum;
    return {a * atanf(s / a), fmaxf(kMinWeight, inv), -2.0f * s * b * (inv * inv)};
  }
};

/** @brief Soft L1 (smooth L1): rho = 2 b (sqrt(1 + c s) - 1). */
struct SoftLOne {
  float b, c;
  __device__ LossValue operator()(float s) const {
    const float sum = 1.0f + s * c;
    const float root = sqrtf(sum);
    LossValue v;
    v.rho = 2.0f * b * (root - 1.0f);
    v.first = fmaxf(kMinWeight, 1.0f / root);
    v.second = -(c * v.first) / (2.0f * sum);
    return v;
  }
};

/**
 * @brief Tolerant: rho = b log(1 + e^x) - c with x = (s - a) / b, and c = b log(1 + e^{-a/b})
 * so that rho(0) = 0.
 */
struct Tolerant {
  /** x above log(2^53): 1 + e^x rounds to e^x, so rho is linear in s. */
  static constexpr float kLog2Pow53 = 36.7f;
  float a, b, c;
  __device__ LossValue operator()(float s) const {
    const float x = (s - a) / b;
    if (x > kLog2Pow53) return {s - a - c, 1.0f, 0.0f};
    const float e_x = expf(x);
    const float one_plus_e_x = 1.0f + e_x;
    return {b * logf(one_plus_e_x) - c, fmaxf(kMinWeight, e_x / one_plus_e_x),
            0.5f / (b * (1.0f + coshf(x)))};
  }
};

/** @brief Tukey (biweight): rho = (a^2 / 3)(1 - (1 - s / a^2)^3) for s <= a^2, else a^2 / 3. */
struct Tukey {
  float a_squared;
  __device__ LossValue operator()(float s) const {
    if (s > a_squared) return {a_squared / 3.0f, 0.0f, 0.0f};
    const float value = 1.0f - s / a_squared;
    const float value_sq = value * value;
    return {(a_squared / 3.0f) * (1.0f - value_sq * value), value_sq, -2.0f / a_squared * value};
  }
};

/**
 * @brief Triggs correction, Jacobian part: alpha with weighted column sqrt(rho') (J - alpha r rᵀJ)
 * for a residual of squared norm s (0 when the correction does not apply: s = 0 or rho'' <= 0).
 */
__device__ __forceinline__ float JacobianScalingAlpha(float sq_norm, const LossValue &rho) {
  if ((sq_norm == 0.0f) || (rho.second <= 0.0f)) return 0.0f;
  const float D = 1.0f + 2.0f * sq_norm * rho.second / rho.first;
  return (1.0f - sqrtf(D)) / sq_norm;
}

/** @brief Triggs correction, residual part: the factor the residual is scaled by. */
__device__ __forceinline__ float ResidualScaling(float sq_norm, const LossValue &rho) {
  float sqrt_rho1 = sqrtf(rho.first);
  if ((sq_norm == 0.0f) || (rho.second <= 0.0f)) return sqrt_rho1;
  const float D = 1.0f + 2.0f * sq_norm * rho.second / rho.first;
  return sqrt_rho1 / (1.0f - (1.0f - sqrtf(D)));
}

/**
 * @brief Applies `loss` to one item: m residuals `r` and, if not null, its m x cols Jacobian `J`
 * (row-major), in place, so that the item's Gauss-Newton terms become those of ρ(|r|²):
 * J ← sqrt(ρ') (J - α r (rᵀ J)) (Triggs correction; α = JacobianScalingAlpha) with the original
 * r, then r ← ResidualScaling r. Returns ρ and its derivatives at s = |r|²: the item's cost is
 * ½ ρ. With Trivial the item is unchanged.
 */
template <typename Loss>
__device__ inline LossValue WeightItem(const Loss &loss, float *r, float *J, int m, int cols) {
  float s = 0.f;
  for (int i = 0; i < m; ++i) s += r[i] * r[i];
  const LossValue v = loss(s);
  const float alpha = JacobianScalingAlpha(s, v), w = sqrtf(v.first);
  if (J != nullptr && (alpha != 0.f || w != 1.f)) {  // e.g. Huber inside its knee: J unchanged
    for (int c = 0; c < cols; ++c) {
      float rJ = 0.f;
      for (int i = 0; i < m; ++i) rJ += r[i] * J[i * cols + c];
      for (int i = 0; i < m; ++i) J[i * cols + c] = w * (J[i * cols + c] - alpha * r[i] * rJ);
    }
  }
  const float scale = ResidualScaling(s, v);
  if (scale != 1.f) {
    for (int i = 0; i < m; ++i) r[i] *= scale;
  }
  return v;
}

/** @brief WeightItem with no loss: the item is unchanged; returns ρ = s = |r|². */
__device__ inline LossValue WeightItem(const Trivial &, float *r, float *, int m, int) {
  float s = 0.f;
  for (int i = 0; i < m; ++i) s += r[i] * r[i];
  return {s, 1.f, 0.f};
}

}  // namespace loss
}  // namespace cunlsdx
