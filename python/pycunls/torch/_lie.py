# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lie groups in PyTorch with cuNLS's conventions: row-major 4 x 4 SE(3), tangent [ω, v], right
perturbation x Exp(δ). Batched over leading dimensions, safe for forward- and reverse-mode AD at
the identity, accurate in float32, and written with element-wise products that torch.compile
fuses (no ``@`` on per-item matrices: it runs a batched cuBLAS GEMM per product)."""

from __future__ import annotations

import torch

# Squared angle below which the series forms are used. In float32 the closed forms cancel
# catastrophically for small angles ((1 - A / 2B) / θ², (θ - sin θ) / θ³), so the switch is far
# from 0: at θ² = 1e-3 the two-term series are accurate to ~1e-8.
_SMALL = 1e-3


def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched product of small matrices, ``[..., i, k] x [..., k, j]``. Use it instead of ``@``
    for per-item 3 x 3 / 4 x 4 matrices: it fuses with the surrounding element-wise code."""
    return (a[..., :, :, None] * b[..., None, :, :]).sum(-2)


def mv(a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Batched small matrix-vector product, ``[..., i, k] x [..., k]`` (see :func:`mm`)."""
    return (a * v[..., None, :]).sum(-1)


def so3_hat(w: torch.Tensor) -> torch.Tensor:
    """``[..., 3]`` -> ``[..., 3, 3]`` skew-symmetric matrix."""
    z = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1),
                        torch.stack([w[..., 2], z, -w[..., 0]], -1),
                        torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def se3_hat(xi: torch.Tensor) -> torch.Tensor:
    """``[..., 6]`` ([ω, v]) -> ``[..., 4, 4]`` element of se(3)."""
    top = torch.cat([so3_hat(xi[..., :3]), xi[..., 3:, None]], -1)
    return torch.cat([top, torch.zeros_like(top[..., :1, :])], -2)


def _coefficients(theta2: torch.Tensor):
    """A = sin θ / θ, B = (1 - cos θ) / θ², C = (θ - sin θ) / θ³."""
    small = theta2 < _SMALL
    t2 = torch.where(small, torch.ones_like(theta2), theta2)
    t = torch.sqrt(t2)
    a = torch.where(small, 1 - theta2 / 6, torch.sin(t) / t)
    b = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(t)) / t2)
    c = torch.where(small, 1.0 / 6 - theta2 / 120, (t - torch.sin(t)) / (t2 * t))
    return a, b, c


def _eye3(like: torch.Tensor) -> torch.Tensor:
    return torch.eye(3, dtype=like.dtype, device=like.device).expand(like.shape[:-1] + (3, 3))


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """``[..., 3]`` -> ``[..., 3, 3]`` rotation (Rodrigues)."""
    a, b, _ = _coefficients((w * w).sum(-1))
    W = so3_hat(w)
    return _eye3(w) + a[..., None, None] * W + b[..., None, None] * mm(W, W)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """``[..., 3, 3]`` -> ``[..., 3]``. Not valid near θ = π."""
    s = 0.5 * torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                           R[..., 1, 0] - R[..., 0, 1]], -1)    # sin θ · axis
    c = 0.5 * (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1)   # cos θ
    ns = (s * s).sum(-1)
    small = ns < _SMALL
    sin_t = torch.sqrt(torch.where(small, torch.ones_like(ns), ns))
    scale = torch.where(small, 1 + ns / 6, torch.atan2(sin_t, c) / sin_t)
    return scale[..., None] * s


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """``[..., 6]`` ([ω, v]) -> ``[..., 4, 4]``."""
    w, v = xi[..., :3], xi[..., 3:]
    a, b, c = _coefficients((w * w).sum(-1))
    W = so3_hat(w)
    W2 = mm(W, W)
    eye = _eye3(w)
    R = eye + a[..., None, None] * W + b[..., None, None] * W2
    V = eye + b[..., None, None] * W + c[..., None, None] * W2
    return _se3(R, mv(V, v))


def se3_log(T: torch.Tensor) -> torch.Tensor:
    """``[..., 4, 4]`` -> ``[..., 6]`` ([ω, v])."""
    w = so3_log(T[..., :3, :3])
    theta2 = (w * w).sum(-1)
    a, b, _ = _coefficients(theta2)
    small = theta2 < _SMALL
    t2 = torch.where(small, torch.ones_like(theta2), theta2)
    d = torch.where(small, 1.0 / 12 + theta2 / 720, (1 - a / (2 * b)) / t2)
    W = so3_hat(w)
    v_inv = _eye3(w) - 0.5 * W + d[..., None, None] * mm(W, W)  # V⁻¹
    return torch.cat([w, mv(v_inv, T[..., :3, 3])], -1)


def se3_inverse(T: torch.Tensor) -> torch.Tensor:
    """``[..., 4, 4]`` -> ``[..., 4, 4]``."""
    Rt = T[..., :3, :3].transpose(-1, -2)
    return _se3(Rt, -mv(Rt, T[..., :3, 3]))


def _se3(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    top = torch.cat([R, t[..., None]], -1)
    bottom = torch.zeros_like(top[..., :1, :])
    bottom[..., 0, 3] = 1
    return torch.cat([top, bottom], -2)
