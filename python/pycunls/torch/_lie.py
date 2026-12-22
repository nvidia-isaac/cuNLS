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

"""The Lie-group formulas behind :mod:`pycunls.torch`'s value types (private: users call the
methods of :class:`~pycunls.torch.SE3` and the other groups).

cuNLS's conventions: row-major matrices, right perturbation x Exp(δ); the tangent orders of the
C++ state batches. The Sim(2) / Sim(3) functions here work on the C++ storage form [R t; 0 1/s];
the group classes convert from and to the textbook form [sR t; 0 1]. Batched over leading
dimensions, safe for forward- and reverse-mode AD at the identity, accurate in float32, and
written with element-wise products that torch.compile fuses (no ``@`` on per-item matrices: it
runs a batched cuBLAS GEMM per product).
"""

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


def _safe(x: torch.Tensor, use: torch.Tensor) -> torch.Tensor:
    """x where ``use``, else 1: a denominator whose unused branch stays finite under AD."""
    return torch.where(use, x, torch.ones_like(x))


def _coefficients(theta2: torch.Tensor):
    """A = sin θ / θ, B = (1 - cos θ) / θ², C = (θ - sin θ) / θ³."""
    small = theta2 < _SMALL
    t2 = torch.where(small, torch.ones_like(theta2), theta2)
    t = torch.sqrt(t2)
    # Two-term series (1e-8 at the switch: float32's precision); float64 adds a third (1e-13).
    a = torch.where(small, _series(theta2, 1, -1 / 6, 1 / 120), torch.sin(t) / t)
    b = torch.where(small, _series(theta2, 0.5, -1 / 24, 1 / 720), (1 - torch.cos(t)) / t2)
    c = torch.where(small, _series(theta2, 1 / 6, -1 / 120, 1 / 5040),
                    (t - torch.sin(t)) / (t2 * t))
    return a, b, c


def _series(x: torch.Tensor, c0: float, c1: float, c2: float) -> torch.Tensor:
    """``c0 + c1 x``, plus ``c2 x²`` in float64. A static choice: float32 needs two terms, and
    every extra operation is a kernel launch in eager code."""
    if x.dtype == torch.float64:
        return c0 + x * (c1 + x * c2)
    return c0 + x * c1


def _eye3(like: torch.Tensor) -> torch.Tensor:
    return torch.eye(3, dtype=like.dtype, device=like.device).expand(like.shape[:-1] + (3, 3))


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """``[..., 3]`` -> ``[..., 3, 3]`` rotation (Rodrigues)."""
    a, b, _ = _coefficients((w * w).sum(-1))
    W = so3_hat(w)
    return _eye3(w) + a[..., None, None] * W + b[..., None, None] * mm(W, W)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """``[..., 3, 3]`` -> ``[..., 3]``, at every angle (as the kernels): θ = atan2(|v|, cos θ)
    with v = vee((R - Rᵀ) / 2) = sin θ n; a series near the identity; near a half-turn (where v
    carries no axis) the axis from the symmetric part (R + Rᵀ) / 2 - cos θ I
    = (1 - cos θ) n nᵀ."""
    s = 0.5 * torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0],
                           R[..., 1, 0] - R[..., 0, 1]], -1)    # sin θ · axis
    c = 0.5 * (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1)   # cos θ
    ns = (s * s).sum(-1)
    series = (ns < _SMALL) & (c > 0)
    # Within 0.1 rad of a half-turn, θ / sin θ amplifies the rounding of s (1e-4 in float32 at
    # 1e-3 rad): take the axis from the symmetric part there.
    half_turn = (ns < 1e-2) & (c <= 0)
    sin_t = torch.sqrt(_safe(ns, ~series & ~half_turn))
    theta = torch.atan2(sin_t, c)
    scale = torch.where(series, _series(ns, 1, 1 / 6, 3 / 40), theta / sin_t)  # asin(x) / x
    # Near π: the column of the symmetric part with the largest diagonal, signed along v.
    B = 0.5 * (R + R.transpose(-1, -2)) - c[..., None, None] * _eye3(s)
    best = torch.diagonal(B, dim1=-2, dim2=-1).argmax(-1)
    n = torch.gather(B, -1, best[..., None, None].expand(B.shape[:-1] + (1,)))[..., 0]
    n = n * torch.where((n * s).sum(-1) < 0, -1.0, 1.0)[..., None]
    nn = (n * n).sum(-1)
    positive = ns > 0
    theta_pi = torch.where(positive, torch.atan2(torch.sqrt(_safe(ns, positive)), c), torch.pi)
    axis = n * (theta_pi / torch.sqrt(_safe(nn, half_turn)))[..., None]
    return torch.where(half_turn[..., None], axis, scale[..., None] * s)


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
    d = torch.where(small, _series(theta2, 1 / 12, 1 / 720, 1 / 30240), (1 - a / (2 * b)) / t2)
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


# ------------------------------------------------------------------------------------------------
# SO(2), SE(2), Sim(2), Sim(3): cuNLS's storage and tangent orders. SO(2) is a 2 x 2 rotation,
# tangent θ; SE(2) a 3 x 3 transform, tangent [v_x, v_y, θ] (translation first); Sim(2) a 3 x 3
# [R t; 0 1/s], tangent [u_x, u_y, θ, λ = log s]; Sim(3) a 4 x 4 [R t; 0 1/s], tangent
# [ω, u, λ]. All with right perturbation x Exp(δ).
# ------------------------------------------------------------------------------------------------


def so2_hat(theta: torch.Tensor) -> torch.Tensor:
    """``[..., 1]`` -> ``[..., 2, 2]`` element of so(2)."""
    t, z = theta[..., 0], torch.zeros_like(theta[..., 0])
    return torch.stack([torch.stack([z, -t], -1), torch.stack([t, z], -1)], -2)


def so2_exp(theta: torch.Tensor) -> torch.Tensor:
    """``[..., 1]`` -> ``[..., 2, 2]`` rotation."""
    c, s = torch.cos(theta[..., 0]), torch.sin(theta[..., 0])
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def so2_log(R: torch.Tensor) -> torch.Tensor:
    """``[..., 2, 2]`` -> ``[..., 1]`` angle in [-π, π]."""
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])[..., None]


def _planar(R: torch.Tensor, t: torch.Tensor, corner: torch.Tensor) -> torch.Tensor:
    """[R t; 0 0 corner] from R [..., 2, 2], t [..., 2], corner [...]."""
    z = torch.zeros_like(corner)
    top = torch.cat([R, t[..., None]], -1)
    return torch.cat([top, torch.stack([z, z, corner], -1)[..., None, :]], -2)


def se2_hat(xi: torch.Tensor) -> torch.Tensor:
    """``[..., 3]`` ([v_x, v_y, θ]) -> ``[..., 3, 3]`` element of se(2)."""
    return _planar(so2_hat(xi[..., 2:]), xi[..., :2], torch.zeros_like(xi[..., 0]))


def se2_exp(xi: torch.Tensor) -> torch.Tensor:
    """``[..., 3]`` ([v_x, v_y, θ]) -> ``[..., 3, 3]``."""
    w = xi[..., 2]
    w2 = w * w
    small = w2 < _SMALL
    ws = _safe(w, ~small)
    a = torch.where(small, _series(w2, 1, -1 / 6, 1 / 120), torch.sin(ws) / ws)  # sin w / w
    b = torch.where(small, w * _series(w2, 0.5, -1 / 24, 1 / 720),
                    2 * torch.sin(0.5 * ws) ** 2 / ws)                            # (1-cos)/w
    vx, vy = xi[..., 0], xi[..., 1]
    t = torch.stack([a * vx - b * vy, b * vx + a * vy], -1)
    return _planar(so2_exp(xi[..., 2:]), t, torch.ones_like(w))


def _half_cot(a: torch.Tensor) -> torch.Tensor:
    """(a/2) cot(a/2), a series below |a| = 0.5 (as the kernels)."""
    a2 = a * a
    small = a2 < 0.25
    h = 0.5 * _safe(a, ~small)
    q = 1.0 / 12 + a2 * (1.0 / 720 + a2 * (1.0 / 30240 + a2 / 1209600))
    return torch.where(small, 1 - a2 * q, h * torch.cos(h) / torch.sin(h))


def se2_log(T: torch.Tensor) -> torch.Tensor:
    """``[..., 3, 3]`` -> ``[..., 3]`` ([v_x, v_y, θ])."""
    theta = torch.atan2(T[..., 1, 0], T[..., 0, 0])
    h = _half_cot(theta)
    tx, ty = T[..., 0, 2], T[..., 1, 2]
    return torch.stack([h * tx + 0.5 * theta * ty, -0.5 * theta * tx + h * ty, theta], -1)


def se2_inverse(T: torch.Tensor) -> torch.Tensor:
    """``[..., 3, 3]`` -> ``[..., 3, 3]``."""
    Rt = T[..., :2, :2].transpose(-1, -2)
    return _planar(Rt, -mv(Rt, T[..., :2, 2]), torch.ones_like(T[..., 2, 2]))


def sim2_hat(xi: torch.Tensor) -> torch.Tensor:
    """``[..., 4]`` ([u_x, u_y, θ, λ]) -> ``[..., 3, 3]`` element of sim(2)."""
    return _planar(so2_hat(xi[..., 2:3]), xi[..., :2], -xi[..., 3])


def _sim2_v(theta: torch.Tensor, lam: torch.Tensor):
    """V = [[X, -Y], [Y, X]] of the Sim(2) exponential: X + iY = e^{-λ} (e^z - 1) / z,
    z = λ + iθ (a series near z = 0, as the kernels)."""
    z2 = lam * lam + theta * theta
    small = z2 < 0.25
    pr, pi = torch.ones_like(theta), torch.zeros_like(theta)
    for k in range(13 if theta.dtype == torch.float64 else 9, 1, -1):   # float64: 1e-14
        pr, pi = 1 + (lam * pr - theta * pi) / k, (lam * pi + theta * pr) / k
    s_inv = torch.exp(-lam)
    a, b = torch.cos(theta) - s_inv, torch.sin(theta)
    inv = 1 / _safe(z2, ~small)
    return (torch.where(small, s_inv * pr, (a * lam + b * theta) * inv),
            torch.where(small, s_inv * pi, (b * lam - a * theta) * inv))


def sim2_exp(xi: torch.Tensor) -> torch.Tensor:
    """``[..., 4]`` ([u_x, u_y, θ, λ]) -> ``[..., 3, 3]`` [R t; 0 1/s]."""
    theta, lam = xi[..., 2], xi[..., 3]
    X, Y = _sim2_v(theta, lam)
    ux, uy = xi[..., 0], xi[..., 1]
    t = torch.stack([X * ux - Y * uy, Y * ux + X * uy], -1)
    return _planar(so2_exp(xi[..., 2:3]), t, torch.exp(-lam))


def sim2_log(T: torch.Tensor) -> torch.Tensor:
    """``[..., 3, 3]`` -> ``[..., 4]`` ([u_x, u_y, θ, λ])."""
    theta = torch.atan2(T[..., 1, 0], T[..., 0, 0])
    lam = -torch.log(T[..., 2, 2])
    X, Y = _sim2_v(theta, lam)
    tx, ty = T[..., 0, 2], T[..., 1, 2]
    n = X * X + Y * Y
    return torch.stack([(X * tx + Y * ty) / n, (X * ty - Y * tx) / n, theta, lam], -1)


def sim2_inverse(T: torch.Tensor) -> torch.Tensor:
    """``[..., 3, 3]`` -> ``[..., 3, 3]``: [Rᵀ, -s Rᵀ t; 0 s]."""
    Rt = T[..., :2, :2].transpose(-1, -2)
    s = 1 / T[..., 2, 2]
    return _planar(Rt, -s[..., None] * mv(Rt, T[..., :2, 2]), s)


def sim3_hat(xi: torch.Tensor) -> torch.Tensor:
    """``[..., 7]`` ([ω, u, λ]) -> ``[..., 4, 4]`` element of sim(3)."""
    top = torch.cat([so3_hat(xi[..., :3]), xi[..., 3:6, None]], -1)
    bottom = torch.cat([torch.zeros_like(xi[..., :3]), -xi[..., 6:]], -1)
    return torch.cat([top, bottom[..., None, :]], -2)


def _sim3_v(theta2: torch.Tensor, lam: torch.Tensor):
    """(A1, A2, P, Q, R): R = I + A1 W + A2 W², V = P I + Q W + R W² (as the kernels: series
    where the closed forms cancel, the exact blend of the θ -> 0 and λ -> 0 limits)."""
    t = theta2
    small = t < 0.0625
    ts = _safe(t, ~small)
    th = torch.sqrt(ts)
    a1 = torch.where(small, 1 - t / 6 * (1 - t / 20 * (1 - t / 42)), torch.sin(th) / th)
    a2 = torch.where(small, 0.5 - t / 24 * (1 - t / 30 * (1 - t / 56)),
                     2 * torch.sin(0.5 * th) ** 2 / ts)
    a3 = torch.where(small, 1.0 / 6 - t / 120 * (1 - t / 42 * (1 - t / 72)), (1 - a1) / ts)
    a4 = torch.where(small, 1.0 / 24 - t / 720 * (1 - t / 56 * (1 - t / 90)), (0.5 - a2) / ts)
    g = lam
    # The λ series is 7 terms: 2e-8 at |λ| = 0.5, fine in float32; in float64 switch to the
    # closed forms earlier (their cancellation costs eps / λ², 1e-13 at 0.05).
    near = g.abs() < (0.5 if g.dtype != torch.float64 else 0.05)
    ls = _safe(g, ~near)
    em1 = torch.expm1(-ls)
    beta_s = 0.5 - g / 6 * (1 - g / 4 * (1 - g / 5 * (1 - g / 6 * (1 - g / 7 * (1 - g / 8)))))
    mu_s = 1.0 / 6 - g / 24 * (1 - g / 5 * (1 - g / 6 * (1 - g / 7 * (1 - g / 8 * (1 - g / 9)))))
    beta = torch.where(near, beta_s, (em1 + ls) / (ls * ls))
    mu = torch.where(near, mu_s, (0.5 * ls * ls - ls - em1) / (ls * ls * ls))
    P = torch.where(near, 1 - g * beta_s, -em1 / ls)
    l2 = g * g
    d = l2 + t
    a = torch.where(d > 0, l2 / _safe(d, d > 0), torch.zeros_like(d))
    Q = a * beta + (1 - a) * (a2 - g * a3)
    R = a * mu + (1 - a) * (a3 - g * a4)
    return a1, a2, P, Q, R


def _sim3(R: torch.Tensor, t: torch.Tensor, corner: torch.Tensor) -> torch.Tensor:
    top = torch.cat([R, t[..., None]], -1)
    bottom = torch.cat([torch.zeros_like(t), corner[..., None]], -1)
    return torch.cat([top, bottom[..., None, :]], -2)


def sim3_exp(xi: torch.Tensor) -> torch.Tensor:
    """``[..., 7]`` ([ω, u, λ]) -> ``[..., 4, 4]`` [R t; 0 1/s]."""
    w, u, lam = xi[..., :3], xi[..., 3:6], xi[..., 6]
    a1, a2, P, Q, R = _sim3_v((w * w).sum(-1), lam)
    W = so3_hat(w)
    W2 = mm(W, W)
    eye = _eye3(w)
    rot = eye + a1[..., None, None] * W + a2[..., None, None] * W2
    V = P[..., None, None] * eye + Q[..., None, None] * W + R[..., None, None] * W2
    return _sim3(rot, mv(V, u), torch.exp(-lam))


def sim3_log(T: torch.Tensor) -> torch.Tensor:
    """``[..., 4, 4]`` -> ``[..., 7]`` ([ω, u, λ]). Not valid near θ = π."""
    w = so3_log(T[..., :3, :3])
    lam = -torch.log(T[..., 3, 3])
    theta2 = (w * w).sum(-1)
    _, _, P, Q, R = _sim3_v(theta2, lam)
    # V⁻¹ = α I + β W + γ W² (W³ = -θ² W): the 2 x 2 system of V V⁻¹ = I.
    D = P - theta2 * R
    det = D * D + theta2 * Q * Q
    alpha = 1 / P
    beta = -alpha * Q * (D + theta2 * R) / det
    gamma = alpha * (Q * Q - D * R) / det
    W = so3_hat(w)
    v_inv = (alpha[..., None, None] * _eye3(w) + beta[..., None, None] * W
             + gamma[..., None, None] * mm(W, W))
    return torch.cat([w, mv(v_inv, T[..., :3, 3]), lam[..., None]], -1)


def sim3_inverse(T: torch.Tensor) -> torch.Tensor:
    """``[..., 4, 4]`` -> ``[..., 4, 4]``: [Rᵀ, -s Rᵀ t; 0 s]."""
    Rt = T[..., :3, :3].transpose(-1, -2)
    s = 1 / T[..., 3, 3]
    return _sim3(Rt, -s[..., None] * mv(Rt, T[..., :3, 3]), s)
