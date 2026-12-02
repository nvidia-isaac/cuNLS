# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Float64 radial-velocity forward model, regular eccentric coordinates, and exact Jacobians.

Each planet is parameterized by five unconstrained coordinates:

    q_p = (log P_p, log K_p, u_p, v_p, lambda_{0,p})

where (h_p, k_p) = e_p * (cos omega_p, sin omega_p) is obtained from (u_p, v_p) via a smooth
radial hyperbolic-tangent disk map bounded strictly inside e < ECC_MAX (0.8). Unlike polar
(e, omega) or sqrt(e) coordinates, the forward model and its analytic derivatives remain C^infinity
at circular orbits (e = 0).

Reference epoch t_0 is explicit and fixed across all submodels of a dataset. Measurement
uncertainties sigma_i are treated as fixed Gaussian errors (no free jitter parameter).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

ECC_MAX: float = 0.8
_LOG_CLAMP: float = 20.0
_KEPLER_RV_CONST: float = 28.4329


def eccentric_disk(u: float, v: float) -> Tuple[np.ndarray, np.ndarray]:
    """Map unconstrained (u, v) in R^2 to (h, k) inside the open disk e < ECC_MAX.

    Returns both the 2-vector (h, k) and its 2x2 Jacobian d(h, k) / d(u, v).
    Uses a fourth-order Taylor series near the origin (r < 1e-5) to avoid removable 0/0 division.
    """
    scale = max(abs(u), abs(v))
    if scale < 1e-5:
        radius = math.hypot(u, v)
        if radius < 1e-5:
            r2 = radius * radius
            factor = ECC_MAX * (1.0 - r2 / 3.0 + 2.0 * r2 * r2 / 15.0)
            derivative = ECC_MAX * (-2.0 / 3.0 + 8.0 * r2 / 15.0)
            z = np.array([u, v], dtype=float)
            jac = factor * np.eye(2) + derivative * np.outer(z, z)
            return factor * z, jac

    su = u / scale
    sv = v / scale
    norm_s = math.hypot(su, sv)
    unit = np.array([su / norm_s, sv / norm_s], dtype=float)
    radius = scale * norm_s
    t = math.tanh(radius)
    factor = 0.0 if math.isinf(radius) else ECC_MAX * t / radius
    radial_deriv = ECC_MAX * (1.0 - t * t)
    jac = factor * np.eye(2) + (radial_deriv - factor) * np.outer(unit, unit)
    return (ECC_MAX * t) * unit, jac


def eccentric_longitude(longitude: np.ndarray, h: float, k: float) -> np.ndarray:
    """Solve F - h * sin(F) + k * cos(F) = longitude via safeguarded Newton-bisection."""
    wrapped = (np.asarray(longitude, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi
    ecc = math.hypot(h, k)
    lo = wrapped - ecc
    hi = wrapped + ecc
    value = wrapped.copy()
    for _ in range(64):
        residual = value - h * np.sin(value) + k * np.cos(value) - wrapped
        if np.max(np.abs(residual), initial=0.0) < 2e-14:
            break
        lo = np.where(residual < 0.0, value, lo)
        hi = np.where(residual >= 0.0, value, hi)
        denom = 1.0 - h * np.cos(value) - k * np.sin(value)
        newton = value - residual / denom
        value = np.where((newton > lo) & (newton < hi), newton, 0.5 * (lo + hi))
    final_res = np.max(np.abs(value - h * np.sin(value) + k * np.cos(value) - wrapped), initial=0.0)
    if final_res > 1e-11:
        raise RuntimeError(
            f"eccentric_longitude: Kepler solver did not converge (max residual {final_res:.3e}, "
            "expected <= 1e-11). Fix: ensure (h, k) satisfies hypot(h, k) < 1."
        )
    return value


def planet_value_jacobian(parameters: Sequence[float], dt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate single-planet radial velocity (m/s) and its (N, 5) analytic Jacobian."""
    q = np.asarray(parameters, dtype=float)
    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError(
            f"planet_value_jacobian: invalid orbital state (got shape {q.shape}, "
            "expected 5 finite coordinates). Fix: pass [log_P, log_K, u, v, lambda_0]."
        )
    period, amp = np.exp(np.clip(q[:2], -_LOG_CLAMP, _LOG_CLAMP))
    (h, k), disk_jac = eccentric_disk(float(q[2]), float(q[3]))
    n_dt = 2.0 * np.pi * np.asarray(dt, dtype=float) / period
    ecc_long = eccentric_longitude(q[4] + n_dt, float(h), float(k))

    c = np.cos(ecc_long)
    s = np.sin(ecc_long)
    b = math.sqrt(1.0 - h * h - k * k)
    beta = 1.0 / (1.0 + b)
    aa = 1.0 - beta * k * k
    bb = beta * h * k
    denominator = 1.0 - h * c - k * s
    numerator = aa * c + bb * s - h
    value = amp * (numerator / denominator + h)

    dh = np.zeros(5, dtype=float)
    dk = np.zeros(5, dtype=float)
    dh[2:4], dk[2:4] = disk_jac
    dl = np.zeros((len(n_dt), 5), dtype=float)
    if -_LOG_CLAMP < q[0] < _LOG_CLAMP:
        dl[:, 0] = -n_dt
    dl[:, 4] = 1.0

    df = (dl + s[:, None] * dh - c[:, None] * dk) / denominator[:, None]
    dbeta = beta * beta * (h * dh + k * dk) / b
    da = -dbeta * k * k - 2.0 * beta * k * dk
    db = dbeta * h * k + beta * (dh * k + h * dk)
    dc = c[:, None] * da + s[:, None] * db + (-aa * s + bb * c)[:, None] * df - dh
    dd = -c[:, None] * dh - s[:, None] * dk + (h * s - k * c)[:, None] * df
    jac = amp * ((dc * denominator[:, None] - numerator[:, None] * dd) / (denominator[:, None] ** 2) + dh)
    if -_LOG_CLAMP < q[1] < _LOG_CLAMP:
        jac[:, 1] += value
    return value, jac


def value_jacobian(
    parameters: Sequence[float],
    times: Sequence[float],
    instruments: Sequence[int],
    n_planets: int,
    n_instruments: int,
    epoch: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate multi-planet radial velocity plus per-instrument offsets and exact Jacobian."""
    p = np.asarray(parameters, dtype=float)
    t = np.asarray(times, dtype=float)
    inst = np.asarray(instruments, dtype=int)
    expected_dim = 5 * n_planets + n_instruments
    if p.shape != (expected_dim,) or not np.isfinite(p).all():
        raise ValueError(
            f"value_jacobian: invalid state vector (got shape {p.shape}, expected ({expected_dim},) "
            "with finite entries). Fix: pass 5 * n_planets + n_instruments finite parameters."
        )
    if t.ndim != 1 or inst.shape != t.shape or not np.isfinite(t).all():
        raise ValueError(
            "value_jacobian: invalid observation arrays (expected matching 1D finite times and instruments)."
        )
    if (inst < 0).any() or (inst >= n_instruments).any():
        raise ValueError(
            f"value_jacobian: instrument index out of range [0, {n_instruments})."
        )

    dt = t - float(epoch)
    pred = np.zeros(len(t), dtype=float)
    jac = np.zeros((len(t), len(p)), dtype=float)
    for planet in range(n_planets):
        start = 5 * planet
        values, derivative = planet_value_jacobian(p[start : start + 5], dt)
        pred += values
        jac[:, start : start + 5] = derivative
    pred += p[5 * n_planets + inst]
    jac[np.arange(len(t)), 5 * n_planets + inst] = 1.0
    return pred, jac


def encode_planet(
    period: float,
    amplitude: float,
    eccentricity: float = 0.0,
    omega: float = 0.0,
    longitude: float = 0.0,
) -> List[float]:
    """Encode physical Keplerian parameters into regular coordinates [log P, log K, u, v, l_0]."""
    if not (period > 0.0 and amplitude > 0.0 and 0.0 <= eccentricity < ECC_MAX):
        raise ValueError(
            f"encode_planet: orbit outside regular domain (got P={period}, K={amplitude}, "
            f"e={eccentricity}; expected P > 0, K > 0, 0 <= e < {ECC_MAX})."
        )
    radius = float(np.arctanh(eccentricity / ECC_MAX))
    return [
        math.log(period),
        math.log(amplitude),
        radius * math.cos(omega),
        radius * math.sin(omega),
        float(longitude),
    ]


def decode_planets(
    parameters: Sequence[float],
    n_planets: int,
    star_mass: float = 1.0,
) -> List[Dict[str, float]]:
    """Decode optimizer state vector into Stargazer physical planet dictionaries."""
    planets: List[Dict[str, float]] = []
    for i in range(n_planets):
        q = parameters[5 * i : 5 * i + 5]
        period, amp = np.exp(np.clip(q[:2], -_LOG_CLAMP, _LOG_CLAMP))
        (h, k), _ = eccentric_disk(float(q[2]), float(q[3]))
        ecc = math.hypot(float(h), float(k))
        mass = (
            float(amp)
            * math.sqrt(1.0 - ecc * ecc)
            / _KEPLER_RV_CONST
            * (float(star_mass) ** (2.0 / 3.0))
            * ((float(period) / 365.25) ** (1.0 / 3.0))
        )
        planets.append(
            {
                "P_days": float(period),
                "K_ms": float(amp),
                "e": float(ecc),
                "omega_rad": float(math.atan2(float(k), float(h)) % (2.0 * np.pi)),
                "l_rad": float(float(q[4]) % (2.0 * np.pi)),
                "Omega_rad": 0.0,
                "inc_rad": 0.0,
                "m_sin_i_mjup": float(mass),
            }
        )
    return planets


def fit_cpu_reference(
    initial: Sequence[float],
    times: Sequence[float],
    y: Sequence[float],
    sigma: Sequence[float],
    instruments: Sequence[int],
    n_planets: int,
    n_instruments: int,
    epoch: float,
    max_nfev: int = 160,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Float64 SciPy Trust-Region Reflective reference fit for unit testing and parity checks."""
    y_arr = np.asarray(y, dtype=float)
    s_arr = np.asarray(sigma, dtype=float)
    if not np.isfinite(y_arr).all() or not np.isfinite(s_arr).all() or (s_arr <= 0.0).any():
        raise ValueError("fit_cpu_reference: y and sigma must be finite with sigma > 0.")

    def evaluate(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return value_jacobian(p, times, instruments, n_planets, n_instruments, epoch)

    result = least_squares(
        lambda p: (evaluate(p)[0] - y_arr) / s_arr,
        np.asarray(initial, dtype=float),
        jac=lambda p: evaluate(p)[1] / s_arr[:, None],
        max_nfev=max_nfev,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
    )
    return result.x, {
        "converged": bool(result.success),
        "nfev": int(result.nfev),
        "status": int(result.status),
    }


def statistics(
    parameters: Sequence[float],
    times: Sequence[float],
    y: Sequence[float],
    sigma: Sequence[float],
    instruments: Sequence[int],
    n_planets: int,
    n_instruments: int,
    epoch: float,
) -> Dict[str, Any]:
    """Compute float64 in-sample fit statistics (RMS, chi^2, Gaussian log-likelihood, BIC, rank)."""
    p = np.asarray(parameters, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    s_arr = np.asarray(sigma, dtype=float)
    prediction, jac = value_jacobian(p, times, instruments, n_planets, n_instruments, epoch)
    residual = y_arr - prediction
    chi2 = float(np.sum((residual / s_arr) ** 2))
    loglike = -0.5 * (chi2 + float(np.sum(np.log(2.0 * np.pi * s_arr * s_arr))))
    rank = int(np.linalg.matrix_rank(jac / s_arr[:, None]))

    warnings: List[str] = []
    if rank < len(p):
        warnings.append("rank_deficient")
    if any(abs(float(x)) >= _LOG_CLAMP for i, x in enumerate(p[: 5 * n_planets]) if i % 5 < 2):
        warnings.append("overflow_guard_hit")

    return {
        "rms_ms": float(np.sqrt(np.mean(residual * residual))),
        "chi2": chi2,
        "log_likelihood": loglike,
        "bic": -2.0 * loglike + len(p) * math.log(len(times)),
        "parameters_counted": len(p),
        "rank": rank,
        "warnings": warnings,
    }


def period_peaks(
    times: Sequence[float],
    y: Sequence[float],
    sigma: Sequence[float],
    instruments: Sequence[int],
    min_period: float = 2.0,
    max_period: Optional[float] = None,
    count: int = 8,
) -> List[Dict[str, float]]:
    """Extract distinct Lomb-Scargle periodogram peaks after per-instrument weighted demeaning."""
    from astropy.timeseries import LombScargle

    t_arr = np.asarray(times, dtype=float)
    y_arr = np.asarray(y, dtype=float).copy()
    s_arr = np.asarray(sigma, dtype=float)
    inst_arr = np.asarray(instruments, dtype=int)

    for inst in np.unique(inst_arr):
        mask = inst_arr == inst
        weights = 1.0 / (s_arr[mask] ** 2)
        y_arr[mask] -= np.average(y_arr[mask], weights=weights)

    upper = 2.0 * float(np.ptp(t_arr)) if max_period is None else float(max_period)
    if not (0.0 < min_period < upper):
        raise ValueError(
            f"period_peaks: invalid period bounds (got min_period={min_period}, max_period={upper}; "
            "expected 0 < min_period < max_period)."
        )

    min_freq = 1.0 / upper
    max_freq = 1.0 / float(min_period)
    with np.errstate(divide="ignore", invalid="ignore"):
        frequency, power = LombScargle(t_arr, y_arr, s_arr).autopower(
            minimum_frequency=min_freq,
            maximum_frequency=max_freq,
            samples_per_peak=8,
        )
    valid = (
        (frequency >= min_freq)
        & (frequency <= max_freq)
        & np.isfinite(frequency)
        & np.isfinite(power)
    )
    frequency = frequency[valid]
    power = power[valid]
    if power.size == 0:
        return []

    periods = np.clip(1.0 / frequency, float(min_period), upper)

    if power.size == 1:
        local_max = np.array([0], dtype=int)
    else:
        left_ok = np.empty(power.size, dtype=bool)
        right_ok = np.empty(power.size, dtype=bool)
        left_ok[0] = True
        left_ok[1:] = power[1:] >= power[:-1]
        right_ok[-1] = True
        right_ok[:-1] = power[:-1] >= power[1:]
        local_max = np.flatnonzero(left_ok & right_ok)

    peaks: List[Dict[str, float]] = []
    for idx in local_max[np.argsort(power[local_max])[::-1]]:
        period = float(periods[idx])
        if any(abs(math.log(period / prev["period_days"])) < 0.03 for prev in peaks):
            continue
        peaks.append({"period_days": period, "power": float(power[idx])})
        if len(peaks) >= count:
            break
    return peaks


def initialize_state(
    periods: Sequence[float],
    times: Sequence[float],
    y: Sequence[float],
    sigma: Sequence[float],
    instruments: Sequence[int],
    n_instruments: int,
    epoch: float,
) -> np.ndarray:
    """Closed-form weighted linear least-squares circular warm-start for periods + offsets."""
    t_arr = np.asarray(times, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    s_arr = np.asarray(sigma, dtype=float)
    inst_arr = np.asarray(instruments, dtype=int)

    columns: List[np.ndarray] = []
    for period in periods:
        phase = 2.0 * np.pi * (t_arr - float(epoch)) / float(period)
        columns.append(np.cos(phase))
        columns.append(np.sin(phase))
    for i in range(n_instruments):
        columns.append((inst_arr == i).astype(float))

    design = np.column_stack(columns)
    weights = 1.0 / s_arr
    coefficients = np.linalg.lstsq(design * weights[:, None], y_arr * weights, rcond=None)[0]

    state: List[float] = []
    for i, period in enumerate(periods):
        a = float(coefficients[2 * i])
        b = float(coefficients[2 * i + 1])
        amp = max(math.hypot(a, b), 0.1)
        longitude = math.atan2(-b, a)
        state.extend(encode_planet(float(period), amp, eccentricity=0.0, omega=0.0, longitude=longitude))
    state.extend(float(c) for c in coefficients[2 * len(periods) :])
    return np.asarray(state, dtype=float)
