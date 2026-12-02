# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched multi-start radial-velocity solver built on pycunls and NVIDIA Warp.

All restarts in an ``RVBatchSolver`` share the public observation arrays, planet count, and
spectrograph count, while running as independent Levenberg-Marquardt subproblems via
``Problem.set_problem_partition`` (each restart has its own adaptive damping and convergence check).

GPU optimization runs in float32 using an analytic Warp factor kernel; returned states are always
re-evaluated in float64 by ``cunls_stargazer.kepler.statistics`` before ranking or submission.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
import hashlib
import json
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import warp as wp

import pycunls
from pycunls.warp import WarpFactorBatch

from cunls_stargazer.kepler import ECC_MAX, encode_planet, value_jacobian

wp.init()

_TWO_PI = 6.283185307179586
_PI = 3.141592653589793
_ECC_MAX_F32 = 0.8


@wp.func
def _partial_deriv(
    j: int,
    raw_logp: float,
    raw_loga: float,
    ndt: float,
    u: float,
    v: float,
    factor: float,
    dfactor: float,
    h: float,
    k: float,
    c: float,
    s: float,
    b: float,
    beta: float,
    aa: float,
    bb: float,
    num: float,
    inv_d: float,
    inv_d2: float,
    amp: float,
    planet_val: float,
) -> float:
    """Analytic partial derivative d(v_p)/d(q_{p,j}) for coordinate j in {0, 1, 2, 3, 4}."""
    dh = float(0.0)
    dk = float(0.0)
    dl = float(0.0)
    if j == 0 and raw_logp > -20.0 and raw_logp < 20.0:
        dl = -ndt
    elif j == 2:
        dh = factor + dfactor * u * u
        dk = dfactor * u * v
    elif j == 3:
        dh = dfactor * u * v
        dk = factor + dfactor * v * v
    elif j == 4:
        dl = 1.0

    df = (dl + s * dh - c * dk) * inv_d
    dbeta = beta * beta * (h * dh + k * dk) / b
    da = -dbeta * k * k - 2.0 * beta * k * dk
    db = dbeta * h * k + beta * (dh * k + h * dk)
    dc = c * da + s * db + (-aa * s + bb * c) * df - dh
    dd = -c * dh - s * dk + (h * s - k * c) * df
    deriv = amp * ((dc / inv_d - num * dd) * inv_d2 + dh)
    if j == 1 and raw_loga > -20.0 and raw_loga < 20.0:
        deriv = deriv + planet_val
    return deriv


@wp.kernel
def _rv_kepler_kernel(
    dt: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    sigma: wp.array(dtype=wp.float32),
    instruments: wp.array(dtype=wp.int32),
    n_planets: int,
    n_obs: int,
    dim: int,
    factor_ids: wp.array(dtype=wp.int32),
    states: wp.array2d(dtype=wp.uint64),
    residuals: wp.array2d(dtype=wp.float32),
    jacobians: wp.array3d(dtype=wp.float32),
):
    """Evaluate weighted Keplerian RV residual and analytic Jacobian for one (restart, epoch) item."""
    item = wp.tid()
    obs = factor_ids[item] % n_obs
    p = wp.array(ptr=states[item, 0], shape=(dim,), dtype=wp.float32)

    dt_val = dt[obs]
    sig = sigma[obs]
    inv_sig = 1.0 / sig
    inst = instruments[obs]

    offset_base = 5 * n_planets
    prediction = p[offset_base + inst]
    write_jac = jacobians.shape[0] > 0
    good = wp.isfinite(prediction)

    if write_jac:
        for idx in range(offset_base, dim):
            jacobians[item, 0, idx] = inv_sig if (idx - offset_base) == inst else 0.0

    for planet in range(n_planets):
        o = 5 * planet
        raw_logp = p[o]
        raw_loga = p[o + 1]
        logp = wp.min(20.0, wp.max(-20.0, raw_logp))
        loga = wp.min(20.0, wp.max(-20.0, raw_loga))
        period = wp.exp(logp)
        amp = wp.exp(loga)
        u = p[o + 2]
        v = p[o + 3]

        radius = wp.sqrt(u * u + v * v)
        factor = float(0.0)
        dfactor = float(0.0)
        if radius < 1.0e-4:
            r2 = radius * radius
            factor = _ECC_MAX_F32 * (1.0 - r2 / 3.0 + 2.0 * r2 * r2 / 15.0)
            dfactor = _ECC_MAX_F32 * (-2.0 / 3.0 + 8.0 * r2 / 15.0)
        else:
            tr = wp.tanh(radius)
            factor = _ECC_MAX_F32 * tr / radius
            dfactor = _ECC_MAX_F32 * (radius * (1.0 - tr * tr) - tr) / (radius * radius * radius)

        h = factor * u
        k = factor * v
        ecc = wp.sqrt(h * h + k * k)
        ndt = _TWO_PI * dt_val / period
        raw_long = p[o + 4] + ndt
        longitude = raw_long - _TWO_PI * wp.floor((raw_long + _PI) / _TWO_PI)

        lo = longitude - ecc
        hi = longitude + ecc
        ecc_long = longitude
        iteration = int(0)
        while iteration < 40:
            rr = ecc_long - h * wp.sin(ecc_long) + k * wp.cos(ecc_long) - longitude
            if wp.abs(rr) < 2.0e-7:
                break
            if rr < 0.0:
                lo = ecc_long
            else:
                hi = ecc_long
            denom_f = 1.0 - h * wp.cos(ecc_long) - k * wp.sin(ecc_long)
            nxt = ecc_long - rr / denom_f
            if nxt > lo and nxt < hi:
                ecc_long = nxt
            else:
                ecc_long = 0.5 * (lo + hi)
            iteration = iteration + 1

        c = wp.cos(ecc_long)
        s = wp.sin(ecc_long)
        b = wp.sqrt(wp.max(1.0e-12, 1.0 - h * h - k * k))
        beta = 1.0 / (1.0 + b)
        aa = 1.0 - beta * k * k
        bb = beta * h * k
        denom = 1.0 - h * c - k * s
        num = aa * c + bb * s - h
        inv_d = 1.0 / denom
        inv_d2 = inv_d * inv_d
        planet_val = amp * (num * inv_d + h)
        prediction = prediction + planet_val
        good = good and wp.isfinite(planet_val)

        for j in range(5):
            deriv = _partial_deriv(
                j, raw_logp, raw_loga, ndt, u, v, factor, dfactor,
                h, k, c, s, b, beta, aa, bb, num, inv_d, inv_d2, amp, planet_val,
            )
            good = good and wp.isfinite(deriv)
            if write_jac:
                jacobians[item, 0, o + j] = deriv * inv_sig

    if good:
        residuals[item, 0] = (prediction - y[obs]) * inv_sig
    else:
        residuals[item, 0] = 1.0e6
        if write_jac:
            for idx in range(dim):
                jacobians[item, 0, idx] = 0.0


def _validate_observation_inputs(
    times: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    instruments: np.ndarray,
    n_instruments: int,
    epoch: float,
    caller: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate observation arrays before casting instrument indices, hashing layouts, or uploading to GPU."""
    t_arr = np.asarray(times, dtype=np.float64)
    y_f64 = np.asarray(y, dtype=np.float64)
    s_f64 = np.asarray(sigma, dtype=np.float64)
    raw_inst = np.asarray(instruments)
    if raw_inst.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"{caller}: instruments must contain integer indices (got dtype {raw_inst.dtype}). "
            "Fix: pass 1D integer indices in [0, n_instruments)."
        )
    if (
        t_arr.ndim != 1
        or t_arr.size < 1
        or y_f64.shape != t_arr.shape
        or s_f64.shape != t_arr.shape
        or raw_inst.shape != t_arr.shape
    ):
        raise ValueError(
            f"{caller}: observation arrays must be nonempty 1D arrays with matching shapes "
            f"(got times={t_arr.shape}, y={y_f64.shape}, sigma={s_f64.shape}, instruments={raw_inst.shape}). "
            "Fix: pass matching 1D arrays with at least one observation."
        )
    with np.errstate(over="ignore"):
        y_f32 = y_f64.astype(np.float32)
        s_f32 = s_f64.astype(np.float32)
    if (
        not np.isfinite(t_arr).all()
        or not np.isfinite(y_f64).all()
        or not np.isfinite(y_f32).all()
        or not np.isfinite(s_f64).all()
        or not np.isfinite(s_f32).all()
        or (s_f64 <= 0.0).any()
        or (s_f32 <= 0.0).any()
        or not np.isfinite(float(epoch))
    ):
        raise ValueError(
            f"{caller}: times, y, sigma, and epoch must be finite with sigma > 0. "
            "Fix: filter non-finite observations and ensure strictly positive uncertainties."
        )
    with np.errstate(divide="ignore", over="ignore"):
        inv_s_f32 = np.float32(1.0) / s_f32
    if not np.isfinite(inv_s_f32).all():
        raise ValueError(
            f"{caller}: sigma contains values too small for a finite float32 reciprocal "
            f"(min sigma={float(s_f64.min()):.3e}). "
            "Fix: pass uncertainties whose reciprocal 1/sigma is finite in float32 (>= ~1e-38)."
        )
    if int(n_instruments) < 1 or (raw_inst < 0).any() or (raw_inst >= int(n_instruments)).any():
        raise ValueError(
            f"{caller}: instrument index out of range [0, {n_instruments}) "
            f"(got min={int(raw_inst.min())}, max={int(raw_inst.max())}). "
            "Fix: remap instrument indices into [0, n_instruments)."
        )
    inst_arr = raw_inst.astype(np.int32, copy=False)
    return t_arr, y_f64, s_f64, inst_arr


class RVBatchSolver:
    """Reusable GPU Levenberg-Marquardt solver for one dataset and (batch_size, n_planets) layout."""

    def __init__(
        self,
        initial: np.ndarray,
        times: Sequence[float],
        y: Sequence[float],
        sigma: Sequence[float],
        instruments: Sequence[int],
        n_planets: int,
        n_instruments: int,
        epoch: float,
        device: int = 0,
        max_iterations: int = 80,
    ) -> None:
        if not (0 <= n_planets <= 7 and 1 <= n_instruments <= 6):
            raise ValueError(
                f"RVBatchSolver: unsupported model dimensions (got n_planets={n_planets}, "
                "n_instruments={n_instruments}; expected 0..7 planets and 1..6 instruments)."
            )
        begin = time.perf_counter()
        init_arr = np.asarray(initial, dtype=np.float32)
        if init_arr.ndim != 2 or init_arr.shape[0] < 1:
            raise ValueError(
                f"RVBatchSolver: initial must be 2D (batch, dim), got shape {init_arr.shape}."
            )
        self.batch_size, self.dim = init_arr.shape
        expected_dim = 5 * n_planets + n_instruments
        if self.dim != expected_dim:
            raise ValueError(
                f"RVBatchSolver: state dimension mismatch (got {self.dim}, expected {expected_dim})."
            )

        t_arr, y_f64, s_f64, inst_arr = _validate_observation_inputs(
            times, y, sigma, instruments, n_instruments, epoch, caller="RVBatchSolver.__init__"
        )
        y_arr = y_f64.astype(np.float32)
        s_arr = s_f64.astype(np.float32)
        self.n_obs = int(len(t_arr))
        self.n_planets = int(n_planets)
        self.n_instruments = int(n_instruments)
        self.device_index = int(device)
        self.wp_device = f"cuda:{self.device_index}"
        self.max_iterations = int(max_iterations)

        dt_arr = (t_arr - float(epoch)).astype(np.float32)
        if not np.isfinite(dt_arr).all():
            raise ValueError(
                "RVBatchSolver.__init__: (times - epoch) overflowed float32. "
                "Fix: pass finite observation times and reference epoch within float32 range."
            )
        total_factors = self.batch_size * self.n_obs

        with wp.ScopedDevice(self.wp_device):
            self.wp_stream = wp.Stream(self.wp_device)
            self.stream = pycunls.CudaStream(self.wp_stream)
            with wp.ScopedStream(self.wp_stream):
                self.states_gpu = wp.array(init_arr, dtype=wp.float32)
                self.dt_gpu = wp.array(dt_arr, dtype=wp.float32)
                self.y_gpu = wp.array(y_arr, dtype=wp.float32)
                self.sigma_gpu = wp.array(s_arr, dtype=wp.float32)
                self.inst_gpu = wp.array(inst_arr, dtype=wp.int32)
                self.problem_ids_gpu = wp.array(np.arange(self.batch_size, dtype=np.int32))
                self.state_indices_gpu = wp.array(
                    np.repeat(np.arange(self.batch_size, dtype=np.int32), self.n_obs)
                )

                self.state_batch = pycunls.VectorStateBatch(
                    self.states_gpu, self.batch_size, dim=self.dim
                )
                self.state_batch.set_num_active_states(self.batch_size)

                self.factor_batch = WarpFactorBatch(
                    _rv_kepler_kernel,
                    inputs=[
                        self.dt_gpu,
                        self.y_gpu,
                        self.sigma_gpu,
                        self.inst_gpu,
                        self.n_planets,
                        self.n_obs,
                        self.dim,
                    ],
                    residual_size=1,
                    state_sizes=[self.dim],
                    capacity=total_factors,
                    device=self.wp_device,
                )
                self.factor_batch.set_num_active_factors(total_factors)

                self.problem = pycunls.Problem()
                self.problem.add_state_batch(self.state_batch)
                self.problem.add_factor_batch(
                    self.factor_batch, [self.state_batch], self.state_indices_gpu
                )
                self.problem.set_problem_partition(self.batch_size, [self.problem_ids_gpu])
                if not self.problem.check_consistency():
                    raise RuntimeError("RVBatchSolver: partitioned Problem failed consistency check.")

                opts = pycunls.LevenbergMarquardtMinimizerOptions()
                opts.base_options.max_num_iterations = self.max_iterations
                opts.base_options.state_tolerance = 1e-6
                opts.base_options.cost_tolerance = 1e-8
                opts.base_options.reuse_structure = True
                self.minimizer = pycunls.LevenbergMarquardtMinimizer(opts)
            wp.synchronize_stream(self.wp_stream)

        self.setup_seconds = time.perf_counter() - begin

    def solve(self, initial: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run batched multi-start Levenberg-Marquardt optimization and return float64 states."""
        with wp.ScopedDevice(self.wp_device):
            if initial is not None:
                init_f32 = np.asarray(initial, dtype=np.float32)
                if init_f32.shape != (self.batch_size, self.dim):
                    raise ValueError(
                        f"RVBatchSolver.solve: shape {init_f32.shape} does not match "
                        f"cached layout ({self.batch_size}, {self.dim})."
                    )
                with wp.ScopedStream(self.wp_stream):
                    wp.copy(self.states_gpu, wp.array(init_f32, dtype=wp.float32))

            begin = time.perf_counter()
            summary = self.minimizer.minimize(self.stream, self.problem)
            elapsed = time.perf_counter() - begin

            reasons = self.minimizer.subproblem_termination_reasons()
            reason_names = [pycunls.TerminationReason(int(v)).name for v in reasons]
            structured = summary.to_dict()
            residuals = pycunls.evaluate(self.problem, self.stream).to_dict()
            issues = []
            if not summary.converged() or not residuals["all_finite"]:
                issues = [
                    {"severity": str(item.severity), "message": item.message}
                    for item in pycunls.diagnose(self.problem, self.stream)
                ]
            solved = self.states_gpu.numpy().astype(np.float64)

        diagnostics: Dict[str, Any] = {
            "wall_seconds": elapsed,
            "setup_seconds": self.setup_seconds,
            "solve_time_ms": float(structured.get("solve_time_ms") or (elapsed * 1000.0)),
            "iterations": int(summary.num_iterations),
            "initial_cost": float(summary.initial_cost),
            "final_cost": float(summary.final_cost),
            "iteration_costs": [float(v) for v in summary.iteration_costs],
            "precision": "float32",
            "eccentricity_max": ECC_MAX,
            "fixed_jitter": True,
            "independent_subproblems": self.batch_size,
            "iteration_limit_reached": any(name == "MaxIterations" for name in reason_names),
            "termination": structured,
            "restart_termination_reasons": reason_names,
            "restart_termination_counts": dict(Counter(reason_names)),
            "residual_evaluation": residuals,
            "diagnostic_issues": issues,
            "implementation": "pycunls WarpFactorBatch analytic eccentric-longitude RV; partitioned LM",
        }
        return solved, diagnostics


class RVSolverPool:
    """In-process LRU cache of ``RVBatchSolver`` instances keyed by observation & model layout."""

    def __init__(self, device: int = 0, max_cached_layouts: int = 8) -> None:
        self.device = int(device)
        self.max_cached_layouts = int(max_cached_layouts)
        self._cache: "OrderedDict[str, RVBatchSolver]" = OrderedDict()

    def solve(
        self,
        initial: np.ndarray,
        times: np.ndarray,
        y: np.ndarray,
        sigma: np.ndarray,
        instruments: np.ndarray,
        n_planets: int,
        n_instruments: int,
        epoch: float,
    ) -> Dict[str, Any]:
        """Solve a multi-start candidate batch, reusing cached GPU factor graphs when shapes match."""
        if not (0 <= n_planets <= 7 and 1 <= n_instruments <= 6):
            raise ValueError(
                f"RVSolverPool.solve: unsupported model dimensions (got n_planets={n_planets}, "
                "n_instruments={n_instruments}; expected 0..7 planets and 1..6 instruments)."
            )
        init_arr = np.asarray(initial, dtype=np.float64)
        t_arr, y_arr, s_arr, inst_arr = _validate_observation_inputs(
            times, y, sigma, instruments, n_instruments, epoch, caller="RVSolverPool.solve"
        )

        layout_hash = hashlib.sha256(
            json.dumps([list(init_arr.shape), int(n_planets), int(n_instruments), float(epoch)]).encode()
            + b"".join(a.tobytes() for a in (t_arr, y_arr, s_arr, inst_arr))
        ).hexdigest()
        request_hash = hashlib.sha256(layout_hash.encode() + init_arr.tobytes()).hexdigest()

        started = time.perf_counter()
        hit = layout_hash in self._cache
        if hit:
            solver = self._cache.pop(layout_hash)
            parameters, numerical = solver.solve(init_arr)
        else:
            solver = RVBatchSolver(
                init_arr, t_arr, y_arr, s_arr, inst_arr,
                n_planets=n_planets, n_instruments=n_instruments, epoch=epoch, device=self.device,
            )
            parameters, numerical = solver.solve()
        self._cache[layout_hash] = solver
        while len(self._cache) > self.max_cached_layouts:
            self._cache.popitem(last=False)

        return {
            "parameters": parameters,
            "numerical": numerical,
            "request_sha256": request_hash,
            "cache_hit": hit,
            "wall_seconds": time.perf_counter() - started,
        }


def verify_gpu_solver(device: int = 0) -> Dict[str, Any]:
    """Run synthetic numerical qualification (Jacobian check + multi-planet partitioned recovery)."""
    rng = np.random.default_rng(20261201)

    t = np.linspace(0.0, 20.0, 40)
    inst = np.arange(40) % 2
    q = np.array(encode_planet(11.3, 8.0, 0.26, 0.7, 0.4) + [2.0, -3.0], dtype=float)
    y = value_jacobian(q, t, inst, 1, 2, 0.0)[0]
    solver_jac = RVBatchSolver(np.array([q]), t, y, np.ones(40), inst, 1, 2, 0.0, device=device)
    jac_checks = pycunls.check_jacobians(
        solver_jac.problem, solver_jac.stream, step=1e-3, tolerance=0.03
    )
    if not jac_checks or not all(c.ok for c in jac_checks):
        raise RuntimeError(f"verify_gpu_solver: analytic Jacobian check failed: {jac_checks}")

    coverage = []
    for n_planets in (0, 1, 2, 4):
        for n_inst in (1, 3):
            times = np.sort(rng.uniform(0.0, 200.0, 120))
            inst_ids = np.arange(len(times)) % n_inst
            truth = []
            for p_idx in range(n_planets):
                truth.extend(encode_planet(3.7 * (1.91 ** p_idx), 2.5 + p_idx, 0.12, 0.3 + 0.2 * p_idx, 0.5))
            truth_arr = np.array(truth + list(np.linspace(-3.0, 4.0, n_inst)), dtype=float)
            clean_y = value_jacobian(truth_arr, times, inst_ids, n_planets, n_inst, 0.0)[0]
            starts = np.tile(truth_arr, (4, 1))
            starts[1:] += rng.normal(0.0, 0.003, starts[1:].shape)
            batch = RVBatchSolver(
                starts, times, clean_y, np.ones(len(times)), inst_ids,
                n_planets=n_planets, n_instruments=n_inst, epoch=0.0, device=device,
            )
            solved, info = batch.solve()
            mse = max(
                float(np.mean((value_jacobian(s, times, inst_ids, n_planets, n_inst, 0.0)[0] - clean_y) ** 2))
                for s in solved
            )
            if not np.isfinite(solved).all() or mse > 1e-2:
                raise RuntimeError(
                    f"verify_gpu_solver: failed on n_planets={n_planets}, n_instruments={n_inst}, mse={mse}"
                )
            coverage.append({"n_planets": n_planets, "n_instruments": n_inst, "max_mse": mse, "reasons": info["restart_termination_counts"]})

    return {
        "passed": True,
        "pycunls_version": pycunls.__version__,
        "warp_version": wp.__version__,
        "jacobian_relative_error": float(jac_checks[0].relative_error),
        "coverage": coverage,
    }
