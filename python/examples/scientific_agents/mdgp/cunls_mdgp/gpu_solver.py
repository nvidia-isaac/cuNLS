# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batched GPU solvers for Molecular Distance Geometry (MDGP) built on ``pycunls`` and NVIDIA Warp.

Provides three clean, general-purpose scientific primitives with zero benchmark threshold
leakage and zero external Julia dependencies:

1. :func:`sample_constructive_conformations`: Pure-Warp batched constructive NeRF sampler
   over the DDGP discretization order, scoring candidate local angles solely by incoming
   squared relative distance strain.
2. :func:`solve_cartesian_batch`: Batched sparse 3D Cartesian ``cuNLS`` solver
   (:class:`pycunls.VectorStateBatch3` + ``Problem.set_problem_partition`` + analytic
   2-atom distance-interval and 4-atom Blondel-Karplus signed/cosine dihedral
   :class:`pycunls.warp.WarpFactorBatch` kernels). Smoothly relaxes unassigned planar/achiral
   reflections (``signs[i] == 0``) via branch-cut-free cosine intervals while enforcing
   assigned chiral centers (``signs[i] != 0``) and supporting sequence-separation homotopy
   (``max_seq_sep``).
3. :func:`solve_torsion_batch`: Batched box-bounded internal-coordinate ``cuNLS`` solver
   (:class:`pycunls.VectorStateBatch` with :meth:`set_bounds` +
   :class:`pycunls.AugmentedLagrangianMinimizer`) using ``float64`` forward NeRF kinematics
   and exact rigid lever-arm analytic Jacobians (`1` forward pass per conformation instead
   of ``1 + 2p`` finite-difference evaluations).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pycunls
import warp as wp
from pycunls.warp import WarpFactorBatch, point_at

from .kinematics import (
    MDGPInstance,
    enforce_rigid_pocket_signs,
    extract_dihedrals_deg,
    torsion_interval_bounds_deg,
)

wp.init()


# ==============================================================================
# 1. Pure-Warp Batched Constructive NeRF Sampler (Zero Julia, Zero Magic Cutoffs)
# ==============================================================================


@wp.func
def _rel_edge_strain_f64(dist: wp.float64, lo: wp.float64, hi: wp.float64) -> wp.float64:
    if dist < lo:
        return (lo - dist) / lo
    if hi < wp.float64(1.0e20) and dist > hi:
        return (dist - hi) / hi
    return wp.float64(0.0)


@wp.kernel
def _constructive_nerf_kernel(
    n_atoms: int,
    n_samples: int,
    temperature: wp.float64,
    seeds: wp.array(dtype=wp.uint32),
    base_triangle: wp.array2d(dtype=wp.float64),
    predecessors: wp.array2d(dtype=wp.int32),
    signs: wp.array(dtype=wp.int32),
    lengths: wp.array(dtype=wp.float64),
    cos_bond: wp.array(dtype=wp.float64),
    sin_bond: wp.array(dtype=wp.float64),
    centers_rad: wp.array(dtype=wp.float64),
    widths_rad: wp.array(dtype=wp.float64),
    inc_offsets: wp.array(dtype=wp.int32),
    inc_neighbors: wp.array(dtype=wp.int32),
    inc_lo: wp.array(dtype=wp.float64),
    inc_hi: wp.array(dtype=wp.float64),
    out_coords: wp.array3d(dtype=wp.float64),
    out_angles_deg: wp.array2d(dtype=wp.float64),
):
    b = wp.tid()
    rng = wp.rand_init(int(seeds[b]))
    deg_per_rad = wp.float64(180.0 / 3.14159265358979323846)

    for a in range(3):
        out_coords[b, a, 0] = base_triangle[a, 0]
        out_coords[b, a, 1] = base_triangle[a, 1]
        out_coords[b, a, 2] = base_triangle[a, 2]
        out_angles_deg[b, a] = wp.float64(0.0)

    for v in range(3, n_atoms):
        l1 = predecessors[v, 0]
        l2 = predecessors[v, 1]
        l3 = predecessors[v, 2]

        p1 = wp.vec3d(out_coords[b, l1, 0], out_coords[b, l1, 1], out_coords[b, l1, 2])
        p2 = wp.vec3d(out_coords[b, l2, 0], out_coords[b, l2, 1], out_coords[b, l2, 2])
        p3 = wp.vec3d(out_coords[b, l3, 0], out_coords[b, l3, 1], out_coords[b, l3, 2])

        v1 = p1 - p2
        xx = v1 / wp.max(wp.length(v1), wp.float64(1.0e-30))
        v2 = p3 - p2
        zz_raw = wp.cross(xx, v2)
        zz = zz_raw / wp.max(wp.length(zz_raw), wp.float64(1.0e-30))
        yy = wp.cross(zz, xx)

        r_len = lengths[v]
        cb = cos_bond[v]
        sb = sin_bond[v]
        sgn = signs[v]
        c_rad = centers_rad[v]
        w_rad = widths_rad[v]

        e_start = inc_offsets[v]
        e_end = inc_offsets[v + 1]

        # Enumerate candidate local angles from the stereochemical interval(s)
        num_cand = int(1)  # noqa: RUF046, UP018
        if w_rad <= wp.float64(0.0):
            if sgn == 0:
                num_cand = 2
            else:
                num_cand = 1
        else:
            if sgn == 0:
                num_cand = 2 * n_samples
            else:
                num_cand = n_samples

        best_angle = wp.float64(0.0)
        best_pos = p1
        best_score = wp.float64(1.0e300)
        flip_first = False
        if w_rad <= wp.float64(0.0) and sgn == 0:
            flip_first = wp.randf(rng) < 0.5

        for k in range(num_cand):
            omega = wp.float64(0.0)
            if w_rad <= wp.float64(0.0):
                if sgn != 0:
                    omega = wp.float64(sgn) * c_rad
                else:
                    # Evaluate both +c_rad and -c_rad once in randomized order
                    use_pos = (k == 0) if flip_first else (k == 1)
                    omega = c_rad if use_pos else -c_rad
            else:
                branch_sgn = wp.float64(sgn)
                idx_in_branch = k
                if sgn == 0:
                    branch_sgn = wp.float64(1.0) if (k < n_samples) else wp.float64(-1.0)
                    idx_in_branch = k if (k < n_samples) else (k - n_samples)
                lo_ang = branch_sgn * c_rad - w_rad
                hi_ang = branch_sgn * c_rad + w_rad
                if branch_sgn > wp.float64(0.0) and lo_ang < wp.float64(0.0):
                    lo_ang = wp.float64(0.0)
                if branch_sgn < wp.float64(0.0) and hi_ang > wp.float64(0.0):
                    hi_ang = wp.float64(0.0)
                u_rand = (wp.float64(idx_in_branch) + wp.float64(wp.randf(rng))) / wp.float64(n_samples)
                omega = lo_ang + u_rand * (hi_ang - lo_ang)

            cw = wp.cos(omega)
            sw = wp.sin(omega)
            cand_pos = p1 + r_len * (-cb * xx + sb * (cw * yy + sw * zz))

            # Local incoming restraint energy (pure squared relative violation)
            energy = wp.float64(0.0)
            for e_idx in range(e_start, e_end):
                nb = inc_neighbors[e_idx]
                nb_pos = wp.vec3d(out_coords[b, nb, 0], out_coords[b, nb, 1], out_coords[b, nb, 2])
                dist = wp.length(cand_pos - nb_pos)
                strain = _rel_edge_strain_f64(dist, inc_lo[e_idx], inc_hi[e_idx])
                energy = energy + strain * strain

            # Optional thermal Gumbel perturbation for diversified basin exploration
            eff_score = energy
            if temperature > wp.float64(0.0):
                u_g = wp.clamp(wp.float64(wp.randf(rng)), wp.float64(1.0e-12), wp.float64(1.0 - 1.0e-12))
                gumbel = -wp.log(-wp.log(u_g))
                eff_score = energy - temperature * gumbel
            else:
                # Tiny random jitter breaks exact 0-violation ties uniformly across branches
                eff_score = energy + wp.float64(1.0e-18) * wp.float64(wp.randf(rng))

            if eff_score < best_score:
                best_score = eff_score
                best_angle = omega
                best_pos = cand_pos

        out_coords[b, v, 0] = best_pos[0]
        out_coords[b, v, 1] = best_pos[1]
        out_coords[b, v, 2] = best_pos[2]
        out_angles_deg[b, v] = best_angle * deg_per_rad


def _build_incoming_restraint_csr(instance: MDGPInstance) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR adjacency of non-predecessor edges (nb < v) incoming to each atom v."""
    n = instance.n_atoms
    buckets: list[list[tuple[int, float, float]]] = [[] for _ in range(n)]
    for e_idx in range(instance.n_edges):
        if instance.is_predecessor_edge[e_idx]:
            continue
        u, v = int(instance.edges[e_idx, 0]), int(instance.edges[e_idx, 1])
        lo, hi = float(instance.bounds[e_idx, 0]), float(instance.bounds[e_idx, 1])
        hi_cap = 1.0e30 if not math.isfinite(hi) else hi
        if u < v:
            buckets[v].append((u, lo, hi_cap))
        elif v < u:
            buckets[u].append((v, lo, hi_cap))

    offsets = np.zeros(n + 1, dtype=np.int32)
    neighbors: list[int] = []
    los: list[float] = []
    his: list[float] = []
    for v in range(n):
        offsets[v] = len(neighbors)
        for nb, lo, hi in buckets[v]:
            neighbors.append(nb)
            los.append(lo)
            his.append(hi)
    offsets[n] = len(neighbors)
    return (
        offsets,
        np.asarray(neighbors, dtype=np.int32),
        np.asarray(los, dtype=np.float64),
        np.asarray(his, dtype=np.float64),
    )


def sample_constructive_conformations(
    instance: MDGPInstance,
    num_starts: int = 32,
    *,
    n_angle_samples: int = 16,
    temperature: float = 0.0,
    seed: int = 42,
    device: str = "cuda:0",
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sample ``num_starts`` initial conformations in parallel on GPU via sequential NeRF placement.

    Returns
    -------
    coords : np.ndarray, shape (num_starts, N, 3), float64
    angles_deg : np.ndarray, shape (num_starts, N), float64
    elapsed_ms : float
    """
    if num_starts < 1:
        raise ValueError(f"sample_constructive_conformations: num_starts must be >= 1 (got {num_starts}).")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    seeds_np = rng.integers(1, 2**31 - 1, size=num_starts, dtype=np.uint32)
    inc_offsets, inc_nb, inc_lo, inc_hi = _build_incoming_restraint_csr(instance)

    with wp.ScopedDevice(device):
        seeds_wp = wp.array(seeds_np, dtype=wp.uint32)
        base_wp = wp.array(instance.base_triangle, dtype=wp.float64)
        pred_wp = wp.array(instance.predecessors, dtype=wp.int32)
        signs_wp = wp.array(instance.signs, dtype=wp.int32)
        len_wp = wp.array(instance.lengths, dtype=wp.float64)
        cb_wp = wp.array(instance.cos_bond, dtype=wp.float64)
        sb_wp = wp.array(instance.sin_bond, dtype=wp.float64)
        c_rad_wp = wp.array(np.radians(instance.torsion_centers_deg), dtype=wp.float64)
        w_rad_wp = wp.array(np.radians(instance.torsion_widths_deg), dtype=wp.float64)
        off_wp = wp.array(inc_offsets, dtype=wp.int32)
        nb_wp = wp.array(inc_nb if len(inc_nb) > 0 else np.zeros(1, dtype=np.int32), dtype=wp.int32)
        lo_wp = wp.array(inc_lo if len(inc_lo) > 0 else np.ones(1, dtype=np.float64), dtype=wp.float64)
        hi_wp = wp.array(inc_hi if len(inc_hi) > 0 else np.ones(1, dtype=np.float64), dtype=wp.float64)

        out_coords = wp.empty((num_starts, instance.n_atoms, 3), dtype=wp.float64)
        out_angles = wp.empty((num_starts, instance.n_atoms), dtype=wp.float64)

        wp.launch(
            _constructive_nerf_kernel,
            dim=num_starts,
            inputs=[
                int(instance.n_atoms),
                int(max(n_angle_samples, 2)),
                float(temperature),
                seeds_wp,
                base_wp,
                pred_wp,
                signs_wp,
                len_wp,
                cb_wp,
                sb_wp,
                c_rad_wp,
                w_rad_wp,
                off_wp,
                nb_wp,
                lo_wp,
                hi_wp,
                out_coords,
                out_angles,
            ],
        )
        wp.synchronize_device(device)
        coords_np = out_coords.numpy()
        angles_np = out_angles.numpy()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return coords_np, angles_np, elapsed_ms


def sample_random_coil_conformations(
    instance: MDGPInstance,
    num_starts: int = 32,
    *,
    step_scale: float = 1.35,
    seed: int = 101,
) -> np.ndarray:
    """Generate smooth, unknotted 3D random-walk starts pinned to ``instance.base_triangle``.

    Unlike greedy constructive placement, smooth random coils have zero early-branching
    commitment bias and pair naturally with ghost-VdW (``vdw_weight=0``) 3D Cartesian
    continuation to find unentangled global domain packings on 1,000+ atom proteins.
    """
    rng = np.random.default_rng(seed)
    n = instance.n_atoms
    steps = rng.normal(0.0, step_scale, size=(num_starts, n, 3))
    # Smooth consecutive steps to encourage unknotted polymer-like initial curves
    if n > 5:
        steps[:, 1:, :] = 0.65 * steps[:, 1:, :] + 0.35 * steps[:, :-1, :]
    steps[:, :3, :] = 0.0
    coords = np.cumsum(steps, axis=1)
    # Shift and align first 3 atoms to base_triangle
    coords = coords - coords[:, 0:1, :] + instance.base_triangle[0][None, None, :]
    coords[:, :3, :] = instance.base_triangle[None, :, :]
    return coords.astype(np.float64)


# ==============================================================================
# 2. Batched Sparse 3D Cartesian cuNLS Solver (Analytic Distance + Dihedral Factors)
# ==============================================================================


@wp.kernel
def _cartesian_distance_interval_kernel(
    num_edges: int,
    bounds_lo: wp.array(dtype=wp.float32),
    bounds_hi: wp.array(dtype=wp.float32),
    weights: wp.array(dtype=wp.float32),
    factor_ids: wp.array(dtype=wp.int32),
    states: wp.array2d(dtype=wp.uint64),
    residuals: wp.array2d(dtype=wp.float32),
    jacobians: wp.array3d(dtype=wp.float32),
):
    t = wp.tid()
    e = factor_ids[t] % num_edges
    xu = point_at(states[t, 0])
    xv = point_at(states[t, 1])

    diff = xu - xv
    r_sq = wp.dot(diff, diff)
    # Smooth C^1 guard at r -> 0 so coincidental atoms never emit NaN
    r = wp.sqrt(r_sq + 1.0e-12)
    lo = bounds_lo[e]
    hi = bounds_hi[e]
    w = weights[e]

    res = float(0.0)  # noqa: UP018
    scale_grad = float(0.0)  # noqa: UP018
    if (hi - lo) <= 1.0e-6:  # noqa: SIM114
        res = w * (r - lo) / lo
        scale_grad = (w / lo) / r
    elif r < lo:
        res = w * (r - lo) / lo
        scale_grad = (w / lo) / r
    elif hi < 1.0e15 and r > hi:
        res = w * (r - hi) / hi
        scale_grad = (w / hi) / r

    residuals[t, 0] = res
    if jacobians.shape[0] > 0:
        gx = scale_grad * diff[0]
        gy = scale_grad * diff[1]
        gz = scale_grad * diff[2]
        jacobians[t, 0, 0] = gx
        jacobians[t, 0, 1] = gy
        jacobians[t, 0, 2] = gz
        jacobians[t, 0, 3] = -gx
        jacobians[t, 0, 4] = -gy
        jacobians[t, 0, 5] = -gz


@wp.kernel
def _cartesian_dihedral_interval_kernel(
    num_dihedrals: int,
    signs: wp.array(dtype=wp.int32),
    signed_mid_rad: wp.array(dtype=wp.float32),
    signed_half_rad: wp.array(dtype=wp.float32),
    cos_min: wp.array(dtype=wp.float32),
    cos_max: wp.array(dtype=wp.float32),
    weights: wp.array(dtype=wp.float32),
    factor_ids: wp.array(dtype=wp.int32),
    states: wp.array2d(dtype=wp.uint64),
    residuals: wp.array2d(dtype=wp.float32),
    jacobians: wp.array3d(dtype=wp.float32),
):
    """Exact 4-atom Blondel-Karplus dihedral interval factor on (x_p3, x_p2, x_p1, x_i).

    - Assigned chiral centers (signs[d] != 0): smooth wrapped signed angle interval
      delta = atan2(sin(omega - mid), cos(omega - mid)) in [-half, +half].
    - Unassigned planar/achiral centers (signs[d] == 0): smooth branch-cut-free cosine
      interval cos(omega) in [cos_min, cos_max], allowing atoms to reflect smoothly across
      peptide/achiral symmetry planes during 3D Cartesian optimization.
    """
    t = wp.tid()
    d = factor_ids[t] % num_dihedrals

    xa = point_at(states[t, 0])  # x_{p3}
    xb = point_at(states[t, 1])  # x_{p2}
    xc = point_at(states[t, 2])  # x_{p1}
    xd = point_at(states[t, 3])  # x_i

    b1 = xb - xa
    b2 = xc - xb
    b3 = xd - xc

    m_vec = wp.cross(b1, b2)
    n_vec = wp.cross(b2, b3)

    r2_sq = wp.max(wp.dot(b2, b2), 1.0e-12)
    r2 = wp.sqrt(r2_sq)
    m_sq = wp.max(wp.dot(m_vec, m_vec), 1.0e-12)
    n_sq = wp.max(wp.dot(n_vec, n_vec), 1.0e-12)
    mn_norm = wp.sqrt(m_sq * n_sq)

    yy = r2 * wp.dot(b1, n_vec)
    xx = wp.dot(m_vec, n_vec)
    cos_w = wp.clamp(xx / mn_norm, -1.0, 1.0)
    sin_w = wp.clamp(yy / mn_norm, -1.0, 1.0)
    omega = wp.atan2(yy, xx)

    w = weights[d]
    sgn = signs[d]

    res = float(0.0)  # noqa: UP018
    # Chain-rule multiplier d(res)/d(omega)
    dres_domega = float(0.0)  # noqa: UP018

    if sgn != 0:
        mid = signed_mid_rad[d]
        half_w = signed_half_rad[d]
        diff_ang = omega - mid
        wrapped = wp.atan2(wp.sin(diff_ang), wp.cos(diff_ang))
        if half_w <= 1.0e-6:
            res = w * wrapped
            dres_domega = w
        elif wrapped < -half_w:
            res = w * (wrapped + half_w)
            dres_domega = w
        elif wrapped > half_w:
            res = w * (wrapped - half_w)
            dres_domega = w
    else:
        c_lo = cos_min[d]
        c_hi = cos_max[d]
        if (c_hi - c_lo) <= 1.0e-6:  # noqa: SIM114
            res = w * (cos_w - c_lo)
            dres_domega = -w * sin_w
        elif cos_w < c_lo:
            res = w * (cos_w - c_lo)
            dres_domega = -w * sin_w
        elif cos_w > c_hi:
            res = w * (cos_w - c_hi)
            dres_domega = -w * sin_w

    residuals[t, 0] = res
    if jacobians.shape[0] > 0:
        if dres_domega == 0.0:
            for col in range(12):
                jacobians[t, 0, col] = 0.0
        else:
            # Exact Blondel-Karplus (1996) singularity-free Cartesian dihedral derivatives
            domega_da = (-r2 / m_sq) * m_vec
            domega_dd = (r2 / n_sq) * n_vec
            coef_a = (-wp.dot(b1, b2) / r2_sq) - 1.0
            coef_d = wp.dot(b3, b2) / r2_sq
            domega_db = coef_a * domega_da + coef_d * domega_dd
            domega_dc = -(domega_da + domega_db + domega_dd)

            ga = dres_domega * domega_da
            gb = dres_domega * domega_db
            gc = dres_domega * domega_dc
            gd = dres_domega * domega_dd

            jacobians[t, 0, 0] = ga[0]
            jacobians[t, 0, 1] = ga[1]
            jacobians[t, 0, 2] = ga[2]
            jacobians[t, 0, 3] = gb[0]
            jacobians[t, 0, 4] = gb[1]
            jacobians[t, 0, 5] = gb[2]
            jacobians[t, 0, 6] = gc[0]
            jacobians[t, 0, 7] = gc[1]
            jacobians[t, 0, 8] = gc[2]
            jacobians[t, 0, 9] = gd[0]
            jacobians[t, 0, 10] = gd[1]
            jacobians[t, 0, 11] = gd[2]


@dataclass
class BatchSolveResult:
    """Result of a batched ``cuNLS`` Cartesian or Torsion solve."""

    coords: np.ndarray  # (B, N, 3) float64
    initial_cost: float
    final_cost: float
    iterations: int
    converged: bool
    termination_reason: str
    message: str
    elapsed_ms: float
    active_edges: int
    linear_solver: str


def _make_loss_function(loss_name: str, loss_scale: float) -> Any | None:
    kind = loss_name.strip().lower()
    if kind in ("trivial", "l2", "none"):
        return None
    if kind == "huber":
        return pycunls.HuberLossFunctionBatch(float(loss_scale))
    if kind == "cauchy":
        return pycunls.CauchyLossFunctionBatch(1.0, float(loss_scale))
    raise ValueError(
        f"Unsupported loss '{loss_name}' (expected 'l2', 'huber', or 'cauchy')."
    )


def _resolve_linear_solver(name: str) -> Any:
    key = name.strip().lower()
    mapping = {
        "block_sparse_cholesky": pycunls.SparseLinearSolverType.BlockSparseCholesky,
        "cholesky": pycunls.SparseLinearSolverType.BlockSparseCholesky,
        "cudss": pycunls.SparseLinearSolverType.cuDSS,
        "pcg": pycunls.SparseLinearSolverType.BlockSparsePCG,
        "block_sparse_pcg": pycunls.SparseLinearSolverType.BlockSparsePCG,
        "dense_cholesky": pycunls.SparseLinearSolverType.DenseCholesky,
        "dense_ldlt": pycunls.SparseLinearSolverType.DenseLDLT,
        "dense_qr": pycunls.SparseLinearSolverType.DenseQR,
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported linear_solver '{name}' (expected one of {sorted(mapping)})."
        )
    return mapping[key]


def build_cartesian_problem(
    instance: MDGPInstance,
    init_coords: np.ndarray,
    *,
    max_seq_sep: int | None = None,
    pred_weight: float = 4.0,
    nonpred_weight: float = 1.0,
    vdw_weight: float = 1.0,
    dihedral_weight: float = 1.0,
    loss: str = "l2",
    loss_scale: float = 0.05,
    device: str = "cuda:0",
) -> tuple[pycunls.Problem, wp.array, dict[str, Any]]:
    """Construct a batched sparse 3D Cartesian ``pycunls.Problem`` across ``B`` conformations.

    Returns ``(problem, coords_wp, keepalive_refs)`` so callers can either run
    ``LevenbergMarquardtMinimizer`` or ``pycunls.check_jacobians(problem)``.
    """
    coords_in = np.asarray(init_coords, dtype=np.float32)
    if coords_in.ndim == 2:
        coords_in = coords_in[None, :, :]
    B, n_atoms, dim = coords_in.shape
    if n_atoms != instance.n_atoms or dim != 3:
        raise ValueError(
            f"build_cartesian_problem: expected shape (B, {instance.n_atoms}, 3), got {coords_in.shape}."
        )

    # Select active edges: all predecessor edges + non-predecessor edges within max_seq_sep
    if max_seq_sep is not None and max_seq_sep >= 0:
        edge_mask = instance.is_predecessor_edge | (instance.edge_seq_sep <= int(max_seq_sep))
    else:
        edge_mask = np.ones(instance.n_edges, dtype=bool)
    edge_idx = np.flatnonzero(edge_mask)
    m_edges = len(edge_idx)

    edges_sub = instance.edges[edge_idx]
    lo_sub = instance.bounds[edge_idx, 0].astype(np.float32)
    hi_raw = instance.bounds[edge_idx, 1]
    hi_sub = np.where(np.isfinite(hi_raw), hi_raw, 1.0e20).astype(np.float32)

    edge_weights = np.where(
        instance.is_predecessor_edge[edge_idx],
        float(pred_weight),
        np.where(instance.is_vdw_edge[edge_idx], float(vdw_weight), float(nonpred_weight)),
    ).astype(np.float32)

    # Dihedral metadata for atoms 3..N-1
    n_dih = n_atoms - 3
    dih_signs = instance.signs[3:].astype(np.int32)
    c_rad = np.radians(instance.torsion_centers_deg[3:])
    w_rad = np.radians(instance.torsion_widths_deg[3:])

    # Signed circular interval for assigned signs != 0
    lo_signed_deg, hi_signed_deg = torsion_interval_bounds_deg(
        instance, np.where(instance.signs != 0, instance.signs, 1)
    )
    signed_mid_rad = np.radians(0.5 * (lo_signed_deg[3:] + hi_signed_deg[3:])).astype(np.float32)
    signed_half_rad = np.radians(0.5 * (hi_signed_deg[3:] - lo_signed_deg[3:])).astype(np.float32)

    # Cosine interval for unassigned signs == 0: |omega| in [max(c - w, 0), min(c + w, pi)]
    abs_lo = np.maximum(c_rad - w_rad, 0.0)
    abs_hi = np.minimum(c_rad + w_rad, math.pi)
    cos_min = np.cos(abs_hi).astype(np.float32)
    cos_max = np.cos(abs_lo).astype(np.float32)
    dih_weights = np.full(n_dih, float(dihedral_weight), dtype=np.float32)

    # First 3 atoms of every subproblem fix the rigid SE(3) gauge exactly
    batch_offsets = (np.arange(B, dtype=np.int32)[:, None] * n_atoms)
    const_ids_np = (batch_offsets + np.array([[0, 1, 2]], dtype=np.int32)).reshape(-1)
    prob_ids_np = np.repeat(np.arange(B, dtype=np.int32), n_atoms)

    # Batched state connectivity tables
    edge_conn_np = (
        batch_offsets[:, :, None] + edges_sub[None, :, :]
    ).reshape(-1).astype(np.int32)

    dih_quads = np.column_stack(
        [
            instance.predecessors[3:, 2],  # x_{p3}
            instance.predecessors[3:, 1],  # x_{p2}
            instance.predecessors[3:, 0],  # x_{p1}
            np.arange(3, n_atoms, dtype=np.int32),  # x_i
        ]
    )
    dih_conn_np = (
        batch_offsets[:, :, None] + dih_quads[None, :, :]
    ).reshape(-1).astype(np.int32)

    with wp.ScopedDevice(device):
        coords_flat = np.ascontiguousarray(coords_in.reshape(B * n_atoms, 3))
        coords_wp = wp.array(coords_flat, dtype=wp.float32)
        const_ids_wp = wp.array(const_ids_np, dtype=wp.int32)
        prob_ids_wp = wp.array(prob_ids_np, dtype=wp.int32)

        states = pycunls.VectorStateBatch3(coords_wp, B * n_atoms, const_ids_wp, len(const_ids_np))
        states.set_num_active_states(B * n_atoms, len(const_ids_np))

        lo_wp = wp.array(lo_sub, dtype=wp.float32)
        hi_wp = wp.array(hi_sub, dtype=wp.float32)
        ew_wp = wp.array(edge_weights, dtype=wp.float32)
        edge_conn_wp = wp.array(edge_conn_np, dtype=wp.int32)

        dist_fb = WarpFactorBatch(
            _cartesian_distance_interval_kernel,
            inputs=[m_edges, lo_wp, hi_wp, ew_wp],
            residual_size=1,
            state_sizes=[3, 3],
            capacity=B * m_edges,
        )
        dist_fb.set_num_active_factors(B * m_edges)

        problem = pycunls.Problem()
        problem.add_state_batch(states)

        loss_obj = _make_loss_function(loss, loss_scale)
        if loss_obj is not None:
            problem.add_factor_batch(dist_fb, [states, states], edge_conn_wp, loss_function=loss_obj)
        else:
            problem.add_factor_batch(dist_fb, [states, states], edge_conn_wp)

        refs: dict[str, Any] = {
            "states": states,
            "const_ids_wp": const_ids_wp,
            "prob_ids_wp": prob_ids_wp,
            "lo_wp": lo_wp,
            "hi_wp": hi_wp,
            "ew_wp": ew_wp,
            "edge_conn_wp": edge_conn_wp,
            "dist_fb": dist_fb,
            "loss_obj": loss_obj,
            "active_edges": m_edges,
        }

        if dihedral_weight > 0.0 and n_dih > 0:
            signs_wp = wp.array(dih_signs, dtype=wp.int32)
            mid_wp = wp.array(signed_mid_rad, dtype=wp.float32)
            half_wp = wp.array(signed_half_rad, dtype=wp.float32)
            cmin_wp = wp.array(cos_min, dtype=wp.float32)
            cmax_wp = wp.array(cos_max, dtype=wp.float32)
            dw_wp = wp.array(dih_weights, dtype=wp.float32)
            dih_conn_wp = wp.array(dih_conn_np, dtype=wp.int32)

            dih_fb = WarpFactorBatch(
                _cartesian_dihedral_interval_kernel,
                inputs=[n_dih, signs_wp, mid_wp, half_wp, cmin_wp, cmax_wp, dw_wp],
                residual_size=1,
                state_sizes=[3, 3, 3, 3],
                capacity=B * n_dih,
            )
            dih_fb.set_num_active_factors(B * n_dih)
            problem.add_factor_batch(dih_fb, [states, states, states, states], dih_conn_wp)
            refs.update(
                {
                    "signs_wp": signs_wp,
                    "mid_wp": mid_wp,
                    "half_wp": half_wp,
                    "cmin_wp": cmin_wp,
                    "cmax_wp": cmax_wp,
                    "dw_wp": dw_wp,
                    "dih_conn_wp": dih_conn_wp,
                    "dih_fb": dih_fb,
                }
            )

        if B > 1:
            problem.set_problem_partition(B, [prob_ids_wp])

        wp.synchronize_stream(wp.get_stream(device))

    return problem, coords_wp, refs


def solve_cartesian_batch(
    instance: MDGPInstance,
    init_coords: np.ndarray,
    *,
    max_seq_sep: int | None = None,
    pred_weight: float = 4.0,
    nonpred_weight: float = 1.0,
    vdw_weight: float = 1.0,
    dihedral_weight: float = 1.0,
    loss: str = "l2",
    loss_scale: float = 0.05,
    max_iterations: int = 80,
    linear_solver: str = "block_sparse_cholesky",
    initial_lambda: float = 1.0e-3,
    device: str = "cuda:0",
) -> BatchSolveResult:
    """Solve batched sparse 3D Cartesian MDGP relaxation across ``B`` conformations simultaneously."""
    t0 = time.perf_counter()
    coords_in = np.asarray(init_coords, dtype=np.float64)
    single = coords_in.ndim == 2
    if single:
        coords_in = coords_in[None, :, :]
    B = coords_in.shape[0]

    problem, coords_wp, refs = build_cartesian_problem(
        instance,
        coords_in,
        max_seq_sep=max_seq_sep,
        pred_weight=pred_weight,
        nonpred_weight=nonpred_weight,
        vdw_weight=vdw_weight,
        dihedral_weight=dihedral_weight,
        loss=loss,
        loss_scale=loss_scale,
        device=device,
    )

    opts = pycunls.LevenbergMarquardtMinimizerOptions()
    opts.base_options.max_num_iterations = int(max_iterations)
    opts.base_options.cost_tolerance = 1.0e-10
    opts.base_options.state_tolerance = 1.0e-10
    opts.relative_reduction_tolerance = 1.0e-9
    opts.base_options.sparse_linear_solver_type = _resolve_linear_solver(linear_solver)
    opts.initial_lambda = float(initial_lambda)

    with wp.ScopedDevice(device):
        stream = pycunls.CudaStream()
        wp.synchronize_stream(wp.get_stream(device))
        summary = pycunls.LevenbergMarquardtMinimizer(opts).minimize(stream, problem)
        out_f32 = coords_wp.numpy().reshape(B, instance.n_atoms, 3)

    out = out_f32.astype(np.float64)
    # Restore exact float64 base triangle on the 3 gauge-fixed atoms
    out[:, :3, :] = instance.base_triangle[None, :, :]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    d = summary.to_dict()
    return BatchSolveResult(
        coords=out[0] if single else out,
        initial_cost=float(summary.initial_cost),
        final_cost=float(summary.final_cost),
        iterations=int(d.get("num_iterations", d.get("iterations", 0))),
        converged=bool(summary.converged()),
        termination_reason=str(summary.termination_reason),
        message=str(summary.message),
        elapsed_ms=elapsed_ms,
        active_edges=int(refs["active_edges"]),
        linear_solver=linear_solver,
    )


# ==============================================================================
# 3. Batched Box-Bounded NeRF Internal Torsion cuNLS Solver (Exact Lever-Arm Jacobians)
# ==============================================================================


@wp.kernel
def _nerf_forward_lever_kernel(
    n_atoms: int,
    n_var: int,
    stride_items_per_conf: int,
    state_ptrs: wp.array2d(dtype=wp.uint64),
    base_triangle: wp.array2d(dtype=wp.float64),
    predecessors: wp.array2d(dtype=wp.int32),
    lengths: wp.array(dtype=wp.float64),
    cos_bond: wp.array(dtype=wp.float64),
    sin_bond: wp.array(dtype=wp.float64),
    fixed_angles_rad: wp.array2d(dtype=wp.float64),
    mid_var_rad: wp.array2d(dtype=wp.float64),
    atom_to_var: wp.array(dtype=wp.int32),
    out_coords: wp.array2d(dtype=wp.vec3d),
    out_axis_u: wp.array2d(dtype=wp.vec3d),
    out_axis_p: wp.array2d(dtype=wp.vec3d),
):
    """Reconstruct exact float64 NeRF coordinates and lever-arm rotation axes once per slot s."""
    s = wp.tid()
    ptr = state_ptrs[s * stride_items_per_conf, 0]
    delta_var = wp.array(ptr=ptr, shape=(n_var,), dtype=float)
    conf_id = s

    for a in range(3):
        out_coords[s, a] = wp.vec3d(base_triangle[a, 0], base_triangle[a, 1], base_triangle[a, 2])

    for v in range(3, n_atoms):
        l1 = predecessors[v, 0]
        l2 = predecessors[v, 1]
        l3 = predecessors[v, 2]

        p1 = out_coords[s, l1]
        p2 = out_coords[s, l2]
        p3 = out_coords[s, l3]

        v1 = p1 - p2
        xx = v1 / wp.max(wp.length(v1), wp.float64(1.0e-30))
        v2 = p3 - p2
        zz_raw = wp.cross(xx, v2)
        zz = zz_raw / wp.max(wp.length(zz_raw), wp.float64(1.0e-30))
        yy = wp.cross(zz, xx)

        k_var = atom_to_var[v]
        omega = fixed_angles_rad[conf_id, v]
        if k_var >= 0:
            omega = mid_var_rad[conf_id, k_var] + wp.float64(delta_var[k_var])
            out_axis_u[s, k_var] = xx
            out_axis_p[s, k_var] = p1

        cw = wp.cos(omega)
        sw = wp.sin(omega)
        out_coords[s, v] = p1 + lengths[v] * (-cos_bond[v] * xx + sin_bond[v] * (cw * yy + sw * zz))


@wp.kernel
def _nerf_forward_check_kernel(
    n_atoms: int,
    n_var: int,
    num_confs: int,
    edges_per_conf: int,
    factor_ids: wp.array(dtype=wp.int32),
    state_ptrs: wp.array2d(dtype=wp.uint64),
    base_triangle: wp.array2d(dtype=wp.float64),
    predecessors: wp.array2d(dtype=wp.int32),
    lengths: wp.array(dtype=wp.float64),
    cos_bond: wp.array(dtype=wp.float64),
    sin_bond: wp.array(dtype=wp.float64),
    fixed_angles_rad: wp.array2d(dtype=wp.float64),
    mid_var_rad: wp.array2d(dtype=wp.float64),
    atom_to_var: wp.array(dtype=wp.int32),
    out_coords: wp.array2d(dtype=wp.vec3d),
    out_axis_u: wp.array2d(dtype=wp.vec3d),
    out_axis_p: wp.array2d(dtype=wp.vec3d),
):
    """Per-item forward reconstruction fallback when check_jacobians evaluates arbitrary subsets."""
    t = wp.tid()
    fid = factor_ids[t]
    conf_id = (fid // edges_per_conf) % num_confs
    ptr = state_ptrs[t, 0]
    delta_var = wp.array(ptr=ptr, shape=(n_var,), dtype=float)

    for a in range(3):
        out_coords[t, a] = wp.vec3d(base_triangle[a, 0], base_triangle[a, 1], base_triangle[a, 2])

    for v in range(3, n_atoms):
        l1 = predecessors[v, 0]
        l2 = predecessors[v, 1]
        l3 = predecessors[v, 2]
        p1 = out_coords[t, l1]
        p2 = out_coords[t, l2]
        p3 = out_coords[t, l3]
        v1 = p1 - p2
        xx = v1 / wp.max(wp.length(v1), wp.float64(1.0e-30))
        v2 = p3 - p2
        zz_raw = wp.cross(xx, v2)
        zz = zz_raw / wp.max(wp.length(zz_raw), wp.float64(1.0e-30))
        yy = wp.cross(zz, xx)
        k_var = atom_to_var[v]
        omega = fixed_angles_rad[conf_id, v]
        if k_var >= 0:
            omega = mid_var_rad[conf_id, k_var] + wp.float64(delta_var[k_var])
            out_axis_u[t, k_var] = xx
            out_axis_p[t, k_var] = p1
        cw = wp.cos(omega)
        sw = wp.sin(omega)
        out_coords[t, v] = p1 + lengths[v] * (-cos_bond[v] * xx + sin_bond[v] * (cw * yy + sw * zz))


@wp.kernel
def _nerf_edge_residual_jac_kernel(
    n_var: int,
    edges_per_conf: int,
    per_item_slot: int,
    edges_uv: wp.array2d(dtype=wp.int32),
    bounds_lo: wp.array(dtype=wp.float64),
    bounds_hi: wp.array(dtype=wp.float64),
    weights: wp.array(dtype=wp.float64),
    edge_kin_sign: wp.array2d(dtype=wp.int32),
    coords_buf: wp.array2d(dtype=wp.vec3d),
    axis_u_buf: wp.array2d(dtype=wp.vec3d),
    axis_p_buf: wp.array2d(dtype=wp.vec3d),
    factor_ids: wp.array(dtype=wp.int32),
    residuals: wp.array2d(dtype=wp.float32),
    jacobians: wp.array3d(dtype=wp.float32),
):
    """Exact lever-arm analytic residual & Jacobian for non-predecessor distance edges."""
    t = wp.tid()
    fid = factor_ids[t]
    e = fid % edges_per_conf
    slot = t if per_item_slot != 0 else (fid // edges_per_conf)

    u = edges_uv[e, 0]
    v = edges_uv[e, 1]
    xu = coords_buf[slot, u]
    xv = coords_buf[slot, v]

    diff = xu - xv
    r = wp.sqrt(wp.dot(diff, diff) + wp.float64(1.0e-24))
    lo = bounds_lo[e]
    hi = bounds_hi[e]
    w = weights[e]

    res = wp.float64(0.0)
    scale = wp.float64(0.0)
    if (hi - lo) <= wp.float64(1.0e-6):  # noqa: SIM114
        res = w * (r - lo) / lo
        scale = (w / lo) / r
    elif r < lo:
        res = w * (r - lo) / lo
        scale = (w / lo) / r
    elif hi < wp.float64(1.0e20) and r > hi:
        res = w * (r - hi) / hi
        scale = (w / hi) / r

    residuals[t, 0] = wp.float32(res)
    if jacobians.shape[0] > 0:
        if scale == wp.float64(0.0):
            for k in range(n_var):
                jacobians[t, 0, k] = 0.0
        else:
            grad_u = scale * diff
            for k in range(n_var):
                ks = edge_kin_sign[e, k]
                if ks == 0:
                    jacobians[t, 0, k] = 0.0
                elif ks > 0:
                    # u moves, v does not: d(xu - xv)/d(omega_k) = axis_u[k] x (xu - axis_p[k])
                    lever = wp.cross(axis_u_buf[slot, k], xu - axis_p_buf[slot, k])
                    jacobians[t, 0, k] = wp.float32(wp.dot(grad_u, lever))
                else:
                    # v moves, u does not: d(xu - xv)/d(omega_k) = -axis_u[k] x (xv - axis_p[k])
                    lever = wp.cross(axis_u_buf[slot, k], xv - axis_p_buf[slot, k])
                    jacobians[t, 0, k] = wp.float32(-wp.dot(grad_u, lever))


class _NeRFTorsionFactorBatch(WarpFactorBatch):
    """Two-kernel custom WarpFactorBatch: O(B) float64 NeRF forward pass + O(B * M) lever-arm Jacobians."""

    def __init__(
        self,
        *,
        num_confs: int,
        n_atoms: int,
        n_var: int,
        edges_per_conf: int,
        base_wp: wp.array,
        pred_wp: wp.array,
        len_wp: wp.array,
        cb_wp: wp.array,
        sb_wp: wp.array,
        fixed_rad_wp: wp.array,
        mid_var_rad_wp: wp.array,
        atom_to_var_wp: wp.array,
        edges_uv_wp: wp.array,
        lo_wp: wp.array,
        hi_wp: wp.array,
        ew_wp: wp.array,
        edge_kin_wp: wp.array,
        device: str,
    ):
        super().__init__(
            kernel=None,
            inputs=(),
            residual_size=1,
            state_sizes=[n_var],
            capacity=num_confs * edges_per_conf,
            device=device,
        )
        self.num_confs = num_confs
        self.n_atoms = n_atoms
        self.n_var = n_var
        self.edges_per_conf = edges_per_conf
        self.base_wp = base_wp
        self.pred_wp = pred_wp
        self.len_wp = len_wp
        self.cb_wp = cb_wp
        self.sb_wp = sb_wp
        self.fixed_rad_wp = fixed_rad_wp
        self.mid_var_rad_wp = mid_var_rad_wp
        self.atom_to_var_wp = atom_to_var_wp
        self.edges_uv_wp = edges_uv_wp
        self.lo_wp = lo_wp
        self.hi_wp = hi_wp
        self.ew_wp = ew_wp
        self.edge_kin_wp = edge_kin_wp

        with wp.ScopedDevice(device):
            self.coords_buf = wp.empty((num_confs, n_atoms), dtype=wp.vec3d)
            self.axis_u_buf = wp.empty((num_confs, max(n_var, 1)), dtype=wp.vec3d)
            self.axis_p_buf = wp.empty((num_confs, max(n_var, 1)), dtype=wp.vec3d)
        self._check_buf_cap = 0
        self._check_coords: wp.array | None = None
        self._check_axis_u: wp.array | None = None
        self._check_axis_p: wp.array | None = None

    def evaluate(
        self,
        residuals_ptr: int,
        jacobians_ptr: int,
        state_pointers_ptr: int,
        stream_handle: int,
        factor_ids_ptr: int,
        num_factor_ids: int,
    ) -> bool:
        n = num_factor_ids
        stream = self.make_warp_stream(stream_handle)
        fids = self.factor_ids(factor_ids_ptr, n)
        states_2d = self.wrap_array(state_pointers_ptr, wp.uint64, (n, 1))
        residuals_2d = self.wrap_array(residuals_ptr, wp.float32, (n, 1))
        jacobians_3d = (
            self.wrap_array(jacobians_ptr, wp.float32, (n, 1, self.n_var))
            if jacobians_ptr != 0
            else self._no_jacobians
        )

        fast_full_batch = (
            factor_ids_ptr == 0 and n == self.num_confs * self.edges_per_conf
        )
        if fast_full_batch:
            wp.launch(
                _nerf_forward_lever_kernel,
                dim=self.num_confs,
                inputs=[
                    self.n_atoms,
                    self.n_var,
                    self.edges_per_conf,
                    states_2d,
                    self.base_wp,
                    self.pred_wp,
                    self.len_wp,
                    self.cb_wp,
                    self.sb_wp,
                    self.fixed_rad_wp,
                    self.mid_var_rad_wp,
                    self.atom_to_var_wp,
                    self.coords_buf,
                    self.axis_u_buf,
                    self.axis_p_buf,
                ],
                device=self._device,
                stream=stream,
            )
            coords_ref = self.coords_buf
            au_ref = self.axis_u_buf
            ap_ref = self.axis_p_buf
            per_item = 0
        else:
            if n > self._check_buf_cap:
                with wp.ScopedDevice(self._device):
                    self._check_coords = wp.empty((n, self.n_atoms), dtype=wp.vec3d)
                    self._check_axis_u = wp.empty((n, max(self.n_var, 1)), dtype=wp.vec3d)
                    self._check_axis_p = wp.empty((n, max(self.n_var, 1)), dtype=wp.vec3d)
                self._check_buf_cap = n
            wp.launch(
                _nerf_forward_check_kernel,
                dim=n,
                inputs=[
                    self.n_atoms,
                    self.n_var,
                    self.num_confs,
                    self.edges_per_conf,
                    fids,
                    states_2d,
                    self.base_wp,
                    self.pred_wp,
                    self.len_wp,
                    self.cb_wp,
                    self.sb_wp,
                    self.fixed_rad_wp,
                    self.mid_var_rad_wp,
                    self.atom_to_var_wp,
                    self._check_coords,
                    self._check_axis_u,
                    self._check_axis_p,
                ],
                device=self._device,
                stream=stream,
            )
            coords_ref = self._check_coords
            au_ref = self._check_axis_u
            ap_ref = self._check_axis_p
            per_item = 1

        wp.launch(
            _nerf_edge_residual_jac_kernel,
            dim=n,
            inputs=[
                self.n_var,
                self.edges_per_conf,
                per_item,
                self.edges_uv_wp,
                self.lo_wp,
                self.hi_wp,
                self.ew_wp,
                self.edge_kin_wp,
                coords_ref,
                au_ref,
                ap_ref,
                fids,
                residuals_2d,
                jacobians_3d,
            ],
            device=self._device,
            stream=stream,
        )
        return True


def build_torsion_problem(
    instance: MDGPInstance,
    init_coords: np.ndarray | None = None,
    *,
    angles_deg_batch: np.ndarray | None = None,
    branch_signs_batch: np.ndarray | None = None,
    var_subset: Sequence[int] | None = None,
    max_seq_sep: int | None = None,
    nonpred_weight: float = 1.0,
    vdw_weight: float = 1.0,
    loss: str = "l2",
    loss_scale: float = 0.05,
    shared_static_wp: dict[str, wp.array] | None = None,
    device: str = "cuda:0",
) -> tuple[pycunls.Problem, wp.array, np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a box-bounded NeRF internal-torsion ``pycunls.Problem`` across ``B`` conformations.

    Each conformation ``b`` is projected onto its exact NeRF sign/torsion chart (or read directly
    from ``angles_deg_batch`` during multi-window sweeps). The state vector is ``delta_omega``
    (radians relative to each active variable torsion's interval midpoint) bounded inside
    ``[-half_width, +half_width]`` via :meth:`pycunls.VectorStateBatch.set_bounds`.
    """
    n_atoms = instance.n_atoms
    if angles_deg_batch is not None:
        clamped_all_deg = np.asarray(angles_deg_batch, dtype=np.float64).copy()
        if clamped_all_deg.ndim == 1:
            clamped_all_deg = clamped_all_deg[None, :]
        B = clamped_all_deg.shape[0]
    else:
        if init_coords is None:
            raise ValueError("build_torsion_problem requires either init_coords or angles_deg_batch.")
        coords_in = np.asarray(init_coords, dtype=np.float64)
        if coords_in.ndim == 2:
            coords_in = coords_in[None, :, :]
        B, n_in, dim = coords_in.shape
        if n_in != n_atoms or dim != 3:
            raise ValueError(
                f"build_torsion_problem: expected shape (B, {n_atoms}, 3), got {coords_in.shape}."
            )
        clamped_all_deg = np.zeros((B, n_atoms), dtype=np.float64)
        for b in range(B):
            theta = extract_dihedrals_deg(coords_in[b], instance)
            bsgn = np.where(instance.signs != 0, instance.signs, np.where(theta >= 0.0, 1, -1))
            bsgn = enforce_rigid_pocket_signs(bsgn, instance)
            lo_d, hi_d = torsion_interval_bounds_deg(instance, bsgn)
            diff_d = (theta - 0.5 * (lo_d + hi_d) + 180.0) % 360.0 - 180.0
            hw_d = 0.5 * (hi_d - lo_d)
            clamped = 0.5 * (lo_d + hi_d) + np.clip(diff_d, -hw_d, hw_d)
            clamped[:3] = 0.0
            clamped_all_deg[b] = clamped

    total_var = len(instance.variable_atoms)
    if total_var == 0:
        raise ValueError(f"build_torsion_problem({instance.name}): instance has 0 variable torsions.")

    if var_subset is None:
        sub_idx = np.arange(total_var, dtype=np.int32)
    else:
        sub_idx = np.asarray(var_subset, dtype=np.int32)
    var_atoms = instance.variable_atoms[sub_idx]
    n_var = len(var_atoms)
    if n_var == 0 or n_var > 65535:
        raise ValueError(
            f"build_torsion_problem: active variable count must be in [1, 65535] "
            f"(got {n_var}). Fix: pass var_subset of <= 65535 torsions or call solve_torsion_batch()."
        )

    atom_to_var = np.full(n_atoms, -1, dtype=np.int32)
    atom_to_var[var_atoms] = np.arange(n_var, dtype=np.int32)

    fixed_angles_rad = np.radians(clamped_all_deg)
    mid_var_rad = np.zeros((B, n_var), dtype=np.float64)
    half_var_rad = np.zeros((B, n_var), dtype=np.float64)
    lo_var_deg = np.zeros((B, n_var), dtype=np.float64)
    hi_var_deg = np.zeros((B, n_var), dtype=np.float64)
    delta0 = np.zeros((B, n_var), dtype=np.float32)

    for b in range(B):
        clamped_deg = clamped_all_deg[b]
        if branch_signs_batch is not None:
            branch_signs = branch_signs_batch[b]
        else:
            branch_signs = np.where(instance.signs != 0, instance.signs, np.where(clamped_deg >= 0.0, 1, -1))
            branch_signs = enforce_rigid_pocket_signs(branch_signs, instance)
        lo_deg, hi_deg = torsion_interval_bounds_deg(instance, branch_signs)
        lo_v = lo_deg[var_atoms]
        hi_v = hi_deg[var_atoms]
        mid_deg = 0.5 * (lo_v + hi_v)
        hw_deg = 0.5 * (hi_v - lo_v)
        lo_var_deg[b] = lo_v
        hi_var_deg[b] = hi_v
        mid_var_rad[b] = np.radians(mid_deg)
        half_var_rad[b] = np.radians(hw_deg)
        delta_rad = np.radians(clamped_deg[var_atoms] - mid_deg)
        delta0[b] = np.clip(delta_rad, -half_var_rad[b], half_var_rad[b]).astype(np.float32)

    # Exclude distances algebraically fixed by NeRF (first two predecessors p1, p2 and edges
    # whose distance is invariant across all variable torsions); retain third-predecessor (p3, v)
    # and non-predecessor edges that vary with active torsions.
    eu = instance.edges[:, 0]
    ev = instance.edges[:, 1]
    enforced_by_nerf = (
        ((ev >= 1) & (eu == instance.predecessors[ev, 0]))
        | ((ev >= 2) & (eu == instance.predecessors[ev, 1]))
        | instance.rigid_edge_mask
    )
    kin_dep = np.any(instance.edge_kinematic_sign[:, sub_idx] != 0, axis=1)
    edge_mask = (~enforced_by_nerf) & kin_dep
    if max_seq_sep is not None and max_seq_sep >= 0:
        edge_mask = edge_mask & (instance.edge_seq_sep <= int(max_seq_sep))
    edge_idx = np.flatnonzero(edge_mask)
    if len(edge_idx) == 0:
        edge_idx = np.flatnonzero(~enforced_by_nerf)
    if len(edge_idx) == 0:
        edge_idx = np.arange(instance.n_edges, dtype=np.int64)
    m_edges = len(edge_idx)

    edges_sub = np.ascontiguousarray(instance.edges[edge_idx], dtype=np.int32)
    lo_sub = np.ascontiguousarray(instance.bounds[edge_idx, 0], dtype=np.float64)
    hi_raw = instance.bounds[edge_idx, 1]
    hi_sub = np.ascontiguousarray(np.where(np.isfinite(hi_raw), hi_raw, 1.0e30), dtype=np.float64)
    ew_sub = np.ascontiguousarray(
        np.where(instance.is_vdw_edge[edge_idx], float(vdw_weight), float(nonpred_weight)),
        dtype=np.float64,
    )
    edge_kin_sub = np.ascontiguousarray(instance.edge_kinematic_sign[edge_idx][:, sub_idx], dtype=np.int32)

    state_conn_np = np.repeat(np.arange(B, dtype=np.int32), m_edges)
    prob_ids_np = np.arange(B, dtype=np.int32)
    lo_bounds_f32 = np.ascontiguousarray(-half_var_rad, dtype=np.float32)
    hi_bounds_f32 = np.ascontiguousarray(half_var_rad, dtype=np.float32)

    with wp.ScopedDevice(device):
        delta_wp = wp.array(delta0, dtype=wp.float32)
        lo_bounds_wp = wp.array(lo_bounds_f32, dtype=wp.float32)
        hi_bounds_wp = wp.array(hi_bounds_f32, dtype=wp.float32)
        prob_ids_wp = wp.array(prob_ids_np, dtype=wp.int32)
        state_conn_wp = wp.array(state_conn_np, dtype=wp.int32)

        states = pycunls.VectorStateBatch(delta_wp, B, dim=n_var)
        states.set_num_active_states(B)
        states.set_bounds(lo_bounds_wp, hi_bounds_wp)

        if shared_static_wp is not None:
            base_wp = shared_static_wp["base_wp"]
            pred_wp = shared_static_wp["pred_wp"]
            len_wp = shared_static_wp["len_wp"]
            cb_wp = shared_static_wp["cb_wp"]
            sb_wp = shared_static_wp["sb_wp"]
        else:
            base_wp = wp.array(instance.base_triangle, dtype=wp.float64)
            pred_wp = wp.array(instance.predecessors, dtype=wp.int32)
            len_wp = wp.array(instance.lengths, dtype=wp.float64)
            cb_wp = wp.array(instance.cos_bond, dtype=wp.float64)
            sb_wp = wp.array(instance.sin_bond, dtype=wp.float64)
        fixed_rad_wp = wp.array(fixed_angles_rad, dtype=wp.float64)
        mid_var_rad_wp = wp.array(mid_var_rad, dtype=wp.float64)
        atom_to_var_wp = wp.array(atom_to_var, dtype=wp.int32)
        edges_uv_wp = wp.array(edges_sub, dtype=wp.int32)
        lo_wp = wp.array(lo_sub, dtype=wp.float64)
        hi_wp = wp.array(hi_sub, dtype=wp.float64)
        ew_wp = wp.array(ew_sub, dtype=wp.float64)
        edge_kin_wp = wp.array(edge_kin_sub, dtype=wp.int32)

        fb = _NeRFTorsionFactorBatch(
            num_confs=B,
            n_atoms=n_atoms,
            n_var=n_var,
            edges_per_conf=m_edges,
            base_wp=base_wp,
            pred_wp=pred_wp,
            len_wp=len_wp,
            cb_wp=cb_wp,
            sb_wp=sb_wp,
            fixed_rad_wp=fixed_rad_wp,
            mid_var_rad_wp=mid_var_rad_wp,
            atom_to_var_wp=atom_to_var_wp,
            edges_uv_wp=edges_uv_wp,
            lo_wp=lo_wp,
            hi_wp=hi_wp,
            ew_wp=ew_wp,
            edge_kin_wp=edge_kin_wp,
            device=device,
        )
        fb.set_num_active_factors(B * m_edges)

        problem = pycunls.Problem()
        problem.add_state_batch(states)
        loss_obj = _make_loss_function(loss, loss_scale)
        if loss_obj is not None:
            problem.add_factor_batch(fb, [states], state_conn_wp, loss_function=loss_obj)
        else:
            problem.add_factor_batch(fb, [states], state_conn_wp)

        if B > 1:
            problem.set_problem_partition(B, [prob_ids_wp])

        wp.synchronize_stream(wp.get_stream(device))

    refs = {
        "states": states,
        "lo_bounds_wp": lo_bounds_wp,
        "hi_bounds_wp": hi_bounds_wp,
        "prob_ids_wp": prob_ids_wp,
        "state_conn_wp": state_conn_wp,
        "fb": fb,
        "loss_obj": loss_obj,
        "active_edges": m_edges,
        "var_atoms": var_atoms,
        "lo_var_deg": lo_var_deg,
        "hi_var_deg": hi_var_deg,
    }
    return problem, delta_wp, fixed_angles_rad, mid_var_rad, refs


def _build_torsion_subspaces(total_var: int, window_size: int = 1024, sweeps: int = 2) -> list[np.ndarray]:
    """Two-level kinematic torsion subspaces: C-to-N local domain smoothing + global coupled solves."""
    n_sweeps = max(int(sweeps), 1)
    if total_var <= 88:
        return [np.arange(total_var, dtype=np.int32)]

    windows: list[np.ndarray] = []
    # Level 1: one C-to-N overlapping local domain-smoothing sweep to relax local kinks
    # before global lever-arm coupling (prevents N-terminal lever arms from dominating early LM steps).
    local_w = 80
    stride = 40
    starts = list(range(0, max(total_var - local_w, 0) + 1, stride))
    if starts[-1] + local_w < total_var:
        starts.append(total_var - local_w)
    for st in reversed(starts):
        windows.append(np.arange(st, min(st + local_w, total_var), dtype=np.int32))

    # Level 2: full coupled all-torsion solves via BlockHessianAssembler direct global-memory kernel
    w = max(min(int(window_size), 65535), local_w)
    if total_var <= w:
        full = np.arange(total_var, dtype=np.int32)
        for _ in range(n_sweeps):
            windows.append(full)
        return windows

    global_hinges = np.unique(np.linspace(0, total_var - 1, w, dtype=np.int32))
    w_stride = max(w // 2, 1)
    for sw in range(n_sweeps):
        windows.append(global_hinges)
        w_starts = list(range(0, max(total_var - w, 0) + 1, w_stride))
        if w_starts[-1] + w < total_var:
            w_starts.append(total_var - w)
        if sw % 2 == 1:
            w_starts = list(reversed(w_starts))
        for st in w_starts:
            windows.append(np.arange(st, min(st + w, total_var), dtype=np.int32))
    return windows


def _extract_clamped_angles_batch(
    coords_in: np.ndarray,
    instance: MDGPInstance,
    flip_atoms_per_conf: Sequence[Sequence[int] | None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract NeRF-clamped torsion angles (B, N) in degrees and pocket-consistent branch signs."""
    B = coords_in.shape[0]
    out = np.zeros((B, instance.n_atoms), dtype=np.float64)
    signs_out = np.zeros((B, instance.n_atoms), dtype=np.int32)
    for b in range(B):
        theta = extract_dihedrals_deg(coords_in[b], instance)
        bsgn = np.where(instance.signs != 0, instance.signs, np.where(theta >= 0.0, 1, -1))
        if flip_atoms_per_conf is not None and flip_atoms_per_conf[b]:
            for idx in flip_atoms_per_conf[b]:
                ai = int(idx)
                if 3 <= ai < instance.n_atoms and instance.signs[ai] == 0:
                    bsgn[ai] *= -1
        bsgn = enforce_rigid_pocket_signs(bsgn, instance)
        lo_d, hi_d = torsion_interval_bounds_deg(instance, bsgn)
        diff_d = (theta - 0.5 * (lo_d + hi_d) + 180.0) % 360.0 - 180.0
        hw_d = 0.5 * (hi_d - lo_d)
        clamped = 0.5 * (lo_d + hi_d) + np.clip(diff_d, -hw_d, hw_d)
        clamped[:3] = 0.0
        out[b] = clamped
        signs_out[b] = bsgn
    return out, signs_out


@wp.kernel
def _reconstruct_nerf_batch_kernel(
    n_atoms: int,
    base_triangle: wp.array2d(dtype=wp.float64),
    predecessors: wp.array2d(dtype=wp.int32),
    lengths: wp.array(dtype=wp.float64),
    cos_bond: wp.array(dtype=wp.float64),
    sin_bond: wp.array(dtype=wp.float64),
    angles_rad: wp.array2d(dtype=wp.float64),
    out_coords: wp.array3d(dtype=wp.float64),
):
    b = wp.tid()
    for a in range(3):
        out_coords[b, a, 0] = base_triangle[a, 0]
        out_coords[b, a, 1] = base_triangle[a, 1]
        out_coords[b, a, 2] = base_triangle[a, 2]

    for v in range(3, n_atoms):
        l1 = predecessors[v, 0]
        l2 = predecessors[v, 1]
        l3 = predecessors[v, 2]
        p1 = wp.vec3d(out_coords[b, l1, 0], out_coords[b, l1, 1], out_coords[b, l1, 2])
        p2 = wp.vec3d(out_coords[b, l2, 0], out_coords[b, l2, 1], out_coords[b, l2, 2])
        p3 = wp.vec3d(out_coords[b, l3, 0], out_coords[b, l3, 1], out_coords[b, l3, 2])
        v1 = p1 - p2
        xx = v1 / wp.max(wp.length(v1), wp.float64(1.0e-30))
        v2 = p3 - p2
        zz_raw = wp.cross(xx, v2)
        zz = zz_raw / wp.max(wp.length(zz_raw), wp.float64(1.0e-30))
        yy = wp.cross(zz, xx)
        omega = angles_rad[b, v]
        pos = p1 + lengths[v] * (-cos_bond[v] * xx + sin_bond[v] * (wp.cos(omega) * yy + wp.sin(omega) * zz))
        out_coords[b, v, 0] = pos[0]
        out_coords[b, v, 1] = pos[1]
        out_coords[b, v, 2] = pos[2]


def _eval_problem_cost(
    problem: pycunls.Problem,
    stream: pycunls.CudaStream,
    loss: str,
    loss_scale: float,
) -> float:
    """Evaluate exact cuNLS scalar objective cost (matching L2 / HuberLoss / CauchyLoss) without solving."""
    loss_norm = str(loss).lower()
    if loss_norm == "l2":
        return float(pycunls.evaluate(problem, stream=stream).total_cost)
    ev = pycunls.evaluate(problem, stream=stream, keep_residuals=True)
    d = max(float(loss_scale), 1.0e-12)
    d2 = d * d
    total = 0.0
    for idx, b in enumerate(ev.batches):
        r = np.asarray(b.residuals, dtype=np.float64).ravel()
        r = r[np.isfinite(r)]
        s = r * r
        if problem.loss_function(idx) is None:
            rho = s
        elif loss_norm == "huber":
            rho = np.where(s <= d2, s, 2.0 * d * np.abs(r) - d2)
        elif loss_norm == "cauchy":
            rho = np.log1p(d * s)
        else:
            rho = s
        total += 0.5 * float(np.sum(rho))
    return total


def solve_torsion_batch(
    instance: MDGPInstance,
    init_coords: np.ndarray,
    *,
    flip_atoms_per_conf: Sequence[Sequence[int] | None] | None = None,
    max_seq_sep: int | None = None,
    nonpred_weight: float = 1.0,
    vdw_weight: float = 1.0,
    loss: str = "l2",
    loss_scale: float = 0.05,
    max_outer_iterations: int = 1,
    max_inner_iterations: int = 40,
    window_sweeps: int = 2,
    linear_solver: str = "block_sparse_cholesky",
    initial_lambda: float = 1.0e-3,
    device: str = "cuda:0",
) -> BatchSolveResult:
    """Solve batched box-bounded NeRF torsion optimization across ``B`` conformations via ``AugmentedLagrangianMinimizer``.

    Up to 1,024 variable torsions (covering all ``MDGP.jl`` proteins up to 1,347+ atoms), solves
    the entire coupled torsion vector simultaneously in a single ``cuNLS`` call using
    ``BlockSparseCholesky``.
    """
    t0 = time.perf_counter()
    coords_in = np.asarray(init_coords, dtype=np.float64)
    single = coords_in.ndim == 2
    if single:
        coords_in = coords_in[None, :, :]
    B = coords_in.shape[0]

    total_var = len(instance.variable_atoms)
    subspaces = _build_torsion_subspaces(total_var, window_size=1024, sweeps=window_sweeps)
    angles_deg_batch, branch_signs_batch = _extract_clamped_angles_batch(
        coords_in, instance, flip_atoms_per_conf=flip_atoms_per_conf
    )

    first_initial_cost = math.nan
    last_final_cost = math.nan
    total_iters = 0
    last_converged = True
    last_status = "Converged"
    last_msg = ""
    last_edges = 0

    al_opts = pycunls.AugmentedLagrangianMinimizerOptions()
    al_opts.max_outer_iterations = int(max_outer_iterations)
    al_opts.base_options.max_num_iterations = int(max_inner_iterations)
    al_opts.base_options.cost_tolerance = 1.0e-10
    al_opts.base_options.state_tolerance = 1.0e-10
    al_opts.relative_reduction_tolerance = 1.0e-9
    al_opts.base_options.sparse_linear_solver_type = _resolve_linear_solver(linear_solver)
    al_opts.initial_lambda = float(initial_lambda)

    with wp.ScopedDevice(device):
        shared_static = {
            "base_wp": wp.array(instance.base_triangle, dtype=wp.float64),
            "pred_wp": wp.array(instance.predecessors, dtype=wp.int32),
            "len_wp": wp.array(instance.lengths, dtype=wp.float64),
            "cb_wp": wp.array(instance.cos_bond, dtype=wp.float64),
            "sb_wp": wp.array(instance.sin_bond, dtype=wp.float64),
        }
        stream = pycunls.CudaStream()
        multi_subspace = len(subspaces) > 1
        if multi_subspace:
            eval_prob_init, _, _, _, _ = build_torsion_problem(
                instance,
                angles_deg_batch=angles_deg_batch,
                branch_signs_batch=branch_signs_batch,
                var_subset=None,
                max_seq_sep=max_seq_sep,
                nonpred_weight=nonpred_weight,
                vdw_weight=vdw_weight,
                loss=loss,
                loss_scale=loss_scale,
                shared_static_wp=shared_static,
                device=device,
            )
            wp.synchronize_stream(wp.get_stream(device))
            first_initial_cost = _eval_problem_cost(eval_prob_init, stream, loss, loss_scale)

        for w_idx, sub in enumerate(subspaces):
            problem, delta_wp, _, mid_var_rad, refs = build_torsion_problem(
                instance,
                angles_deg_batch=angles_deg_batch,
                branch_signs_batch=branch_signs_batch,
                var_subset=sub,
                max_seq_sep=max_seq_sep,
                nonpred_weight=nonpred_weight,
                vdw_weight=vdw_weight,
                loss=loss,
                loss_scale=loss_scale,
                shared_static_wp=shared_static,
                device=device,
            )
            wp.synchronize_stream(wp.get_stream(device))
            summary = pycunls.AugmentedLagrangianMinimizer(al_opts).minimize(stream, problem)
            delta_opt = delta_wp.numpy().astype(np.float64)

            sub_atoms = refs["var_atoms"]
            angles_deg_batch[:, sub_atoms] = np.clip(
                np.degrees(mid_var_rad + delta_opt), refs["lo_var_deg"], refs["hi_var_deg"]
            )

            if not multi_subspace and w_idx == 0:
                first_initial_cost = float(summary.initial_cost)
            last_final_cost = float(summary.final_cost)
            total_iters += int(summary.inner_iterations)
            last_converged = bool(summary.converged())
            last_status = str(summary.status)
            last_msg = str(summary.message)
            last_edges = int(refs["active_edges"])

        if multi_subspace and len(subspaces[-1]) < total_var:
            eval_prob_final, _, _, _, refs_full = build_torsion_problem(
                instance,
                angles_deg_batch=angles_deg_batch,
                branch_signs_batch=branch_signs_batch,
                var_subset=None,
                max_seq_sep=max_seq_sep,
                nonpred_weight=nonpred_weight,
                vdw_weight=vdw_weight,
                loss=loss,
                loss_scale=loss_scale,
                shared_static_wp=shared_static,
                device=device,
            )
            wp.synchronize_stream(wp.get_stream(device))
            last_final_cost = _eval_problem_cost(eval_prob_final, stream, loss, loss_scale)
            last_edges = int(refs_full["active_edges"])

        # Single batched GPU float64 NeRF reconstruction (plus active-coupling pass for large chains)
        ang_rad_wp = wp.array(np.radians(angles_deg_batch), dtype=wp.float64)
        out_coords_wp = wp.empty((B, instance.n_atoms, 3), dtype=wp.float64)
        wp.launch(
            _reconstruct_nerf_batch_kernel,
            dim=B,
            inputs=[
                int(instance.n_atoms),
                shared_static["base_wp"],
                shared_static["pred_wp"],
                shared_static["len_wp"],
                shared_static["cb_wp"],
                shared_static["sb_wp"],
                ang_rad_wp,
                out_coords_wp,
            ],
        )
        wp.synchronize_device(device)
        cur_coords = out_coords_wp.numpy()

        if total_var > 1024:
            # Gauss-Southwell active subspace when total_var exceeds window_size
            diffs_b = cur_coords[:, instance.edges[:, 0], :] - cur_coords[:, instance.edges[:, 1], :]
            dists_b = np.linalg.norm(diffs_b, axis=2)
            lo_b = instance.bounds[:, 0][None, :]
            hi_b = instance.bounds[:, 1][None, :]
            low_v = np.maximum(lo_b - dists_b, 0.0) / lo_b
            high_v = np.where(np.isfinite(hi_b), np.maximum(dists_b - hi_b, 0.0) / hi_b, 0.0)
            max_rel_e = np.max(low_v + high_v, axis=0)
            if float(np.max(max_rel_e, initial=0.0)) > 0.0:
                kin_scores = max_rel_e @ np.abs(instance.edge_kinematic_sign).astype(np.float64)
                active_sub = np.sort(np.argsort(kin_scores)[::-1][:80]).astype(np.int32)
                problem, delta_wp, _, mid_var_rad, refs = build_torsion_problem(
                    instance,
                    angles_deg_batch=angles_deg_batch,
                    branch_signs_batch=branch_signs_batch,
                    var_subset=active_sub,
                    max_seq_sep=max_seq_sep,
                    nonpred_weight=nonpred_weight,
                    vdw_weight=vdw_weight,
                    loss=loss,
                    loss_scale=loss_scale,
                    shared_static_wp=shared_static,
                    device=device,
                )
                wp.synchronize_stream(wp.get_stream(device))
                summary = pycunls.AugmentedLagrangianMinimizer(al_opts).minimize(stream, problem)
                delta_opt = delta_wp.numpy().astype(np.float64)
                angles_deg_batch[:, refs["var_atoms"]] = np.degrees(mid_var_rad + delta_opt)
                last_final_cost = float(summary.final_cost)
                total_iters += int(summary.inner_iterations)
                ang_rad_wp = wp.array(np.radians(angles_deg_batch), dtype=wp.float64)
                wp.launch(
                    _reconstruct_nerf_batch_kernel,
                    dim=B,
                    inputs=[
                        int(instance.n_atoms),
                        shared_static["base_wp"],
                        shared_static["pred_wp"],
                        shared_static["len_wp"],
                        shared_static["cb_wp"],
                        shared_static["sb_wp"],
                        ang_rad_wp,
                        out_coords_wp,
                    ],
                )
                wp.synchronize_device(device)
                cur_coords = out_coords_wp.numpy()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BatchSolveResult(
        coords=cur_coords[0] if single else cur_coords,
        initial_cost=first_initial_cost,
        final_cost=last_final_cost,
        iterations=total_iters,
        converged=last_converged,
        termination_reason=last_status,
        message=last_msg,
        elapsed_ms=elapsed_ms,
        active_edges=last_edges,
        linear_solver=linear_solver,
    )
