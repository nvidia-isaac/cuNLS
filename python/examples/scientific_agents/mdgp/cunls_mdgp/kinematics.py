# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python MDGP.jl instance parser, NeRF internal-coordinate kinematics, and stereochemical audits.

Implements the exact public problem definition of Secchin, da Rocha, da Rosa, Liberti, and Lavor
(arXiv:2510.19970, https://arxiv.org/abs/2510.19970; ``leonardosecchin/MDGP.jl``) without any Julia
runtime dependency:
1. Distance-interval graph parsing (``I_*.dat``) with residue/atom metadata and duplicate-edge tightening.
2. Predecessor torsion/chirality parsing (``T_*.dat``) with the standard ``runtests.jl`` quasi-planar
   sign removal (``planarity!``, ``tol_planar = 20.0`` deg) and 4-atom law-of-cosines bound tightening
   (``tight_bounds!``, ``tol_exact = 1e-12``).
3. Exact Natural Extension Reference Frame (NeRF) forward kinematics, manifold projection, kinematic
   XOR-path sensitivity masks, rigid-subgraph invariant bounds, and ``float64`` MDE/LDE scoring.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

OFFICIAL_TOL_MDE = 1.0e-3
STRICT_TOL_MDE = 1.0e-4
OFFICIAL_TOL_LDE = 1.0e-2
DEFAULT_TOL_EXACT = 1.0e-12
DEFAULT_TOL_PLANAR_DEG = 20.0


@dataclass
class MDGPInstance:
    """Immutable public specification and precomputed kinematic tables for one MDGP instance."""

    name: str
    n_atoms: int
    n_edges: int
    edges: np.ndarray  # (M, 2) int32, 0-indexed with edges[:, 0] < edges[:, 1]
    bounds: np.ndarray  # (M, 2) float64, tightened [lo, hi] matching MDGP.jl data.D
    raw_bounds: np.ndarray  # (M, 2) float64, consolidated raw [lo, hi] before tight_bounds!
    is_predecessor_edge: np.ndarray  # (M,) bool
    is_vdw_edge: np.ndarray  # (M,) bool (upper == inf)
    is_exact_edge: np.ndarray  # (M,) bool (hi - lo <= tol_exact)
    predecessors: np.ndarray  # (N, 3) int32, 0-indexed (p1, p2, p3); rows 0..2 padded with 0
    signs: np.ndarray  # (N,) int32 in {-1, 0, +1} after planarity!
    raw_signs: np.ndarray  # (N,) int32 in {-1, 0, +1} before planarity!
    torsion_centers_deg: np.ndarray  # (N,) float64 >= 0
    torsion_widths_deg: np.ndarray  # (N,) float64 >= 0
    atom_names: list[str]
    residue_ids: np.ndarray  # (N,) int32, 1-indexed residue numbers
    residue_names: list[str]
    edge_seq_sep: np.ndarray  # (M,) int32, |res_u - res_v|
    base_triangle: np.ndarray  # (3, 3) float64 exact anchor coordinates for atoms 0, 1, 2
    lengths: np.ndarray  # (N,) float64 exact d(p1(i), i) for i >= 3
    second_lengths: np.ndarray  # (N,) float64 exact d(p2(i), i) for i >= 3
    cos_bond: np.ndarray  # (N,) float64 exact cos(theta_i) for i >= 3
    sin_bond: np.ndarray  # (N,) float64 exact sin(theta_i) for i >= 3
    variable_atoms: np.ndarray  # (P_var,) int32 indices i >= 3 with torsion_widths_deg[i] > 0
    free_sign_atoms: np.ndarray  # (P_sign,) int32 indices i >= 3 with signs[i] == 0 and non-degenerate center
    descendant_mask: np.ndarray  # (P_var, N) bool: True iff rotating variable_atoms[k] rigidly moves atom u
    edge_kinematic_sign: np.ndarray  # (M, P_var) int8 in {-1, 0, +1}: M[k, u] - M[k, v]
    free_sign_edge_xor: np.ndarray  # (M, P_sign) bool: True iff flipping free_sign_atoms[s] alters edge d_uv
    rigid_edge_mask: np.ndarray  # (M,) bool: edges invariant under all continuous variable torsions
    backward_adj_edges: list[np.ndarray]  # per atom l, edge indices k where edges[k] == (u, l) with u < l
    is_leaf_atom: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    rigid_pocket_rules: list[tuple[tuple[int, ...], tuple[int, ...]]] = field(default_factory=list)


def _cos_law(d10: float, d20: float, d21: float) -> float:
    val = (d10 * d10 + d21 * d21 - d20 * d20) / (2.0 * d21 * d10)
    return float(np.clip(val, -1.0, 1.0))


def _d30_from_cos_omega(
    d10: float, d32: float, d31: float, d21: float, d20: float, cos_omega: float
) -> float:
    cos_th1 = _cos_law(d32, d31, d21)
    cos_th0 = _cos_law(d20, d10, d21)
    sin_th0 = math.sqrt(max(1.0 - cos_th0 * cos_th0, 0.0))
    sin_th1 = math.sqrt(max(1.0 - cos_th1 * cos_th1, 0.0))
    sq = d32 * d32 + d20 * d20 - 2.0 * d32 * d20 * (cos_omega * sin_th0 * sin_th1 + cos_th0 * cos_th1)
    return math.sqrt(max(sq, 0.0))


def _resolve_instance_files(
    path_or_dir: str | Path,
    p_file: str | Path | None = None,
) -> tuple[str, Path, Path]:
    path = Path(path_or_dir)
    if p_file is not None:
        p_path = Path(p_file)
        name = path.stem.split("_")[1] if "_" in path.stem else path.stem
        return name, path, p_path
    if not path.is_dir():
        raise FileNotFoundError(
            f"load_mdgp_instance: directory does not exist ({path}). "
            "Fix: pass a valid MDGP instance directory containing I_*.dat and T_*.dat."
        )
    i_matches = sorted(path.glob("I_*.dat"))
    t_matches = sorted(path.glob("T_*.dat"))
    if not i_matches or not t_matches:
        raise FileNotFoundError(
            f"load_mdgp_instance: missing I_*.dat or T_*.dat in {path}. "
            "Fix: point to an MDGP_multistart/dataset/<PDB_ID> directory."
        )
    return path.name, i_matches[0], t_matches[0]


def _compute_descendant_mask(predecessors: np.ndarray, target_atoms: np.ndarray, n_atoms: int) -> np.ndarray:
    """Compute exact rigid-subtree membership M[k, u] for each torsion target_atoms[k]."""
    n_targets = len(target_atoms)
    mask = np.zeros((n_targets, n_atoms), dtype=bool)
    for k, j in enumerate(target_atoms):
        j_int = int(j)
        p1, p2 = int(predecessors[j_int, 0]), int(predecessors[j_int, 1])
        mask[k, j_int] = True
        for u in range(j_int + 1, n_atoms):
            l1, l2, l3 = int(predecessors[u, 0]), int(predecessors[u, 1]), int(predecessors[u, 2])
            m1 = mask[k, l1]
            m2 = mask[k, l2]
            m3 = mask[k, l3]
            if m1 or m2 or m3:
                ok1 = m1 or (l1 == p1) or (l1 == p2)
                ok2 = m2 or (l2 == p1) or (l2 == p2)
                ok3 = m3 or (l3 == p1) or (l3 == p2)
                if ok1 and ok2 and ok3:
                    mask[k, u] = True
    return mask


def _compute_rigid_edge_mask(
    n_atoms: int,
    predecessors: np.ndarray,
    torsion_widths_deg: np.ndarray,
    edges: np.ndarray,
) -> np.ndarray:
    """Identify edges whose distance is invariant under all continuous variable torsions."""
    memberships: list[set] = [set() for _ in range(n_atoms)]
    for i in range(min(3, n_atoms)):
        memberships[i].add(0)
    next_comp = 1
    for atom in range(3, n_atoms):
        p1, p2, p3 = (int(predecessors[atom, 0]), int(predecessors[atom, 1]), int(predecessors[atom, 2]))
        common = (memberships[p1] & memberships[p2] & memberships[p3]) if torsion_widths_deg[atom] == 0.0 else set()
        if common:
            memberships[atom].update(common)
        elif memberships[p1] & memberships[p2]:
            for idx in (p1, p2, atom):
                memberships[idx].add(next_comp)
            next_comp += 1
    return np.array([bool(memberships[int(u)] & memberships[int(v)]) for u, v in edges], dtype=bool)


def _tighten_third_predecessor_bounds(
    name: str,
    edges: np.ndarray,
    predecessors: np.ndarray,
    raw_bounds: np.ndarray,
    tol_exact: float = DEFAULT_TOL_EXACT,
) -> np.ndarray:
    """Apply MDGP.jl ``tight_bounds!`` kinematic triangle-inequality tightening on ``(p3, i)``."""
    bounds = np.array(raw_bounds, dtype=np.float64, copy=True)
    pair_to_idx = {(int(u), int(v)): idx for idx, (u, v) in enumerate(edges)}

    def edge_idx(a: int, b: int) -> int:
        return pair_to_idx[(min(a, b), max(a, b))]

    n_atoms = len(predecessors)
    modified = True
    while modified:
        modified = False
        for i in range(3, n_atoms):
            i1, i2, i3 = int(predecessors[i, 0]), int(predecessors[i, 1]), int(predecessors[i, 2])
            k_opt = pair_to_idx.get((min(i3, i), max(i3, i)))
            if k_opt is None:
                continue
            if bounds[k_opt, 1] - bounds[k_opt, 0] > tol_exact:
                d10 = bounds[edge_idx(i1, i), 0]
                d20 = bounds[edge_idx(i2, i), 0]
                d21 = bounds[edge_idx(i2, i1), 0]
                d31 = bounds[edge_idx(i3, i1), 0]
                d32 = bounds[edge_idx(i3, i2), 0]
                d30_m1 = _d30_from_cos_omega(d10, d32, d31, d21, d20, -1.0)
                d30_p1 = _d30_from_cos_omega(d10, d32, d31, d21, d20, 1.0)
                d30_lo, d30_hi = min(d30_m1, d30_p1), max(d30_m1, d30_p1)
                if bounds[k_opt, 0] < d30_lo:
                    bounds[k_opt, 0] = d30_lo
                    modified = True
                if bounds[k_opt, 1] > d30_hi:
                    bounds[k_opt, 1] = d30_hi
                    modified = True
                if bounds[k_opt, 0] > bounds[k_opt, 1]:
                    raise ValueError(f"load_mdgp_instance({name}): inconsistent bounds on ({i3}, {i}).")
                if bounds[k_opt, 1] - bounds[k_opt, 0] <= tol_exact:
                    mid = 0.5 * (bounds[k_opt, 0] + bounds[k_opt, 1])
                    bounds[k_opt, 0] = mid
                    bounds[k_opt, 1] = mid
    return bounds


def load_mdgp_instance(
    path_or_dir: str | Path,
    p_file: str | Path | None = None,
    *,
    apply_planarity: bool = True,
    tol_planar_deg: float = DEFAULT_TOL_PLANAR_DEG,
    tighten_bounds: bool = True,
    tol_exact: float = DEFAULT_TOL_EXACT,
) -> MDGPInstance:
    """Load an MDGP.jl benchmark instance purely from its public I_*.dat and T_*.dat files."""
    name, d_path, t_path = _resolve_instance_files(path_or_dir, p_file)

    # 1. Parse T_*.dat: [atom_idx, p1, p2, p3, sign, angle_deg, shift_deg]
    p_rows: list[tuple[int, int, int, int, float, float]] = []
    with t_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            p_rows.append(
                (
                    int(parts[1]),
                    int(parts[2]),
                    int(parts[3]),
                    int(parts[4]),
                    abs(float(parts[5])),
                    abs(float(parts[6])),
                )
            )
    n_atoms = len(p_rows)
    p_raw = np.array([[r[0], r[1], r[2]] for r in p_rows], dtype=np.int64)
    raw_signs = np.array([r[3] for r in p_rows], dtype=np.int32)
    torsion_centers_deg = np.array([r[4] for r in p_rows], dtype=np.float64)
    torsion_widths_deg = np.array([r[5] for r in p_rows], dtype=np.float64)

    # 2. Parse I_*.dat: [idx_b, idx_a, res_b, res_a, lo, hi, atom_b, atom_a, resname_b, resname_a]
    d_ij_list: list[tuple[int, int]] = []
    d_bounds_list: list[tuple[float, float]] = []
    d_meta_list: list[tuple[int, int, str, str, str, str]] = []
    with d_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            idx_b, idx_a = int(parts[0]), int(parts[1])
            res_b, res_a = int(parts[2]), int(parts[3])
            lo, hi = float(parts[4]), float(parts[5])
            atom_b = parts[6] if len(parts) > 6 else "?"
            atom_a = parts[7] if len(parts) > 7 else "?"
            rname_b = parts[8] if len(parts) > 8 else "UNK"
            rname_a = parts[9] if len(parts) > 9 else "UNK"
            # MDGP.jl reads [Ddata[:, 2], Ddata[:, 1]] = (idx_a, idx_b)
            d_ij_list.append((idx_a, idx_b))
            d_bounds_list.append((lo, hi))
            d_meta_list.append((res_a, res_b, atom_a, atom_b, rname_a, rname_b))

    d_ij = np.array(d_ij_list, dtype=np.int64)
    min_idx = int(d_ij.min())
    d_ij -= min_idx  # 0-indexed
    predecessors = np.maximum(p_raw - min_idx, 0).astype(np.int32)

    if int(d_ij.max()) + 1 != n_atoms:
        raise ValueError(
            f"load_mdgp_instance({name}): atom count mismatch between I ({int(d_ij.max()) + 1}) and T ({n_atoms})."
        )

    atom_names = ["?"] * n_atoms
    residue_ids = np.zeros(n_atoms, dtype=np.int32)
    residue_names = ["UNK"] * n_atoms
    for (u, v), (res_u, res_v, aname_u, aname_v, rname_u, rname_v) in zip(
        d_ij, d_meta_list, strict=False
    ):
        atom_names[int(u)] = aname_u
        atom_names[int(v)] = aname_v
        residue_ids[int(u)] = res_u
        residue_ids[int(v)] = res_v
        residue_names[int(u)] = rname_u
        residue_names[int(v)] = rname_v

    # Partition into predecessor / non-predecessor / VdW groups and sort by (col2, col1) matching read.jl
    # Exact check matching read.jl: (j in P[i, 1:3]) || (i in P[j, 1:3]) using 1-based P_raw
    p1_sets = [{int(x) - min_idx for x in p_raw[i] if x >= min_idx} for i in range(n_atoms)]

    group_pred, group_nonpred, group_vdw = [], [], []
    for k in range(len(d_ij)):
        u, v = int(d_ij[k, 0]), int(d_ij[k, 1])
        lo, hi = d_bounds_list[k]
        if (v in p1_sets[u]) or (u in p1_sets[v]):
            group_pred.append((v, u, k, min(u, v), max(u, v), lo, hi))
        elif hi < 900.0:
            group_nonpred.append((v, u, k, min(u, v), max(u, v), lo, hi))
        else:
            group_vdw.append((v, u, k, min(u, v), max(u, v), lo, math.inf))

    ordered_rows = sorted(group_pred) + sorted(group_nonpred) + sorted(group_vdw)

    # Consolidate duplicate (u, v) pairs taking [max(lo), min(hi)] in first-seen order (matching init_problem_data)
    pair_to_idx: dict[tuple[int, int], int] = {}
    edges_u: list[int] = []
    edges_v: list[int] = []
    bounds_lo: list[float] = []
    bounds_hi: list[float] = []
    for _, _, _, u, v, lo, hi in ordered_rows:
        hi_val = math.inf if hi >= 900.0 else hi
        key = (u, v)
        if key in pair_to_idx:
            idx = pair_to_idx[key]
            bounds_lo[idx] = max(bounds_lo[idx], lo)
            bounds_hi[idx] = min(bounds_hi[idx], hi_val)
        else:
            pair_to_idx[key] = len(edges_u)
            edges_u.append(u)
            edges_v.append(v)
            bounds_lo.append(lo)
            bounds_hi.append(hi_val)

    edges = np.column_stack([np.array(edges_u, dtype=np.int32), np.array(edges_v, dtype=np.int32)])
    raw_bounds = np.column_stack([np.array(bounds_lo, dtype=np.float64), np.array(bounds_hi, dtype=np.float64)])
    bounds = raw_bounds.copy()

    # Apply runtests.jl planarity! rule
    signs = raw_signs.copy()
    signs[:3] = 0
    if apply_planarity:
        for i in range(3, n_atoms):
            if signs[i] != 0:
                tor = torsion_centers_deg[i]
                delta = torsion_widths_deg[i] if torsion_widths_deg[i] != 0.0 else tol_planar_deg
                if ((tor - delta < 0.0) and (tor + delta > 0.0)) or (
                    (tor - delta < 180.0) and (tor + delta > 180.0)
                ):
                    signs[i] = 0

    def edge_idx(a: int, b: int) -> int:
        return pair_to_idx[(min(a, b), max(a, b))]

    # Apply data.jl tight_bounds!
    if tighten_bounds:
        bounds = _tighten_third_predecessor_bounds(name, edges, predecessors, raw_bounds, tol_exact)

    n_edges = len(edges)
    is_predecessor_edge = np.array(
        [(int(v) in p1_sets[int(u)]) or (int(u) in p1_sets[int(v)]) for u, v in edges],
        dtype=bool,
    )
    is_vdw_edge = ~np.isfinite(bounds[:, 1])
    is_exact_edge = (bounds[:, 1] - bounds[:, 0]) <= tol_exact
    edge_seq_sep = np.abs(residue_ids[edges[:, 0]] - residue_ids[edges[:, 1]]).astype(np.int32)

    # Exact base triangle (atoms 0, 1, 2) matching conformation.jl:start_conformation
    d10_base = bounds[edge_idx(1, 2), 0]
    d20_base = bounds[edge_idx(0, 2), 0]
    d21_base = bounds[edge_idx(0, 1), 0]
    cos_th3 = _cos_law(d10_base, d20_base, d21_base)
    base_triangle = np.array(
        [
            [0.0, 0.0, 0.0],
            [-d21_base, 0.0, 0.0],
            [d10_base * cos_th3 - d21_base, d10_base * math.sqrt(max(1.0 - cos_th3 * cos_th3, 0.0)), 0.0],
        ],
        dtype=np.float64,
    )

    lengths = np.zeros(n_atoms, dtype=np.float64)
    second_lengths = np.zeros(n_atoms, dtype=np.float64)
    cos_bond = np.zeros(n_atoms, dtype=np.float64)
    sin_bond = np.zeros(n_atoms, dtype=np.float64)
    lengths[1] = d21_base
    lengths[2] = d10_base
    second_lengths[2] = d20_base
    for i in range(3, n_atoms):
        i1, i2 = int(predecessors[i, 0]), int(predecessors[i, 1])
        d10 = bounds[edge_idx(i1, i), 0]
        d20 = bounds[edge_idx(i2, i), 0]
        d21 = bounds[edge_idx(i1, i2), 0]
        lengths[i] = d10
        second_lengths[i] = d20
        cb = _cos_law(d10, d20, d21)
        cos_bond[i] = cb
        sin_bond[i] = math.sqrt(max(1.0 - cb * cb, 0.0))

    variable_atoms = np.flatnonzero((np.arange(n_atoms) >= 3) & (torsion_widths_deg > 0.0)).astype(np.int32)
    free_sign_atoms = np.flatnonzero(
        (np.arange(n_atoms) >= 3)
        & (signs == 0)
        & (np.abs(np.sin(np.radians(torsion_centers_deg))) > 1.0e-8)
    ).astype(np.int32)

    descendant_mask = _compute_descendant_mask(predecessors, variable_atoms, n_atoms)
    u_moves = descendant_mask[:, edges[:, 0]].T.astype(np.int8)
    v_moves = descendant_mask[:, edges[:, 1]].T.astype(np.int8)
    edge_kinematic_sign = u_moves - v_moves  # (M, P_var) in {-1, 0, +1}

    free_sign_desc = _compute_descendant_mask(predecessors, free_sign_atoms, n_atoms)
    free_sign_edge_xor = (free_sign_desc[:, edges[:, 0]] ^ free_sign_desc[:, edges[:, 1]]).T

    rigid_edge_mask = _compute_rigid_edge_mask(n_atoms, predecessors, torsion_widths_deg, edges)

    backward_adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for k, (_u, v) in enumerate(edges):
        backward_adj[int(v)].append(k)
    backward_adj_edges = [np.array(lst, dtype=np.int32) for lst in backward_adj]

    referenced_preds = {int(x) for x in predecessors[3:].reshape(-1)}
    is_leaf_atom = np.array([i not in referenced_preds for i in range(n_atoms)], dtype=bool)

    inst = MDGPInstance(
        name=name,
        n_atoms=n_atoms,
        n_edges=n_edges,
        edges=edges,
        bounds=bounds,
        raw_bounds=raw_bounds,
        is_predecessor_edge=is_predecessor_edge,
        is_vdw_edge=is_vdw_edge,
        is_exact_edge=is_exact_edge,
        predecessors=predecessors,
        signs=signs,
        raw_signs=raw_signs,
        torsion_centers_deg=torsion_centers_deg,
        torsion_widths_deg=torsion_widths_deg,
        atom_names=atom_names,
        residue_ids=residue_ids,
        residue_names=residue_names,
        edge_seq_sep=edge_seq_sep,
        base_triangle=base_triangle,
        lengths=lengths,
        second_lengths=second_lengths,
        cos_bond=cos_bond,
        sin_bond=sin_bond,
        variable_atoms=variable_atoms,
        free_sign_atoms=free_sign_atoms,
        descendant_mask=descendant_mask,
        edge_kinematic_sign=edge_kinematic_sign,
        free_sign_edge_xor=free_sign_edge_xor,
        rigid_edge_mask=rigid_edge_mask,
        backward_adj_edges=backward_adj_edges,
        is_leaf_atom=is_leaf_atom,
    )
    inst.rigid_pocket_rules = _build_rigid_pocket_rules(inst)
    return inst


def torsion_interval_bounds_deg(
    instance: MDGPInstance, branch_signs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact sign-consistent [lo_deg, hi_deg] intervals for all atoms."""
    sgn = np.where(instance.signs != 0, instance.signs, np.where(branch_signs >= 0, 1, -1))
    centers = sgn * instance.torsion_centers_deg
    lo = centers - instance.torsion_widths_deg
    hi = centers + instance.torsion_widths_deg
    mask_var = instance.torsion_widths_deg > 0.0
    lo = np.where(mask_var & (sgn > 0), np.maximum(lo, 0.0), lo)
    hi = np.where(mask_var & (sgn < 0), np.minimum(hi, 0.0), hi)
    lo[:3] = 0.0
    hi[:3] = 0.0
    return lo, hi


def reconstruct_nerf(angles_deg: np.ndarray, instance: MDGPInstance) -> np.ndarray:
    """Reconstruct exact (N, 3) float64 Cartesian coordinates from NeRF torsion angles (degrees)."""
    n = instance.n_atoms
    coords = np.empty((n, 3), dtype=np.float64)
    coords[:3] = instance.base_triangle
    preds = instance.predecessors
    lengths = instance.lengths
    cos_b = instance.cos_bond
    sin_b = instance.sin_bond
    rad = np.radians(angles_deg)
    cos_w = np.cos(rad)
    sin_w = np.sin(rad)

    for v in range(3, n):
        l1, l2, l3 = int(preds[v, 0]), int(preds[v, 1]), int(preds[v, 2])
        v1 = coords[l1] - coords[l2]
        n1 = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
        xx = v1 / n1
        v2 = coords[l3] - coords[l2]
        zz = np.array(
            [
                xx[1] * v2[2] - xx[2] * v2[1],
                xx[2] * v2[0] - xx[0] * v2[2],
                xx[0] * v2[1] - xx[1] * v2[0],
            ],
            dtype=np.float64,
        )
        nz = math.sqrt(zz[0] * zz[0] + zz[1] * zz[1] + zz[2] * zz[2])
        zz /= max(nz, 1.0e-30)
        yy = np.array(
            [
                zz[1] * xx[2] - zz[2] * xx[1],
                zz[2] * xx[0] - zz[0] * xx[2],
                zz[0] * xx[1] - zz[1] * xx[0],
            ],
            dtype=np.float64,
        )
        coords[v] = coords[l1] + lengths[v] * (-cos_b[v] * xx + sin_b[v] * (cos_w[v] * yy + sin_w[v] * zz))
    return coords


def extract_dihedrals_deg(coords: np.ndarray, instance: MDGPInstance) -> np.ndarray:
    """Compute signed predecessor dihedral angles in (-180, 180] degrees for atoms 3..N-1."""
    x = np.asarray(coords, dtype=np.float64).reshape(instance.n_atoms, 3)
    p = instance.predecessors[3:]
    a = x[p[:, 1]] - x[p[:, 2]]
    b = x[p[:, 0]] - x[p[:, 1]]
    c = x[3:] - x[p[:, 0]]
    n1 = np.cross(a, b)
    n2 = np.cross(b, c)
    b_norm = np.linalg.norm(b, axis=1)
    yy = b_norm * np.sum(a * n2, axis=1)
    xx = np.sum(n1 * n2, axis=1)
    angles = np.zeros(instance.n_atoms, dtype=np.float64)
    angles[3:] = np.degrees(np.arctan2(yy, xx))
    return angles


def project_to_nerf(
    coords: np.ndarray,
    instance: MDGPInstance,
    *,
    flip_atoms: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project arbitrary 3D coordinates onto the exact stereochemical NeRF manifold.

    Assigned signs (``instance.signs != 0``) are strictly enforced; unassigned signs (``== 0``)
    are read from ``coords`` (with optional discrete flips on ``flip_atoms``), clamped to the
    exact torsion interval, and reconstructed from ``base_triangle``.
    """
    theta = extract_dihedrals_deg(coords, instance)
    branch_signs = np.where(instance.signs != 0, instance.signs, np.where(theta >= 0.0, 1, -1))
    if flip_atoms:
        for atom_idx in flip_atoms:
            idx = int(atom_idx)
            if 3 <= idx < instance.n_atoms and instance.signs[idx] == 0:
                branch_signs[idx] *= -1
    branch_signs = enforce_rigid_pocket_signs(branch_signs, instance)
    lo, hi = torsion_interval_bounds_deg(instance, branch_signs)
    diff = (theta - 0.5 * (lo + hi) + 180.0) % 360.0 - 180.0
    half_w = 0.5 * (hi - lo)
    clamped_angles = 0.5 * (lo + hi) + np.clip(diff, -half_w, half_w)
    clamped_angles[:3] = 0.0
    projected = reconstruct_nerf(clamped_angles, instance)
    return projected, clamped_angles


def _compute_mde_lde(
    dists: np.ndarray, bounds: np.ndarray, exact_mask: np.ndarray
) -> tuple[float, float, np.ndarray]:
    """Exact MDGP.jl MDE_LDE relative error computation."""
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    rel = np.zeros(len(dists), dtype=np.float64)
    if np.any(exact_mask):
        rel[exact_mask] = np.abs(lo[exact_mask] - dists[exact_mask]) / lo[exact_mask]
    interval_mask = ~exact_mask
    if np.any(interval_mask):
        low_viol = np.maximum(lo[interval_mask] - dists[interval_mask], 0.0) / lo[interval_mask]
        high_viol = np.where(
            np.isfinite(hi[interval_mask]),
            np.maximum(dists[interval_mask] - hi[interval_mask], 0.0) / hi[interval_mask],
            0.0,
        )
        rel[interval_mask] = low_viol + high_viol
    return float(np.mean(rel)), float(np.max(rel, initial=0.0)), rel


def evaluate_conformation(coords: np.ndarray, instance: MDGPInstance) -> dict[str, Any]:
    """Audit a 3D conformation in float64 against MDGP.jl distance bounds and local stereochemistry."""
    x = np.asarray(coords, dtype=np.float64).reshape(instance.n_atoms, 3)
    if not np.all(np.isfinite(x)):
        return {
            "finite": False,
            "mde": math.inf,
            "lde": math.inf,
            "raw_mde": math.inf,
            "raw_lde": math.inf,
            "rms_relative_strain": math.inf,
            "violated_edges": int(instance.n_edges),
            "official_pass": False,
            "joint_distance_pass": False,
            "chirality_flips": 0,
            "degenerate_torsions": max(0, int(instance.n_atoms - 3)),
            "max_torsion_excess_deg": math.inf,
            "max_bond_error_angstrom": math.inf,
            "stereochemical_valid": False,
            "strict_pass": False,
            "rigid_chart_mde_floor": math.inf,
            "rigid_chart_lde_floor": math.inf,
            "violated_rigid_edges": int(np.sum(instance.rigid_edge_mask)),
        }

    diffs = x[instance.edges[:, 0]] - x[instance.edges[:, 1]]
    dists = np.linalg.norm(diffs, axis=1)

    mde, lde, rel_tight = _compute_mde_lde(dists, instance.bounds, instance.is_exact_edge)
    raw_exact = (instance.raw_bounds[:, 1] - instance.raw_bounds[:, 0]) <= DEFAULT_TOL_EXACT
    raw_mde, raw_lde, _rel_raw = _compute_mde_lde(dists, instance.raw_bounds, raw_exact)

    # Local stereochemistry audit (bond lengths, chiral signs, torsion intervals)
    p = instance.predecessors[3:]
    d1 = np.linalg.norm(x[3:] - x[p[:, 0]], axis=1)
    d2 = np.linalg.norm(x[3:] - x[p[:, 1]], axis=1)
    max_bond_err = float(
        max(
            np.max(np.abs(d1 - instance.lengths[3:]), initial=0.0),
            np.max(np.abs(d2 - instance.second_lengths[3:]), initial=0.0),
        )
    )

    a = x[p[:, 1]] - x[p[:, 2]]
    b = x[p[:, 0]] - x[p[:, 1]]
    c = x[3:] - x[p[:, 0]]
    n1 = np.cross(a, b)
    n2 = np.cross(b, c)
    degenerate_torsions = int(
        np.sum((np.linalg.norm(n1, axis=1) <= 1.0e-10) | (np.linalg.norm(n2, axis=1) <= 1.0e-10))
    )
    theta = np.degrees(np.arctan2(np.linalg.norm(b, axis=1) * np.sum(a * n2, axis=1), np.sum(n1 * n2, axis=1)))

    assigned = instance.signs[3:] != 0
    chirality_flips = int(np.sum(assigned & ((instance.signs[3:] * theta) < -1.0e-6)))

    eff_signs = np.where(assigned, instance.signs[3:], np.where(theta >= 0.0, 1, -1))
    centers = eff_signs * instance.torsion_centers_deg[3:]
    delta = np.abs((theta - centers + 180.0) % 360.0 - 180.0)
    max_torsion_excess = float(np.max(np.maximum(delta - instance.torsion_widths_deg[3:], 0.0), initial=0.0))

    stereochemical_valid = (
        chirality_flips == 0
        and degenerate_torsions == 0
        and max_torsion_excess <= 1.0e-4
        and max_bond_err <= 1.0e-4
    )
    official_pass = stereochemical_valid and (mde <= OFFICIAL_TOL_MDE)
    joint_pass = (mde <= OFFICIAL_TOL_MDE) and (lde <= OFFICIAL_TOL_LDE)
    strict_pass = stereochemical_valid and (mde <= STRICT_TOL_MDE) and (lde <= OFFICIAL_TOL_LDE)

    # Pure kinematic rigid-subgraph floor in the current discrete sign chart
    rigid_floor_mde = 0.0
    rigid_floor_lde = 0.0
    violated_rigid_edges = 0
    if stereochemical_valid:
        rmask = instance.rigid_edge_mask
        rigid_floor_mde = float(np.sum(rel_tight[rmask]) / len(rel_tight))
        rigid_floor_lde = float(np.max(rel_tight[rmask], initial=0.0))
        violated_rigid_edges = int(np.sum(rmask & (rel_tight > 1.0e-6)))

    return {
        "finite": True,
        "mde": mde,
        "lde": lde,
        "raw_mde": raw_mde,
        "raw_lde": raw_lde,
        "rms_relative_strain": float(math.sqrt(np.mean(rel_tight * rel_tight))),
        "violated_edges": int(np.sum(rel_tight > 1.0e-6)),
        "official_pass": bool(official_pass),
        "joint_distance_pass": bool(joint_pass),
        "chirality_flips": chirality_flips,
        "degenerate_torsions": degenerate_torsions,
        "max_torsion_excess_deg": max_torsion_excess,
        "max_bond_error_angstrom": max_bond_err,
        "stereochemical_valid": bool(stereochemical_valid),
        "strict_pass": bool(strict_pass),
        "rigid_chart_mde_floor": rigid_floor_mde,
        "rigid_chart_lde_floor": rigid_floor_lde,
        "violated_rigid_edges": violated_rigid_edges,
    }


def summarize_restraint_violations(
    coords: np.ndarray, instance: MDGPInstance, *, top_k: int = 8
) -> dict[str, Any]:
    """Return structural diagnostics by sequence range and kinematic XOR sign candidates."""
    x = np.asarray(coords, dtype=np.float64).reshape(instance.n_atoms, 3)
    diffs = x[instance.edges[:, 0]] - x[instance.edges[:, 1]]
    dists = np.linalg.norm(diffs, axis=1)
    _, _, rel = _compute_mde_lde(dists, instance.bounds, instance.is_exact_edge)

    seq = instance.edge_seq_sep
    short_m = seq <= 1
    med_m = (seq >= 2) & (seq <= 5)
    long_m = seq > 5

    worst_order = np.argsort(rel)[::-1]
    top_edges = []
    xor_scores = np.zeros(len(instance.free_sign_atoms), dtype=np.float64)
    for idx in worst_order[: max(top_k, 16)]:
        if rel[idx] <= 1.0e-7:
            break
        u, v = int(instance.edges[idx, 0]), int(instance.edges[idx, 1])
        if len(top_edges) < top_k:
            top_edges.append(
                {
                    "atoms_0based": [u, v],
                    "labels": [
                        f"{instance.residue_names[u]}{instance.residue_ids[u]}:{instance.atom_names[u]}",
                        f"{instance.residue_names[v]}{instance.residue_ids[v]}:{instance.atom_names[v]}",
                    ],
                    "seq_sep": int(seq[idx]),
                    "distance": round(float(dists[idx]), 5),
                    "bounds": [
                        round(float(instance.bounds[idx, 0]), 5),
                        None if not math.isfinite(instance.bounds[idx, 1]) else round(float(instance.bounds[idx, 1]), 5),
                    ],
                    "rel_violation": round(float(rel[idx]), 6),
                    "rigid_in_current_chart": bool(instance.rigid_edge_mask[idx]),
                }
            )
        if len(instance.free_sign_atoms) > 0:
            xor_scores += rel[idx] * instance.free_sign_edge_xor[idx]

    candidate_sign_atoms = []
    if len(instance.free_sign_atoms) > 0 and np.max(xor_scores, initial=0.0) > 0.0:
        ranked_s = np.argsort(xor_scores)[::-1]
        for s_idx in ranked_s[:top_k]:
            if xor_scores[s_idx] <= 0.0:
                break
            atom = int(instance.free_sign_atoms[s_idx])
            candidate_sign_atoms.append(
                {
                    "atom_0based": atom,
                    "label": f"{instance.residue_names[atom]}{instance.residue_ids[atom]}:{instance.atom_names[atom]}",
                    "center_deg": round(float(instance.torsion_centers_deg[atom]), 2),
                    "width_deg": round(float(instance.torsion_widths_deg[atom]), 2),
                    "kinematic_violation_coupling": round(float(xor_scores[s_idx]), 6),
                }
            )

    return {
        "by_sequence_separation": {
            "local_seq_0_1": {
                "edges": int(np.sum(short_m)),
                "max_rel_violation": round(float(np.max(rel[short_m], initial=0.0)), 6),
                "mean_rel_violation": round(float(np.mean(rel[short_m])) if np.any(short_m) else 0.0, 6),
            },
            "medium_seq_2_5": {
                "edges": int(np.sum(med_m)),
                "max_rel_violation": round(float(np.max(rel[med_m], initial=0.0)), 6),
                "mean_rel_violation": round(float(np.mean(rel[med_m])) if np.any(med_m) else 0.0, 6),
            },
            "long_range_seq_gt_5": {
                "edges": int(np.sum(long_m)),
                "max_rel_violation": round(float(np.max(rel[long_m], initial=0.0)), 6),
                "mean_rel_violation": round(float(np.mean(rel[long_m])) if np.any(long_m) else 0.0, 6),
            },
        },
        "worst_violated_edges": top_edges,
        "coupled_ambiguous_sign_atoms": candidate_sign_atoms,
    }


def deduce_rigid_pocket_signs(instance: MDGPInstance) -> tuple[np.ndarray, int]:
    """Deduce unassigned rigid torsion signs uniquely determined by local rigid distance invariants.

    ``MDGP.jl``'s ``planarity!(tol_planar=20.0)`` zeroes ``signs[i]`` on quasi-planar peptide
    atoms (e.g. ``+-164.6 deg``, ``width=0``). Whenever a distance edge has zero continuous
    variable torsions along its kinematic path (``instance.rigid_edge_mask``), its Euclidean
    length is an exact SE(3)-invariant function of only the discrete signs in its connected
    XOR component. Enumerating small components (``<= 10`` rigid signs) in ``O(N)`` time resolves
    local reflections before continuous optimization without accessing any reference coordinates.

    Returns ``(deduced_signs, num_deduced_atoms)``.
    """
    deduced = instance.signs.copy()
    fs_list = list(instance.free_sign_atoms)
    rigid_free = [int(a) for a in fs_list if instance.torsion_widths_deg[a] == 0.0]
    if not rigid_free:
        return deduced, 0

    rf_cols = [fs_list.index(a) for a in rigid_free]
    rmask = instance.rigid_edge_mask & (~instance.is_predecessor_edge)
    r_edges = np.flatnonzero(rmask)
    if len(r_edges) == 0:
        return deduced, 0

    xor_mat = instance.free_sign_edge_xor[r_edges][:, rf_cols]
    k_total = len(rigid_free)
    visited = [False] * k_total
    n_fixed = 0

    # Single reference NeRF prefix: rigid-body rotations upstream of min(comp_s) preserve d(u, v)
    base_ang = np.where(instance.signs != 0, instance.signs, 1) * instance.torsion_centers_deg
    x_ref = reconstruct_nerf(base_ang, instance)
    rad_ref = np.radians(base_ang)
    preds = instance.predecessors
    lengths = instance.lengths
    cb = instance.cos_bond
    sb = instance.sin_bond

    for s in range(k_total):
        if visited[s] or not np.any(xor_mat[:, s]):
            visited[s] = True
            continue
        comp_s = [s]
        visited[s] = True
        queue = [s]
        comp_e = set()
        while queue:
            cur = queue.pop()
            for ei in np.flatnonzero(xor_mat[:, cur]):
                comp_e.add(int(ei))
                for nb in np.flatnonzero(xor_mat[ei]):
                    if not visited[nb]:
                        visited[nb] = True
                        comp_s.append(int(nb))
                        queue.append(int(nb))
        if len(comp_s) > 10:
            continue

        e_global = r_edges[sorted(comp_e)]
        min_var_atom = max(3, min(rigid_free[si] for si in comp_s))
        max_a = max(
            int(np.max(instance.edges[e_global])),
            max(rigid_free[si] for si in comp_s),
        )
        x_work = x_ref[: max_a + 1].copy()
        errs = np.empty(1 << len(comp_s), dtype=np.float64)

        for mask_bits in range(1 << len(comp_s)):
            rad = rad_ref[: max_a + 1].copy()
            for bit_i, si in enumerate(comp_s):
                ai = rigid_free[si]
                sgn = 1.0 if ((mask_bits >> bit_i) & 1) == 0 else -1.0
                rad[ai] = math.radians(sgn * float(instance.torsion_centers_deg[ai]))
            for v in range(min_var_atom, max_a + 1):
                l1, l2, l3 = int(preds[v, 0]), int(preds[v, 1]), int(preds[v, 2])
                v1 = x_work[l1] - x_work[l2]
                xx = v1 / max(float(np.linalg.norm(v1)), 1.0e-30)
                zz = np.cross(xx, x_work[l3] - x_work[l2])
                zz /= max(float(np.linalg.norm(zz)), 1.0e-30)
                yy = np.cross(zz, xx)
                x_work[v] = x_work[l1] + lengths[v] * (
                    -cb[v] * xx + sb[v] * (math.cos(rad[v]) * yy + math.sin(rad[v]) * zz)
                )
            dists = np.linalg.norm(
                x_work[instance.edges[e_global, 0]] - x_work[instance.edges[e_global, 1]],
                axis=1,
            )
            _, lde_c, _ = _compute_mde_lde(
                dists, instance.bounds[e_global], instance.is_exact_edge[e_global]
            )
            errs[mask_bits] = lde_c

        # Per-atom marginal reflection test: immune to spectator ties inside multi-atom pockets
        for bit_i, si in enumerate(comp_s):
            pos_min = float(
                min(errs[m] for m in range(1 << len(comp_s)) if ((m >> bit_i) & 1) == 0)
            )
            neg_min = float(
                min(errs[m] for m in range(1 << len(comp_s)) if ((m >> bit_i) & 1) == 1)
            )
            lo_e = min(pos_min, neg_min)
            hi_e = max(pos_min, neg_min)
            if (hi_e - lo_e) > 1.0e-5 and lo_e <= 0.25 * hi_e:
                ai = rigid_free[si]
                deduced[ai] = 1 if pos_min < neg_min else -1
                n_fixed += 1

    return deduced, n_fixed


def _build_rigid_pocket_rules(
    instance: MDGPInstance,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Enumerate small rigid free-sign XOR components and store their minimum-strain sign masks."""
    fs_list = list(instance.free_sign_atoms)
    rigid_free = [int(a) for a in fs_list if instance.torsion_widths_deg[a] == 0.0]
    if not rigid_free:
        return []
    rf_cols = [fs_list.index(a) for a in rigid_free]
    rmask = instance.rigid_edge_mask & (~instance.is_predecessor_edge)
    r_edges = np.flatnonzero(rmask)
    if len(r_edges) == 0:
        return []

    xor_mat = instance.free_sign_edge_xor[r_edges][:, rf_cols]
    k_total = len(rigid_free)
    visited = [False] * k_total
    rules: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    base_ang = np.where(instance.signs != 0, instance.signs, 1) * instance.torsion_centers_deg
    x_ref = reconstruct_nerf(base_ang, instance)
    rad_ref = np.radians(base_ang)
    preds = instance.predecessors
    lengths = instance.lengths
    cb = instance.cos_bond
    sb = instance.sin_bond

    for s in range(k_total):
        if visited[s] or not np.any(xor_mat[:, s]):
            visited[s] = True
            continue
        comp_s = [s]
        visited[s] = True
        queue = [s]
        comp_e = set()
        while queue:
            cur = queue.pop()
            for ei in np.flatnonzero(xor_mat[:, cur]):
                comp_e.add(int(ei))
                for nb in np.flatnonzero(xor_mat[ei]):
                    if not visited[nb]:
                        visited[nb] = True
                        comp_s.append(int(nb))
                        queue.append(int(nb))
        if len(comp_s) > 8:
            continue

        comp_atoms = tuple(sorted(rigid_free[si] for si in comp_s))
        e_global = r_edges[sorted(comp_e)]
        min_var_atom = max(3, min(comp_atoms))
        max_a = max(int(np.max(instance.edges[e_global])), max(comp_atoms))
        x_work = x_ref[: max_a + 1].copy()
        errs = np.empty(1 << len(comp_atoms), dtype=np.float64)

        for mask_bits in range(1 << len(comp_atoms)):
            rad = rad_ref[: max_a + 1].copy()
            for bit_i, ai in enumerate(comp_atoms):
                sgn = 1.0 if ((mask_bits >> bit_i) & 1) == 0 else -1.0
                rad[ai] = math.radians(sgn * float(instance.torsion_centers_deg[ai]))
            for v in range(min_var_atom, max_a + 1):
                l1, l2, l3 = int(preds[v, 0]), int(preds[v, 1]), int(preds[v, 2])
                v1 = x_work[l1] - x_work[l2]
                xx = v1 / max(float(np.linalg.norm(v1)), 1.0e-30)
                zz = np.cross(xx, x_work[l3] - x_work[l2])
                zz /= max(float(np.linalg.norm(zz)), 1.0e-30)
                yy = np.cross(zz, xx)
                x_work[v] = x_work[l1] + lengths[v] * (
                    -cb[v] * xx + sb[v] * (math.cos(rad[v]) * yy + math.sin(rad[v]) * zz)
                )
            dists = np.linalg.norm(
                x_work[instance.edges[e_global, 0]] - x_work[instance.edges[e_global, 1]],
                axis=1,
            )
            _, lde_c, _ = _compute_mde_lde(
                dists, instance.bounds[e_global], instance.is_exact_edge[e_global]
            )
            errs[mask_bits] = lde_c

        min_e = float(np.min(errs))
        max_e = float(np.max(errs))
        if (max_e - min_e) > 1.0e-5:
            valid_masks = tuple(
                int(m) for m in range(1 << len(comp_atoms)) if errs[m] <= min_e + 1.0e-5
            )
            if 0 < len(valid_masks) < (1 << len(comp_atoms)):
                rules.append((comp_atoms, valid_masks))

    return rules


def enforce_rigid_pocket_signs(branch_signs: np.ndarray, instance: MDGPInstance) -> np.ndarray:
    """Snap parity-coupled rigid pockets (e.g. ``[CA_r, H_r]``) to the nearest valid mask, flipping leaves first."""
    out = branch_signs.copy()
    if not instance.rigid_pocket_rules:
        return out
    has_leaf = len(instance.is_leaf_atom) == instance.n_atoms
    for comp_atoms, valid_masks in instance.rigid_pocket_rules:
        cur_m = 0
        for bit_i, ai in enumerate(comp_atoms):
            if out[ai] < 0:
                cur_m |= 1 << bit_i
        if cur_m in valid_masks:
            continue
        # Prefer flipping terminal leaf atoms (e.g. amide H) so downstream backbone stays unperturbed
        best_m = valid_masks[0]
        best_cost = 10**9
        for cand_m in valid_masks:
            diff_m = cur_m ^ cand_m
            cost = 0
            for bit_i, ai in enumerate(comp_atoms):
                if (diff_m >> bit_i) & 1:
                    cost += 1 if (has_leaf and instance.is_leaf_atom[ai]) else 100
            if cost < best_cost:
                best_cost = cost
                best_m = cand_m
        for bit_i, ai in enumerate(comp_atoms):
            if instance.signs[ai] == 0:
                out[ai] = 1 if ((best_m >> bit_i) & 1) == 0 else -1
    return out


def apply_deduced_rigid_signs(instance: MDGPInstance) -> tuple[MDGPInstance, int]:
    """Return a copy of ``instance`` with uniquely deduced rigid pocket signs applied."""
    deduced_signs, n_fixed = deduce_rigid_pocket_signs(instance)
    if n_fixed == 0:
        return instance, 0
    return replace(instance, signs=deduced_signs), n_fixed
