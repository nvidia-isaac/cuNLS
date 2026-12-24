# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Procedural synthetic polypeptide MDGP generator for unit tests and zero-leakage SFT data.

Generates physically realizable HC-order-1 polypeptide chains (5 atoms per residue:
``N, CA, C, H, HA``) with exact covalent geometry, chiral ``CA`` centers, quasi-planar peptide
bonds (``signs == 0``), short/medium/long-range NOE distance intervals, and VdW steric bounds.
Zero PDB files or ``MDGP.jl`` benchmark data are read.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from cunls_mdgp.kinematics import (
    DEFAULT_TOL_EXACT,
    DEFAULT_TOL_PLANAR_DEG,
    MDGPInstance,
    _build_rigid_pocket_rules,
    _compute_descendant_mask,
    _compute_rigid_edge_mask,
    _cos_law,
)


def make_synthetic_mdgp_instance(
    n_residues: int = 16,
    *,
    seed: int = 42,
    noe_cutoff_angstrom: float = 5.0,
    noe_rel_halfwidth: float = 0.06,
    name: str | None = None,
) -> Tuple[MDGPInstance, np.ndarray]:
    """Generate a synthetic realizable ``MDGPInstance`` and its ground-truth ``(N, 3)`` coordinates.

    Ground-truth coordinates are returned solely for unit-test verification and never stored on
    the ``MDGPInstance`` passed to solvers or agent harnesses.
    """
    if n_residues < 3:
        raise ValueError(f"make_synthetic_mdgp_instance: n_residues must be >= 3 (got {n_residues}).")

    rng = np.random.default_rng(seed)
    atoms_per_res = 5  # N, CA, C, H, HA in DDGP discretization order
    n_atoms = n_residues * atoms_per_res
    inst_name = name or f"SYNTH_R{n_residues}_S{seed}"

    atom_names: List[str] = []
    residue_ids = np.zeros(n_atoms, dtype=np.int32)
    residue_names: List[str] = []
    aa_pool = ["ALA", "VAL", "LEU", "SER", "GLU", "LYS", "TYR", "THR"]

    predecessors = np.zeros((n_atoms, 3), dtype=np.int32)
    lengths = np.zeros(n_atoms, dtype=np.float64)
    bond_angles_deg = np.zeros(n_atoms, dtype=np.float64)
    true_omega_deg = np.zeros(n_atoms, dtype=np.float64)
    raw_signs = np.zeros(n_atoms, dtype=np.int32)
    widths_deg = np.zeros(n_atoms, dtype=np.float64)

    # Choose secondary-structure segments (compact helix-turn-helix folds for tertiary NOEs)
    seg_len = max(5, n_residues // 3)
    for r in range(n_residues):
        rname = str(aa_pool[int(rng.integers(0, len(aa_pool)))])
        base = r * atoms_per_res
        for off, aname in enumerate(("N", "CA", "C", "H", "HA")):
            idx = base + off
            atom_names.append(aname)
            residue_ids[idx] = r + 1
            residue_names.append(rname)

        # Secondary structure motif torsion targets
        seg_id = (r // seg_len) % 3
        if r % seg_len in (seg_len - 1, seg_len - 2) and r > 1:
            # Hairpin / loop turn to fold segments back into tertiary contact
            phi = float(rng.uniform(-95.0, 65.0))
            psi = float(rng.uniform(-45.0, 135.0))
        elif seg_id % 2 == 0:
            # Right-handed alpha-helical basin
            phi = float(rng.normal(-62.0, 8.0))
            psi = float(rng.normal(-42.0, 8.0))
        else:
            # Extended / collapsed beta-like strand
            phi = float(rng.normal(-118.0, 12.0))
            psi = float(rng.normal(128.0, 12.0))

        if abs(phi) < 15.0:
            phi = -35.0
        if abs(psi) < 15.0:
            psi = -35.0

        # Atom 0..2 of residue 0 form the base triangle
        if r == 0:
            # 0: N0, 1: CA0, 2: C0, 3: H0, 4: HA0
            predecessors[3] = [1, 0, 2]
            lengths[3] = 1.01
            bond_angles_deg[3] = 119.0
            true_omega_deg[3] = 176.0
            raw_signs[3] = 1
            widths_deg[3] = 0.0

            predecessors[4] = [1, 0, 2]
            lengths[4] = 1.09
            bond_angles_deg[4] = 109.5
            true_omega_deg[4] = -120.0
            raw_signs[4] = -1
            widths_deg[4] = 0.0
        else:
            prev_n = (r - 1) * atoms_per_res + 0
            prev_ca = (r - 1) * atoms_per_res + 1
            prev_c = (r - 1) * atoms_per_res + 2
            cur_n = base + 0
            cur_ca = base + 1
            cur_c = base + 2
            cur_h = base + 3
            cur_ha = base + 4

            # cur_n placed from (prev_c, prev_ca, prev_n) via psi_{r-1} (variable!)
            predecessors[cur_n] = [prev_c, prev_ca, prev_n]
            lengths[cur_n] = 1.33
            bond_angles_deg[cur_n] = 116.5
            true_omega_deg[cur_n] = psi
            raw_signs[cur_n] = 1 if psi >= 0 else -1
            widths_deg[cur_n] = 30.0

            # cur_ca placed from (cur_n, prev_c, prev_ca) via peptide omega ~ +-176 deg (quasi-planar rigid!)
            pep_omega = float(rng.choice([-1.0, 1.0]) * rng.uniform(173.0, 178.5))
            predecessors[cur_ca] = [cur_n, prev_c, prev_ca]
            lengths[cur_ca] = 1.46
            bond_angles_deg[cur_ca] = 121.5
            true_omega_deg[cur_ca] = pep_omega
            raw_signs[cur_ca] = 1 if pep_omega >= 0 else -1
            widths_deg[cur_ca] = 0.0

            # cur_c placed from (cur_ca, cur_n, prev_c) via phi_r (variable!)
            predecessors[cur_c] = [cur_ca, cur_n, prev_c]
            lengths[cur_c] = 1.52
            bond_angles_deg[cur_c] = 111.0
            true_omega_deg[cur_c] = phi
            raw_signs[cur_c] = 1 if phi >= 0 else -1
            widths_deg[cur_c] = 30.0

            # cur_h (amide proton leaf!) placed from (cur_n, prev_c, prev_ca) opposite cur_ca (~ +-4 deg from trans)
            h_omega = -math.copysign(180.0 - abs(pep_omega), pep_omega)
            predecessors[cur_h] = [cur_n, prev_c, prev_ca]
            lengths[cur_h] = 1.01
            bond_angles_deg[cur_h] = 119.5
            true_omega_deg[cur_h] = h_omega
            raw_signs[cur_h] = 1 if h_omega >= 0 else -1
            widths_deg[cur_h] = 0.0

            # cur_ha (chiral L-alpha proton) placed from (cur_ca, cur_n, cur_c) at ~ -121 deg (assigned chiral sign!)
            predecessors[cur_ha] = [cur_ca, cur_n, cur_c]
            lengths[cur_ha] = 1.09
            bond_angles_deg[cur_ha] = 109.5
            true_omega_deg[cur_ha] = -121.0
            raw_signs[cur_ha] = -1
            widths_deg[cur_ha] = 0.0

    # Base triangle for atoms 0, 1, 2 (N0, CA0, C0)
    d01, d12 = 1.46, 1.52
    th012 = math.radians(111.0)
    base_triangle = np.array(
        [
            [-d01, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-d12 * math.cos(th012), d12 * math.sin(th012), 0.0],
        ],
        dtype=np.float64,
    )

    cos_bond = np.zeros(n_atoms, dtype=np.float64)
    sin_bond = np.zeros(n_atoms, dtype=np.float64)
    second_lengths = np.zeros(n_atoms, dtype=np.float64)

    coords_gt = np.zeros((n_atoms, 3), dtype=np.float64)
    coords_gt[:3] = base_triangle
    for v in range(3, n_atoms):
        l1, l2, l3 = int(predecessors[v, 0]), int(predecessors[v, 1]), int(predecessors[v, 2])
        p1, p2, p3 = coords_gt[l1], coords_gt[l2], coords_gt[l3]
        d21 = float(np.linalg.norm(p1 - p2))
        th = math.radians(bond_angles_deg[v])
        cb = math.cos(th)
        sb = math.sin(th)
        cos_bond[v] = cb
        sin_bond[v] = sb
        second_lengths[v] = math.sqrt(lengths[v] ** 2 + d21**2 - 2.0 * lengths[v] * d21 * cb)

        v1 = p1 - p2
        xx = v1 / np.linalg.norm(v1)
        zz = np.cross(xx, p3 - p2)
        zz /= np.linalg.norm(zz)
        yy = np.cross(zz, xx)
        om = math.radians(true_omega_deg[v])
        coords_gt[v] = p1 + lengths[v] * (-cb * xx + sb * (math.cos(om) * yy + math.sin(om) * zz))

    # Torsion centers containing true_omega_deg inside [sgn*center - width, sgn*center + width]
    centers_deg = np.abs(true_omega_deg).copy()
    for v in range(3, n_atoms):
        if widths_deg[v] > 0.0:
            jitter = float(rng.uniform(-0.35 * widths_deg[v], 0.35 * widths_deg[v]))
            c_new = float(np.clip(abs(true_omega_deg[v]) + jitter, widths_deg[v] + 2.0, 178.0))
            # Ensure true_omega remains strictly inside interval
            if abs(abs(true_omega_deg[v]) - c_new) <= 0.9 * widths_deg[v]:
                centers_deg[v] = c_new

    # Apply MDGP.jl planarity!(tol_planar=20.0)
    signs = raw_signs.copy()
    for v in range(3, n_atoms):
        if signs[v] != 0:
            c_d = float(centers_deg[v])
            eff_d = float(widths_deg[v]) if widths_deg[v] > 0.0 else DEFAULT_TOL_PLANAR_DEG
            if ((c_d - eff_d < 0.0) and (c_d + eff_d > 0.0)) or (
                (c_d - eff_d < 180.0) and (c_d + eff_d > 180.0)
            ):
                signs[v] = 0

    # Build distance restraint graph: exact predecessors + local peptide exact H-bonds + NOEs + VdW
    pred_pairs = set()
    edges_list: List[Tuple[int, int]] = []
    bounds_list: List[Tuple[float, float]] = []
    is_pred_list: List[bool] = []
    is_vdw_list: List[bool] = []

    def add_edge(a: int, b: int, lo: float, hi: float, pred_flag: bool, vdw_flag: bool) -> None:
        u, w = (a, b) if a < b else (b, a)
        edges_list.append((u, w))
        bounds_list.append((lo, hi))
        is_pred_list.append(pred_flag)
        is_vdw_list.append(vdw_flag)

    # 1. Exact base triangle + predecessor frame edges (l1, v), (l2, v), and rigid (l3, v) when width == 0
    for a, b in ((0, 1), (0, 2), (1, 2)):
        d_exact = float(np.linalg.norm(coords_gt[a] - coords_gt[b]))
        pred_pairs.add((a, b))
        add_edge(a, b, d_exact, d_exact, True, False)

    seen_pairs = set(pred_pairs)
    for v in range(3, n_atoms):
        for p_col in (0, 1):
            p = int(predecessors[v, p_col])
            key = (min(p, v), max(p, v))
            if key not in seen_pairs:
                seen_pairs.add(key)
                d_exact = float(np.linalg.norm(coords_gt[p] - coords_gt[v]))
                add_edge(key[0], key[1], d_exact, d_exact, True, False)

    # 2. Local rigid intra-peptide distances (e.g. CA_{r-1} -- H_r) and spatial NOE intervals <= cutoff
    diff_mat = coords_gt[:, None, :] - coords_gt[None, :, :]
    dist_mat = np.linalg.norm(diff_mat, axis=2)

    for r in range(1, n_residues):
        prev_ca = (r - 1) * atoms_per_res + 1
        cur_h = r * atoms_per_res + 3
        key = (prev_ca, cur_h)
        if key not in seen_pairs:
            seen_pairs.add(key)
            d_val = float(dist_mat[prev_ca, cur_h])
            add_edge(prev_ca, cur_h, d_val, d_val, False, False)

    for u in range(n_atoms):
        for v in range(u + 1, n_atoms):
            if (u, v) in seen_pairs:
                continue
            d_val = float(dist_mat[u, v])
            if d_val <= noe_cutoff_angstrom:
                seen_pairs.add((u, v))
                lo = max(1.0, d_val * (1.0 - noe_rel_halfwidth))
                hi = max(lo + 0.05, d_val * (1.0 + noe_rel_halfwidth))
                add_edge(u, v, lo, hi, False, False)
            elif abs(u - v) <= 12 or (u % atoms_per_res == 1 and v % atoms_per_res == 1):
                # Steric VdW lower bounds on nearby chain atoms and all CA-CA pairs
                vdw_lo = min(2.2, 0.85 * d_val)
                seen_pairs.add((u, v))
                add_edge(u, v, vdw_lo, math.inf, False, True)

    edges = np.asarray(edges_list, dtype=np.int32)
    bounds = np.asarray(bounds_list, dtype=np.float64)
    is_pred = np.asarray(is_pred_list, dtype=bool)
    is_vdw = np.asarray(is_vdw_list, dtype=bool)
    is_exact = (bounds[:, 1] - bounds[:, 0]) <= DEFAULT_TOL_EXACT
    edge_seq_sep = np.abs(residue_ids[edges[:, 0]] - residue_ids[edges[:, 1]]).astype(np.int32)

    variable_atoms = np.flatnonzero((np.arange(n_atoms) >= 3) & (widths_deg > 0.0)).astype(np.int32)
    free_sign_atoms = np.flatnonzero(
        (np.arange(n_atoms) >= 3)
        & (signs == 0)
        & (np.abs(np.sin(np.radians(centers_deg))) > 1.0e-8)
    ).astype(np.int32)

    descendant_mask = _compute_descendant_mask(predecessors, variable_atoms, n_atoms)
    edge_kin_sign = (
        descendant_mask[:, edges[:, 0]].T.astype(np.int8)
        - descendant_mask[:, edges[:, 1]].T.astype(np.int8)
    )
    free_sign_desc = _compute_descendant_mask(predecessors, free_sign_atoms, n_atoms)
    free_sign_xor = (free_sign_desc[:, edges[:, 0]] ^ free_sign_desc[:, edges[:, 1]]).T
    rigid_edge_mask = _compute_rigid_edge_mask(n_atoms, predecessors, widths_deg, edges)

    backward_adj: List[List[int]] = [[] for _ in range(n_atoms)]
    for k, (u, v) in enumerate(edges):
        backward_adj[int(v)].append(k)
    backward_adj_edges = [np.array(lst, dtype=np.int32) for lst in backward_adj]

    ref_preds = set(int(x) for x in predecessors[3:].reshape(-1))
    is_leaf = np.array([i not in ref_preds for i in range(n_atoms)], dtype=bool)

    inst = MDGPInstance(
        name=inst_name,
        n_atoms=n_atoms,
        n_edges=len(edges),
        edges=edges,
        bounds=bounds,
        raw_bounds=bounds.copy(),
        is_predecessor_edge=is_pred,
        is_vdw_edge=is_vdw,
        is_exact_edge=is_exact,
        predecessors=predecessors,
        signs=signs,
        raw_signs=raw_signs,
        torsion_centers_deg=centers_deg,
        torsion_widths_deg=widths_deg,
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
        edge_kinematic_sign=edge_kin_sign,
        free_sign_edge_xor=free_sign_xor,
        rigid_edge_mask=rigid_edge_mask,
        backward_adj_edges=backward_adj_edges,
        is_leaf_atom=is_leaf,
    )
    inst.rigid_pocket_rules = _build_rigid_pocket_rules(inst)
    return inst, coords_gt
