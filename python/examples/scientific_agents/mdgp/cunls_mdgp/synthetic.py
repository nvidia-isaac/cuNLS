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
from pathlib import Path

import numpy as np

from cunls_mdgp.kinematics import (
    DEFAULT_TOL_EXACT,
    DEFAULT_TOL_PLANAR_DEG,
    MDGPInstance,
    _build_rigid_pocket_rules,
    _compute_descendant_mask,
    _compute_rigid_edge_mask,
    _tighten_third_predecessor_bounds,
)


def make_synthetic_mdgp_instance(
    n_residues: int = 16,
    *,
    seed: int = 42,
    noe_cutoff_angstrom: float = 5.0,
    noe_rel_halfwidth: float = 0.06,
    fold_family: str = "mixed",
    all_pairs_vdw: bool = False,
    ambiguous_sign_prob: float = 0.0,
    torsion_width_deg: float = 30.0,
    name: str | None = None,
) -> tuple[MDGPInstance, np.ndarray]:
    """Generate a synthetic realizable ``MDGPInstance`` and its ground-truth ``(N, 3)`` coordinates.

    Supports diverse structural regimes while never reading any PDB or benchmark file:
    - ``fold_family``: ``"mixed"`` (helix-turn-strand), ``"helical_bundle"`` (multi-helix tertiary
      packing), ``"beta_sheet"`` (antiparallel hairpins with long-range sheet contacts), or
      ``"globular_coil"`` (loop-rich irregular globular fold).
    - ``all_pairs_vdw``: when ``True``, emits steric VdW lower bounds across all non-NOE atom pairs
      (dense :math:`\\binom{N}{2}` steric restraint regime).
    - ``ambiguous_sign_prob``: probability in ``[0, 1]`` of stripping chiral torsion signs
      (``signs[v] = 0``) on variable backbone torsions to stress mirror/chiral sign disambiguation.

    Ground-truth coordinates are returned solely for unit-test verification and never stored on
    the ``MDGPInstance`` passed to solvers or agent harnesses.
    """
    if n_residues < 3:
        raise ValueError(f"make_synthetic_mdgp_instance: n_residues must be >= 3 (got {n_residues}).")
    if fold_family not in ("mixed", "helical_bundle", "beta_sheet", "globular_coil"):
        raise ValueError(
            f"make_synthetic_mdgp_instance: unknown fold_family '{fold_family}' "
            "(expected one of: mixed, helical_bundle, beta_sheet, globular_coil)."
        )

    rng = np.random.default_rng(seed)
    atoms_per_res = 5  # N, CA, C, H, HA in DDGP discretization order
    n_atoms = n_residues * atoms_per_res
    if name is not None:
        inst_name = name
    elif fold_family == "mixed" and not all_pairs_vdw and ambiguous_sign_prob <= 0.0:
        inst_name = f"SYNTH_R{n_residues}_S{seed}"
    else:
        tag = {"mixed": "MX", "helical_bundle": "HB", "beta_sheet": "BS", "globular_coil": "GC"}[fold_family]
        vtag = "_VDW" if all_pairs_vdw else ""
        stag = f"_AMB{round(ambiguous_sign_prob * 100)}" if ambiguous_sign_prob > 0.0 else ""
        inst_name = f"SYNTH_{tag}{vtag}{stag}_R{n_residues}_S{seed}"

    atom_names: list[str] = []
    residue_ids = np.zeros(n_atoms, dtype=np.int32)
    residue_names: list[str] = []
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

        # Secondary structure motif torsion targets across diverse fold families
        seg_id = (r // seg_len) % 3
        if fold_family == "mixed":
            if r % seg_len in (seg_len - 1, seg_len - 2) and r > 1:
                phi = float(rng.uniform(-95.0, 65.0))
                psi = float(rng.uniform(-45.0, 135.0))
            elif seg_id % 2 == 0:
                phi = float(rng.normal(-62.0, 8.0))
                psi = float(rng.normal(-42.0, 8.0))
            else:
                phi = float(rng.normal(-118.0, 12.0))
                psi = float(rng.normal(128.0, 12.0))
        elif fold_family == "helical_bundle":
            if r % seg_len in (seg_len - 1, seg_len - 2) and r > 1:
                # Tight reverse turn packing antiparallel helices into tertiary contact
                phi = float(rng.normal(-85.0, 18.0) if (r % 2 == 0) else rng.normal(58.0, 14.0))
                psi = float(rng.normal(15.0, 22.0) if (r % 2 == 0) else rng.normal(35.0, 18.0))
            else:
                phi = float(rng.normal(-61.0, 6.5))
                psi = float(rng.normal(-43.0, 6.5))
        elif fold_family == "beta_sheet":
            strand_len = max(4, n_residues // 4)
            if r % strand_len in (strand_len - 1, strand_len - 2) and r > 1:
                # Type-I' / Type-II' beta-hairpin turn
                if r % strand_len == strand_len - 2:
                    phi = float(rng.normal(58.0, 10.0))
                    psi = float(rng.normal(-122.0, 12.0))
                else:
                    phi = float(rng.normal(-82.0, 12.0))
                    psi = float(rng.normal(12.0, 14.0))
            else:
                phi = float(rng.normal(-124.0, 10.0))
                psi = float(rng.normal(132.0, 10.0))
        else:  # globular_coil
            if r % 4 == 0:
                phi = float(rng.uniform(-135.0, 75.0))
                psi = float(rng.uniform(-65.0, 150.0))
            elif r % 2 == 0:
                phi = float(rng.normal(-72.0, 18.0))
                psi = float(rng.normal(138.0, 18.0))  # polyproline-II / coil basin
            else:
                phi = float(rng.normal(-66.0, 16.0))
                psi = float(rng.normal(-32.0, 16.0))

        phi = ((phi + 180.0) % 360.0) - 180.0
        if phi <= -180.0:
            phi = 180.0
        psi = ((psi + 180.0) % 360.0) - 180.0
        if psi <= -180.0:
            psi = 180.0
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
            widths_deg[cur_n] = float(torsion_width_deg)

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
            widths_deg[cur_c] = float(torsion_width_deg)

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

    # Apply MDGP.jl planarity!(tol_planar=20.0) plus optional chiral sign ambiguity
    signs = raw_signs.copy()
    for v in range(3, n_atoms):
        if signs[v] != 0:
            c_d = float(centers_deg[v])
            eff_d = float(widths_deg[v]) if widths_deg[v] > 0.0 else DEFAULT_TOL_PLANAR_DEG
            if ((c_d - eff_d < 0.0) and (c_d + eff_d > 0.0)) or (  # noqa: SIM114
                (c_d - eff_d < 180.0) and (c_d + eff_d > 180.0)
            ):
                signs[v] = 0
            elif (
                ambiguous_sign_prob > 0.0
                and widths_deg[v] > 0.0
                and float(rng.random()) < ambiguous_sign_prob
            ):
                signs[v] = 0

    # Build distance restraint graph: exact predecessors + local peptide exact H-bonds + NOEs + VdW
    pred_pairs = set()
    edges_list: list[tuple[int, int]] = []
    bounds_list: list[tuple[float, float]] = []
    is_pred_list: list[bool] = []
    is_vdw_list: list[bool] = []

    def add_edge(a: int, b: int, lo: float, hi: float, pred_flag: bool, vdw_flag: bool) -> None:
        u, w = (a, b) if a < b else (b, a)
        edges_list.append((u, w))
        bounds_list.append((lo, hi))
        is_pred_list.append(pred_flag)
        is_vdw_list.append(vdw_flag)

    # 1. Exact base triangle + immediate predecessor edges (p1, v), (p2, v), and zero-width (p3, v)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        d_exact = float(np.linalg.norm(coords_gt[a] - coords_gt[b]))
        pred_pairs.add((a, b))
        add_edge(a, b, d_exact, d_exact, True, False)

    seen_pairs = set(pred_pairs)
    for v in range(3, n_atoms):
        p_cols = (0, 1, 2) if widths_deg[v] == 0.0 else (0, 1)
        for p_col in p_cols:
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

    u_tri, v_tri = np.triu_indices(n_atoms, k=1)
    if seen_pairs:
        seen_mask = np.zeros(len(u_tri), dtype=bool)
        seen_flat = {u_s * n_atoms + v_s for u_s, v_s in seen_pairs}
        pair_flat = u_tri.astype(np.int64) * n_atoms + v_tri.astype(np.int64)
        for idx_p, pf in enumerate(pair_flat.tolist()):
            if pf in seen_flat:
                seen_mask[idx_p] = True
        u_rem = u_tri[~seen_mask]
        v_rem = v_tri[~seen_mask]
    else:
        u_rem = u_tri
        v_rem = v_tri

    d_rem = dist_mat[u_rem, v_rem]
    noe_mask = d_rem <= noe_cutoff_angstrom

    if np.any(noe_mask):
        u_noe = u_rem[noe_mask]
        v_noe = v_rem[noe_mask]
        d_noe = d_rem[noe_mask]
        lo_noe = np.maximum(np.minimum(1.0, 0.85 * d_noe), d_noe * (1.0 - noe_rel_halfwidth))
        hi_noe = np.maximum(lo_noe + 0.05, d_noe * (1.0 + noe_rel_halfwidth))
        edges_noe = np.stack([u_noe, v_noe], axis=1).astype(np.int32)
        bounds_noe = np.stack([lo_noe, hi_noe], axis=1).astype(np.float64)
    else:
        edges_noe = np.zeros((0, 2), dtype=np.int32)
        bounds_noe = np.zeros((0, 2), dtype=np.float64)

    u_non = u_rem[~noe_mask]
    v_non = v_rem[~noe_mask]
    d_non = d_rem[~noe_mask]
    if all_pairs_vdw:
        vdw_sel = np.ones(len(u_non), dtype=bool)
    else:
        vdw_sel = ((v_non - u_non) <= 12) | ((u_non % atoms_per_res == 1) & (v_non % atoms_per_res == 1))

    if np.any(vdw_sel):
        u_vdw = u_non[vdw_sel]
        v_vdw = v_non[vdw_sel]
        d_vdw = d_non[vdw_sel]
        lo_vdw = np.minimum(2.2, 0.85 * d_vdw)
        hi_vdw = np.full_like(lo_vdw, math.inf)
        edges_vdw = np.stack([u_vdw, v_vdw], axis=1).astype(np.int32)
        bounds_vdw = np.stack([lo_vdw, hi_vdw], axis=1).astype(np.float64)
    else:
        edges_vdw = np.zeros((0, 2), dtype=np.int32)
        bounds_vdw = np.zeros((0, 2), dtype=np.float64)

    base_edges = np.asarray(edges_list, dtype=np.int32)
    base_bounds = np.asarray(bounds_list, dtype=np.float64)
    unsorted_edges = np.concatenate([base_edges, edges_noe, edges_vdw], axis=0)
    unsorted_bounds = np.concatenate([base_bounds, bounds_noe, bounds_vdw], axis=0)

    # Partition & sort edges and tighten (p3, v) bounds identically to load_mdgp_instance
    p1_sets: list[set[int]] = [set(), {0}, {0, 1}] + [
        {int(predecessors[i, 0]), int(predecessors[i, 1]), int(predecessors[i, 2])}
        for i in range(3, n_atoms)
    ]
    group_pred, group_nonpred, group_vdw = [], [], []
    for k in range(len(unsorted_edges)):
        u_k, v_k = int(unsorted_edges[k, 0]), int(unsorted_edges[k, 1])
        lo_k, hi_k = float(unsorted_bounds[k, 0]), float(unsorted_bounds[k, 1])
        if (v_k in p1_sets[u_k]) or (u_k in p1_sets[v_k]):
            group_pred.append((v_k, u_k, k, u_k, v_k, lo_k, hi_k))
        elif math.isfinite(hi_k):
            group_nonpred.append((v_k, u_k, k, u_k, v_k, lo_k, hi_k))
        else:
            group_vdw.append((v_k, u_k, k, u_k, v_k, lo_k, math.inf))
    ordered_rows = sorted(group_pred) + sorted(group_nonpred) + sorted(group_vdw)

    edges = np.array([(r[3], r[4]) for r in ordered_rows], dtype=np.int32)
    raw_bounds = np.array([(r[5], r[6]) for r in ordered_rows], dtype=np.float64)
    bounds = _tighten_third_predecessor_bounds(
        inst_name, edges, predecessors, raw_bounds, DEFAULT_TOL_EXACT
    )
    is_pred = np.array(
        [(int(v) in p1_sets[int(u)]) or (int(u) in p1_sets[int(v)]) for u, v in edges],
        dtype=bool,
    )
    is_vdw = ~np.isfinite(bounds[:, 1])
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

    backward_adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for k, (_u, v) in enumerate(edges):
        backward_adj[int(v)].append(k)
    backward_adj_edges = [np.array(lst, dtype=np.int32) for lst in backward_adj]

    ref_preds = {int(x) for x in predecessors[3:].reshape(-1)}
    is_leaf = np.array([i not in ref_preds for i in range(n_atoms)], dtype=bool)

    inst = MDGPInstance(
        name=inst_name,
        n_atoms=n_atoms,
        n_edges=len(edges),
        edges=edges,
        bounds=bounds,
        raw_bounds=raw_bounds,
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


def save_mdgp_instance(inst: MDGPInstance, dataset_root: str | Path) -> Path:
    """Write an :class:`MDGPInstance` to ``<dataset_root>/<name>/{I,T}_<name>.dat`` format.

    Produces standard 1-indexed ``MDGP.jl`` files loadable via :func:`load_mdgp_instance`
    or ``python -m cunls_mdgp.evaluate --dataset-root <dataset_root>``.
    """
    out_dir = Path(dataset_root) / inst.name
    out_dir.mkdir(parents=True, exist_ok=True)

    t_lines: list[str] = []
    for i in range(inst.n_atoms):
        if i == 0:
            t_lines.append("1 0 0 0 0 0.000000 0.000000")
        elif i == 1:
            t_lines.append("2 1 0 0 0 0.000000 0.000000")
        elif i == 2:
            t_lines.append("3 2 1 0 0 0.000000 0.000000")
        else:
            p1, p2, p3 = (int(inst.predecessors[i, 0]) + 1, int(inst.predecessors[i, 1]) + 1, int(inst.predecessors[i, 2]) + 1)
            sgn = int(inst.signs[i])
            ctr = float(inst.torsion_centers_deg[i])
            wid = float(inst.torsion_widths_deg[i])
            t_lines.append(f"{i + 1} {p1} {p2} {p3} {sgn} {ctr:.6f} {wid:.6f}")
    (out_dir / f"T_{inst.name}.dat").write_text("\n".join(t_lines) + "\n", encoding="utf-8")

    i_lines: list[str] = []
    for k in range(inst.n_edges):
        u, v = int(inst.edges[k, 0]), int(inst.edges[k, 1])
        lo, hi = float(inst.raw_bounds[k, 0]), float(inst.raw_bounds[k, 1])
        hi_out = 999.0 if math.isinf(hi) else hi
        res_u, res_v = int(inst.residue_ids[u]), int(inst.residue_ids[v])
        an_u, an_v = inst.atom_names[u], inst.atom_names[v]
        rn_u, rn_v = inst.residue_names[u], inst.residue_names[v]
        i_lines.append(
            f"{v + 1} {u + 1} {res_v} {res_u} {lo:.8f} {hi_out:.8f} {an_v} {an_u} {rn_v} {rn_u}"
        )
    (out_dir / f"I_{inst.name}.dat").write_text("\n".join(i_lines) + "\n", encoding="utf-8")
    return out_dir
