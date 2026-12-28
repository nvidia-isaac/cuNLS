# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public-restraint molecular distance geometry agentic harness built on ``pycunls`` and Warp.

No reference PDB coordinates, benchmark pass flags, or external Julia daemons are accessed during
initialization, continuation, torsion refinement, or candidate inspection. The native ``MDGP.jl``
distance/stereochemical evaluator is invoked strictly when the agent explicitly calls
``submit_conformation``; episodes that exhaust their budget without submitting score as failures.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from cunls_mdgp.gpu_solver import (
    sample_constructive_conformations,
    sample_random_coil_conformations,
    solve_cartesian_batch,
    solve_torsion_batch,
)
from cunls_mdgp.kinematics import (
    MDGPInstance,
    apply_deduced_rigid_signs,
    evaluate_conformation,
    summarize_restraint_violations,
)

HARNESS_NAME = "cunls-mdgp"

SYSTEM_PROMPT = (
    "Reconstruct a stereochemically valid 3D protein conformation satisfying the public distance "
    "and dihedral restraints using the cuNLS GPU tools. "
    "Inspect the restraint graph, sample initial conformations, relax in 3D Cartesian space or on "
    "the exact NeRF internal-torsion manifold, inspect candidate diagnostics, and explicitly call "
    "submit_conformation on a saved candidate ID. "
    "Choose ensemble sizes, sequence-separation continuation schedules, restraint weights, and "
    "refinement stages yourself based on chain length and residual evidence. "
    "Cartesian relaxation moves atoms in R^3 and does not by itself enforce exact covalent bond "
    "lengths, bond angles, or torsion intervals; use solve_torsion_stage to project and refine "
    "candidates on the stereochemically valid NeRF manifold. "
    "A small Cartesian objective alone is not stereochemical recovery: check MDE, LDE, "
    "stereochemical_valid, sequence-separation residual strain, and ambiguous planar/achiral sign "
    "couplings with inspect_candidate or compare_candidates before submitting. "
    "Prose never submits a solution: you must call submit_conformation(candidate_id) before your "
    "turn budget ends."
)


def _ensure_finite_json(value: Any) -> None:
    """Reject NaN/Infinity anywhere in decoded tool arguments."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Tool arguments must contain only finite JSON numbers.")
    elif isinstance(value, list):
        for item in value:
            _ensure_finite_json(item)
    elif isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("Tool argument object keys must be strings.")  # noqa: TRY004
            _ensure_finite_json(v)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{token}' is not allowed in tool arguments.")


def normalize_arguments(name: str, arguments: Any) -> dict[str, Any]:
    """Decode nested JSON containers without inferring missing numbers or executing code."""

    def unwrap(value: Any) -> Any:
        for _ in range(3):
            if not isinstance(value, str):
                break
            try:
                value = json.loads(value, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "Use complete JSON objects/arrays with all values written out; "
                    "truncated or malformed JSON is invalid."
                ) from exc
        return value

    result = unwrap(copy.deepcopy(arguments) if arguments is not None else {})
    if not isinstance(result, dict):
        raise ValueError("Tool arguments must decode to a JSON object.")  # noqa: TRY004

    list_fields = {
        "solve_torsion_stage": ["flip_atoms"],
        "compare_candidates": ["candidate_ids"],
    }.get(name, [])
    for field in list_fields:
        if field in result and result[field] is not None:
            if isinstance(result[field], str) and result[field].strip().lower() in ("none", "null", ""):
                result[field] = None
            else:
                result[field] = unwrap(result[field])

    _ensure_finite_json(result)
    return result


def tools() -> list[dict[str, Any]]:
    """Return OpenAI function-calling tool schemas for the cuNLS-MDGP scientific harness."""

    def schema(
        name: str, description: str, properties: dict[str, Any], required: list[str]
    ) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    return [
        schema(
            "inspect_restraint_graph",
            (
                "Read public molecular graph metadata: atom/residue counts, restraint counts by "
                "sequence separation, covalent/VdW breakdown, variable torsion count, and rigid "
                "pocket sign parity statistics."
            ),
            {},
            [],
        ),
        schema(
            "sample_conformations",
            (
                "Sample an initial ensemble of 3D conformations on GPU ('constructive', "
                "'random_coil', or 'mixed'). Saves an ensemble_id and promotes the lowest-strain "
                "member as a candidate_id."
            ),
            {
                "mode": {
                    "type": "string",
                    "enum": ["constructive", "random_coil", "mixed"],
                    "default": "mixed",
                },
                "count": {
                    "type": "integer",
                    "minimum": 4,
                    "maximum": 128,
                    "default": 64,
                },
                "temperature": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 0.5,
                    "default": 0.03,
                },
                "seed": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1000000,
                    "default": 11,
                },
            },
            [],
        ),
        schema(
            "solve_cartesian_stage",
            (
                "Run one batched sparse 3D Cartesian cuNLS Levenberg-Marquardt stage "
                "(BlockSparseCholesky) on a saved ensemble_id or candidate_id. Pass an integer "
                "max_seq_sep to restrict non-predecessor restraints to |res_u - res_v| <= max_seq_sep "
                "during early homotopy stages, or null to include all long-range restraints."
            ),
            {
                "source_id": {"type": "string"},
                "max_seq_sep": {"type": ["integer", "null"], "minimum": 1},
                "pred_weight": {"type": "number", "minimum": 0.5, "maximum": 50.0, "default": 6.0},
                "vdw_weight": {"type": "number", "minimum": 0.0, "maximum": 10.0, "default": 1.0},
                "dihedral_weight": {"type": "number", "minimum": 0.0, "maximum": 20.0, "default": 1.5},
                "loss": {"type": "string", "enum": ["l2", "huber", "cauchy"], "default": "l2"},
                "max_iterations": {"type": "integer", "minimum": 10, "maximum": 500, "default": 220},
            },
            ["source_id"],
        ),
        schema(
            "solve_torsion_stage",
            (
                "Project the top_k lowest-strain conformations from source_id onto the exact "
                "stereochemical NeRF manifold (optional discrete sign flips on unassigned atoms "
                "via flip_atoms) and run box-bounded internal-coordinate cuNLS "
                "(AugmentedLagrangianMinimizer + exact lever-arm Jacobians)."
            ),
            {
                "source_id": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 12, "default": 6},
                "flip_atoms": {
                    "type": "array",
                    "maxItems": 16,
                    "items": {"type": "integer", "minimum": 3},
                },
                "loss": {"type": "string", "enum": ["l2", "huber", "cauchy"], "default": "l2"},
                "max_inner_iterations": {
                    "type": "integer",
                    "minimum": 10,
                    "maximum": 200,
                    "default": 55,
                },
                "window_sweeps": {"type": "integer", "minimum": 1, "maximum": 4, "default": 2},
            },
            ["source_id"],
        ),
        schema(
            "inspect_candidate",
            (
                "Inspect public distance and stereochemical diagnostics of a saved candidate_id, "
                "including sequence-separation strain, worst violated edges, and coupled "
                "ambiguous sign atoms."
            ),
            {"candidate_id": {"type": "string"}},
            ["candidate_id"],
        ),
        schema(
            "compare_candidates",
            "Compare saved candidate conformations in the ledger without forcing selection.",
            {
                "candidate_ids": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 24,
                    "items": {"type": "string"},
                }
            },
            [],
        ),
        schema(
            "submit_conformation",
            (
                "Explicitly submit a saved candidate_id to the native float64 MDGP evaluator. "
                "Returns exact distance/stereochemical audit and closes the episode upon strict "
                "convergence or budget exhaustion."
            ),
            {"candidate_id": {"type": "string"}},
            ["candidate_id"],
        ),
    ]


def _json_safe(obj: Any) -> Any:
    """Recursively convert non-finite floats (``NaN``, ``+-Inf``) to ``None`` for strict JSON."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _round_or_none(val: Any, ndigits: int) -> float | None:
    fval = float(val)
    return round(fval, ndigits) if math.isfinite(fval) else None


def _public_candidate_metrics(ev: dict[str, Any]) -> dict[str, Any]:
    """Filter candidate evaluation to strictly physical/geometric observables (no pass booleans)."""
    return {
        "mde": _round_or_none(ev["mde"], 9),
        "lde": _round_or_none(ev["lde"], 9),
        "rms_relative_strain": _round_or_none(ev["rms_relative_strain"], 9),
        "violated_edges": int(ev["violated_edges"]),
        "stereochemical_valid": bool(ev["stereochemical_valid"]),
        "chirality_flips": int(ev["chirality_flips"]),
        "max_bond_error_angstrom": _round_or_none(ev["max_bond_error_angstrom"], 7),
        "max_torsion_excess_deg": _round_or_none(ev["max_torsion_excess_deg"], 5),
        "rigid_chart_lde_floor": _round_or_none(ev["rigid_chart_lde_floor"], 9),
    }


class MDGPHarness:
    """Stateful episode harness managing the GPU ensemble/candidate ledger and explicit submissions."""

    def __init__(
        self,
        instance: MDGPInstance,
        *,
        device: str = "cuda:0",
        max_submissions: int = 5,
        audit_path: Path | None = None,
    ) -> None:
        self.public_instance = instance
        self.solve_instance, self.n_deduced_signs = apply_deduced_rigid_signs(instance)
        self.device = device
        self.max_submissions = int(max_submissions)
        self.audit_path = audit_path

        self.ensembles: dict[str, dict[str, Any]] = {}
        self.candidates: dict[str, dict[str, Any]] = {}
        self.submissions: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.done: bool = False

    def _resolve_coords(self, source_id: str) -> np.ndarray:
        if source_id in self.ensembles:
            return self.ensembles[source_id]["coords"]
        if source_id in self.candidates:
            return self.candidates[source_id]["coords"][None, :, :]
        known = sorted(list(self.ensembles.keys())[-4:] + list(self.candidates.keys())[-6:])
        raise KeyError(
            f"Unknown source_id '{source_id}'. Known recent IDs: {known}. "
            "Call sample_conformations first or pass a valid ens-*/cand-* ID."
        )

    def _register_ensemble_and_best_candidate(
        self,
        coords_batch: np.ndarray,
        stage_label: str,
        solver_meta: dict[str, Any],
    ) -> dict[str, Any]:
        B = coords_batch.shape[0]
        evals = [evaluate_conformation(coords_batch[b], self.public_instance) for b in range(B)]
        # Rank strictly by physical feasibility (stereochemical validity + RMS relative strain)
        order = sorted(
            range(B),
            key=lambda i: (
                ev_score := evals[i],
                round(ev_score["rms_relative_strain"], 12),
                round(ev_score["lde"], 12),
                round(ev_score["mde"], 12),
            )[1:],
        )
        ordered_coords = coords_batch[order]
        ordered_evals = [evals[i] for i in order]

        ens_id = f"ens-{len(self.ensembles) + 1}"
        self.ensembles[ens_id] = {
            "ensemble_id": ens_id,
            "size": B,
            "stage": stage_label,
            "coords": ordered_coords,
            "evals": ordered_evals,
        }

        # Also save best overall and best stereochemically valid member (if distinct)
        best_cand_id = self._save_candidate(ordered_coords[0], ordered_evals[0], ens_id, stage_label)
        stereo_cand_id = None
        if not ordered_evals[0]["stereochemical_valid"]:
            for idx in range(1, B):
                if ordered_evals[idx]["stereochemical_valid"]:
                    stereo_cand_id = self._save_candidate(
                        ordered_coords[idx], ordered_evals[idx], ens_id, f"{stage_label}:stereo"
                    )
                    break

        mdes = [e["mde"] for e in ordered_evals]
        ldes = [e["lde"] for e in ordered_evals]
        out: dict[str, Any] = {
            "ensemble_id": ens_id,
            "ensemble_size": B,
            "best_candidate_id": best_cand_id,
            "best_candidate": _public_candidate_metrics(ordered_evals[0]),
            "ensemble_median_mde": _round_or_none(np.median(mdes), 8),
            "ensemble_median_lde": _round_or_none(np.median(ldes), 8),
            "stereochemical_valid_count": int(sum(1 for e in ordered_evals if e["stereochemical_valid"])),
            "solver": solver_meta,
        }
        if stereo_cand_id is not None:
            out["best_stereochemical_candidate_id"] = stereo_cand_id
        return out

    def _save_candidate(
        self, coords: np.ndarray, ev: dict[str, Any], parent_id: str, stage_label: str
    ) -> str:
        cand_id = f"cand-{len(self.candidates) + 1}"
        self.candidates[cand_id] = {
            "candidate_id": cand_id,
            "parent_id": parent_id,
            "stage": stage_label,
            "coords": coords.copy(),
            "eval": ev,
        }
        return cand_id

    def execute(self, name: str, raw_arguments: Any) -> dict[str, Any]:
        """Dispatch one tool call with strict validation and audit logging."""
        try:
            args = normalize_arguments(name, raw_arguments)
            result = self._dispatch(name, args)
        except Exception as exc:  # noqa: BLE001
            err_payload = {"error": str(exc), "tool": name}
            self.history.append({"tool": name, "arguments": raw_arguments, "error": str(exc)})
            return err_payload

        self.history.append({"tool": name, "arguments": args, "result_summary": _compact_log(result)})
        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        _json_safe({"tool": name, "arguments": args, "result": result}),
                        allow_nan=False,
                    )
                    + "\n"
                )
        return result

    def _dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        inst = self.public_instance
        if name == "inspect_restraint_graph":
            seq = inst.edge_seq_sep
            n_res = len(np.unique(inst.residue_ids))
            return {
                "instance": inst.name,
                "n_atoms": int(inst.n_atoms),
                "n_residues": n_res,
                "n_edges": int(inst.n_edges),
                "edge_breakdown": {
                    "predecessor_covalent": int(np.sum(inst.is_predecessor_edge)),
                    "bounded_noe_restraints": int(
                        np.sum((~inst.is_predecessor_edge) & (~inst.is_vdw_edge))
                    ),
                    "vdw_lower_bounds": int(np.sum(inst.is_vdw_edge)),
                    "local_seq_0_1": int(np.sum(seq <= 1)),
                    "medium_seq_2_5": int(np.sum((seq >= 2) & (seq <= 5))),
                    "long_range_seq_gt_5": int(np.sum(seq > 5)),
                    "max_seq_sep": int(np.max(seq, initial=0)),
                },
                "kinematics": {
                    "n_variable_torsions": len(inst.variable_atoms),
                    "n_assigned_chiral_signs": int(np.sum(inst.signs[3:] != 0)),
                    "n_unassigned_signs": len(inst.free_sign_atoms),
                    "n_rigid_pocket_parity_rules": len(inst.rigid_pocket_rules),
                    "n_uniquely_deduced_rigid_signs": int(self.n_deduced_signs),
                },
            }

        if name == "sample_conformations":
            mode = str(args.get("mode", "mixed"))
            count = int(args.get("count", 64))
            temp = float(args.get("temperature", 0.03))
            seed = int(args.get("seed", 11))
            if not (4 <= count <= 128):
                raise ValueError("count must be an integer in [4, 128].")
            if not (0.0 <= temp <= 0.5):
                raise ValueError("temperature must be in [0.0, 0.5].")

            if mode == "constructive":
                n_cold = count // 2
                n_warm = count - n_cold
                c0, _, dt0 = sample_constructive_conformations(
                    self.solve_instance, num_starts=max(n_cold, 1), temperature=0.0, seed=seed, device=self.device
                )
                if n_warm > 0:
                    c1, _, dt1 = sample_constructive_conformations(
                        self.solve_instance, num_starts=n_warm, temperature=max(temp, 0.01), seed=seed + 18, device=self.device
                    )
                    coords = np.concatenate([c0[:n_cold], c1], axis=0)
                    dt_ms = dt0 + dt1
                else:
                    coords, dt_ms = c0, dt0
            elif mode == "random_coil":
                coords = sample_random_coil_conformations(self.solve_instance, num_starts=count, seed=seed)
                dt_ms = 1.0
            elif mode == "mixed":
                n_cons = max(2, (3 * count) // 4)
                n_coil = count - n_cons
                n_cold = n_cons // 2
                n_warm = n_cons - n_cold
                c0, _, dt0 = sample_constructive_conformations(
                    self.solve_instance, num_starts=n_cold, temperature=0.0, seed=seed, device=self.device
                )
                c1, _, dt1 = sample_constructive_conformations(
                    self.solve_instance, num_starts=n_warm, temperature=max(temp, 0.02), seed=seed + 18, device=self.device
                )
                parts = [c0, c1]
                if n_coil > 0:
                    parts.append(sample_random_coil_conformations(self.solve_instance, num_starts=n_coil, seed=seed + 97))
                coords = np.concatenate(parts, axis=0)
                dt_ms = dt0 + dt1
            else:
                raise ValueError(f"Unsupported mode '{mode}' (expected 'constructive', 'random_coil', or 'mixed').")

            return self._register_ensemble_and_best_candidate(
                coords,
                stage_label=f"sample:{mode}",
                solver_meta={"mode": mode, "elapsed_ms": round(dt_ms, 2)},
            )

        if name == "solve_cartesian_stage":
            source_id = str(args["source_id"])
            coords_in = self._resolve_coords(source_id)
            max_seq_sep = args.get("max_seq_sep")
            if isinstance(max_seq_sep, str) and max_seq_sep.strip().lower() in (
                "none",
                "null",
                "all",
                "",
            ):
                max_seq_sep = None
            elif max_seq_sep is not None:
                max_seq_sep = int(max_seq_sep)
                if max_seq_sep < 1:
                    raise ValueError("max_seq_sep must be >= 1, or null for all restraints.")
            pred_w = float(args.get("pred_weight", 6.0))
            vdw_w = float(args.get("vdw_weight", 1.0))
            dih_w = float(args.get("dihedral_weight", 1.5))
            loss = str(args.get("loss", "l2"))
            max_iters = int(args.get("max_iterations", 220))
            if not (10 <= max_iters <= 500):
                raise ValueError("max_iterations must be in [10, 500].")

            res = solve_cartesian_batch(
                self.solve_instance,
                coords_in,
                max_seq_sep=max_seq_sep,
                pred_weight=pred_w,
                vdw_weight=vdw_w,
                dihedral_weight=dih_w,
                loss=loss,
                max_iterations=max_iters,
                device=self.device,
            )
            out_batch = res.coords[None, :, :] if res.coords.ndim == 2 else res.coords
            sep_tag = "all" if max_seq_sep is None else f"sep{max_seq_sep}"
            return self._register_ensemble_and_best_candidate(
                out_batch,
                stage_label=f"cartesian:{sep_tag}",
                solver_meta={
                    "provider": "pycunls.LevenbergMarquardtMinimizer(BlockSparseCholesky)",
                    "active_edges": res.active_edges,
                    "initial_cost": round(res.initial_cost, 6),
                    "final_cost": round(res.final_cost, 6),
                    "iterations": res.iterations,
                    "termination_reason": res.termination_reason,
                    "elapsed_ms": round(res.elapsed_ms, 2),
                },
            )

        if name == "solve_torsion_stage":
            source_id = str(args["source_id"])
            coords_in = self._resolve_coords(source_id)
            top_k = min(int(args.get("top_k", 6)), coords_in.shape[0])
            if not (1 <= top_k <= 12):
                raise ValueError("top_k must be in [1, 12].")
            flip_atoms = args.get("flip_atoms")
            if isinstance(flip_atoms, str):
                stripped_flips = flip_atoms.strip()
                if stripped_flips.lower() in ("none", "null", "[]", ""):
                    flip_atoms = None
                else:
                    flip_atoms = json.loads(stripped_flips)
            flips_per_conf = None
            if flip_atoms:
                clean_flips = [int(a) for a in flip_atoms]
                flips_per_conf = [clean_flips for _ in range(top_k)]

            loss = str(args.get("loss", "l2"))
            max_inner = int(args.get("max_inner_iterations", 55))
            sweeps = int(args.get("window_sweeps", 2))
            if not (10 <= max_inner <= 200) or not (1 <= sweeps <= 4):
                raise ValueError("Expected max_inner_iterations in [10, 200] and window_sweeps in [1, 4].")

            res = solve_torsion_batch(
                self.solve_instance,
                coords_in[:top_k],
                flip_atoms_per_conf=flips_per_conf,
                loss=loss,
                max_inner_iterations=max_inner,
                window_sweeps=sweeps,
                device=self.device,
            )
            out_batch = res.coords[None, :, :] if res.coords.ndim == 2 else res.coords
            flip_tag = f":flip{len(flip_atoms)}" if flip_atoms else ""
            return self._register_ensemble_and_best_candidate(
                out_batch,
                stage_label=f"torsion{flip_tag}",
                solver_meta={
                    "provider": "pycunls.AugmentedLagrangianMinimizer(BlockSparseCholesky)",
                    "top_k": top_k,
                    "initial_cost": round(res.initial_cost, 6),
                    "final_cost": round(res.final_cost, 6),
                    "iterations": res.iterations,
                    "termination_reason": res.termination_reason,
                    "elapsed_ms": round(res.elapsed_ms, 2),
                },
            )

        if name == "inspect_candidate":
            cid = str(args["candidate_id"])
            if cid not in self.candidates:
                raise KeyError(f"Unknown candidate_id '{cid}'. Available: {sorted(self.candidates.keys())[-8:]}")
            rec = self.candidates[cid]
            diag = summarize_restraint_violations(rec["coords"], inst, top_k=6)
            return {
                "candidate_id": cid,
                "parent_id": rec["parent_id"],
                "stage": rec["stage"],
                "metrics": _public_candidate_metrics(rec["eval"]),
                **diag,
            }

        if name == "compare_candidates":
            req_ids = args.get("candidate_ids")
            if req_ids:
                cids = [str(x) for x in req_ids if str(x) in self.candidates]
            else:
                cids = list(self.candidates.keys())[-12:]
            rows = []
            for cid in cids:
                rec = self.candidates[cid]
                rows.append(
                    {
                        "candidate_id": cid,
                        "stage": rec["stage"],
                        **_public_candidate_metrics(rec["eval"]),
                    }
                )
            return {"candidates": rows, "total_saved_candidates": len(self.candidates)}

        if name == "submit_conformation":
            if self.done:
                return {
                    "rejected": True,
                    "done": True,
                    "remaining_submissions": max(0, self.max_submissions - len(self.submissions)),
                    "error": "Episode is already closed; earlier final submission is preserved.",
                }
            if len(self.submissions) >= self.max_submissions:
                self.done = True
                return {
                    "rejected": True,
                    "done": True,
                    "remaining_submissions": 0,
                    "error": f"Submission budget ({self.max_submissions}) exhausted.",
                }
            cid = str(args["candidate_id"])
            if cid not in self.candidates:
                raise KeyError(f"Unknown candidate_id '{cid}'. Available: {sorted(self.candidates.keys())[-8:]}")
            rec = self.candidates[cid]
            ev = evaluate_conformation(rec["coords"], inst)
            sub_record = {
                "submission_index": len(self.submissions) + 1,
                "candidate_id": cid,
                "stage": rec["stage"],
                "mde": float(ev["mde"]),
                "lde": float(ev["lde"]),
                "official_pass": bool(ev["official_pass"]),
                "joint_distance_pass": bool(ev["joint_distance_pass"]),
                "stereochemical_valid": bool(ev["stereochemical_valid"]),
                "strict_pass": bool(ev["strict_pass"]),
                "chirality_flips": int(ev["chirality_flips"]),
                "max_bond_error_angstrom": float(ev["max_bond_error_angstrom"]),
                "max_torsion_excess_deg": float(ev["max_torsion_excess_deg"]),
            }
            self.submissions.append(sub_record)
            if ev["strict_pass"] or len(self.submissions) >= self.max_submissions:
                self.done = True
            return {
                "submission_index": sub_record["submission_index"],
                "candidate_id": sub_record["candidate_id"],
                "stage": sub_record["stage"],
                "mde": _round_or_none(sub_record["mde"], 9),
                "lde": _round_or_none(sub_record["lde"], 9),
                "stereochemical_valid": sub_record["stereochemical_valid"],
                "chirality_flips": sub_record["chirality_flips"],
                "max_bond_error_angstrom": _round_or_none(sub_record["max_bond_error_angstrom"], 7),
                "max_torsion_excess_deg": _round_or_none(sub_record["max_torsion_excess_deg"], 5),
                "remaining_submissions": self.max_submissions - len(self.submissions),
                "done": self.done,
            }

        raise ValueError(f"Unknown tool '{name}'.")

    def episode_outcome(self) -> dict[str, Any]:
        """Return final episode evaluation strictly from explicit ``submit_conformation`` calls."""
        if not self.submissions:
            return {
                "submitted": False,
                "submission_count": 0,
                "official_pass": False,
                "joint_distance_pass": False,
                "stereochemical_valid": False,
                "strict_pass": False,
                "mde": math.inf,
                "lde": math.inf,
                "selected_candidate_id": None,
            }
        # Evaluate the final explicit submission (or first strict_pass that closed the episode)
        final_sub = self.submissions[-1]
        return {
            "submitted": True,
            "submission_count": len(self.submissions),
            "official_pass": bool(final_sub["official_pass"]),
            "joint_distance_pass": bool(final_sub["joint_distance_pass"]),
            "stereochemical_valid": bool(final_sub["stereochemical_valid"]),
            "strict_pass": bool(final_sub["strict_pass"]),
            "mde": float(final_sub["mde"]),
            "lde": float(final_sub["lde"]),
            "selected_candidate_id": final_sub["candidate_id"],
            "selected_stage": final_sub["stage"],
        }


def _compact_log(payload: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k in ("ensemble_id", "best_candidate_id", "candidate_id", "official_pass", "strict_pass", "done"):
        if k in payload:
            out[k] = payload[k]
    if "best_candidate" in payload and isinstance(payload["best_candidate"], dict):
        out["mde"] = payload["best_candidate"].get("mde")
        out["lde"] = payload["best_candidate"].get("lde")
    return out
