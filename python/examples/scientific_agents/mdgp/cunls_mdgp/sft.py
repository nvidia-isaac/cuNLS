# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-leakage synthetic SFT data generation and streaming FP8-expert LoRA fine-tuning.

Provides two reproducible CLI subcommands for adapting ``nvidia/Nemotron-Labs-Cascade-3-30B-A3B``
on NVIDIA GPUs without touching any evaluation benchmark protein:

1. ``python -m cunls_mdgp.sft collect`` — Generates procedurally synthesized polypeptide MDGP
   instances (:func:`cunls_mdgp.synthetic.make_synthetic_mdgp_instance` across 48-1,350 atoms,
   zero PDB overlap with ``MDGP.jl``, all-pairs VdW, or RCSB NMR benchmarks), executes
   tool-calling rollouts through :class:`MDGPHarness` (combining teacher ``<think>``
   rollouts with GPU-verified adaptive continuation and DAGGER recovery episodes), enforces
   zero-redundancy trajectory pruning, and writes ``strict_pass=True`` episodes split by seed
   into ``train.jsonl`` and ``val.jsonl``.

2. ``python -m cunls_mdgp.sft train`` — Streams ``nvidia/Nemotron-Labs-Cascade-3-30B-A3B``
   directly onto the user's visible CUDA device(s) (converting all 128 routed MoE experts into
   1-byte ``float8_e4m3fn`` buffers — ~31.5 GiB total weight footprint — while training
   ``bfloat16`` PEFT LoRA adapters across all 6 Attention layers and 23 MoE ``shared_experts``
   layers with prefix-verified ``<think> + <tool_call>`` action masking), saving a standard PEFT
   adapter ready for ``vllm serve ... --enable-lora --lora-modules``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cunls_mdgp.kinematics import OFFICIAL_TOL_LDE, STRICT_TOL_MDE

if TYPE_CHECKING:
    from cunls_mdgp.harness import MDGPHarness
    from cunls_mdgp.kinematics import MDGPInstance

# All 30 official MDGP.jl PDB identifiers — explicitly forbidden in SFT train/val splits.
MDGP_BENCHMARK_PDB_IDS = frozenset(
    {
        "1E0Q", "1HO7", "1LFC", "1MMC", "6HKA", "1SPF", "1C56", "2LKS", "7EAU", "6QBK",
        "2KNX", "7PQW", "2EGE", "2YRT", "2KW9", "1KCY", "2N2N", "2N9D", "2EBT", "1J0F",
        "8VRC", "2VB5", "2J4M", "1OM2", "1A66", "1BC9", "1JCU", "1AP8", "1EZA", "1AH2",
    }
)

# All held-out out-of-distribution PDB identifiers (16 All-Pairs VdW + 8 Large RCSB NMR + HC9 stress
# + additional wdarocha/RCSB benchmark depositions, both bare and _HC1/_HC9 suffixed) — forbidden.
_OOD_BASE_PDB_IDS = frozenset(
    {
        # Blind #1: 16 All-Pairs VdW PDBs (arXiv:2508.09143 / wdarocha/benchmarks)
        "1N9U", "2M6C", "2RLG", "2JMY", "2M4K", "1KUW", "1KZS", "2O3P",
        "1UAO", "1DNG", "1ID6", "1O53", "2JPK", "1CKZ", "2JOF", "1TOS",
        # Blind #2: 8 Large RCSB NMR PDBs (ddgpHCorder1)
        "1F40", "1JWE", "1E8L", "1CFE", "1SGO", "1RCH", "1OCA", "2M8P",
        # Section 6.2 ddgpHCorder9 stress instances + additional wdarocha/RCSB depositions
        "1P7E", "1D3Z", "1GHH", "1X0O",
        "1FW5", "1L2Y", "1W4E", "1DEC", "1AGG", "1ACW", "1PNH", "1Q2K",
        "1AML", "1A11", "1BA4", "1DX0", "1FVL", "1B4G",
        "2K42", "2K5V", "2L2P", "2L6B", "2LOJ", "2M2J",
    }
)
OOD_BENCHMARK_PDB_IDS = frozenset(
    _OOD_BASE_PDB_IDS
    | {f"{pdb}_HC1" for pdb in _OOD_BASE_PDB_IDS}
    | {f"{pdb}_HC9" for pdb in _OOD_BASE_PDB_IDS}
)

ALL_FORBIDDEN_EVAL_PDB_IDS = MDGP_BENCHMARK_PDB_IDS | OOD_BENCHMARK_PDB_IDS


def _is_forbidden_benchmark_id(instance_name: str) -> bool:
    """Return ``True`` if ``instance_name`` matches any benchmark PDB ID (exact or ``<PDB>_*``)."""
    norm = str(instance_name or "").strip().upper()
    if not norm:
        return False
    if norm in ALL_FORBIDDEN_EVAL_PDB_IDS:
        return True
    if not norm.startswith("SYNTH_"):
        base = norm.split("_", 1)[0]
        if base in ALL_FORBIDDEN_EVAL_PDB_IDS:
            return True
    return False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_tool_turn(
    messages: list[dict[str, Any]],
    harness: MDGPHarness,
    name: str,
    arguments: dict[str, Any],
    rationale: str = "",
    reasoning: str = "",
) -> dict[str, Any]:
    """Append one assistant tool-call message and its real GPU tool response to ``messages``."""
    call_id = f"call_{uuid.uuid4().hex[:16]}"
    arg_json = json.dumps(arguments, separators=(", ", ": "), allow_nan=False)
    entry: dict[str, Any] = {
        "role": "assistant",
        "content": rationale,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arg_json},
            }
        ],
    }
    if reasoning:
        entry["reasoning_content"] = reasoning
    messages.append(entry)
    res = harness.execute(name, arguments)
    messages.append(
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": json.dumps(res, allow_nan=False),
        }
    )
    return res


def _best_unsubmitted_official_candidate(harness: Any) -> tuple[str, float, float] | None:
    """Return ``(cid, mde, lde)`` of the best valid ``MDE <= 9e-4`` candidate in the ledger, if any."""
    best: tuple[str, float, float] | None = None
    for cid, cdata in harness.candidates.items():
        ev = cdata.get("eval") or {}
        if not ev.get("stereochemical_valid", False):
            continue
        mde = float(ev.get("mde", 99.0))
        lde = float(ev.get("lde", 99.0))
        if mde <= 9.0e-4 and (best is None or (lde, mde) < (best[2], best[1])):
            best = (cid, mde, lde)
    return best


def run_synthetic_expert_episode(
    instance: MDGPInstance,
    *,
    variant: int = 0,
    device: str = "cuda:0",
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """Execute a GPU-verified multi-strategy adaptive continuation episode on a synthetic polypeptide.

    Covers 6 distinct optimization archetypes with concise state-grounded ``reasoning_content``:
      0: Standard 5-stage ensemble homotopy + early Official-Pass banking + polish
      1: Huber-robust mixed-ensemble homotopy + cross-manifold NeRF->Cartesian->NeRF bounce
      2: Dense all-pairs VdW steric annealing (gentle initial vdw_weight -> full steric polish)
      3: Chiral sign-flip basin hopping + multi-candidate comparison
      4: DAGGER recovery from single-candidate ``cand-*`` ($B=1$) collapse back to full ``ens-*``
      5: DAGGER recovery from coarse `[1, 5, None]` / stalled torsion loop + immediate banking
    """
    from cunls_mdgp.harness import SYSTEM_PROMPT, MDGPHarness

    harness = MDGPHarness(instance, device=device)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Solve molecular distance geometry instance '{instance.name}'. "
                "Inspect the public restraint graph, construct and refine candidate conformations "
                "with cuNLS, verify stereochemical validity and residual distance strain, and "
                "explicitly call submit_conformation before finishing."
            ),
        },
    ]

    info = _make_tool_turn(
        messages,
        harness,
        "inspect_restraint_graph",
        {},
        reasoning=(
            f"Inspecting restraint graph for '{instance.name}' first to measure chain size, "
            "NOE vs VdW restraint density, maximum sequence separation, and chiral sign ambiguity."
        ),
    )
    n_atoms = int(info["n_atoms"])
    n_res = int(info["n_residues"])
    vdw_count = int(info["edge_breakdown"]["vdw_lower_bounds"])
    noe_count = int(info["edge_breakdown"]["bounded_noe_restraints"])
    max_sep = int(info["edge_breakdown"]["max_seq_sep"])
    amb_signs = int(info["kinematics"]["n_unassigned_signs"])
    dense_vdw = vdw_count > 4 * n_atoms

    archetype = variant % 7
    if dense_vdw and archetype in (0, 1):
        archetype = 2

    count = 64 if n_atoms < 600 else 96
    skip_supervision_before_msg_idx = 0

    # --- Adversarial Unsupervised DAGGER Prefixes (Archetypes 4, 5, 6) ---
    if archetype == 4 and n_atoms >= 220:
        # DAGGER Prefix E: Vanilla Cascade-3's #1 failure mode — passing single candidate cand-*
        # (B=1) to solve_cartesian_stage instead of ensemble ens-* (B=64..96)!
        p_samp = _make_tool_turn(
            messages,
            harness,
            "sample_conformations",
            {"mode": "constructive", "count": 64, "temperature": 0.03, "seed": 11},
            reasoning="Sampling initial ensemble.",
        )
        single_cid = p_samp["best_candidate_id"]
        p_c1 = _make_tool_turn(
            messages,
            harness,
            "solve_cartesian_stage",
            {
                "source_id": single_cid,
                "max_seq_sep": 6,
                "pred_weight": 4.0,
                "vdw_weight": 0.3,
                "dihedral_weight": 0.8,
                "loss": "l2",
                "max_iterations": 120,
            },
            reasoning="Running short-range Cartesian stage on best single candidate.",
        )
        p_c2 = _make_tool_turn(
            messages,
            harness,
            "solve_cartesian_stage",
            {
                "source_id": p_c1["best_candidate_id"],
                "max_seq_sep": None,
                "pred_weight": 10.0,
                "vdw_weight": 1.0,
                "dihedral_weight": 2.0,
                "loss": "l2",
                "max_iterations": 150,
            },
            reasoning="Activating all restraints on single candidate.",
        )
        p_t = _make_tool_turn(
            messages,
            harness,
            "solve_torsion_stage",
            {
                "source_id": p_c2["best_candidate_id"],
                "top_k": 1,
                "loss": "l2",
                "max_inner_iterations": 35,
                "window_sweeps": 1,
            },
            reasoning="Projecting single candidate onto NeRF manifold.",
        )
        p_cid = p_t["best_candidate_id"]
        p_insp = _make_tool_turn(
            messages,
            harness,
            "inspect_candidate",
            {"candidate_id": p_cid},
            reasoning=f"Inspecting {p_cid} metrics.",
        )
        # Never supervise the suboptimal B=1 prefix even if an easy synthetic chain converged!
        skip_supervision_before_msg_idx = len(messages)
        if float(p_insp["metrics"]["lde"]) <= 0.008:
            _make_tool_turn(
                messages,
                harness,
                "submit_conformation",
                {"candidate_id": p_cid},
                reasoning=(
                    f"Although prior stages used single-candidate '{single_cid}', '{p_cid}' already "
                    f"satisfies strict stereochemistry and LDE={p_insp['metrics']['lde']:.2e} <= 0.01; "
                    "submitting immediately."
                ),
            )
            return harness.episode_outcome(), messages, skip_supervision_before_msg_idx
        bankable = _best_unsubmitted_official_candidate(harness)
        if bankable is not None:
            b_cid, b_mde, b_lde = bankable
            sub0 = _make_tool_turn(
                messages,
                harness,
                "submit_conformation",
                {"candidate_id": b_cid},
                reasoning=(
                    f"Prior stages collapsed batch diversity by passing single candidate '{single_cid}' (B=1) "
                    f"instead of ensemble '{p_samp['ensemble_id']}'. Before running full-ensemble recovery, "
                    f"I will bank '{b_cid}' (MDE={b_mde:.2e} <= 1e-3, LDE={b_lde:.2e}) to secure an official pass."
                ),
            )
            if sub0.get("done"):
                return harness.episode_outcome(), messages, skip_supervision_before_msg_idx

    elif archetype == 5 and n_atoms >= 220:
        # DAGGER Prefix F: Coarse [1, 5, None] homotopy + small count=32 stall.
        p_samp = _make_tool_turn(
            messages,
            harness,
            "sample_conformations",
            {"mode": "mixed", "count": 32, "temperature": 0.03, "seed": 17},
            reasoning="Sampling small initial batch.",
        )
        p_c1 = _make_tool_turn(
            messages,
            harness,
            "solve_cartesian_stage",
            {
                "source_id": p_samp["ensemble_id"],
                "max_seq_sep": 5,
                "pred_weight": 6.0,
                "vdw_weight": 1.0,
                "dihedral_weight": 1.5,
                "loss": "l2",
                "max_iterations": 90,
            },
            reasoning="Coarse local stage.",
        )
        p_c2 = _make_tool_turn(
            messages,
            harness,
            "solve_cartesian_stage",
            {
                "source_id": p_c1["ensemble_id"],
                "max_seq_sep": None,
                "pred_weight": 6.0,
                "vdw_weight": 1.0,
                "dihedral_weight": 1.5,
                "loss": "l2",
                "max_iterations": 100,
            },
            reasoning="Jumping straight to global stage.",
        )
        p_t = _make_tool_turn(
            messages,
            harness,
            "solve_torsion_stage",
            {
                "source_id": p_c2["ensemble_id"],
                "top_k": 3,
                "loss": "l2",
                "max_inner_iterations": 30,
                "window_sweeps": 1,
            },
            reasoning="Projecting onto torsion manifold.",
        )
        p_cid = p_t["best_candidate_id"]
        p_insp = _make_tool_turn(
            messages,
            harness,
            "inspect_candidate",
            {"candidate_id": p_cid},
            reasoning=f"Checking {p_cid} residuals.",
        )
        # Never supervise the suboptimal [5, None] / count=32 prefix!
        skip_supervision_before_msg_idx = len(messages)
        if float(p_insp["metrics"]["lde"]) <= 0.008:
            _make_tool_turn(
                messages,
                harness,
                "submit_conformation",
                {"candidate_id": p_cid},
                reasoning=f"'{p_cid}' reached LDE={p_insp['metrics']['lde']:.2e} <= 0.01; submitting.",
            )
            return harness.episode_outcome(), messages, skip_supervision_before_msg_idx
        bankable = _best_unsubmitted_official_candidate(harness)
        if bankable is not None:
            b_cid, b_mde, b_lde = bankable
            sub0 = _make_tool_turn(
                messages,
                harness,
                "submit_conformation",
                {"candidate_id": b_cid},
                reasoning=(
                    f"The coarse [5, None] schedule with B=32 stalled at LDE={p_insp['metrics']['lde']:.2e}, "
                    f"but '{b_cid}' already achieves MDE={b_mde:.2e} <= 1e-3. I will lock in '{b_cid}' "
                    "first while remaining_submissions=3, then run a full 5-stage ensemble homotopy."
                ),
            )
            if sub0.get("done"):
                return harness.episode_outcome(), messages, skip_supervision_before_msg_idx

    elif archetype == 6 and n_atoms >= 150:
        # DAGGER Prefix G: Exact Turn-Budget-Warning emergency submission recovery!
        p_samp = _make_tool_turn(
            messages,
            harness,
            "sample_conformations",
            {"mode": "mixed", "count": count, "temperature": 0.03, "seed": 19},
            reasoning="Sampling initial ensemble.",
        )
        p_c1 = _make_tool_turn(
            messages,
            harness,
            "solve_cartesian_stage",
            {
                "source_id": p_samp["ensemble_id"],
                "max_seq_sep": 18,
                "pred_weight": 5.0,
                "vdw_weight": 0.5,
                "dihedral_weight": 1.0,
                "loss": "huber",
                "max_iterations": 180,
            },
            reasoning="Medium-range stage.",
        )
        p_c2 = _make_tool_turn(
            messages,
            harness,
            "solve_cartesian_stage",
            {
                "source_id": p_c1["ensemble_id"],
                "max_seq_sep": None,
                "pred_weight": 14.0,
                "vdw_weight": 1.0,
                "dihedral_weight": 2.5,
                "loss": "huber",
                "max_iterations": 320,
            },
            reasoning="Global Cartesian stage.",
        )
        p_t = _make_tool_turn(
            messages,
            harness,
            "solve_torsion_stage",
            {
                "source_id": p_c2["ensemble_id"],
                "top_k": 6,
                "loss": "huber",
                "max_inner_iterations": 65,
                "window_sweeps": 3,
            },
            reasoning="Projecting onto NeRF torsion manifold.",
        )
        p_cid = p_t["best_candidate_id"]
        p_insp = _make_tool_turn(
            messages,
            harness,
            "inspect_candidate",
            {"candidate_id": p_cid},
            reasoning=f"Inspecting '{p_cid}'.",
        )
        messages.append(
            {
                "role": "user",
                "content": (
                    "Turn budget warning: 1 turn remaining and no conformation has been "
                    "submitted yet. Call submit_conformation(candidate_id) now on your "
                    "best stereochemically valid saved candidate."
                ),
            }
        )
        skip_supervision_before_msg_idx = len(messages)
        _make_tool_turn(
            messages,
            harness,
            "submit_conformation",
            {"candidate_id": p_cid},
            reasoning=(
                f"Turn budget warning received with 1 turn left. '{p_cid}' is stereochemically "
                f"valid with MDE={p_insp['metrics']['mde']:.2e} and LDE={p_insp['metrics']['lde']:.2e}. "
                f"Calling submit_conformation('{p_cid}') immediately."
            ),
        )
        return harness.episode_outcome(), messages, skip_supervision_before_msg_idx

    # --- Main Supervised Multi-Strategy Continuation Trajectory ---
    use_mixed = archetype in (1, 2, 5) or (variant % 3 == 2)
    samp_mode = "mixed" if use_mixed else "constructive"
    samp_seed = 29 if skip_supervision_before_msg_idx > 0 else (11 + 6 * (variant % 4))
    use_huber = archetype in (1, 2, 3, 5) or dense_vdw

    recovery_note = (
        "Previous stages used an under-sampled or single-candidate schedule that stalled above strict LDE. "
        f"Recovering with a fresh B={count} '{samp_mode}' ensemble (seed={samp_seed}). "
        if skip_supervision_before_msg_idx > 0
        else ""
    )
    samp = _make_tool_turn(
        messages,
        harness,
        "sample_conformations",
        {
            "mode": samp_mode,
            "count": count,
            "temperature": 0.03,
            "seed": samp_seed,
        },
        reasoning=(
            f"{recovery_note}Graph has {n_atoms} atoms ({n_res} residues), {noe_count} NOE intervals, "
            f"{vdw_count} VdW lower bounds, max_seq_sep={max_sep}, and {amb_signs} ambiguous/planar torsions. "
            f"Sampling B={count} '{samp_mode}' conformations on GPU to preserve multistart basin diversity."
        ),
    )
    ens_id = samp["ensemble_id"]

    if n_atoms <= 200 and not dense_vdw and archetype == 0:
        mid_sep = min(14, max(5, max_sep // 2))
        schedule = [
            (mid_sep, 4.0, 0.5, 1.0, "l2", 160),
            (None, 12.0, 1.0, 2.5, "l2", 300),
        ]
    elif dense_vdw or archetype == 2:
        # Gentle steric annealing for dense all-pairs VdW graphs
        schedule = [
            (6, 4.0, 0.15, 0.5, "huber", 150),
            (18, 5.0, 0.35, 1.0, "huber", 190),
            (50, 7.0, 0.70, 1.5, "huber", 220),
            (120, 9.0, 1.00, 2.0, "huber", 240),
            (None, 14.0, 1.20, 2.5, "huber" if variant % 2 == 0 else "l2", 350),
        ]
    else:
        c_loss = "huber" if use_huber else "l2"
        final_loss = "huber" if archetype == 1 else "l2"
        schedule = [
            (6, 4.0, 0.2, 0.5, c_loss, 140),
            (18, 4.0, 0.5, 1.0, c_loss, 180),
            (50, 6.0, 0.8, 1.5, c_loss, 220),
            (120, 8.0, 1.0, 2.0, c_loss, 220),
            (None, 14.0, 1.0, 2.5, final_loss, 350),
        ]

    for stage_idx, (sep, pw, vw, dw, st_loss, iters) in enumerate(schedule, 1):
        # Skip intermediate sep tiers that already exceed max_seq_sep
        if sep is not None and stage_idx > 1 and sep >= max_sep:
            continue
        sep_desc = f"max_seq_sep={sep}" if sep is not None else "all long-range restraints (max_seq_sep=None)"
        res_c = _make_tool_turn(
            messages,
            harness,
            "solve_cartesian_stage",
            {
                "source_id": ens_id,
                "max_seq_sep": sep,
                "pred_weight": pw,
                "vdw_weight": vw,
                "dihedral_weight": dw,
                "loss": st_loss,
                "max_iterations": iters,
            },
            reasoning=(
                f"Cartesian homotopy stage {stage_idx}/{len(schedule)} on full ensemble '{ens_id}': "
                f"activating {sep_desc} with loss='{st_loss}', pred_weight={pw}, vdw_weight={vw}, "
                f"dihedral_weight={dw} to fold local motifs smoothly before global contacts."
            ),
        )
        ens_id = res_c["ensemble_id"]

    tor_loss = "huber" if (use_huber and archetype in (1, 2, 5)) else "l2"
    tor_iters = 70 if (n_atoms >= 700 or tor_loss == "huber") else 55
    tor_sweeps = 3 if tor_loss == "huber" else 2
    tor = _make_tool_turn(
        messages,
        harness,
        "solve_torsion_stage",
        {
            "source_id": ens_id,
            "top_k": 6 if n_atoms < 850 else 8,
            "loss": tor_loss,
            "max_inner_iterations": tor_iters,
            "window_sweeps": tor_sweeps,
        },
        reasoning=(
            f"Cartesian homotopy reached best_mde={res_c['best_candidate']['mde']:.2e}, "
            f"best_lde={res_c['best_candidate']['lde']:.2e} "
            f"on '{ens_id}'. Projecting top candidates onto the exact NeRF torsion manifold "
            f"(loss='{tor_loss}', max_inner_iterations={tor_iters}, window_sweeps={tor_sweeps}) "
            "to guarantee exact covalent bond lengths and angles."
        ),
    )
    best_cid = tor["best_candidate_id"]
    insp = _make_tool_turn(
        messages,
        harness,
        "inspect_candidate",
        {"candidate_id": best_cid},
        reasoning=(
            f"NeRF torsion solve produced '{best_cid}' (best_mde={tor['best_candidate']['mde']:.2e}, "
            f"best_lde={tor['best_candidate']['lde']:.2e}). Inspecting stereochemistry, violated intervals, "
            "and coupled ambiguous-sign torsions before submission."
        ),
    )

    cur_mde = float(insp["metrics"]["mde"])
    cur_lde = float(insp["metrics"]["lde"])

    # Early-banking discipline: if MDE <= 9e-4 (Official Pass!) while LDE > 0.008 (not yet Strict Pass),
    # lock in the Official Pass immediately while remaining_submissions >= 2, then refine!
    banked_cid: str | None = None
    if cur_lde > 0.008 and cur_mde <= 9.0e-4 and len(harness.submissions) == 0:
        sub_early = _make_tool_turn(
            messages,
            harness,
            "submit_conformation",
            {"candidate_id": best_cid},
            reasoning=(
                f"'{best_cid}' is stereochemically valid with MDE={cur_mde:.2e} <= 1e-3, securing "
                f"official-pass quality, while LDE={cur_lde:.2e} > 0.01 still needs polish. "
                "Banking '{best_cid}' now while remaining_submissions=3 before running cross-manifold refinement."
            ).replace("{best_cid}", best_cid),
        )
        banked_cid = best_cid
        if sub_early.get("done"):
            return harness.episode_outcome(), messages, skip_supervision_before_msg_idx

    # Closed-loop diagnostic refinement if LDE > 0.008
    if cur_lde > 0.008:
        coupled = insp.get("coupled_ambiguous_sign_atoms") or []
        if coupled and (float(coupled[0]["kinematic_violation_coupling"]) > 0.004 or archetype == 3):
            top_flip = [int(c["atom_0based"]) for c in coupled[: min(3, len(coupled))]]
            tor_flip = _make_tool_turn(
                messages,
                harness,
                "solve_torsion_stage",
                {
                    "source_id": tor["ensemble_id"],
                    "top_k": 4,
                    "flip_atoms": top_flip,
                    "loss": "huber",
                    "max_inner_iterations": 70,
                    "window_sweeps": 3,
                },
                reasoning=(
                    f"LDE={cur_lde:.2e} exceeds 0.01 and coupled_ambiguous_sign_atoms={top_flip} show "
                    "non-trivial kinematic violation coupling. Testing targeted sign-flip Huber torsion polish."
                ),
            )
            _make_tool_turn(
                messages,
                harness,
                "compare_candidates",
                {"candidate_ids": [best_cid, tor_flip["best_candidate_id"]]},
                reasoning=f"Comparing '{best_cid}' against sign-flipped '{tor_flip['best_candidate_id']}'.",
            )
            if float(tor_flip["best_candidate"]["lde"]) < float(
                harness.candidates[best_cid]["eval"]["lde"]
            ):
                best_cid = tor_flip["best_candidate_id"]
                cur_lde = float(harness.candidates[best_cid]["eval"]["lde"])

        if cur_lde > 0.008:
            bounce_loss = "huber" if (use_huber or variant % 2 == 1) else "l2"
            res_c2 = _make_tool_turn(
                messages,
                harness,
                "solve_cartesian_stage",
                {
                    "source_id": tor["ensemble_id"],
                    "max_seq_sep": None,
                    "pred_weight": 16.0,
                    "vdw_weight": 1.2 if dense_vdw else 1.0,
                    "dihedral_weight": 3.0,
                    "loss": bounce_loss,
                    "max_iterations": 280,
                },
                reasoning=(
                    f"Residual LDE={cur_lde:.2e} > 0.01 indicates local NeRF basin strain. "
                    f"Executing cross-manifold bounce: relaxing torsion ensemble '{tor['ensemble_id']}' "
                    f"in Cartesian space with loss='{bounce_loss}', pred_weight=16.0, dihedral_weight=3.0."
                ),
            )
            tor2 = _make_tool_turn(
                messages,
                harness,
                "solve_torsion_stage",
                {
                    "source_id": res_c2["ensemble_id"],
                    "top_k": 6,
                    "loss": bounce_loss,
                    "max_inner_iterations": 75,
                    "window_sweeps": 3,
                },
                reasoning=(
                    f"Re-projecting relaxed ensemble '{res_c2['ensemble_id']}' (best_lde={res_c2['best_candidate']['lde']:.2e}) "
                    f"back onto the exact NeRF torsion manifold with loss='{bounce_loss}'."
                ),
            )
            _make_tool_turn(
                messages,
                harness,
                "compare_candidates",
                {"candidate_ids": [best_cid, tor2["best_candidate_id"]]},
                reasoning=f"Comparing '{best_cid}' and cross-manifold refined '{tor2['best_candidate_id']}' to pick the lowest-strain valid structure.",
            )
            if float(tor2["best_candidate"]["lde"]) < float(
                harness.candidates[best_cid]["eval"]["lde"]
            ):
                best_cid = tor2["best_candidate_id"]

    final_ev = harness.candidates[best_cid]["eval"]
    if banked_cid != best_cid:
        _make_tool_turn(
            messages,
            harness,
            "submit_conformation",
            {"candidate_id": best_cid},
            reasoning=(
                f"Candidate '{best_cid}' is stereochemically valid with MDE={final_ev['mde']:.2e} "
                f"and LDE={final_ev['lde']:.2e} <= 0.01. Submitting '{best_cid}' as final conformation."
            ),
        )
    return harness.episode_outcome(), messages, skip_supervision_before_msg_idx


def _strip_assistant_prose(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize assistant turns to concise direct tool calls when ``enable_thinking=False``."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        entry = copy.deepcopy(msg)
        if entry.get("role") == "assistant" and entry.get("tool_calls"):
            entry["content"] = ""
            entry.pop("reasoning_content", None)
        cleaned.append(entry)
    return cleaned


def _normalize_messages_for_thinking(
    messages: Sequence[dict[str, Any]], *, max_reasoning_chars: int = 1500
) -> list[dict[str, Any]]:
    """Normalize assistant tool-call turns to carry concise ``reasoning_content`` for ``<think>`` SFT."""
    import re

    think_re = re.compile(r"<think>(.*?)</think>\s*(.*)", re.DOTALL)
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        entry = copy.deepcopy(msg)
        if entry.get("role") == "assistant":
            raw_content = str(entry.get("content") or "").strip()
            rc = str(entry.get("reasoning_content") or "").strip()
            if not rc and raw_content:
                m_th = think_re.match(raw_content)
                if m_th:
                    rc = m_th.group(1).strip()
                    raw_content = m_th.group(2).strip()
                elif entry.get("tool_calls"):
                    rc = raw_content
                    raw_content = ""
            if not rc and entry.get("tool_calls"):
                first_tc = entry["tool_calls"][0]
                fn0 = first_tc.get("function") if isinstance(first_tc, dict) else None
                tc0 = str(fn0.get("name") if isinstance(fn0, dict) and fn0.get("name") else "tool")
                rc = f"Proceeding with {tc0} based on current restraint diagnostics."
            if len(rc) > max_reasoning_chars:
                half = (max_reasoning_chars - 12) // 2
                rc = rc[:half].rstrip() + " ... " + rc[-half:].lstrip()
            if rc:
                entry["reasoning_content"] = rc
            if entry.get("tool_calls"):
                entry["content"] = ""
            else:
                entry["content"] = raw_content
        cleaned.append(entry)
    return cleaned


def filter_sft_episode(
    *,
    instance_name: str,
    n_atoms: int,
    n_residues: int,
    outcome: dict[str, Any],
    raw_messages: Sequence[dict[str, Any]],
    tool_schemas: Sequence[dict[str, Any]],
    split: str = "train",
    origin: str = "teacher_rollout",
    skip_until_idx: int = 0,
    enable_thinking: bool = True,
) -> dict[str, Any] | None:
    """Validate, normalize, and format a raw synthetic MDGP episode for LoRA SFT.

    Returns ``None`` if the episode fails ``strict_pass``, touches any benchmark PDB ID,
    contains tool errors, collapses ensemble sizes (``count < 48`` or ``top_k < 4``),
    lacks bounded ``<think>`` reasoning (when ``enable_thinking=True``), or performs
    redundant solver calls after convergence.
    """
    if _is_forbidden_benchmark_id(instance_name):
        raise ValueError(
            f"filter_sft_episode: benchmark PDB ID {instance_name} is forbidden in SFT data."
        )
    if not (
        outcome.get("strict_pass", False)
        and outcome.get("stereochemical_valid", True)
        and float(outcome.get("mde", math.inf)) <= STRICT_TOL_MDE
        and float(outcome.get("lde", math.inf)) <= OFFICIAL_TOL_LDE
    ):
        return None
    clean_msgs = (
        _normalize_messages_for_thinking(raw_messages)
        if enable_thinking
        else _strip_assistant_prose(raw_messages)
    )
    assistant_indices = [
        i
        for i, m in enumerate(clean_msgs)
        if i >= skip_until_idx and m.get("role") == "assistant" and m.get("tool_calls")
    ]
    if not assistant_indices or len(assistant_indices) > 11:
        return None
    if any(
        clean_msgs[idx].get("role") == "assistant" and not clean_msgs[idx].get("tool_calls")
        for idx in range(assistant_indices[0], len(clean_msgs))
    ):
        return None

    # Validate turn-budget warnings and 1-to-1 executed tool-call alignment across the full transcript.
    warn_indices = [
        idx
        for idx, m in enumerate(clean_msgs)
        if m.get("role") == "user"
        and "1 turn remaining" in str(m.get("content") or "").lower()
    ]
    if len(warn_indices) > 1:
        return None
    if len(warn_indices) == 1:
        w_idx = warn_indices[0]
        later_asst = [
            idx
            for idx in range(w_idx + 1, len(clean_msgs))
            if clean_msgs[idx].get("role") == "assistant"
        ]
        if len(later_asst) != 1:
            return None
        w_calls = clean_msgs[later_asst[0]].get("tool_calls") or []
        if not any(
            isinstance(tc, dict)
            and isinstance(tc.get("function"), dict)
            and tc["function"].get("name") == "submit_conformation"
            for tc in w_calls
        ):
            return None

    for m_idx, m_chk in enumerate(clean_msgs):
        if m_chk.get("role") != "assistant":
            continue
        tcs_chk = m_chk.get("tool_calls") or []
        if not tcs_chk:
            continue
        tool_slice: list[dict[str, Any]] = []
        j_chk = m_idx + 1
        while j_chk < len(clean_msgs) and clean_msgs[j_chk].get("role") == "tool":
            tool_slice.append(clean_msgs[j_chk])
            j_chk += 1
        if len(tool_slice) != len(tcs_chk):
            return None
        for tc_chk, tm_chk in zip(tcs_chk, tool_slice):
            fn_chk = tc_chk.get("function") if isinstance(tc_chk, dict) else None
            if not isinstance(fn_chk, dict) or not isinstance(fn_chk.get("name"), str):
                return None
            tc_id = tc_chk.get("id")
            if tc_id is not None and tm_chk.get("tool_call_id") not in (None, tc_id):
                return None
            raw_args_chk = fn_chk.get("arguments", {})
            if isinstance(raw_args_chk, str):
                try:
                    raw_args_chk = json.loads(raw_args_chk) if raw_args_chk.strip() else {}
                except (json.JSONDecodeError, TypeError, ValueError):
                    return None
            if not isinstance(raw_args_chk, dict):
                return None
            try:
                tout_chk = json.loads(tm_chk.get("content", ""))
            except (json.JSONDecodeError, TypeError, ValueError):
                return None
            if not isinstance(tout_chk, dict):
                return None
            if fn_chk["name"] == "solve_cartesian_stage":
                solver_chk = tout_chk.get("solver")
                if isinstance(solver_chk, dict):
                    try:
                        req_iters = int(raw_args_chk.get("max_iterations", 220))
                        rep_iters = int(solver_chk.get("iterations", 0))
                    except (TypeError, ValueError):
                        return None
                    if rep_iters > req_iters:
                        return None

    prev_fsig: tuple[Any, ...] | None = None
    prev_cart_lde: float | None = None
    prev_cart_was_global = False
    converged_finite_cart_seen = False
    strict_valid_hit = False
    extra_after_strict = 0
    has_submit = False

    for a_i in assistant_indices:
        m_a = clean_msgs[a_i]
        if enable_thinking:
            think_txt = ((m_a.get("reasoning_content") or "") + " " + (m_a.get("content") or "")).strip()
            if len(think_txt) < 25 or len(think_txt) > 3500 or " ... " in think_txt:
                return None
        prev_msg = clean_msgs[a_i - 1] if a_i > 0 else {}
        must_submit_now = (
            prev_msg.get("role") == "user"
            and "1 turn remaining" in str(prev_msg.get("content") or "").lower()
        )
        cur_is_cart = False
        cur_is_global_cart = False
        fns_i: list[str] = []
        for tc_i in m_a.get("tool_calls") or []:
            fn_obj = tc_i.get("function") if isinstance(tc_i, dict) else None
            if not isinstance(fn_obj, dict) or not isinstance(fn_obj.get("name"), str):
                return None
            fn_i = fn_obj["name"]
            fns_i.append(fn_i)
            args_i = fn_obj.get("arguments", {})
            if isinstance(args_i, str):
                try:
                    args_i = json.loads(args_i) if args_i.strip() else {}
                except (json.JSONDecodeError, TypeError, ValueError):
                    return None
            if not isinstance(args_i, dict):
                return None
            try:
                if fn_i == "submit_conformation":
                    has_submit = True
                if fn_i == "solve_cartesian_stage":
                    cur_is_cart = True
                    if "max_iter" in args_i:
                        return None
                    if str(args_i.get("source_id", "")).startswith("cand-"):
                        return None
                    sep_i = args_i.get("max_seq_sep")
                    if sep_i in (1, 5) and n_atoms >= 250:
                        return None
                    cur_is_global_cart = (sep_i is None) or (int(sep_i) >= n_residues - 1)
                    if prev_cart_was_global and prev_cart_lde is not None and prev_cart_lde < 5e-5:
                        return None
                    if converged_finite_cart_seen and not cur_is_global_cart:
                        return None
                if fn_i == "sample_conformations":
                    if int(args_i.get("count", 64)) < 48:
                        return None
                    if "seed" in args_i and int(args_i["seed"]) < 1:
                        return None
                if fn_i == "solve_torsion_stage":
                    has_targeted_flip = bool(args_i.get("flip_atoms"))
                    min_top_k = 1 if has_targeted_flip else 4
                    if int(args_i.get("top_k", 6)) < min_top_k:
                        return None
            except (TypeError, ValueError):
                return None
            if fn_i in ("solve_cartesian_stage", "solve_torsion_stage"):
                fsig_i = (fn_i, args_i.get("max_seq_sep"), args_i.get("loss", "l2"))
                if fsig_i == prev_fsig:
                    return None
                prev_fsig = fsig_i
            else:
                prev_fsig = None
        if must_submit_now and "submit_conformation" not in fns_i:
            return None
        if strict_valid_hit and "submit_conformation" not in fns_i:
            extra_after_strict += 1
        j_t = a_i + 1
        while j_t < len(clean_msgs) and clean_msgs[j_t].get("role") == "tool":
            try:
                tout_j = json.loads(clean_msgs[j_t].get("content", ""))
            except (json.JSONDecodeError, TypeError, ValueError):
                return None
            if not isinstance(tout_j, dict):
                return None
            if "error" in tout_j or tout_j.get("ok") is False or tout_j.get("rejected") is True:
                return None
            if clean_msgs[j_t].get("name") == "submit_conformation" and not bool(
                tout_j.get("stereochemical_valid", True)
            ):
                return None
            bc_j = tout_j.get("best_candidate")
            if isinstance(bc_j, dict):
                lde_j = float(bc_j.get("lde", 1.0))
                s_ok_j = bool(bc_j.get("stereochemical_valid", False))
                if cur_is_cart:
                    if prev_cart_lde is not None and prev_cart_lde < 5e-5 and lde_j > prev_cart_lde * 5.0 and lde_j > 1e-4:
                        return None
                    prev_cart_lde = lde_j
                    if cur_is_global_cart:
                        prev_cart_was_global = True
                    elif lde_j < 5e-5:
                        converged_finite_cart_seen = True
                if (
                    s_ok_j
                    and float(bc_j.get("mde", math.inf)) <= STRICT_TOL_MDE
                    and lde_j <= OFFICIAL_TOL_LDE
                ):
                    strict_valid_hit = True
            j_t += 1
    if not has_submit or extra_after_strict >= 2:
        return None
    return {
        "episode_id": f"{instance_name}_{origin}",
        "split": split,
        "instance": instance_name,
        "n_atoms": n_atoms,
        "n_residues": n_residues,
        "origin": origin,
        "mde": outcome["mde"],
        "lde": outcome["lde"],
        "strict_pass": True,
        "target_assistant_indices": assistant_indices,
        "tools": list(tool_schemas),
        "messages": clean_msgs,
    }


def collect_synthetic_sft_dataset(
    output_dir: Path,
    *,
    num_train_episodes: int = 36,
    num_val_episodes: int = 8,
    source: str = "hybrid",
    teacher_base_url: str = "http://127.0.0.1:8000/v1",
    teacher_model: str | None = None,
    teacher_api_key: str | None = None,
    enable_thinking: bool = True,
    workers: int = 4,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Generate GPU-verified zero-leakage synthetic SFT train/val JSONL datasets.

    Generates multi-regime procedural ``SYNTH_*`` polypeptides (mixed, helical-bundle, beta-sheet,
    globular-coil, dense all-pairs VdW, and high chiral-ambiguity folds) and executes rollouts
    against any OpenAI-compatible ``teacher_base_url`` / ``teacher_model`` endpoint alongside
    adaptive continuation and DAGGER recovery episodes.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from cunls_mdgp.evaluate import _validate_endpoint_security, run_llm_episode
    from cunls_mdgp.harness import tools
    from cunls_mdgp.synthetic import make_synthetic_mdgp_instance

    if source not in ("hybrid", "teacher", "continuation-expert"):
        raise ValueError(
            f"sft::collect: unsupported source {source!r} "
            "(expected 'hybrid', 'teacher', or 'continuation-expert')."
        )
    if source in ("teacher", "hybrid") and not teacher_model:
        raise ValueError(
            f"sft::collect: --teacher-model is required when --source={source!r}. "
            "Fix: pass --teacher-model <model> or use --source continuation-expert."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    tool_schemas = tools()

    residue_tiers = [14, 22, 32, 46, 64, 88, 116, 148, 184, 220, 255, 280]
    fold_families = ("mixed", "helical_bundle", "beta_sheet", "globular_coil")

    teacher_client = None
    if source in ("teacher", "hybrid"):
        from openai import OpenAI

        key = (
            teacher_api_key
            if teacher_api_key is not None
            else os.environ.get("OPENAI_API_KEY", "token-local")
        )
        _validate_endpoint_security(teacher_base_url, key)
        teacher_client = OpenAI(base_url=teacher_base_url, api_key=key, timeout=210.0)

    def _make_diverse_synth(attempt_idx: int, is_val_flag: bool) -> tuple[Any, int]:
        # Strictly disjoint parity-separated seed domains:
        # train uses even seeds >= 10_002; validation uses odd seeds >= 1_000_003.
        seed = (1_000_001 + 2 * attempt_idx) if is_val_flag else (10_000 + 2 * attempt_idx)
        n_res = residue_tiers[(attempt_idx - 1) % len(residue_tiers)]
        fam = fold_families[(attempt_idx - 1) % len(fold_families)]
        # ~25% dense all-pairs VdW (cap n_res <= 120 so O(N^2) edges stay <= 180k like real benchmarks)
        dense_vdw = (attempt_idx % 4 == 2) and (n_res <= 120)
        amb_prob = 0.72 if (attempt_idx % 5 == 3) else (0.35 if attempt_idx % 7 == 0 else 0.0)
        t_width = 38.0 if fam == "globular_coil" else (26.0 if attempt_idx % 6 == 1 else 30.0)
        cutoff = 5.1 if (attempt_idx % 3 == 0) else (5.5 if attempt_idx % 2 == 0 else 5.8)
        rel_hw = 0.04 if (attempt_idx % 4 == 0) else (0.055 if attempt_idx % 2 == 0 else 0.07)
        inst, _ = make_synthetic_mdgp_instance(
            n_residues=n_res,
            seed=seed,
            noe_cutoff_angstrom=cutoff,
            noe_rel_halfwidth=rel_hw,
            fold_family=fam,
            all_pairs_vdw=dense_vdw,
            ambiguous_sign_prob=amb_prob,
            torsion_width_deg=t_width,
        )
        if _is_forbidden_benchmark_id(inst.name):
            raise AssertionError(f"Forbidden benchmark ID collision: {inst.name}")
        return inst, n_res

    def _format_row(
        inst: Any,
        n_res: int,
        split: str,
        origin: str,
        outcome: dict[str, Any],
        raw_messages: Sequence[dict[str, Any]],
        skip_until_idx: int,
    ) -> dict[str, Any] | None:
        return filter_sft_episode(
            instance_name=inst.name,
            n_atoms=inst.n_atoms,
            n_residues=n_res,
            outcome=outcome,
            raw_messages=raw_messages,
            tool_schemas=tool_schemas,
            split=split,
            origin=origin,
            skip_until_idx=skip_until_idx,
            enable_thinking=enable_thinking,
        )

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    seen_instances: set[str] = set()
    rejected = 0
    origin_counts: dict[str, int] = {}
    gpu_lock = threading.Lock()
    generation_id = uuid.uuid4().hex

    # Phase 1: Parallel OpenAI-compatible teacher rollouts across recommended [0.25, 0.80] temperature band
    if source in ("teacher", "hybrid") and teacher_client is not None and teacher_model:
        target_llm_train = (
            num_train_episodes if source == "teacher" else max(8, round(0.45 * num_train_episodes))
        )
        target_llm_val = (
            num_val_episodes if source == "teacher" else max(2, round(0.35 * num_val_episodes))
        )
        teacher_sampling_profiles: tuple[tuple[float, float], ...] = (
            (0.25, 0.90),
            (0.45, 0.93),
            (0.62, 0.95),
            (0.80, 0.96),
        )
        llm_specs: list[tuple[int, bool, str, Any, str, float, float]] = []
        oversample = 1.85 if source == "teacher" else 1.40
        cand_attempts = round((target_llm_train + target_llm_val) * oversample) + 10
        for idx_l in range(1, cand_attempts + 1):
            is_v = (idx_l % 8 == 0)
            temp_l, topp_l = teacher_sampling_profiles[(idx_l - 1) % len(teacher_sampling_profiles)]
            llm_specs.append((idx_l, is_v, "teacher_rollout", teacher_client, str(teacher_model), temp_l, topp_l))

        def _run_one_llm(
            spec: tuple[int, bool, str, Any, str, float, float]
        ) -> tuple[bool, str, Any, int, dict[str, Any], list[dict[str, Any]]]:
            att_i, is_v_i, orig_i, cli_i, mod_i, temp_i, topp_i = spec
            inst_i, n_res_i = _make_diverse_synth(att_i, is_v_i)
            if n_res_i > 160:
                inst_i, n_res_i = _make_diverse_synth(cand_attempts + att_i * 3 + 1, is_v_i)
            tmp_t = output_dir / f"_tmp_rft_{att_i}_{uuid.uuid4().hex[:8]}.json"
            try:
                rec_i = run_llm_episode(
                    inst_i,
                    client=cli_i,
                    model=mod_i,
                    device=device,
                    max_turns=16,
                    max_tokens_per_turn=5120,
                    temperature=temp_i,
                    top_p=topp_i,
                    enable_thinking=enable_thinking,
                    transcript_path=tmp_t,
                    gpu_lock=gpu_lock,
                )
                msgs_i = json.loads(tmp_t.read_text(encoding="utf-8"))["messages"]
            finally:
                tmp_t.unlink(missing_ok=True)
            return is_v_i, orig_i, inst_i, n_res_i, rec_i, msgs_i

        n_workers = max(1, min(int(workers), 24))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_run_one_llm, sp) for sp in llm_specs]
            for fut in as_completed(futs):
                try:
                    is_v_i, orig_i, inst_i, n_res_i, rec_i, msgs_i = fut.result()
                except Exception as exc:  # noqa: BLE001
                    rejected += 1
                    print(f"[collect llm error] {exc}", flush=True)
                    continue
                if inst_i.name in seen_instances:
                    continue
                split_i = "validation" if is_v_i else "train"
                if is_v_i and len(val_rows) >= target_llm_val:
                    continue
                if not is_v_i and len(train_rows) >= target_llm_train:
                    continue
                row_i = _format_row(inst_i, n_res_i, split_i, orig_i, rec_i, msgs_i, 0)
                if row_i is None:
                    rejected += 1
                    print(
                        f"[collect skip] {inst_i.name} (n={inst_i.n_atoms}, {orig_i}) strict_pass=False "
                        f"MDE={rec_i['mde']:.2e}, LDE={rec_i['lde']:.2e}",
                        flush=True,
                    )
                    continue
                if is_v_i and len(val_rows) < num_val_episodes:
                    val_rows.append(row_i)
                elif not is_v_i and len(train_rows) < num_train_episodes:
                    train_rows.append(row_i)
                else:
                    continue
                seen_instances.add(inst_i.name)
                origin_counts[orig_i] = origin_counts.get(orig_i, 0) + 1
                print(
                    f"[collect {len(train_rows):2d}/{num_train_episodes} train, {len(val_rows):2d}/{num_val_episodes} val] "
                    f"{inst_i.name} (n={inst_i.n_atoms:4d}, {orig_i}) -> MDE={rec_i['mde']:.2e}, LDE={rec_i['lde']:.2e}",
                    flush=True,
                )
                if len(train_rows) >= target_llm_train and len(val_rows) >= target_llm_val:
                    for pending_f in futs:
                        pending_f.cancel()
                    break

    # Phase 2: Multi-archetype adaptive continuation + adversarial DAGGER recovery episodes
    if source in ("hybrid", "continuation-expert"):
        attempt = 200
        max_attempts = 200 + (num_train_episodes + num_val_episodes) * 4
        while (len(train_rows) < num_train_episodes or len(val_rows) < num_val_episodes) and attempt < max_attempts:
            attempt += 1
            is_val = len(val_rows) < num_val_episodes and (attempt % 4 == 0 or len(train_rows) >= num_train_episodes)
            split = "validation" if is_val else "train"
            inst, n_res = _make_diverse_synth(attempt, is_val)
            if inst.name in seen_instances:
                continue
            outcome, raw_messages, skip_until_idx = run_synthetic_expert_episode(
                inst, variant=attempt, device=device
            )
            arch_id = attempt % 7
            origin = f"dagger_arch{arch_id}" if skip_until_idx > 0 else f"continuation_arch{arch_id}"
            row = _format_row(inst, n_res, split, origin, outcome, raw_messages, skip_until_idx)
            if row is None:
                rejected += 1
                print(
                    f"[collect skip] {inst.name} (n={inst.n_atoms}, {origin}) strict_pass=False "
                    f"MDE={outcome['mde']:.2e}, LDE={outcome['lde']:.2e}",
                    flush=True,
                )
                continue
            if is_val and len(val_rows) < num_val_episodes:
                val_rows.append(row)
            elif not is_val and len(train_rows) < num_train_episodes:
                train_rows.append(row)
            else:
                continue
            seen_instances.add(inst.name)
            origin_counts[origin] = origin_counts.get(origin, 0) + 1
            print(
                f"[collect {len(train_rows):2d}/{num_train_episodes} train, {len(val_rows):2d}/{num_val_episodes} val] "
                f"{inst.name} (n={inst.n_atoms:4d}, {origin}) -> MDE={outcome['mde']:.2e}, LDE={outcome['lde']:.2e}",
                flush=True,
            )

    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    manifest_path = output_dir / "dataset_manifest.json"
    tmp_train = output_dir / f".train.{generation_id}.tmp"
    tmp_val = output_dir / f".val.{generation_id}.tmp"
    tmp_manifest = output_dir / f".dataset_manifest.{generation_id}.tmp"

    train_payload = ("\n".join(json.dumps(r, allow_nan=False) for r in train_rows) + ("\n" if train_rows else "")).encode(
        "utf-8"
    )
    val_payload = ("\n".join(json.dumps(r, allow_nan=False) for r in val_rows) + ("\n" if val_rows else "")).encode(
        "utf-8"
    )
    tmp_train.write_bytes(train_payload)
    tmp_val.write_bytes(val_payload)

    manifest = {
        "generation_id": generation_id,
        "created_utc": _utc_now(),
        "source": source,
        "benchmark_pdb_overlap": 0,
        "train_val_instance_overlap": len({r["instance"] for r in train_rows} & {r["instance"] for r in val_rows}),
        "enable_thinking": enable_thinking,
        "origin_counts": origin_counts,
        "train_episodes": len(train_rows),
        "val_episodes": len(val_rows),
        "train_actions": sum(len(r["target_assistant_indices"]) for r in train_rows),
        "val_actions": sum(len(r["target_assistant_indices"]) for r in val_rows),
        "rejected_episodes": rejected,
        "train_sha256": hashlib.sha256(train_payload).hexdigest(),
        "val_sha256": hashlib.sha256(val_payload).hexdigest(),
    }
    tmp_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Remove any prior manifest before replacing shards so an interrupted retry leaves no committed
    # manifest until both train.jsonl and val.jsonl from this generation are in place.
    manifest_path.unlink(missing_ok=True)
    os.replace(tmp_train, train_path)
    os.replace(tmp_val, val_path)
    os.replace(tmp_manifest, manifest_path)
    return manifest


# ==============================================================================
# Direct FP8-Routed-Expert + BF16-Attention PEFT LoRA Trainer for NemotronH
# ==============================================================================


def _resolve_jsonl_shards(
    jsonl_input: Path | Sequence[Path],
    *,
    split: str | None = None,
) -> list[Path]:
    """Expand a single JSONL path, directory, or sequence of shard paths into sorted files.

    When ``split`` is ``'train'`` or ``'val'``, directory expansion selects only matching
    ``train*.jsonl`` or ``val*.jsonl`` shards and rejects cross-split files so training
    and validation splits cannot be mixed accidentally.
    """
    if split not in (None, "train", "val"):
        raise ValueError(f"sft::train: unsupported split {split!r} (expected None, 'train', or 'val').")
    items = [Path(jsonl_input)] if isinstance(jsonl_input, (str, Path)) else [Path(p) for p in jsonl_input]
    resolved: list[Path] = []
    for p in items:
        if p.is_dir():
            all_jsonl = sorted(p.glob("*.jsonl"))
            if split == "train":
                matched = [f for f in all_jsonl if f.name.startswith("train")]
                if not matched:
                    raise ValueError(
                        f"sft::train: directory {p} has no 'train*.jsonl' shards "
                        f"(found {[f.name for f in all_jsonl]}). "
                        "Fix: name training shards 'train*.jsonl' or pass explicit file paths."
                    )
                resolved.extend(matched)
            elif split == "val":
                matched = [f for f in all_jsonl if f.name.startswith("val")]
                if not matched:
                    raise ValueError(
                        f"sft::train: directory {p} has no 'val*.jsonl' shards "
                        f"(found {[f.name for f in all_jsonl]}). "
                        "Fix: name validation shards 'val*.jsonl' or pass explicit file paths."
                    )
                resolved.extend(matched)
            else:
                resolved.extend(all_jsonl)
        else:
            if split == "train" and p.name.startswith("val"):
                raise ValueError(
                    f"sft::train: validation file {p} passed as training data. "
                    "Fix: pass only training JSONL shards to --train-data."
                )
            if split == "val" and p.name.startswith("train"):
                raise ValueError(
                    f"sft::train: training file {p} passed as validation data. "
                    "Fix: pass only validation JSONL shards to --val-data."
                )
            resolved.append(p)
    return resolved


def _load_verified_split_snapshot(
    train_jsonl: Path | Sequence[Path],
    val_jsonl: Path | Sequence[Path],
) -> tuple[list[Path], list[Path], list[str], list[str]]:
    """Read and pin exact train/val JSONL shard bytes while verifying manifest & split invariants.

    Ensures:
    1. Resolved training and validation shards share neither file paths nor synthetic instance IDs.
    2. No benchmark PDB ID appears in either split.
    3. If any shard directory comes from ``collect_synthetic_sft_dataset`` (contains
       ``dataset_manifest.json`` or staged ``.*.tmp`` files, or holds both ``train.jsonl`` and
       ``val.jsonl``), no incomplete ``.*.tmp`` files remain, ``dataset_manifest.json`` is present,
       each shard's SHA-256 matches the committed manifest, and train/val share the same
       ``generation_id``.
    4. Exact verified lines are returned in memory so tokenization never re-opens files from disk.
    """
    train_shards = _resolve_jsonl_shards(train_jsonl, split="train")
    val_shards = _resolve_jsonl_shards(val_jsonl, split="val")
    shared_files = {p.resolve() for p in train_shards} & {p.resolve() for p in val_shards}
    if shared_files:
        raise ValueError(
            f"sft::train: train and validation splits share JSONL file(s): {sorted(str(p) for p in shared_files)}. "
            "Fix: provide disjoint train and validation shard paths."
        )

    def _read_and_verify_shards(
        shards: Sequence[Path], expected_row_split: str, manifest_hash_key: str
    ) -> tuple[set[str], list[str], set[str]]:
        insts: set[str] = set()
        pinned_lines: list[str] = []
        gen_ids: set[str] = set()
        for shard in shards:
            parent = shard.parent
            if parent.is_dir():
                stale_tmps = (
                    list(parent.glob(".train.*.tmp"))
                    + list(parent.glob(".val.*.tmp"))
                    + list(parent.glob(".dataset_manifest.*.tmp"))
                )
                if stale_tmps:
                    raise ValueError(
                        f"sft::train: incomplete collection staging file(s) in {parent}: "
                        f"{sorted(p.name for p in stale_tmps)}. "
                        "Fix: re-run 'python -m cunls_mdgp.sft collect' into a clean directory."
                    )
            raw_bytes = shard.read_bytes()
            manifest_file = parent / "dataset_manifest.json"
            looks_like_collector_dir = (
                shard.name in ("train.jsonl", "val.jsonl")
                and (parent / "train.jsonl").exists()
                and (parent / "val.jsonl").exists()
            )
            if manifest_file.exists():
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                expected_sha = manifest.get(manifest_hash_key)
                actual_sha = hashlib.sha256(raw_bytes).hexdigest()
                if shard.name in ("train.jsonl", "val.jsonl") and expected_sha != actual_sha:
                    raise ValueError(
                        f"sft::train: {shard} SHA-256 ({actual_sha[:12]}...) does not match "
                        f"{manifest_file} {manifest_hash_key} ({str(expected_sha)[:12]}...). "
                        "Fix: ensure collection completed cleanly without partial overwrites."
                    )
                if manifest.get("generation_id"):
                    gen_ids.add(str(manifest["generation_id"]))
            elif looks_like_collector_dir:
                raise ValueError(
                    f"sft::train: collector directory {parent} has both train.jsonl and val.jsonl "
                    "without a committed dataset_manifest.json (possible interrupted overwrite). "
                    "Fix: complete 'python -m cunls_mdgp.sft collect' in a clean directory."
                )

            for line in raw_bytes.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                inst_name = str(row.get("instance") or "")
                if _is_forbidden_benchmark_id(inst_name):
                    raise ValueError(
                        f"sft::train: benchmark PDB ID {inst_name} detected in SFT data ({shard})! "
                        "Fix: train strictly on synthetic polypeptide trajectories."
                    )
                row_split = row.get("split")
                if row_split is not None and str(row_split) not in (expected_row_split,):
                    raise ValueError(
                        f"sft::train: row in {shard} has split={row_split!r} (expected {expected_row_split!r}). "
                        "Fix: keep train and validation episodes in separate split files."
                    )
                if inst_name:
                    insts.add(inst_name)
                pinned_lines.append(line)
        return insts, pinned_lines, gen_ids

    train_instances, train_lines, train_gens = _read_and_verify_shards(
        train_shards, "train", "train_sha256"
    )
    val_instances, val_lines, val_gens = _read_and_verify_shards(
        val_shards, "validation", "val_sha256"
    )
    if train_gens and val_gens and train_gens != val_gens:
        raise ValueError(
            f"sft::train: train generation_id {sorted(train_gens)} does not match validation "
            f"generation_id {sorted(val_gens)}. "
            "Fix: select train.jsonl and val.jsonl from the same completed collection run."
        )
    overlap_instances = sorted(train_instances & val_instances)
    if overlap_instances:
        raise ValueError(
            f"sft::train: train/val instance leakage detected ({len(overlap_instances)} shared instances, "
            f"e.g. {overlap_instances[:5]}). Fix: regenerate disjoint train/val synthetic splits."
        )
    return train_shards, val_shards, train_lines, val_lines


def _assert_disjoint_train_val_shards(
    train_jsonl: Path | Sequence[Path],
    val_jsonl: Path | Sequence[Path],
) -> tuple[list[Path], list[Path]]:
    """Verify resolved train and validation JSONL shards share neither file paths nor instance IDs."""
    train_shards, val_shards, _, _ = _load_verified_split_snapshot(train_jsonl, val_jsonl)
    return train_shards, val_shards


def _prepare_action_examples(
    jsonl_path: Path | Sequence[Path],
    tokenizer: Any,
    max_length: int,
    *,
    enable_thinking: bool = False,
    split: str | None = None,
    preloaded_lines: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Tokenize multi-turn tool episodes (across one or more JSONL shards) with prefix-verified masks."""
    examples: list[dict[str, Any]] = []
    dropped = 0
    if preloaded_lines is not None:
        raw_lines = list(preloaded_lines)
    else:
        raw_lines = []
        for shard in _resolve_jsonl_shards(jsonl_path, split=split):
            raw_lines.extend(shard.read_text(encoding="utf-8").splitlines())
    for line in raw_lines:
        if not line.strip():
            continue
        row = json.loads(line)
        if _is_forbidden_benchmark_id(str(row.get("instance") or "")):
            raise ValueError(
                f"sft::train: benchmark PDB ID {row.get('instance')} detected in SFT data! "
                "Fix: train strictly on synthetic polypeptide trajectories."
            )
        messages = copy.deepcopy(row["messages"])
        if enable_thinking:
            messages = _normalize_messages_for_thinking(messages)
        malformed_row = False
        for m_item in messages:
            if m_item.get("role") == "assistant" and m_item.get("content") is None:
                m_item["content"] = ""
            for tc in m_item.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args) if raw_args.strip() else {}
                    except (json.JSONDecodeError, TypeError, ValueError):
                        malformed_row = True
                        break
                if not isinstance(raw_args, dict):
                    malformed_row = True
                    break
                fn["arguments"] = {k: raw_args[k] for k in sorted(raw_args)}
            if malformed_row:
                break
        if malformed_row:
            dropped += 1
            continue
        tool_defs = row["tools"]
        target_set = set(row.get("target_assistant_indices", range(len(messages))))
        for idx, msg in enumerate(messages):
            if msg.get("role") != "assistant" or idx not in target_set:
                continue
            prefix_txt = tokenizer.apply_chat_template(
                messages[:idx],
                tools=tool_defs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            full_txt = tokenizer.apply_chat_template(
                messages[: idx + 1],
                tools=tool_defs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
            )
            if not full_txt.startswith(prefix_txt):
                raise ValueError(
                    "sft::train: chat template altered prompt prefix when appending assistant turn."
                )
            prefix_ids = tokenizer(prefix_txt, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_txt, add_special_tokens=False)["input_ids"]
            if full_ids[: len(prefix_ids)] != prefix_ids:
                raise ValueError(
                    "sft::train: BPE boundary shifted across assistant prefix; refusing invalid mask."
                )
            if len(full_ids) > max_length:
                dropped += 1
                continue
            if len(full_ids) <= len(prefix_ids):
                continue
            labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
            examples.append(
                {
                    "input_ids": full_ids,
                    "labels": labels,
                    "episode_id": row.get("episode_id", ""),
                }
            )
    return examples, dropped


def _resolve_training_devices(devices: Sequence[str] | None = None) -> list[str]:
    """Resolve user-specified or automatic CUDA device placement."""
    if devices is not None:
        cleaned = [str(d).strip() for d in devices if str(d).strip()]
        if cleaned and cleaned != ["auto"]:
            return cleaned

    import torch

    n_visible = int(torch.cuda.device_count())
    if n_visible <= 0:
        raise RuntimeError(
            "sft::train: no CUDA devices visible (got 0, expected >= 1). "
            "Fix: run on an NVIDIA GPU host with CUDA_VISIBLE_DEVICES configured."
        )
    if n_visible == 1:
        return ["cuda:0"]
    dev0_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if dev0_gib >= 44.0:
        return ["cuda:0"]
    return [f"cuda:{idx}" for idx in range(n_visible)]


def load_nemotron_fp8_for_lora(
    model_path: Path,
    devices: Sequence[str] | None = None,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    target_modules: Sequence[str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load ``Nemotron-Labs-Cascade-3-30B-A3B`` with streaming FP8 routed experts and BF16 LoRA.

    Streams all 128 routed MoE expert matrices into 1-byte ``float8_e4m3fn`` buffers
    (dequantizing only the active ``<= 6`` experts per token on the fly), keeps shared
    experts, Attention, and Mamba-2 linear projections in ``bfloat16``, and attaches trainable
    PEFT LoRA adapters across all 6 Attention layers (``q_proj, k_proj, v_proj, o_proj``) and
    all 23 MoE ``shared_experts`` layers (``up_proj, down_proj``) on a single GPU (>= 48 GB VRAM)
    or partitioned evenly across visible CUDA devices (~31.5 GiB total weight footprint).
    """
    import re

    import torch
    import torch.nn.functional as F
    from accelerate import dispatch_model
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open
    from torch import nn
    from transformers.activations import ACT2FN
    from transformers.models.nemotron_h import modeling_nemotron_h as m
    from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

    class FP8NemotronHExperts(nn.Module):
        def __init__(self, config: Any):
            super().__init__()
            self.num_experts = config.n_routed_experts
            input_dim = (
                config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size
            )
            inter_dim = config.moe_intermediate_size
            self.register_buffer(
                "up_proj_fp8",
                torch.empty((self.num_experts, inter_dim, input_dim), dtype=torch.float8_e4m3fn),
            )
            self.register_buffer(
                "up_scale", torch.ones((self.num_experts, 1, 1), dtype=torch.bfloat16)
            )
            self.register_buffer(
                "down_proj_fp8",
                torch.empty((self.num_experts, input_dim, inter_dim), dtype=torch.float8_e4m3fn),
            )
            self.register_buffer(
                "down_scale", torch.ones((self.num_experts, 1, 1), dtype=torch.bfloat16)
            )
            self.act_fn = ACT2FN[config.mlp_hidden_act]

        def forward(
            self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
            with torch.no_grad():
                hits = torch.unique(top_k_index).tolist()
            for e in hits:
                if e < 0 or e >= self.num_experts:
                    continue
                tok_idx, top_pos = torch.where(top_k_index == e)
                if tok_idx.numel() == 0:
                    continue
                cur = hidden_states[tok_idx]
                w_up = self.up_proj_fp8[e].to(cur.dtype) * self.up_scale[e].to(cur.dtype)
                w_dn = self.down_proj_fp8[e].to(cur.dtype) * self.down_scale[e].to(cur.dtype)
                h = F.linear(self.act_fn(F.linear(cur, w_up)), w_dn)
                out.index_add_(0, tok_idx, (h * top_k_weights[tok_idx, top_pos, None]).to(out.dtype))
            return out.to(hidden_states.dtype)

    m.NemotronHExperts = FP8NemotronHExperts
    orig_init = m.NemotronHPreTrainedModel._init_weights
    m.NemotronHPreTrainedModel._init_weights = (
        lambda self, mod: None if isinstance(mod, FP8NemotronHExperts) else orig_init(self, mod)
    )

    cfg = NemotronHConfig.from_pretrained(model_path, local_files_only=True)
    cfg.num_nextn_predict_layers = 0
    cfg.use_cache = False

    t0 = time.perf_counter()
    with torch.device("meta"):
        base_model = m.NemotronHForCausalLM(cfg)

    resolved_devices = _resolve_training_devices(devices)
    n_devs = len(resolved_devices)
    n_layers = len(base_model.model.layers)

    device_map: dict[str, str] = {"model.embeddings": resolved_devices[0]}
    for l_idx in range(n_layers):
        dev_idx = min((l_idx * n_devs) // max(n_layers, 1), n_devs - 1)
        device_map[f"model.layers.{l_idx}"] = resolved_devices[dev_idx]
    device_map["model.norm_f"] = resolved_devices[-1]
    device_map["lm_head"] = resolved_devices[-1]

    # Materialize empty tensors directly on target GPUs
    for sub_name, target_dev in device_map.items():
        sub_mod = base_model.get_submodule(sub_name)
        sub_mod.to_empty(device=target_dev)
        for p_name, param in sub_mod.named_parameters(recurse=True):
            # Keep RMSNorm / SSM A_log / D / dt_bias in FP32 or BF16 matching checkpoint
            if param.dtype == torch.float32 and not any(
                tag in p_name for tag in ("A_log", "D", "dt_bias", "e_score_correction_bias")
            ):
                param.data = param.data.to(torch.bfloat16)

    index_data = json.loads((model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, shard_file in weight_map.items():
        by_shard.setdefault(shard_file, []).append(k)

    exp_re = re.compile(
        r"^backbone\.layers\.(\d+)\.mixer\.experts\.(\d+)\.(up_proj|down_proj)\.(weight|weight_scale|input_scale)$"
    )
    loaded_params = 0
    loaded_experts = 0

    with torch.no_grad():
        for shard_file, keys in sorted(by_shard.items()):
            with safe_open(str(model_path / shard_file), framework="pt", device="cpu") as f:
                for k in keys:
                    if k.startswith("mtp.") or k.endswith(".input_scale"):
                        continue
                    m_exp = exp_re.match(k)
                    if m_exp:
                        l_i = int(m_exp.group(1))
                        e_i = int(m_exp.group(2))
                        proj_kind = m_exp.group(3)
                        field_kind = m_exp.group(4)
                        exp_mod = base_model.model.layers[l_i].mixer.experts
                        t_cpu = f.get_tensor(k)
                        if proj_kind == "up_proj" and field_kind == "weight":
                            if t_cpu.dtype == torch.float8_e4m3fn:
                                exp_mod.up_proj_fp8[e_i].copy_(t_cpu)
                            else:
                                fmax = float(t_cpu.abs().max().item())
                                s_q = max(fmax / 448.0, 1.0e-12)
                                exp_mod.up_scale[e_i].fill_(s_q)
                                exp_mod.up_proj_fp8[e_i].copy_(
                                    (t_cpu.to(torch.float32) / s_q)
                                    .clamp(-448.0, 448.0)
                                    .to(torch.float8_e4m3fn)
                                )
                            loaded_experts += 1
                        elif proj_kind == "up_proj" and field_kind == "weight_scale":
                            exp_mod.up_scale[e_i].fill_(float(t_cpu.item()))
                        elif proj_kind == "down_proj" and field_kind == "weight":
                            if t_cpu.dtype == torch.float8_e4m3fn:
                                exp_mod.down_proj_fp8[e_i].copy_(t_cpu)
                            else:
                                fmax = float(t_cpu.abs().max().item())
                                s_q = max(fmax / 448.0, 1.0e-12)
                                exp_mod.down_scale[e_i].fill_(s_q)
                                exp_mod.down_proj_fp8[e_i].copy_(
                                    (t_cpu.to(torch.float32) / s_q)
                                    .clamp(-448.0, 448.0)
                                    .to(torch.float8_e4m3fn)
                                )
                            loaded_experts += 1
                        elif proj_kind == "down_proj" and field_kind == "weight_scale":
                            exp_mod.down_scale[e_i].fill_(float(t_cpu.item()))
                        continue

                    if k.endswith(".weight_scale"):
                        continue

                    target_key = "model." + k[len("backbone.") :] if k.startswith("backbone.") else k
                    scale_key = k + "_scale"
                    t_cpu = f.get_tensor(k)
                    if scale_key in weight_map:
                        scale_shard = weight_map[scale_key]
                        if scale_shard == shard_file:
                            s_val = float(f.get_tensor(scale_key).item())
                        else:
                            with safe_open(str(model_path / scale_shard), framework="pt", device="cpu") as fs:
                                s_val = float(fs.get_tensor(scale_key).item())
                        t_bf16 = t_cpu.to(torch.bfloat16) * s_val
                    else:
                        t_bf16 = t_cpu

                    mod_path, attr_name = target_key.rsplit(".", 1)
                    target_param = getattr(base_model.get_submodule(mod_path), attr_name)
                    target_param.data.copy_(t_bf16.to(dtype=target_param.dtype, device=target_param.device))
                    loaded_params += 1

    for p in base_model.parameters():
        p.requires_grad_(False)

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    default_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
    peft_model = get_peft_model(
        base_model,
        LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            target_modules=list(target_modules) if target_modules else default_targets,
            task_type="CAUSAL_LM",
        ),
    )
    if n_devs > 1:
        peft_model.base_model.model = dispatch_model(peft_model.base_model.model, device_map=device_map)

    allocated_gib = {
        dev: round(torch.cuda.memory_allocated(dev) / (1024**3), 2) for dev in resolved_devices
    }
    info = {
        "load_seconds": round(time.perf_counter() - t0, 2),
        "loaded_dense_tensors": loaded_params,
        "loaded_fp8_expert_matrices": loaded_experts,
        "trainable_parameters": sum(p.numel() for p in peft_model.parameters() if p.requires_grad),
        "devices": resolved_devices,
        "allocated_gib_by_device": allocated_gib,
        "total_allocated_gib": round(sum(allocated_gib.values()), 2),
    }
    return peft_model, info


def train_nemotron_lora(
    *,
    model_path: Path,
    train_jsonl: Path | Sequence[Path],
    val_jsonl: Path | Sequence[Path],
    output_dir: Path,
    steps: int = 280,
    grad_accum: int = 8,
    lr: float = 1.2e-4,
    min_lr: float = 1.2e-5,
    warmup_steps: int = 8,
    max_length: int = 16384,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    val_every: int = 70,
    seed: int = 42,
    enable_thinking: bool = True,
    target_modules: Sequence[str] | None = None,
    devices: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fine-tune ``Nemotron-Labs-Cascade-3-30B-A3B`` with Attention + shared-expert BF16 LoRA."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    train_shards, val_shards, train_lines, val_lines = _load_verified_split_snapshot(
        train_jsonl, val_jsonl
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    staging_best_dir = output_dir / f".adapter-best.{run_id}.tmp"
    staging_final_dir = output_dir / f".adapter-final.{run_id}.tmp"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    train_examples, train_dropped = _prepare_action_examples(
        train_shards,
        tokenizer,
        max_length,
        enable_thinking=enable_thinking,
        split="train",
        preloaded_lines=train_lines,
    )
    val_examples, val_dropped = _prepare_action_examples(
        val_shards,
        tokenizer,
        max_length,
        enable_thinking=enable_thinking,
        split="val",
        preloaded_lines=val_lines,
    )
    if not train_examples:
        raise ValueError("sft::train: 0 usable assistant-action examples in train_jsonl.")
    if not val_examples:
        raise ValueError("sft::train: 0 usable assistant-action examples in val_jsonl.")

    print(
        f"[sft::train] Prepared {len(train_examples)} train actions (dropped {train_dropped}) and "
        f"{len(val_examples)} val actions (dropped {val_dropped}). Loading FP8+BF16 model...",
        flush=True,
    )

    model, load_info = load_nemotron_fp8_for_lora(
        model_path,
        devices=devices,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
    )
    print(f"[sft::train] Loaded model: {json.dumps(load_info)}", flush=True)

    dev_in = load_info["devices"][0]
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    def _action_loss(example: dict[str, Any]) -> tuple[torch.Tensor, int]:
        inp = torch.tensor([example["input_ids"]], dtype=torch.long, device=dev_in)
        lbl = torch.tensor([example["labels"]], dtype=torch.long)
        pos = torch.where(lbl[0] != -100)[0]
        p0 = int(pos[0].item())
        n_sup = int(inp.shape[1] - p0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp, use_cache=False, logits_to_keep=n_sup + 1).logits
        targets = lbl[0, p0:].to(logits.device)
        loss = F.cross_entropy(logits[0, :-1].float(), targets)
        return loss, n_sup

    def _eval_val(step_idx: int) -> dict[str, Any]:
        model.eval()
        tot_loss = 0.0
        tot_toks = 0
        t_v = time.perf_counter()
        with torch.no_grad():
            for ex in val_examples:
                l_val, n_tok = _action_loss(ex)
                tot_loss += float(l_val.item()) * n_tok
                tot_toks += n_tok
        model.train()
        return {
            "step": step_idx,
            "val_loss": round(tot_loss / max(tot_toks, 1), 5),
            "val_tokens": tot_toks,
            "elapsed_s": round(time.perf_counter() - t_v, 2),
        }

    history: dict[str, Any] = {
        "model_path": str(model_path),
        "load_info": load_info,
        "train_actions": len(train_examples),
        "val_actions": len(val_examples),
        "steps": [],
        "validations": [],
        "best_val_step": 0,
        "best_val_loss": float("inf"),
    }

    v0 = _eval_val(0)
    history["validations"].append(v0)
    history["best_val_loss"] = v0["val_loss"]
    model.save_pretrained(staging_best_dir)
    print(f"[sft::val step 0] {json.dumps(v0)}", flush=True)

    order: list[int] = []
    cursor = 0

    model.train()
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            cur_lr = lr * (step / max(warmup_steps, 1))
        else:
            prog = (step - warmup_steps) / max(steps - warmup_steps, 1)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        t_s = time.perf_counter()
        step_loss_sum = 0.0
        step_toks = 0

        for _ in range(grad_accum):
            if cursor >= len(order):
                order = rng.permutation(len(train_examples)).tolist()
                cursor = 0
            ex = train_examples[order[cursor]]
            cursor += 1
            loss_i, n_tok = _action_loss(ex)
            (loss_i / grad_accum).backward()
            step_loss_sum += float(loss_i.detach().item())
            step_toks += n_tok

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
        optimizer.step()

        rec = {
            "step": step,
            "train_loss": round(step_loss_sum / grad_accum, 5),
            "grad_norm": round(gnorm, 4),
            "lr": round(cur_lr, 7),
            "supervised_tokens": step_toks,
            "elapsed_s": round(time.perf_counter() - t_s, 2),
        }
        history["steps"].append(rec)
        if step == 1 or step % 5 == 0 or step == steps:
            print(f"[sft::step {step:3d}/{steps}] {json.dumps(rec)}", flush=True)

        if step % val_every == 0 or step == steps:
            vm = _eval_val(step)
            history["validations"].append(vm)
            print(f"[sft::val step {step:3d}] {json.dumps(vm)}", flush=True)
            if vm["val_loss"] < history["best_val_loss"]:
                history["best_val_loss"] = vm["val_loss"]
                history["best_val_step"] = step
                model.save_pretrained(staging_best_dir)

        tmp_log = output_dir / f".training_log.{run_id}.tmp"
        tmp_log.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_log, output_dir / "training_log.json")

    model.save_pretrained(staging_final_dir)
    tokenizer.save_pretrained(staging_best_dir)
    tokenizer.save_pretrained(staging_final_dir)

    for staged_dir, target_dir in (
        (staging_best_dir, output_dir / "adapter-best"),
        (staging_final_dir, output_dir / "adapter-final"),
    ):
        prev_dir = output_dir / f".{target_dir.name}.{run_id}.prev"
        if prev_dir.exists():
            shutil.rmtree(prev_dir)
        if target_dir.exists():
            os.replace(target_dir, prev_dir)
        os.replace(staged_dir, target_dir)
        if prev_dir.exists():
            shutil.rmtree(prev_dir)
    return history


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-leakage synthetic SFT for cuNLS-MDGP.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Generate synthetic polypeptide SFT train/val JSONL.")
    p_col.add_argument("--output", type=Path, required=True)
    p_col.add_argument("--train-episodes", type=int, default=36)
    p_col.add_argument("--val-episodes", type=int, default=8)
    p_col.add_argument(
        "--source", choices=("hybrid", "teacher", "continuation-expert"), default="hybrid"
    )
    p_col.add_argument(
        "--teacher-base-url",
        type=str,
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible chat-completions base URL for teacher rollouts.",
    )
    p_col.add_argument(
        "--teacher-model",
        type=str,
        default=None,
        help="Model identifier served at --teacher-base-url (required when --source is teacher/hybrid).",
    )
    p_col.add_argument("--teacher-api-key", type=str, default=None)
    p_col.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=True)
    p_col.add_argument("--disable-thinking", dest="enable_thinking", action="store_false")
    p_col.add_argument("--workers", type=int, default=4)
    p_col.add_argument("--device", type=str, default="cuda:0")

    p_trn = sub.add_parser("train", help="Train BF16 Attention + shared-expert LoRA on Nemotron Cascade 3.")
    p_trn.add_argument("--model", type=Path, required=True)
    p_trn.add_argument("--train-data", type=Path, nargs="+", required=True, help="One or more train JSONL shard files (or directory).")
    p_trn.add_argument("--val-data", type=Path, nargs="+", required=True, help="One or more validation JSONL files (or directory).")
    p_trn.add_argument("--output", type=Path, required=True)
    p_trn.add_argument("--steps", type=int, default=280)
    p_trn.add_argument("--grad-accum", type=int, default=8)
    p_trn.add_argument("--lr", type=float, default=1.2e-4)
    p_trn.add_argument("--max-length", type=int, default=16384)
    p_trn.add_argument("--lora-rank", type=int, default=16)
    p_trn.add_argument("--lora-alpha", type=int, default=32)
    p_trn.add_argument("--val-every", type=int, default=70)
    p_trn.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=True)
    p_trn.add_argument("--disable-thinking", dest="enable_thinking", action="store_false")
    p_trn.add_argument(
        "--target-modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
    )
    p_trn.add_argument(
        "--devices",
        nargs="+",
        default=["auto"],
        help=(
            "CUDA device(s) for frozen FP8 weights and LoRA adapters "
            "(default: 'auto' uses a single GPU when >=44 GiB VRAM is available, "
            "or partitions layers across visible CUDA devices)."
        ),
    )

    args = parser.parse_args(argv)
    if args.cmd == "collect":
        collect_synthetic_sft_dataset(
            args.output,
            num_train_episodes=args.train_episodes,
            num_val_episodes=args.val_episodes,
            source=args.source,
            teacher_base_url=args.teacher_base_url,
            teacher_model=args.teacher_model,
            teacher_api_key=args.teacher_api_key,
            enable_thinking=args.enable_thinking,
            workers=args.workers,
            device=args.device,
        )
        return 0

    train_nemotron_lora(
        model_path=args.model,
        train_jsonl=args.train_data,
        val_jsonl=args.val_data,
        output_dir=args.output,
        steps=args.steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_length=args.max_length,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        val_every=args.val_every,
        enable_thinking=args.enable_thinking,
        target_modules=args.target_modules,
        devices=args.devices,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
