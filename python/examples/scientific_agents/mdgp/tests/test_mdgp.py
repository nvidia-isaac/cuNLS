# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and GPU solver tests for ``cunls_mdgp`` (self-contained, zero external files required)."""

from __future__ import annotations

import numpy as np
import pycunls
import pytest
from cunls_mdgp.evaluate import _validate_endpoint_security, run_fixed_workflow_episode
from cunls_mdgp.gpu_solver import (
    build_cartesian_problem,
    build_torsion_problem,
    sample_constructive_conformations,
)
from cunls_mdgp.harness import MDGPHarness, normalize_arguments, tools
from cunls_mdgp.kinematics import evaluate_conformation, project_to_nerf
from cunls_mdgp.synthetic import make_synthetic_mdgp_instance


def test_synthetic_instance_ground_truth_strict_pass():
    inst, coords_gt = make_synthetic_mdgp_instance(n_residues=14, seed=7)
    ev = evaluate_conformation(coords_gt, inst)
    assert ev["strict_pass"] is True
    assert ev["mde"] < 1.0e-12
    assert ev["lde"] < 1.0e-12
    proj, _ = project_to_nerf(coords_gt, inst)
    assert np.max(np.abs(proj - coords_gt)) < 1.0e-11


def test_analytic_jacobians_cartesian_and_torsion():
    inst, coords_gt = make_synthetic_mdgp_instance(n_residues=10, seed=19)
    # Collapse inequality intervals to smooth equalities (lo == hi, widths == 0) so every
    # 2-atom edge, 4-atom Blondel-Karplus dihedral, and NeRF lever-arm derivative is C^inf
    # smooth everywhere without piecewise-linear hinge kinks at r == lo / r == hi.
    from dataclasses import replace

    mid_bounds = 0.5 * (
        inst.bounds[:, 0] + np.where(np.isfinite(inst.bounds[:, 1]), inst.bounds[:, 1], inst.bounds[:, 0])
    )
    inst_smooth_cart = replace(
        inst,
        bounds=np.stack([mid_bounds, mid_bounds], axis=1),
        torsion_widths_deg=np.zeros_like(inst.torsion_widths_deg),
        is_vdw_edge=np.zeros_like(inst.is_vdw_edge),
    )
    inst_smooth_tors = replace(
        inst,
        bounds=np.stack([mid_bounds, mid_bounds], axis=1),
        is_vdw_edge=np.zeros_like(inst.is_vdw_edge),
    )

    rng = np.random.default_rng(7)
    pert = np.stack([coords_gt * 1.15, coords_gt * 0.85], axis=0) + rng.normal(0.0, 0.15, size=(2,) + coords_gt.shape)
    pert[:, :3, :] = inst_smooth_cart.base_triangle[None, :, :]

    prob_c, _, _ = build_cartesian_problem(inst_smooth_cart, pert, dihedral_weight=1.0)
    assert pycunls.diagnose(prob_c) == []
    for jc in pycunls.check_jacobians(prob_c):
        assert jc.ok, f"Cartesian Jacobian check failed: {jc}"

    coords0, _, _ = sample_constructive_conformations(inst, num_starts=2, seed=5)
    prob_t, _, _, _, _ = build_torsion_problem(inst_smooth_tors, coords0)
    assert pycunls.diagnose(prob_t) == []
    for jc in pycunls.check_jacobians(prob_t):
        assert jc.ok, f"Torsion Jacobian check failed: {jc}"


def test_harness_strict_submission_contract_and_no_leakage():
    inst, _ = make_synthetic_mdgp_instance(n_residues=12, seed=23)
    harness = MDGPHarness(inst, max_submissions=2)

    # Un-submitted episode must fail
    assert harness.episode_outcome()["submitted"] is False
    assert harness.episode_outcome()["official_pass"] is False
    assert harness.episode_outcome()["strict_pass"] is False

    # Inspect candidate must never leak benchmark pass flags
    samp = harness.execute("sample_conformations", {"mode": "constructive", "count": 8})
    insp = harness.execute("inspect_candidate", {"candidate_id": samp["best_candidate_id"]})
    assert "official_pass" not in insp["metrics"]
    assert "strict_pass" not in insp["metrics"]

    # XML tool-call parsers (e.g. qwen3_coder) emit "None" / "null" strings for union types
    cart = harness.execute(
        "solve_cartesian_stage",
        {"source_id": samp["ensemble_id"], "max_seq_sep": "None", "max_iterations": 15},
    )
    assert "error" not in cart
    tors = harness.execute(
        "solve_torsion_stage",
        {"source_id": cart["ensemble_id"], "top_k": 2, "flip_atoms": "None", "max_inner_iterations": 12},
    )
    assert "error" not in tors

    # Reject non-finite JSON arguments
    with pytest.raises(ValueError):
        normalize_arguments("solve_cartesian_stage", '{"source_id": "ens-1", "pred_weight": NaN}')

    assert len(tools()) == 7


def test_endpoint_security_validation():
    _validate_endpoint_security("http://127.0.0.1:8000/v1", "token-local")
    _validate_endpoint_security("https://api.example.com/v1", "sk-test-secret")
    with pytest.raises(ValueError):
        _validate_endpoint_security("http://example.com/v1", "token-local")
    with pytest.raises(ValueError):
        _validate_endpoint_security("http://127.0.0.1:8000/v1", "sk-real-secret")


def test_end_to_end_fixed_workflow_solves_synthetic_protein():
    inst, _ = make_synthetic_mdgp_instance(n_residues=16, seed=31)
    rec = run_fixed_workflow_episode(inst)
    assert rec["submitted"] is True
    assert rec["strict_pass"] is True
    assert rec["mde"] < 1.0e-4
    assert rec["lde"] < 1.0e-2


def test_robust_losses_and_sft_zero_leakage_guard(tmp_path):
    from cunls_mdgp.gpu_solver import solve_cartesian_batch
    from cunls_mdgp.sft import MDGP_BENCHMARK_PDB_IDS, _prepare_action_examples

    assert len(MDGP_BENCHMARK_PDB_IDS) == 30
    assert {"2VB5", "1A66", "1JCU", "1AP8", "1EZA", "1AH2"} <= MDGP_BENCHMARK_PDB_IDS

    inst, _ = make_synthetic_mdgp_instance(n_residues=8, seed=101)
    assert inst.name not in MDGP_BENCHMARK_PDB_IDS
    coords0, _, _ = sample_constructive_conformations(inst, num_starts=4, seed=3)
    for loss_name in ("huber", "cauchy"):
        res = solve_cartesian_batch(inst, coords0, loss=loss_name, max_iterations=15)
        assert np.all(np.isfinite(res.coords))

    bad_jsonl = tmp_path / "leaked.jsonl"
    bad_jsonl.write_text('{"instance": "2VB5", "messages": [], "tools": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="benchmark PDB ID 2VB5"):
        _prepare_action_examples(bad_jsonl, tokenizer=None, max_length=4096)


def test_wide_coupled_torsion_solve():
    """Verify full coupled >100-torsion NeRF solve via BlockSparseCholesky."""
    from cunls_mdgp.gpu_solver import solve_torsion_batch

    inst, coords_gt = make_synthetic_mdgp_instance(n_residues=52, seed=404)
    assert len(inst.variable_atoms) > 100
    prob_t, _, _, _, _ = build_torsion_problem(inst, coords_gt[None, :, :])
    assert pycunls.diagnose(prob_t) == []

    coords0, _, _ = sample_constructive_conformations(inst, num_starts=2, seed=11)
    res = solve_torsion_batch(inst, coords0, max_inner_iterations=25)
    assert res.final_cost <= res.initial_cost
    assert np.all(np.isfinite(res.coords))


def test_sample_sft_trajectories_schema_and_device_resolver():
    """Verify bundled sample_sft_trajectories.jsonl schema, zero PDB overlap, and device resolver."""
    import json
    from pathlib import Path

    from cunls_mdgp.sft import MDGP_BENCHMARK_PDB_IDS, _resolve_training_devices

    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_sft_trajectories.jsonl"
    assert sample_path.is_file()
    rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 4
    has_dagger = False
    for r in rows:
        assert r["instance"] not in MDGP_BENCHMARK_PDB_IDS
        assert r["instance"].startswith("SYNTH_")
        assert r["strict_pass"] is True
        assert len(r["target_assistant_indices"]) >= 1
        if r["target_assistant_indices"][0] > 2:
            has_dagger = True
        for a_idx in r["target_assistant_indices"]:
            assert r["messages"][a_idx]["role"] == "assistant"
            assert r["messages"][a_idx].get("tool_calls")
    assert has_dagger, "Expected at least one DAGGER recovery trajectory in sample JSONL"
    assert _resolve_training_devices(["cuda:0"]) == ["cuda:0"]


def test_bundled_sft_shards_and_synthetic_protein_export(tmp_path):
    """Verify <5 MB SFT shards, synthetic_proteins round-trip, and filter_sft_episode."""
    import json
    from pathlib import Path

    from cunls_mdgp import (
        evaluate_conformation,
        filter_sft_episode,
        load_mdgp_instance,
        save_mdgp_instance,
    )
    from cunls_mdgp.sft import ALL_FORBIDDEN_EVAL_PDB_IDS

    data_root = Path(__file__).resolve().parent.parent / "data"
    sft_dir = data_root / "sft_dataset"
    train_shards = sorted(sft_dir.glob("train_part*.jsonl"))
    val_file = sft_dir / "val.jsonl"
    assert len(train_shards) == 3 and val_file.is_file()

    total_train = 0
    for sf in [*train_shards, val_file]:
        assert sf.stat().st_size < 5 * 1024 * 1024, f"{sf.name} exceeds 5 MiB!"
        rows = [
            json.loads(line) for line in sf.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        for r in rows:
            assert r["instance"] not in ALL_FORBIDDEN_EVAL_PDB_IDS
            assert r["strict_pass"] is True
        if sf != val_file:
            total_train += len(rows)
    assert total_train == 397

    # Round-trip save_mdgp_instance -> load_mdgp_instance + bundled synthetic_proteins check
    inst, coords_gt = make_synthetic_mdgp_instance(n_residues=10, seed=77, all_pairs_vdw=True)
    saved_dir = save_mdgp_instance(inst, tmp_path)
    reloaded = load_mdgp_instance(saved_dir)
    assert evaluate_conformation(coords_gt, reloaded)["strict_pass"] is True
    for sub in sorted((data_root / "synthetic_proteins").iterdir()):
        if sub.is_dir():
            loaded_ex = load_mdgp_instance(sub)
            assert loaded_ex.n_atoms >= 90

    # filter_sft_episode rejects benchmark PDBs
    with pytest.raises(ValueError, match="forbidden"):
        filter_sft_episode(
            instance_name="1EZA",
            n_atoms=1297,
            n_residues=259,
            outcome={"strict_pass": True, "mde": 0.0, "lde": 0.0},
            raw_messages=[],
            tool_schemas=[],
        )
