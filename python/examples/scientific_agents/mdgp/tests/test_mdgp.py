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
    assert np.array_equal(reloaded.edges, inst.edges)
    assert np.array_equal(reloaded.is_predecessor_edge, inst.is_predecessor_edge)
    assert np.allclose(reloaded.bounds[:, 0], inst.bounds[:, 0], atol=1.0e-6)
    finite_hi = np.isfinite(inst.bounds[:, 1])
    assert np.array_equal(np.isfinite(reloaded.bounds[:, 1]), finite_hi)
    assert np.allclose(reloaded.bounds[finite_hi, 1], inst.bounds[finite_hi, 1], atol=1.0e-6)
    _, _, _, _, refs_orig = build_torsion_problem(inst, coords_gt[None, :, :])
    _, _, _, _, refs_reload = build_torsion_problem(reloaded, coords_gt[None, :, :])
    assert refs_reload["active_edges"] == refs_orig["active_edges"]

    # Zero-width synthetic torsions normalize sampled dihedrals cleanly across seeds
    for z_seed in (3, 17, 42, 108):
        inst_z, coords_z = make_synthetic_mdgp_instance(
            n_residues=8, seed=z_seed, fold_family="globular_coil", torsion_width_deg=0.0
        )
        assert evaluate_conformation(coords_z, inst_z)["strict_pass"] is True

    for sub in sorted((data_root / "synthetic_proteins").iterdir()):
        if sub.is_dir():
            loaded_ex = load_mdgp_instance(sub)
            assert loaded_ex.n_atoms >= 90

    # filter_sft_episode rejects both MDGP-30 and documented OOD benchmark PDBs (bare & _HC1)
    for forbidden_id in ("1EZA", "1F40", "1JWE", "1E8L", "1F40_HC1", "1N9U"):
        with pytest.raises(ValueError, match="forbidden"):
            filter_sft_episode(
                instance_name=forbidden_id,
                n_atoms=647,
                n_residues=129,
                outcome={"strict_pass": True, "mde": 0.0, "lde": 0.0},
                raw_messages=[],
                tool_schemas=[],
            )


def test_torsion_problem_retains_third_predecessor_edges():
    """Stage B torsion problem must retain active (p3, v) edges while dropping NeRF-fixed (p1, p2) edges."""
    inst, coords_gt = make_synthetic_mdgp_instance(n_residues=10, seed=19)
    _, _, _, _, refs = build_torsion_problem(inst, coords_gt[None, :, :])
    eu = inst.edges[:, 0]
    ev = inst.edges[:, 1]
    p1_or_p2 = (
        ((ev >= 1) & (eu == inst.predecessors[ev, 0]))
        | ((ev >= 2) & (eu == inst.predecessors[ev, 1]))
        | inst.rigid_edge_mask
    )
    p3_active = (
        (ev >= 3)
        & (eu == inst.predecessors[ev, 2])
        & ~inst.rigid_edge_mask
        & np.any(inst.edge_kinematic_sign != 0, axis=1)
    )
    assert np.any(p3_active), "Expected active (p3, v) interval restraints on synthetic instance"
    expected_all = (~p1_or_p2) & np.any(inst.edge_kinematic_sign != 0, axis=1)
    assert refs["active_edges"] == int(np.sum(expected_all))


def test_submit_conformation_no_leakage_and_post_done_rejection():
    """Submission tool must strip private pass flags and reject calls once episode is closed."""
    inst, coords_gt = make_synthetic_mdgp_instance(n_residues=10, seed=29)
    harness = MDGPHarness(inst, max_submissions=3)
    samp = harness.execute("sample_conformations", {"mode": "constructive", "count": 8})
    bad_cid = samp["best_candidate_id"]
    # Inject exact ground-truth candidate alongside an unrefined candidate
    good_cid = "cand-gt"
    harness.candidates[good_cid] = {
        "coords": coords_gt.copy(),
        "stage": "torsion",
        "eval": evaluate_conformation(coords_gt, inst),
    }

    pub_res = harness.execute("submit_conformation", {"candidate_id": good_cid})
    for forbidden_key in ("official_pass", "joint_distance_pass", "strict_pass"):
        assert forbidden_key not in pub_res
    assert pub_res["done"] is True
    assert harness.episode_outcome()["strict_pass"] is True
    assert harness.episode_outcome()["selected_candidate_id"] == good_cid

    # Second submission in the same turn (even with budget remaining) must be rejected and preserve good_cid
    late_res = harness.execute("submit_conformation", {"candidate_id": bad_cid})
    assert late_res["rejected"] is True
    assert late_res["done"] is True
    assert len(harness.submissions) == 1
    assert harness.episode_outcome()["selected_candidate_id"] == good_cid
    assert harness.episode_outcome()["strict_pass"] is True


def test_official_and_strict_grading_gates():
    """Verify official_pass and strict_pass match documented stereochemistry + MDE/LDE gates."""
    from dataclasses import replace

    inst, coords_gt = make_synthetic_mdgp_instance(n_residues=12, seed=41)
    # 1. Mirror reflection preserves all pairwise distances (MDE=0, LDE=0) but flips chirality:
    #    both official_pass and strict_pass must be False!
    mirrored = coords_gt.copy()
    mirrored[:, 0] *= -1.0
    ev_mirror = evaluate_conformation(mirrored, inst)
    assert ev_mirror["mde"] < 1.0e-12
    assert ev_mirror["stereochemical_valid"] is False
    assert ev_mirror["official_pass"] is False
    assert ev_mirror["strict_pass"] is False

    # 2. Perturb non-predecessor upper bounds slightly on valid NeRF geometry so 1e-4 < MDE <= 1e-3 and LDE <= 1e-2:
    #    official_pass must be True while strict_pass must be False!
    nonpred = np.flatnonzero(~inst.is_predecessor_edge)
    dists_gt = np.linalg.norm(
        coords_gt[inst.edges[:, 0]] - coords_gt[inst.edges[:, 1]], axis=1
    )
    tweaked_bounds = inst.bounds.copy()
    # Give every non-predecessor edge a tiny 0.08% relative violation (LDE = 8e-4 <= 1e-2)
    # chosen on enough edges so MDE lands around ~4e-4 (in (1e-4, 1e-3]).
    for e_i in nonpred:
        d_e = dists_gt[e_i]
        tweaked_bounds[e_i, 0] = d_e / (1.0 - 8.0e-4)
        tweaked_bounds[e_i, 1] = d_e * 1.05
    inst_mid = replace(inst, bounds=tweaked_bounds)
    ev_mid = evaluate_conformation(coords_gt, inst_mid)
    assert ev_mid["stereochemical_valid"] is True
    assert 1.0e-4 < ev_mid["mde"] <= 1.0e-3
    assert ev_mid["lde"] <= 1.0e-2
    assert ev_mid["official_pass"] is True
    assert ev_mid["strict_pass"] is False

    # 3. Single-edge 0.5% violation with MDE > 1e-3 would not happen on 1 edge, so test MDE > 1e-3 with LDE <= 1e-2:
    tweaked_bounds2 = inst.bounds.copy()
    for e_i in nonpred:
        d_e = dists_gt[e_i]
        tweaked_bounds2[e_i, 0] = d_e / (1.0 - 5.0e-3)
        tweaked_bounds2[e_i, 1] = d_e * 1.05
    inst_hi_mde = replace(inst, bounds=tweaked_bounds2)
    ev_hi_mde = evaluate_conformation(coords_gt, inst_hi_mde)
    assert ev_hi_mde["lde"] <= 1.0e-2
    assert ev_hi_mde["mde"] > 1.0e-3
    assert ev_hi_mde["official_pass"] is False


def test_filter_sft_episode_handles_malformed_json_gracefully():
    """Malformed tool call arguments or tool payloads must return None without raising."""
    from cunls_mdgp.sft import filter_sft_episode

    outcome_ok = {"strict_pass": True, "mde": 1.0e-6, "lde": 5.0e-6}
    for bad_args in ("{malformed_json", "[1, 2, 3]", "42"):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "solve"},
            {
                "role": "assistant",
                "reasoning_content": "Sampling initial constructive conformations to assess fold strain.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "sample_conformations", "arguments": bad_args},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "sample_conformations", "content": "{}"},
        ]
        assert (
            filter_sft_episode(
                instance_name="SYNTH_TEST_40",
                n_atoms=160,
                n_residues=32,
                outcome=outcome_ok,
                raw_messages=msgs,
                tool_schemas=tools(),
                enable_thinking=True,
            )
            is None
        )


def test_disjoint_sft_splits_and_directory_resolution(tmp_path):
    """Verify split-aware shard expansion, disjoint train/val verification, and SFT flag hygiene."""
    import json
    from pathlib import Path

    from cunls_mdgp.sft import (
        _assert_disjoint_train_val_shards,
        _resolve_jsonl_shards,
        collect_synthetic_sft_dataset,
    )

    sft_dir = Path(__file__).resolve().parent.parent / "data" / "sft_dataset"
    tr_resolved = _resolve_jsonl_shards(sft_dir, split="train")
    va_resolved = _resolve_jsonl_shards(sft_dir, split="val")
    assert [p.name for p in tr_resolved] == [
        "train_part1.jsonl",
        "train_part2.jsonl",
        "train_part3.jsonl",
    ]
    assert [p.name for p in va_resolved] == ["val.jsonl"]

    # Bundled SFT dataset must pass full train/val file + instance disjointness + zero flag leakage
    tr_s, va_s = _assert_disjoint_train_val_shards(sft_dir, sft_dir)
    assert len(tr_s) == 3 and len(va_s) == 1
    for sf in [*tr_s, *va_s]:
        for line in sf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for i_m, m in enumerate(row["messages"]):
                if m.get("role") == "tool" and m.get("name") == "submit_conformation":
                    payload = json.loads(m["content"])
                    for leak_k in ("official_pass", "joint_distance_pass", "strict_pass"):
                        assert leak_k not in payload
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    tcalls = m["tool_calls"]
                    tslice = []
                    j_m = i_m + 1
                    while j_m < len(row["messages"]) and row["messages"][j_m].get("role") == "tool":
                        tslice.append(row["messages"][j_m])
                        j_m += 1
                    assert len(tslice) == len(tcalls)
                    for tc_m, tm_m in zip(tcalls, tslice):
                        assert tm_m.get("tool_call_id") == tc_m.get("id")
                        if tc_m["function"]["name"] == "solve_cartesian_stage":
                            a_m = json.loads(tc_m["function"]["arguments"])
                            out_m = json.loads(tm_m["content"])
                            assert int(out_m["solver"]["iterations"]) <= int(
                                a_m.get("max_iterations", 220)
                            )

    # Cross-split file passing, duplicate instance leakage, and torn/mismatched collector manifests fail fast
    with pytest.raises(ValueError, match="validation file"):
        _resolve_jsonl_shards(sft_dir / "val.jsonl", split="train")
    with pytest.raises(ValueError, match="training file"):
        _resolve_jsonl_shards(sft_dir / "train_part1.jsonl", split="val")

    dup_tr = tmp_path / "train_custom.jsonl"
    dup_va = tmp_path / "val_custom.jsonl"
    dup_tr.write_text('{"instance": "SYNTH_DUP_1", "split": "train", "messages": [], "tools": []}\n', encoding="utf-8")
    dup_va.write_text('{"instance": "SYNTH_DUP_1", "split": "validation", "messages": [], "tools": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="instance leakage"):
        _assert_disjoint_train_val_shards(dup_tr, dup_va)

    torn_dir = tmp_path / "torn_collect"
    torn_dir.mkdir()
    (torn_dir / "train.jsonl").write_text('{"instance": "SYNTH_A", "split": "train", "messages": [], "tools": []}\n', encoding="utf-8")
    (torn_dir / "val.jsonl").write_text('{"instance": "SYNTH_B", "split": "validation", "messages": [], "tools": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_manifest.json"):
        _assert_disjoint_train_val_shards(torn_dir, torn_dir)
    (torn_dir / "dataset_manifest.json").write_text(
        '{"generation_id": "gen1", "train_sha256": "deadbeef", "val_sha256": "deadbeef"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        _assert_disjoint_train_val_shards(torn_dir, torn_dir)

    # Teacher/hybrid collection without --teacher-model must fail fast before creating files
    with pytest.raises(ValueError, match="teacher-model"):
        collect_synthetic_sft_dataset(tmp_path / "unused_out", source="teacher", teacher_model=None)


def test_nonfinite_evaluation_and_cost_helper_parity(tmp_path):
    """Non-finite coordinates return full schema & serialize cleanly; _eval_problem_cost matches cuNLS."""
    import json

    import pycunls
    from cunls_mdgp.gpu_solver import _eval_problem_cost, build_cartesian_problem
    from cunls_mdgp.harness import _json_safe

    inst, coords_gt = make_synthetic_mdgp_instance(n_residues=6, seed=13)
    ev_fin = evaluate_conformation(coords_gt, inst)
    nan_coords = np.full_like(coords_gt, np.nan)
    ev_nan = evaluate_conformation(nan_coords, inst)
    assert set(ev_nan.keys()) == set(ev_fin.keys())
    assert ev_nan["finite"] is False

    audit_file = tmp_path / "audit.jsonl"
    harness = MDGPHarness(inst, audit_path=audit_file)
    reg = harness._register_ensemble_and_best_candidate(
        nan_coords[None, :, :], "nan_stage", {"iterations": 0}
    )
    dumped = json.dumps(_json_safe(reg), allow_nan=False)
    parsed = json.loads(dumped)
    assert parsed["best_candidate"]["mde"] is None
    assert parsed["ensemble_median_mde"] is None
    sub_nan = harness.execute("submit_conformation", {"candidate_id": reg["best_candidate_id"]})
    assert sub_nan["mde"] is None
    assert audit_file.is_file()

    # Verify _eval_problem_cost matches MinimizerResult.initial_cost across L2, Huber, Cauchy, Trivial
    perturbed = coords_gt.copy()
    perturbed[3:, 0] += 0.35
    stream = pycunls.CudaStream()
    for loss_name in ("l2", "huber", "cauchy", "trivial"):
        prob, _coords_wp, _refs = build_cartesian_problem(
            inst, perturbed[None, :, :], loss=loss_name, loss_scale=0.05
        )
        helper_cost = _eval_problem_cost(prob, stream, loss_name, 0.05)
        opts = pycunls.LevenbergMarquardtMinimizerOptions()
        opts.base_options.max_num_iterations = 1
        solver_initial_cost = float(
            pycunls.LevenbergMarquardtMinimizer(opts).minimize(stream, prob).initial_cost
        )
        assert np.isclose(helper_cost, solver_initial_cost, rtol=1.0e-5, atol=1.0e-7), (
            f"loss={loss_name}: helper={helper_cost} vs solver={solver_initial_cost}"
        )
