# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and GPU numerical tests for the cuNLS-Stargazer harness."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pycunls
from cunls_stargazer.gpu_solver import RVBatchSolver, RVSolverPool, verify_gpu_solver
from cunls_stargazer.harness import (
    StargazerHarness,
    equivalent_candidates,
    public_feedback,
    public_observation,
    tools,
)
from cunls_stargazer.kepler import (
    ECC_MAX,
    decode_planets,
    eccentric_disk,
    encode_planet,
    initialize_state,
    statistics,
    value_jacobian,
)


def _mock_environment(max_steps: int = 3) -> SimpleNamespace:
    rng = np.random.default_rng(7)
    t = np.sort(rng.uniform(0.5, 95.0, size=48))
    inst_idx = np.arange(len(t)) % 2
    q = np.array(encode_planet(12.4, 9.5, 0.18, 0.8, 1.1) + [4.0, -2.5], dtype=float)
    clean_y, _ = value_jacobian(q, t, inst_idx, 1, 2, float(t[0]))
    noisy_y = clean_y + rng.normal(0.0, 0.8, size=len(t))
    obs = {
        "times_days": t.tolist(),
        "rvs_ms": noisy_y.tolist(),
        "sigmas_ms": [0.8] * len(t),
        "instruments": ["HARPS" if i == 0 else "HIRES" for i in inst_idx],
        "meta": {
            "star_mass_sun": 0.96,
            "hidden_generator_seed": 99999,
            "truth_planets": [{"P_days": 12.4}],
        },
    }
    return SimpleNamespace(max_steps=max_steps, reset=lambda: (copy.deepcopy(obs), {}))


def test_eccentric_disk_is_smooth_at_origin_and_bounded():
    hk0, jac0 = eccentric_disk(0.0, 0.0)
    np.testing.assert_allclose(hk0, [0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(jac0, ECC_MAX * np.eye(2), atol=1e-12)

    eps = 1e-7
    hk_p, _ = eccentric_disk(eps, -0.5 * eps)
    hk_m, _ = eccentric_disk(-eps, 0.5 * eps)
    fd = (hk_p - hk_m) / (2.0 * eps)
    np.testing.assert_allclose(fd, jac0 @ np.array([1.0, -0.5]), rtol=1e-5, atol=1e-8)

    hk_far, _ = eccentric_disk(25.0, -30.0)
    assert np.hypot(*hk_far) <= ECC_MAX


def test_warp_gpu_jacobian_matches_finite_differences_and_float64_reference():
    t = np.linspace(0.0, 28.0, 40)
    inst = np.arange(len(t)) % 2
    sigma = np.full(len(t), 1.25)
    q = np.array(
        encode_planet(7.9, 11.2, 0.24, 0.65, 1.3)
        + encode_planet(21.5, 5.4, 0.11, 2.10, 0.4)
        + [3.2, -1.7],
        dtype=float,
    )
    ref_pred, ref_jac = value_jacobian(q, t, inst, 2, 2, float(t[0]))
    solver = RVBatchSolver(np.array([q]), t, ref_pred, sigma, inst, 2, 2, float(t[0]))

    checks = pycunls.check_jacobians(solver.problem, solver.stream, step=1e-3, tolerance=0.03)
    assert checks and all(c.ok for c in checks), [c.relative_error for c in checks]

    eval_report = pycunls.evaluate(solver.problem, solver.stream).to_dict()
    assert eval_report["all_finite"]
    assert eval_report["total_cost"] < 1e-7


def test_partitioned_multistart_solver_matches_independent_solves_and_recovers_orbit():
    qual = verify_gpu_solver(device=0)
    assert qual["passed"]

    t = np.linspace(0.0, 45.0, 50)
    inst = np.zeros(len(t), dtype=int)
    truth = np.array(encode_planet(11.3, 8.0, 0.22, 0.7, 0.4) + [2.0], dtype=float)
    y = value_jacobian(truth, t, inst, 1, 1, 0.0)[0]

    s0 = initialize_state([11.1], t, y, np.ones(len(t)), inst, 1, 0.0)
    s1 = s0.copy()
    s1[0] += 0.02
    s1[2:4] = [0.15, -0.10]
    starts = np.stack([s0, s1])

    shared = RVBatchSolver(starts, t, y, np.ones(len(t)), inst, 1, 1, 0.0)
    joint_out, info = shared.solve()
    assert len(info["restart_termination_reasons"]) == 2

    separate_out = []
    for row in starts:
        single = RVBatchSolver(row[None, :], t, y, np.ones(len(t)), inst, 1, 1, 0.0)
        vals, _ = single.solve()
        separate_out.append(vals[0])

    for solved in list(joint_out) + separate_out:
        pred = value_jacobian(solved, t, inst, 1, 1, 0.0)[0]
        assert float(np.mean((pred - y) ** 2)) < 1e-4


def test_public_harness_ledger_safety_and_duplicate_submission_blocking():
    env = _mock_environment(max_steps=3)
    calls = []

    def fake_executor(payload, environment, obs, max_planets):
        calls.append(payload)
        raw_feedback = {
            "success": False,
            "success_details": {"ok_rms": True, "count_term": -0.25},
            "components": {"rms": 1.0, "count": -0.25},
            "matching": {"score": 0.42, "assignment": {"pairs": [[0, 0, 0.1]]}},
        }
        return json.dumps(raw_feedback), obs, 0.0, len(calls) >= environment.max_steps, raw_feedback

    from cunls_stargazer.harness import SafeSubmissionFeedback

    feedback = SafeSubmissionFeedback(executor=fake_executor)
    pool = RVSolverPool(device=0)
    harness = StargazerHarness(env, solver_pool=pool, submission_executor=feedback)

    # 1. Public observation strips hidden metadata and anonymizes spectrograph labels
    pub = harness.step("get_rv_observations", {})
    assert "hidden_generator_seed" not in json.dumps(pub)
    assert "truth_planets" not in json.dumps(pub)
    assert set(pub["instruments"]) == {"instrument_0", "instrument_1"}

    # 2. Pre-saved null baseline requires zero GPU calls
    assert harness.fitter.gpu_calls == 0
    ledger0 = harness.step("compare_rv_candidates", {})
    assert ledger0["candidates"][0]["fit_id"] == "public-null-0"

    # 3. Periodogram + GPU candidate fit populate ledger and adequacy guidance
    pgram = harness.step("compute_periodogram", {})
    top_period = pgram["peaks"][0]["period_days"]
    fit_resp = harness.step(
        "fit_rv_candidates", {"candidates": [{"periods_days": [top_period], "restarts": 8}]}
    )
    assert harness.fitter.gpu_calls == 1
    assert harness.fitter.optimizer_starts == 8
    fit_id = fit_resp["residual_fit_id"]
    assert fit_resp["evidence"]["provisional_adequate_fit_id"] == fit_id

    details = harness.step("get_rv_candidate_details", {"fit_id": fit_id})["candidate"]
    assert abs(details["planets"][0]["P_days"] - 12.4) < 0.15

    # 4. Submission sanitizes truth-side fields and blocks duplicate retries
    sub1 = harness.step("submit_planetary_system", {"fit_id": fit_id})
    assert "assignment" not in json.dumps(sub1)
    assert "count_term" not in json.dumps(sub1)
    assert len(calls) == 1
    assert len(feedback.private_history) == 1

    dup = harness.step("submit_planetary_system", {"fit_id": fit_id})
    assert "error" in dup
    assert harness.duplicate_blocks == 1
    assert len(calls) == 1  # No extra native submission consumed


def test_equivalent_candidates_handles_phase_wrapping_and_aliases():
    a = {"n_planets": 1, "planets": decode_planets(encode_planet(7.0, 5.0, 0.1, 0.3, 0.4) + [0.0], 1)}
    b = copy.deepcopy(a)
    b["planets"][0]["l_rad"] += 2.0 * np.pi
    assert equivalent_candidates(a, b)
    b["planets"][0]["P_days"] *= 2.0
    assert not equivalent_candidates(a, b)


def test_tool_schemas_expose_no_private_or_forced_fields():
    raw = json.dumps(tools())
    for forbidden in ("override_reason", "true_planets", "reference_orbits", "count_term"):
        assert forbidden not in raw
