# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and GPU numerical tests for the cuNLS-Stargazer harness."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pycunls
from cunls_stargazer.evaluate import (
    EpisodeAccountingError,
    EpisodeBudgetExceeded,
    OpenAICompatibleClient,
    _normalize_endpoint_id,
    discover_tasks,
    run_episode,
)
from cunls_stargazer.gpu_solver import RVBatchSolver, RVSolverPool, verify_gpu_solver
from cunls_stargazer.harness import (
    NATIVE_JITTER_FLOOR_MS,
    SafeSubmissionFeedback,
    StargazerHarness,
    equivalent_candidates,
    normalize_arguments,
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
    period_peaks,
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
    return SimpleNamespace(
        max_steps=max_steps,
        reset=lambda: (copy.deepcopy(obs), {}),
        task=SimpleNamespace(config=SimpleNamespace(planets=[SimpleNamespace(P_days=12.4)])),
    )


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

    # Large finite coordinates must not overflow radius**3, outer(z, z), or math.hypot(u, v)
    hk_huge, jac_huge = eccentric_disk(1e103, 0.0)
    assert np.isfinite(hk_huge).all() and np.isfinite(jac_huge).all()
    np.testing.assert_allclose(hk_huge, [ECC_MAX, 0.0], atol=1e-14)
    np.testing.assert_allclose(jac_huge, np.zeros((2, 2)), atol=1e-90)

    hk_diag, jac_diag = eccentric_disk(1.7e308, 1.7e308)
    assert np.isfinite(hk_diag).all() and np.isfinite(jac_diag).all()
    np.testing.assert_allclose(hk_diag, [ECC_MAX / np.sqrt(2.0), ECC_MAX / np.sqrt(2.0)], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(jac_diag, np.zeros((2, 2)), atol=1e-90)


def test_period_peaks_respects_bounds_and_endpoint_maxima(monkeypatch):
    # 1.05-day baseline with [0.5, 2.1] bounds where Astropy rounds Nf up past maximum_frequency
    t_short = np.linspace(0.0, 1.05, 24)
    y_short = np.cos(2.0 * np.pi * t_short / 0.494)
    s_short = np.full_like(t_short, 0.1)
    inst_short = np.zeros(len(t_short), dtype=int)
    peaks = period_peaks(t_short, y_short, s_short, inst_short, min_period=0.5, max_period=2.1)
    assert peaks
    assert all(0.5 <= p["period_days"] <= 2.1 for p in peaks)

    # Endpoint maximum at index 0 must not be suppressed by a larger opposite endpoint at index -1,
    # and max_period=49.0 (where 1.0 / (1.0 / 49.0) == 49.000000000000007) must not be dropped.
    import astropy.timeseries

    class FakeLS:
        def __init__(self, *args, **kwargs):
            pass

        def autopower(self, minimum_frequency, maximum_frequency, samples_per_peak=8):
            freqs = np.linspace(minimum_frequency, maximum_frequency, 4)
            powers = np.array([0.90, 0.10, 0.20, 0.95], dtype=float)
            return freqs, powers

    monkeypatch.setattr(astropy.timeseries, "LombScargle", FakeLS)
    end_peaks = period_peaks(
        np.linspace(0.0, 20.0, 16),
        np.zeros(16),
        np.ones(16),
        np.zeros(16, dtype=int),
        min_period=1.0,
        max_period=49.0,
    )
    returned_periods = [p["period_days"] for p in end_peaks]
    assert all(1.0 <= p <= 49.0 for p in returned_periods)
    assert any(abs(p - 1.0) < 1e-12 for p in returned_periods)
    assert any(abs(p - 49.0) < 1e-12 for p in returned_periods)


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
    ref_pred, _ = value_jacobian(q, t, inst, 2, 2, float(t[0]))
    solver = RVBatchSolver(np.array([q]), t, ref_pred, sigma, inst, 2, 2, float(t[0]))

    checks = pycunls.check_jacobians(solver.problem, solver.stream, step=1e-3, tolerance=0.03)
    assert checks and all(c.ok for c in checks), [c.relative_error for c in checks]

    eval_report = pycunls.evaluate(solver.problem, solver.stream).to_dict()
    assert eval_report["all_finite"]
    assert eval_report["total_cost"] < 1e-7

    # Out-of-range instrument indices and shape mismatches must fail before GPU upload
    with pytest.raises(ValueError, match="instrument index out of range"):
        RVBatchSolver(np.array([q[:6]]), t, ref_pred, sigma, np.ones(len(t), dtype=int), 1, 1, 0.0)
    with pytest.raises(ValueError, match="matching shapes"):
        RVBatchSolver(np.array([q[:6]]), t, ref_pred[:-1], sigma, np.zeros(len(t), dtype=int), 1, 1, 0.0)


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

    # Paired independence check using restarts in distinct local basins that converge to distinguishable states
    basin_a = initialize_state([11.1], t, y, np.ones(len(t)), inst, 1, 0.0)
    basin_b = initialize_state([3.15], t, y, np.ones(len(t)), inst, 1, 0.0)
    basin_b[2:4] = [0.35, -0.25]
    distinct_starts = np.stack([basin_a, basin_b])

    partitioned_distinct = RVBatchSolver(distinct_starts, t, y, np.ones(len(t)), inst, 1, 1, 0.0)
    part_states, part_info = partitioned_distinct.solve()

    indep_states = []
    indep_reasons = []
    for row in distinct_starts:
        solo = RVBatchSolver(row[None, :], t, y, np.ones(len(t)), inst, 1, 1, 0.0)
        s_val, s_info = solo.solve()
        indep_states.append(s_val[0])
        indep_reasons.append(s_info["restart_termination_reasons"][0])

    assert abs(part_states[0, 0] - part_states[1, 0]) > 0.5  # Genuinely distinct converged basins
    assert part_info["restart_termination_reasons"] == indep_reasons
    # Float32 GPU atomicAdd reduction order can shift saturated (u, v) coordinates near ECC_MAX by ~3e-4
    # while leaving decoded physical orbital parameters and float64 residual costs identical to <1e-4.
    np.testing.assert_allclose(part_states, np.stack(indep_states), rtol=1e-3, atol=1e-3)
    for idx in range(len(distinct_starts)):
        part_orb = decode_planets(part_states[idx], 1)[0]
        indep_orb = decode_planets(indep_states[idx], 1)[0]
        for key in ("P_days", "K_ms", "e", "omega_rad", "l_rad"):
            assert part_orb[key] == pytest.approx(indep_orb[key], rel=2e-4, abs=2e-4)
        part_cost = float(np.mean((value_jacobian(part_states[idx], t, inst, 1, 1, 0.0)[0] - y) ** 2))
        indep_cost = float(np.mean((value_jacobian(indep_states[idx], t, inst, 1, 1, 0.0)[0] - y) ** 2))
        assert part_cost == pytest.approx(indep_cost, rel=1e-4, abs=1e-5)


def test_public_harness_ledger_safety_and_duplicate_submission_blocking():
    env = _mock_environment(max_steps=3)
    calls = []

    def fake_executor(payload, environment, obs, max_planets):
        calls.append(payload)
        raw_feedback = {
            "reward": -0.35,
            "done": len(calls) >= environment.max_steps,
            "success": False,
            "success_details": {
                "ok_rms": True,
                "ok_delta_bic": True,
                "ok_match": False,
                "ok_count": False,
                "match_score": 0.42,
                "count_term": -0.25,
            },
            "components": {"likelihood": -1.2, "delta_bic": 4.5, "neg_rms": -1.0, "match": 0.42, "count": -0.25},
            "residuals": {"rms": 1.0, "mae": 0.8},
            "matching": {"score": 0.42, "assignment": {"pairs": [[0, 0, 0.1]]}},
            "comparison": {"matched_pairs": [{"guess_idx": 0, "distance": 0.1}]},
            "unexpected_private_field": "secret",
        }
        info = {
            "success": False,
            "success_details": raw_feedback["success_details"],
            "metrics": {
                "components": raw_feedback["components"],
                "residuals": raw_feedback["residuals"],
                "matching": raw_feedback["matching"],
            },
        }
        return json.dumps(raw_feedback), obs, -0.35, len(calls) >= environment.max_steps, info

    feedback = SafeSubmissionFeedback(executor=fake_executor)
    pool = RVSolverPool(device=0)
    harness = StargazerHarness(env, solver_pool=pool, submission_executor=feedback)

    # 1. Public observation strips hidden metadata and anonymizes spectrograph labels
    pub = harness.step("get_rv_observations", {})
    assert "hidden_generator_seed" not in json.dumps(pub)
    assert "truth_planets" not in json.dumps(pub)
    assert set(pub["instruments"]) == {"instrument_0", "instrument_1"}

    # 2. Pre-saved null baseline requires zero GPU calls and remains eligible at 0 planets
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

    # Inject a synthetic out-of-domain fit (P <= 0.5 d) with artificially tiny BIC;
    # it must not displace the valid fit in best_bic_fit_id or provisional_adequate_fit_id.
    bad_fit = copy.deepcopy(harness.fitter.fits[fit_id])
    bad_fit["fit_id"] = "cunls-fit-999"
    bad_fit["planets"][0]["P_days"] = 0.491
    bad_fit["bic"] = -1e6
    bad_fit["warnings"] = ["period_below_native_floor"]
    harness.fitter.fits["cunls-fit-999"] = bad_fit
    ledger_guarded = harness.review()
    assert ledger_guarded["best_bic_fit_id"] == fit_id
    assert ledger_guarded["provisional_adequate_fit_id"] == fit_id
    del harness.fitter.fits["cunls-fit-999"]

    details = harness.step("get_rv_candidate_details", {"fit_id": fit_id})["candidate"]
    assert abs(details["planets"][0]["P_days"] - 12.4) < 0.15

    # 4. Submission supplies explicit jitter floor, strips truth/count leaks, and blocks duplicates
    sub1 = harness.step("submit_planetary_system", {"fit_id": fit_id})
    sub1_str = json.dumps(sub1)
    for forbidden in (
        "assignment",
        "count_term",
        "ok_count",
        "require_count_match",
        "match_score",
        "matching",
        "comparison",
        "matched_pairs",
        "reward",
        "unexpected_private_field",
    ):
        assert forbidden not in sub1_str
    assert sub1["success_details"]["ok_rms"] is True
    assert feedback.private_history[0]["success_details"]["ok_count"] is False
    assert calls[0]["noise_jitter_ms"] == pytest.approx(NATIVE_JITTER_FLOOR_MS)
    assert len(calls) == 1
    assert len(feedback.private_history) == 1

    dup = harness.step("submit_planetary_system", {"fit_id": fit_id})
    assert "error" in dup
    assert harness.duplicate_blocks == 1
    assert len(calls) == 1


def test_client_security_accounting_nonfinite_args_and_resume_fingerprint(tmp_path, monkeypatch):
    # 1. Real credentials over cleartext HTTP, remote HTTP, or embedded URL userinfo must be rejected
    with pytest.raises(ValueError, match="cleartext HTTP"):
        OpenAICompatibleClient("http://127.0.0.1:10035/v1", "m", "sk-real-secret", 42, time.monotonic() + 60, 10000)
    with pytest.raises(ValueError, match="cleartext HTTP"):
        OpenAICompatibleClient("http://example.com/v1", "m", "token-local", 42, time.monotonic() + 60, 10000)
    with pytest.raises(ValueError, match="embedded userinfo"):
        OpenAICompatibleClient(
            "http://user:secret@127.0.0.1:10035/v1", "m", "token-local", 42, time.monotonic() + 60, 10000
        )
    with pytest.raises(ValueError, match="embedded userinfo"):
        OpenAICompatibleClient(
            "https://user:secret@example.com/v1", "m", "sk-real-secret", 42, time.monotonic() + 60, 10000
        )
    assert _normalize_endpoint_id("https://Example.COM:443/v1/") == "https://example.com/v1"
    assert _normalize_endpoint_id("http://user:pw@127.0.0.1:10035/v1/") == "http://127.0.0.1:10035/v1"
    # HTTPS with real key and loopback HTTP with dummy key are allowed
    OpenAICompatibleClient("https://example.com/v1", "m", "sk-real-secret", 42, time.monotonic() + 60, 10000)
    client = OpenAICompatibleClient("http://127.0.0.1:10035/v1", "m", "token-local", 42, time.monotonic() + 60, 5000)

    # 2. Non-finite JSON tool arguments are rejected before setting last_arguments
    with pytest.raises(ValueError):
        normalize_arguments("fit_rv_candidates", '{"candidates": [{"periods_days": [1e999]}]}')

    # 3. Missing usage and over-budget responses raise explicit exceptions in OpenAICompatibleClient.create
    import types

    fake_stargazer_pkg = types.ModuleType("stargazer")
    fake_agents_pkg = types.ModuleType("stargazer.agents")
    fake_tab_mod = types.ModuleType("stargazer.agents.tabular_agent")

    class DummyTabular:
        @staticmethod
        def _trim_message_history(_self, msgs):
            return msgs

    fake_tab_mod.TabularRvAgent = DummyTabular
    monkeypatch.setitem(sys.modules, "stargazer", fake_stargazer_pkg)
    monkeypatch.setitem(sys.modules, "stargazer.agents", fake_agents_pkg)
    monkeypatch.setitem(sys.modules, "stargazer.agents.tabular_agent", fake_tab_mod)

    base_completion = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    }
    monkeypatch.setattr(client, "_post_json_with_deadline", lambda payload, dl: dict(base_completion))
    with pytest.raises(EpisodeAccountingError):
        client.create([{"role": "user", "content": "hi"}], [])

    over_budget_resp = {
        **base_completion,
        "usage": {"prompt_tokens": 3000, "completion_tokens": 2500, "total_tokens": 5500},
    }
    monkeypatch.setattr(client, "_post_json_with_deadline", lambda payload, dl: over_budget_resp)
    with pytest.raises(EpisodeBudgetExceeded, match="token_budget"):
        client.create([{"role": "user", "content": "hi"}], [])

    # Redirects must not be followed automatically
    seen_kwargs = {}

    class RedirectResp:
        status_code = 302
        headers = {"Location": "http://attacker.invalid/v1/chat/completions"}
        raw = None

        def close(self):
            pass

    def fake_post(url, **kwargs):
        seen_kwargs.update(kwargs)
        return RedirectResp()

    client_redirect = OpenAICompatibleClient(
        "http://127.0.0.1:10035/v1", "m", "token-local", 42, time.monotonic() + 60, 5000
    )
    monkeypatch.setattr(client_redirect.session, "post", fake_post)
    with pytest.raises(RuntimeError, match="unexpected HTTP 302 redirect"):
        client_redirect._post_json_with_deadline({"model": "m"}, time.monotonic() + 10.0)
    assert seen_kwargs.get("allow_redirects") is False

    # 4. Unloadable task records an explicit setup_failure row (stays in denominator) & fingerprint guards resume
    missing_task_meta = {"task_id": "broken_task", "tier": "easy", "task_file": tmp_path / "missing.json"}
    pool = Mock(spec=RVSolverPool)
    res_fail = run_episode(
        task_meta=missing_task_meta,
        run_idx=0,
        seed=42,
        output_dir=tmp_path,
        base_url="http://127.0.0.1:10035/v1",
        model="model-a",
        api_key="token-local",
        solver_pool=pool,
    )
    assert res_fail["stop_reason"] == "setup_failure"
    assert res_fail["native_success"] is False
    # Reusing the same output_dir with a different seed OR different --base-url must raise ValueError
    with pytest.raises(ValueError, match="does not match the requested run configuration"):
        run_episode(
            task_meta=missing_task_meta,
            run_idx=0,
            seed=99,
            output_dir=tmp_path,
            base_url="http://127.0.0.1:10035/v1",
            model="model-a",
            api_key="token-local",
            solver_pool=pool,
        )
    with pytest.raises(ValueError, match="does not match the requested run configuration"):
        run_episode(
            task_meta=missing_task_meta,
            run_idx=0,
            seed=42,
            output_dir=tmp_path,
            base_url="http://127.0.0.1:10036/v1",
            model="model-a",
            api_key="token-local",
            solver_pool=pool,
        )

    # 5. Interrupted attempt without result.json must have its stale jsonl logs cleared on retry
    partial_ep_dir = tmp_path / "episodes" / "run1" / "broken_task"
    partial_ep_dir.mkdir(parents=True, exist_ok=True)
    stale_events = partial_ep_dir / "tool_events.jsonl"
    stale_gpu = partial_ep_dir / "gpu_calls.jsonl"
    stale_events.write_text('{"stale": true}\n', encoding="utf-8")
    stale_gpu.write_text('{"stale_gpu": true}\n', encoding="utf-8")
    run_episode(
        task_meta=missing_task_meta,
        run_idx=1,
        seed=42,
        output_dir=tmp_path,
        base_url="http://127.0.0.1:10035/v1",
        model="model-a",
        api_key="token-local",
        solver_pool=pool,
    )
    assert not stale_events.exists()
    assert not stale_gpu.exists()

    # 6. discover_tasks retains malformed JSON files as setup-failure tasks without aborting readable tasks
    monkeypatch.setitem(sys.modules, "rebound", types.ModuleType("rebound"))
    sg_checkout = tmp_path / "sg_repo"
    synth_dir = sg_checkout / "stargazer" / "Stargazer_synthetic_task"
    real_dir = sg_checkout / "stargazer" / "Stargazer_real_data_task"
    synth_dir.mkdir(parents=True)
    real_dir.mkdir(parents=True)
    (synth_dir / "seed1_diff5.json").write_text('{"task_id": "seed1_diff5", "truth_difficulty": 5', encoding="utf-8")
    (real_dir / "real_01.json").write_text('{"task_id": "real_01"}', encoding="utf-8")
    discovered = discover_tasks(sg_checkout)
    by_id = {t["task_id"]: t for t in discovered}
    assert set(by_id) == {"seed1_diff5", "real_01"}
    assert by_id["seed1_diff5"]["tier"] == "medium"
    assert "discovery_error" in by_id["seed1_diff5"]
    malformed_res = run_episode(
        task_meta=by_id["seed1_diff5"],
        run_idx=0,
        seed=42,
        output_dir=tmp_path / "malformed_out",
        base_url="http://127.0.0.1:10035/v1",
        model="model-a",
        api_key="token-local",
        solver_pool=pool,
    )
    assert malformed_res["stop_reason"] == "setup_failure"
    assert malformed_res["native_success"] is False

    # 7. A submission finishing at or after client.deadline must not count as native_success or strict_success
    fake_bank_mod = types.ModuleType("stargazer.bank")
    fake_env_mod = types.ModuleType("stargazer.env")
    mock_env = _mock_environment(max_steps=3)

    class FakeTaskBank:
        def __init__(self, _folder):
            pass

        def load_task(self, _case):
            return mock_env.task

    fake_bank_mod.TaskBank = FakeTaskBank
    fake_env_mod.RvEnv = lambda task, submission_mode, max_steps: mock_env
    monkeypatch.setitem(sys.modules, "stargazer.bank", fake_bank_mod)
    monkeypatch.setitem(sys.modules, "stargazer.env", fake_env_mod)

    valid_task_file = tmp_path / "valid_task.json"
    valid_task_file.write_text('{"task_id": "valid_task", "truth_difficulty": 1}', encoding="utf-8")
    valid_meta = {"task_id": "valid_task", "tier": "easy", "task_file": valid_task_file}

    import cunls_stargazer.evaluate as eval_mod

    clock = {"now": 1000.0}
    monkeypatch.setattr(eval_mod.time, "monotonic", lambda: clock["now"])

    class SlowWinningFeedback(SafeSubmissionFeedback):
        def __init__(self):
            def _exec(payload, environment, obs, max_planets):
                # Advance monotonic clock past easy-tier 600s deadline during submission execution
                clock["now"] = 1605.0
                win = {
                    "done": True,
                    "success": True,
                    "success_details": {"ok_rms": True, "ok_delta_bic": True, "ok_match": True, "ok_count": True},
                }
                info = {
                    "success": True,
                    "success_details": win["success_details"],
                    "metrics": {"matching": {"assignment": {"pairs": [[0, 0, 0.01]]}}},
                }
                return json.dumps(win), obs, 1.0, True, info

            super().__init__(executor=_exec)

    monkeypatch.setattr(eval_mod, "SafeSubmissionFeedback", SlowWinningFeedback)

    def fake_post_submit(self, payload, effective_deadline):
        return {
            "id": "chatcmpl-sub",
            "object": "chat.completion",
            "created": 1,
            "model": "model-a",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "submit_planetary_system",
                                    "arguments": '{"fit_id": "public-null-0"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }

    monkeypatch.setattr(OpenAICompatibleClient, "_post_json_with_deadline", fake_post_submit)
    late_res = run_episode(
        task_meta=valid_meta,
        run_idx=0,
        seed=42,
        output_dir=tmp_path / "late_out",
        base_url="http://127.0.0.1:10035/v1",
        model="model-a",
        api_key="token-local",
        solver_pool=pool,
    )
    assert late_res["stop_reason"] == "max_execution_time"
    assert late_res["native_success"] is False
    assert late_res["strict_success"] is False

    # Conversely, a submission completing before client.deadline still counts as native_success and strict_success
    clock["now"] = 1000.0

    class InTimeWinningFeedback(SafeSubmissionFeedback):
        def __init__(self):
            def _exec(payload, environment, obs, max_planets):
                clock["now"] = 1100.0  # Well before easy-tier 1600.0 deadline
                win = {
                    "done": True,
                    "success": True,
                    "success_details": {"ok_rms": True, "ok_delta_bic": True, "ok_match": True, "ok_count": True},
                }
                info = {
                    "success": True,
                    "success_details": win["success_details"],
                    "metrics": {"matching": {"assignment": {"pairs": [[0, 0, 0.01]]}}},
                }
                return json.dumps(win), obs, 1.0, True, info

            super().__init__(executor=_exec)

    monkeypatch.setattr(eval_mod, "SafeSubmissionFeedback", InTimeWinningFeedback)
    ontime_res = run_episode(
        task_meta=valid_meta,
        run_idx=0,
        seed=42,
        output_dir=tmp_path / "ontime_out",
        base_url="http://127.0.0.1:10035/v1",
        model="model-a",
        api_key="token-local",
        solver_pool=pool,
    )
    assert ontime_res["stop_reason"] == "env_done"
    assert ontime_res["native_success"] is True
    assert ontime_res["strict_success"] is True


def test_solver_input_validation_and_public_feedback_allowlist_without_gpu():
    t = np.linspace(0.0, 20.0, 16)
    y = np.sin(t)
    s = np.ones_like(t)
    q = np.array([encode_planet(5.0, 2.0, 0.1, 0.2, 0.3) + [0.0]], dtype=float)

    # Pre-upload validation runs before wp.ScopedDevice and before RVSolverPool casts/hashes layouts
    with pytest.raises(ValueError, match="instrument index out of range"):
        RVBatchSolver(q, t, y, s, np.ones(len(t), dtype=int), 1, 1, 0.0)
    with pytest.raises(ValueError, match="integer indices"):
        RVBatchSolver(q, t, y, s, np.zeros(len(t), dtype=float), 1, 1, 0.0)
    with pytest.raises(ValueError, match="finite float32 reciprocal"):
        RVBatchSolver(q, t, y, np.full(len(t), 1e-39), np.zeros(len(t), dtype=int), 1, 1, 0.0)
    pool_cpu = RVSolverPool(device=0)
    with pytest.raises(ValueError, match="integer indices"):
        pool_cpu.solve(q, t, y, s, np.full(len(t), 0.5, dtype=float), 1, 1, 0.0)
    with pytest.raises(ValueError, match="instrument index out of range"):
        pool_cpu.solve(q, t, y, s, np.ones(len(t), dtype=int), 1, 1, 0.0)
    with pytest.raises(ValueError, match="finite float32 reciprocal"):
        pool_cpu.solve(q, t, y, np.full(len(t), 1e-39), np.zeros(len(t), dtype=int), 1, 1, 0.0)
    with pytest.raises(ValueError, match="matching shapes"):
        RVBatchSolver(q, t, y[:-1], s, np.zeros(len(t), dtype=int), 1, 1, 0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        RVBatchSolver(q, t, y, np.zeros(len(t)), np.zeros(len(t), dtype=int), 1, 1, 0.0)

    # Strict public_feedback allowlist drops ok_count, comparison, matching, count/match, reward, and non-JSON text
    leaked_payload = json.dumps(
        {
            "reward": 0.91,
            "done": False,
            "success": False,
            "success_details": {
                "ok_rms": True,
                "ok_match": False,
                "ok_count": True,
                "require_count_match": True,
                "match_score": 0.88,
                "count_term": -0.1,
            },
            "components": {"likelihood": -1.0, "delta_bic": 5.0, "neg_rms": -0.8, "match": 0.88, "count": -0.1},
            "residuals": {"rms": 0.8, "mae": 0.6},
            "matching": {"score": 0.88, "assignment": {"pairs": [[0, 0, 0.02]]}},
            "comparison": {"matched_pairs": [{"guess_idx": 0, "distance": 0.02}]},
            "extra_secret": 123,
        }
    )
    sanitized = public_feedback(json.loads(leaked_payload))
    sanitized_text = json.dumps(sanitized)
    for forbidden in (
        "reward",
        "ok_count",
        "require_count_match",
        "matching",
        "comparison",
        "matched_pairs",
        "match_score",
        "count_term",
        "extra_secret",
    ):
        assert forbidden not in sanitized_text
    assert sanitized["success_details"] == {"ok_rms": True, "ok_match": False}
    assert set(sanitized["components"]) == {"likelihood", "delta_bic", "neg_rms"}

    non_json_wrapper = SafeSubmissionFeedback(
        lambda *_a, **_k: (" Action rejected before stepping: secret internal detail ", {}, 0.0, False, {})
    )
    non_json_text, *_ = non_json_wrapper({}, None, {}, 5)
    assert "secret internal detail" not in non_json_text
    assert json.loads(non_json_text)["rejected"] is True

    # Mocked solver pool exercises PublicRVFitter sub-0.5d warning + ranking exclusion + jitter floor
    env = _mock_environment(max_steps=3)
    calls = []

    def fake_exec(payload, environment, obs, max_planets):
        calls.append(payload)
        return leaked_payload, obs, 0.0, False, {"success": False}

    # Build an observation dominated by a 0.40 d sinusoid so the sub-0.5d restart has strictly lower RSS
    t_sub = np.linspace(0.0, 20.0, 48)
    inst_sub = np.arange(len(t_sub)) % 2
    r0_state = np.array(encode_planet(0.40, 12.0, 0.05, 0.2, 0.3) + [1.0, -1.0], dtype=float)
    r1_state = np.array(encode_planet(12.4, 3.0, 0.05, 0.8, 1.1) + [1.0, -1.0], dtype=float)
    y_sub = value_jacobian(r0_state, t_sub, inst_sub, 1, 2, 0.0)[0]
    obs_sub = {
        "times_days": t_sub.tolist(),
        "rvs_ms": y_sub.tolist(),
        "sigmas_ms": [0.8] * len(t_sub),
        "instruments": ["HARPS" if i == 0 else "HIRES" for i in inst_sub],
        "meta": {"star_mass_sun": 1.0},
    }
    env_sub = SimpleNamespace(max_steps=3, reset=lambda: (copy.deepcopy(obs_sub), {}))

    class MixedPool:
        def solve(self, initial_states, times, y, sigma, instruments, n_planets, n_instruments, epoch):
            out = np.tile(r1_state, (len(initial_states), 1))
            out[0] = r0_state  # Lower RSS (~0), but P=0.40 d <= 0.5 d native floor
            return {
                "parameters": out,
                "request_sha256": "mock-sha256",
                "numerical": {
                    "restart_termination_reasons": ["CONVERGED"] * len(initial_states),
                    "iterations": 12,
                    "wall_ms": 1.5,
                    "device": "mock",
                },
            }

    harness = StargazerHarness(env_sub, solver_pool=MixedPool(), submission_executor=SafeSubmissionFeedback(fake_exec))
    fit_out = harness.step("fit_rv_candidates", {"candidates": [{"periods_days": [12.4], "restarts": 4}]})
    chosen = harness.fitter.fits[fit_out["residual_fit_id"]]
    assert chosen["planets"][0]["P_days"] == pytest.approx(12.4, rel=1e-3)
    assert "period_below_native_floor" not in chosen["warnings"]

    # When every restart lands at P <= 0.5 d, the fit carries period_below_native_floor and cannot beat public-null-0
    class SubFloorOnlyPool:
        def solve(self, initial_states, times, y, sigma, instruments, n_planets, n_instruments, epoch):
            out = np.tile(r0_state, (len(initial_states), 1))
            return {
                "parameters": out,
                "request_sha256": "mock-sha256",
                "numerical": {
                    "restart_termination_reasons": ["CONVERGED"] * len(initial_states),
                    "iterations": 12,
                    "wall_ms": 1.5,
                    "device": "mock",
                },
            }

    harness_floor = StargazerHarness(
        env_sub, solver_pool=SubFloorOnlyPool(), submission_executor=SafeSubmissionFeedback(fake_exec)
    )
    floor_out = harness_floor.step("fit_rv_candidates", {"candidates": [{"periods_days": [0.5], "restarts": 4}]})
    floor_cand = harness_floor.fitter.fits[floor_out["residual_fit_id"]]
    assert "period_below_native_floor" in floor_cand["warnings"]
    assert floor_out["evidence"]["best_bic_fit_id"] == "public-null-0"
    assert floor_out["evidence"]["provisional_adequate_fit_id"] is None

    sub_out = harness.step("submit_planetary_system", {"fit_id": chosen["fit_id"]})
    assert "matching" not in json.dumps(sub_out)
    assert calls[0]["noise_jitter_ms"] == pytest.approx(NATIVE_JITTER_FLOOR_MS)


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
