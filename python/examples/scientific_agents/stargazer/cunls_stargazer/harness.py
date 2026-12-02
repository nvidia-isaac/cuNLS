# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public-observation radial-velocity agentic harness for the Stargazer benchmark.

No hidden ground-truth orbits, planet counts, generator seeds, or catalog references are accessed
during initialization, optimization, candidate ranking, or model feedback. Stargazer's native
evaluator is invoked strictly when the agent explicitly calls ``submit_planetary_system``, and
truth-side matching assignments are stripped before returning feedback to the agent.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from cunls_stargazer.gpu_solver import RVSolverPool
from cunls_stargazer.kepler import (
    ECC_MAX,
    decode_planets,
    initialize_state,
    period_peaks,
    statistics,
    value_jacobian,
)

HARNESS_NAME = "cunls-stargazer"
NATIVE_MIN_PERIOD_DAYS = 0.5
NATIVE_JITTER_FLOOR_MS = 0.1

_PUBLIC_SUCCESS_DETAIL_KEYS = (
    "ok_delta_bic",
    "ok_rms",
    "ok_match",
    "ok_count",
    "delta_bic_per_point",
    "rms_ms",
    "median_sigma_ms",
    "min_delta_bic_per_point",
    "max_rms_ms",
    "min_match_score",
    "require_count_match",
)
_PUBLIC_COMPONENT_KEYS = ("likelihood", "delta_bic", "neg_rms")
_PUBLIC_RESIDUAL_KEYS = ("rms", "mae")
_PUBLIC_SEMANTIC_KEYS = ("ok", "t_ref_days", "errors", "warnings")

SYSTEM_PROMPT = (
    "Infer the planetary system from the public radial-velocity observations using the tools. "
    "Propose periods, fit with cuNLS, compare hypotheses, inspect residual periods and submit a saved fit ID. "
    "The weighted instrument-offset null is already saved. Start with simple hypotheses and increase complexity when residual evidence warrants it. "
    "Choose the model order yourself; the ledger does not force a simpler model. Use BIC, residual RMS relative to the reported errors, "
    "physical parameters and native submission feedback together. A converged optimizer or small residual alone is not physical recovery. "
    "After fitting a signal, inspect residual periods rather than repeatedly fitting only the raw-data peaks. "
    "You can add, remove, replace or jointly refine periods. Compare aliases and periods longer than the observation span where indicated. "
    "Numerical termination reasons identify optimizer limits, non-finite states or local convergence. They are not posterior probabilities. "
    "Fits use all public observations, fixed observed uncertainties and separate instrument offsets. "
    "No joint correlated-noise fit, calibrated false-alarm probability or posterior uncertainty is available. "
    "Support zero to seven planets, one to six instruments, periods above 0.5 days and eccentricity at most 0.8. "
    "Each fit request supports up to four candidates and 64 restarts per candidate. Use complete numeric JSON arrays. "
    "Use explicit submission tools; prose does not submit a solution. Reserve capacity to submit your best supported saved candidate. "
    "Continue with concrete tool actions until native done or the stated budget ends."
)


def _ensure_finite_json(value: Any) -> None:
    """Reject NaN/Infinity anywhere in decoded tool arguments so JSON logs stay valid."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Tool arguments must contain only finite JSON numbers.")
    elif isinstance(value, list):
        for item in value:
            _ensure_finite_json(item)
    elif isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("Tool argument object keys must be strings.")
            _ensure_finite_json(v)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{token}' is not allowed in tool arguments.")


def normalize_arguments(name: str, arguments: Any) -> Dict[str, Any]:
    """Decode nested JSON containers without inferring missing numbers or executing code."""
    def unwrap(value: Any) -> Any:
        for _ in range(3):
            if not isinstance(value, str):
                break
            try:
                value = json.loads(value, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "Use complete JSON arrays/objects with all numbers written out; "
                    "ellipses and truncated lists are invalid."
                ) from exc
        return value

    result = unwrap(copy.deepcopy(arguments))
    if not isinstance(result, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    list_fields = {
        "fit_rv_candidates": ["candidates"],
        "compare_rv_candidates": ["fit_ids"],
        "submit_action": ["planets"],
    }.get(name, [])
    for field in list_fields:
        if field in result:
            result[field] = unwrap(result[field])

    if name == "fit_rv_candidates" and isinstance(result.get("candidates"), list):
        result["candidates"] = [unwrap(candidate) for candidate in result["candidates"]]
        for candidate in result["candidates"]:
            if isinstance(candidate, dict) and "periods_days" in candidate:
                candidate["periods_days"] = unwrap(candidate["periods_days"])
    _ensure_finite_json(result)
    return result


def validate_candidate(candidate: Any) -> None:
    """Validate one candidate specification for ``fit_rv_candidates``."""
    if not isinstance(candidate, dict) or not ({"periods_days"} <= set(candidate) <= {"periods_days", "restarts"}):
        raise ValueError("Each candidate requires 'periods_days' and optional 'restarts' (default 16).")
    periods = candidate["periods_days"]
    restarts = candidate.get("restarts", 16)
    if (
        not isinstance(periods, list)
        or len(periods) > 7
        or any(type(p) not in (float, int) or not math.isfinite(p) or p < 0.5 for p in periods)
    ):
        raise ValueError("Request 0 to 7 finite periods with each period >= 0.5 days.")
    if type(restarts) is not int or not (1 <= restarts <= 64):
        raise ValueError("Request an integer 'restarts' between 1 and 64.")


def public_observation(observation: Dict[str, Any]) -> Dict[str, Any]:
    """Extract strictly public RV arrays, anonymous spectrograph IDs, and host stellar mass."""
    labels = sorted(set(observation["instruments"]))
    return {
        "times_days": [float(x) for x in observation["times_days"]],
        "rvs_ms": [float(x) for x in observation["rvs_ms"]],
        "sigmas_ms": [float(x) for x in observation["sigmas_ms"]],
        "instruments": [f"instrument_{labels.index(label)}" for label in observation["instruments"]],
        "meta": {
            "star_mass_sun": float(observation["meta"]["star_mass_sun"]),
            "time_unit": "day",
            "rv_unit": "m/s",
        },
    }


def _is_native_domain_valid(planets: List[Dict[str, Any]]) -> bool:
    """Return True if all decoded planet periods satisfy Stargazer's strict P_days > 0.5 bound."""
    return all(float(p.get("P_days", 0.0)) > NATIVE_MIN_PERIOD_DAYS for p in planets)


def public_feedback(feedback: Dict[str, Any]) -> Dict[str, Any]:
    """Construct model-facing submission feedback from an explicit public-safe allowlist.

    Truth-side matching assignments, per-reference ``comparison`` pairs, raw ``reward``, and
    count-penalized scores (``matching.score``, ``components.match``, ``components.count``,
    ``success_details.count_term``, ``success_details.match_score``) are excluded so even a
    0-planet submission cannot infer the hidden planet count.
    """
    if not isinstance(feedback, dict):
        return {"rejected": True, "errors": ["Malformed evaluator feedback."]}

    out: Dict[str, Any] = {}
    for flag in ("done", "success", "rejected"):
        if flag in feedback and isinstance(feedback[flag], bool):
            out[flag] = feedback[flag]

    if isinstance(feedback.get("success_details"), dict):
        sd = feedback["success_details"]
        out["success_details"] = {
            k: copy.deepcopy(sd[k]) for k in _PUBLIC_SUCCESS_DETAIL_KEYS if k in sd
        }

    if isinstance(feedback.get("semantic_check"), dict):
        sc = feedback["semantic_check"]
        out["semantic_check"] = {
            k: copy.deepcopy(sc[k]) for k in _PUBLIC_SEMANTIC_KEYS if k in sc
        }

    if isinstance(feedback.get("components"), dict):
        comp = feedback["components"]
        out["components"] = {
            k: copy.deepcopy(comp[k]) for k in _PUBLIC_COMPONENT_KEYS if k in comp
        }

    if isinstance(feedback.get("residuals"), dict):
        res = feedback["residuals"]
        out["residuals"] = {
            k: copy.deepcopy(res[k]) for k in _PUBLIC_RESIDUAL_KEYS if k in res
        }

    if isinstance(feedback.get("errors"), list):
        out["errors"] = [str(e) for e in feedback["errors"][:16]]
    if isinstance(feedback.get("hint"), str):
        out["hint"] = feedback["hint"]

    return out


def equivalent_candidates(first: Dict[str, Any], second: Dict[str, Any]) -> bool:
    """Return True if two fitted candidates represent the same physical planetary system."""
    if first["n_planets"] != second["n_planets"]:
        return False
    sorted_a = sorted(first["planets"], key=lambda p: p["P_days"])
    sorted_b = sorted(second["planets"], key=lambda p: p["P_days"])
    for p, q in zip(sorted_a, sorted_b):
        if abs(math.log(p["P_days"] / q["P_days"])) > 1e-5:
            return False
        if abs(math.log(max(0.001, p["m_sin_i_mjup"]) / max(0.001, q["m_sin_i_mjup"]))) > 1e-5:
            return False
        if abs(p["e"] * math.cos(p["omega_rad"]) - q["e"] * math.cos(q["omega_rad"])) > 1e-5:
            return False
        if abs(p["e"] * math.sin(p["omega_rad"]) - q["e"] * math.sin(q["omega_rad"])) > 1e-5:
            return False
        if abs((p["l_rad"] - q["l_rad"] + np.pi) % (2.0 * np.pi) - np.pi) > 1e-5:
            return False
    return True


class SafeSubmissionFeedback:
    """Sanitize native Stargazer submission responses while preserving raw logs for offline audit."""

    _SEMANTIC_PREFIX = "Plan rejected by semantic validator:\n"
    _FORMAT_PREFIX = "Plan rejected:"

    def __init__(self, executor: Optional[Callable[..., Any]] = None) -> None:
        if executor is None:
            from stargazer.agents.tools.submit_action_tool import execute_submit_action
            executor = execute_submit_action
        self.original = executor
        self.private_history: List[Dict[str, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        text, obs, reward, done, info = self.original(*args, **kwargs)
        info = info or {}
        if info:
            audit_entry = copy.deepcopy(info)
            audit_entry.setdefault("reward", float(reward))
            self.private_history.append(audit_entry)

        stripped = text.lstrip() if isinstance(text, str) else ""
        if stripped.startswith("{"):
            try:
                sanitized = public_feedback(json.loads(stripped))
            except json.JSONDecodeError:
                sanitized = {"rejected": True, "errors": ["Malformed JSON submission response."]}
        elif isinstance(text, str) and text.startswith(self._SEMANTIC_PREFIX):
            suffix = text[len(self._SEMANTIC_PREFIX) :].lstrip()
            try:
                parsed_err = json.loads(suffix)
                sanitized = public_feedback({"rejected": True, **(parsed_err if isinstance(parsed_err, dict) else {})})
            except json.JSONDecodeError:
                sanitized = {"rejected": True, "errors": ["Plan rejected by semantic validator."]}
        elif isinstance(text, str) and text.startswith(self._FORMAT_PREFIX):
            first_line = text.splitlines()[0][:240]
            sanitized = {"rejected": True, "errors": [first_line]}
        else:
            sanitized = {
                "done": bool(done),
                "rejected": not bool(info.get("success", False)),
                "errors": ["Evaluator returned non-structured response."],
            }

        safe_text = json.dumps(sanitized, allow_nan=False)
        safe_info = public_feedback(
            {
                "done": bool(done),
                "success": info.get("success"),
                "success_details": info.get("success_details"),
                **(info.get("metrics") if isinstance(info.get("metrics"), dict) else {}),
            }
        )
        return safe_text, obs, reward, done, safe_info


class PublicRVFitter:
    """Multi-start Keplerian orbital fitter and residual periodogram analyzer over public RV data."""

    def __init__(
        self,
        observation: Dict[str, Any],
        solver_pool: Optional[RVSolverPool] = None,
        device: int = 0,
        audit_path: Optional[Path] = None,
    ) -> None:
        self.observation = public_observation(observation)
        obs = self.observation
        self.times = np.asarray(obs["times_days"], dtype=float)
        self.y = np.asarray(obs["rvs_ms"], dtype=float)
        self.sigma = np.asarray(obs["sigmas_ms"], dtype=float)
        self.labels = sorted(set(obs["instruments"]))
        self.instruments = np.array(
            [self.labels.index(label) for label in obs["instruments"]], dtype=int
        )
        self.n_instruments = len(self.labels)
        if not (1 <= self.n_instruments <= 6):
            raise ValueError(
                f"PublicRVFitter: unsupported instrument count {self.n_instruments} (expected 1..6)."
            )
        self.epoch = float(self.times[0])
        self.star_mass = float(obs["meta"]["star_mass_sun"])
        self.solver_pool = solver_pool if solver_pool is not None else RVSolverPool(device=device)
        self.audit_path = Path(audit_path) if audit_path else None
        self.fits: Dict[str, Dict[str, Any]] = {}
        self.gpu_calls: int = 0
        self.optimizer_starts: int = 0

    def fit(self, periods_days: List[float], restarts: int = 16) -> Dict[str, Any]:
        """Warm-start, perturb, batch-optimize via pycunls, and score in float64."""
        validate_candidate({"periods_days": periods_days, "restarts": restarts})
        n_planets = len(periods_days)
        base_state = initialize_state(
            periods_days, self.times, self.y, self.sigma,
            self.instruments, self.n_instruments, self.epoch,
        )

        seed_payload = json.dumps([self.observation, periods_days, restarts], sort_keys=True)
        seed = int(hashlib.sha256(seed_payload.encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)

        starts: List[np.ndarray] = []
        for index in range(restarts):
            state = base_state.copy()
            if index > 0:
                for planet in range(n_planets):
                    offset = 5 * planet
                    state[offset] += rng.normal(0.0, 0.015)
                    state[offset + 1] += rng.normal(0.0, 0.10)
                    state[offset + 2 : offset + 4] = rng.normal(0.0, 0.18, 2)
                    state[offset + 4] += rng.normal(0.0, 0.15)
            starts.append(state)

        starts_arr = np.asarray(starts, dtype=float)
        solved_bundle = self.solver_pool.solve(
            starts_arr,
            self.times,
            self.y,
            self.sigma,
            self.instruments,
            n_planets=n_planets,
            n_instruments=self.n_instruments,
            epoch=self.epoch,
        )
        states = np.asarray(solved_bundle["parameters"], dtype=float)
        numerical = solved_bundle["numerical"]
        self.gpu_calls += 1
        self.optimizer_starts += len(starts)

        reports = [
            statistics(
                p, self.times, self.y, self.sigma,
                self.instruments, n_planets, self.n_instruments, self.epoch,
            )
            for p in states
        ]
        decoded_restarts = [decode_planets(p, n_planets, self.star_mass) for p in states]
        for idx_r, pls in enumerate(decoded_restarts):
            if not _is_native_domain_valid(pls) and "period_below_native_floor" not in reports[idx_r]["warnings"]:
                reports[idx_r]["warnings"].append("period_below_native_floor")

        eligible = [i for i, pls in enumerate(decoded_restarts) if _is_native_domain_valid(pls)]
        pool_indices = eligible if eligible else list(range(len(states)))
        best_idx = min(pool_indices, key=lambda i: reports[i]["bic"])
        best_state = states[best_idx]
        planets = decoded_restarts[best_idx]
        reasons = numerical.get("restart_termination_reasons", [])

        fit_id = f"cunls-fit-{len(self.fits)}"
        if fit_id in self.fits:
            fit_id = f"cunls-fit-{len(self.fits) + 1}"

        row: Dict[str, Any] = {
            "fit_id": fit_id,
            "n_planets": n_planets,
            "planets": planets,
            **reports[best_idx],
            "instrument_offsets_ms": dict(zip(self.labels, map(float, best_state[5 * n_planets :]))),
            "state": best_state.tolist(),
            "epoch_days": self.epoch,
            "restarts": restarts,
            "eccentricity_max": ECC_MAX,
            "data_scope": "All public observations; in-sample likelihood, no reserved validation set",
            "provider": "pycunls GPU",
            "solver_request_sha256": solved_bundle["request_sha256"],
            "solver_diagnostics": {
                "selected_restart": int(best_idx),
                "selected_termination_reason": (
                    reasons[best_idx] if best_idx < len(reasons) else "unavailable"
                ),
                "restart_termination_counts": numerical.get("restart_termination_counts", {}),
                "message": (numerical.get("termination") or {}).get("message"),
                "residuals_finite": (numerical.get("residual_evaluation") or {}).get("all_finite"),
                "interpretation": (
                    "Optimization evidence only; every returned state is scored in float64 "
                    "on the same public data."
                ),
            },
        }
        self.fits[row["fit_id"]] = row

        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_record = {
                "n_planets": n_planets,
                "restarts": restarts,
                "request_sha256": solved_bundle["request_sha256"],
                "cache_hit": solved_bundle["cache_hit"],
                "wall_seconds": solved_bundle["wall_seconds"],
                "numerical": numerical,
                "selected_fit": {k: v for k, v in row.items() if k != "state"},
            }
            with self.audit_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(audit_record, allow_nan=False) + "\n")
        return row

    def periodogram(
        self,
        fit_id: Optional[str] = None,
        min_period_days: float = 0.500001,
        max_period_days: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute weighted Lomb-Scargle periodogram peaks on raw data or a saved fit's residuals."""
        upper = 2.0 * float(np.ptp(self.times)) if max_period_days is None else float(max_period_days)
        if not (math.isfinite(min_period_days) and math.isfinite(upper) and 0.5 <= min_period_days < upper):
            raise ValueError(
                "Expected 0.5 <= min_period_days < max_period_days; omit limits to use defaults."
            )
        values = self.y.copy()
        if fit_id:
            row = self.fits[fit_id]
            pred, _ = value_jacobian(
                row["state"], self.times, self.instruments,
                row["n_planets"], self.n_instruments, self.epoch,
            )
            values -= pred
        return {
            "peaks": period_peaks(
                self.times, values, self.sigma, self.instruments, min_period_days, upper, count=8
            ),
            "calibrated_detection": False,
            "data_scope": "All public observations",
        }


def tools() -> List[Dict[str, Any]]:
    """Return OpenAI function-calling tool schemas for the cuNLS-Stargazer harness."""
    def schema(
        name: str, description: str, properties: Dict[str, Any], required: List[str]
    ) -> Dict[str, Any]:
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
            "get_rv_observations",
            "Read the public observed data, instrument labels and host mass.",
            {},
            [],
        ),
        schema(
            "compute_periodogram",
            (
                "Public-data periodogram; optional residual fit ID. Omit limits for defaults or "
                "set 0.5 <= min < max. Peaks are proposals, not detections."
            ),
            {
                "fit_id": {"type": "string"},
                "min_period_days": {"type": "number", "minimum": 0.5},
                "max_period_days": {"type": "number", "exclusiveMinimum": 0.5},
            },
            [],
        ),
        schema(
            "fit_rv_candidates",
            (
                "Fit proposed periods using linear public-data initialization and actual cuNLS "
                "Keplerian refinement; independent offset per instrument. All public observations. "
                "Counts 0..7, instruments 1..6. Returns compact fit metrics, native optimizer "
                "termination and top residual proposals; full fitted states stay in the ledger."
            ),
            {
                "candidates": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 4,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["periods_days"],
                        "properties": {
                            "periods_days": {
                                "type": "array",
                                "maxItems": 7,
                                "items": {"type": "number", "minimum": 0.5},
                            },
                            "restarts": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 64,
                                "default": 16,
                            },
                        },
                    },
                }
            },
            ["candidates"],
        ),
        schema(
            "compare_rv_candidates",
            "Review compact saved hypotheses. Omit fit_ids for best BIC per planet count; no forced model selection.",
            {
                "fit_ids": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 24,
                    "items": {"type": "string"},
                }
            },
            [],
        ),
        schema(
            "get_rv_candidate_details",
            "Read physical parameters and detailed numerical diagnostics of a saved fit.",
            {"fit_id": {"type": "string"}},
            ["fit_id"],
        ),
        schema(
            "submit_planetary_system",
            (
                "Submit a saved fit through the native Stargazer submit_action formatter and evaluator. "
                "Exact native feedback; continue until native done or episode budget ends."
            ),
            {"fit_id": {"type": "string"}},
            ["fit_id"],
        ),
    ]


class StargazerHarness:
    """Stateful episode harness managing the public RV candidate ledger and native submissions."""

    def __init__(
        self,
        environment: Any,
        solver_pool: Optional[RVSolverPool] = None,
        device: int = 0,
        audit_path: Optional[Path] = None,
        submission_executor: Optional[Callable[..., Any]] = None,
        adequacy_guidance: bool = True,
    ) -> None:
        self.environment = environment
        self.observation, _ = environment.reset()
        self.fitter = PublicRVFitter(
            public_observation(self.observation),
            solver_pool=solver_pool,
            device=device,
            audit_path=audit_path,
        )
        self.submission_executor = submission_executor or SafeSubmissionFeedback()
        self.adequacy_guidance = bool(adequacy_guidance)
        self.history: List[Dict[str, Any]] = []
        self.selection_events: List[Dict[str, Any]] = []
        self.tested: List[Dict[str, Any]] = []
        self.duplicate_blocks: int = 0
        self.budget: Dict[str, Any] = {}
        self.done: bool = False
        self.last_arguments: Optional[Dict[str, Any]] = None

        f = self.fitter
        null_state = initialize_state([], f.times, f.y, f.sigma, f.instruments, f.n_instruments, f.epoch)
        null_row: Dict[str, Any] = {
            "fit_id": "public-null-0",
            "n_planets": 0,
            "planets": [],
            "state": null_state.tolist(),
            "restarts": 0,
            **statistics(null_state, f.times, f.y, f.sigma, f.instruments, 0, f.n_instruments, f.epoch),
            "epoch_days": f.epoch,
            "instrument_offsets_ms": dict(zip(f.labels, map(float, null_state))),
            "provider": "Exact CPU weighted linear null; no nonlinear optimization",
        }
        f.fits[null_row["fit_id"]] = null_row

    def review(self, requested: Optional[List[str]] = None) -> Dict[str, Any]:
        """Build a compact summary of the best BIC fit per planet count plus any requested IDs."""
        f = self.fitter

        def _fit_eligible(candidate_fit: Dict[str, Any]) -> bool:
            return (
                _is_native_domain_valid(candidate_fit.get("planets", []))
                and "period_below_native_floor" not in candidate_fit.get("warnings", [])
            )

        keep = set(requested or [])
        for n_planets in range(8):
            bucket = [v for v in f.fits.values() if v["n_planets"] == n_planets]
            if bucket:
                keep.add(min(bucket, key=lambda v: (not _fit_eligible(v), v["bic"]))["fit_id"])

        best = min(f.fits.values(), key=lambda v: (not _fit_eligible(v), v["bic"]))
        null_fit = f.fits["public-null-0"]
        median_sigma = float(np.median(f.sigma))

        rows: List[Dict[str, Any]] = []
        for key in sorted(keep):
            fit = f.fits[key]
            dof = len(f.times) - fit["parameters_counted"]
            rows.append(
                {
                    "fit_id": key,
                    "planets": fit["n_planets"],
                    "periods_days": [p["P_days"] for p in fit["planets"]],
                    "amplitudes_ms": [p["K_ms"] for p in fit["planets"]],
                    "eccentricities": [p["e"] for p in fit["planets"]],
                    "bic": fit["bic"],
                    "delta_bic_vs_null": null_fit["bic"] - fit["bic"],
                    "rms_ms": fit["rms_ms"],
                    "rms_over_median_sigma": fit["rms_ms"] / median_sigma,
                    "reduced_chi2": fit["chi2"] / dof if dof > 0 else None,
                    "warnings": fit.get("warnings", []),
                    "solver": fit.get("solver_diagnostics"),
                    "previously_submitted": any(equivalent_candidates(fit, t) for t in self.tested),
                }
            )

        result: Dict[str, Any] = {
            "harness": HARNESS_NAME,
            "candidates": rows,
            "best_bic_fit_id": best["fit_id"],
            "saved_fits": len(f.fits),
            "remaining_native_submissions": max(0, self.environment.max_steps - len(self.tested)),
            "budget": self.budget,
            "selection": "Agent chooses; warnings are diagnostic, not an automatic model-order veto.",
        }
        if self.adequacy_guidance:
            adequate = [
                v
                for v in f.fits.values()
                if _fit_eligible(v)
                and v["rms_ms"] / median_sigma <= 1.5
                and not v.get("warnings")
                and v.get("rank", 0) >= v["parameters_counted"]
                and v["bic"] <= best["bic"] + 10.0
            ]
            default = min(adequate, key=lambda v: (v["n_planets"], v["bic"])) if adequate else None
            result["provisional_adequate_fit_id"] = default["fit_id"] if default else None
            result["adequacy_guidance"] = (
                "Optional simplest warning-free fit within 10 BIC of best and RMS <= 1.5 * median_sigma. "
                "This is public in-sample model-selection guidance, not proof of recovery. No submission restriction."
            )
        return result

    def step(self, name: str, arguments: Any) -> Dict[str, Any]:
        """Execute one typed tool call and return a JSON-serializable response."""
        self.last_arguments = None
        args = normalize_arguments(name, arguments)
        self.last_arguments = copy.deepcopy(args)
        if self.done:
            return {"error": "Native environment is already done."}

        if name == "get_rv_observations":
            if args:
                raise ValueError("get_rv_observations takes no arguments.")
            return public_observation(self.observation)

        if name == "compute_periodogram":
            if set(args) - {"fit_id", "min_period_days", "max_period_days"}:
                raise ValueError("Unexpected compute_periodogram arguments.")
            return self.fitter.periodogram(**args)

        if name == "fit_rv_candidates":
            if set(args) != {"candidates"}:
                raise ValueError("fit_rv_candidates requires 'candidates'.")
            candidates = args["candidates"]
            if not isinstance(candidates, list) or not (1 <= len(candidates) <= 4):
                raise ValueError("Expected 1 to 4 candidate specifications.")
            for candidate in candidates:
                validate_candidate(candidate)
            fitted = [self.fitter.fit(**candidate) for candidate in candidates]
            best_new = min(
                fitted,
                key=lambda v: (
                    not _is_native_domain_valid(v.get("planets", [])),
                    v["bic"],
                ),
            )
            residual = self.fitter.periodogram(best_new["fit_id"])
            residual["peaks"] = residual["peaks"][:4]
            return {
                "evidence": self.review([f["fit_id"] for f in fitted]),
                "residual_fit_id": best_new["fit_id"],
                "residual_proposals": residual,
            }

        if name == "compare_rv_candidates":
            if set(args) - {"fit_ids"}:
                raise ValueError("Unexpected compare_rv_candidates arguments.")
            ids = args.get("fit_ids", [])
            if not isinstance(ids, list) or len(ids) > 24:
                raise ValueError("Expected up to 24 fit IDs.")
            for key in ids:
                _ = self.fitter.fits[key]
            return self.review(ids)

        if name == "get_rv_candidate_details":
            if set(args) != {"fit_id"}:
                raise ValueError("Expected 'fit_id'.")
            row = self.fitter.fits[args["fit_id"]]
            return {"candidate": {k: v for k, v in row.items() if k != "state"}}

        if name == "submit_planetary_system":
            if set(args) != {"fit_id"}:
                raise ValueError("Expected 'fit_id'.")
            fit = self.fitter.fits[args["fit_id"]]
            if any(equivalent_candidates(fit, prev) for prev in self.tested):
                self.duplicate_blocks += 1
                return {
                    "error": (
                        "Equivalent candidate already submitted; choose a different hypothesis "
                        "or gather residual evidence. No native submission consumed."
                    ),
                    "evidence": self.review([fit["fit_id"]]),
                }

            # Fixed-uncertainty fit sets sigma_jitter = 0.0 m/s (with per-instrument offsets
            # already modeled); supply NATIVE_JITTER_FLOOR_MS (0.1 m/s) explicitly so Stargazer's
            # formatter does not estimate spurious jitter from multi-instrument offsets.
            payload = {
                "planets": [{k: v for k, v in p.items() if k != "K_ms"} for p in fit["planets"]],
                "noise_jitter_ms": float(max(NATIVE_JITTER_FLOOR_MS, 0.0)),
            }
            text, obs, _reward, done, info = self.submission_executor(
                payload, self.environment, self.observation, 7
            )
            self.observation = obs
            self.done = bool(done)
            if info:
                self.history.append({"done": bool(done), **info})
            parsed = json.loads(text) if text.lstrip().startswith("{") else {"message": text}
            if "success" in parsed:
                self.tested.append(copy.deepcopy(fit))
                self.selection_events.append(
                    {"selected_fit_id": fit["fit_id"], "public_bic": fit["bic"]}
                )
                parsed["remaining_native_submissions"] = max(
                    0, self.environment.max_steps - len(self.tested)
                )
            return parsed

        raise ValueError(f"Unknown public tool '{name}'.")
