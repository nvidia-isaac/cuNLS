# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line evaluation runner for the cuNLS-Stargazer benchmark harness.

Connects any OpenAI-compatible chat-completions server (such as a local vLLM instance serving
``nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16``) to the Stargazer benchmark environment and
the in-process ``pycunls`` GPU orbital fitter.

Example (single task smoke validation)::

    python -m cunls_stargazer.evaluate \\
        --stargazer-root /path/to/Stargazer \\
        --base-url http://127.0.0.1:10035/v1 \\
        --model nemotron3.5-lightning \\
        --tasks seed96_diff3 seed26_diff5 \\
        --runs 1 --seeds 42 \\
        --output ./outputs/stargazer_smoke
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from openai.types.chat import ChatCompletion
import requests

from cunls_stargazer.gpu_solver import RVSolverPool, verify_gpu_solver
from cunls_stargazer.harness import (
    SYSTEM_PROMPT,
    SafeSubmissionFeedback,
    StargazerHarness,
    public_observation,
    tools,
)

# Official Stargazer resource budgets: (max_tokens, max_submissions, wall_seconds)
TIER_BUDGETS: Dict[str, Tuple[int, int, int]] = {
    "easy": (200_000, 3, 600),
    "medium": (450_000, 5, 900),
    "hard": (900_000, 10, 1_500),
    "real": (900_000, 10, 1_500),
}
MAX_ISSUED_TOOLS = 20


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _infer_tier(task_id: str, raw_json: Dict[str, Any]) -> str:
    if task_id.startswith("real_"):
        return "real"
    diff = int(raw_json.get("truth_difficulty", 0))
    if diff <= 2:
        return "easy"
    if diff <= 6:
        return "medium"
    return "hard"


def discover_tasks(stargazer_root: Path) -> List[Dict[str, Any]]:
    """Discover all synthetic and real benchmark tasks from a Stargazer repository checkout."""
    try:
        import rebound  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "discover_tasks: 'rebound' is required by Stargazer's TaskBank._apply_rv_only_compat "
            "(missing rebound silently leaves synthetic RVs in raw 3D coordinates). "
            "Fix: pip install -r python/examples/scientific_agents/stargazer/requirements.txt"
        ) from exc
    pkg = stargazer_root / "stargazer"
    synth_dir = pkg / "Stargazer_synthetic_task"
    real_dir = pkg / "Stargazer_real_data_task"
    if not real_dir.is_dir():
        real_dir = pkg / "Stargazer_real_task"
    if not synth_dir.is_dir() or not real_dir.is_dir():
        raise FileNotFoundError(
            f"discover_tasks: missing task directories under {pkg}. "
            "Fix: pass --stargazer-root pointing to a checkout of AIPS-UofT/Stargazer."
        )

    entries: List[Dict[str, Any]] = []
    for folder in (synth_dir, real_dir):
        for path in sorted(folder.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            task_id = raw.get("task_id", path.stem)
            entries.append(
                {
                    "task_id": task_id,
                    "tier": _infer_tier(task_id, raw),
                    "task_file": path,
                }
            )
    return entries


class EpisodeBudgetExceeded(RuntimeError):
    """Raised when an episode reaches its tool, token, or wall-clock limit."""


class OpenAICompatibleClient:
    """Thin chat-completions client with Stargazer message trimming and strict token accounting."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        seed: int,
        deadline: float,
        token_limit: int,
        max_tools: int = MAX_ISSUED_TOOLS,
        temperature: float = 0.1,
        top_p: float = 0.95,
        max_tokens: int = 8192,
        enable_thinking: bool = False,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.seed = int(seed)
        self.deadline = float(deadline)
        self.token_limit = int(token_limit)
        self.max_tools = int(max_tools)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.enable_thinking = bool(enable_thinking)
        self.issued_tools = 0
        self.calls = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self.session = requests.Session()
        self.session.trust_env = False

    def create(self, messages: List[Dict[str, Any]], tool_schemas: List[Dict[str, Any]]) -> ChatCompletion:
        from stargazer.agents.tabular_agent import TabularRvAgent

        if self.issued_tools >= self.max_tools:
            raise EpisodeBudgetExceeded("max_tool_calls")
        if sum(self.usage.values()) >= self.token_limit - 1000:
            raise EpisodeBudgetExceeded("token_budget")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0.0:
            raise EpisodeBudgetExceeded("max_execution_time")

        trimmed = TabularRvAgent._trim_message_history(None, copy.deepcopy(messages))
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": trimmed,
            "tools": tool_schemas,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        self.calls += 1
        response = self.session.post(
            self.url,
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=(min(10.0, remaining), min(180.0, remaining)),
        )
        response.raise_for_status()
        raw = response.json()
        usage = raw.get("usage") or {}
        self.usage["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
        self.usage["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)

        parsed = ChatCompletion.model_validate(raw)
        msg = parsed.choices[0].message
        calls = msg.tool_calls or []
        allowed = self.max_tools - self.issued_tools
        if len(calls) > allowed:
            msg.tool_calls = calls[:allowed]
        self.issued_tools += len(msg.tool_calls or [])
        return parsed


import copy  # noqa: E402


def build_initial_messages(
    public_obs: Dict[str, Any],
    harness: StargazerHarness,
    tokens: int,
    submissions: int,
    seconds: int,
    max_tools: int = MAX_ISSUED_TOOLS,
) -> List[Dict[str, Any]]:
    """Construct the initial system and user messages for an episode."""
    system = (
        f"{SYSTEM_PROMPT} Episode limits: {max_tools} issued tools, "
        f"{tokens} cumulative provider tokens checked between requests, "
        f"{seconds} seconds, {submissions} native submissions."
    )
    summary = {
        "observations": len(public_obs["times_days"]),
        "timespan_days": float(np.ptp(public_obs["times_days"])),
        "instruments": sorted(set(public_obs["instruments"])),
        "star_mass_sun": public_obs["meta"]["star_mass_sun"],
        "median_sigma_ms": float(np.median(public_obs["sigmas_ms"])),
    }
    user = (
        f"Infer this system. Public summary: {json.dumps(summary)} "
        f"Initial ledger: {json.dumps(harness.review())}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def run_episode(
    task_meta: Dict[str, Any],
    run_idx: int,
    seed: int,
    output_dir: Path,
    base_url: str,
    model: str,
    api_key: str,
    solver_pool: RVSolverPool,
    adequacy_guidance: bool = True,
) -> Dict[str, Any]:
    """Execute a single Stargazer episode and record public traces + offline verification."""
    from stargazer.bank import TaskBank
    from stargazer.env import RvEnv

    case = task_meta["task_id"]
    tier = task_meta["tier"]
    task_file: Path = task_meta["task_file"]
    ep_dir = output_dir / "episodes" / f"run{run_idx}" / case
    ep_dir.mkdir(parents=True, exist_ok=True)
    if (ep_dir / "result.json").exists():
        return json.loads((ep_dir / "result.json").read_text(encoding="utf-8"))

    tokens, submissions, seconds = TIER_BUDGETS[tier]
    task = TaskBank(str(task_file.parent)).load_task(case)
    environment = RvEnv(task=task, submission_mode="params_and_model", max_steps=submissions)

    feedback = SafeSubmissionFeedback()
    harness = StargazerHarness(
        environment,
        solver_pool=solver_pool,
        audit_path=ep_dir / "gpu_calls.jsonl",
        submission_executor=feedback,
        adequacy_guidance=adequacy_guidance,
    )
    public_obs = public_observation(harness.observation)
    _write_json(ep_dir / "public_observation.json", public_obs)

    started = time.monotonic()
    client = OpenAICompatibleClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        seed=seed,
        deadline=started + seconds,
        token_limit=tokens,
    )
    tool_schemas = tools()
    messages = build_initial_messages(public_obs, harness, tokens, submissions, seconds)

    stop_reason: Optional[str] = None
    error_msg: Optional[str] = None
    invalid_actions = 0
    text_only_turns = 0

    try:
        while client.issued_tools < MAX_ISSUED_TOOLS and time.monotonic() < client.deadline - 2.0 and not harness.done:
            if sum(client.usage.values()) >= tokens - 1000:
                stop_reason = "token_budget"
                break
            response = client.create(messages, tool_schemas)
            msg = response.choices[0].message
            calls = msg.tool_calls or []

            assistant_entry: Dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if calls:
                assistant_entry["tool_calls"] = [c.model_dump() for c in calls]
            messages.append(assistant_entry)

            if not calls:
                text_only_turns += 1
                if text_only_turns >= 2:
                    messages.append(
                        {"role": "user", "content": "Continue with a public tool or submit a saved fit."}
                    )
                    text_only_turns = 0
                continue

            text_only_turns = 0
            for call in calls:
                harness.last_arguments = None
                harness.budget = {
                    "remaining_issued_tools": MAX_ISSUED_TOOLS - client.issued_tools,
                    "remaining_tokens": max(0, tokens - sum(client.usage.values())),
                }
                try:
                    raw_args = json.loads(call.function.arguments) if call.function.arguments else {}
                    tool_result = harness.step(call.function.name, raw_args)
                except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                    tool_result = {"error": f"{type(exc).__name__}: {exc}"}
                invalid_actions += int(bool(tool_result.get("error")))

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(tool_result, allow_nan=False),
                    }
                )
                with (ep_dir / "tool_events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                                "normalized_arguments": harness.last_arguments,
                                "result": tool_result,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                if harness.done:
                    break
    except EpisodeBudgetExceeded as exc:
        stop_reason = str(exc)
    except Exception as exc:
        stop_reason = "runtime_failure"
        error_msg = f"{type(exc).__name__}: {exc}"

    if stop_reason is None:
        if harness.done:
            stop_reason = "env_done"
        elif client.issued_tools >= MAX_ISSUED_TOOLS:
            stop_reason = "max_tool_calls"
        else:
            stop_reason = "max_execution_time"

    _write_json(
        ep_dir / "trace.json",
        {
            "messages": messages,
            "tools": tool_schemas,
            "public_history": harness.history,
            "fits": {k: { fk: fv for fk, fv in v.items() if fk != "state" } for k, v in harness.fitter.fits.items()},
            "selection_events": harness.selection_events,
            "final_evidence": harness.review(),
            "stop_reason": stop_reason,
        },
    )

    n_truth = len(environment.task.config.planets)
    strict_passes: List[bool] = []
    for sub in feedback.private_history:
        pairs = (((sub.get("metrics") or {}).get("matching") or {}).get("assignment") or {}).get("pairs", [])
        strict_score = (
            sum(math.exp(-float(pair[2])) for pair in pairs) / n_truth if n_truth > 0 else 1.0
        )
        strict_passes.append(bool(sub.get("success") and strict_score >= 0.8))

    _write_json(
        ep_dir / "private_verification.json",
        {"history": feedback.private_history, "scope": "Computed strictly offline after episode termination."},
    )

    result = {
        "harness": "cunls-stargazer",
        "model": model,
        "run": run_idx,
        "seed": seed,
        "task_id": case,
        "tier": tier,
        "native_success": any(bool(r.get("success")) for r in feedback.private_history),
        "strict_success": any(strict_passes),
        "native_env_done": harness.done,
        "submission_count": len(feedback.private_history),
        "issued_tools": client.issued_tools,
        "model_calls": client.calls,
        "usage": client.usage,
        "gpu_fit_calls": harness.fitter.gpu_calls,
        "gpu_optimizer_starts": harness.fitter.optimizer_starts,
        "duplicate_blocks": harness.duplicate_blocks,
        "invalid_actions": invalid_actions,
        "error": error_msg,
        "stop_reason": stop_reason,
        "wall_seconds": time.monotonic() - started,
        "utc": _utc_now(),
    }
    _write_json(ep_dir / "result.json", result)
    return result


def summarize_results(rows: Sequence[Dict[str, Any]], planned: int, runs: int) -> Dict[str, Any]:
    """Aggregate Official (Eq. 3) and Strict (Eq. 5) pass rates across Stargazer tiers."""
    tiers: Dict[str, Any] = {}
    for tier in ("easy", "medium", "hard", "real"):
        sub = [r for r in rows if r["tier"] == tier]
        if not sub:
            continue
        task_ids = {r["task_id"] for r in sub}
        n_ep = len(sub)
        native = sum(bool(r.get("native_success")) for r in sub)
        strict = sum(bool(r.get("strict_success")) for r in sub)
        done = sum(bool(r.get("native_env_done")) for r in sub)
        any_native = {r["task_id"] for r in sub if r.get("native_success")}
        tiers[tier] = {
            "episodes": n_ep,
            "native_passes": native,
            "strict_passes": strict,
            "pass_rate_percent": round(100.0 * native / n_ep, 2),
            "strict_pass_rate_percent": round(100.0 * strict / n_ep, 2),
            "env_done_percent": round(100.0 * done / n_ep, 2),
            "pass_at_k_percent": round(100.0 * len(any_native) / len(task_ids), 2) if runs > 1 else None,
            "errors": sum(bool(r.get("error")) for r in sub),
        }
    return {
        "planned_episodes": planned,
        "completed_episodes": len(rows),
        "native_passes": sum(bool(r.get("native_success")) for r in rows),
        "strict_passes": sum(bool(r.get("strict_success")) for r in rows),
        "errors": sum(bool(r.get("error")) for r in rows),
        "total_gpu_starts": sum(int(r.get("gpu_optimizer_starts", 0)) for r in rows),
        "tiers": tiers,
        "rows": list(rows),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stargazer-root",
        type=Path,
        default=os.environ.get("STARGAZER_ROOT"),
        required=os.environ.get("STARGAZER_ROOT") is None,
        help="Path to checkout of AIPS-UofT/Stargazer (or set STARGAZER_ROOT).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:10035/v1"),
        help="OpenAI-compatible API base URL (default: http://127.0.0.1:10035/v1).",
    )
    parser.add_argument("--model", required=True, help="Served model identifier.")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "token-local"),
        help="Bearer API key for the chat endpoint.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory for episode logs.")
    parser.add_argument("--tasks", nargs="+", help="Optional explicit task IDs to evaluate.")
    parser.add_argument(
        "--tier",
        choices=("all", "easy", "medium", "hard", "real"),
        default="all",
        help="Filter tasks by difficulty tier when --tasks is omitted.",
    )
    parser.add_argument("--runs", type=int, default=3, help="Number of seeded runs per task (default: 3).")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Decoding seeds per run (default: 42 43 44).",
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index for pycunls RV solver.")
    parser.add_argument(
        "--no-adequacy-guidance",
        action="store_true",
        help="Disable optional provisional_adequate_fit_id field in ledger reviews.",
    )
    args = parser.parse_args(argv)

    if len(args.seeds) < args.runs:
        parser.error(f"--seeds must supply at least --runs ({args.runs}) values.")

    sg_root = args.stargazer_root.resolve()
    sys.path.insert(0, str(sg_root))
    all_tasks = discover_tasks(sg_root)
    by_id = {t["task_id"]: t for t in all_tasks}

    if args.tasks:
        missing = [tid for tid in args.tasks if tid not in by_id]
        if missing:
            parser.error(f"Unknown task IDs: {missing}")
        selected_tasks = [by_id[tid] for tid in args.tasks]
    elif args.tier == "all":
        selected_tasks = all_tasks
    else:
        selected_tasks = [t for t in all_tasks if t["tier"] == args.tier]

    args.output.mkdir(parents=True, exist_ok=True)
    qual = verify_gpu_solver(device=args.device)
    _write_json(args.output / "gpu_qualification.json", qual)

    pool = RVSolverPool(device=args.device)
    planned = len(selected_tasks) * args.runs
    completed_rows: List[Dict[str, Any]] = []

    for run_idx in range(args.runs):
        seed = args.seeds[run_idx]
        for task_meta in selected_tasks:
            res = run_episode(
                task_meta=task_meta,
                run_idx=run_idx,
                seed=seed,
                output_dir=args.output,
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key,
                solver_pool=pool,
                adequacy_guidance=not args.no_adequacy_guidance,
            )
            completed_rows.append(res)
            summary = summarize_results(completed_rows, planned=planned, runs=args.runs)
            _write_json(args.output / "RESULTS.json", summary)
            status = "PASS" if res["native_success"] else "FAIL"
            print(
                f"[{len(completed_rows)}/{planned}] run{run_idx} {res['task_id']} ({res['tier']}): "
                f"{status} | strict={res['strict_success']} | tools={res['issued_tools']} | "
                f"subs={res['submission_count']} | starts={res['gpu_optimizer_starts']} | "
                f"wall={res['wall_seconds']:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
