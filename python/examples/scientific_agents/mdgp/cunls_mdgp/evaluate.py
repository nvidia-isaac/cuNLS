# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line evaluation runner for the cuNLS-MDGP scientific agent harness.

Connects any OpenAI-compatible chat-completions server (such as a local vLLM server hosting
``nvidia/Nemotron-Labs-Cascade-3-30B-A3B`` or its LoRA-adapted checkpoint) to the in-process
``pycunls`` GPU molecular distance geometry harness, and also provides a deterministic
``--mode fixed-workflow`` non-LLM ablation.

Example (local Nemotron Cascade 3 agent on all 30 MDGP.jl instances)::

    python -m cunls_mdgp.evaluate \\
        --dataset-root /path/to/MDGP_multistart/dataset \\
        --base-url http://127.0.0.1:8000/v1 \\
        --model nemotron-cascade-3 \\
        --api-key token-local \\
        --output ./outputs/mdgp_cascade3_eval
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import threading
import time
import urllib.parse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

from cunls_mdgp.harness import (
    HARNESS_NAME,
    SYSTEM_PROMPT,
    MDGPHarness,
    _json_safe,
    tools,
)
from cunls_mdgp.kinematics import MDGPInstance, load_mdgp_instance

_DUMMY_API_KEYS = {"", "empty", "none", "token-local", "dummy", "local"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    lowered = hostname.strip().lower()
    if lowered == "localhost":
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def _validate_endpoint_security(base_url: str, api_key: str) -> None:
    """Require HTTPS for real credentials or remote hosts; reject embedded URL credentials."""
    parsed = urllib.parse.urlsplit(base_url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"evaluate: invalid base_url {base_url!r} (expected http(s)://host[:port]/...). "
            "Fix: pass a valid HTTPS endpoint or loopback HTTP URL."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            "evaluate: embedded userinfo credentials in base_url are not allowed. "
            "Fix: pass credentials via --api-key or OPENAI_API_KEY."
        )
    key_norm = (api_key or "").strip().lower()
    if scheme == "https":
        return
    if _is_loopback_host(parsed.hostname) and key_norm in _DUMMY_API_KEYS:
        return
    raise ValueError(
        f"evaluate: refusing cleartext HTTP for {base_url!r} with a non-dummy API key or remote host. "
        "Fix: use https:// for remote endpoints, or loopback http://127.0.0.1 with --api-key token-local."
    )


def discover_mdgp_instances(
    dataset_root: Path, subset_ids: Sequence[str] | None = None
) -> list[MDGPInstance]:
    """Load and sort MDGP.jl dataset folders by (n_atoms, n_edges, name)."""
    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"discover_mdgp_instances: dataset directory {dataset_root} does not exist."
        )
    wanted = {s.strip() for s in subset_ids} if subset_ids else None
    instances: list[MDGPInstance] = []
    for child in sorted(dataset_root.iterdir()):
        if not child.is_dir():
            continue
        if wanted is not None and child.name not in wanted:
            continue
        instances.append(load_mdgp_instance(child))
    instances.sort(key=lambda inst: (inst.n_atoms, inst.n_edges, inst.name))
    return instances


def run_fixed_workflow_episode(
    instance: MDGPInstance,
    *,
    device: str = "cuda:0",
    audit_path: Path | None = None,
) -> dict[str, Any]:
    """Non-LLM fixed-schedule baseline executing the exact same public harness tools."""
    t0 = time.perf_counter()
    harness = MDGPHarness(instance, device=device, audit_path=audit_path)
    info = harness.execute("inspect_restraint_graph", {})
    n_atoms = int(info["n_atoms"])
    count = 64 if n_atoms < 800 else 96

    samp = harness.execute(
        "sample_conformations",
        {"mode": "constructive", "count": count, "temperature": 0.03, "seed": 11},
    )
    ens_id = samp["ensemble_id"]

    if n_atoms <= 220:
        schedule = [(12, 4.0, 0.5, 1.0, 160), (None, 12.0, 1.0, 2.5, 300)]
    else:
        schedule = [
            (6, 4.0, 0.2, 0.5, 140),
            (18, 4.0, 0.5, 1.0, 180),
            (50, 6.0, 0.8, 1.5, 220),
            (120, 8.0, 1.0, 2.0, 220),
            (None, 14.0, 1.0, 2.5, 350),
        ]

    for sep, pw, vw, dw, iters in schedule:
        res_c = harness.execute(
            "solve_cartesian_stage",
            {
                "source_id": ens_id,
                "max_seq_sep": sep,
                "pred_weight": pw,
                "vdw_weight": vw,
                "dihedral_weight": dw,
                "max_iterations": iters,
            },
        )
        ens_id = res_c["ensemble_id"]

    tor = harness.execute(
        "solve_torsion_stage",
        {"source_id": ens_id, "top_k": 6, "max_inner_iterations": 55, "window_sweeps": 2},
    )
    best_cid = tor["best_candidate_id"]
    insp = harness.execute("inspect_candidate", {"candidate_id": best_cid})

    # If any distance restraint remains violated, run one Cartesian + torsion re-relaxation cycle
    if int(insp["metrics"]["violated_edges"]) > 0:
        res_c2 = harness.execute(
            "solve_cartesian_stage",
            {
                "source_id": tor["ensemble_id"],
                "max_seq_sep": None,
                "pred_weight": 16.0,
                "vdw_weight": 1.0,
                "dihedral_weight": 3.0,
                "max_iterations": 250,
            },
        )
        tor2 = harness.execute(
            "solve_torsion_stage",
            {
                "source_id": res_c2["ensemble_id"],
                "top_k": 6,
                "max_inner_iterations": 60,
                "window_sweeps": 2,
            },
        )
        if float(tor2["best_candidate"]["lde"]) < float(tor["best_candidate"]["lde"]):
            best_cid = tor2["best_candidate_id"]

    harness.execute("submit_conformation", {"candidate_id": best_cid})
    outcome = harness.episode_outcome()
    return {
        "instance": instance.name,
        "n_atoms": instance.n_atoms,
        "n_edges": instance.n_edges,
        "mode": "fixed-workflow",
        "turns": len(harness.history),
        "tool_calls": len(harness.history),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        **outcome,
    }


def run_llm_episode(
    instance: MDGPInstance,
    *,
    client: OpenAI,
    model: str,
    device: str = "cuda:0",
    max_turns: int = 18,
    max_tokens_per_turn: int = 2048,
    temperature: float = 0.2,
    top_p: float | None = None,
    enable_thinking: bool | None = None,
    audit_path: Path | None = None,
    transcript_path: Path | None = None,
    gpu_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """Run one multi-turn LLM tool-calling episode on ``instance``."""
    t0 = time.perf_counter()
    harness = MDGPHarness(instance, device=device, audit_path=audit_path)
    tool_schemas = tools()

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

    total_prompt_tokens = 0
    total_completion_tokens = 0
    tool_calls_count = 0
    turns_used = 0
    api_errors: list[str] = []

    extra_body: dict[str, Any] = {}
    if enable_thinking is not None:
        extra_body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

    for turn in range(1, max_turns + 1):
        if harness.done:
            break
        turns_used = turn
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tool_schemas,
            "tool_choice": "auto",
            "max_tokens": max_tokens_per_turn,
            "temperature": temperature,
        }
        if top_p is not None:
            kwargs["top_p"] = float(top_p)
        if extra_body:
            kwargs["extra_body"] = extra_body

        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            api_errors.append(str(exc))
            break

        if resp.usage is not None:
            total_prompt_tokens += int(resp.usage.prompt_tokens or 0)
            total_completion_tokens += int(resp.usage.completion_tokens or 0)

        msg = resp.choices[0].message
        assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if isinstance(reasoning, str) and reasoning.strip():
            assistant_entry["reasoning_content"] = reasoning
        tcalls = msg.tool_calls or []

        if tcalls:
            executed_tcalls: list[dict[str, Any]] = []
            tool_messages: list[dict[str, Any]] = []
            for tc in tcalls:
                tool_calls_count += 1
                executed_tcalls.append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                )
                if gpu_lock is not None:
                    with gpu_lock:
                        res = harness.execute(tc.function.name, tc.function.arguments)
                else:
                    res = harness.execute(tc.function.name, tc.function.arguments)
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.function.name,
                        "content": json.dumps(_json_safe(res), allow_nan=False),
                    }
                )
                if harness.done:
                    break
            assistant_entry["tool_calls"] = executed_tcalls
            messages.append(assistant_entry)
            messages.extend(tool_messages)
            if turn == max_turns - 1 and not harness.submissions and not harness.done:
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
        else:
            messages.append(assistant_entry)
            # Nudge once if model produced prose without calling submit_conformation
            if not harness.submissions and turn < max_turns:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "No conformation has been submitted yet. Continue using tools or "
                            "call submit_conformation(candidate_id) on your best stereochemically "
                            "valid candidate."
                        ),
                    }
                )
            else:
                break

    if transcript_path is not None:
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(
            json.dumps({"instance": instance.name, "model": model, "messages": messages}, indent=2)
            + "\n",
            encoding="utf-8",
        )

    outcome = harness.episode_outcome()
    return {
        "instance": instance.name,
        "n_atoms": instance.n_atoms,
        "n_edges": instance.n_edges,
        "mode": "llm",
        "model": model,
        "turns": turns_used,
        "tool_calls": tool_calls_count,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "api_errors": api_errors,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        **outcome,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate cuNLS-MDGP scientific agent harness.")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Path to MDGP dataset root.")
    parser.add_argument(
        "--mode",
        choices=("llm", "fixed-workflow"),
        default="llm",
        help="Run LLM agent ('llm') or non-LLM fixed homotopy ablation ('fixed-workflow').",
    )
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", type=str, default="nemotron-cascade-3")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--instances", nargs="*", default=None, help="Optional PDB ID subset.")
    parser.add_argument("--max-turns", type=int, default=18)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument(
        "--thinking",
        choices=("auto", "on", "off"),
        default="auto",
        help="Optional chat_template_kwargs.enable_thinking toggle for Nemotron models.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent HTTP agent workers (GPU tool execution serialized via lock).",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    instances = discover_mdgp_instances(args.dataset_root, args.instances)
    if not instances:
        raise ValueError(f"No matching MDGP instances found under {args.dataset_root}.")

    args.output.mkdir(parents=True, exist_ok=True)
    api_key = (
        args.api_key
        if args.api_key is not None
        else os.environ.get("OPENAI_API_KEY", "token-local")
    )
    if args.mode == "llm":
        _validate_endpoint_security(args.base_url, api_key)

    enable_thinking: bool | None = None
    if args.thinking == "on":
        enable_thinking = True
    elif args.thinking == "off":
        enable_thinking = False

    gpu_lock = threading.Lock()
    records: list[dict[str, Any]] = []

    def _run_one(inst: MDGPInstance) -> dict[str, Any]:
        audit_p = args.output / "audits" / f"{inst.name}.jsonl"
        trans_p = args.output / "transcripts" / f"{inst.name}.json"
        if args.mode == "fixed-workflow":
            with gpu_lock:
                return run_fixed_workflow_episode(inst, device=args.device, audit_path=audit_p)
        local_client = OpenAI(base_url=args.base_url, api_key=api_key, timeout=180.0)
        return run_llm_episode(
            inst,
            client=local_client,
            model=args.model,
            device=args.device,
            max_turns=args.max_turns,
            max_tokens_per_turn=args.max_tokens,
            temperature=args.temperature,
            enable_thinking=enable_thinking,
            audit_path=audit_p,
            transcript_path=trans_p,
            gpu_lock=gpu_lock if args.workers > 1 else None,
        )

    workers = max(1, int(args.workers))
    if workers == 1:
        for idx, inst in enumerate(instances, 1):
            rec = _run_one(inst)
            records.append(rec)
            off_n = sum(1 for r in records if r["official_pass"])
            str_n = sum(1 for r in records if r["strict_pass"])
            print(
                f"[{idx:2d}/{len(instances):2d}] {inst.name:4s} (n={inst.n_atoms:4d}) | "
                f"sub={rec['submitted']} | MDE={rec['mde']:.2e}, LDE={rec['lde']:.2e} | "
                f"official={rec['official_pass']}, strict={rec['strict_pass']} | "
                f"turns={rec['turns']}, tools={rec['tool_calls']}, {rec['wall_seconds']:.1f}s "
                f"(running: official {off_n}/{idx}, strict {str_n}/{idx})",
                flush=True,
            )
            summary = {
                "harness": HARNESS_NAME,
                "timestamp_utc": _utc_now(),
                "mode": args.mode,
                "model": args.model if args.mode == "llm" else "fixed-workflow",
                "completed": idx,
                "total": len(instances),
                "official_pass_count": off_n,
                "strict_pass_count": str_n,
                "submitted_count": sum(1 for r in records if r["submitted"]),
                "episodes": records,
            }
            (args.output / "summary.json").write_text(
                json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
    else:
        order_map = {inst.name: i for i, inst in enumerate(instances)}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, inst): inst for inst in instances}
            for idx, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                records.append(rec)
                records.sort(key=lambda r: order_map[r["instance"]])
                off_n = sum(1 for r in records if r["official_pass"])
                str_n = sum(1 for r in records if r["strict_pass"])
                print(
                    f"[{idx:2d}/{len(instances):2d}] {rec['instance']:4s} (n={rec['n_atoms']:4d}) | "
                    f"sub={rec['submitted']} | MDE={rec['mde']:.2e}, LDE={rec['lde']:.2e} | "
                    f"official={rec['official_pass']}, strict={rec['strict_pass']} | "
                    f"turns={rec['turns']}, tools={rec['tool_calls']}, {rec['wall_seconds']:.1f}s "
                    f"(running: official {off_n}/{idx}, strict {str_n}/{idx})",
                    flush=True,
                )
                summary = {
                    "harness": HARNESS_NAME,
                    "timestamp_utc": _utc_now(),
                    "mode": args.mode,
                    "model": args.model if args.mode == "llm" else "fixed-workflow",
                    "completed": idx,
                    "total": len(instances),
                    "official_pass_count": off_n,
                    "strict_pass_count": str_n,
                    "submitted_count": sum(1 for r in records if r["submitted"]),
                    "episodes": records,
                }
                (args.output / "summary.json").write_text(
                    json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
