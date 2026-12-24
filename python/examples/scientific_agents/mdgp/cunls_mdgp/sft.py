# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-leakage synthetic SFT data generation and direct FP8-base LoRA fine-tuning for Nemotron Nano.

Provides two reproducible CLI subcommands for adapting ``nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8``
on NVIDIA GPUs without touching any ``MDGP.jl`` benchmark protein:

1. ``python -m cunls_mdgp.sft collect`` — Generates procedurally synthesized polypeptide MDGP
   instances (:func:`cunls_mdgp.synthetic.make_synthetic_mdgp_instance` across 60–950 atoms,
   zero PDB overlap with ``MDGP.jl``), executes tool-calling rollouts through :class:`MDGPHarness`
   (combining optional frontier teacher rollouts with GPU-verified adaptive sequence-separation
   continuation and post-inspection recovery episodes), and retains strictly ``strict_pass=True``
   trajectories split by seed into ``train.jsonl`` and ``val.jsonl``.

2. ``python -m cunls_mdgp.sft train`` — Loads ``nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8``
   directly onto the user's visible CUDA device(s) (keeping all routed MoE experts in native
   1-byte ``float8_e4m3fn`` buffers — ~31.5 GiB total weight footprint — while training
   ``bfloat16`` PEFT LoRA adapters on ``q_proj``, ``k_proj``, ``v_proj``, and ``o_proj`` with
   exact prefix-verified assistant-action masking), saving a standard PEFT adapter ready for
   ``vllm serve ... --enable-lora --lora-modules``.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np

# All 30 official MDGP.jl PDB identifiers — explicitly forbidden in SFT train/val splits.
MDGP_BENCHMARK_PDB_IDS = frozenset(
    {
        "1E0Q", "1HO7", "1LFC", "1MMC", "6HKA", "1SPF", "1C56", "2LKS", "7EAU", "6QBK",
        "2KNX", "7PQW", "2EGE", "2YRT", "2KW9", "1KCY", "2N2N", "2N9D", "2EBT", "1J0F",
        "8VRC", "2VB5", "2J4M", "1OM2", "1A66", "1BC9", "1JCU", "1AP8", "1EZA", "1AH2",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_tool_turn(
    messages: List[Dict[str, Any]],
    harness: MDGPHarness,
    name: str,
    arguments: Dict[str, Any],
    rationale: str = "",
) -> Dict[str, Any]:
    """Append one assistant tool-call message and its real GPU tool response to ``messages``."""
    call_id = f"call_{uuid.uuid4().hex[:16]}"
    arg_json = json.dumps(arguments, separators=(", ", ": "), allow_nan=False)
    messages.append(
        {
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
    )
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


def run_synthetic_expert_episode(
    instance: MDGPInstance,
    *,
    variant: int = 0,
    device: str = "cuda:0",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Execute a GPU-verified adaptive continuation episode on a synthetic polypeptide.

    Demonstrates size- and density-aware ensemble sizing, sequence-separation homotopy on the
    whole ensemble ``ens-*`` (rather than a single raw candidate), exact NeRF manifold projection,
    post-projection diagnostic inspection, and closed-loop recovery when residual strain remains.
    """
    from cunls_mdgp.harness import MDGPHarness, SYSTEM_PROMPT

    harness = MDGPHarness(instance, device=device)
    messages: List[Dict[str, Any]] = [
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

    info = _make_tool_turn(messages, harness, "inspect_restraint_graph", {})
    n_atoms = int(info["n_atoms"])
    vdw_count = int(info["edge_breakdown"]["vdw_lower_bounds"])
    max_sep = int(info["edge_breakdown"]["max_seq_sep"])

    modes = ("constructive", "constructive", "mixed")
    mode = modes[variant % len(modes)]
    count = 48 if n_atoms <= 180 else (64 if n_atoms < 650 else 96)
    seed = 11 + 7 * (variant % 3)

    skip_supervision_before_msg_idx = 0
    if variant % 4 == 3 and n_atoms >= 300:
        # Construct an out-of-distribution / suboptimal probe prefix (NOT supervised in
        # target_assistant_indices!) so the model learns DAGGER-style recovery from
        # elevated LDE in inspect_candidate or failed submit_conformation states without
        # ever imitating the weak probe itself.
        probe_samp = _make_tool_turn(
            messages,
            harness,
            "sample_conformations",
            {"mode": "random_coil", "count": 8, "temperature": 0.05, "seed": seed + 3},
        )
        probe_c = _make_tool_turn(
            messages,
            harness,
            "solve_cartesian_stage",
            {
                "source_id": probe_samp["ensemble_id"],
                "max_seq_sep": None,
                "pred_weight": 6.0,
                "vdw_weight": 1.0,
                "dihedral_weight": 1.5,
                "loss": "l2",
                "max_iterations": 80,
            },
        )
        probe_t = _make_tool_turn(
            messages,
            harness,
            "solve_torsion_stage",
            {
                "source_id": probe_c["ensemble_id"],
                "top_k": 2,
                "loss": "l2",
                "max_inner_iterations": 25,
                "window_sweeps": 1,
            },
        )
        probe_cid = probe_t["best_candidate_id"]
        probe_insp = _make_tool_turn(messages, harness, "inspect_candidate", {"candidate_id": probe_cid})
        if float(probe_insp["metrics"]["lde"]) <= 0.008:
            _make_tool_turn(messages, harness, "submit_conformation", {"candidate_id": probe_cid})
            return harness.episode_outcome(), messages, 0
        if variant % 8 == 7:
            # Also teach post-submission recovery when remaining_submissions > 0
            sub0 = _make_tool_turn(messages, harness, "submit_conformation", {"candidate_id": probe_cid})
            if sub0.get("done"):
                return harness.episode_outcome(), messages, 0
        skip_supervision_before_msg_idx = len(messages)

    samp_seed = 29 if skip_supervision_before_msg_idx > 0 else 11
    samp = _make_tool_turn(
        messages,
        harness,
        "sample_conformations",
        {
            "mode": mode if n_atoms < 650 else "constructive",
            "count": count,
            "temperature": 0.03,
            "seed": samp_seed,
        },
    )
    ens_id = samp["ensemble_id"]

    loss_choice = "huber" if (variant % 3 == 1 and n_atoms < 650) else "l2"

    if n_atoms <= 220 and vdw_count < 400:
        schedule = [
            (min(12, max(4, max_sep // 2)), 4.0, 0.5, 1.0, 160),
            (None, 12.0, 1.0, 2.5, 300),
        ]
    else:
        schedule = [
            (6, 4.0, 0.2, 0.5, 140),
            (18, 4.0, 0.5, 1.0, 180),
            (50, 6.0, 0.8, 1.5, 220),
            (120, 8.0, 1.0, 2.0, 220),
            (None, 14.0, 1.0, 2.5, 350),
        ]

    for sep, pw, vw, dw, iters in schedule:
        stage_args: Dict[str, Any] = {
            "source_id": ens_id,
            "max_seq_sep": sep,
            "pred_weight": pw,
            "vdw_weight": vw,
            "dihedral_weight": dw,
            "loss": loss_choice if sep is not None else "l2",
            "max_iterations": iters,
        }
        res_c = _make_tool_turn(messages, harness, "solve_cartesian_stage", stage_args)
        ens_id = res_c["ensemble_id"]

    tor = _make_tool_turn(
        messages,
        harness,
        "solve_torsion_stage",
        {
            "source_id": ens_id,
            "top_k": 6,
            "loss": "l2",
            "max_inner_iterations": 55 if n_atoms < 800 else 65,
            "window_sweeps": 2,
        },
    )
    best_cid = tor["best_candidate_id"]
    insp = _make_tool_turn(messages, harness, "inspect_candidate", {"candidate_id": best_cid})

    # Closed-loop diagnostic check: refine further if LDE > 0.008 or ambiguous sign coupling is elevated
    if float(insp["metrics"]["lde"]) > 0.008:
        coupled = insp.get("coupled_ambiguous_sign_atoms") or []
        if coupled and float(coupled[0]["kinematic_violation_coupling"]) > 0.005:
            top_flip = [int(coupled[0]["atom_0based"])]
            tor_flip = _make_tool_turn(
                messages,
                harness,
                "solve_torsion_stage",
                {
                    "source_id": best_cid,
                    "top_k": 1,
                    "flip_atoms": top_flip,
                    "loss": "l2",
                    "max_inner_iterations": 60,
                    "window_sweeps": 2,
                },
            )
            cmp_res = _make_tool_turn(
                messages,
                harness,
                "compare_candidates",
                {"candidate_ids": [best_cid, tor_flip["best_candidate_id"]]},
            )
            if float(tor_flip["best_candidate"]["lde"]) < float(
                harness.candidates[best_cid]["eval"]["lde"]
            ):
                best_cid = tor_flip["best_candidate_id"]

        if float(harness.candidates[best_cid]["eval"]["lde"]) > 0.008:
            res_c2 = _make_tool_turn(
                messages,
                harness,
                "solve_cartesian_stage",
                {
                    "source_id": tor["ensemble_id"],
                    "max_seq_sep": None,
                    "pred_weight": 16.0,
                    "vdw_weight": 1.0,
                    "dihedral_weight": 3.0,
                    "loss": "l2",
                    "max_iterations": 260,
                },
            )
            tor2 = _make_tool_turn(
                messages,
                harness,
                "solve_torsion_stage",
                {
                    "source_id": res_c2["ensemble_id"],
                    "top_k": 6,
                    "loss": "l2",
                    "max_inner_iterations": 65,
                    "window_sweeps": 2,
                },
            )
            _make_tool_turn(
                messages,
                harness,
                "compare_candidates",
                {"candidate_ids": [best_cid, tor2["best_candidate_id"]]},
            )
            if float(tor2["best_candidate"]["lde"]) < float(
                harness.candidates[best_cid]["eval"]["lde"]
            ):
                best_cid = tor2["best_candidate_id"]

    _make_tool_turn(messages, harness, "submit_conformation", {"candidate_id": best_cid})
    return harness.episode_outcome(), messages, skip_supervision_before_msg_idx


def _strip_assistant_prose_for_fast_nano(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize assistant turns to concise direct tool calls for fast ``enable_thinking=False`` SFT."""
    cleaned: List[Dict[str, Any]] = []
    for msg in messages:
        entry = copy.deepcopy(msg)
        if entry.get("role") == "assistant" and entry.get("tool_calls"):
            entry["content"] = ""
        cleaned.append(entry)
    return cleaned


def collect_synthetic_sft_dataset(
    output_dir: Path,
    *,
    num_train_episodes: int = 36,
    num_val_episodes: int = 8,
    source: str = "hybrid",
    teacher_base_url: str = "https://inference-api.nvidia.com/v1",
    teacher_model: str = "nvidia/nvidia/nemotron-3.5-super-vl",
    teacher_api_key: Optional[str] = None,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Generate GPU-verified zero-leakage synthetic SFT train/val JSONL datasets."""
    from cunls_mdgp.evaluate import _validate_endpoint_security, run_llm_episode
    from cunls_mdgp.harness import tools
    from cunls_mdgp.synthetic import make_synthetic_mdgp_instance

    output_dir.mkdir(parents=True, exist_ok=True)
    tool_schemas = tools()

    residue_tiers = [14, 24, 38, 56, 80, 110, 150, 195, 235, 270]
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    teacher_client = None
    if source in ("teacher", "hybrid"):
        from openai import OpenAI

        key = (
            teacher_api_key
            if teacher_api_key is not None
            else os.environ.get("NVIDIA_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
        )
        if key:
            _validate_endpoint_security(teacher_base_url, key)
            teacher_client = OpenAI(base_url=teacher_base_url, api_key=key, timeout=180.0)

    total_needed = num_train_episodes + num_val_episodes
    attempt = 0
    accepted = 0
    rejected = 0

    while len(train_rows) < num_train_episodes or len(val_rows) < num_val_episodes:
        attempt += 1
        if attempt > total_needed * 3:
            break
        is_val = len(val_rows) < num_val_episodes and (attempt % 5 == 0 or len(train_rows) >= num_train_episodes)
        split = "validation" if is_val else "train"
        # Disjoint seed ranges: train uses [1000..4999], validation uses [8000..9999]
        seed = (8000 + attempt * 13) if is_val else (1000 + attempt * 17)
        n_res = residue_tiers[(attempt - 1) % len(residue_tiers)]
        inst, _ = make_synthetic_mdgp_instance(
            n_residues=n_res,
            seed=seed,
            noe_cutoff_angstrom=5.2 if (attempt % 2 == 0) else 5.6,
            noe_rel_halfwidth=0.05 if (attempt % 3 == 0) else 0.07,
        )
        if inst.name in MDGP_BENCHMARK_PDB_IDS:
            raise AssertionError(f"Forbidden benchmark ID collision: {inst.name}")

        use_teacher = (
            source == "teacher"
            or (source == "hybrid" and teacher_client is not None and (attempt % 3 == 0) and n_res <= 95)
        )
        origin = "teacher_35vl" if use_teacher else "continuation_expert"

        skip_until_idx = 0
        if use_teacher and teacher_client is not None:
            tmp_trans = output_dir / "_tmp_teacher_transcript.json"
            rec = run_llm_episode(
                inst,
                client=teacher_client,
                model=teacher_model,
                device=device,
                max_turns=14,
                max_tokens_per_turn=4096,
                temperature=0.2,
                transcript_path=tmp_trans,
            )
            raw_messages = json.loads(tmp_trans.read_text(encoding="utf-8"))["messages"]
            tmp_trans.unlink(missing_ok=True)
            outcome = rec
        else:
            outcome, raw_messages, skip_until_idx = run_synthetic_expert_episode(
                inst, variant=attempt, device=device
            )

        if not outcome.get("strict_pass", False):
            rejected += 1
            print(
                f"[collect skip] {inst.name} (n={inst.n_atoms}, {origin}) strict_pass=False "
                f"MDE={outcome['mde']:.2e}, LDE={outcome['lde']:.2e}",
                flush=True,
            )
            continue

        clean_msgs = _strip_assistant_prose_for_fast_nano(raw_messages)
        assistant_indices = [
            i
            for i, m in enumerate(clean_msgs)
            if i >= skip_until_idx and m.get("role") == "assistant" and m.get("tool_calls")
        ]
        if not assistant_indices:
            rejected += 1
            continue

        row = {
            "episode_id": f"{inst.name}_{origin}",
            "split": split,
            "instance": inst.name,
            "n_atoms": inst.n_atoms,
            "n_residues": n_res,
            "origin": origin,
            "mde": outcome["mde"],
            "lde": outcome["lde"],
            "strict_pass": True,
            "target_assistant_indices": assistant_indices,
            "tools": tool_schemas,
            "messages": clean_msgs,
        }
        if is_val and len(val_rows) < num_val_episodes:
            val_rows.append(row)
        elif not is_val and len(train_rows) < num_train_episodes:
            train_rows.append(row)
        accepted += 1
        print(
            f"[collect {len(train_rows):2d}/{num_train_episodes} train, {len(val_rows):2d}/{num_val_episodes} val] "
            f"{inst.name} (n={inst.n_atoms:3d}, {origin}) -> MDE={outcome['mde']:.2e}, LDE={outcome['lde']:.2e}",
            flush=True,
        )

    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    train_path.write_text(
        "\n".join(json.dumps(r, allow_nan=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    val_path.write_text(
        "\n".join(json.dumps(r, allow_nan=False) for r in val_rows) + "\n", encoding="utf-8"
    )

    manifest = {
        "created_utc": _utc_now(),
        "benchmark_pdb_overlap": 0,
        "train_episodes": len(train_rows),
        "val_episodes": len(val_rows),
        "train_actions": sum(len(r["target_assistant_indices"]) for r in train_rows),
        "val_actions": sum(len(r["target_assistant_indices"]) for r in val_rows),
        "rejected_episodes": rejected,
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


# ==============================================================================
# Direct FP8-Routed-Expert + BF16-Attention PEFT LoRA Trainer for Nemotron Nano
# ==============================================================================


def _prepare_action_examples(
    jsonl_path: Path, tokenizer: Any, max_length: int
) -> Tuple[List[Dict[str, Any]], int]:
    """Tokenize multi-turn tool episodes with exact prefix-verified assistant loss masks."""
    examples: List[Dict[str, Any]] = []
    dropped = 0
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("instance") in MDGP_BENCHMARK_PDB_IDS:
            raise ValueError(
                f"sft::train: benchmark PDB ID {row.get('instance')} detected in SFT data! "
                "Fix: train strictly on synthetic polypeptide trajectories."
            )
        messages = copy.deepcopy(row["messages"])
        for m_item in messages:
            if m_item.get("role") == "assistant" and m_item.get("content") is None:
                m_item["content"] = ""
            for tc in m_item.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    raw_args = json.loads(raw_args) if raw_args.strip() else {}
                if isinstance(raw_args, dict):
                    fn["arguments"] = {k: raw_args[k] for k in sorted(raw_args)}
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
                enable_thinking=False,
            )
            full_txt = tokenizer.apply_chat_template(
                messages[: idx + 1],
                tools=tool_defs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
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


def _resolve_training_devices(devices: Optional[Sequence[str]] = None) -> List[str]:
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


def load_nemotron_nano_fp8_for_lora(
    model_path: Path,
    devices: Optional[Sequence[str]] = None,
    lora_rank: int = 16,
    lora_alpha: int = 32,
) -> Tuple[Any, Dict[str, Any]]:
    """Load ``NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`` in native FP8 with BF16 attention LoRA.

    Keeps all routed MoE expert matrices in native 1-byte ``float8_e4m3fn`` buffers
    (dequantizing only the active ``<= 6`` experts per token on the fly), dequantizes shared
    experts and Mamba linear projections into ``bfloat16``, and attaches trainable PEFT LoRA
    adapters to the unquantized ``q_proj, k_proj, v_proj, o_proj`` attention layers on a
    single GPU (>= 48 GB VRAM) or partitioned evenly across visible CUDA devices.
    """
    import re
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from accelerate import dispatch_model
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open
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

    device_map: Dict[str, str] = {"model.embeddings": resolved_devices[0]}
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
    weight_map: Dict[str, str] = index_data["weight_map"]
    by_shard: Dict[str, List[str]] = {}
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
                            exp_mod.up_proj_fp8[e_i].copy_(t_cpu)
                            loaded_experts += 1
                        elif proj_kind == "up_proj" and field_kind == "weight_scale":
                            exp_mod.up_scale[e_i].fill_(float(t_cpu.item()))
                        elif proj_kind == "down_proj" and field_kind == "weight":
                            exp_mod.down_proj_fp8[e_i].copy_(t_cpu)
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

    peft_model = get_peft_model(
        base_model,
        LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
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


def train_nemotron_nano_lora(
    *,
    model_path: Path,
    train_jsonl: Path,
    val_jsonl: Path,
    output_dir: Path,
    steps: int = 80,
    grad_accum: int = 8,
    lr: float = 1.5e-4,
    min_lr: float = 1.5e-5,
    warmup_steps: int = 8,
    max_length: int = 8192,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    val_every: int = 20,
    seed: int = 42,
    devices: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Fine-tune ``NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`` with attention LoRA on synthetic SFT actions."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    train_examples, train_dropped = _prepare_action_examples(train_jsonl, tokenizer, max_length)
    val_examples, val_dropped = _prepare_action_examples(val_jsonl, tokenizer, max_length)
    if not train_examples:
        raise ValueError("sft::train: 0 usable assistant-action examples in train_jsonl.")
    if not val_examples:
        raise ValueError("sft::train: 0 usable assistant-action examples in val_jsonl.")

    print(
        f"[sft::train] Prepared {len(train_examples)} train actions (dropped {train_dropped}) and "
        f"{len(val_examples)} val actions (dropped {val_dropped}). Loading FP8+BF16 model...",
        flush=True,
    )

    model, load_info = load_nemotron_nano_fp8_for_lora(
        model_path, devices=devices, lora_rank=lora_rank, lora_alpha=lora_alpha
    )
    print(f"[sft::train] Loaded model: {json.dumps(load_info)}", flush=True)

    dev_in = load_info["devices"][0]
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    def _action_loss(example: Dict[str, Any]) -> Tuple[torch.Tensor, int]:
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

    def _eval_val(step_idx: int) -> Dict[str, Any]:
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

    history: Dict[str, Any] = {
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
    model.save_pretrained(output_dir / "adapter-best")
    print(f"[sft::val step 0] {json.dumps(v0)}", flush=True)

    order: List[int] = []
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
                model.save_pretrained(output_dir / "adapter-best")

        (output_dir / "training_log.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )

    model.save_pretrained(output_dir / "adapter-final")
    tokenizer.save_pretrained(output_dir / "adapter-best")
    tokenizer.save_pretrained(output_dir / "adapter-final")
    return history


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-leakage synthetic SFT for cuNLS-MDGP.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Generate synthetic polypeptide SFT train/val JSONL.")
    p_col.add_argument("--output", type=Path, required=True)
    p_col.add_argument("--train-episodes", type=int, default=36)
    p_col.add_argument("--val-episodes", type=int, default=8)
    p_col.add_argument(
        "--source", choices=("hybrid", "teacher", "continuation-expert"), default="hybrid"
    )
    p_col.add_argument("--teacher-base-url", type=str, default="https://inference-api.nvidia.com/v1")
    p_col.add_argument("--teacher-model", type=str, default="nvidia/nvidia/nemotron-3.5-super-vl")
    p_col.add_argument("--device", type=str, default="cuda:0")

    p_trn = sub.add_parser("train", help="Train BF16 attention-LoRA on Nemotron-3-Nano-30B-A3B-FP8.")
    p_trn.add_argument("--model", type=Path, required=True)
    p_trn.add_argument("--train-data", type=Path, required=True)
    p_trn.add_argument("--val-data", type=Path, required=True)
    p_trn.add_argument("--output", type=Path, required=True)
    p_trn.add_argument("--steps", type=int, default=80)
    p_trn.add_argument("--grad-accum", type=int, default=8)
    p_trn.add_argument("--lr", type=float, default=1.5e-4)
    p_trn.add_argument("--max-length", type=int, default=8192)
    p_trn.add_argument("--lora-rank", type=int, default=16)
    p_trn.add_argument("--lora-alpha", type=int, default=32)
    p_trn.add_argument("--val-every", type=int, default=20)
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
            device=args.device,
        )
        return 0

    train_nemotron_nano_lora(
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
        devices=args.devices,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
