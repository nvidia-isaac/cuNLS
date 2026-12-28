# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuNLS-MDGP: Batched GPU nonlinear least-squares solver and scientific agent harness for MDGP."""

import contextlib

with contextlib.suppress(ImportError):  # Allow PyTorch-only LLM training venvs to run `sft train`
    from cunls_mdgp.gpu_solver import (
        BatchSolveResult,
        build_cartesian_problem,
        build_torsion_problem,
        sample_constructive_conformations,
        sample_random_coil_conformations,
        solve_cartesian_batch,
        solve_torsion_batch,
    )
from cunls_mdgp.kinematics import (
    MDGPInstance,
    apply_deduced_rigid_signs,
    deduce_rigid_pocket_signs,
    enforce_rigid_pocket_signs,
    evaluate_conformation,
    extract_dihedrals_deg,
    load_mdgp_instance,
    project_to_nerf,
    reconstruct_nerf,
    summarize_restraint_violations,
)
from cunls_mdgp.sft import (
    MDGP_BENCHMARK_PDB_IDS,
    collect_synthetic_sft_dataset,
    filter_sft_episode,
    load_nemotron_fp8_for_lora,
    run_synthetic_expert_episode,
    train_nemotron_lora,
)
from cunls_mdgp.synthetic import make_synthetic_mdgp_instance, save_mdgp_instance

__all__ = [
    "MDGP_BENCHMARK_PDB_IDS",
    "BatchSolveResult",
    "MDGPInstance",
    "apply_deduced_rigid_signs",
    "build_cartesian_problem",
    "build_torsion_problem",
    "collect_synthetic_sft_dataset",
    "deduce_rigid_pocket_signs",
    "enforce_rigid_pocket_signs",
    "evaluate_conformation",
    "extract_dihedrals_deg",
    "filter_sft_episode",
    "load_mdgp_instance",
    "load_nemotron_fp8_for_lora",
    "make_synthetic_mdgp_instance",
    "project_to_nerf",
    "reconstruct_nerf",
    "run_synthetic_expert_episode",
    "sample_constructive_conformations",
    "sample_random_coil_conformations",
    "save_mdgp_instance",
    "solve_cartesian_batch",
    "solve_torsion_batch",
    "summarize_restraint_violations",
    "train_nemotron_lora",
]
