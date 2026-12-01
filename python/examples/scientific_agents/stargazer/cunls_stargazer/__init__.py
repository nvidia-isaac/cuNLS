# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuNLS-Stargazer: GPU-accelerated exoplanet radial-velocity harness for Stargazer."""

from cunls_stargazer.gpu_solver import RVBatchSolver, RVSolverPool, verify_gpu_solver
from cunls_stargazer.harness import (
    SYSTEM_PROMPT,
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
    eccentric_longitude,
    encode_planet,
    initialize_state,
    period_peaks,
    planet_value_jacobian,
    statistics,
    value_jacobian,
)

__all__ = [
    "ECC_MAX",
    "RVBatchSolver",
    "RVSolverPool",
    "SYSTEM_PROMPT",
    "SafeSubmissionFeedback",
    "StargazerHarness",
    "decode_planets",
    "eccentric_disk",
    "eccentric_longitude",
    "encode_planet",
    "equivalent_candidates",
    "initialize_state",
    "normalize_arguments",
    "period_peaks",
    "planet_value_jacobian",
    "public_feedback",
    "public_observation",
    "statistics",
    "tools",
    "value_jacobian",
    "verify_gpu_solver",
]
