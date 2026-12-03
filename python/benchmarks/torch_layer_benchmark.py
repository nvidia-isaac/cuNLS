# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark of pycunls.torch: a training step through a batched quadrotor MPC (the problem of
examples/neural_dynamics_mpc.py: B drones x N steps, LM with a fixed iteration budget).

Dynamics (--modes):
  builtin       the C++ QuadrotorFactorBatch
  hybrid        QuadrotorFactorBatch + a PyTorch MLP correction (--hidden)
  torch         the whole model as a pycunls.torch.Factor (+ the MLP with --hidden > 0)
  torch-eager   the same without torch.compile and without replay from C++
Structures (--structures):
  uniform       every drone plans N steps (one structure, set up once)
  mixed         every drone a random horizon in [N/2, N], new in every step: a new batch
                structure per step (per-drone counts in one problem)
Reports medians: forward (with problem building; for mixed also the setup), backward.

    python torch_layer_benchmark.py --drones 4096 --hidden 64
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

import pycunls
import pycunls.torch as pt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
from neural_dynamics_mpc import (SLOTS, HybridQuadrotor, Planner, TorchQuadrotor,  # noqa: E402
                                 parameters, scenario)


def make_planner(mode: str, horizon: int, hidden: int, iterations: int,
                 linear_solver: str = "BlockTridiagonal") -> Planner:
    if mode == "builtin":
        dynamics = pt.Builtin(pycunls.QuadrotorFactorBatch, slots=SLOTS, data=("dt",),
                              parameters=parameters())
    elif mode == "hybrid":
        dynamics = HybridQuadrotor(hidden)
    else:
        dynamics = TorchQuadrotor(hidden)
    planner = Planner(horizon, dynamics, iterations).cuda()
    fast = mode != "torch-eager"
    planner.solver = pt.Solver(iterations=iterations, linear_solver=linear_solver,
                               compile=fast, record=fast)
    return planner


def run(mode: str, structures: str, drones: int, horizon: int, hidden: int, iterations: int,
        repeats: int, linear_solver: str):
    torch.manual_seed(0)
    planner = make_planner(mode, horizon, hidden, iterations, linear_solver)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    rng = np.random.default_rng(0)
    start, velocity, goal = scenario(drones, gen)
    goal = goal.requires_grad_(True)
    times = {"setup": [], "forward": [], "backward": []}
    for step in range(repeats + 2):
        horizons = (None if structures == "uniform" else
                    torch.as_tensor(rng.integers(horizon // 2, horizon + 1, drones)))
        steps = horizons.cuda() if horizons is not None else torch.full((drones,), horizon,
                                                                        device="cuda")
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        before = planner.solver.num_structures
        pose, _ = planner(start, velocity, goal, horizons)
        last = pose[torch.arange(drones, device="cuda"), steps]       # each drone's final pose
        loss = last[:, :3, 3].square().sum()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        if step < 2:
            continue                                   # compilation, first recording
        times["backward"].append(t3 - t2)
        new = planner.solver.num_structures != before or structures == "mixed"
        times["setup" if new else "forward"].append(t2 - t1)
    return {k: 1e3 * float(np.median(v)) if v else float("nan") for k, v in times.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drones", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--modes", default="builtin,hybrid,torch,torch-eager")
    ap.add_argument("--structures", default="uniform,mixed")
    ap.add_argument("--linear-solver", default="BlockTridiagonal")
    a = ap.parse_args()
    print(f"{a.drones} drones x {a.horizon} steps, {a.iterations} LM iterations, MLP {a.hidden}, "
          f"{a.linear_solver}")
    for structures in a.structures.split(","):
        for mode in a.modes.split(","):
            t = run(mode, structures, a.drones, a.horizon, a.hidden, a.iterations, a.repeats,
                    a.linear_solver)
            solve = (f"setup+forward {t['setup']:8.2f} ms" if structures == "mixed"
                     else f"forward {t['forward']:8.2f} ms")
            print(f"  {structures:8s} {mode:12s} {solve}   backward {t['backward']:7.2f} ms",
                  flush=True)


if __name__ == "__main__":
    main()
