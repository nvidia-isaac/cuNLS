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
                structure per step (drones grouped by horizon, joined by pt.Problem.batch)
Reports medians: problem building (Python), setup of a new structure, forward, backward.

    python torch_layer_benchmark.py --drones 4096 --hidden 64
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch

import pycunls
import pycunls.torch as pt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
from neural_dynamics_mpc import (ARM, G, INERTIA, MASS, SLOTS, TORQUE,  # noqa: E402
                                 LearnedQuadrotor, Planner, mlp, parameters, scenario)


class Quadrotor(pt.Factor):
    """QuadrotorFactorBatch's model in PyTorch (Euler step), with an optional MLP correction."""

    def __init__(self, hidden: int = 0):
        super().__init__()
        a = ARM / math.sqrt(2.0)
        self.register_buffer("sx", torch.tensor([1.0, -1.0, 1.0, -1.0]) * a)
        self.register_buffer("sy", torch.tensor([-1.0, 1.0, 1.0, -1.0]) * a)
        self.register_buffer("yaw", torch.tensor([-TORQUE, -TORQUE, TORQUE, TORQUE]))
        self.register_buffer("J", torch.tensor(INERTIA))
        self.net = mlp(hidden) if hidden > 0 else None

    def residual(self, T0: pt.SE3, v0: pt.Vector(3), w0: pt.Vector(3), f: pt.Vector(4),
                 T1: pt.SE3, v1: pt.Vector(3), w1: pt.Vector(3), dt):
        R, dtc = T0[:, :3, :3], dt[:, None]
        pred = pt.mm(T0, pt.se3_exp(torch.cat([w0, pt.mv(R.transpose(1, 2), v0)], -1) * dtc))
        r_pose = pt.se3_log(pt.mm(pt.se3_inverse(pred), T1))
        acc = R[:, :, 2] * f.sum(-1, keepdim=True) / MASS
        acc = acc - torch.tensor([0.0, 0.0, G], device=f.device)
        if self.net is not None:
            acc = acc + self.net(torch.cat([v0, w0, f / (MASS * G)], -1))
        tau = torch.stack([(self.sy * f).sum(-1), -(self.sx * f).sum(-1),
                           (self.yaw * f).sum(-1)], -1)
        wdot = (tau - torch.cross(w0, self.J * w0, dim=-1)) / self.J
        return torch.cat([r_pose, v1 - v0 - dtc * acc, w1 - w0 - dtc * wdot], -1)


def make_planner(mode: str, horizon: int, hidden: int, iterations: int,
                 linear_solver: str = "BlockTridiagonal") -> Planner:
    if mode == "builtin":
        dynamics = pt.Builtin(pycunls.QuadrotorFactorBatch, slots=SLOTS, data=("dt",),
                              parameters=parameters())
    elif mode == "hybrid":
        dynamics = LearnedQuadrotor(hidden)
    else:
        dynamics = Quadrotor(hidden)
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
    times = {"build": [], "setup": [], "forward": [], "backward": []}
    for step in range(repeats + 2):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if structures == "uniform":
            p, pose, _ = planner.build(start, velocity, goal, horizon)
        else:
            horizons = rng.integers(horizon // 2, horizon + 1, drones)
            parts = []
            for h in np.unique(horizons):
                idx = torch.as_tensor(np.flatnonzero(horizons == h), device="cuda")
                parts.append(planner.build(start[idx], velocity[idx], goal[idx], int(h))[0])
            p, pose = pt.Problem.batch(parts), "pose"
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        before = planner.solver.num_structures
        sol = planner.solver(p)
        last = sol.flat(pose)[sol.counts(pose).cumsum(0) - 1]          # last pose per drone
        loss = last[:, :3, 3].square().sum()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        if step < 2:
            continue                                   # compilation, first recording
        times["build"].append(t1 - t0)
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
            print(f"  {structures:8s} {mode:12s} build {t['build']:6.2f} ms   {solve}   "
                  f"backward {t['backward']:7.2f} ms", flush=True)


if __name__ == "__main__":
    main()
