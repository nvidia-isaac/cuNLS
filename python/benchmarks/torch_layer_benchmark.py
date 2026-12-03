# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark of pycunls.torch: a training step through a batched quadrotor MPC layer.

The problem of examples/neural_dynamics_mpc.py (B drones x N steps, LM with a fixed iteration
budget, block-tridiagonal solver) with the dynamics written as
  builtin       the C++ QuadrotorFactorBatch
  hybrid        QuadrotorFactorBatch + a PyTorch MLP correction (--hidden)
  torch         the whole model as a pycunls.torch.Factor (+ the MLP with --hidden > 0)
  torch-eager   the same without torch.compile and without replay from C++
Reports the median forward (solve) and backward times of a training step.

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
from neural_dynamics_mpc import (ARM, G, INERTIA, MASS, TORQUE, LearnedQuadrotor,  # noqa: E402
                                 mlp, mpc_problem, parameters, scenario)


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


def make_layer(mode: str, drones: int, horizon: int, hidden: int, iterations: int):
    if mode == "builtin":
        prob = mpc_problem(horizon, pycunls.QuadrotorFactorBatch, parameters=parameters())
    elif mode == "hybrid":
        prob = mpc_problem(horizon, LearnedQuadrotor(hidden))
    else:
        prob = mpc_problem(horizon, Quadrotor(hidden))
    fast = mode != "torch-eager"
    return pt.SolveLayer(prob, drones, iterations=iterations, linear_solver="BlockTridiagonal",
                         compile=fast, record=fast)


def run(mode: str, drones: int, horizon: int, hidden: int, iterations: int, repeats: int):
    torch.manual_seed(0)
    layer = make_layer(mode, drones, horizon, hidden, iterations)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    inputs, goal = scenario(drones, horizon, gen)
    goal_input = inputs["goal"].clone().requires_grad_(True)
    forward, backward = [], []
    for _ in range(repeats + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sol = layer(**{**inputs, "goal": goal_input})
        loss = (sol.pose[:, -1, :3, 3] - goal).square().sum()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        forward.append(t1 - t0)
        backward.append(time.perf_counter() - t1)
    return 1e3 * float(np.median(forward[1:])), 1e3 * float(np.median(backward[1:])), sol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drones", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--modes", default="builtin,hybrid,torch,torch-eager")
    a = ap.parse_args()
    reference = None
    print(f"{a.drones} drones x {a.horizon} steps, {a.iterations} LM iterations, MLP {a.hidden}")
    for mode in a.modes.split(","):
        fwd, bwd, sol = run(mode, a.drones, a.horizon, a.hidden, a.iterations, a.repeats)
        note = ""
        if mode == "builtin":
            reference = sol
        elif reference is not None and a.hidden == 0:
            note = "  max|thrust - builtin| %.1e" % (sol.thrust - reference.thrust).abs().max()
        print(f"  {mode:12s} forward {fwd:8.2f} ms   backward {bwd:7.2f} ms{note}", flush=True)


if __name__ == "__main__":
    main()
