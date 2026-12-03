# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Feasibility benchmark: quadrotor MPC with the dynamics as a PyTorch factor.

B drones x N steps (one subproblem per drone). The same problem with the dynamics as
  builtin   - the C++ QuadrotorFactorBatch (analytic Jacobians)
  eager     - a pycunls.torch.Factor, eager PyTorch, called from cuNLS every evaluation
  compiled  - the same, torch.compile'd
  recorded-py - the same, recorded per call site as a CUDA graph, replayed from Python
  recorded  - recorded, and replayed by C++ (no Python call per evaluation)
  compiled+recorded
Reports solve time, per-evaluation time and the solution difference to the builtin.

    python torch_factor_benchmark.py --drones 4096 --steps 20 --iterations 10
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

import pycunls
import pycunls.torch as pt

MASS, INERTIA, ARM, KM, DRAG, G = 1.0, (0.01, 0.01, 0.02), 0.17, 0.016, 0.0, 9.81


class QuadrotorDynamics(pt.Factor):
    """cuNLS's QuadrotorFactorBatch model in PyTorch (Euler step, X layout)."""

    residual_size = 12
    slots = (pt.SE3, pt.Vector(3), pt.Vector(3), pt.Vector(4), pt.SE3, pt.Vector(3), pt.Vector(3))

    def __init__(self, correction: torch.nn.Module | None = None):
        super().__init__()
        a = ARM / math.sqrt(2.0)
        self.register_buffer("sx", torch.tensor([1.0, -1.0, 1.0, -1.0]) * a)
        self.register_buffer("sy", torch.tensor([-1.0, 1.0, 1.0, -1.0]) * a)
        self.register_buffer("yaw", torch.tensor([-KM, -KM, KM, KM]))
        self.register_buffer("J", torch.tensor(INERTIA))
        self.correction = correction

    def residual(self, T0, v0, w0, f, T1, v1, w1, dt):
        R = T0[:, :3, :3]
        dtc = dt[:, None]
        body_v = pt.mv(R.transpose(1, 2), v0)
        pred = pt.mm(T0, pt.se3_exp(torch.cat([w0, body_v], -1) * dtc))
        r_pose = pt.se3_log(pt.mm(pt.se3_inverse(pred), T1))
        e3 = torch.zeros_like(v0)
        e3[:, 2] = 1.0
        acc = -G * e3 + R[:, :, 2] * f.sum(-1, keepdim=True) / MASS - DRAG * v0
        if self.correction is not None:
            acc = acc + self.correction(torch.cat([v0, w0, f], -1))
        r_v = v1 - v0 - dtc * acc
        tau = torch.stack([(self.sy * f).sum(-1), -(self.sx * f).sum(-1), (self.yaw * f).sum(-1)],
                          -1)
        Jw = self.J * w0
        wdot = (tau - torch.cross(w0, Jw, dim=-1)) / self.J
        r_w = w1 - w0 - dtc * wdot
        return torch.cat([r_pose, r_v, r_w], -1)


class CorrectedQuadrotor(pt.Factor):
    """The C++ QuadrotorFactorBatch (analytic) plus a learned acceleration correction on the
    velocity rows: r_v -= dt * net(v_k, ω_k, f_k)."""

    residual_size = 12
    slots = QuadrotorDynamics.slots
    rows = (6, 9)
    reads = (1, 2, 3)          # v_k, ω_k, f_k

    def __init__(self, params, net):
        super().__init__()
        self.base = pt.Builtin(pycunls.QuadrotorFactorBatch, data=("dt",), parameters=params)
        self.net = net

    def residual(self, v0, w0, f, dt):
        return -dt[:, None] * self.net(torch.cat([v0, w0, f], -1))


def quad_params():
    params = pycunls.QuadrotorParameters()
    params.mass, params.inertia, params.arm_length = MASS, list(INERTIA), ARM
    params.torque_coefficient, params.linear_drag, params.gravity = KM, DRAG, G
    return params


def build(B: int, N: int, mode: str, device="cuda", seed=0, correction=None):
    """The MPC problem; mode in builtin / eager / compiled / recorded / compiled+recorded."""
    rng = np.random.default_rng(seed)
    S = N + 1
    prob = pt.Problem(device)
    first = [b * S for b in range(B)]
    poses0 = torch.eye(4).repeat(B * S, 1, 1)
    start = torch.as_tensor(rng.uniform(-1, 1, (B, 3)), dtype=torch.float32)
    poses0[:, :3, 3] = start.repeat_interleave(S, 0)
    prob.add_states("pose", pt.SE3, B * S, constant=first, initial=poses0)
    prob.add_states("vel", pt.Vector(3), B * S, constant=first)
    prob.add_states("rate", pt.Vector(3), B * S, constant=first)
    hover = MASS * G / 4
    thrust0 = torch.full((B * N, 4), hover)
    prob.add_states("thrust", pt.Vector(4), B * N, initial=thrust0)

    k = np.arange(B * N)
    b_of, s_of = k // N, k % N
    i0, i1 = b_of * S + s_of, b_of * S + s_of + 1
    connect = [("pose", i0), ("vel", i0), ("rate", i0), ("thrust", k), ("pose", i1),
               ("vel", i1), ("rate", i1)]
    dt = torch.full((B * N,), 0.05)
    record = ("python" if "recorded-py" in mode else "cpp" if "recorded" in mode else False)
    if mode == "builtin":
        prob.add_factor(pycunls.QuadrotorFactorBatch, connect, data={"dt": dt},
                        parameters=quad_params())
    elif mode.startswith("hybrid"):
        net = correction if correction is not None else mlp(16)
        prob.add_factor(CorrectedQuadrotor(quad_params(), net).to(device), connect,
                        data={"dt": dt}, compile="compiled" in mode, record=record)
    else:
        prob.add_factor(QuadrotorDynamics(correction).to(device), connect, data={"dt": dt},
                        compile="compiled" in mode, record=record)
    # Costs: reach a target per drone (pose prior on every step), thrust near hover.
    targets = torch.eye(4).repeat(B * S, 1, 1)
    goal = torch.as_tensor(rng.uniform(-1, 1, (B, 3)), dtype=torch.float32)
    targets[:, :3, 3] = goal.repeat_interleave(S, 0)
    steps = np.arange(B * S)
    prob.add_factor(pycunls.SE3PriorFactorBatch, [("pose", steps)], data={"target": targets})
    prob.add_factor(pycunls.PriorVectorFactorBatch, [("thrust", k)],
                    data={"thrust_ref": torch.full((B * N, 4), hover)})
    ids = {"pose": np.repeat(np.arange(B), S), "vel": np.repeat(np.arange(B), S),
           "rate": np.repeat(np.arange(B), S), "thrust": np.repeat(np.arange(B), N)}
    prob.set_partition(B, ids)
    prob.set_stages({"pose": np.tile(np.arange(S), B), "vel": np.tile(np.arange(S), B),
                     "rate": np.tile(np.arange(S), B), "thrust": np.tile(np.arange(N), B)})
    return prob, poses0, thrust0


def mlp(hidden: int):
    """A learned acceleration correction a(v, ω, f) (zero-initialized last layer)."""
    if hidden <= 0:
        return None
    net = torch.nn.Sequential(torch.nn.Linear(10, hidden), torch.nn.SiLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
                              torch.nn.Linear(hidden, 3))
    torch.nn.init.normal_(net[-1].weight, std=1e-3)
    torch.nn.init.zeros_(net[-1].bias)
    return net


def run(B, N, iterations, mode, repeats=5, solver="BlockTridiagonal", hidden=0):
    torch.manual_seed(0)
    prob, poses0, thrust0 = build(B, N, mode, correction=mlp(hidden) if mode != "builtin" else None)
    layer = pt.SolveLayer(prob, method="lm", max_num_iterations=iterations, real_time=True,
                          state_tolerance=0.0, cost_tolerance=0.0, linear_solver=solver)
    inputs = dict(pose=poses0.cuda(), thrust=thrust0.cuda(),
                  vel=torch.zeros(B * (N + 1), 3, device="cuda"),
                  rate=torch.zeros(B * (N + 1), 3, device="cuda"))
    times = []
    for r in range(repeats + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = layer(**inputs)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times[1:])) * 1e3, layer, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drones", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--solver", default="BlockTridiagonal")
    ap.add_argument("--hidden", type=int, default=0, help="MLP correction width (0: none)")
    ap.add_argument("--modes", default="builtin,eager,compiled,recorded-py,recorded,compiled+recorded")
    a = ap.parse_args()
    ref = None
    for mode in a.modes.split(","):
        out, ms, layer, prob = run(a.drones, a.steps, a.iterations, mode, solver=a.solver, hidden=a.hidden)
        stats = ""
        for f in prob.factors:
            if f.kind == "torch":
                stats = f" {f.batch.stats} cpp-launches={f.batch.num_graph_launches}"
        diff = ""
        if ref is None:
            ref = out
        else:
            diff = " max|x - builtin| pose %.2e thrust %.2e" % (
                (out["pose"] - ref["pose"]).abs().max().item(),
                (out["thrust"] - ref["thrust"]).abs().max().item())
        print(f"{mode:20s} solve {ms:9.2f} ms{diff}{stats}", flush=True)


if __name__ == "__main__":
    main()
