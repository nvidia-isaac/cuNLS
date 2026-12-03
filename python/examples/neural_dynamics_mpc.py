# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Learning a dynamics correction end to end through a batched MPC solve (pycunls.torch).

B quadrotors each plan N thrust commands with cuNLS (Levenberg-Marquardt, block-tridiagonal
solver, one subproblem per drone) to reach a goal. The planner's model is cuNLS's
QuadrotorFactorBatch (no air drag) plus a small MLP correction of the acceleration, written in
PyTorch (a hybrid factor: the analytic part runs in C++, only the MLP is differentiated by
PyTorch). The "real" drones (a differentiable PyTorch simulator) have linear and quadratic
drag. Training minimizes the real distance to the goal after executing the plan: gradients flow
from the simulator through the solution of the MPC (implicit differentiation) into the MLP.

    python neural_dynamics_mpc.py --drones 1024 --epochs 60
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

import pycunls
import pycunls.torch as pt

MASS, INERTIA, ARM, KM, G = 1.0, (0.01, 0.01, 0.02), 0.17, 0.016, 9.81
DRAG_LINEAR, DRAG_QUADRATIC = 0.8, 0.5        # the real drones' drag (the planner has none)
DT = 0.05


def quad_parameters() -> pycunls.QuadrotorParameters:
    p = pycunls.QuadrotorParameters()
    p.mass, p.inertia, p.arm_length, p.torque_coefficient = MASS, list(INERTIA), ARM, KM
    p.linear_drag, p.gravity = 0.0, G
    return p


class LearnedQuadrotor(pt.Factor):
    """QuadrotorFactorBatch (analytic, C++) + a learned acceleration on the velocity rows."""

    residual_size = 12
    slots = (pt.SE3, pt.Vector(3), pt.Vector(3), pt.Vector(4), pt.SE3, pt.Vector(3), pt.Vector(3))
    rows = (6, 9)              # r_v = v1 - v0 - dt (a_nominal + a_learned)
    reads = (1, 2, 3)          # v_k, ω_k, f_k

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.base = pt.Builtin(pycunls.QuadrotorFactorBatch, data=("dt",),
                               parameters=quad_parameters())
        self.net = torch.nn.Sequential(torch.nn.Linear(10, hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, 3))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def residual(self, v0, w0, f, dt):
        return -dt[:, None] * self.net(torch.cat([v0, w0, f / (MASS * G)], -1))


def real_step(T, v, w, f):
    """One Euler step of the real drones (with drag), differentiable in the thrusts f."""
    R = T[:, :3, :3]
    a = ARM / math.sqrt(2.0)
    sx = torch.tensor([1.0, -1.0, 1.0, -1.0], device=f.device) * a
    sy = torch.tensor([-1.0, 1.0, 1.0, -1.0], device=f.device) * a
    yaw = torch.tensor([-KM, -KM, KM, KM], device=f.device)
    J = torch.tensor(INERTIA, device=f.device)
    e3 = torch.tensor([0.0, 0.0, 1.0], device=f.device)
    acc = (-G * e3 + R[:, :, 2] * f.sum(-1, keepdim=True) / MASS - DRAG_LINEAR * v
           - DRAG_QUADRATIC * v.norm(dim=-1, keepdim=True) * v)
    tau = torch.stack([(sy * f).sum(-1), -(sx * f).sum(-1), (yaw * f).sum(-1)], -1)
    wdot = (tau - torch.cross(w, J * w, dim=-1)) / J
    body_v = pt.mv(R.transpose(1, 2), v)
    T1 = pt.mm(T, pt.se3_exp(torch.cat([w, body_v], -1) * DT))
    return T1, v + DT * acc, w + DT * wdot


def build(B: int, N: int, hidden: int, record: bool = True):
    """The batched MPC problem: per drone, states 0..N (state 0 constant: the measured state),
    thrusts 0..N-1, dynamics factors, a pose prior toward the goal on every step and a thrust
    prior toward hover."""
    S = N + 1
    prob = pt.Problem()
    first = np.arange(B) * S
    prob.add_states("pose", pt.SE3, B * S, constant=first)
    prob.add_states("vel", pt.Vector(3), B * S, constant=first)
    prob.add_states("rate", pt.Vector(3), B * S, constant=first)
    hover = MASS * G / 4
    prob.add_states("thrust", pt.Vector(4), B * N, initial=torch.full((B * N, 4), hover))
    k = np.arange(B * N)
    i0 = (k // N) * S + k % N
    connect = [("pose", i0), ("vel", i0), ("rate", i0), ("thrust", k), ("pose", i0 + 1),
               ("vel", i0 + 1), ("rate", i0 + 1)]
    factor = LearnedQuadrotor(hidden)
    prob.add_factor(factor, connect, data={"dt": torch.full((B * N,), DT)}, compile=True,
                    record=record)
    # Costs, weak next to the dynamics (whose residuals are O(dt)): reach the goal (more weight
    # on the last step), stay near hover thrust.
    steps = np.arange(B * S)
    prob.add_factor(pycunls.SE3PriorFactorBatch, [("pose", steps)],
                    data={"goal": torch.eye(4).repeat(B * S, 1, 1)}, weight=0.02)
    prob.add_factor(pycunls.SE3PriorFactorBatch, [("pose", steps[S - 1::S])],
                    data={"goal_final": torch.eye(4).repeat(B, 1, 1)}, weight=0.2)
    prob.add_factor(pycunls.PriorVectorFactorBatch, [("thrust", k)],
                    data={"hover": torch.full((B * N, 4), hover)}, weight=0.01)
    per = {"pose": np.repeat(np.arange(B), S), "vel": np.repeat(np.arange(B), S),
           "rate": np.repeat(np.arange(B), S), "thrust": np.repeat(np.arange(B), N)}
    prob.set_partition(B, per)
    prob.set_stages({"pose": np.tile(np.arange(S), B), "vel": np.tile(np.arange(S), B),
                     "rate": np.tile(np.arange(S), B), "thrust": np.tile(np.arange(N), B)})
    layer = pt.SolveLayer(prob, method="lm", max_num_iterations=15, real_time=True,
                          state_tolerance=0.0, cost_tolerance=0.0,
                          linear_solver="BlockTridiagonal")
    return layer, factor


def episode(layer, B, N, gen, device="cuda"):
    """Random starts (with velocity) and goals; plan; execute the plan on the real drones.
    Returns the mean squared final distance to the goal (differentiable) and the plan's."""
    S = N + 1
    start = torch.rand(B, 3, generator=gen, device=device) * 2 - 1
    goal = start + torch.rand(B, 3, generator=gen, device=device) * 2 - 1
    v0 = torch.rand(B, 3, generator=gen, device=device) * 4 - 2
    pose = torch.eye(4, device=device).repeat(B * S, 1, 1)
    pose[:, :3, 3] = start.repeat_interleave(S, 0)
    vel = v0.repeat_interleave(S, 0)
    goals = torch.eye(4, device=device).repeat(B * S, 1, 1)
    goals[:, :3, 3] = goal.repeat_interleave(S, 0)
    out = layer(pose=pose, vel=vel, rate=torch.zeros(B * S, 3, device=device), goal=goals,
                goal_final=goals[S - 1::S].contiguous(),
                thrust=torch.full((B * N, 4), MASS * G / 4, device=device))
    f = out["thrust"].reshape(B, N, 4)
    T = pose[::S].clone()
    v, w = v0, torch.zeros(B, 3, device=device)
    for k in range(N):
        T, v, w = real_step(T, v, w, f[:, k])
    real = (T[:, :3, 3] - goal).square().sum(-1).mean()
    planned = (out["pose"].reshape(B, S, 4, 4)[:, -1, :3, 3] - goal).square().sum(-1).mean()
    return real, planned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drones", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    a = ap.parse_args()
    torch.manual_seed(0)
    layer, factor = build(a.drones, a.steps, a.hidden)
    opt = torch.optim.Adam(layer.parameters(), lr=a.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=a.lr / 30)
    test_gen = torch.Generator(device="cuda")

    def evaluate():
        test_gen.manual_seed(1234)
        with torch.no_grad():
            real, planned = episode(layer, a.drones, a.steps, test_gen)
        return math.sqrt(real.item()), math.sqrt(planned.item())

    real0, plan0 = evaluate()
    print(f"before training: real final error {real0:.3f} m (the plan predicts {plan0:.3f} m)")
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    t0 = time.perf_counter()
    for epoch in range(a.epochs):
        loss, _ = episode(layer, a.drones, a.steps, gen)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if epoch % 10 == 0 or epoch == a.epochs - 1:
            print(f"epoch {epoch:3d}: real final error {math.sqrt(loss.item()):.3f} m "
                  f"({layer.last_backward.message})")
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / a.epochs
    real1, plan1 = evaluate()
    print(f"after training:  real final error {real1:.3f} m (the plan predicts {plan1:.3f} m); "
          f"{dt * 1e3:.1f} ms per training step ({a.drones} drones x {a.steps} steps)")


if __name__ == "__main__":
    main()
