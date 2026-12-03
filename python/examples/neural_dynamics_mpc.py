# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Learning a dynamics correction end to end through a batched MPC (pycunls.torch).

Every drone of a batch plans N thrust commands to reach its goal with cuNLS (one subproblem per
drone, block-tridiagonal solver). The planner's model is cuNLS's QuadrotorFactorBatch (no air
drag) plus a small MLP correction of the acceleration written in PyTorch: a hybrid factor, the
analytic part in C++, only the MLP differentiated by PyTorch. The "real" drones (a
differentiable PyTorch simulator) have drag. Training minimizes the real distance to the goal
after executing the plan: gradients flow from the simulator through the MPC solution (implicit
differentiation) into the MLP.

    python neural_dynamics_mpc.py --drones 1024 --steps 200
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

import pycunls
import pycunls.torch as pt

MASS, INERTIA, ARM, TORQUE, G = 1.0, (0.01, 0.01, 0.02), 0.17, 0.016, 9.81
DRAG_LINEAR, DRAG_QUADRATIC = 0.8, 0.5        # the real drones' drag (the planner has none)
DT, HOVER = 0.05, MASS * G / 4
SLOTS = ("T0", "v0", "w0", "f", "T1", "v1", "w1")


def parameters() -> pycunls.QuadrotorParameters:
    p = pycunls.QuadrotorParameters()
    p.mass, p.inertia, p.arm_length, p.torque_coefficient = MASS, list(INERTIA), ARM, TORQUE
    p.linear_drag, p.gravity = 0.0, G
    return p


def mlp(hidden: int) -> torch.nn.Module:
    """An acceleration correction a(v, ω, f), zero at initialization."""
    net = torch.nn.Sequential(torch.nn.Linear(10, hidden), torch.nn.SiLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
                              torch.nn.Linear(hidden, 3))
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    return net


class LearnedQuadrotor(pt.Factor):
    """QuadrotorFactorBatch (C++, analytic) + a learned acceleration on the velocity rows:
    r_v = v1 - v0 - dt (a_nominal + a_learned)."""
    rows = slice(6, 9)

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.base = pt.Builtin(pycunls.QuadrotorFactorBatch, slots=SLOTS, data=("dt",),
                               parameters=parameters())
        self.net = mlp(hidden)

    def residual(self, v0, w0, f, dt):
        return -dt[:, None] * self.net(torch.cat([v0, w0, f / (MASS * G)], -1))


def mpc_problem(horizon: int, dynamics, **dynamics_kwargs) -> pt.Problem:
    """One drone: poses, velocities and body rates 0..N (state 0 fixed: the measured state),
    thrusts 0..N-1, the dynamics, and costs that are weak next to the dynamics (whose residuals
    are O(dt)): approach the goal, reach it at the end, stay near hover thrust."""
    S = horizon + 1
    prob = pt.Problem()
    stages = np.arange(S)
    pose = prob.state("pose", pt.SE3, S, fixed=[0], stages=stages)
    vel = prob.state("vel", pt.Vector(3), S, fixed=[0], stages=stages)
    rate = prob.state("rate", pt.Vector(3), S, fixed=[0], stages=stages)
    thrust = prob.state("thrust", pt.Vector(4), horizon, init=torch.full((horizon, 4), HOVER),
                        stages=np.arange(horizon))
    prob.factor(dynamics, pose[:-1], vel[:-1], rate[:-1], thrust, pose[1:], vel[1:], rate[1:],
                data={"dt": torch.full((horizon,), DT)}, **dynamics_kwargs)
    prob.factor(pycunls.SE3PriorFactorBatch, pose, data={"goal": torch.eye(4)[None]},
                weight=0.02)
    prob.factor(pycunls.SE3PriorFactorBatch, pose[-1], data={"goal_final": torch.eye(4)[None]},
                weight=0.2)
    prob.factor(pycunls.PriorVectorFactorBatch, thrust, data={"hover": torch.full((1, 4), HOVER)},
                weight=0.01)
    return prob


def real_step(T, v, w, f):
    """One Euler step of the real drones (with drag), differentiable in the thrusts f."""
    a = ARM / math.sqrt(2.0)
    sx = torch.tensor([1.0, -1.0, 1.0, -1.0], device=f.device) * a
    sy = torch.tensor([-1.0, 1.0, 1.0, -1.0], device=f.device) * a
    yaw = torch.tensor([-TORQUE, -TORQUE, TORQUE, TORQUE], device=f.device)
    J = torch.tensor(INERTIA, device=f.device)
    R = T[:, :3, :3]
    acc = (R[:, :, 2] * f.sum(-1, keepdim=True) / MASS - torch.tensor([0, 0, G], device=f.device)
           - DRAG_LINEAR * v - DRAG_QUADRATIC * v.norm(dim=-1, keepdim=True) * v)
    tau = torch.stack([(sy * f).sum(-1), -(sx * f).sum(-1), (yaw * f).sum(-1)], -1)
    wdot = (tau - torch.cross(w, J * w, dim=-1)) / J
    T1 = pt.mm(T, pt.se3_exp(torch.cat([w, pt.mv(R.transpose(1, 2), v)], -1) * DT))
    return T1, v + DT * acc, w + DT * wdot


def scenario(B: int, horizon: int, gen: torch.Generator):
    """Random starts (with velocity) and goals: the layer's inputs, and the goal positions."""
    start = torch.rand(B, 3, generator=gen, device="cuda") * 2 - 1
    goal = start + torch.rand(B, 3, generator=gen, device="cuda") * 2 - 1
    v0 = torch.rand(B, 3, generator=gen, device="cuda") * 4 - 2
    pose = torch.eye(4, device="cuda").repeat(B, horizon + 1, 1, 1)
    pose[:, :, :3, 3] = start[:, None]
    goals = torch.eye(4, device="cuda").repeat(B, 1, 1, 1)
    goals[:, :, :3, 3] = goal[:, None]
    return dict(pose=pose, vel=v0[:, None].expand(B, horizon + 1, 3), goal=goals,
                goal_final=goals), goal


def episode(layer: pt.SolveLayer, horizon: int, gen: torch.Generator):
    """Plan, then execute the plan on the real drones: (real, planned) squared final errors."""
    inputs, goal = scenario(layer.batch_size, horizon, gen)
    sol = layer(**inputs)
    T, v = sol.pose[:, 0], sol.vel[:, 0]
    w = torch.zeros_like(v)
    for k in range(horizon):
        T, v, w = real_step(T, v, w, sol.thrust[:, k])
    real = (T[:, :3, 3] - goal).square().sum(-1).mean()
    planned = (sol.pose[:, -1, :3, 3] - goal).square().sum(-1).mean()
    return real, planned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drones", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--steps", type=int, default=200, help="training steps")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    a = ap.parse_args()
    torch.manual_seed(0)
    layer = pt.SolveLayer(mpc_problem(a.horizon, LearnedQuadrotor(a.hidden)), a.drones,
                          iterations=15, linear_solver="BlockTridiagonal")
    opt = torch.optim.Adam(layer.parameters(), lr=a.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr / 30)
    test = torch.Generator(device="cuda")

    def evaluate():
        test.manual_seed(1234)
        with torch.no_grad():
            real, planned = episode(layer, a.horizon, test)
        return math.sqrt(real.item()), math.sqrt(planned.item())

    real, planned = evaluate()
    print(f"before training: real final error {real:.3f} m (the plan predicts {planned:.3f} m)")
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(a.steps):
        loss, _ = episode(layer, a.horizon, gen)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if step % 50 == 0 or step == a.steps - 1:
            print(f"step {step:4d}: real final error {math.sqrt(loss.item()):.3f} m")
    torch.cuda.synchronize()
    per_step = (time.perf_counter() - start) / a.steps
    real, planned = evaluate()
    print(f"after training:  real final error {real:.3f} m (the plan predicts {planned:.3f} m); "
          f"{per_step * 1e3:.1f} ms per training step ({a.drones} drones x {a.horizon} steps)")


if __name__ == "__main__":
    main()
