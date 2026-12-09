# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Learning a model inside a factor through a batched MPC (pycunls.torch, pattern 2; for
learning the inputs of factors see learned_registration.py).

Every drone of a batch plans N thrust commands to reach its goal with cuNLS (one subproblem per
drone). The planner's dynamics have no air drag and a small learned MLP correction of the
acceleration, as one of two factors (--dynamics):
  hybrid   pt.Quadrotor (cuNLS's C++ dynamics, analytic Jacobians) plus the MLP in PyTorch as a
           correction of its velocity part: only the MLP is differentiated by PyTorch;
  torch    the whole model written as a pycunls.torch.Factor (a user-defined factor).
The "real" drones (a differentiable PyTorch simulator) have drag. Training minimizes the real
distance to the goal after executing the plan: gradients flow from the simulator through the MPC
solution (implicit differentiation) into the MLP. With --mixed every drone gets its own horizon
in every step: the same planner code, a batch of different structures.

    python neural_dynamics_mpc.py --drones 1024 --steps 200 [--dynamics torch] [--mixed 10]
"""

from __future__ import annotations

import argparse
import math
import time

import torch

import pycunls
import pycunls.torch as pt

MASS, INERTIA, ARM, TORQUE, G = 1.0, (0.01, 0.01, 0.02), 0.17, 0.016, 9.81
DRAG_LINEAR, DRAG_QUADRATIC = 0.8, 0.5        # the real drones' drag (the planner has none)
DT, HOVER = 0.05, MASS * G / 4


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


QUADROTOR = pt.Quadrotor(parameters())     # one parameters object: one setup for all solves


class HybridQuadrotor(pt.Factor):
    """The quadrotor dynamics (C++, analytic Jacobians) plus a learned acceleration on its
    velocity part: r_v = v1 - v0 - dt (a_nominal + a_learned)."""

    def __init__(self, hidden: int = 64):
        super().__init__(base=QUADROTOR)
        self.net = mlp(hidden)

    def residual(self, v0, w0, f, dt):                 # pt.Quadrotor's states and data
        a = self.net(torch.cat([v0, w0, f / (MASS * G)], -1))
        return pt.Quadrotor.Correction(velocity=-dt[:, None] * a)


class TorchQuadrotor(pt.Factor):
    """The same model written entirely in PyTorch (Euler step of QuadrotorFactorBatch's
    equations) with the learned acceleration; ``hidden=0``: without it."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        a = ARM / math.sqrt(2.0)
        self.register_buffer("sx", torch.tensor([1.0, -1.0, 1.0, -1.0]) * a)
        self.register_buffer("sy", torch.tensor([-1.0, 1.0, 1.0, -1.0]) * a)
        self.register_buffer("yaw", torch.tensor([-TORQUE, -TORQUE, TORQUE, TORQUE]))
        self.register_buffer("J", torch.tensor(INERTIA))
        self.register_buffer("gravity", torch.tensor([0.0, 0.0, G]))
        self.net = mlp(hidden) if hidden > 0 else None

    def residual(self, T0: pt.SE3, v0: pt.Vector(3), w0: pt.Vector(3), f: pt.Vector(4),
                 T1: pt.SE3, v1: pt.Vector(3), w1: pt.Vector(3), dt: pt.Data()):
        R, dtc = T0[:, :3, :3], dt[:, None]
        pred = pt.mm(T0, pt.se3_exp(torch.cat([w0, pt.mv(R.transpose(1, 2), v0)], -1) * dtc))
        r_pose = pt.se3_log(pt.mm(pt.se3_inverse(pred), T1))
        acc = R[:, :, 2] * f.sum(-1, keepdim=True) / MASS - self.gravity
        if self.net is not None:
            acc = acc + self.net(torch.cat([v0, w0, f / (MASS * G)], -1))
        tau = torch.stack([(self.sy * f).sum(-1), -(self.sx * f).sum(-1),
                           (self.yaw * f).sum(-1)], -1)
        wdot = (tau - torch.cross(w0, self.J * w0, dim=-1)) / self.J
        return torch.cat([r_pose, v1 - v0 - dtc * acc, w1 - w0 - dtc * wdot], -1)


class Planner(torch.nn.Module):
    """The MPC of a batch of drones as a layer: (start pose, velocity, goal) -> plan.

    Per drone: poses, velocities and body rates 0..N (state 0 fixed: the measured state),
    thrusts 0..N-1, the dynamics, and costs that are weak next to the dynamics (whose residuals
    are O(dt)): approach the goal, reach it at the end, stay near hover thrust."""

    def __init__(self, horizon: int, dynamics: pt.Factor, iterations: int = 15):
        super().__init__()
        self.horizon, self.dynamics = horizon, dynamics
        self.solver = pt.Solver(iterations=iterations, linear_solver="BlockTridiagonal")

    def forward(self, start, velocity, goal, horizons=None):
        """start, goal [B, 4, 4], velocity [B, 3]; ``horizons`` [B] (optional): every drone's
        own horizon. Returns (pose [B, H + 1, 4, 4], thrust [B, H, 4]), H the longest horizon,
        padded with zeros past a drone's own."""
        N = self.horizon if horizons is None else horizons      # a number or one per drone
        p = pt.Problem(batch_size=start.shape[0])
        pose = p.add_state(pt.SE3, N + 1, init=start[:, None], fixed=0, name="pose")
        vel = p.add_state(pt.Vector(3), N + 1, init=velocity[:, None], fixed=0, name="vel")
        rate = p.add_state(pt.Vector(3), N + 1, fixed=0, name="rate")
        thrust = p.add_state(pt.Vector(4), N, init=HOVER, name="thrust")
        p.add_factor(self.dynamics, pose[:-1], vel[:-1], rate[:-1], thrust, pose[1:], vel[1:],
                     rate[1:], dt=DT)
        p.add_factor(pt.SE3Prior(), pose, target=goal[:, None], weight=0.02)
        p.add_factor(pt.SE3Prior(), pose[-1], target=goal[:, None], weight=0.2)
        p.add_factor(pt.VectorPrior(), thrust, target=HOVER, weight=0.01)
        sol = self.solver(p)
        return sol[pose], sol[thrust]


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


def scenario(B: int, gen: torch.Generator):
    """Random starts (with velocity) and goals: start and goal poses, initial velocities."""
    start = torch.eye(4, device="cuda").repeat(B, 1, 1)
    start[:, :3, 3] = torch.rand(B, 3, generator=gen, device="cuda") * 2 - 1
    goal = start.clone()
    goal[:, :3, 3] += torch.rand(B, 3, generator=gen, device="cuda") * 2 - 1
    velocity = torch.rand(B, 3, generator=gen, device="cuda") * 4 - 2
    return start, velocity, goal


def episode(planner: Planner, B: int, gen: torch.Generator, horizons=None):
    """Plan, then execute each drone's plan on the real drones: (real, planned) mean squared
    final errors. ``horizons``: per drone (else the planner's)."""
    start, velocity, goal = scenario(B, gen)
    pose, thrust = planner(start, velocity, goal, horizons)
    steps = (horizons if horizons is not None
             else torch.full((B,), planner.horizon, device="cuda"))
    T, v = start, velocity
    w = torch.zeros_like(v)
    for k in range(thrust.shape[1]):                  # a drone stops after its horizon
        T1, v1, w1 = real_step(T, v, w, thrust[:, k])
        flying = (k < steps)[:, None]
        T = torch.where(flying[:, :, None], T1, T)
        v, w = torch.where(flying, v1, v), torch.where(flying, w1, w)
    target = goal[:, :3, 3]
    final_plan = pose[torch.arange(B, device="cuda"), steps]
    real = (T[:, :3, 3] - target).square().sum(-1).mean()
    planned = (final_plan[:, :3, 3] - target).square().sum(-1).mean()
    return real, planned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drones", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--steps", type=int, default=200, help="training steps")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dynamics", choices=("hybrid", "torch"), default="hybrid",
                    help="the planner's dynamics factor: a built-in with a PyTorch correction, "
                         "or the whole model as a user-defined PyTorch factor")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--mixed", type=int, default=0, metavar="H_MIN",
                    help="train with a random horizon in [H_MIN, --horizon] per drone and step "
                         "(batches of different structures); evaluate at several horizons")
    a = ap.parse_args()
    torch.manual_seed(0)
    dynamics = (HybridQuadrotor if a.dynamics == "hybrid" else TorchQuadrotor)(a.hidden)
    planner = Planner(a.horizon, dynamics).cuda()
    opt = torch.optim.Adam(planner.parameters(), lr=a.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr / 30)
    test = torch.Generator(device="cuda")

    def evaluate(horizon=None):
        test.manual_seed(1234)
        h = None if horizon is None else torch.full((a.drones,), horizon, device="cuda")
        with torch.no_grad():
            real, planned = episode(planner, a.drones, test, h)
        return math.sqrt(real.item()), math.sqrt(planned.item())

    def sample_horizons():
        if not a.mixed:
            return None
        return torch.randint(a.mixed, a.horizon + 1, (a.drones,), device="cuda")

    tested = sorted({a.mixed, (a.mixed + a.horizon) // 2, a.horizon}) if a.mixed else [None]
    errors = {h: evaluate(h)[0] for h in tested}

    real, planned = evaluate()
    print(f"before training: real final error {real:.3f} m (the plan predicts {planned:.3f} m)")
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(a.steps):
        loss, _ = episode(planner, a.drones, gen, sample_horizons())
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
    if a.mixed:
        for h in tested:
            print(f"  horizon {h:2d}: real final error {errors[h]:.3f} -> {evaluate(h)[0]:.3f} m")


if __name__ == "__main__":
    main()
