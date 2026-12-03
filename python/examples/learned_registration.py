# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Learning the inputs of built-in factors through the solver (pycunls.torch, pattern 1).

Point-cloud registration: every scene has a set of putative correspondences (source point q in
the body frame, target point p in the world) between which the pose T aligns p ≈ T q. A third
of the matches are outliers, and the target sensor has a systematic distortion. A small network
sees each correspondence (q, p and a descriptor-match score) and predicts the inputs of the
built-in pt.PointToPoint factor: its weight (a confidence) and a correction of its target point.
cuNLS solves every scene's pose; the loss is the pose error, and its gradient flows through
the solution (implicit differentiation) into the network. Scenes have different numbers of
correspondences: every batch joins problems of different structures (pt.Problem.batch).

    python learned_registration.py --scenes 512 --steps 2000
"""

from __future__ import annotations

import argparse
import math
import time

import pycunls
import torch

import pycunls.torch as pt

COUNTS = (64, 96, 128, 160)          # correspondences per scene: one structure each
OUTLIERS, NOISE = 0.3, 0.01


def distortion(p: torch.Tensor) -> torch.Tensor:
    """The target sensor's systematic error (unknown to the solver)."""
    return 0.05 * torch.stack([torch.sin(2 * p[..., 1]), torch.sin(2 * p[..., 2]),
                               torch.cos(2 * p[..., 0])], -1)


def scenes(n: int, gen: torch.Generator):
    """n scenes grouped by correspondence count: per group (true poses [G, 4, 4], source
    [G, K, 3], target [G, K, 3], descriptor score [G, K])."""
    sizes = torch.bincount(torch.randint(len(COUNTS), (n,), generator=gen, device="cuda"),
                           minlength=len(COUNTS)).tolist()
    groups = []
    for K, G in zip(COUNTS, sizes):
        if G == 0:
            continue
        xi = torch.cat([0.5 * torch.randn(G, 3, generator=gen, device="cuda"),
                        torch.randn(G, 3, generator=gen, device="cuda")], -1)
        T = pt.se3_exp(xi)
        q = torch.rand(G, K, 3, generator=gen, device="cuda") * 2 - 1
        p = (T[:, None, :3, :3] * q[:, :, None, :]).sum(-1) + T[:, None, :3, 3]
        p = p + NOISE * torch.randn(G, K, 3, generator=gen, device="cuda")
        p = p + distortion(p)
        outlier = torch.rand(G, K, generator=gen, device="cuda") < OUTLIERS
        p = torch.where(outlier[..., None],
                        1.5 * torch.randn(G, K, 3, generator=gen, device="cuda"), p)
        score = torch.where(outlier, 0.35, 0.65) + 0.15 * torch.randn(G, K, generator=gen,
                                                                      device="cuda")
        groups.append((T, q, p, score))
    return groups


class Matcher(torch.nn.Module):
    """Per correspondence: (weight, target correction) from (q, p, score)."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(7, hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, 4))

    def forward(self, q, p, score):
        out = self.net(torch.cat([q, p, score[..., None]], -1))
        return (torch.nn.functional.softplus(out[..., 0] + 1.0) + 1e-3,
                0.1 * torch.tanh(out[..., 1:]))


class Oracle(torch.nn.Module):
    """A reference: least squares on the true inliers only (it knows the outliers), with the
    distorted targets."""

    def __init__(self):
        super().__init__()
        self.solver = pt.Solver(iterations=10)

    def forward(self, groups) -> torch.Tensor:
        problems = []
        for T, q, p, _ in groups:
            true = (T[:, None, :3, :3] * q[:, :, None, :]).sum(-1) + T[:, None, :3, 3]
            inlier = ((p - true).norm(dim=-1) < 0.2).float()
            prob = pt.Problem(batch_size=q.shape[0])
            pose = prob.add_state(pt.SE3, 1, name="pose")
            prob.add_factor(pt.PointToPoint(), pose, target=p, source=q, weight=inlier + 1e-6)
            problems.append(prob)
        return self.solver(pt.Problem.batch(problems)).flat("pose")


class Registration(torch.nn.Module):
    """Registers a batch of scenes: the network sets the factors' inputs, cuNLS solves."""

    def __init__(self, learned: bool = True, robust: bool = False):
        super().__init__()
        self.matcher = Matcher() if learned else None
        k = 0.1                                          # Cauchy scale (residual units)
        self.loss = pycunls.CauchyLossFunctionBatch(k * k, 1 / (k * k)) if robust else None
        self.solver = pt.Solver(iterations=10)

    def forward(self, groups) -> torch.Tensor:
        """Estimated poses [B, 4, 4] of the scenes, group by group."""
        problems = []
        for _, q, p, score in groups:                    # one structure per group
            weight, target = None, p
            if self.matcher is not None:
                weight, correction = self.matcher(q, p, score)
                target = p - correction
            prob = pt.Problem(batch_size=q.shape[0])
            pose = prob.add_state(pt.SE3, 1, name="pose")
            prob.add_factor(pt.PointToPoint(), pose, target=target, source=q, weight=weight,
                            loss=self.loss)
            problems.append(prob)
        return self.solver(pt.Problem.batch(problems)).flat("pose")


def pose_errors(T_est: torch.Tensor, batch):
    """Rotation [deg] and translation [m] errors per scene."""
    T_true = torch.cat([g[0] for g in batch])
    E = pt.mm(pt.se3_inverse(T_true), T_est)
    xi = pt.se3_log(E)
    return xi[:, :3].norm(dim=-1) * 180 / math.pi, E[:, :3, 3].norm(dim=-1)


def loss_of(T_est: torch.Tensor, batch) -> torch.Tensor:
    T_true = torch.cat([g[0] for g in batch])
    return pt.se3_log(pt.mm(pt.se3_inverse(T_true), T_est)).square().sum(-1).mean()


def report(name: str, model: torch.nn.Module, test) -> None:
    with torch.no_grad():
        rot, trans = pose_errors(model(test), test)
    print(f"  {name:28s} rotation {rot.median():6.3f} deg (mean {rot.mean():6.3f})   "
          f"translation {1e3 * trans.median():6.1f} mm (mean {1e3 * trans.mean():6.1f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=512, help="scenes per training batch")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-2)
    a = ap.parse_args()
    torch.manual_seed(0)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(1234)
    test = scenes(1024, gen)
    print("test set: 1024 scenes, 64-160 correspondences, 30% outliers, distorted targets")
    report("least squares", Registration(learned=False), test)
    report("Cauchy robust loss", Registration(learned=False, robust=True), test)
    report("oracle: true inliers only", Oracle(), test)
    model = Registration().cuda()
    report("learned (untrained)", model, test)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr / 30)
    gen.manual_seed(0)
    data_ms, step_ms = 0.0, []
    for step in range(a.steps):
        t0 = time.perf_counter()
        batch = scenes(a.scenes, gen)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss = loss_of(model(batch), batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        torch.cuda.synchronize()
        data_ms += 1e3 * (t1 - t0)
        step_ms.append(1e3 * (time.perf_counter() - t1))
        if step % 50 == 0 or step == a.steps - 1:
            print(f"step {step:4d}: loss {loss.item():.2e}  ({model.solver.num_structures} "
                  "structures set up)")
    step_ms.sort()
    print(f"training step (model + solve + backward + optimizer): median "
          f"{step_ms[len(step_ms) // 2]:.1f} ms for {a.scenes} scenes")
    report("learned", model, test)


if __name__ == "__main__":
    main()
