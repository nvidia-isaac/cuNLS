# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Feasibility benchmark: a training step through the quadrotor MPC layer.

Forward (solve) + backward (implicit gradient into the MLP correction, the references and the
initial states) for B drones x N steps; reports the median times of each part.

    python torch_layer_training_benchmark.py --drones 4096 --hidden 64 --mode hybrid
"""
import argparse
import time

import numpy as np
import torch

import pycunls.torch as pt
from torch_factor_benchmark import build, mlp

ap = argparse.ArgumentParser()
ap.add_argument("--drones", type=int, default=1024)
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--iterations", type=int, default=10)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--mode", default="hybrid-compiled+recorded")
ap.add_argument("--repeats", type=int, default=5)
a = ap.parse_args()

torch.manual_seed(0)
B, N = a.drones, a.steps
net = mlp(a.hidden)
prob, poses0, thrust0 = build(B, N, a.mode, correction=net)
layer = pt.SolveLayer(prob, method="lm", max_num_iterations=a.iterations, real_time=True,
                      state_tolerance=0.0, cost_tolerance=0.0, linear_solver="BlockTridiagonal")
params = list(layer.parameters())
opt = torch.optim.Adam(params, lr=1e-3) if params else None
target = prob.data["target"].clone().requires_grad_(True)   # differentiable references
poses0, thrust0 = poses0.cuda(), thrust0.cuda()
fw, bw = [], []
for r in range(a.repeats + 1):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = layer(pose=poses0, thrust=thrust0, target=target)
    loss = (out["thrust"] - 2.5).square().mean() + out["pose"][:, :3, 3].square().mean()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    if opt:
        opt.zero_grad()
    target.grad = None
    loss.backward()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    if opt:
        opt.step()
    fw.append(t1 - t0)
    bw.append(t2 - t1)
print(f"{a.mode} drones={B} hidden={a.hidden}: forward {np.median(fw[1:])*1e3:.2f} ms, "
      f"backward {np.median(bw[1:])*1e3:.2f} ms ({layer.last_backward.message}); "
      f"|grad net| {sum(p.grad.norm()**2 for p in params)**0.5 if params else 0:.3e} "
      f"|grad target| {target.grad.norm():.3e}")
