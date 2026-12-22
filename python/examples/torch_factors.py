# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Factors written with pycunls.torch's manifold types: one example per pattern.

pycunls.torch ships no factor library: a factor is a few lines with the value types, so copy the
one closest to what you need. In order, building up:

* :class:`VectorPrior`: the minimal factor (one state, tensor data, ``pt.Data`` broadcasting).
* :class:`PoseBetween`: group-valued data, ``log()`` residuals (a pose graph).
* :class:`PointToPlane`: moving points (``pose.act(p)``); one pose shared by K factors.
* :class:`Reprojection`: a learnable parameter (camera intrinsics) trained through the solve.
* :class:`LearnedOdometry`: a network inside the residual; group data from a network output.
* :class:`ConstantVelocity`: mixed state kinds (``pt.SE3`` and ``pt.Vector(6)``), ``plus`` and
  ``minus``.
* :class:`GraspPose`, :class:`Posture`: articulated robots (``q.link(i)``, ``q.joint_q``).

Run ``python torch_factors.py`` for a small solve with each (needs a GPU).
"""

from __future__ import annotations

import torch

import pycunls.torch as pt


class VectorPrior(pt.Factor):
    """Pulls a 3-vector to ``target``: r = x - target."""

    def residual(self, x: pt.Vector(3), target: pt.Data(3)):
        return x - target


class PoseBetween(pt.Factor):
    """Relates poses a and b by ``delta`` = b⁻¹ a (the inverse relative pose): r = Log(δ a⁻¹ b),
    [ω, v]. Zero when b = a δ⁻¹."""

    def residual(self, a: pt.SE3, b: pt.SE3, delta: pt.Data(pt.SE3)):
        return (delta * a.between(b)).log()


class PointToPlane(pt.Factor):
    """Distance of a body point ``source`` (moved into the world by the pose) to the plane
    through ``target`` with unit ``normal`` (world frame): r = n · (target - (R source + t))."""

    def residual(self, pose: pt.SE3, target: pt.Data(3), source: pt.Data(3),
                 normal: pt.Data(3)):
        return (normal * (target - pose.act(source))).sum(-1, keepdim=True)


class Reprojection(pt.Factor):
    """A world point seen by a pinhole camera (pose world_from_camera) at ``pixel``, with
    learnable intrinsics (fx, fy, cx, cy): P_c = T⁻¹ P, r = (fx, fy) P_c.xy / P_c.z + (cx, cy) -
    pixel. The depth is clamped at 1e-3 (points behind the camera give large residuals)."""

    def __init__(self, fx: float = 1.0, fy: float = 1.0, cx: float = 0.0, cy: float = 0.0):
        super().__init__()
        self.intrinsics = torch.nn.Parameter(torch.tensor([fx, fy, cx, cy]))

    def residual(self, world_from_camera: pt.SE3, point: pt.Vector(3), pixel: pt.Data(2)):
        pc = world_from_camera.inv().act(point)
        uv = pc[:, :2] / pc[:, 2:].clamp_min(1e-3)
        return self.intrinsics[:2] * uv + self.intrinsics[2:] - pixel


class LearnedOdometry(pt.Factor):
    """A pose between with a learned correction: r = Log(δ a⁻¹ b) - net(·). The network reads
    the plain between residual (detached: it corrects the measurement model, not the states)."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(6, hidden), torch.nn.Tanh(),
                                       torch.nn.Linear(hidden, 6))

    def residual(self, a: pt.SE3, b: pt.SE3, delta: pt.Data(pt.SE3)):
        r = (delta * a.between(b)).log()
        return r - self.net(r.detach())


class ConstantVelocity(pt.Factor):
    """A pose moves with its body velocity ``v0`` ([ω, v], a vector state) for ``dt``:
    r = x1 ⊟ (x0 ⊞ dt v0)."""

    def residual(self, x0: pt.SE3, v0: pt.Vector(6), x1: pt.SE3, dt: pt.Data()):
        return x1.minus(x0.plus(dt[:, None] * v0))


class GraspPose(pt.Factor):
    """A link of an articulated robot should have the world pose ``target``:
    r = Log(target⁻¹ X_link), [ω, v]. ``link`` is the link index of every factor."""

    def residual(self, q: pt.Articulation, link: pt.Data(dtype=torch.int32),
                 target: pt.Data(pt.SE3)):
        return q.link(link).minus(target)


class Posture(pt.Factor):
    """Joint coordinates near ``target`` (robots with scalar joints only, e.g. revolute arms):
    r = q - target."""

    def residual(self, q: pt.Articulation, target):
        return q.joint_q - target


def main() -> None:
    torch.manual_seed(0)
    solver = pt.Solver()

    # A pose graph: a loop of N poses with noisy relative measurements, the first held fixed.
    N = 8
    truth = pt.SE3.exp(rotation=0.3 * torch.randn(N, 3, device="cuda"),
                       translation=torch.randn(N, 3, device="cuda"))
    ia, ib = list(range(N)), [(i + 1) % N for i in range(N)]
    noise = pt.SE3.exp(rotation=0.01 * torch.randn(N, 3, device="cuda"),
                       translation=0.01 * torch.randn(N, 3, device="cuda"))
    delta = truth[ib].inv() * truth[ia] * noise
    p = pt.Problem()
    init = pt.SE3.cat([truth[:1], pt.SE3.identity(N - 1, device="cuda")])   # pose 0 known
    x = p.add_state(pt.SE3, N, init=init, fixed=0)
    p.add_factor(PoseBetween(), x[ia], x[ib], delta=delta)
    sol = solver(p)[x]
    err = (sol.translation - truth.translation).norm(dim=-1).max()
    print(f"pose graph: max translation error {err.item():.3f} (noise 0.01)")

    # Point-to-plane alignment: K correspondences of one pose; the factor count comes from the data.
    K = 200
    pose = pt.SE3.exp(rotation=torch.tensor([0.1, -0.2, 0.05], device="cuda"),
                      translation=torch.tensor([0.3, 0.1, -0.2], device="cuda"))
    source = torch.randn(K, 3, device="cuda")
    normal = torch.nn.functional.normalize(torch.randn(K, 3, device="cuda"), dim=-1)
    p = pt.Problem()
    T = p.add_state(pt.SE3, 1)
    p.add_factor(PointToPlane(), T, target=pose.act(source), source=source, normal=normal)
    err = solver(p)[T].minus(pose).norm()
    print(f"point to plane: pose error {err.item():.2e}")

    # A constant-velocity track: poses and velocities, the first pose and the measurements known.
    steps, dt = 10, 0.1
    v = torch.tensor([0.0, 0.0, 0.5, 1.0, 0.0, 0.0], device="cuda")
    track = [pt.SE3.identity(device="cuda")]
    for _ in range(steps):
        track.append(track[-1].plus(dt * v))
    track = pt.SE3.stack(track)
    p = pt.Problem()
    poses = p.add_state(pt.SE3, steps + 1, init=track, fixed=[0, steps])
    vel = p.add_state(pt.Vector(6), steps)
    p.add_factor(ConstantVelocity(), poses[:-1], vel, poses[1:], dt=dt)
    print(f"constant velocity: mean velocity {solver(p)[vel].mean(0).tolist()}")


if __name__ == "__main__":
    main()
