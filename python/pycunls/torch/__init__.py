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

"""cuNLS for PyTorch: nonlinear least-squares solves as differentiable layers, with factors
written in PyTorch.

Build the problem from tensors in your model's ``forward`` and solve it with a
:class:`Solver`, a submodule like any layer::

    import torch
    import pycunls.torch as pt

    class Dynamics(pt.Factor):                      # an nn.Module: its parameters train
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Linear(4, 2)

        def residual(self, x0: pt.Vector(2), u: pt.Vector(2), x1: pt.Vector(2), dt):
            return x1 - x0 - dt[:, None] * self.net(torch.cat([x0, u], -1))

    class Planner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dynamics = Dynamics()
            self.solver = pt.Solver(iterations=10)

        def forward(self, x0, goal):                # [B, 2], [B, 2]
            p = pt.Problem(batch_size=x0.shape[0])
            x = p.add_state(pt.Vector(2), N + 1, init=x0[:, None], fixed=0)
            u = p.add_state(pt.Vector(2), N)
            p.add_factor(self.dynamics, x[:-1], u, x[1:], dt=0.1)
            p.add_factor(pt.VectorPrior(), x[-1], target=goal[:, None], weight=10.0)
            return self.solver(p)[u]                # [B, N, 2], differentiable

Instances of different structures (counts, connections) form one batch with
``pt.Problem.batch([...])``. The solution is differentiable with respect to every tensor the
problem was built from (factor data, fixed states' values) and the factors' parameters, by
implicit differentiation at the solution (one extra linear solve).
"""

from ._factors import (Builtin, Data, Factor, LinkOrientation, LinkPose, LinkPosition, PnP,
                       PointToPlane, PointToPoint, Posture, Reprojection, SE3Between, SE3Prior,
                       SO3Between, SO3Prior, VectorBetween, VectorPrior)
from ._lie import mm, mv, se3_exp, se3_hat, se3_inverse, se3_log, so3_exp, so3_hat, so3_log
from ._problem import Problem
from ._solver import Solution, Solver
from ._states import SE3, SO3, Articulation, States, StateType, Vector

__all__ = [
    "Problem", "Solver", "Solution", "Factor", "Data", "Builtin", "SE3Prior", "SE3Between",
    "SO3Prior", "SO3Between", "VectorPrior", "VectorBetween", "PointToPoint", "PointToPlane", "Reprojection", "PnP",
    "LinkPosition", "LinkOrientation", "LinkPose", "Posture", "States", "StateType", "SE3",
    "SO3", "Vector", "Articulation", "mm", "mv", "so3_hat", "so3_exp", "so3_log",
    "se3_hat", "se3_exp", "se3_log", "se3_inverse",
]
