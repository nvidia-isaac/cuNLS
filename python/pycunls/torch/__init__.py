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
        def __init__(self, horizon):
            super().__init__()
            self.horizon = horizon
            self.dynamics = Dynamics()
            self.solver = pt.Solver(iterations=10)

        def forward(self, x0, goal):                # [B, 2], [B, 2]
            N = self.horizon
            p = pt.Problem(batch_size=x0.shape[0])
            x = p.add_state(pt.Vector(2), N + 1, init=x0[:, None], fixed=0)
            u = p.add_state(pt.Vector(2), N)
            p.add_factor(self.dynamics, x[:-1], u, x[1:], dt=0.1)
            p.add_factor(pt.VectorPrior(), x[-1], target=goal[:, None], weight=10.0)
            return self.solver(p)[u]                # [B, N, 2], differentiable

    planner = Planner(horizon=20).cuda()            # the solve runs on the GPU
    u = planner(torch.zeros(8, 2, device="cuda"), torch.ones(8, 2, device="cuda"))

Instances of different structures (counts, connections) form one batch with
``pt.Problem.batch([...])``. The solution is differentiable, by implicit differentiation at the
solution (one extra linear solve), with respect to the factors' parameters, the weights, the
fixed states' values, and the factor data of PyTorch factors and of the built-ins that have a
PyTorch reference residual (``pt.Builtin`` wraps any other factor batch: its weights only).
"""

from ._factors import (Builtin, Correction, Data, Factor, LinkOrientation, LinkPose,
                       LinkPosition, PnP, PointToPlane, PointToPoint, Posture, Quadrotor,
                       QuadrotorCorrection, Reprojection, ResidualCorrection, SE2Between,
                       SE2Correction, SE2Prior, SE3Between, SE3Correction, SE3Prior,
                       Sim2Between, Sim2Correction, Sim2Prior, Sim3Between, Sim3Correction,
                       Sim3Prior, SO2Between, SO2Prior, SO3Between, SO3Prior, VectorBetween,
                       VectorPrior, part)
from ._lie import (mm, mv, se2_exp, se2_hat, se2_inverse, se2_log, se3_exp, se3_hat, se3_inverse,
                   se3_log, sim2_exp, sim2_hat, sim2_inverse, sim2_log, sim3_exp, sim3_hat,
                   sim3_inverse, sim3_log, so2_exp, so2_hat, so2_log, so3_exp, so3_hat, so3_log)
from ._problem import Problem
from ._solver import Solution, Solver
from ._states import SE2, SE3, SO2, SO3, Articulation, Sim2, Sim3, States, StateType, Vector

__all__ = [
    "Problem", "Solver", "Solution", "Factor", "Data", "Builtin",
    # states
    "States", "StateType", "Vector", "SO2", "SE2", "Sim2", "SO3", "SE3", "Sim3", "Articulation",
    # built-in factors
    "VectorPrior", "VectorBetween", "SO2Prior", "SO2Between", "SE2Prior", "SE2Between",
    "Sim2Prior", "Sim2Between", "SO3Prior", "SO3Between", "SE3Prior", "SE3Between", "Sim3Prior",
    "Sim3Between", "PointToPoint", "PointToPlane", "Reprojection", "PnP", "Quadrotor",
    "LinkPosition", "LinkOrientation", "LinkPose", "Posture",
    # hybrid corrections
    "Correction", "part", "ResidualCorrection", "SE2Correction", "Sim2Correction",
    "SE3Correction", "Sim3Correction", "QuadrotorCorrection",
    # Lie maps
    "mm", "mv", "so2_hat", "so2_exp", "so2_log", "se2_hat", "se2_exp", "se2_log", "se2_inverse",
    "sim2_hat", "sim2_exp", "sim2_log", "sim2_inverse", "so3_hat", "so3_exp", "so3_log",
    "se3_hat", "se3_exp", "se3_log", "se3_inverse", "sim3_hat", "sim3_exp", "sim3_log",
    "sim3_inverse",
]
