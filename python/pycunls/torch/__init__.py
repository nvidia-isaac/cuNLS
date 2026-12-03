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

"""cuNLS for PyTorch: factors written in PyTorch, and batched solves as differentiable layers.

Declare the problem of one instance, then solve it for a batch of instances inside a model::

    import torch, pycunls
    import pycunls.torch as pt

    class Dynamics(pt.Factor):                      # an nn.Module: its parameters train
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Linear(4, 2)

        def residual(self, x0: pt.Vector(2), u: pt.Vector(2), x1: pt.Vector(2), dt):
            return x1 - x0 - dt[:, None] * self.net(torch.cat([x0, u], -1))

    prob = pt.Problem()
    x = prob.state("x", pt.Vector(2), N + 1, fixed=[0])
    u = prob.state("u", pt.Vector(2), N)
    prob.factor(Dynamics(), x[:-1], u, x[1:], data={"dt": torch.full((N,), 0.1)})
    prob.factor(pycunls.PriorVectorFactorBatch, x[-1], data={"goal": torch.zeros(1, 2)})

    layer = pt.SolveLayer(prob, batch_size=1024, iterations=10)
    sol = layer(x=x_init, goal=goals)               # x_init [1024, N + 1, 2], goals [1024, 1, 2]
    loss = cost(sol.u)
    loss.backward()                                 # -> goals.grad, x_init.grad (fixed rows),
                                                    #    the Dynamics parameters

The solution is differentiable with respect to every input (factor data, fixed states' values)
and the factors' parameters, by implicit differentiation at the solution (one extra linear solve).
"""

from ._factors import Builtin, Factor
from ._layer import Solution, SolveLayer
from ._lie import mm, mv, se3_exp, se3_hat, se3_inverse, se3_log, so3_exp, so3_hat, so3_log
from ._problem import Problem
from ._states import SE3, SO3, States, StateType, Vector

__all__ = [
    "Problem", "SolveLayer", "Solution", "Factor", "Builtin", "States", "StateType", "SE3",
    "SO3", "Vector", "mm", "mv", "so3_hat", "so3_exp", "so3_log", "se3_hat", "se3_exp",
    "se3_log", "se3_inverse",
]
