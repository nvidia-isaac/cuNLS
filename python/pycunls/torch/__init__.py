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
written in PyTorch on cuNLS's manifolds.

Build the problem from tensors in your model's ``forward`` and solve it with a :class:`Solver`,
a submodule like any layer::

    import torch
    import pycunls.torch as pt

    class PoseBetween(pt.Factor):
        def residual(self, a: pt.SE3, b: pt.SE3, delta: pt.Data(pt.SE3)):
            return (delta * a.between(b)).log()

    class PoseGraph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.between = PoseBetween()
            self.solver = pt.Solver()

        def forward(self, init, delta, ia, ib):     # pt.SE3 [N], pt.SE3 [E], index lists
            p = pt.Problem()
            x = p.add_state(pt.SE3, len(init), init=init, fixed=0)
            p.add_factor(self.between, x[ia], x[ib], delta=delta)
            return self.solver(p)[x]                 # a pt.SE3 [N], differentiable

The value types (:class:`SO2`, :class:`SE2`, :class:`Sim2`, :class:`SO3`, :class:`SE3`,
:class:`Sim3`, :class:`Vector`, :class:`Articulation`) are built from and read as textbook
quantities (matrices, rotations and translations, quaternions with an explicit order). The
solution is differentiable by implicit differentiation at the solution (one extra linear solve)
with respect to the factors' parameters, data and weights and the fixed states' values.
:class:`ManifoldParameter` makes group values train with any ``torch.optim`` optimizer.

Instances of different structures (counts, connections) form one batch with
``pt.Problem.batch([...])``. Requires a CUDA build of PyTorch (``pip install
"pycunls-cu13[torch]"``).
"""

try:
    import torch as _torch
except ModuleNotFoundError as _error:  # pragma: no cover - depends on the environment
    raise ImportError(
        "pycunls.torch: PyTorch is not installed (got ModuleNotFoundError: No module named "
        "'torch'). Fix: pip install \"pycunls-cu13[torch]\", or install a CUDA 13 build of torch "
        "first.") from _error


def _check_torch() -> None:
    """The supported range (2.9, the first with CUDA 13 builds, or newer) and a CUDA 13 build."""
    import warnings
    version = tuple(int(p) for p in _torch.__version__.split("+")[0].split(".")[:2])
    if version < (2, 9):  # pragma: no cover - depends on the environment
        raise ImportError(
            f"pycunls.torch: PyTorch {_torch.__version__} is too old (got {_torch.__version__}, "
            "expected 2.9 or newer). Fix: pip install \"torch>=2.9\" --index-url "
            "https://download.pytorch.org/whl/cu130")
    cuda = _torch.version.cuda
    if cuda is not None and not cuda.startswith("13."):  # pragma: no cover
        warnings.warn(
            f"pycunls.torch: PyTorch is built for CUDA {cuda}, pycunls for CUDA 13: the process "
            "loads two CUDA runtimes. Fix: install torch from "
            "https://download.pytorch.org/whl/cu130.", stacklevel=3)


_check_torch()

from ._factor import Data, Factor  # noqa: E402
from ._groups import SE2, SE3, SO2, SO3, Group, Sim2, Sim3  # noqa: E402
from ._kinds import Articulation, ArticulationValue, Vector  # noqa: E402
from ._parameter import ManifoldParameter  # noqa: E402
from ._problem import Problem, States  # noqa: E402
from ._solver import Solution, Solver  # noqa: E402

__all__ = [
    "Problem", "Solver", "Solution", "States", "Factor", "Data", "ManifoldParameter",
    "Group", "SO2", "SE2", "Sim2", "SO3", "SE3", "Sim3", "Vector", "Articulation",
    "ArticulationValue",
]
