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

"""The problem of one instance (one environment, one robot, one scene): named states, factors,
constraints and the factors' named data. A declaration only; :class:`SolveLayer` builds the GPU
problem for a batch of instances."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ._factors import Factor
from ._states import StateRef, States, StateType, as_ref


@dataclasses.dataclass
class StateDecl:
    """The states named ``states.name`` of one instance."""
    states: States
    init: torch.Tensor                       # [count, *shape] default values
    fixed: np.ndarray                        # indices held constant during the solve
    bounds: Optional[Tuple[torch.Tensor, torch.Tensor]]  # [count, dim] lower, upper
    stages: Optional[np.ndarray]             # [count] time stages (block-tridiagonal solver)


@dataclasses.dataclass
class FactorDecl:
    """One factor batch of one instance."""
    factor: Any                              # a Factor module or a built-in factor batch class
    slots: List[States]                      # the state set of every slot
    indices: np.ndarray                      # [n, slots] state index of every factor and slot
    data: List[str]                          # data names, in the factor's order
    loss: Any                                # a pycunls loss batch, or None
    weight: float
    constraint: Optional[Tuple[str, float]]  # ("equality" | "inequality", scale), or None
    kwargs: Dict[str, Any]                   # other constructor arguments of a built-in

    @property
    def count(self) -> int:
        return self.indices.shape[0]


class Problem:
    """The least-squares problem of one instance, declared once and solved for a whole batch of
    instances by :class:`SolveLayer`::

        prob = pt.Problem()
        pose = prob.state("pose", pt.SE3, N + 1, fixed=[0])       # the measured first pose
        u = prob.state("u", pt.Vector(4), N, bounds=(0.0, 8.0))
        prob.factor(Dynamics(), pose[:-1], u, pose[1:], data={"dt": torch.full((N,), 0.05)})
        prob.factor(pycunls.SE3PriorFactorBatch, pose[-1], data={"goal": torch.eye(4)[None]})

    Factors connect to slices of states (one state per factor; a single state is broadcast to
    every factor). Data arrays have one row per factor and a name; a :class:`SolveLayer` call
    takes new values for them (and for the states) by these names.
    """

    def __init__(self):
        self._states: Dict[str, StateDecl] = {}
        self._factors: List[FactorDecl] = []
        self._data: Dict[str, torch.Tensor] = {}

    # -- declaration --------------------------------------------------------------------------

    def state(self, name: str, kind: StateType, count: int, *, fixed: Sequence[int] = (),
              bounds: Optional[Tuple[Any, Any]] = None, init: Optional[torch.Tensor] = None,
              stages: Optional[Sequence[int]] = None) -> States:
        """Declares ``count`` states of ``kind`` named ``name``.

        Args:
            fixed: Indices of the states held constant (their values are inputs with gradients:
                e.g. the measured first state of an MPC horizon).
            bounds: Vector states: ``(lower, upper)``, scalars or ``[count, dim]``; the problem
                is then solved with the augmented Lagrangian.
            init: Default values ``[count, *kind.shape]`` (identity / zeros otherwise).
            stages: Time stage of every state, for ``linear_solver="BlockTridiagonal"``.

        Returns:
            The :class:`States`, to connect factors to.
        """
        self._check_name(name)
        init = kind.identity(count, "cpu") if init is None else torch.as_tensor(
            init, dtype=torch.float32).reshape((count,) + kind.shape)
        if bounds is not None:
            if kind.shape != (kind.tangent,):
                raise TypeError(f"Problem.state: bounds are for vector states (got {kind!r}).")
            bounds = tuple(torch.as_tensor(b, dtype=torch.float32).expand(count, kind.tangent)
                           .contiguous() for b in bounds)
        states = States(name, kind, count)
        self._states[name] = StateDecl(
            states, init, np.asarray(fixed, dtype=np.int64).reshape(-1), bounds,
            None if stages is None else np.asarray(stages, dtype=np.int64).reshape(count))
        return states

    def factor(self, factor, *states, data: Optional[Dict[str, Any]] = None, loss=None,
               weight: float = 1.0, **kwargs) -> None:
        """Adds a factor batch.

        Args:
            factor: A :class:`Factor` module, or a built-in factor batch class (e.g.
                ``pycunls.SE3PriorFactorBatch``).
            *states: One state slice per slot, in slot order.
            data: ``{name: tensor [n, ...]}``, the factor's data arrays in its order (the
                residual's data arguments; a built-in's measurement arrays). The names are
                inputs of the layer.
            loss: A robust loss (a ``pycunls`` loss batch, e.g.
                ``pycunls.HuberLossFunctionBatch(0.1)``).
            weight: Residual scale (the cost is weighted by weight²).
            **kwargs: Other constructor arguments of a built-in class.
        """
        self._factors.append(self._declare(factor, states, data, loss, weight, None, kwargs))

    def constraint(self, factor, *states, data: Optional[Dict[str, Any]] = None,
                   kind: str = "equality", scale: float = 1.0, **kwargs) -> None:
        """Adds constraints: every residual row of the factor is ``scale * r = 0``
        (``kind="equality"``) or ``scale * r <= 0`` (``"inequality"``). Same arguments as
        :meth:`factor`; the problem is then solved with the augmented Lagrangian."""
        if kind not in ("equality", "inequality"):
            raise ValueError(f"Problem.constraint: kind must be 'equality' or 'inequality' "
                             f"(got {kind!r}).")
        self._factors.append(self._declare(factor, states, data, None, 1.0, (kind, scale),
                                           kwargs))

    # -- read by SolveLayer ---------------------------------------------------------------------

    @property
    def states(self) -> Dict[str, StateDecl]:
        return dict(self._states)

    @property
    def factors(self) -> List[FactorDecl]:
        return list(self._factors)

    @property
    def data(self) -> Dict[str, torch.Tensor]:
        """Default values of the data arrays, by name."""
        return dict(self._data)

    @property
    def modules(self) -> List[Factor]:
        """The problem's :class:`Factor` modules."""
        return [f.factor for f in self._factors if isinstance(f.factor, Factor)]

    # -- internals ------------------------------------------------------------------------------

    def _check_name(self, name: str) -> None:
        if not name.isidentifier():
            raise ValueError(f"Problem: names are keyword arguments of the layer (got {name!r}, "
                             "expected an identifier).")
        if name in self._states or name in self._data:
            raise ValueError(f"Problem: the name {name!r} is taken. Fix: choose another name.")

    def _declare(self, factor, states, data, loss, weight, constraint, kwargs) -> FactorDecl:
        refs: List[StateRef] = [as_ref(s) for s in states]
        if not refs:
            raise TypeError("Problem.factor: connect at least one state set.")
        n = max(len(r.indices) for r in refs)
        for r in refs:
            if len(r.indices) not in (1, n):
                raise ValueError(f"Problem.factor: every slot needs {n} states (one per factor) "
                                 f"or 1 (broadcast); {r.states.name!r} gives {len(r.indices)}.")
            if r.indices.size and (r.indices.min() < 0 or r.indices.max() >= r.states.count):
                raise IndexError(f"Problem.factor: an index of {r.states.name!r} is out of "
                                 f"range [0, {r.states.count}).")
        for r in refs:
            if r.states.name not in self._states or self._states[r.states.name].states is not \
                    r.states:
                raise ValueError(f"Problem.factor: {r.states.name!r} is not a state set of this "
                                 "problem.")
        indices = np.stack([np.broadcast_to(r.indices, (n,)) for r in refs], 1)
        names = []
        for name, value in (data or {}).items():
            self._check_name(name)
            value = torch.as_tensor(value, dtype=torch.float32)
            self._data[name] = value.expand((n,) + tuple(value.shape[1:])).contiguous()
            names.append(name)
        return FactorDecl(factor, [r.states for r in refs], indices, names, loss, float(weight),
                          constraint, dict(kwargs))
