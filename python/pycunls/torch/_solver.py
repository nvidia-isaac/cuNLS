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

"""The minimizer of a :class:`BatchedProblem` and the two calls a layer makes: the solve and
its gradient (a ``SolutionGradient``), ordered on PyTorch's current stream."""

from __future__ import annotations

import contextlib
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch

from .. import _pycunls_core as _core
from ..builder import make_solver
from ._batched import BatchedProblem


class Solver:
    """Solves a :class:`BatchedProblem` and runs the C++ backward pass, on the solver's own
    stream joined to PyTorch's current stream (fork and join by events, so the work is ordered
    with the caller's and can be captured into the caller's CUDA graph). Nothing synchronizes
    the host unless ``real_time`` is off, when the minimizer reads its progress back."""

    def __init__(self, batched: BatchedProblem, method: str, options: Dict[str, Any],
                 backward_damping: float = 0.0):
        self.batched = batched
        self.real_time = bool(options.get("real_time", False))
        self.minimizer = make_solver(method, batched.constrained, options, "SolveLayer")
        self.gradient = _core.SolutionGradient(self.minimizer, damping=backward_damping)
        self.summary: Any = None
        self.backward_summary: Any = None
        self._initialized = False
        self._stream = _core.CudaStream()
        self._side = torch.cuda.ExternalStream(self._stream.get_stream())
        self._fork, self._join = torch.cuda.Event(), torch.cuda.Event()

    @contextlib.contextmanager
    def _on_solver_stream(self) -> Iterator[None]:
        """Orders the enclosed solver work after PyTorch's current stream and before what
        follows on it; PyTorch work inside (custom factors) runs on the solver's stream."""
        caller = torch.cuda.current_stream()
        self._fork.record(caller)
        self._side.wait_event(self._fork)
        with torch.cuda.stream(self._side):
            yield
        self._join.record(self._side)
        caller.wait_event(self._join)

    def solve(self) -> None:
        with self._on_solver_stream():
            if not self._initialized:
                self.minimizer.initialize(self._stream, self.batched.core)
                self._initialize_gradient()
                self._initialized = True
            self.summary = self.minimizer.minimize(self._stream, self.batched.core)

    def _initialize_gradient(self) -> None:
        """Sizes the gradient's buffers and keeps tensor views of them (fixed until the next
        initialize, so every backward reuses them)."""
        gradient, blocks = self.gradient, list(self.batched.states.values())
        gradient.initialize(self._stream, self.batched.core)
        self._xbar = [torch.from_dlpack(gradient.solution_cotangents(k))
                      for k in range(len(blocks))]
        self._rbars = [torch.from_dlpack(gradient.residual_cotangents(i))
                       for i in range(len(self.batched.factors))]
        self._constant = [torch.from_dlpack(gradient.constant_state_gradients(k))
                          if b.has_constants else None for k, b in enumerate(blocks)]

    def backward(self, cotangents: List[torch.Tensor]
                 ) -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]]]:
        """dL/dx* (ambient, ``[B * count, *shape]`` per state name) -> the residual cotangents of
        every factor batch and the constant states' tangent gradients (None without constants).
        The results are views of the gradient's buffers, valid until the next backward."""
        blocks = list(self.batched.states.values())
        with self._on_solver_stream():
            for view, b, g in zip(self._xbar, blocks, cotangents):
                view.copy_(b.kind.to_tangent(b.buffer, g).reshape(view.shape))
            self.backward_summary = self.gradient.backward(self._stream, self.batched.core)
        return self._rbars, self._constant
