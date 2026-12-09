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

"""How cuNLS evaluates a PyTorch factor during a solve.

* :class:`Linearizer`: the residual and its Jacobian with respect to the read slots' tangents
  (``torch.func``, forward or reverse mode, optionally ``torch.compile``'d).
* :class:`_CallSite`: one evaluation site of the minimizer (its output buffers, state pointers
  and item order) as PyTorch views, and the work of one evaluation there.
* :class:`TorchFactorBatch`: the ``CustomFactorBatch`` cuNLS calls. With ``record`` it records
  each call site's work once as a CUDA graph and registers it with C++, which then launches the
  graph itself: no Python on the solve path. Inside a user's capture it evaluates in place.
"""

from __future__ import annotations

import sys
import types
from typing import Dict, List, Tuple

import torch
import warp as wp

from .. import _pycunls_core as _core
from .._arrays import borrow_stream
from ._factors import Factor, FactorSpec


def compiled(fn, name: str):
    """``torch.compile(fn)`` on a copy of fn with its own code object: torch.compile counts its
    recompilation limit per code object, and the closures of many factors share one."""
    names = {"co_name": name}
    if sys.version_info >= (3, 11):         # co_qualname is new in Python 3.11
        names["co_qualname"] = name
    code = fn.__code__.replace(**names)
    own = types.FunctionType(code, fn.__globals__, name, fn.__defaults__, fn.__closure__)
    return torch.compile(own)


def bucket(n: int) -> int:
    """The smallest size >= n of the form k * 2^(e - 3): at most 12.5% more items, eight sizes
    per octave."""
    if n <= 16:
        return n
    step = 1 << (n.bit_length() - 4)
    return -(-n // step) * step


class Linearizer:
    """Residuals and Jacobians of a :class:`Factor` on gathered states (``[n, *shape]`` per
    read slot) and data rows.

    ``residual`` and ``linearize`` are closures over the factor, not methods: a compiled bound
    method would make the linearizer a reference cycle, freed by the garbage collector at an
    arbitrary time (possibly inside a user's CUDA graph capture, which a free invalidates)."""

    def __init__(self, factor: Factor, spec: FactorSpec, compile: bool):
        self._slots = slots = [spec.slots[k] for k in spec.reads]
        self._basis: Dict[Tuple[int, torch.device], List[torch.Tensor]] = {}
        self.reverse = reverse = spec.mode == "reverse"

        def residual(states: List[torch.Tensor], data: List[torch.Tensor]) -> torch.Tensor:
            return factor.forward(*states, *data)

        def linearize(states: List[torch.Tensor], data: List[torch.Tensor],
                      basis: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
            """(r [n, m], J [n, m, read columns]): J by AD of r(x ⊞ δ) at δ = 0."""
            def f(*deltas):
                moved = [s.plus(x, d) for s, x, d in zip(slots, states, deltas)]
                return factor.forward(*moved, *data)

            if not slots:                         # reads data only: no Jacobian columns
                r = f()
                return r, r.new_zeros(r.shape + (0,))
            zeros = [x.new_zeros(x.shape[0], s.tangent) for s, x in zip(slots, states)]
            if reverse:                           # one VJP per row (items are independent)
                r, vjp = torch.func.vjp(f, *zeros)
                m = r.shape[1]
                rows = torch.eye(m, dtype=r.dtype, device=r.device)[:, None, :].expand(
                    m, r.shape[0], m)
                return r, torch.cat(torch.func.vmap(vjp)(rows), -1).permute(1, 0, 2)
            r = f(*zeros)                         # one JVP per column

            def column(*tangents):
                return torch.func.jvp(f, tuple(zeros), tangents)[1]

            return r, torch.func.vmap(column)(*basis).permute(1, 2, 0)

        if compile:
            tag = f"{type(factor).__name__}_{id(self)}"
            residual = compiled(residual, f"residual_{tag}")
            linearize = compiled(linearize, f"linearize_{tag}")
        self.residual, self.linearize = residual, linearize

    def basis(self, n: int, device) -> List[torch.Tensor]:
        """Forward mode: per read slot ``[J, n, T]``, the tangent of every read column."""
        key = (n, device)
        if key not in self._basis:
            J = sum(s.tangent for s in self._slots)
            basis, col = [], 0
            for s in self._slots:
                e = torch.zeros(J, n, s.tangent, dtype=torch.float32, device=device)
                for c in range(s.tangent):
                    e[col + c, :, c] = 1
                basis.append(e)
                col += s.tangent
            self._basis[key] = basis
        return self._basis[key]


@wp.kernel
def _gather_kernel(pointers: wp.array2d(dtype=wp.uint64), slot: int,
                   out: wp.array2d(dtype=float)):
    t, i = wp.tid()
    out[t, i] = wp.array(ptr=pointers[t, slot], shape=(out.shape[1],), dtype=float)[i]


class _CallSite:
    """One evaluation site: cuNLS's buffers for it as PyTorch views, and its work. It does not
    hold its batch (no reference cycle: see :class:`Linearizer`)."""

    def __init__(self, batch: "TorchFactorBatch", res_ptr: int, jac_ptr: int, sp_ptr: int,
                 ids_ptr: int, n: int):
        spec, device = batch.spec, batch.device
        wd = wp.get_cuda_device()

        def view(ptr, dtype, shape):
            return wp.array(ptr=ptr, dtype=dtype, shape=shape, device=wd, copy=False)

        self.raw, self.n = (res_ptr, jac_ptr, sp_ptr, ids_ptr), n
        self.res = wp.to_torch(view(res_ptr, wp.float32, (n, spec.residual_size)))
        self.jac = (wp.to_torch(view(jac_ptr, wp.float32, (n, spec.residual_size,
                                                          sum(s.tangent for s in spec.slots))))
                    if jac_ptr else None)
        self.pointers = view(sp_ptr, wp.uint64, (n, len(spec.slots)))
        self.ids = (wp.to_torch(view(ids_ptr, wp.int32, (n,))).long() if ids_ptr
                    else torch.arange(n, device=device) % batch.num_active_factors)
        # PyTorch evaluates m >= n items (a bucket size, so batches of many structures reuse a
        # few compiled shapes); rows n..m-1 repeat real items and are dropped.
        self.m = bucket(n)
        self.states = [torch.empty((self.m,) + spec.slots[k].shape, dtype=torch.float32,
                                   device=device) for k in spec.reads]
        self.pad = torch.arange(self.m, device=device) % n if self.m > n else None
        if self.pad is not None:
            self.ids = self.ids[self.pad]
        self.columns = torch.as_tensor(spec.read_columns, dtype=torch.long, device=device)

    def run(self, batch: "TorchFactorBatch") -> None:
        """Evaluates on the current stream: the built-in base (if any), then the PyTorch part."""
        spec = batch.spec
        stream = torch.cuda.current_stream().cuda_stream
        res_ptr, jac_ptr, sp_ptr, ids_ptr = self.raw
        if batch.base is not None:
            batch.base.evaluate_items(res_ptr, jac_ptr, sp_ptr, stream, ids_ptr, self.n)
        wstream = borrow_stream(stream)
        n, m = self.n, self.m
        for k, out in zip(spec.reads, self.states):
            flat = out[:n].view(n, -1)
            wp.launch(_gather_kernel, dim=flat.shape, inputs=[self.pointers, k],
                      outputs=[wp.from_torch(flat)], stream=wstream)
            if m > n:
                out[n:] = out[:m - n]
        data = [batch.data[i].index_select(0, self.ids) for i in spec.data]
        if self.jac is None:
            r, J = batch.linearizer.residual(self.states, data)[:n], None
        else:
            lin = batch.linearizer          # reverse mode needs no basis
            r, J = lin.linearize(self.states, data,
                                 [] if lin.reverse else lin.basis(m, batch.device))
            r, J = r[:n], J[:n]
        if batch.base is None:
            self.res.copy_(r)
            if J is not None:
                self.jac.copy_(J)
            return
        c = 0                     # a hybrid: add the correction to the parts it corrects
        for r0, r1 in spec.ranges:
            self.res[:, r0:r1] += r[:, c:c + r1 - r0]
            if J is not None:
                self.jac[:, r0:r1, :].index_add_(2, self.columns, J[:, c:c + r1 - r0])
            c += r1 - r0


class TorchFactorBatch(_core.CustomFactorBatch):
    """cuNLS's view of a :class:`Factor` (and its built-in ``base``, if any)."""

    def __init__(self, factor: Factor, spec: FactorSpec, data: List[torch.Tensor], capacity: int,
                 base, linearizer: Linearizer):
        super().__init__(spec.residual_size, [s.tangent for s in spec.slots], capacity)
        self.factor, self.spec, self.data, self.base = factor, spec, data, base
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.linearizer = linearizer
        #: Record call sites as CUDA graphs (set by the solver once a structure is reused).
        self.record = False
        self._sites: Dict[Tuple[int, ...], _CallSite] = {}
        self._graphs: Dict[Tuple[int, ...], torch.cuda.CUDAGraph] = {}

    def evaluate(self, res_ptr, jac_ptr, sp_ptr, stream_handle, ids_ptr, num_ids) -> bool:
        key = (res_ptr, jac_ptr, sp_ptr, ids_ptr, num_ids)
        site = self._sites.get(key)
        if site is None:
            site = self._sites[key] = _CallSite(self, *key)
        stream = torch.cuda.ExternalStream(stream_handle, device=self.device)
        with torch.cuda.stream(stream), torch.no_grad():
            if not self.record or torch.cuda.is_current_stream_capturing():
                site.run(self)                # direct (or into the user's capture)
            else:
                self._record(key, site, stream)
        return True

    def _record(self, key, site: _CallSite, stream) -> None:
        """Records the site's work as a CUDA graph (after one warm-up run: lazy initialization
        and compilation stay out of the graph), runs it, and hands it to C++: later evaluations
        at this site launch it without calling Python."""
        site.run(self)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            site.run(self)
        self._graphs[key] = graph
        self.register_graph(key[0], key[1], key[2], key[3], key[4], graph.raw_cuda_graph_exec())

    def reset(self) -> None:
        """Forgets the call sites and graphs (new buffers or sizes)."""
        self.clear_graphs()
        self._sites.clear()
        self._graphs.clear()
