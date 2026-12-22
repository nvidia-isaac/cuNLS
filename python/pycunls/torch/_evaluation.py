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

"""How cuNLS evaluates a :class:`~pycunls.torch.Factor` during a solve (internal).

* :class:`Linearizer`: the residual and its Jacobian with respect to the slots' tangents
  (``torch.func``, forward or reverse mode, optionally ``torch.compile``'d), from the slots'
  storage rows.
* :class:`_CallSite`: one evaluation site of the minimizer (its output buffers, state pointers
  and factor order) as PyTorch views, and the work of one evaluation there.
* :class:`TorchFactorBatch`: the ``CustomFactorBatch`` cuNLS calls. With ``record`` it records
  each call site's work once as a CUDA graph and registers it with C++, which then launches the
  graph itself: no Python on the solve path. Inside a user's capture it evaluates in place.
"""

from __future__ import annotations

import functools
import sys
import types
import warnings
from typing import Dict, List, Optional, Tuple

import torch
import warp as wp

from .. import _pycunls_core as _core
from .._arrays import borrow_stream
from ._factor import Factor, FactorSpec


def compiled(fn, name: str):
    """``torch.compile(fn)`` on a copy of fn with its own code object: torch.compile counts its
    recompilation limit per code object, and the closures of many factors share one."""
    names = {"co_name": name}
    if sys.version_info >= (3, 11):         # co_qualname is new in Python 3.11
        names["co_qualname"] = name
    code = fn.__code__.replace(**names)
    own = types.FunctionType(code, fn.__globals__, name, fn.__defaults__, fn.__closure__)
    return torch.compile(own, options=_compile_options())


@functools.lru_cache(maxsize=None)
def _compile_options() -> Optional[dict]:
    """Options of every ``torch.compile`` call here: before PyTorch 2.14, a graph pass around an
    Inductor bug. A JVP makes zero tangents without storage (``_efficientzerotensor``), and
    Inductor may reuse one as the output buffer of a later kernel, which then writes to a null
    pointer (an illegal memory access on the GPU). The pass allocates these zeros. It applies to
    the functions compiled here only, not to the user's. The one use of PyTorch's private API
    (AGENTS.md, rule 8): remove it when the oldest supported release is 2.14."""
    if torch.__version__ >= (2, 14):
        return None
    from torch._inductor.custom_graph_pass import CustomGraphPass   # slow import

    class AllocateZeros(CustomGraphPass):
        def __call__(self, graph) -> None:
            for node in graph.find_nodes(op="call_function",
                                         target=torch.ops.aten._efficientzerotensor.default):
                value = node.meta["val"]
                kwargs = {"dtype": value.dtype, "layout": torch.strided, "device": value.device,
                          "pin_memory": False}
                with graph.inserting_before(node), value.fake_mode:
                    full = graph.call_function(torch.ops.aten.full.default,
                                               (list(value.shape), 0), kwargs)
                    full.meta = {**node.meta, "val": torch.full(value.shape, 0, **kwargs)}
                node.replace_all_uses_with(full)
                graph.erase_node(node)

        def uuid(self) -> str:              # the key of Inductor's cache of compiled code
            return "pycunls.torch.AllocateZeros.1"

    return {"post_grad_custom_pre_pass": AllocateZeros()}


def bucket(n: int) -> int:
    """The smallest size >= n of the form k * 2^(e - 3): at most 12.5% more factors, eight
    sizes per octave (a few compiled shapes serve every batch)."""
    if n <= 16:
        return n
    step = 1 << (n.bit_length() - 4)
    return -(-n // step) * step


class Linearizer:
    """Residuals and Jacobians of a :class:`Factor` from its slots' storage rows (``[n,
    *eval_shape]`` per slot) and data.

    ``residual`` and ``linearize`` are closures over the factor, not methods: a compiled bound
    method would make the linearizer a reference cycle, freed by the garbage collector at an
    arbitrary time (possibly inside a user's CUDA graph capture, which a free invalidates)."""

    def __init__(self, factor: Factor, spec: FactorSpec, compile: bool):
        self._slots = slots = list(spec.slots)
        self._basis: Dict[Tuple[int, torch.device], List[torch.Tensor]] = {}
        self.reverse = reverse = spec.mode == "reverse"

        def residual(rows: List[torch.Tensor], data: List[torch.Tensor]) -> torch.Tensor:
            states = [k.wrap(k.from_storage(r)) for k, r in zip(slots, rows)]
            return factor(*states, *data)

        def linearize(rows: List[torch.Tensor], data: List[torch.Tensor],
                      basis: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
            """(r [n, m], J [n, m, columns]): J by AD of r(x ⊞ δ) at δ = 0."""
            states = [k.from_storage(r) for k, r in zip(slots, rows)]

            def f(*deltas):
                return factor(*[k.wrap(k.plus(x, d)) for k, x, d in zip(slots, states, deltas)],
                              *data)

            zeros = [x.new_zeros(x.shape[0], k.tangent) for k, x in zip(slots, states)]
            if reverse:                           # one VJP per residual entry (factors independent)
                r, vjp = torch.func.vjp(f, *zeros)
                m = r.shape[1]
                rows_ = torch.eye(m, dtype=r.dtype, device=r.device)[:, None, :].expand(
                    m, r.shape[0], m)
                return r, torch.cat(torch.func.vmap(vjp)(rows_), -1).permute(1, 0, 2)
            r = f(*zeros)                         # one JVP per column

            def column(*tangents):
                return torch.func.jvp(f, tuple(zeros), tangents)[1]

            return r, torch.func.vmap(column)(*basis).permute(1, 2, 0)

        if compile:
            tag = f"{type(factor).__name__}_{id(self)}"
            residual = compiled(residual, f"residual_{tag}")
            linearize = _warn_on_graph_breaks(compiled(linearize, f"linearize_{tag}"),
                                              type(factor).__name__)
        self.residual, self.linearize = residual, linearize

    def basis(self, n: int, device) -> List[torch.Tensor]:
        """Forward mode: per slot ``[J, n, T]``, the tangent of every Jacobian column."""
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


def _warn_on_graph_breaks(fn, owner: str):
    """``fn`` (compiled), warning once if its first compilation had graph breaks: the factor
    then runs partly uncompiled (many small kernels, often 2x slower), silently otherwise."""
    state = {"checked": False}

    def wrapper(*args):
        if state["checked"]:
            return fn(*args)
        state["checked"] = True
        from torch._dynamo.utils import counters
        before = dict(counters["graph_break"])
        out = fn(*args)
        new = [reason for reason, n in counters["graph_break"].items()
               if n > before.get(reason, 0)]
        if new:
            first = " ".join(str(new[0]).split())[:300]
            warnings.warn(f"pycunls.torch: {owner}.residual does not compile into one graph "
                          f"(torch.compile graph break: {first}). It runs, but slower. Fix: "
                          "keep residual() to tensor and group-value operations (no .item(), no "
                          "Python branches on values), or pass compile=False to the Solver.",
                          stacklevel=2)
        return out

    return wrapper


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

        self.n = n
        self.res = wp.to_torch(view(res_ptr, wp.float32, (n, spec.residual_size)))
        self.jac = (wp.to_torch(view(jac_ptr, wp.float32, (n, spec.residual_size,
                                                          spec.num_columns)))
                    if jac_ptr else None)
        self.pointers = view(sp_ptr, wp.uint64, (n, len(spec.slots)))
        self.ids = (wp.to_torch(view(ids_ptr, wp.int32, (n,))).long() if ids_ptr
                    else torch.arange(n, device=device) % batch.num_active_factors)
        # PyTorch evaluates m >= n factors (a bucket size, so batches of many structures reuse a
        # few compiled shapes); rows n..m-1 repeat real factors and are dropped.
        self.m = bucket(n)
        self.rows = [torch.empty((self.m,) + k.eval_shape, dtype=torch.float32, device=device)
                     for k in spec.slots]
        if self.m > n:
            self.ids = self.ids[torch.arange(self.m, device=device) % n]

    def run(self, batch: "TorchFactorBatch") -> None:
        """Evaluates on the current stream into cuNLS's buffers."""
        stream = torch.cuda.current_stream().cuda_stream
        wstream = borrow_stream(stream)
        n, m = self.n, self.m
        for k, out in enumerate(self.rows):
            flat = out[:n].view(n, -1)
            wp.launch(_gather_kernel, dim=flat.shape, inputs=[self.pointers, k],
                      outputs=[wp.from_torch(flat)], stream=wstream)
            if m > n:
                out[n:] = out[:m - n]
        data = [d.index_select(0, self.ids) for d in batch.data]
        lin = batch.linearizer
        if self.jac is None:
            self.res.copy_(lin.residual(self.rows, data)[:n])
            return
        r, J = lin.linearize(self.rows, data, [] if lin.reverse else lin.basis(m, batch.device))
        self.res.copy_(r[:n])
        self.jac.copy_(J[:n])


class TorchFactorBatch(_core.CustomFactorBatch):
    """cuNLS's view of a :class:`Factor` connected as ``spec``, over the data buffers ``data``."""

    def __init__(self, factor: Factor, spec: FactorSpec, data: List[torch.Tensor], capacity: int,
                 linearizer: Linearizer):
        super().__init__(spec.residual_size, [s.tangent for s in spec.slots], capacity)
        self.factor, self.spec, self.data = factor, spec, data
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
                self._record(key, site)
        return True

    def _record(self, key, site: _CallSite) -> None:
        """Records the site's work as a CUDA graph (after one warm-up run: lazy initialization
        and compilation stay out of the graph), runs it, and hands it to C++: later evaluations
        at this site launch it without calling Python."""
        site.run(self)
        graph = torch.cuda.CUDAGraph()
        # Captured on a stream of PyTorch's, launched on the solver's: PyTorch 2.12 and 2.13
        # cannot begin a capture on a blocking stream, which the solver's is.
        with torch.cuda.graph(graph, stream=torch.cuda.Stream(self.device)):
            site.run(self)
        self._graphs[key] = graph
        self.register_graph(key[0], key[1], key[2], key[3], key[4], graph.raw_cuda_graph_exec())

    def reset(self) -> None:
        """Forgets the call sites and graphs (new buffers or sizes)."""
        self.clear_graphs()
        self._sites.clear()
        self._graphs.clear()
