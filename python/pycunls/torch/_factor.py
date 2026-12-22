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

"""Factors written in PyTorch: :class:`Factor` and the :class:`Data` annotation."""

from __future__ import annotations

import dataclasses
import inspect
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ._groups import Group, is_group
from ._kinds import Articulation, Kind, kind_of

Tensor = torch.Tensor


class Data:
    """Annotates a :class:`Factor`'s data argument with what one factor's entry is, so values
    broadcast like tensors in ``Problem.add_factor`` (a number fills it)::

        def residual(self, x: pt.Vector(3), target: pt.Data(3), scale: pt.Data(),
                     pose: pt.Data(pt.SE3), link: pt.Data(dtype=torch.int32)):

    ``pt.Data(*shape)``: a tensor entry of that shape (``pt.Data()``: a scalar).
    ``pt.Data(pt.SE3)`` (any group): a group element; ``add_factor`` takes a group value or its
    textbook matrices, and the residual receives a group value.
    ``dtype=torch.int32``: integer data (indices), never differentiated.

    Without an annotation a data value is given per factor (``[n, *entry]``, batched
    ``[B, n, *entry]``); integer tensors and arrays then stay integers (int32)."""

    def __init__(self, *shape, dtype: torch.dtype = torch.float32):
        if len(shape) == 1 and is_group(shape[0]):
            self.group: Optional[type] = shape[0]
            self.shape = (shape[0]._k, shape[0]._k)
        else:
            if any(not isinstance(d, int) for d in shape):
                raise TypeError(f"pycunls.torch.Data: the entry shape must be ints or one group "
                                f"class (got {shape}). Fix: pt.Data(3), pt.Data(), or "
                                "pt.Data(pt.SE3).")
            self.group, self.shape = None, tuple(shape)
        if dtype not in (torch.float32, torch.int32):
            raise TypeError(f"pycunls.torch.Data: dtype must be torch.float32 or torch.int32 "
                            f"(got {dtype}).")
        if dtype == torch.int32 and self.group is not None:
            raise TypeError("pycunls.torch.Data: group data is float32.")
        self.dtype = dtype

    def __repr__(self) -> str:
        if self.group is not None:
            return f"pt.Data(pt.{self.group.name})"
        dtype = "" if self.dtype == torch.float32 else ", dtype=torch.int32"
        return f"pt.Data{self.shape[:-1] + self.shape[-1:] if self.shape else '()'}{dtype}"


@dataclasses.dataclass
class _Argument:
    """One argument of ``residual``: a state (``kind``) or data (``data``, None if unannotated)."""
    name: str
    kind: Optional[Kind]
    data: Optional[Data]
    default: Any                     # inspect.Parameter.empty when none
    unevaluated: str = ""            # the annotation's text when it did not evaluate (data)


#: The arguments of every Factor class's residual (see Factor.arguments).
_ARGUMENTS: Dict[type, List["_Argument"]] = {}


def _annotations(function) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """The annotations of ``function`` by argument: (evaluated, the text of those that do not
    evaluate, e.g. a name imported for type checkers only). One failure leaves the others."""
    try:
        raw = inspect.get_annotations(function)
    except Exception:       # Python 3.14 evaluates annotations here; keep the failed ones
        import annotationlib
        raw = annotationlib.get_annotations(function, format=annotationlib.Format.FORWARDREF)
    names = getattr(inspect.unwrap(function), "__globals__", {})
    values, failed = {}, {}
    for name, annotation in raw.items():
        text = getattr(annotation, "__forward_arg__", annotation)
        if not isinstance(text, str):
            values[name] = annotation
            continue
        try:
            values[name] = eval(text, names)
        except Exception:
            failed[name] = text
    return values, failed


class Factor(torch.nn.Module):
    """A factor written in PyTorch: an ``nn.Module`` whose ``residual`` maps a batch of factors
    to their residuals. Its parameters train through the solve.

    The signature declares the factor. Arguments annotated with a state kind (a group such as
    :class:`SE3`, :class:`Vector`, :class:`Articulation`) are the states one factor connects, in
    slot order; they arrive as values of that kind (an :class:`SE3`, a tensor, an
    :class:`ArticulationValue`). The other arguments are the factor's data (``Problem.add_factor``
    keywords; annotate them with :class:`Data` to give their entry shape; a Python default makes
    them optional). Every argument comes batched over the ``n`` factors; ``residual`` returns
    ``[n, m]``::

        class PoseBetween(pt.Factor):
            def residual(self, a: pt.SE3, b: pt.SE3, delta: pt.Data(pt.SE3)):
                return (delta * a.between(b)).log()

    Jacobians come from ``torch.func`` through each state's ``x ⊞ δ``; ``jacobian`` picks the
    mode (``"auto"``: reverse mode when the residual has fewer entries than tangent columns, else
    ``"forward"``)."""

    jacobian: str = "auto"

    def residual(self, *args) -> Tensor:  # pragma: no cover - abstract
        raise NotImplementedError(f"{type(self).__name__}: implement residual().")

    # -- the signature ---------------------------------------------------------------------------

    def arguments(self) -> List[_Argument]:
        """The arguments of ``residual`` in declaration order (cached per class, in a plain dict:
        torch.compile traces this inside the solver's autodiff, where a class ``__dict__``
        lookup would break the graph)."""
        cached = _ARGUMENTS.get(type(self))
        if cached is not None:
            return cached
        params = list(inspect.signature(self.residual).parameters.values())
        hints, failed = _annotations(self.residual)   # an annotation that failed: data
        out = []
        for p in params:
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                raise TypeError(f"{type(self).__name__}.residual: name every argument (no *args "
                                "or **kwargs): the names are the states and data of the factor.")
            hint = hints.get(p.name)
            kind = ANY_ARTICULATION if hint is Articulation else kind_of(hint)
            if kind is None and isinstance(hint, type) and issubclass(hint, Group):
                raise TypeError(f"{type(self).__name__}.residual: {p.name} is annotated with "
                                f"{hint.__name__}, which is not a state kind. Fix: use one of "
                                "pt.SO2, pt.SE2, pt.Sim2, pt.SO3, pt.SE3, pt.Sim3.")
            data = hint if isinstance(hint, Data) else None
            out.append(_Argument(p.name, kind, data, p.default, failed.get(p.name, "")))
        _ARGUMENTS[type(self)] = out
        return out

    def state_kinds(self) -> List[Kind]:
        """The kinds of the states one factor connects, in slot order."""
        return [a.kind for a in self.arguments() if a.kind is not None]

    def annotation_hint(self) -> str:
        """For errors about the states or data: the annotations that did not evaluate (their
        arguments count as data), or an empty string."""
        failed = [f"{a.name}: {a.unevaluated}" for a in self.arguments() if a.unevaluated]
        return (f" The annotations {failed} did not evaluate, so these arguments count as data. "
                "Fix: if one is a state, define its names at module level." if failed else "")

    def data_names(self) -> Tuple[str, ...]:
        """The names of the factor's data (``Problem.add_factor`` keywords), in order."""
        return tuple(a.name for a in self.arguments() if a.kind is None)

    def data_annotations(self) -> Dict[str, Data]:
        """The :class:`Data` annotations by data name."""
        return {a.name: a.data for a in self.arguments() if a.kind is None and a.data is not None}

    def data_defaults(self) -> Dict[str, Any]:
        """The data that may be left out of ``add_factor``, with their default values."""
        return {a.name: a.default for a in self.arguments()
                if a.kind is None and a.default is not inspect.Parameter.empty}

    # -- evaluation --------------------------------------------------------------------------------

    def forward(self, *values) -> Tensor:
        """The residual of the states (slot order; values of their kinds, or tensors of kinds
        that need no connection, e.g. vectors and groups), then the data (in :meth:`data_names`
        order; group data as matrices). Wraps what needs wrapping, calls :meth:`residual` in
        declaration order and checks its result: what the solver and
        ``torch.func.functional_call`` call."""
        args = self.arguments()
        num_states = sum(1 for a in args if a.kind is not None)
        states, data = iter(values[:num_states]), iter(values[num_states:])
        call = []
        for a in args:
            if a.kind is not None:
                value = next(states)
                call.append(a.kind.wrap(value) if isinstance(value, torch.Tensor)
                            and a.kind is not ANY_ARTICULATION else value)
            else:
                value = next(data)
                call.append(a.data.group(value) if a.data is not None and a.data.group
                            else value)
        out = self.residual(*call)
        if not isinstance(out, torch.Tensor):
            what = type(out).__name__
            fix = (" Fix: return its log() (e.g. X.minus(target))." if isinstance(out, Group)
                   else "")
            raise TypeError(f"{type(self).__name__}.residual: returned a {what} (expected a "
                            f"[n, m] tensor).{fix}")
        return out


@dataclasses.dataclass
class FactorSpec:
    """A factor as connected: the kinds of its slots, its data and residual sizes, its AD
    mode (internal)."""
    slots: List[Kind]
    data: Tuple[str, ...]
    residual_size: int
    mode: str                       # "forward" or "reverse"

    @property
    def num_columns(self) -> int:
        """Jacobian columns: the tangent sizes of the slots."""
        return sum(s.tangent for s in self.slots)


def describe(factor: Factor, slot_kinds: Sequence[Kind], data: Sequence[Tensor]) -> FactorSpec:
    """The :class:`FactorSpec` of ``factor`` connected to states of ``slot_kinds``, with example
    data values (``data``, at least one factor each) that give the residual size."""
    owner = type(factor).__name__
    declared = factor.state_kinds()
    if len(declared) != len(slot_kinds) or not all(
            d == k or (d is ANY_ARTICULATION and isinstance(k, Articulation))
            for d, k in zip(declared, slot_kinds)):
        raise TypeError(f"{owner}: residual() reads states {declared} but is connected to "
                        f"{list(slot_kinds)}. Fix: connect one state set per annotated state "
                        "argument, in order." + factor.annotation_hint())
    device = data[0].device if data else next(
        (p.device for p in factor.parameters()), torch.device("cuda", torch.cuda.current_device()))
    with torch.no_grad():
        states = [k.wrap(k.identity(1, device) if k.eval_shape == k.shape
                         else _identity_storage(k, device)) for k in slot_kinds]
        out = factor(*states, *[d[:1] for d in data])
    if out.dim() != 2 or out.shape[0] != 1:
        raise TypeError(f"{owner}.residual must return [n, m] (got {tuple(out.shape)} for n = 1)."
                        " Fix: return one row per factor, e.g. r[:, None] for a scalar residual.")
    size = int(out.shape[1])
    columns = sum(k.tangent for k in slot_kinds)
    mode = factor.jacobian
    if mode == "auto":
        mode = "reverse" if size < columns else "forward"
    if mode not in ("forward", "reverse"):
        raise ValueError(f"{owner}.jacobian must be 'auto', 'forward' or 'reverse' (got "
                         f"{mode!r}).")
    return FactorSpec(list(slot_kinds), factor.data_names(), size, mode)


class _AnyArticulation(Kind):
    """The annotation ``pt.Articulation`` (the class): a state of any articulated robot; the
    connected state set gives the robot."""
    name = "Articulation"

    def __eq__(self, other) -> bool:
        return other is self

    def __hash__(self) -> int:
        return id(self)


ANY_ARTICULATION = _AnyArticulation()


def _identity_storage(kind: Kind, device) -> Tensor:
    """An evaluation-form identity (an articulation's storage row at q = identity)."""
    return torch.zeros((1,) + kind.eval_shape, dtype=torch.float32, device=device)
