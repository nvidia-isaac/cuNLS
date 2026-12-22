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

"""Group values: :class:`SO2`, :class:`SE2`, :class:`Sim2`, :class:`SO3`, :class:`SE3`,
:class:`Sim3`.

A group value is a batch of group elements held as one tensor, the textbook homogeneous matrix of
each element (``[..., k, k]``; ``[sR t; 0 1]`` for the similarity groups). Every operation is
element-wise over the batch and broadcasts like PyTorch. Build values from well-understood
quantities (``from_rt``, ``from_quaternion``, ``from_matrix``, ...) and read them the same way
(``.rotation``, ``.translation``, ``.matrix()``); the tangent layout matters only when reading the
numbers of ``log()`` / ``minus()`` or passing a whole tangent vector to ``exp``.

The classes are also the state kinds of :meth:`pycunls.torch.Problem.add_state` and the
annotations of a :class:`~pycunls.torch.Factor`'s state arguments. They are plain Python classes
registered as pytree nodes (not tensor subclasses), so ``torch.func`` and ``torch.compile`` see
their tensor.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.utils._pytree as pytree

from .. import _pycunls_core as _core
from . import _lie
from ._lie import mm, mv

Tensor = torch.Tensor


def _broadcast_batch(*tensors_and_dims: Tuple[Tensor, int]) -> torch.Size:
    """The broadcast batch shape of tensors whose last ``dims`` dimensions are not batch."""
    shapes = [t.shape[:t.dim() - d] for t, d in tensors_and_dims]
    return torch.broadcast_shapes(*shapes)


class Group:
    """Base of the group value types (see the module docstring). Not constructed directly."""

    #: Size k of the homogeneous matrix.
    _k: int = 0
    #: Number of tangent coordinates.
    tangent_size: int = 0
    #: Name in messages and ``repr``.
    name: str = ""
    #: The C++ state batch of this manifold.
    _core_class = None
    #: Whether the matrix is homogeneous (SE, Sim: a translation column) or a rotation (SO).
    _homogeneous = True

    __slots__ = ("_m",)

    def __init__(self, matrix: Tensor):
        """Wraps ``matrix`` (``[..., k, k]``, the textbook form; no copy, no value check). Prefer
        :meth:`from_matrix`, which can also project."""
        if not isinstance(matrix, torch.Tensor):
            raise TypeError(f"{type(self).name}: expected a tensor [..., {self._k}, {self._k}] "
                            f"(got {type(matrix).__name__}). Fix: pass a tensor, or build the "
                            f"value with {type(self).name}.from_... .")
        if matrix.dim() < 2 or tuple(matrix.shape[-2:]) != (self._k, self._k):
            raise ValueError(f"{type(self).name}: the matrix must be [..., {self._k}, {self._k}] "
                             f"(got {tuple(matrix.shape)}). Fix: pass the homogeneous matrix of "
                             "each element.")
        self._m = matrix

    # -- construction -----------------------------------------------------------------------------

    @classmethod
    def from_matrix(cls, matrix: Tensor, project: bool = False):
        """From the textbook homogeneous matrix ``[..., k, k]`` (see the class docstring for each
        group's form). No copy and no value check; ``project=True`` makes a roughly valid matrix
        exact (the nearest rotation by SVD; the last row set), differentiably."""
        matrix = torch.as_tensor(matrix)
        value = cls(matrix)
        return value._projected() if project else value

    @classmethod
    def identity(cls, *batch: int, device=None, dtype: torch.dtype = torch.float32):
        """Identity elements of batch shape ``batch``."""
        eye = torch.eye(cls._k, dtype=dtype, device=device)
        return cls(eye.expand(tuple(batch) + (cls._k, cls._k)).clone())

    @classmethod
    def exp(cls, xi: Optional[Tensor] = None, **parts: Tensor):
        """``Exp(ξ)``: of a whole tangent vector ``xi [..., tangent_size]`` in the layout of the
        class's named slices, or of its parts by name (``rotation=``, ``translation=``,
        ``scale=``; omitted parts are zero), so no order is involved."""
        if xi is None:
            xi = cls._assemble(parts)
        elif parts:
            raise TypeError(f"{cls.name}.exp: pass a whole tangent vector or its parts by name, "
                            "not both.")
        xi = torch.as_tensor(xi)
        if xi.shape[-1:] != (cls.tangent_size,):
            raise ValueError(f"{cls.name}.exp: a tangent vector has {cls.tangent_size} entries "
                             f"(got shape {tuple(xi.shape)}). Fix: pass [..., {cls.tangent_size}], "
                             f"or the parts by name ({', '.join(cls._parts())}).")
        return cls(cls._exp(xi))

    @classmethod
    def stack(cls, values: Sequence["Group"], dim: int = 0):
        """``torch.stack`` of values of this group along batch dimension ``dim``."""
        return cls(torch.stack([cls._check(v, "stack")._m for v in values], cls._batch_dim(dim)))

    @classmethod
    def cat(cls, values: Sequence["Group"], dim: int = 0):
        """``torch.cat`` of values of this group along batch dimension ``dim``."""
        return cls(torch.cat([cls._check(v, "cat")._m for v in values], cls._batch_dim(dim)))

    # -- reading ----------------------------------------------------------------------------------

    def matrix(self) -> Tensor:
        """The textbook homogeneous matrices ``[..., k, k]`` (no copy, differentiable)."""
        return self._m

    @property
    def shape(self) -> torch.Size:
        """The batch shape (the matrix's shape without its last two dimensions)."""
        return self._m.shape[:-2]

    @property
    def device(self) -> torch.device:
        return self._m.device

    @property
    def dtype(self) -> torch.dtype:
        return self._m.dtype

    @property
    def requires_grad(self) -> bool:
        return self._m.requires_grad

    def __len__(self) -> int:
        if self._m.dim() == 2:
            raise TypeError(f"len() of a single {self.name} (batch shape ()).")
        return self._m.shape[0]

    def __getitem__(self, index) -> "Group":
        """Indexing over the batch dimensions (``X[:, -1]``, ``X[mask]``, ...)."""
        if not isinstance(index, tuple):
            index = (index,)
        if any(i is Ellipsis for i in index):
            raise IndexError(f"{self.name}: index the batch dimensions explicitly (no ...).")
        return type(self)(self._m[index + (slice(None), slice(None))])

    def detach(self) -> "Group":
        return type(self)(self._m.detach())

    def clone(self) -> "Group":
        return type(self)(self._m.clone())

    def to(self, *args, **kwargs) -> "Group":
        return type(self)(self._m.to(*args, **kwargs))

    def reshape(self, *batch: int) -> "Group":
        """Another batch shape for the same elements."""
        batch = tuple(batch[0]) if len(batch) == 1 and not isinstance(batch[0], int) else batch
        return type(self)(self._m.reshape(batch + (self._k, self._k)))

    def __repr__(self) -> str:
        return f"{self.name}(shape={tuple(self.shape)})"

    # -- operations -------------------------------------------------------------------------------

    def log(self) -> Tensor:
        """``Log(X)``: the tangent vectors ``[..., tangent_size]`` (layout: the named slices)."""
        return self._log(self._m)

    def inv(self) -> "Group":
        """The inverses."""
        return type(self)(self._inverse(self._m))

    def __mul__(self, other):
        """``X * Y``: composition with a value of the same group. Points are moved with
        :meth:`act` (``X.act(p)``)."""
        if isinstance(other, torch.Tensor):
            raise TypeError(f"{self.name} * tensor: * composes group values only (got a tensor "
                            f"operand, expected a {self.name}). Fix: move points with X.act(p).")
        type(self)._check(other, "*")
        return type(self)(mm(self._m, other._m))

    def __matmul__(self, other):
        """Not an operator of the groups: torch.compile traces ``*`` of a class, but not ``@``
        before PyTorch 2.14 (the factor would fail or run uncompiled)."""
        raise TypeError(f"{self.name} @ {type(other).__name__}: groups have no @ (got @, expected "
                        "* or act). Fix: compose with X * Y, move points with X.act(p).")

    def act(self, points: Tensor) -> Tensor:
        """The elements acting on points ``[..., d]``: ``R p`` for the rotation groups,
        ``R p + t`` (``sR p + t`` for the similarity groups) for the others."""
        d = self._k - 1 if self._homogeneous else self._k
        if points.shape[-1:] != (d,):
            raise ValueError(f"{self.name}.act: points must be [..., {d}] (got "
                             f"{tuple(points.shape)}).")
        if not self._homogeneous:
            return mv(self._m, points)
        return mv(self._m[..., :d, :d], points) + self._m[..., :d, d]

    def between(self, other: "Group") -> "Group":
        """``X⁻¹ Y``: ``other`` in the frame of ``self``."""
        return self.inv() * other

    def plus(self, xi: Tensor) -> "Group":
        """``X ⊞ ξ = X Exp(ξ)``: the solver's update (right perturbation)."""
        return self * type(self).exp(xi)

    def minus(self, other: "Group") -> Tensor:
        """``X ⊟ Y = Log(Y⁻¹ X)``: the tangent vector that takes ``other`` to ``self``
        (``other.plus(self.minus(other)) == self``)."""
        return (other.inv() * self).log()

    def adjoint(self) -> Tensor:
        """``Ad(X)`` ``[..., d, d]``: ``Ad(X) ξ = Log(X Exp(ξ) X⁻¹)`` to first order."""
        inv = self._inverse(self._m)
        basis = torch.eye(self.tangent_size, dtype=self.dtype, device=self.device)
        columns = [self._vee(mm(mm(self._m, self._hat(e.expand(self.shape + e.shape))), inv))
                   for e in basis]
        return torch.stack(columns, -1)

    # -- per group --------------------------------------------------------------------------------

    @classmethod
    def _exp(cls, xi: Tensor) -> Tensor:
        raise NotImplementedError

    @classmethod
    def _log(cls, m: Tensor) -> Tensor:
        raise NotImplementedError

    @classmethod
    def _inverse(cls, m: Tensor) -> Tensor:
        raise NotImplementedError

    @classmethod
    def _hat(cls, xi: Tensor) -> Tensor:
        """The Lie algebra element of ``xi`` in the textbook form (``d/dε Exp(εξ)`` at 0)."""
        raise NotImplementedError

    @classmethod
    def _vee(cls, a: Tensor) -> Tensor:
        """The inverse of :meth:`_hat`."""
        raise NotImplementedError

    @classmethod
    def _parts(cls) -> dict:
        """Tangent slices by part name."""
        return {}

    def _projected(self) -> "Group":
        raise NotImplementedError

    # -- the solver's view of the manifold (internal) ---------------------------------------------

    @classmethod
    def _storage_from_matrix(cls, m: Tensor) -> Tensor:
        """The C++ state batch's storage of textbook matrices (the same for SO and SE)."""
        return m

    @classmethod
    def _matrix_from_storage(cls, s: Tensor) -> Tensor:
        """Textbook matrices of C++ storage (the same for SO and SE)."""
        return s

    @classmethod
    def _plus_first_order(cls, m: Tensor, d: Tensor) -> Tensor:
        """``m ⊞ d`` to first order in ``d``: ``m (I + hat(d))``, exact derivative at ``d = 0``
        (the solver's Jacobians)."""
        return m + mm(m, cls._hat(d))

    @classmethod
    def _renormalized(cls, m: Tensor) -> Tensor:
        """``m`` with its rotation re-orthonormalized by one Newton step of the polar
        decomposition, R (3I - RᵀR) / 2 (for a nearly orthonormal R; no SVD, no host
        synchronization), and an exact last row."""
        d = cls._k if not cls._homogeneous else cls._k - 1
        block = m[..., :d, :d]
        scale = None
        if issubclass(cls, _Similarity):
            scale = block[..., :, 0].norm(dim=-1)[..., None, None]
            block = block / scale
        eye = torch.eye(d, dtype=m.dtype, device=m.device)
        block = 0.5 * mm(block, 3 * eye - mm(block.transpose(-1, -2), block))
        if scale is not None:
            block = block * scale
        if not cls._homogeneous:
            return block
        return _homogeneous(block, m[..., :d, d])

    @classmethod
    def _hat_basis(cls, dtype, device) -> Tensor:
        """``[tangent_size, k * k]``: hat of every tangent basis vector, flattened (cached per
        dtype and device, built outside any compiled region on first use)."""
        key = (dtype, device)
        cache = cls.__dict__.get("_hat_cache")
        if cache is None:
            cache = {}
            setattr(cls, "_hat_cache", cache)
        basis = cache.get(key)
        if basis is None:
            eye = torch.eye(cls.tangent_size, dtype=dtype, device=device)
            basis = cache[key] = cls._hat(eye).reshape(cls.tangent_size, cls._k * cls._k)
        return basis

    @classmethod
    def _to_tangent(cls, m: Tensor, g: Tensor) -> Tensor:
        """Ambient cotangent ``g`` at ``m`` -> tangent cotangent ``Pᵀ g``, ``P δ = m hat(δ)``:
        ``⟨mᵀ g, hat(e_i)⟩`` for every basis vector."""
        mg = mm(m.transpose(-1, -2), g).reshape(g.shape[:-2] + (cls._k * cls._k,))
        return mg @ cls._hat_basis(m.dtype, m.device).T

    @classmethod
    def _to_ambient(cls, m: Tensor, g: Tensor) -> Tensor:
        """Tangent gradient -> the minimal-norm ambient gradient ``P (PᵀP)⁻¹ g``."""
        h = cls._hat_basis(m.dtype, m.device).reshape(cls.tangent_size, cls._k, cls._k)
        columns = mm(m[..., None, :, :], h)                       # P e_i = m hat(e_i)
        flat = columns.reshape(columns.shape[:-2] + (cls._k * cls._k,))
        gram = flat @ flat.transpose(-1, -2)                       # PᵀP
        coeffs = torch.linalg.solve_ex(gram, g)[0]   # no error check: no host read (capture)
        return (coeffs[..., :, None, None] * columns).sum(-3)

    @classmethod
    def _assemble(cls, parts: dict) -> Tensor:
        names = cls._parts()
        unknown = [n for n in parts if n not in names]
        if unknown or not parts:
            raise TypeError(f"{cls.name}.exp: the tangent parts are {list(names)} (got "
                            f"{list(parts)}). Fix: pass e.g. {next(iter(names))}=... .")
        tensors = {n: torch.as_tensor(v) for n, v in parts.items()}
        for n, t in tensors.items():
            size = names[n].stop - names[n].start
            if t.shape[-1:] != (size,):
                raise ValueError(f"{cls.name}.exp: {n} must be [..., {size}] (got "
                                 f"{tuple(t.shape)}).")
        like = next(iter(tensors.values()))
        batch = _broadcast_batch(*[(t, 1) for t in tensors.values()])
        pieces = []
        for n, sl in names.items():
            size = sl.stop - sl.start
            t = tensors.get(n)
            pieces.append(t.expand(batch + (size,)) if t is not None
                          else like.new_zeros(batch + (size,)))
        return torch.cat(pieces, -1)

    @classmethod
    def _check(cls, value, what: str) -> "Group":
        if type(value) is not cls:
            raise TypeError(f"{cls.name} {what}: expected a {cls.name} (got "
                            f"{type(value).__name__}).")
        return value

    @staticmethod
    def _batch_dim(dim: int) -> int:
        """The matrix tensor's index of batch dimension ``dim`` (negative: before the matrix)."""
        return dim if dim >= 0 else dim - 2


def _ordered_parts(*names_and_sizes: Tuple[str, int]) -> dict:
    out, at = {}, 0
    for n, size in names_and_sizes:
        out[n] = slice(at, at + size)
        at += size
    return out


def _skew_part(a: Tensor) -> Tensor:
    """vee of the skew-symmetric part of a 3 x 3 block."""
    return 0.5 * torch.stack([a[..., 2, 1] - a[..., 1, 2], a[..., 0, 2] - a[..., 2, 0],
                              a[..., 1, 0] - a[..., 0, 1]], -1)


def _nearest_rotation(a: Tensor) -> Tensor:
    """The rotation nearest to ``a`` (SVD, det fixed to +1)."""
    u, _, vt = torch.linalg.svd(a)
    d = torch.det(mm(u, vt))
    fix = torch.ones_like(u[..., 0, :])
    fix[..., -1] = d
    return mm(u * fix[..., None, :], vt)


def _quaternion_matrix(q: Tensor) -> Tensor:
    """Rotations of quaternions (x, y, z, w), normalized first."""
    x, y, z, w = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                       -1).reshape(q.shape[:-1] + (3, 3))


def _matrix_quaternion(r: Tensor) -> Tensor:
    """Quaternions (x, y, z, w), w >= 0, of rotations (the largest-diagonal branch of each)."""
    m00, m11, m22 = r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]
    candidates = torch.stack([
        torch.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0],
                     r[..., 1, 0] - r[..., 0, 1], 1 + m00 + m11 + m22], -1),
        torch.stack([1 + m00 - m11 - m22, r[..., 0, 1] + r[..., 1, 0],
                     r[..., 0, 2] + r[..., 2, 0], r[..., 2, 1] - r[..., 1, 2]], -1),
        torch.stack([r[..., 0, 1] + r[..., 1, 0], 1 - m00 + m11 - m22,
                     r[..., 1, 2] + r[..., 2, 1], r[..., 0, 2] - r[..., 2, 0]], -1),
        torch.stack([r[..., 0, 2] + r[..., 2, 0], r[..., 1, 2] + r[..., 2, 1],
                     1 - m00 - m11 + m22, r[..., 1, 0] - r[..., 0, 1]], -1)], -2)
    best = torch.stack([m00 + m11 + m22, m00, m11, m22], -1).argmax(-1)
    q = torch.gather(candidates, -2, best[..., None, None].expand(best.shape + (1, 4)))[..., 0, :]
    q = torch.nn.functional.normalize(q, dim=-1)
    return q * torch.where(q[..., 3:] < 0, -1.0, 1.0)


def _check_order(owner: str, order: Optional[str]) -> str:
    if order not in ("xyzw", "wxyz"):
        raise ValueError(f"{owner}: quaternion order must be given (got order={order!r}, "
                         "expected 'xyzw' or 'wxyz'). Fix: pass order=\"xyzw\" (scipy, cuNLS "
                         "articulations) or order=\"wxyz\" (PyTorch3D and others).")
    return order


def _as_xyzw(q: Tensor, order: str) -> Tensor:
    return q if order == "xyzw" else torch.cat([q[..., 1:], q[..., :1]], -1)


def _from_xyzw(q: Tensor, order: str) -> Tensor:
    return q if order == "xyzw" else torch.cat([q[..., 3:], q[..., :3]], -1)


def _rotation_matrix(owner: str, r, d: int) -> Tensor:
    """A rotation tensor ``[..., d, d]`` from a tensor or an SO(d) value."""
    if isinstance(r, Group):
        if r._k != d:
            raise TypeError(f"{owner}: the rotation must be an SO{d} (got {r.name}).")
        return r._m
    r = torch.as_tensor(r)
    if r.shape[-2:] != (d, d):
        raise ValueError(f"{owner}: the rotation must be [..., {d}, {d}] or an SO{d} (got "
                         f"{tuple(r.shape)}).")
    return r


def _homogeneous(block: Tensor, t: Tensor) -> Tensor:
    """[block t; 0 1] from block [..., d, d] and t [..., d] (broadcast)."""
    d = block.shape[-1]
    batch = _broadcast_batch((block, 2), (t, 1))
    block, t = block.expand(batch + (d, d)), t.expand(batch + (d,))
    top = torch.cat([block, t[..., None]], -1)
    bottom = torch.zeros(batch + (1, d + 1), dtype=top.dtype, device=top.device)
    bottom[..., 0, d] = 1
    return torch.cat([top, bottom], -2)


# ------------------------------------------------------------------------------------------------
# Rotations
# ------------------------------------------------------------------------------------------------

class SO2(Group):
    """Planar rotations, ``[..., 2, 2]``; tangent ``[θ]`` (``SO2.ROTATION``)."""
    _k, tangent_size, name = 2, 1, "SO2"
    _core_class = _core.SO2StateBatch
    _homogeneous = False
    ROTATION = slice(0, 1)
    __slots__ = ()

    @classmethod
    def from_angle(cls, theta: Tensor) -> "SO2":
        """From angles ``theta [...]`` (radians)."""
        return cls(_lie.so2_exp(torch.as_tensor(theta)[..., None]))

    def angle(self) -> Tensor:
        """The angles ``[...]`` in ``[-π, π]``."""
        return _lie.so2_log(self._m)[..., 0]

    @classmethod
    def _exp(cls, xi):
        return _lie.so2_exp(xi)

    @classmethod
    def _log(cls, m):
        return _lie.so2_log(m)

    @classmethod
    def _inverse(cls, m):
        return m.transpose(-1, -2)

    @classmethod
    def _hat(cls, xi):
        return _lie.so2_hat(xi)

    @classmethod
    def _vee(cls, a):
        return 0.5 * (a[..., 1, 0] - a[..., 0, 1])[..., None]

    @classmethod
    def _parts(cls):
        return _ordered_parts(("rotation", 1))

    def _projected(self):
        return SO2(_nearest_rotation(self._m))


class SO3(Group):
    """Rotations, ``[..., 3, 3]``; tangent ``[ω]``, the rotation vector (``SO3.ROTATION``)."""
    _k, tangent_size, name = 3, 3, "SO3"
    _core_class = _core.SO3StateBatch
    _homogeneous = False
    ROTATION = slice(0, 3)
    __slots__ = ()

    @classmethod
    def from_quaternion(cls, q: Tensor, *, order: Optional[str] = None) -> "SO3":
        """From quaternions ``q [..., 4]`` (normalized here) in the given ``order``
        (``"xyzw"`` or ``"wxyz"``; required)."""
        order = _check_order("SO3.from_quaternion", order)
        return cls(_quaternion_matrix(_as_xyzw(torch.as_tensor(q), order)))

    @classmethod
    def from_rotvec(cls, r: Tensor) -> "SO3":
        """From rotation vectors ``r [..., 3]`` (axis times angle, radians)."""
        return cls(_lie.so3_exp(torch.as_tensor(r)))

    def quaternion(self, *, order: Optional[str] = None) -> Tensor:
        """Unit quaternions ``[..., 4]`` with a non-negative real part, in ``order``."""
        return _from_xyzw(_matrix_quaternion(self._m),
                          _check_order("SO3.quaternion", order))

    def rotvec(self) -> Tensor:
        """Rotation vectors ``[..., 3]`` (angle in ``[0, π]``)."""
        return _lie.so3_log(self._m)

    @classmethod
    def _exp(cls, xi):
        return _lie.so3_exp(xi)

    @classmethod
    def _log(cls, m):
        return _lie.so3_log(m)

    @classmethod
    def _inverse(cls, m):
        return m.transpose(-1, -2)

    @classmethod
    def _hat(cls, xi):
        return _lie.so3_hat(xi)

    @classmethod
    def _vee(cls, a):
        return _skew_part(a)

    @classmethod
    def _parts(cls):
        return _ordered_parts(("rotation", 3))

    def _projected(self):
        return SO3(_nearest_rotation(self._m))


# ------------------------------------------------------------------------------------------------
# Rigid transforms
# ------------------------------------------------------------------------------------------------

class SE2(Group):
    """Planar rigid transforms, ``[..., 3, 3]`` ``[R t; 0 1]``; tangent ``[v_x, v_y, θ]``
    (``SE2.TRANSLATION``, ``SE2.ROTATION``)."""
    _k, tangent_size, name = 3, 3, "SE2"
    _core_class = _core.SE2StateBatch
    TRANSLATION, ROTATION = slice(0, 2), slice(2, 3)
    __slots__ = ()

    @classmethod
    def from_xytheta(cls, x: Tensor, y: Tensor, theta: Tensor) -> "SE2":
        """From positions ``x, y`` and headings ``theta`` (radians), broadcast together."""
        x, y, theta = torch.broadcast_tensors(*(torch.as_tensor(v) for v in (x, y, theta)))
        return cls(_homogeneous(_lie.so2_exp(theta[..., None]), torch.stack([x, y], -1)))

    @classmethod
    def from_rt(cls, rotation, translation: Tensor) -> "SE2":
        """From rotations (``[..., 2, 2]`` or an :class:`SO2`) and translations ``[..., 2]``."""
        r = _rotation_matrix("SE2.from_rt", rotation, 2)
        return cls(_homogeneous(r, torch.as_tensor(translation)))

    @property
    def rotation(self) -> SO2:
        return SO2(self._m[..., :2, :2])

    @property
    def translation(self) -> Tensor:
        return self._m[..., :2, 2]

    @classmethod
    def _exp(cls, xi):
        return _lie.se2_exp(xi)

    @classmethod
    def _log(cls, m):
        return _lie.se2_log(m)

    @classmethod
    def _inverse(cls, m):
        return _lie.se2_inverse(m)

    @classmethod
    def _hat(cls, xi):
        return _lie.se2_hat(xi)

    @classmethod
    def _vee(cls, a):
        return torch.stack([a[..., 0, 2], a[..., 1, 2], 0.5 * (a[..., 1, 0] - a[..., 0, 1])], -1)

    @classmethod
    def _parts(cls):
        return _ordered_parts(("translation", 2), ("rotation", 1))

    def _projected(self):
        return SE2(_homogeneous(_nearest_rotation(self._m[..., :2, :2]), self._m[..., :2, 2]))


class SE3(Group):
    """Rigid transforms, ``[..., 4, 4]`` ``[R t; 0 1]``; tangent ``[ω, v]``
    (``SE3.ROTATION``, ``SE3.TRANSLATION``)."""
    _k, tangent_size, name = 4, 6, "SE3"
    _core_class = _core.SE3StateBatch
    ROTATION, TRANSLATION = slice(0, 3), slice(3, 6)
    __slots__ = ()

    @classmethod
    def from_rt(cls, rotation, translation: Tensor) -> "SE3":
        """From rotations (``[..., 3, 3]`` or an :class:`SO3`) and translations ``[..., 3]``."""
        r = _rotation_matrix("SE3.from_rt", rotation, 3)
        return cls(_homogeneous(r, torch.as_tensor(translation)))

    @classmethod
    def from_quaternion(cls, q: Tensor, t: Tensor, *, order: Optional[str] = None) -> "SE3":
        """From quaternions ``q [..., 4]`` in ``order`` (required) and translations
        ``t [..., 3]``."""
        order = _check_order("SE3.from_quaternion", order)
        r = _quaternion_matrix(_as_xyzw(torch.as_tensor(q), order))
        return cls(_homogeneous(r, torch.as_tensor(t)))

    @property
    def rotation(self) -> SO3:
        return SO3(self._m[..., :3, :3])

    @property
    def translation(self) -> Tensor:
        return self._m[..., :3, 3]

    @classmethod
    def _exp(cls, xi):
        return _lie.se3_exp(xi)

    @classmethod
    def _log(cls, m):
        return _lie.se3_log(m)

    @classmethod
    def _inverse(cls, m):
        return _lie.se3_inverse(m)

    @classmethod
    def _hat(cls, xi):
        return _lie.se3_hat(xi)

    @classmethod
    def _vee(cls, a):
        return torch.cat([_skew_part(a[..., :3, :3]), a[..., :3, 3]], -1)

    @classmethod
    def _parts(cls):
        return _ordered_parts(("rotation", 3), ("translation", 3))

    def _projected(self):
        return SE3(_homogeneous(_nearest_rotation(self._m[..., :3, :3]), self._m[..., :3, 3]))


# ------------------------------------------------------------------------------------------------
# Similarities: textbook [sR t; 0 1] here, [R t/s; 0 1/s] (the same element) in C++ storage.
# The tangent coordinates are the same in both forms (the generators differ by λI).
# ------------------------------------------------------------------------------------------------

class _Similarity(Group):
    __slots__ = ()
    # The formulas on the C++ storage form (set per group).
    _storage_exp = _storage_log = _storage_hat = None

    @classmethod
    def from_rts(cls, rotation, translation: Tensor, scale: Tensor):
        """From rotations (a tensor or an SO value), translations and scales ``s > 0``:
        ``[sR t; 0 1]``, acting as ``p -> s R p + t``."""
        d = cls._k - 1
        r = _rotation_matrix(f"{cls.name}.from_rts", rotation, d)
        s = torch.as_tensor(scale)
        return cls(_homogeneous(s[..., None, None] * r, torch.as_tensor(translation)))

    @property
    def scale(self) -> Tensor:
        """The scales ``s [...]`` (> 0)."""
        return self._m[..., :, 0][..., :self._k - 1].norm(dim=-1)

    @property
    def translation(self) -> Tensor:
        return self._m[..., :self._k - 1, self._k - 1]

    def _rotation(self) -> Tensor:
        d = self._k - 1
        return self._m[..., :d, :d] / self.scale[..., None, None]

    @classmethod
    def _storage_from_matrix(cls, m):
        s = m[..., :, 0][..., :cls._k - 1].norm(dim=-1)
        return m / s[..., None, None]

    @classmethod
    def _matrix_from_storage(cls, s):
        return s / s[..., cls._k - 1, cls._k - 1][..., None, None]

    @classmethod
    def _exp(cls, xi):
        return cls._matrix_from_storage(cls._storage_exp(xi))

    @classmethod
    def _log(cls, m):
        return cls._storage_log(cls._storage_from_matrix(m))

    @classmethod
    def _inverse(cls, m):
        # [sR t; 0 1]⁻¹ = [Rᵀ/s, -Rᵀ t / s; 0 1] = [(sR)ᵀ/s², -(sR)ᵀ t/s²; 0 1].
        d = cls._k - 1
        a = m[..., :d, :d].transpose(-1, -2)
        s2 = (m[..., :, 0][..., :d] ** 2).sum(-1)[..., None, None]
        a = a / s2
        return _homogeneous(a, -mv(a, m[..., :d, d]))

    @classmethod
    def _hat(cls, xi):
        eye = torch.eye(cls._k, dtype=xi.dtype, device=xi.device)
        return cls._storage_hat(xi) + xi[..., -1:, None] * eye


class Sim2(_Similarity):
    """Planar similarities, ``[..., 3, 3]`` ``[sR t; 0 1]``; tangent ``[u_x, u_y, θ, λ]``
    with ``λ = log s`` (``Sim2.TRANSLATION``, ``Sim2.ROTATION``, ``Sim2.SCALE``)."""
    _k, tangent_size, name = 3, 4, "Sim2"
    _core_class = _core.Similarity2StateBatch
    _storage_exp, _storage_log = staticmethod(_lie.sim2_exp), staticmethod(_lie.sim2_log)
    _storage_hat = staticmethod(_lie.sim2_hat)
    TRANSLATION, ROTATION, SCALE = slice(0, 2), slice(2, 3), slice(3, 4)
    __slots__ = ()

    @property
    def rotation(self) -> SO2:
        return SO2(self._rotation())

    @classmethod
    def _vee(cls, a):
        return torch.stack([a[..., 0, 2], a[..., 1, 2], 0.5 * (a[..., 1, 0] - a[..., 0, 1]),
                            0.5 * (a[..., 0, 0] + a[..., 1, 1])], -1)

    @classmethod
    def _parts(cls):
        return _ordered_parts(("translation", 2), ("rotation", 1), ("scale", 1))

    def _projected(self):
        s = self.scale
        r = _nearest_rotation(self._m[..., :2, :2] / s[..., None, None])
        return Sim2(_homogeneous(s[..., None, None] * r, self.translation))


class Sim3(_Similarity):
    """Similarities, ``[..., 4, 4]`` ``[sR t; 0 1]``; tangent ``[ω, u, λ]`` with ``λ = log s``
    (``Sim3.ROTATION``, ``Sim3.TRANSLATION``, ``Sim3.SCALE``). ``log()`` is not valid near a
    half-turn (as in C++)."""
    _k, tangent_size, name = 4, 7, "Sim3"
    _core_class = _core.Similarity3StateBatch
    _storage_exp, _storage_log = staticmethod(_lie.sim3_exp), staticmethod(_lie.sim3_log)
    _storage_hat = staticmethod(_lie.sim3_hat)
    ROTATION, TRANSLATION, SCALE = slice(0, 3), slice(3, 6), slice(6, 7)
    __slots__ = ()

    @property
    def rotation(self) -> SO3:
        return SO3(self._rotation())

    @classmethod
    def _vee(cls, a):
        lam = (a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2]) / 3
        return torch.cat([_skew_part(a[..., :3, :3]), a[..., :3, 3], lam[..., None]], -1)

    @classmethod
    def _parts(cls):
        return _ordered_parts(("rotation", 3), ("translation", 3), ("scale", 1))

    def _projected(self):
        s = self.scale
        r = _nearest_rotation(self._m[..., :3, :3] / s[..., None, None])
        return Sim3(_homogeneous(s[..., None, None] * r, self.translation))


GROUPS: Tuple[type, ...] = (SO2, SE2, Sim2, SO3, SE3, Sim3)

for _cls in GROUPS:
    pytree.register_pytree_node(
        _cls, lambda v: ([v._m], None), (lambda cls: lambda leaves, _: cls(leaves[0]))(_cls),
        serialized_type_name=f"pycunls.torch.{_cls.name}")


def is_group(kind) -> bool:
    """Whether ``kind`` is one of the group classes."""
    return isinstance(kind, type) and issubclass(kind, Group) and kind in GROUPS


GroupValue = Union[SO2, SE2, Sim2, SO3, SE3, Sim3]
