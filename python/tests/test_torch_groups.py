# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pycunls.torch value types: the groups' operations, builders and readers, batching, and their
behaviour under torch.func and torch.compile."""

import math

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("needs a CUDA device", allow_module_level=True)

import pycunls.torch as pt  # noqa: E402

# A factor that does not compile into one graph runs silently slower: fail instead.
pytestmark = pytest.mark.filterwarnings("error:.*does not compile into one graph")

GROUPS = [pt.SO2, pt.SE2, pt.Sim2, pt.SO3, pt.SE3, pt.Sim3]
F64 = torch.float64


@pytest.fixture(autouse=True)
def _seeded():
    torch.manual_seed(0)


def random(G, n, scale=0.7, dtype=F64, device="cuda"):
    return G.exp(scale * torch.randn(n, G.tangent_size, dtype=dtype, device=device))


@pytest.mark.parametrize("G", GROUPS)
@pytest.mark.parametrize("scale", [1e-4, 0.1, 1.0])
def test_exp_log_round_trip(G, scale):
    xi = scale * (2 * torch.rand(64, G.tangent_size, device="cuda") - 1)   # angles inside (-π, π)
    torch.testing.assert_close(G.exp(xi).log(), xi, atol=2e-6 + 2e-5 * scale, rtol=1e-4)


@pytest.mark.parametrize("G", GROUPS)
def test_group_laws(G):
    X, Y, Z = (random(G, 16) for _ in range(3))
    eye = torch.eye(G._k, dtype=F64, device="cuda").expand(16, G._k, G._k)
    torch.testing.assert_close((X * X.inv()).matrix(), eye)
    torch.testing.assert_close(((X * Y) * Z).matrix(), (X * (Y * Z)).matrix())
    torch.testing.assert_close(X.between(Y).matrix(), (X.inv() * Y).matrix())
    d = 0.1 * torch.randn(16, G.tangent_size, dtype=F64, device="cuda")
    torch.testing.assert_close(X.plus(d).minus(X), d)
    torch.testing.assert_close(Y.plus(X.minus(Y)).matrix(), X.matrix())


@pytest.mark.parametrize("G", GROUPS)
def test_adjoint(G):
    """Ad(X) ξ = Log(X Exp(ξ) X⁻¹) to first order."""
    X = random(G, 8)
    e = 1e-6 * torch.randn(8, G.tangent_size, dtype=F64, device="cuda")
    lhs = (X * G.exp(e) * X.inv()).log()
    torch.testing.assert_close(lhs / 1e-6, (X.adjoint() @ e[..., None])[..., 0] / 1e-6,
                               atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("G", GROUPS)
def test_first_order_plus_has_the_derivative_of_exp(G):
    """The solver's Jacobians use X (I + hat δ): its derivative at δ = 0 equals that of
    X Exp(δ)."""
    X = random(G, 4)
    zero = torch.zeros(4, G.tangent_size, dtype=F64, device="cuda")
    a = torch.func.jacfwd(lambda d: G._plus_first_order(X.matrix(), d))(zero)
    b = torch.func.jacfwd(lambda d: X.plus(d).matrix())(zero)
    torch.testing.assert_close(a, b)


def test_builders_and_readers():
    R = pt.SO3.from_rotvec(torch.tensor([0.1, 0.2, 0.3], device="cuda"))
    t = torch.tensor([1.0, 2.0, 3.0], device="cuda")
    X = pt.SE3.from_rt(R, t)
    torch.testing.assert_close(X.rotation.matrix(), R.matrix())
    torch.testing.assert_close(X.translation, t)
    torch.testing.assert_close(pt.SE3.from_rt(R.matrix(), t).matrix(), X.matrix())
    p = torch.tensor([0.5, -1.0, 2.0], device="cuda")
    torch.testing.assert_close(X.act(p), R.matrix() @ p + t)
    torch.testing.assert_close(R.act(p), R.matrix() @ p)
    for product in (lambda: X * p, lambda: X @ p, lambda: X @ X):
        with pytest.raises(TypeError, match=r"Fix: .*X\.act\(p\)"):
            product()
    with pytest.raises(TypeError):
        p * X
    torch.testing.assert_close(pt.SO2.from_angle(torch.tensor(0.5)).act(torch.tensor([1.0, 0.0])),
                               torch.tensor([math.cos(0.5), math.sin(0.5)]))
    S = pt.Sim3.from_rts(R, t, torch.tensor(2.0, device="cuda"))
    torch.testing.assert_close(S.act(p), 2.0 * R.matrix() @ p + t)
    torch.testing.assert_close(S.scale, torch.tensor(2.0, device="cuda"))
    torch.testing.assert_close(S.rotation.matrix(), R.matrix())
    torch.testing.assert_close(S.matrix()[:3, :3], 2.0 * R.matrix())      # textbook [sR t; 0 1]
    P = pt.SE2.from_xytheta(torch.tensor(1.0), torch.tensor(2.0), torch.tensor(0.5))
    torch.testing.assert_close(P.translation, torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(P.rotation.angle(), torch.tensor(0.5))
    S2 = pt.Sim2.from_rts(pt.SO2.from_angle(torch.tensor(0.3)), torch.tensor([1.0, 0.0]),
                          torch.tensor(0.5))
    torch.testing.assert_close(S2.act(torch.tensor([1.0, 0.0])),
                               0.5 * torch.tensor([math.cos(0.3), math.sin(0.3)])
                               + torch.tensor([1.0, 0.0]))


@pytest.mark.parametrize("order", ["xyzw", "wxyz"])
def test_quaternions(order):
    q = torch.nn.functional.normalize(torch.randn(32, 4, dtype=F64, device="cuda"), dim=-1)
    q = torch.where(q[:, 3:] < 0, -q, q)                  # the reader's sign: w >= 0
    given = q if order == "xyzw" else torch.cat([q[:, 3:], q[:, :3]], -1)
    R = pt.SO3.from_quaternion(given, order=order)
    torch.testing.assert_close(R.quaternion(order=order), given)
    torch.testing.assert_close(pt.SO3.from_quaternion(-given, order=order).matrix(), R.matrix())
    x, y, z, w = q.unbind(-1)        # the rotation of (x, y, z, w), written out
    torch.testing.assert_close(R.matrix()[:, 0, 1], 2 * (x * y - z * w))
    torch.testing.assert_close(R.matrix()[:, 2, 1], 2 * (y * z + x * w))
    t = torch.randn(32, 3, dtype=F64, device="cuda")
    torch.testing.assert_close(pt.SE3.from_quaternion(given, t, order=order).matrix(),
                               pt.SE3.from_rt(R, t).matrix())
    with pytest.raises(ValueError, match="order"):
        pt.SO3.from_quaternion(q)


def test_quaternions_match_scipy():
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    q = torch.nn.functional.normalize(torch.randn(16, 4, dtype=F64), dim=-1)
    torch.testing.assert_close(pt.SO3.from_quaternion(q, order="xyzw").matrix(),
                               torch.as_tensor(rotation.from_quat(q.numpy()).as_matrix()))


@pytest.mark.parametrize("angle", [0.0, 1e-5, 1.0, math.pi - 1e-3, math.pi])
def test_rotation_vectors(angle):
    axis = torch.nn.functional.normalize(torch.tensor([0.3, -0.5, 0.8], dtype=F64), dim=0)
    R = pt.SO3.from_rotvec(angle * axis)
    r = R.rotvec()
    if angle == math.pi:          # ±axis are the same rotation
        r = r * torch.sign((r * axis).sum())
    torch.testing.assert_close(r, angle * axis, atol=1e-6, rtol=0)


@pytest.mark.parametrize("G", GROUPS)
def test_exp_by_parts_equals_the_whole_vector(G):
    xi = torch.randn(5, G.tangent_size, dtype=F64, device="cuda")
    parts = {name: xi[:, sl] for name, sl in G._parts().items()}
    torch.testing.assert_close(G.exp(**parts).matrix(), G.exp(xi).matrix())
    first = next(iter(parts))       # an omitted part is zero
    zero = torch.zeros_like(xi)
    zero[:, G._parts()[first]] = parts[first]
    torch.testing.assert_close(G.exp(**{first: parts[first]}).matrix(), G.exp(zero).matrix())
    with pytest.raises(TypeError, match="tangent parts"):
        G.exp(velocity=xi)


@pytest.mark.parametrize("G", GROUPS)
def test_project(G):
    X = random(G, 8)
    noisy = G.from_matrix(X.matrix() + 1e-3 * torch.randn_like(X.matrix()), project=True)
    torch.testing.assert_close(noisy.matrix(), X.matrix(), atol=1e-2, rtol=0)
    exact = G.from_matrix(X.matrix(), project=True)
    torch.testing.assert_close(exact.matrix(), X.matrix())


def test_batches_broadcast_and_index():
    X = pt.SE3.exp(torch.randn(2, 3, 6, device="cuda"))
    goal = pt.SE3.exp(torch.randn(2, 1, 6, device="cuda"))
    assert X.shape == (2, 3) and (goal.inv() * X).shape == (2, 3)
    assert X[:, -1].shape == (2,) and X[0].shape == (3,) and X[0, 1].shape == ()
    assert (X[:, 1:] * X[:, :-1].inv()).shape == (2, 2)
    assert pt.SE3.stack([X, X]).shape == (2, 2, 3) and pt.SE3.stack([X, X], -1).shape == (2, 3, 2)
    assert pt.SE3.cat([X, X], -1).shape == (2, 6) and X.reshape(6).shape == (6,)
    points = torch.randn(7, 3, device="cuda")
    assert X[0, 0].act(points).shape == (7, 3)
    M = X.matrix()
    assert pt.SE3.from_matrix(M).matrix() is M
    with pytest.raises(ValueError, match=r"\[\.\.\., 4, 4\]"):
        pt.SE3(torch.zeros(3, 3))
    with pytest.raises(TypeError, match="SE3"):
        pt.SE3.stack([X, pt.SO3.identity()])


def test_torch_func_and_compile_see_tensors():
    X = random(pt.SE3, 6, dtype=torch.float32)
    leaves, spec = torch.utils._pytree.tree_flatten(X)
    assert leaves[0] is X.matrix()
    assert torch.utils._pytree.tree_unflatten(leaves, spec).matrix() is X.matrix()
    logs = torch.func.vmap(lambda m: pt.SE3(m).log())(X.matrix())
    torch.testing.assert_close(logs, X.log())

    def loss(xi):
        return (pt.SE3.exp(xi) * X).log().square().sum()

    xi = 0.1 * torch.randn(6, 6, device="cuda")
    g = torch.func.grad(loss)(xi)
    _, jvp = torch.func.jvp(loss, (xi,), (torch.ones_like(xi),))
    torch.testing.assert_close(jvp, g.sum(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(torch.compile(loss)(xi), loss(xi), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("eps", [1e-1, 1e-2, 3e-3, 1e-3, 1e-4, 0.0])
def test_so3_log_is_accurate_near_a_half_turn_in_float32(eps):
    axis = torch.nn.functional.normalize(torch.randn(256, 3, device="cuda"), dim=-1)
    r = (math.pi - eps) * axis
    out = pt.SO3.from_rotvec(r).rotvec()
    if eps == 0.0:                                  # ±axis are the same rotation
        out = out * torch.sign((out * axis).sum(-1, keepdim=True))
    assert (out - r).abs().max().item() < 5e-6


@pytest.mark.parametrize("G", GROUPS)
def test_float64_exp_matches_the_matrix_exponential(G):
    """The small-angle series are accurate in float64 too."""
    for scale in (1e-6, 1e-3, 0.03, 0.3):
        xi = scale * torch.randn(32, G.tangent_size, dtype=F64, device="cuda")
        ref = torch.linalg.matrix_exp(G._hat(xi))
        torch.testing.assert_close(G.exp(xi).matrix(), ref, atol=1e-11, rtol=0)
