# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pycunls.torch: PyTorch factors and the differentiable solve layer."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("needs a CUDA device", allow_module_level=True)

import pycunls  # noqa: E402
import pycunls.torch as pt  # noqa: E402


class Prior(pt.Factor):
    """x ≈ z, in PyTorch."""
    residual_size = 2
    slots = (pt.Vector(2),)

    def residual(self, x, z):
        return x - z


class Between(pt.Factor):
    """c - x ≈ d (the built-in VectorBetween convention), in PyTorch."""
    residual_size = 2
    slots = (pt.Vector(2), pt.Vector(2))

    def residual(self, c, x, d):
        return c - x - d


def linear_problem(B, torch_factors, **kw):
    """B independent (x_b free, c_b constant); x* = (z + c - d) / 2."""
    prob = pt.Problem()
    prob.add_states("x", pt.Vector(2), B)
    prob.add_states("c", pt.Vector(2), B, constant=list(range(B)))
    i = np.arange(B)
    z = torch.randn(B, 2)
    d = torch.randn(B, 2)
    if torch_factors:
        prob.add_factor(Prior(), [("x", i)], data={"z": z}, **kw)
        prob.add_factor(Between(), [("c", i), ("x", i)], data={"d": d}, **kw)
    else:
        prob.add_factor(pycunls.PriorVectorFactorBatch, [("x", i)], data={"z": z})
        prob.add_factor(pycunls.VectorBetweenFactorBatch, [("c", i), ("x", i)], data={"d": d})
    prob.set_partition(B, {"x": i, "c": i})
    return prob, z.cuda(), d.cuda()


@pytest.mark.parametrize("torch_factors", [False, True])
def test_linear_gradients_match_closed_form(torch_factors):
    B = 7
    prob, z, d = linear_problem(B, torch_factors)
    layer = pt.SolveLayer(prob, method="lm")
    c = torch.randn(B, 2, device="cuda", requires_grad=True)
    z = z.clone().requires_grad_(True)
    d = d.clone().requires_grad_(True)
    x0 = torch.zeros(B, 2, device="cuda", requires_grad=True)
    out = layer(x=x0, c=c, z=z, d=d)
    expected = 0.5 * (z + c - d)
    assert torch.allclose(out["x"], expected, atol=1e-5)
    a = torch.randn(B, 2, device="cuda")
    (out["x"] * a).sum().backward()
    assert torch.allclose(c.grad, 0.5 * a, atol=1e-5)
    assert torch.allclose(z.grad, 0.5 * a, atol=1e-5)
    assert torch.allclose(d.grad, -0.5 * a, atol=1e-5)
    assert torch.count_nonzero(x0.grad) == 0  # the initial guess has no influence
    assert str(layer.last_backward.status).endswith("Ok")


class Range(pt.Factor):
    """|p - anchor| ≈ r: a nonlinear factor with a learnable scale."""
    residual_size = 1
    slots = (pt.Vector(2), pt.Vector(2))

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def residual(self, p, anchor, r):
        return ((p - anchor).norm(dim=-1) - self.scale * r)[:, None]


def range_problem():
    anchors = torch.tensor([[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]])
    truth = torch.tensor([1.0, 1.0])
    r = (truth - anchors).norm(dim=-1)
    prob = pt.Problem()
    prob.add_states("p", pt.Vector(2), 1)
    prob.add_states("a", pt.Vector(2), 3, constant=[0, 1, 2], initial=anchors)
    fac = Range()
    prob.add_factor(fac, [("p", [0, 0, 0]), ("a", [0, 1, 2])], data={"r": r})
    return prob, fac, anchors.cuda(), r.cuda()


def test_nonlinear_gradients_match_finite_differences():
    prob, fac, anchors, r = range_problem()
    layer = pt.SolveLayer(prob, method="lm", max_num_iterations=100)
    p0 = torch.tensor([[1.3, 0.6]], device="cuda")
    w = torch.tensor([[0.7, -1.1]], device="cuda")

    def loss(r_in, a_in):
        return (layer(p=p0, a=a_in, r=r_in)["p"] * w).sum()

    rr = r.clone().requires_grad_(True)
    aa = anchors.clone().requires_grad_(True)
    loss(rr, aa).backward()
    eps = 1e-2
    for k in range(3):
        e = torch.zeros_like(r)
        e[k] = eps
        fd = (loss(r + e, anchors) - loss(r - e, anchors)).item() / (2 * eps)
        assert abs(rr.grad[k].item() - fd) < 2e-3, (k, rr.grad[k].item(), fd)
        for j in range(2):
            e = torch.zeros_like(anchors)
            e[k, j] = eps
            fd = (loss(r, anchors + e) - loss(r, anchors - e)).item() / (2 * eps)
            assert abs(aa.grad[k, j].item() - fd) < 2e-3, (k, j, aa.grad[k, j].item(), fd)
    # The factor's parameter trains through the solve.
    assert fac.scale.grad is not None and torch.isfinite(fac.scale.grad)


def test_recorded_evaluation_matches_eager():
    B = 5
    outs = []
    for record in (False, True):
        torch.manual_seed(0)
        prob, z, d = linear_problem(B, True, record=record)
        layer = pt.SolveLayer(prob, method="lm")
        c = torch.ones(B, 2, device="cuda")
        for _ in range(3):
            out = layer(x=torch.zeros(B, 2, device="cuda"), c=c, z=z, d=d)
        outs.append(out["x"])
    assert torch.equal(outs[0], outs[1])


def test_unknown_input_lists_the_valid_names():
    prob, z, d = linear_problem(2, False)
    layer = pt.SolveLayer(prob)
    with pytest.raises(TypeError, match="Valid names"):
        layer(y=z)


def _random_poses(n, scale=0.5):
    T = pt.se3_exp(scale * torch.randn(n, 6, device="cuda"))
    T[:, :3, 3] += torch.randn(n, 3, device="cuda")
    return T


@pytest.mark.parametrize("name", ["SE3PriorFactorBatch", "SE3BetweenFactorBatch",
                                  "PriorVectorFactorBatch", "VectorBetweenFactorBatch"])
def test_reference_residuals_match_the_cpp_kernels(name):
    """The PyTorch residual of a built-in (used for its data gradients) is its C++ residual."""
    torch.manual_seed(1)
    n = 16
    se3 = name.startswith("SE3")
    kind = pt.SE3 if se3 else pt.Vector(3)
    slots = 2 if "Between" in name else 1
    prob = pt.Problem()
    x = _random_poses(2 * n) if se3 else torch.randn(2 * n, 3, device="cuda")
    prob.add_states("x", kind, 2 * n, initial=x)
    z = _random_poses(n) if se3 else torch.randn(n, 3, device="cuda")
    connect = [("x", np.arange(n))] + ([("x", np.arange(n, 2 * n))] if slots == 2 else [])
    prob.add_factor(getattr(pycunls, name), connect, data={"z": z})
    cpp = pycunls.evaluate(prob.problem, keep_residuals=True).batches[0].residuals
    states = [x[:n]] + ([x[n:]] if slots == 2 else [])
    ref = pt._BUILTIN_RESIDUALS[name](*states, z).cpu().numpy()
    np.testing.assert_allclose(ref, cpp, atol=2e-5)


def test_se3_prior_target_gradient_matches_finite_differences():
    """d(solution)/d(target): a pose pulled by a prior and held by a between to an anchor.

    Nearly consistent measurements (small residuals), where the Gauss-Newton implicit gradient
    is accurate; its bias grows with the residuals at the solution (documented)."""
    torch.manual_seed(2)
    A, rel = _random_poses(1), _random_poses(1)
    B = pt.mm(A, pt.se3_inverse(rel))               # SE3Between's Delta = B⁻¹ A
    target = pt.mm(B, pt.se3_exp(0.01 * torch.randn(1, 6, device="cuda")))
    prob = pt.Problem()
    prob.add_states("T", pt.SE3, 2, constant=[0], initial=torch.cat([A, B]).cpu())
    prob.add_factor(pycunls.SE3PriorFactorBatch, [("T", [1])], data={"target": target})
    prob.add_factor(pycunls.SE3BetweenFactorBatch, [("T", [0]), ("T", [1])], data={"rel": rel})
    layer = pt.SolveLayer(prob, method="lm", max_num_iterations=200, state_tolerance=1e-12,
                          cost_tolerance=1e-12)
    T0 = prob.states["T"].buffer.clone()
    W = torch.randn(2, 4, 4, device="cuda")
    W[0] = 0

    def loss(tg):
        return (layer(T=T0, target=tg)["T"] * W).sum()

    tg = target.clone().requires_grad_(True)
    loss(tg).backward()
    # Along the manifold: dL along target Exp(ε e_c) against <grad, target hat(e_c)>.
    analytic, fd = [], []
    for c in range(6):
        e = torch.zeros(1, 6, device="cuda")
        e[0, c] = 1e-2
        fd.append((loss(pt.mm(target, pt.se3_exp(e))) - loss(pt.mm(target, pt.se3_exp(-e))))
                  .item() / 2e-2)
        analytic.append((tg.grad * pt.mm(target, pt._se3_hat(e / 1e-2))).sum().item())
    analytic, fd = np.array(analytic), np.array(fd)
    assert np.abs(analytic - fd).max() < 1e-2 * np.abs(fd).max(), (analytic, fd)


class _Spring(pt.Factor):
    """b - a ≈ d (a vector between), with a learned correction on row 0 from slot b only."""
    residual_size = 2
    slots = (pt.Vector(2), pt.Vector(2))
    rows = (0, 1)
    reads = (1,)

    def __init__(self):
        super().__init__()
        self.base = pt.Builtin(pycunls.VectorBetweenFactorBatch, data=("d",))
        self.w = torch.nn.Parameter(torch.tensor([0.3, -0.2]))

    def residual(self, b, d):
        return (b * self.w).sum(-1, keepdim=True) ** 2


class _SpringTorch(pt.Factor):
    """The same residual as _Spring, all in PyTorch."""
    residual_size = 2
    slots = (pt.Vector(2), pt.Vector(2))

    def __init__(self, w):
        super().__init__()
        self.w = w

    def residual(self, a, b, d):
        r = a - b - d
        return torch.cat([r[:, :1] + (b * self.w).sum(-1, keepdim=True) ** 2, r[:, 1:]], -1)


def _spring_problem(factor, record=False):
    prob = pt.Problem()
    prob.add_states("p", pt.Vector(2), 2, constant=[0])
    prob.add_factor(factor, [("p", [0]), ("p", [1])], data={"d": torch.tensor([[1.0, -0.5]])},
                    record=record)
    layer = pt.SolveLayer(prob, method="lm", max_num_iterations=100, state_tolerance=1e-12,
                          cost_tolerance=1e-12)
    p0 = torch.zeros(2, 2, device="cuda")
    p0[0] = torch.tensor([0.5, 1.0])
    W = torch.tensor([[0.0, 0.0], [0.8, -1.3]], device="cuda")
    return layer, lambda: (layer(p=p0)["p"] * W).sum()


@pytest.mark.parametrize("record", [False, True])
def test_hybrid_factor_gradients_match_finite_differences(record):
    """Zero residual at the solution (2 equations, 2 unknowns): the gradient is exact."""
    fac = _Spring()
    layer, loss = _spring_problem(fac, record)
    loss().backward()
    g = fac.w.grad.clone()
    eps = 1e-2
    for k in range(2):
        with torch.no_grad():
            fac.w[k] += eps
        lp = loss().item()
        with torch.no_grad():
            fac.w[k] -= 2 * eps
        lm = loss().item()
        with torch.no_grad():
            fac.w[k] += eps
        fd = (lp - lm) / (2 * eps)
        assert abs(g[k].item() - fd) < 2e-3 * max(1.0, abs(fd)), (k, g[k].item(), fd)


def test_hybrid_factor_equals_the_same_factor_in_pytorch():
    hybrid = _Spring()
    layer_h, loss_h = _spring_problem(hybrid)
    full = _SpringTorch(torch.nn.Parameter(hybrid.w.detach().clone()))
    layer_f, loss_f = _spring_problem(full)
    loss_h().backward()
    loss_f().backward()
    assert torch.allclose(hybrid.w.grad, full.w.grad, atol=1e-5)


@pytest.mark.parametrize("torch_factors", [False, True])
def test_weighted_factor_gradients_match_closed_form(torch_factors):
    """Prior weight w: x* = (w² z + c - d) / (w² + 1)."""
    B, w = 3, 2.0
    prob = pt.Problem()
    prob.add_states("x", pt.Vector(2), B)
    prob.add_states("c", pt.Vector(2), B, constant=list(range(B)))
    i = np.arange(B)
    z, d = torch.randn(B, 2), torch.randn(B, 2)
    if torch_factors:
        prob.add_factor(Prior(), [("x", i)], data={"z": z}, weight=w)
        prob.add_factor(Between(), [("c", i), ("x", i)], data={"d": d})
    else:
        prob.add_factor(pycunls.PriorVectorFactorBatch, [("x", i)], data={"z": z}, weight=w)
        prob.add_factor(pycunls.VectorBetweenFactorBatch, [("c", i), ("x", i)], data={"d": d})
    layer = pt.SolveLayer(prob, method="lm")
    z = z.cuda().requires_grad_(True)
    c = torch.randn(B, 2, device="cuda", requires_grad=True)
    out = layer(x=torch.zeros(B, 2, device="cuda"), c=c, z=z, d=d.cuda())
    w2 = w * w
    assert torch.allclose(out["x"], (w2 * z + c - d.cuda()) / (w2 + 1), atol=1e-5)
    a = torch.randn(B, 2, device="cuda")
    (out["x"] * a).sum().backward()
    assert torch.allclose(z.grad, w2 / (w2 + 1) * a, atol=1e-5)
    assert torch.allclose(c.grad, a / (w2 + 1), atol=1e-5)
