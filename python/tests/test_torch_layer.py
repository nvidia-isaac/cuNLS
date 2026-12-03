# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pycunls.torch: PyTorch factors and the differentiable, batched solve layer."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("needs a CUDA device", allow_module_level=True)

import pycunls  # noqa: E402
import pycunls.torch as pt  # noqa: E402


# ------------------------------------------------------------------------------------------------
# Linear problems: closed forms
# ------------------------------------------------------------------------------------------------

class Prior(pt.Factor):
    def residual(self, x: pt.Vector(2), z):
        return x - z


class Between(pt.Factor):
    """c - x - d: the built-in VectorBetween convention."""

    def residual(self, c: pt.Vector(2), x: pt.Vector(2), d):
        return c - x - d


def linear_problem(use_torch, weight=1.0):
    """Per instance: x free, c fixed; x* = (w² z + c - d) / (w² + 1)."""
    prob = pt.Problem()
    x = prob.state("x", pt.Vector(2), 1)
    c = prob.state("c", pt.Vector(2), 1, fixed=[0])
    prior = Prior() if use_torch else pycunls.PriorVectorFactorBatch
    between = Between() if use_torch else pycunls.VectorBetweenFactorBatch
    prob.factor(prior, x, data={"z": torch.zeros(1, 2)}, weight=weight)
    prob.factor(between, c, x, data={"d": torch.zeros(1, 2)})
    return prob


@pytest.mark.parametrize("use_torch", [False, True])
@pytest.mark.parametrize("weight", [1.0, 2.0])
def test_linear_gradients_match_closed_form(use_torch, weight):
    B = 5
    layer = pt.SolveLayer(linear_problem(use_torch, weight), batch_size=B)
    z = torch.randn(B, 1, 2, device="cuda", requires_grad=True)
    d = torch.randn(1, 2, device="cuda", requires_grad=True)          # broadcast: every instance
    c = torch.randn(B, 1, 2, device="cuda", requires_grad=True)
    x0 = torch.zeros(B, 1, 2, device="cuda", requires_grad=True)
    sol = layer(x=x0, c=c, z=z, d=d)
    w2 = weight * weight
    assert sol.x.shape == (B, 1, 2)
    assert torch.allclose(sol.x, (w2 * z + c - d) / (w2 + 1), atol=1e-5)
    a = torch.randn(B, 1, 2, device="cuda")
    (sol.x * a).sum().backward()
    assert torch.allclose(z.grad, w2 / (w2 + 1) * a, atol=1e-5)
    assert torch.allclose(c.grad, a / (w2 + 1), atol=1e-5)
    assert torch.allclose(d.grad, -(a / (w2 + 1)).sum(0), atol=1e-5)   # summed over the batch
    assert torch.count_nonzero(x0.grad) == 0          # the initial guess has no influence
    assert str(layer.backward_summary.status).endswith("Ok")


# ------------------------------------------------------------------------------------------------
# Nonlinear factors: finite differences
# ------------------------------------------------------------------------------------------------

class Range(pt.Factor):
    """|p - anchor| ≈ scale * r, with a learnable scale."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def residual(self, p: pt.Vector(2), anchor: pt.Vector(2), r):
        return ((p - anchor).norm(dim=-1) - self.scale * r)[:, None]


def test_nonlinear_gradients_match_finite_differences():
    anchors = torch.tensor([[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]])
    ranges = (torch.tensor([1.0, 1.0]) - anchors).norm(dim=-1)
    prob = pt.Problem()
    p = prob.state("p", pt.Vector(2), 1)
    a = prob.state("a", pt.Vector(2), 3, fixed=[0, 1, 2], init=anchors)
    factor = Range()
    prob.factor(factor, p, a, data={"r": ranges})
    layer = pt.SolveLayer(prob, batch_size=1, max_num_iterations=100)
    p0 = torch.tensor([[1.3, 0.6]], device="cuda")
    w = torch.tensor([[0.7, -1.1]], device="cuda")
    anchors, ranges = anchors.cuda(), ranges.cuda()

    def loss(r, anc):
        return (layer(p=p0, a=anc, r=r).p * w).sum()

    r = ranges.clone().requires_grad_(True)
    anc = anchors.clone().requires_grad_(True)
    loss(r, anc).backward()
    eps = 1e-2
    for k in range(3):
        e = torch.zeros(3, device="cuda")
        e[k] = eps
        fd = (loss(ranges + e, anchors) - loss(ranges - e, anchors)).item() / (2 * eps)
        assert abs(r.grad[k].item() - fd) < 2e-3
        for j in range(2):
            e = torch.zeros(3, 2, device="cuda")
            e[k, j] = eps
            fd = (loss(ranges, anchors + e) - loss(ranges, anchors - e)).item() / (2 * eps)
            assert abs(anc.grad[k, j].item() - fd) < 2e-3
    assert factor.scale.grad is not None and torch.isfinite(factor.scale.grad)


def _poses(n, scale=0.5):
    T = pt.se3_exp(scale * torch.randn(n, 6, device="cuda"))
    T[:, :3, 3] += torch.randn(n, 3, device="cuda")
    return T


def test_se3_target_gradient_matches_finite_differences():
    """A pose held by a between to a fixed anchor and pulled by a prior (nearly consistent)."""
    torch.manual_seed(2)
    A, rel = _poses(1), _poses(1)
    B = pt.mm(A, pt.se3_inverse(rel))                 # SE3Between's Delta = B⁻¹ A
    target = pt.mm(B, pt.se3_exp(0.01 * torch.randn(1, 6, device="cuda")))
    prob = pt.Problem()
    T = prob.state("T", pt.SE3, 2, fixed=[0], init=torch.cat([A, B]).cpu())
    prob.factor(pycunls.SE3PriorFactorBatch, T[1], data={"target": target.cpu()})
    prob.factor(pycunls.SE3BetweenFactorBatch, T[0], T[1], data={"rel": rel.cpu()})
    layer = pt.SolveLayer(prob, batch_size=1, max_num_iterations=200, state_tolerance=1e-12,
                          cost_tolerance=1e-12)
    W = torch.randn(2, 4, 4, device="cuda")
    W[0] = 0

    def loss(tg):
        return (layer(target=tg).T[0] * W).sum()

    tg = target.clone().requires_grad_(True)
    loss(tg).backward()
    analytic, fd = [], []
    for c in range(6):
        e = torch.zeros(1, 6, device="cuda")
        e[0, c] = 1e-2
        fd.append((loss(pt.mm(target, pt.se3_exp(e))) - loss(pt.mm(target, pt.se3_exp(-e))))
                  .item() / 2e-2)
        analytic.append((tg.grad * pt.mm(target, pt.se3_hat(e / 1e-2))).sum().item())
    analytic, fd = np.array(analytic), np.array(fd)
    assert np.abs(analytic - fd).max() < 1e-2 * np.abs(fd).max(), (analytic, fd)


# ------------------------------------------------------------------------------------------------
# Hybrid factors
# ------------------------------------------------------------------------------------------------

class Spring(pt.Factor):
    """VectorBetween (built-in) + (b·w)² on row 0, read from slot b only."""
    rows = slice(0, 1)

    def __init__(self):
        super().__init__()
        self.base = pt.Builtin(pycunls.VectorBetweenFactorBatch, slots=("a", "b"), data=("d",))
        self.w = torch.nn.Parameter(torch.tensor([0.3, -0.2]))

    def residual(self, b, d):
        return (b * self.w).sum(-1, keepdim=True) ** 2


class SpringTorch(pt.Factor):
    """The same residual, all in PyTorch."""

    def __init__(self, w):
        super().__init__()
        self.w = w

    def residual(self, a: pt.Vector(2), b: pt.Vector(2), d):
        r = a - b - d
        return torch.cat([r[:, :1] + (b * self.w).sum(-1, keepdim=True) ** 2, r[:, 1:]], -1)


def spring_loss(factor, record=True):
    """Zero residual at the solution (2 equations, 2 unknowns): exact gradients."""
    prob = pt.Problem()
    p = prob.state("p", pt.Vector(2), 2, fixed=[0], init=torch.tensor([[0.5, 1.0], [0., 0.]]))
    prob.factor(factor, p[0], p[1], data={"d": torch.tensor([[1.0, -0.5]])})
    layer = pt.SolveLayer(prob, batch_size=1, record=record, max_num_iterations=100,
                          state_tolerance=1e-12, cost_tolerance=1e-12)
    W = torch.tensor([[0.0, 0.0], [0.8, -1.3]], device="cuda")
    return lambda: (layer().p[0] * W).sum()


@pytest.mark.parametrize("record", [False, True])
def test_hybrid_factor_gradients_match_finite_differences(record):
    factor = Spring()
    loss = spring_loss(factor, record)
    loss().backward()
    g = factor.w.grad.clone()
    for k in range(2):
        with torch.no_grad():
            factor.w[k] += 1e-2
        lp = loss().item()
        with torch.no_grad():
            factor.w[k] -= 2e-2
        lm = loss().item()
        with torch.no_grad():
            factor.w[k] += 1e-2
        assert abs(g[k].item() - (lp - lm) / 2e-2) < 2e-3


def test_hybrid_factor_equals_the_same_factor_in_pytorch():
    hybrid = Spring()
    full = SpringTorch(torch.nn.Parameter(hybrid.w.detach().clone()))
    spring_loss(hybrid)().backward()
    spring_loss(full)().backward()
    assert torch.allclose(hybrid.w.grad, full.w.grad, atol=1e-5)


# ------------------------------------------------------------------------------------------------
# Robust losses, bounds, constraints
# ------------------------------------------------------------------------------------------------

def test_robust_loss_gradient_freezes_the_weights():
    """Cauchy prior (ρ' = 1 / (1 + s)) to z_a and a plain prior to z_b: with the weight w frozen
    at the solution, dL/dz_a = w / (w + 1) a."""
    prob = pt.Problem()
    x = prob.state("x", pt.Vector(2), 1)
    prob.factor(pycunls.PriorVectorFactorBatch, x, data={"za": torch.tensor([[2.0, -1.0]])},
                loss=pycunls.CauchyLossFunctionBatch(1.0, 1.0))
    prob.factor(Prior(), x, data={"zb": torch.tensor([[0.0, 0.5]])})
    layer = pt.SolveLayer(prob, batch_size=1, max_num_iterations=100, state_tolerance=1e-12,
                          cost_tolerance=1e-12)
    za = torch.tensor([[[2.0, -1.0]]], device="cuda", requires_grad=True)
    a = torch.tensor([0.7, -1.3], device="cuda")
    sol = layer(za=za)
    (sol.x[0, 0] * a).sum().backward()
    s = ((sol.x[0, 0] - za[0, 0]) ** 2).sum().item()
    w = 1 / (1 + s)
    assert torch.allclose(za.grad[0, 0], w / (w + 1) * a, atol=1e-4)


def test_active_bounds_have_zero_sensitivity():
    prob = pt.Problem()
    x = prob.state("x", pt.Vector(2), 1, bounds=(-1.0, 1.0))
    prob.factor(Prior(), x, data={"z": torch.tensor([[2.0, 0.5]])})
    layer = pt.SolveLayer(prob, batch_size=3)
    z = torch.tensor([[2.0, 0.5]], device="cuda", requires_grad=True)
    sol = layer(z=z)
    assert torch.allclose(sol.x[:, 0], torch.tensor([1.0, 0.5], device="cuda"), atol=1e-4)
    (sol.x[:, 0] * torch.tensor([0.7, -1.3], device="cuda")).sum().backward()
    assert torch.allclose(z.grad[0], torch.tensor([0.0, -3 * 1.3], device="cuda"), atol=1e-4)


class Plane(pt.Factor):
    def residual(self, x: pt.Vector(2), offset):
        return (x.sum(-1) - offset)[:, None]


def test_equality_constraint_matches_kkt():
    """x pulled to z under x₀ + x₁ = b: dL/dz = (I - aaᵀ/2) w, dL/db = aᵀw / 2 (a = (1, 1))."""
    prob = pt.Problem()
    x = prob.state("x", pt.Vector(2), 1)
    prob.factor(Prior(), x, data={"z": torch.tensor([[2.0, 0.5]])})
    prob.constraint(Plane(), x, data={"b": torch.tensor([1.0])})
    layer = pt.SolveLayer(prob, batch_size=1, constraint_tolerance=1e-6)
    z = torch.tensor([[2.0, 0.5]], device="cuda", requires_grad=True)
    b = torch.tensor([1.0], device="cuda", requires_grad=True)
    w = torch.tensor([0.7, -1.3], device="cuda")
    sol = layer(z=z, b=b)
    assert torch.allclose(sol.x[0, 0], torch.tensor([1.25, -0.25], device="cuda"), atol=1e-3)
    (sol.x[0, 0] * w).sum().backward()
    aw = w.sum()
    assert torch.allclose(z.grad[0], w - aw / 2, atol=2e-2)
    assert torch.allclose(b.grad, (aw / 2).reshape(1), atol=2e-2)


# ------------------------------------------------------------------------------------------------
# Built-ins' reference residuals, PyTorch integration, errors
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["SE3PriorFactorBatch", "SE3BetweenFactorBatch",
                                  "PriorVectorFactorBatch", "VectorBetweenFactorBatch"])
def test_reference_residuals_match_the_cpp_kernels(name):
    from pycunls.torch._factors import REFERENCE_RESIDUALS
    torch.manual_seed(1)
    n, se3 = 16, name.startswith("SE3")
    kind = pt.SE3 if se3 else pt.Vector(3)
    two = "Between" in name
    x = (_poses(2 * n) if se3 else torch.randn(2 * n, 3, device="cuda")).cpu()
    z = (_poses(n) if se3 else torch.randn(n, 3, device="cuda")).cpu()
    prob = pt.Problem()
    s = prob.state("s", kind, 2 * n, init=x)
    slots = [s[:n], s[n:]] if two else [s[:n]]
    prob.factor(getattr(pycunls, name), *slots, data={"z": z})
    layer = pt.SolveLayer(prob, batch_size=1)
    cpp = pycunls.evaluate(layer._batched.core, keep_residuals=True).batches[0].residuals
    states = [x[:n].cuda()] + ([x[n:].cuda()] if two else [])
    ref = REFERENCE_RESIDUALS[name](*states, z.cuda()).cpu().numpy()
    np.testing.assert_allclose(ref, cpp, atol=2e-5)


def test_recorded_evaluation_matches_direct():
    outs = []
    for record in (False, True):
        layer = pt.SolveLayer(linear_problem(True), batch_size=4, record=record)
        z = torch.arange(8.0, device="cuda").reshape(4, 1, 2)
        for _ in range(3):
            outs.append(layer(z=z, c=torch.ones(1, 2, device="cuda")).x)
    assert torch.equal(outs[2], outs[5])


def test_torch_compile_fullgraph_matches_eager():
    layer = pt.SolveLayer(linear_problem(True), batch_size=4, iterations=5)
    head = torch.nn.Linear(2, 2).cuda()

    def model(goal):
        return layer(z=head(goal)).x.square().sum()

    goal = torch.randn(4, 1, 2, device="cuda")
    eager = model(goal)
    eager.backward()
    g_eager = head.weight.grad.clone()
    head.weight.grad = None
    compiled = torch.compile(model, fullgraph=True)(goal)
    compiled.backward()
    assert torch.allclose(compiled, eager, atol=1e-6)
    assert torch.allclose(head.weight.grad, g_eager, atol=1e-6)


def test_cuda_graph_captures_a_layer_call():
    layer = pt.SolveLayer(linear_problem(True), batch_size=4, iterations=5)
    z = torch.randn(4, 1, 2, device="cuda")
    for _ in range(2):
        ref = layer(z=z).x
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer(z=z).x
    graph.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out, ref, atol=1e-6)


def test_errors_name_the_fix():
    layer = pt.SolveLayer(linear_problem(False), batch_size=2)
    with pytest.raises(TypeError, match="Valid names"):
        layer(y=torch.zeros(1))
    with pytest.raises(ValueError, match="expected"):
        layer(z=torch.zeros(3, 7, device="cuda"))
    prob = pt.Problem()
    p = prob.state("p", pt.SE3, 1)
    prob.factor(Prior(), p, data={"z": torch.zeros(1, 2)})
    with pytest.raises(TypeError, match="connected to"):
        pt.SolveLayer(prob, batch_size=1)
    prob = pt.Problem()
    x = prob.state("x", pt.Vector(2), 2, fixed=[0])
    prob.factor(pycunls.VectorBetweenFactorBatch, x[0], x[1], data={"d": torch.zeros(1, 2)},
                loss=pycunls.HuberLossFunctionBatch(1.0))
    prob.factor(pycunls.PriorVectorFactorBatch, x[1], data={"z": torch.zeros(1, 2)})
    layer = pt.SolveLayer(prob, batch_size=1)
    t = torch.zeros(1, 2, device="cuda", requires_grad=True)
    with pytest.raises(ValueError, match="taken"):
        prob.state("x", pt.Vector(2), 1)
    layer(z=t).x.sum().backward()             # a built-in with a reference residual: fine
