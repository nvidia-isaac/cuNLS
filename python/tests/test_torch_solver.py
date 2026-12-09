# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pycunls.torch: problems built from tensors, PyTorch factors, and the differentiable Solver
(batches of one structure and of different structures)."""

import dataclasses
import inspect
import math
from typing import Optional

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("needs a CUDA device", allow_module_level=True)

import pycunls  # noqa: E402
import pycunls.torch as pt  # noqa: E402
from pycunls.torch import part  # noqa: E402


@pytest.fixture(autouse=True)
def _seeded():
    torch.manual_seed(0)


CONVERGED = dict(max_num_iterations=200, state_tolerance=1e-12, cost_tolerance=1e-12)

# ------------------------------------------------------------------------------------------------
# Linear problems: closed forms
# ------------------------------------------------------------------------------------------------


class Prior(pt.Factor):
    def residual(self, x: pt.Vector(2), target: pt.Data(2)):
        return x - target


class Between(pt.Factor):
    """a - b - delta: the built-in VectorBetween convention."""

    def residual(self, a: pt.Vector(2), b: pt.Vector(2), delta: pt.Data(2)):
        return a - b - delta


# Factors are created once (in a model: as submodules), so a structure is set up once.
PRIOR, BETWEEN = Prior(), Between()


def linear_problem(use_torch, z, c, d, x0=0.0, weight=1.0, batch_size=None):
    """Per instance: x free, c fixed; x* = (w² z + c - d) / (w² + 1)."""
    p = pt.Problem(batch_size=batch_size)
    x = p.add_state(pt.Vector(2), 1, init=x0, name="x")
    cs = p.add_state(pt.Vector(2), 1, init=c, fixed=0, name="c")
    p.add_factor(PRIOR if use_torch else pt.VectorPrior(), x, target=z, weight=weight)
    p.add_factor(BETWEEN if use_torch else pt.VectorBetween(), cs, x, delta=d)
    return p, x


@pytest.mark.parametrize("use_torch", [False, True])
@pytest.mark.parametrize("weight", [1.0, 2.0])
def test_linear_gradients_match_closed_form(use_torch, weight):
    torch.manual_seed(3)
    B = 5
    solver = pt.Solver(**CONVERGED)
    z = torch.randn(B, 1, 2, device="cuda", requires_grad=True)
    d = torch.randn(2, device="cuda", requires_grad=True)             # broadcast: every factor
    c = torch.randn(B, 1, 2, device="cuda", requires_grad=True)
    x0 = torch.zeros(B, 1, 2, device="cuda", requires_grad=True)
    p, x = linear_problem(use_torch, z, c, d, x0, weight, B)
    sol = solver(p)[x]
    w2 = weight * weight
    assert sol.shape == (B, 1, 2)
    assert torch.allclose(sol, (w2 * z + c - d) / (w2 + 1), atol=1e-5)
    a = torch.randn(B, 1, 2, device="cuda")
    (sol * a).sum().backward()
    assert torch.allclose(z.grad, w2 / (w2 + 1) * a, atol=1e-5)
    assert torch.allclose(c.grad, a / (w2 + 1), atol=1e-5)
    assert torch.allclose(d.grad, -(a / (w2 + 1)).sum((0, 1)), atol=1e-5)  # summed: broadcast
    assert x0.grad is None or torch.count_nonzero(x0.grad) == 0   # no influence
    assert str(solver.backward_summary.status).endswith("Ok")


def test_weight_gradients_match_closed_form():
    """x* = (w² z + c - d) / (w² + 1): dL/dw = a · 2w (z - c + d) / (w² + 1)², per instance."""
    torch.manual_seed(4)
    B = 4
    w = (torch.rand(B, 1, device="cuda") + 0.5).requires_grad_(True)     # [B, n]: per instance
    z, c, d = (torch.randn(B, 1, 2, device="cuda") for _ in range(3))
    solver = pt.Solver(**CONVERGED)
    for use_torch in (False, True):
        w.grad = None
        p, x = linear_problem(use_torch, z, c, d, weight=w, batch_size=B)
        sol = solver(p)[x]
        a = torch.randn(B, 1, 2, device="cuda")
        (sol * a).sum().backward()
        w2 = w.detach()[:, :, None] ** 2
        assert torch.allclose(sol, (w2 * z + c - d) / (w2 + 1), atol=1e-5)
        expected = (a * 2 * w.detach()[:, :, None] * (z - c + d) / (w2 + 1) ** 2).sum(-1)
        assert torch.allclose(w.grad, expected, atol=1e-5)


@pytest.mark.parametrize("robust", [False, True])
def test_weights_of_a_builtin_without_reference_residual(robust):
    """A built-in whose data has no gradient (no reference residual) still differentiates its
    weights, from the C++ residuals and Jacobians: equal to the same factor with a reference."""
    loss = pycunls.CauchyLossFunctionBatch(1.0, 1.0) if robust else None
    grads = []
    for factor in (pt.Builtin(pycunls.PriorVectorFactorBatch2, slots=("x",), data=("target",)),
                   pt.VectorPrior()):
        w = torch.tensor([0.8, 1.7], device="cuda", requires_grad=True)
        p = pt.Problem()
        x = p.add_state(pt.Vector(2), 1)
        p.add_factor(factor, x, target=torch.tensor([[2.0, -1.0], [0.5, 1.5]]), weight=w,
                     loss=loss)
        p.add_factor(pt.VectorPrior(), x, target=torch.tensor([[0.0, 0.5]]))
        (pt.Solver(**CONVERGED)(p)[x][0] * torch.tensor([0.7, -1.3], device="cuda")).sum() \
            .backward()
        grads.append(w.grad)
    assert torch.allclose(grads[0], grads[1], atol=1e-5)


def test_new_weight_values_reuse_the_setup():
    solver = pt.Solver()
    for weight in (0.5, torch.full((3, 1), 2.0), 7.0):
        p, x = linear_problem(True, torch.ones(3, 1, 2), torch.zeros(3, 1, 2),
                              torch.zeros(3, 1, 2), weight=weight, batch_size=3)
        solver(p)
    assert solver.num_structures == 1


def test_single_problem_has_no_batch_dimension():
    p, x = linear_problem(False, torch.ones(1, 2), torch.zeros(1, 2), torch.zeros(1, 2))
    assert pt.Solver()(p)[x].shape == (1, 2)


# ------------------------------------------------------------------------------------------------
# Batches of different structures
# ------------------------------------------------------------------------------------------------


def chain(n, start, goal, smooth=True):
    """A chain of n vector states from a fixed start, pulled to goal at the end; with
    ``smooth`` also between factors (some instances lack them: a missing factor set)."""
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), n + 1, init=start, fixed=0, name="x")
    if smooth:
        p.add_factor(pt.VectorBetween(), x[1:], x[:-1], delta=0.0, weight=0.5)
    p.add_factor(PRIOR, x[-1], target=goal)
    p.add_factor(pt.VectorPrior(), x[1:], target=0.0, weight=0.1)
    p.add_factor(pt.VectorPrior(), x[-1], target=goal, weight=2.0)     # a second set, same kind
    return p, x


def test_mixed_batch_matches_individual_solves():
    torch.manual_seed(0)
    lengths, smooth = [3, 5, 3, 8], [True, True, False, True]
    starts = [torch.randn(2, device="cuda", requires_grad=True) for _ in lengths]
    goals = [torch.randn(2, device="cuda", requires_grad=True) for _ in lengths]
    weights = [torch.randn(n + 1, 2, device="cuda") for n in lengths]
    solver = pt.Solver(**CONVERGED)
    batch = pt.Problem.batch([chain(n, s, g, m)[0]
                              for n, s, g, m in zip(lengths, starts, goals, smooth)])
    sol = solver(batch)
    parts = sol.split("x")
    assert [t.shape[0] for t in parts] == [n + 1 for n in lengths]
    assert torch.equal(sol["x"], sol.padded("x")[0])
    assert sol.mask("x").sum(1).tolist() == [n + 1 for n in lengths]
    assert torch.equal(sol.instance_index("x"),
                       torch.repeat_interleave(torch.arange(4, device="cuda"),
                                               torch.tensor([n + 1 for n in lengths],
                                                            device="cuda")))
    padded, mask = sol.padded("x")
    assert padded.shape == (4, 9, 2) and mask.sum(1).tolist() == [n + 1 for n in lengths]
    for b, t in enumerate(parts):
        assert torch.equal(padded[b, :len(t)], t) and not padded[b, len(t):].any()
    sum((t * w).sum() for t, w in zip(parts, weights)).backward()
    for n, s, g, m, w, t in zip(lengths, starts, goals, smooth, weights, parts):
        s1, g1 = s.detach().requires_grad_(True), g.detach().requires_grad_(True)
        p, x = chain(n, s1, g1, m)
        alone = pt.Solver(**CONVERGED)(p)[x]
        assert torch.allclose(t, alone, atol=1e-4)
        (alone * w).sum().backward()
        assert torch.allclose(s.grad, s1.grad, atol=1e-4)
        assert torch.allclose(g.grad, g1.grad, atol=1e-4)


def test_per_instance_counts_match_individual_solves():
    """One batched problem with a count per instance (no grouping): equal to solving every
    instance alone, in values and gradients; indices apply per instance (x[-1], fixed=0)."""
    lengths = torch.tensor([3, 5, 2, 5])
    B, W = len(lengths), int(lengths.max()) + 1
    starts = torch.randn(B, 2, device="cuda", requires_grad=True)
    goals = torch.randn(B, 2, device="cuda", requires_grad=True)
    p = pt.Problem(batch_size=B)
    x = p.add_state(pt.Vector(2), lengths + 1, init=starts[:, None], fixed=0, name="x")
    p.add_factor(pt.VectorBetween(), x[1:], x[:-1], delta=0.0, weight=0.5)
    p.add_factor(PRIOR, x[-1], target=goals[:, None])
    p.add_factor(pt.VectorPrior(), x[1:], target=0.0, weight=0.1)
    sol = pt.Solver(**CONVERGED)(p)
    out, mask = sol[x], sol.mask(x)
    assert out.shape == (B, W, 2) and mask.sum(1).tolist() == (lengths + 1).tolist()
    assert not out[~mask].any()
    weights = torch.randn(B, W, 2, device="cuda")
    (out * weights).sum().backward()
    for b, n in enumerate(lengths.tolist()):
        s1, g1 = starts[b].detach().requires_grad_(True), goals[b].detach().requires_grad_(True)
        q, y = chain(n, s1, g1)
        q._factors.pop()                    # chain() adds a second prior on x[-1]
        alone = pt.Solver(**CONVERGED)(q)[y]
        assert torch.allclose(out[b, :n + 1], alone, atol=1e-4)
        (alone * weights[b, :n + 1]).sum().backward()
        assert torch.allclose(starts.grad[b], s1.grad, atol=1e-4)
        assert torch.allclose(goals.grad[b], g1.grad, atol=1e-4)


def test_factor_count_per_instance():
    """K correspondences of one pose per scene, K per instance, data padded."""
    K = torch.tensor([20, 50, 35])
    T = _poses(3)
    q = torch.randn(3, 60, 3, device="cuda")
    target = pt.mv(T[:, None, :3, :3].expand(3, 60, 3, 3), q) + T[:, None, :3, 3]
    target[0, 20:] = 100.0                   # padding past an instance's count is ignored
    p = pt.Problem(batch_size=3)
    pose = p.add_state(pt.SE3, 1)
    p.add_factor(pt.PointToPoint(), pose, target=target, source=q, count=K)
    assert torch.allclose(pt.Solver(**CONVERGED)(p)[pose][:, 0], T, atol=1e-4)


def test_structures_are_set_up_once():
    solver = pt.Solver()
    goal = torch.randn(2, device="cuda")
    for _ in range(3):
        solver(pt.Problem.batch([chain(3, torch.zeros(2), goal)[0],
                                 chain(4, torch.zeros(2), goal)[0]]))
    assert solver.num_structures == 1
    solver(pt.Problem.batch([chain(4, torch.zeros(2), goal)[0],
                             chain(3, torch.zeros(2), goal)[0]]))
    assert solver.num_structures == 2


def test_per_instance_fixed_states():
    """Batched problem: instance 0 fixes x[1], instance 1 does not."""
    p = pt.Problem(batch_size=2)
    x = p.add_state(pt.Vector(2), 2, init=torch.tensor([[[0.0, 0.0], [5.0, 5.0]]] * 2),
                    fixed=torch.tensor([[True, True], [True, False]]))
    p.add_factor(pt.VectorBetween(), x[1], x[0], delta=torch.tensor([1.0, 1.0]))
    out = pt.Solver()(p)[x]
    assert torch.allclose(out[0, 1], torch.tensor([5.0, 5.0], device="cuda"))
    assert torch.allclose(out[1, 1], torch.tensor([1.0, 1.0], device="cuda"), atol=1e-5)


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
    anchors = torch.tensor([[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]], device="cuda")
    ranges = (torch.tensor([1.0, 1.0], device="cuda") - anchors).norm(dim=-1)
    factor, solver = Range().cuda(), pt.Solver(max_num_iterations=100)
    w = torch.tensor([0.7, -1.1], device="cuda")

    def loss(r, anc):
        p = pt.Problem()
        pos = p.add_state(pt.Vector(2), 1, init=torch.tensor([1.3, 0.6]))
        a = p.add_state(pt.Vector(2), 3, init=anc, fixed=[0, 1, 2])
        p.add_factor(factor, pos, a, r=r)
        return (solver(p)[pos] * w).sum()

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


class ScaledPrior(pt.Factor):
    """θ x - z: the parameter θ is in the Jacobian."""

    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(1.7))

    def residual(self, x: pt.Vector(2), z: pt.Data(2)):
        return self.theta * x - z


def test_gradients_are_exact_at_nonzero_residual():
    """θ x - z1 and x - z2 disagree at the solution x* = (θ z1 + z2) / (θ² + 1) (a nonzero
    residual; linear in x, so H is exact): dL/dθ through the Jacobian term is exact; without it
    the gradient is off by a residual-sized amount."""
    from pycunls.torch import _gradients
    factor, solver = ScaledPrior().cuda(), pt.Solver(**CONVERGED)
    z1, z2 = torch.tensor([1.0, -2.0], device="cuda"), torch.tensor([3.0, 0.5], device="cuda")
    a = torch.tensor([0.7, -1.1], device="cuda")
    t = factor.theta.detach()
    exact = (a * (z1 * (t * t + 1) - (t * z1 + z2) * 2 * t) / (t * t + 1) ** 2).sum()
    errors = {}
    for term in (True, False):
        _gradients._EXACT = term
        factor.theta.grad = None
        p = pt.Problem()
        x = p.add_state(pt.Vector(2), 1)
        p.add_factor(factor, x, z=z1)
        p.add_factor(pt.VectorPrior(), x, target=z2)
        (solver(p)[x][0] * a).sum().backward()
        errors[term] = abs(factor.theta.grad.item() - exact.item())
    _gradients._EXACT = True
    assert errors[True] < 1e-4, errors
    assert errors[False] > 1e-2, errors


def test_one_state_broadcasts_to_the_factors_of_the_data():
    """K correspondences of one pose: the factor count comes from the data."""
    T = _poses(1)[0]
    q = torch.randn(50, 3, device="cuda")
    p = pt.Problem()
    pose = p.add_state(pt.SE3, 1)
    p.add_factor(pt.PointToPoint(), pose, target=pt.mv(T[None, :3, :3], q) + T[:3, 3], source=q)
    assert torch.allclose(pt.Solver(**CONVERGED)(p)[pose][0], T, atol=1e-4)


def _poses(n, scale=0.5):
    T = pt.se3_exp(scale * torch.randn(n, 6, device="cuda"))
    T[:, :3, 3] += torch.randn(n, 3, device="cuda")
    return T


def test_se3_target_gradient_matches_finite_differences():
    """A pose held by a between to a fixed anchor and pulled by a prior (nearly consistent)."""
    torch.manual_seed(2)
    A, rel = _poses(1), _poses(1)
    B = pt.mm(A, pt.se3_inverse(rel))                 # SE3Between's delta = b⁻¹ a
    target = pt.mm(B, pt.se3_exp(0.01 * torch.randn(1, 6, device="cuda")))
    solver = pt.Solver(**CONVERGED)
    W = torch.randn(4, 4, device="cuda")

    def loss(tg):
        p = pt.Problem()
        T = p.add_state(pt.SE3, 2, init=torch.cat([A, B]), fixed=0)
        p.add_factor(pt.SE3Prior(), T[1], target=tg)
        p.add_factor(pt.SE3Between(), T[0], T[1], delta=rel)
        return (solver(p)[T][1] * W).sum()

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


@dataclasses.dataclass(frozen=True)
class XYZCorrection(pt.Correction):
    """VectorBetween3's residual a - b - delta, one part per axis."""
    x: Optional[torch.Tensor] = part(1)
    y: Optional[torch.Tensor] = part(1)
    z: Optional[torch.Tensor] = part(1)


BETWEEN3 = pt.Builtin(pycunls.VectorBetweenFactorBatch, slots=("a", "b"), data=("delta",),
                      correction=XYZCorrection)


class Spring(pt.Factor):
    """VectorBetween (built-in) + (b·w)² on x and its square on z (two separate parts), read
    from slot b only."""

    def __init__(self):
        super().__init__(base=BETWEEN3)
        self.w = torch.nn.Parameter(torch.tensor([0.3, -0.2, 0.1]))

    def residual(self, b):
        s = (b * self.w).sum(-1, keepdim=True) ** 2
        return XYZCorrection(x=s, z=s * s)


class SpringTorch(pt.Factor):
    """The same residual, all in PyTorch."""

    def __init__(self, w):
        super().__init__()
        self.w = w

    def residual(self, a: pt.Vector(3), b: pt.Vector(3), delta):
        r = a - b - delta
        s = (b * self.w).sum(-1, keepdim=True) ** 2
        return torch.cat([r[:, :1] + s, r[:, 1:2], r[:, 2:] + s * s], -1)


def spring_loss(factor, record=True):
    """Zero residual at the solution (3 equations, 3 unknowns): exact gradients."""
    solver = pt.Solver(record=record, **CONVERGED)
    W = torch.tensor([0.8, -1.3, 0.4], device="cuda")

    def loss():
        p = pt.Problem()
        x = p.add_state(pt.Vector(3), 2, init=torch.tensor([[0.5, 1.0, -0.5], [0.0, 0.0, 0.0]]),
                        fixed=0)
        p.add_factor(factor, x[0], x[1], delta=torch.tensor([[1.0, -0.5, 0.3]]))
        return (solver(p)[x][1] * W).sum()

    return loss


@pytest.mark.parametrize("record", [False, True])
def test_hybrid_factor_gradients_match_finite_differences(record):
    factor = Spring().cuda()
    loss = spring_loss(factor, record)
    loss().backward()
    g = factor.w.grad.clone()
    for k in range(3):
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
    hybrid = Spring().cuda()
    full = SpringTorch(torch.nn.Parameter(hybrid.w.detach().clone())).cuda()
    spring_loss(hybrid)().backward()
    spring_loss(full)().backward()
    assert torch.allclose(hybrid.w.grad, full.w.grad, atol=1e-5)


class _Wrong(pt.Factor):
    def __init__(self, returns):
        super().__init__(base=BETWEEN3)
        self.returns = returns

    def residual(self, b):
        return self.returns(b)


@pytest.mark.parametrize("returns, message", [
    (lambda b: b[:, :1], "returned Tensor, expected XYZCorrection"),
    (lambda b: pt.ResidualCorrection(residual=b), "returned ResidualCorrection"),
    (lambda b: XYZCorrection(x=b), r"XYZCorrection.x must be \[n, 1\]"),
    (lambda b: XYZCorrection(), "sets no part"),
])
def test_hybrid_correction_errors_name_the_parts(returns, message):
    p = pt.Problem()
    x = p.add_state(pt.Vector(3), 2)
    p.add_factor(_Wrong(returns).cuda(), x[0], x[1], delta=torch.zeros(1, 3))
    with pytest.raises(TypeError, match=message):
        pt.Solver(iterations=1)(p)


def test_hybrid_correction_misspelled_part_is_a_type_error():
    with pytest.raises(TypeError, match="unexpected keyword argument 'velocty'"):
        pt.Quadrotor.Correction(velocty=torch.zeros(1, 3))


def test_hybrid_misspelled_argument_suggests_the_name():
    class Typo(pt.Factor):
        def __init__(self):
            super().__init__(base=BETWEEN3)

        def residual(self, bb):
            return XYZCorrection(x=bb[:, :1])

    p = pt.Problem()
    x = p.add_state(pt.Vector(3), 2)
    with pytest.raises(TypeError, match=r"'bb' -> 'b'"):
        p.add_factor(Typo(), x[0], x[1], delta=torch.zeros(1, 3))


# ------------------------------------------------------------------------------------------------
# Robust losses, bounds, constraints
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("weight", [None, 1.5])
@pytest.mark.parametrize("use_torch", [False, True])
def test_robust_loss_gradient_is_exact_up_to_the_hessian(use_torch, weight):
    """Cauchy prior to z_a (ρ = log(1 + s): ρ' = 1/(1+s), ρ'' = -ρ'²) and a plain prior to z_b.
    With the solve's Gauss-Newton H = ρ' w² I + I (it drops ρ'' < 0) and R = w (x - z_a):
    dL/dz_a = λᵀ (ρ' w² I + 2 ρ'' w⁴ d dᵀ), λ = a / (ρ' w² + 1), d = x* - z_a; and the weight's
    dL/dw = -λᵀ (2 ρ' w d + 2 ρ'' w³ |d|² d)."""
    za = torch.tensor([[2.0, -1.0]], device="cuda", requires_grad=True)
    w = None if weight is None else torch.tensor([weight], device="cuda", requires_grad=True)
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1)
    p.add_factor(PRIOR if use_torch else pt.VectorPrior(), x, target=za, weight=w,
                 loss=pycunls.CauchyLossFunctionBatch(1.0, 1.0))
    p.add_factor(pt.VectorPrior(), x, target=torch.tensor([[0.0, 0.5]]))
    sol = pt.Solver(**CONVERGED)(p)[x][0]
    a = torch.tensor([0.7, -1.3], device="cuda")
    (sol * a).sum().backward()
    ww = 1.0 if weight is None else weight
    d = (sol - za[0]).detach()
    s = ww * ww * (d * d).sum()
    rho1, rho2 = 1 / (1 + s), -1 / (1 + s) ** 2
    lam = a / (rho1 * ww * ww + 1)
    expected = rho1 * ww * ww * lam + 2 * rho2 * ww ** 4 * (d @ lam) * d
    assert torch.allclose(za.grad[0], expected, atol=1e-4)
    if w is not None:
        dw = -(lam @ (2 * rho1 * ww * d + 2 * rho2 * ww ** 3 * (d * d).sum() * d))
        assert torch.allclose(w.grad[0], dw, atol=1e-4)


def test_active_bounds_have_zero_sensitivity():
    z = torch.tensor([2.0, 0.5], device="cuda", requires_grad=True)
    p = pt.Problem(batch_size=3)
    x = p.add_state(pt.Vector(2), 1, bounds=(-1.0, 1.0))
    p.add_factor(Prior(), x, target=z[None, None])
    sol = pt.Solver()(p)[x][:, 0]
    assert torch.allclose(sol, torch.tensor([1.0, 0.5], device="cuda"), atol=1e-4)
    (sol * torch.tensor([0.7, -1.3], device="cuda")).sum().backward()
    assert torch.allclose(z.grad, torch.tensor([0.0, -3 * 1.3], device="cuda"), atol=1e-4)


class Plane(pt.Factor):
    def residual(self, x: pt.Vector(2), offset):
        return (x.sum(-1) - offset)[:, None]


def test_equality_constraint_matches_kkt():
    """x pulled to z under x₀ + x₁ = b: dL/dz = (I - aaᵀ/2) w, dL/db = aᵀw / 2 (a = (1, 1))."""
    z = torch.tensor([[2.0, 0.5]], device="cuda", requires_grad=True)
    b = torch.tensor([1.0], device="cuda", requires_grad=True)
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1)
    p.add_factor(Prior(), x, target=z)
    p.add_constraint(Plane(), x, offset=b)
    sol = pt.Solver(constraint_tolerance=1e-6)(p)[x][0]
    assert torch.allclose(sol, torch.tensor([1.25, -0.25], device="cuda"), atol=1e-3)
    w = torch.tensor([0.7, -1.3], device="cuda")
    (sol * w).sum().backward()
    aw = w.sum()
    assert torch.allclose(z.grad[0], w - aw / 2, atol=2e-2)
    assert torch.allclose(b.grad, (aw / 2).reshape(1), atol=2e-2)


# ------------------------------------------------------------------------------------------------
# Lie groups: SO(2), SE(2), Sim(2), Sim(3) states and their priors / betweens
# ------------------------------------------------------------------------------------------------

#: name -> (state type, exp, log, inverse, hat, tangent size, prior, between)
GROUPS = {
    "SO2": (pt.SO2, pt.so2_exp, 1, pt.so2_log, lambda R: R.transpose(-1, -2), pt.so2_hat,
            pt.SO2Prior, pt.SO2Between),
    "SE2": (pt.SE2, pt.se2_exp, 3, pt.se2_log, pt.se2_inverse, pt.se2_hat, pt.SE2Prior,
            pt.SE2Between),
    "Sim2": (pt.Sim2, pt.sim2_exp, 4, pt.sim2_log, pt.sim2_inverse, pt.sim2_hat, pt.Sim2Prior,
             pt.Sim2Between),
    "SO3": (pt.SO3, pt.so3_exp, 3, pt.so3_log, lambda R: R.transpose(-1, -2), pt.so3_hat,
            pt.SO3Prior, pt.SO3Between),
    "SE3": (pt.SE3, pt.se3_exp, 6, pt.se3_log, pt.se3_inverse, pt.se3_hat, pt.SE3Prior,
            pt.SE3Between),
    "Sim3": (pt.Sim3, pt.sim3_exp, 7, pt.sim3_log, pt.sim3_inverse, pt.sim3_hat, pt.Sim3Prior,
             pt.Sim3Between),
}
NEW_GROUPS = ["SO2", "SE2", "Sim2", "Sim3"]


@pytest.mark.parametrize("name", list(GROUPS))
@pytest.mark.parametrize("scale", [1e-4, 0.1, 1.0])
def test_lie_exp_log_inverse_round_trip(name, scale):
    torch.manual_seed(0)
    _, exp, dim, log, inverse = GROUPS[name][:5]
    xi = scale * (2 * torch.rand(64, dim, device="cuda") - 1)   # angles inside (-π, π)
    T = exp(xi)
    torch.testing.assert_close(log(T), xi, atol=2e-6 + 2e-5 * scale, rtol=1e-4)
    eye = torch.eye(T.shape[-1], device="cuda").expand_as(T)
    torch.testing.assert_close(pt.mm(inverse(T), T), eye, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", list(GROUPS))
def test_lie_maps_differentiate_at_the_identity(name):
    """d Log(Exp(ξ)) / dξ = I at ξ = 0, forward and reverse mode, and d Exp(ξ)/dξ = hat."""
    _, exp, dim, log, _, hat = GROUPS[name][:6]
    zero = torch.zeros(dim, device="cuda")
    eye = torch.eye(dim, device="cuda")
    for jac in (torch.func.jacfwd, torch.func.jacrev):      # (jacfwd returns float64 here)
        torch.testing.assert_close(jac(lambda x: log(exp(x)))(zero).float(), eye)
        torch.testing.assert_close(jac(exp)(zero).float().permute(2, 0, 1), hat(eye))


def _group_prior_in_pytorch(name):
    """The prior of group ``name`` written as a pycunls.torch.Factor (its Jacobian by AD
    through the state type's x ⊞ δ)."""
    kind, _, _, log, inverse = GROUPS[name][:5]

    class Prior(pt.Factor):
        def residual(self, x: kind, target):
            return log(pt.mm(inverse(target), x))

    return Prior()


@pytest.mark.parametrize("name", NEW_GROUPS)
def test_group_state_jacobians_match_the_builtins(name):
    """The state type's x ⊞ δ is cuNLS's: AD Jacobians of a PyTorch prior equal the C++ ones
    (at residuals |r| < 1: the C++ Sim(3) J_r⁻¹ is a series that loses ~1% at |r| ~ 4)."""
    torch.manual_seed(3)
    n = 16
    exp, dim = GROUPS[name][1], GROUPS[name][2]
    states, _ = _reference_case(GROUPS[name][6], n)
    data = {"target": pt.mm(states[0], exp(0.3 * torch.randn(n, dim, device="cuda")))}
    p = pt.Problem()
    x = p.add_state(GROUPS[name][0], n, init=states[0])
    p.add_factor(GROUPS[name][6](), x, **data)
    p.add_factor(_group_prior_in_pytorch(name).cuda(), x, **data)
    solver = pt.Solver(max_num_iterations=1)
    solver(p)
    structure = solver._last.structure
    structure.load(p.values(), solver._stream.core)
    out = []
    for block in structure.factors:
        r = structure.raw_residuals(block, jacobians=True).clone()
        out.append((r, block.raw_jacobians.clone()))
    torch.testing.assert_close(out[1][0], out[0][0], atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(out[1][1], out[0][1], atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("name", NEW_GROUPS)
def test_group_target_gradient_matches_finite_differences(name):
    """Two states: a prior to A on x0, a between, a weaker prior to B on x1, consistent at A
    (the gradient is exact at zero residual; elsewhere up to the Gauss-Newton H): dL/dA along
    A Exp(εd) equals central differences."""
    torch.manual_seed(4)
    kind, exp, dim, _, inverse, hat, prior, between = GROUPS[name]
    A, D = (exp(0.4 * torch.randn(1, dim, device="cuda")) for _ in range(2))
    B = pt.mm(A, inverse(D))                           # Log(D A⁻¹ B) = 0
    W = torch.randn(1, *A.shape[1:], device="cuda")
    solver = pt.Solver(**CONVERGED)
    prior_f, between_f = prior(), between()

    def loss(target):
        p = pt.Problem()
        x = p.add_state(kind, 2, init=torch.cat([target, target]))
        p.add_factor(prior_f, x[0], target=target)
        p.add_factor(between_f, x[0], x[1], delta=D)
        p.add_factor(prior_f, x[1], target=B, weight=0.5)
        return (solver(p)[x][1] * W).sum()

    target = A.clone().requires_grad_(True)
    loss(target).backward()
    d = torch.randn(1, dim, device="cuda")
    analytic = (target.grad * pt.mm(A, hat(d))).sum().item()
    eps = 1e-2
    with torch.no_grad():
        fd = (loss(pt.mm(A, exp(eps * d))) - loss(pt.mm(A, exp(-eps * d)))).item() / (2 * eps)
    assert abs(analytic - fd) < 2e-2 * max(1.0, abs(fd)), (analytic, fd)


@pytest.mark.parametrize("builtin", [pt.SO2Prior, pt.SE2Prior, pt.Sim2Prior, pt.SE3Prior,
                                     pt.Sim3Prior, pt.SE2Between, pt.Sim3Between])
def test_group_corrections_cover_the_residual(builtin):
    """Each built-in's Correction names parts that add up to its residual: a hybrid with a zero
    correction of the first part solves like the built-in."""
    name = builtin.__name__.replace("Prior", "").replace("Between", "")
    kind = GROUPS[name][0]
    first, size = builtin.Correction.parts()[0]
    data_name = builtin().data[0]

    class Zero(pt.Factor):
        def __init__(self):
            super().__init__(base=builtin())

        def residual(self, *data):          # reads the data only
            n = data[0].shape[0]
            return builtin.Correction(**{first: torch.zeros(n, size or GROUPS[name][2],
                                                            device=data[0].device)})

    Zero.residual.__signature__ = inspect.Signature(
        [inspect.Parameter("self", inspect.Parameter.POSITIONAL_ONLY),
         inspect.Parameter(data_name, inspect.Parameter.POSITIONAL_OR_KEYWORD)])
    states, data = _reference_case(builtin, 4)
    sols = []
    for factor in (builtin(), Zero().cuda()):
        p = pt.Problem()
        x = p.add_state(kind, 4, init=states[0])
        p.add_factor(factor, *([x] if len(states) == 1 else [x[:2], x[2:]]), **{
            k: (v if len(states) == 1 else v[:2]) for k, v in data.items()})
        sols.append(pt.Solver(iterations=3)(p)[x])
    torch.testing.assert_close(sols[1], sols[0])


# ------------------------------------------------------------------------------------------------
# Built-ins' reference residuals, PyTorch integration, errors
# ------------------------------------------------------------------------------------------------


def _reference_case(builtin, n):
    """States (per slot) and data of n factors of a built-in, in its valid domain."""
    poses = _poses(n, 0.3)

    def v3():
        return torch.randn(n, 3, device="cuda")

    def rotations():
        return pt.so3_exp(0.3 * torch.randn(n, 3, device="cuda"))

    in_front = pt.mv(poses[:, :3, :3], torch.randn(n, 3, device="cuda") * 0.5
                     + torch.tensor([0.0, 0.0, 4.0], device="cuda")) + poses[:, :3, 3]
    obs = 0.3 * torch.randn(n, 2, device="cuda")
    unit = torch.nn.functional.normalize(v3(), dim=-1)

    def group(name):
        kind, exp, dim = GROUPS[name][:3]
        X = exp(0.5 * torch.randn(n, dim, device="cuda"))
        if name in ("SE2", "Sim2", "Sim3"):           # and translations of O(1)
            X[:, :-1, -1] += torch.randn(n, X.shape[-1] - 1, device="cuda")
        return X

    if builtin.__name__[:-5] in GROUPS or builtin.__name__[:-7] in GROUPS:
        name = builtin.__name__.replace("Prior", "").replace("Between", "")
        if builtin.__name__.endswith("Prior"):
            return [group(name)], {"target": group(name)}
        return [group(name), group(name)], {"delta": group(name)}
    return {
        "SE3Prior": ([poses], {"target": _poses(n)}),
        "SO3Prior": ([rotations()], {"target": rotations()}),
        "SO3Between": ([rotations(), rotations()], {"delta": rotations()}),
        "SE3Between": ([poses, _poses(n)], {"delta": _poses(n)}),
        "VectorPrior": ([v3()], {"target": v3()}),
        "VectorBetween": ([v3(), v3()], {"delta": v3()}),
        "PointToPoint": ([poses], {"target": v3(), "source": v3()}),
        "PointToPlane": ([poses], {"target": v3(), "source": v3(), "normal": unit}),
        "Reprojection": ([poses, in_front], {"observation": obs}),
        "PnP": ([poses], {"observation": obs, "point": in_front}),
    }[builtin.__name__]


@pytest.mark.parametrize("builtin", [pt.SE3Prior, pt.SE3Between, pt.SO3Prior, pt.SO3Between,
                                     pt.SO2Prior, pt.SO2Between, pt.SE2Prior, pt.SE2Between,
                                     pt.Sim2Prior, pt.Sim2Between, pt.Sim3Prior, pt.Sim3Between,
                                     pt.VectorPrior,
                                     pt.VectorBetween, pt.PointToPoint, pt.PointToPlane,
                                     pt.Reprojection, pt.PnP])
def test_reference_residuals_match_the_cpp_kernels(builtin):
    """Each built-in's PyTorch reference residual (its data gradients) equals its C++ kernel."""
    from pycunls.torch._factors import REFERENCE_RESIDUALS
    torch.manual_seed(1)
    factor, n = builtin(), 16
    states, data = _reference_case(builtin, n)
    p = pt.Problem()
    name = builtin.__name__.replace("Prior", "").replace("Between", "")
    if name in GROUPS and name not in ("SE3", "SO3"):
        kinds = [GROUPS[name][0]] * len(states)
    else:
        by_shape = {(4, 4): pt.SE3, (3, 3): pt.SO3, (3,): pt.Vector(3)}
        kinds = [by_shape[tuple(x.shape[1:])] for x in states]
    handles = [p.add_state(k, n, init=x) for k, x in zip(kinds, states)]
    p.add_factor(factor, *handles, **data)
    solver = pt.Solver(max_num_iterations=1)
    solver(p)
    structure = solver._last.structure
    structure.load(p.values(), solver._stream.core)     # the initial values again
    cpp = structure.raw_residuals(structure.factors[0])
    ref = REFERENCE_RESIDUALS[factor.cls.__name__](*states, *[data[k] for k in factor.data])
    torch.testing.assert_close(ref, cpp, atol=2e-5, rtol=1e-4)


def test_recorded_evaluation_matches_direct():
    outs = []
    for record in (False, True):
        solver = pt.Solver(record=record)
        z = torch.arange(8.0, device="cuda").reshape(4, 1, 2)
        for _ in range(3):
            p, x = linear_problem(True, z, torch.ones(4, 1, 2), torch.zeros(1, 1, 2),
                                  batch_size=4)
            outs.append(solver(p)[x])
    assert torch.equal(outs[2], outs[5])


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(2, 2)
        self.prior, self.between = Prior(), Between()
        self.solver = pt.Solver(iterations=5)

    def forward(self, goal):
        p = pt.Problem(batch_size=goal.shape[0])
        x = p.add_state(pt.Vector(2), 1)
        c = p.add_state(pt.Vector(2), 1, init=1.0, fixed=0)
        p.add_factor(self.prior, x, target=self.head(goal))
        p.add_factor(self.between, c, x, delta=0.0)
        return self.solver(p)[x].square().sum()


def test_solver_is_a_submodule():
    model = Model()
    names = dict(model.named_modules())
    assert isinstance(names["solver"], pt.Solver)
    assert set(dict(model.named_parameters())) == {"head.weight", "head.bias"}


def test_torch_compile_matches_eager():
    model = Model().cuda()
    goal = torch.randn(4, 1, 2, device="cuda")
    eager = model(goal)
    eager.backward()
    g_eager = model.head.weight.grad.clone()
    model.head.weight.grad = None
    compiled = torch.compile(model)(goal)
    compiled.backward()
    assert torch.allclose(compiled, eager, atol=1e-6)
    assert torch.allclose(model.head.weight.grad, g_eager, atol=1e-6)


def test_cuda_graph_captures_a_training_step():
    model = Model().cuda()
    goal = torch.randn(4, 1, 2, device="cuda")
    side = torch.cuda.Stream()                           # PyTorch's capture recipe:
    side.wait_stream(torch.cuda.current_stream())        # warm up on a side stream
    with torch.cuda.stream(side):
        for _ in range(3):                               # set up, record, warm up
            model.zero_grad(set_to_none=False)
            model(goal).backward()
    torch.cuda.current_stream().wait_stream(side)
    ref = model.head.weight.grad.clone()
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=False)
    with torch.cuda.graph(graph):
        loss = model(goal)
        loss.backward()
    model.zero_grad(set_to_none=False)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.allclose(model.head.weight.grad, ref, atol=1e-6)


def test_new_factor_instances_per_call_warn():
    solver = pt.Solver()
    for k in range(2):
        p = pt.Problem()
        x = p.add_state(pt.Vector(2), 1)
        p.add_factor(Prior(), x, target=1.0)              # a new instance every call
        if k:
            with pytest.warns(UserWarning, match="create factors once"):
                solver(p)
        else:
            solver(p)


def test_errors_name_the_fix():
    with pytest.raises(ValueError, match="model.cuda"):
        q = pt.Problem()
        q.add_factor(Range(), q.add_state(pt.Vector(2), 1), q.add_state(pt.Vector(2), 1), r=1.0)
        pt.Solver()(q)
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 2, fixed=0, name="x")
    with pytest.raises(ValueError, match="taken"):
        p.add_state(pt.Vector(2), 1, name="x")
    with pytest.raises(TypeError, match="missing"):
        p.add_factor(pt.VectorPrior(), x[1])
    with pytest.raises(TypeError, match="unknown"):
        p.add_factor(pt.VectorPrior(), x[1], target=0.0, z=1.0)
    with pytest.raises(ValueError, match="every slot needs 3"):
        p.add_factor(Prior(), x[[0, 1]], target=torch.zeros(3, 2))
    with pytest.raises(ValueError, match="B, n"):              # batched data needs [B, n]
        q = pt.Problem(batch_size=2)
        y = q.add_state(pt.Vector(2), 2)
        q.add_factor(Range(), y[1], y[0], r=torch.zeros(3))
    with pytest.raises(ValueError, match="not of this problem"):
        q = pt.Problem()
        p.add_factor(pt.VectorPrior(), q.add_state(pt.Vector(2), 1), target=0.0)
    with pytest.raises(TypeError, match="pycunls.torch.Factor"):
        p.add_factor(pycunls.PriorVectorFactorBatch, x[1], target=0.0)
    q = pt.Problem()
    s = q.add_state(pt.SE3, 1)
    q.add_factor(Prior(), s, target=0.0)
    with pytest.raises(TypeError, match="connected to"):
        pt.Solver()(q)
    # A built-in with a reference residual differentiates its data; with a robust loss too.
    t = torch.zeros(1, 2, device="cuda", requires_grad=True)
    p.add_factor(pt.VectorBetween(), x[0], x[1], delta=torch.zeros(1, 2),
                 loss=pycunls.HuberLossFunctionBatch(1.0))
    p.add_factor(pt.VectorPrior(), x[1], target=t)
    pt.Solver()(p)[x].sum().backward()
    assert t.grad is not None


# ------------------------------------------------------------------------------------------------
# Regressions (review of the differentiable solver)
# ------------------------------------------------------------------------------------------------


class DataFirst(pt.Factor):
    """Data declared before the state: arguments bind by declaration, not states first."""

    def residual(self, target: pt.Data(1), x: pt.Vector(1)):
        return x - 2 * target


def test_arguments_bind_in_declared_order():
    p = pt.Problem()
    x = p.add_state(pt.Vector(1), 1, init=1.0)
    p.add_factor(DataFirst(), x, target=torch.tensor([[2.0]]))
    assert pt.Solver(**CONVERGED)(p)[x].item() == pytest.approx(4.0, abs=1e-4)


def test_bounds_are_reloaded_for_a_reused_structure():
    solver, out = pt.Solver(**CONVERGED), []
    for upper in (1.0, 3.0):
        p = pt.Problem()
        x = p.add_state(pt.Vector(1), 1, bounds=(torch.tensor([-10.0]), torch.tensor([upper])))
        p.add_factor(pt.VectorPrior(), x, target=2.0)
        out.append(solver(p)[x].item())
    assert solver.num_structures == 1
    assert out == pytest.approx([1.0, 2.0], abs=1e-3)


class AX(pt.Factor):
    def residual(self, a: pt.Vector(1), x: pt.Vector(1)):
        return a * x - 1


def test_fixed_state_gradient_includes_its_effect_on_the_jacobian():
    """r = [a x - 1, x]: x* = a / (a² + 1), dx*/da = (1 - a²) / (a² + 1)² (0 at a = 1). The
    residual-value term alone gives -1/4."""
    for a0 in (1.0, 2.0):
        a = torch.tensor([[a0]], device="cuda", requires_grad=True)
        p = pt.Problem()
        A = p.add_state(pt.Vector(1), 1, init=a, fixed=0)
        x = p.add_state(pt.Vector(1), 1)
        p.add_factor(AX(), A, x)
        p.add_factor(pt.VectorPrior(), x, target=0.0)
        pt.Solver(**CONVERGED)(p)[x].sum().backward()
        assert a.grad.item() == pytest.approx((1 - a0 ** 2) / (a0 ** 2 + 1) ** 2, abs=1e-4)


def test_fixed_state_in_the_solution_gets_its_output_gradient():
    a = torch.tensor([[3.0]], device="cuda", requires_grad=True)
    p = pt.Problem()
    x = p.add_state(pt.Vector(1), 2, init=torch.cat([a, torch.zeros(1, 1, device="cuda")]),
                    fixed=0)
    p.add_factor(pt.VectorPrior(), x[1], target=1.0)
    pt.Solver(**CONVERGED)(p)[x][0].sum().backward()
    assert a.grad.item() == pytest.approx(1.0)


@pytest.mark.parametrize("name", NEW_GROUPS + ["SE3"])
def test_fixed_group_state_gradient_matches_finite_differences(name):
    """A fixed anchor A, a free state tied to it by a between and pulled by a weak prior
    (nearly consistent): dL/dA along A Exp(εd) equals central differences."""
    torch.manual_seed(5)
    kind, exp, dim, _, inverse, hat, prior, between = GROUPS[name]
    A, D = (exp(0.4 * torch.randn(1, dim, device="cuda")) for _ in range(2))
    B = pt.mm(A, inverse(D))
    W = torch.randn(1, *A.shape[1:], device="cuda")
    solver, prior_f, between_f = pt.Solver(**CONVERGED), prior(), between()

    def loss(anchor):
        p = pt.Problem()
        a = p.add_state(kind, 1, init=anchor, fixed=0)
        x = p.add_state(kind, 1, init=B)
        p.add_factor(between_f, a, x, delta=D)
        p.add_factor(prior_f, x, target=B, weight=0.3)
        return (solver(p)[x] * W).sum()

    anchor = A.clone().requires_grad_(True)
    loss(anchor).backward()
    d = torch.randn(1, dim, device="cuda")
    analytic = (anchor.grad * pt.mm(A, hat(d))).sum().item()
    eps = 1e-2
    with torch.no_grad():
        fd = (loss(pt.mm(A, exp(eps * d))) - loss(pt.mm(A, exp(-eps * d)))).item() / (2 * eps)
    assert abs(analytic - fd) < 2e-2 * max(1.0, abs(fd)), (analytic, fd)


@pytest.mark.parametrize("angle", [math.pi - 0.1, math.pi - 0.01, math.pi - 1e-4, math.pi])
def test_so3_log_is_accurate_near_a_half_turn(angle):
    axis = torch.nn.functional.normalize(torch.randn(64, 3, device="cuda"), dim=-1)
    R = pt.so3_exp(angle * axis)
    w = pt.so3_log(R)
    torch.testing.assert_close(w.norm(dim=-1), torch.full((64,), angle, device="cuda"),
                               atol=2e-6, rtol=0)
    torch.testing.assert_close(pt.so3_exp(w), R, atol=2e-5, rtol=0)


def test_camera_references_follow_the_configured_depth_cutoff():
    """Behind the cutoff the whole residual is zero (as the kernel), with the cutoff the factor
    was built with."""
    T = torch.eye(4, device="cuda")[None]
    P = torch.tensor([[0.1, 0.2, 0.01]], device="cuda")          # depth 0.01
    z = torch.tensor([[0.3, -0.4]], device="cuda")
    default = pt.Reprojection().reference()(T, P, z)
    strict = pt.Builtin(pycunls.ReprojectionFactorBatch, slots=("pose", "point"),
                        data=("observation",), z_threshold=0.02).reference()(T, P, z)
    torch.testing.assert_close(default, P[:, :2] / P[:, 2:] - z)
    torch.testing.assert_close(strict, torch.zeros_like(z))
    rig = pt.Builtin(pycunls.PnPFactorBatch, slots=("pose",),
                     data=("observation", "camera_from_rig", "point"))
    assert rig.reference() is None                                  # no reference: an error


def test_gradient_functions_are_keyed_by_state_types():
    solver = pt.Solver(**CONVERGED)
    for d in (1, 2):
        z = torch.ones(1, d, device="cuda", requires_grad=True)
        p = pt.Problem()
        x = p.add_state(pt.Vector(d), 1, name="x")
        p.add_factor(pt.VectorPrior(), x, target=z)
        p.add_factor(pt.VectorPrior(), x, target=0.0)
        (solver(p)[x] ** 2).sum().backward()
        torch.testing.assert_close(z.grad, torch.full((1, d), 0.5, device="cuda"))


def test_a_factor_set_without_factors_is_skipped():
    p = pt.Problem()
    x = p.add_state(pt.Vector(1), 1)
    p.add_factor(pt.VectorPrior(), x[0], count=0, target=0.0)
    p.add_factor(pt.VectorPrior(), x, target=1.0)
    assert pt.Solver(**CONVERGED)(p)[x].item() == pytest.approx(1.0, abs=1e-4)


def test_solves_with_float64_as_the_default_dtype():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        p = pt.Problem()
        x = p.add_state(pt.Vector(1), 1)
        p.add_factor(pt.VectorPrior(), x, target=1.0)
        assert pt.Solver(**CONVERGED)(p)[x].item() == pytest.approx(1.0, abs=1e-4)
    finally:
        torch.set_default_dtype(previous)


class BaseOnly(pt.Factor):
    def __init__(self):
        super().__init__(base=pt.VectorPrior())

    def residual(self, x):
        return pt.ResidualCorrection(residual=0 * x)


def test_hybrid_data_read_by_the_base_has_no_gradient_and_says_so():
    z = torch.tensor([[2.0]], device="cuda", requires_grad=True)
    p = pt.Problem()
    x = p.add_state(pt.Vector(1), 1)
    p.add_factor(BaseOnly().cuda(), x, target=z)
    with pytest.raises(NotImplementedError, match="read by its built-in base"):
        pt.Solver(**CONVERGED)(p)[x].sum().backward()


def test_builtin_and_articulation_identities_include_their_behaviour():
    class Wrapped(pt.Builtin):
        def reference(self):
            return None
    plain = pt.Builtin(pycunls.PriorVectorFactorBatch, slots=("x",), data=("target",))
    wrapped = Wrapped(pycunls.PriorVectorFactorBatch, slots=("x",), data=("target",))
    assert plain.key() != wrapped.key()
    assert pt.Builtin(pycunls.ReprojectionFactorBatch, slots=("pose", "point"),
                      data=("observation",), z_threshold=0.02).key() == \
        pt.Builtin(pycunls.ReprojectionFactorBatch, slots=("pose", "point"),
                   data=("observation",), z_threshold=0.02).key()      # by value


class Anchored(torch.nn.Module):
    """A fixed SE(2) anchor from a parameter: its gradient runs through the fixed-state path."""

    def __init__(self):
        super().__init__()
        self.xi = torch.nn.Parameter(torch.tensor([[0.3, -0.2, 0.1]]))
        self.solver = pt.Solver(iterations=5)
        self.prior, self.between = pt.SE2Prior(), pt.SE2Between()

    def forward(self, delta):
        p = pt.Problem()
        a = p.add_state(pt.SE2, 1, init=pt.se2_exp(self.xi), fixed=0)
        x = p.add_state(pt.SE2, 1)
        p.add_factor(self.between, a, x, delta=delta)
        p.add_factor(self.prior, x, target=torch.eye(3, device="cuda")[None], weight=0.1)
        return self.solver(p)[x][:, :2, 2].square().sum()


def test_cuda_graph_captures_a_fixed_group_state_gradient():
    model = Anchored().cuda()
    delta = pt.se2_exp(torch.tensor([[0.5, 0.1, 0.2]], device="cuda"))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            model.zero_grad(set_to_none=False)
            model(delta).backward()
    torch.cuda.current_stream().wait_stream(side)
    ref = model.xi.grad.clone()
    graph = torch.cuda.CUDAGraph()
    model.zero_grad(set_to_none=False)
    with torch.cuda.graph(graph):
        model(delta).backward()
    model.zero_grad(set_to_none=False)
    graph.replay()
    torch.cuda.synchronize()
    assert ref.abs().sum() > 0
    torch.testing.assert_close(model.xi.grad, ref, atol=1e-6, rtol=1e-5)
