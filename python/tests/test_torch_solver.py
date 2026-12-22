# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pycunls.torch solves: problems built from tensors, batches of one and of different
structures, gradients (closed forms and finite differences), robust losses, bounds, constraints,
torch.compile and CUDA graphs, ManifoldParameter, and the errors."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("needs a CUDA device", allow_module_level=True)

import pycunls  # noqa: E402
import pycunls.torch as pt  # noqa: E402

# A factor that does not compile into one graph runs silently slower: fail instead.
pytestmark = pytest.mark.filterwarnings("error:.*does not compile into one graph")

CONVERGED = dict(max_num_iterations=200, state_tolerance=1e-12, cost_tolerance=1e-12)


@pytest.fixture(autouse=True)
def _seeded():
    torch.manual_seed(0)


class Prior(pt.Factor):
    def residual(self, x: pt.Vector(2), target: pt.Data(2)):
        return x - target


class Between(pt.Factor):
    """a - b - delta."""

    def residual(self, a: pt.Vector(2), b: pt.Vector(2), delta: pt.Data(2)):
        return a - b - delta


class PoseBetween(pt.Factor):
    def residual(self, a: pt.SE3, b: pt.SE3, delta: pt.Data(pt.SE3)):
        return (delta * a.between(b)).log()


class PosePrior(pt.Factor):
    def residual(self, x: pt.SE3, target: pt.Data(pt.SE3)):
        return x.minus(target)


# Factors are created once (in a model: as submodules), so a structure is set up once.
PRIOR, BETWEEN, POSE_BETWEEN, POSE_PRIOR = Prior(), Between(), PoseBetween(), PosePrior()


def linear_problem(z, c, d, x0=0.0, weight=1.0, batch_size=None):
    """Per instance: x free, c fixed; x* = (w² z + c - d) / (w² + 1)."""
    p = pt.Problem(batch_size=batch_size)
    x = p.add_state(pt.Vector(2), 1, init=x0, name="x")
    cs = p.add_state(pt.Vector(2), 1, init=c, fixed=0, name="c")
    p.add_factor(PRIOR, x, target=z, weight=weight)
    p.add_factor(BETWEEN, cs, x, delta=d)
    return p, x


@pytest.mark.parametrize("weight", [1.0, 2.0])
def test_linear_gradients_match_closed_form(weight):
    B = 5
    solver = pt.Solver(**CONVERGED)
    z = torch.randn(B, 1, 2, device="cuda", requires_grad=True)
    d = torch.randn(2, device="cuda", requires_grad=True)             # broadcast: every factor
    c = torch.randn(B, 1, 2, device="cuda", requires_grad=True)
    x0 = torch.zeros(B, 1, 2, device="cuda", requires_grad=True)
    p, x = linear_problem(z, c, d, x0, weight, B)
    sol = solver(p)[x]
    w2 = weight * weight
    assert sol.shape == (B, 1, 2)
    torch.testing.assert_close(sol, (w2 * z + c - d) / (w2 + 1), atol=1e-5, rtol=0)
    a = torch.randn(B, 1, 2, device="cuda")
    (sol * a).sum().backward()
    torch.testing.assert_close(z.grad, w2 / (w2 + 1) * a, atol=1e-5, rtol=0)
    torch.testing.assert_close(c.grad, a / (w2 + 1), atol=1e-5, rtol=0)
    torch.testing.assert_close(d.grad, -(a / (w2 + 1)).sum((0, 1)), atol=1e-5, rtol=0)
    assert x0.grad is None or torch.count_nonzero(x0.grad) == 0   # no influence
    assert str(solver.backward_summary.status).endswith("Ok")


def test_weight_gradients_match_closed_form():
    """x* = (w² z + c - d) / (w² + 1): dL/dw = a · 2w (z - c + d) / (w² + 1)², per instance."""
    B = 4
    w = (torch.rand(B, 1, device="cuda") + 0.5).requires_grad_(True)
    z, c, d = (torch.randn(B, 1, 2, device="cuda") for _ in range(3))
    p, x = linear_problem(z, c, d, weight=w, batch_size=B)
    sol = pt.Solver(**CONVERGED)(p)[x]
    a = torch.randn(B, 1, 2, device="cuda")
    (sol * a).sum().backward()
    w2 = w.detach()[:, :, None] ** 2
    expected = (a * 2 * w.detach()[:, :, None] * (z - c + d) / (w2 + 1) ** 2).sum(-1)
    torch.testing.assert_close(w.grad, expected, atol=1e-5, rtol=0)


def test_single_problem_has_no_batch_dimension():
    p, x = linear_problem(torch.ones(1, 2), torch.zeros(1, 2), torch.zeros(1, 2))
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
        p.add_factor(BETWEEN, x[1:], x[:-1], delta=0.0, weight=0.5)
    p.add_factor(PRIOR, x[-1], target=goal)
    p.add_factor(PRIOR, x[1:], target=0.0, weight=0.1)       # a second set of the same factor
    return p, x


def test_mixed_batch_matches_individual_solves():
    lengths, smooth = [3, 5, 3, 8], [True, True, False, True]
    starts = [torch.randn(2, device="cuda", requires_grad=True) for _ in lengths]
    goals = [torch.randn(2, device="cuda", requires_grad=True) for _ in lengths]
    weights = [torch.randn(n + 1, 2, device="cuda") for n in lengths]
    batch = pt.Problem.batch([chain(n, s, g, m)[0]
                              for n, s, g, m in zip(lengths, starts, goals, smooth)])
    sol = pt.Solver(**CONVERGED)(batch)
    parts = sol.split("x")
    assert [t.shape[0] for t in parts] == [n + 1 for n in lengths]
    padded, mask = sol.padded("x")
    assert padded.shape == (4, 9, 2) and mask.sum(1).tolist() == [n + 1 for n in lengths]
    assert torch.equal(sol["x"], padded)
    sum((t * w).sum() for t, w in zip(parts, weights)).backward()
    for n, s, g, m, w, t in zip(lengths, starts, goals, smooth, weights, parts):
        s1, g1 = s.detach().requires_grad_(True), g.detach().requires_grad_(True)
        p, x = chain(n, s1, g1, m)
        alone = pt.Solver(**CONVERGED)(p)[x]
        torch.testing.assert_close(t, alone, atol=1e-4, rtol=0)
        (alone * w).sum().backward()
        torch.testing.assert_close(s.grad, s1.grad, atol=1e-4, rtol=0)
        torch.testing.assert_close(g.grad, g1.grad, atol=1e-4, rtol=0)


def test_per_instance_counts_and_identity_padding():
    """Counts per instance: values padded to the largest count; group states pad with the
    identity."""
    lengths = torch.tensor([3, 5, 2])
    B = len(lengths)
    p = pt.Problem(batch_size=B)
    x = p.add_state(pt.SE3, lengths, init=pt.SE3.identity(B, 5, device="cuda"), fixed=0)
    target = pt.SE3.exp(0.3 * torch.randn(B, 5, 6, device="cuda"))
    p.add_factor(POSE_PRIOR, x[1:], target=target[:, 1:])
    sol = pt.Solver(**CONVERGED)(p)
    out, mask = sol[x], sol.mask(x)
    assert out.shape == (B, 5) and mask.sum(1).tolist() == lengths.tolist()
    eye = torch.eye(4, device="cuda")
    assert torch.equal(out.matrix()[~mask], eye.expand(int((~mask).sum()), 4, 4))
    for b, n in enumerate(lengths.tolist()):
        torch.testing.assert_close(out[b, 1:n].matrix(), target[b, 1:n].matrix(), atol=1e-4,
                                   rtol=0)


def test_factor_count_per_instance():
    """K correspondences of one pose per scene, K per instance, data padded."""

    class PointToPoint(pt.Factor):
        def residual(self, pose: pt.SE3, target: pt.Data(3), source: pt.Data(3)):
            return pose.act(source) - target

    K = torch.tensor([20, 50, 35])
    T = pt.SE3.exp(0.5 * torch.randn(3, 6, device="cuda"))
    q = torch.randn(3, 60, 3, device="cuda")
    target = T[:, None].act(q)
    target[0, 20:] = 100.0                   # padding past an instance's count is ignored
    p = pt.Problem(batch_size=3)
    pose = p.add_state(pt.SE3, 1)
    p.add_factor(PointToPoint(), pose, target=target, source=q, count=K)
    torch.testing.assert_close(pt.Solver(**CONVERGED)(p)[pose][:, 0].matrix(), T.matrix(),
                               atol=1e-4, rtol=0)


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
    p = pt.Problem(batch_size=2)
    x = p.add_state(pt.Vector(2), 2, init=torch.tensor([[[0.0, 0.0], [5.0, 5.0]]] * 2),
                    fixed=torch.tensor([[True, True], [True, False]]))
    p.add_factor(BETWEEN, x[1], x[0], delta=torch.tensor([1.0, 1.0]))
    out = pt.Solver()(p)[x]
    torch.testing.assert_close(out[0, 1], torch.tensor([5.0, 5.0], device="cuda"))
    torch.testing.assert_close(out[1, 1], torch.tensor([1.0, 1.0], device="cuda"), atol=1e-5,
                               rtol=0)


# ------------------------------------------------------------------------------------------------
# Nonlinear factors and groups: finite differences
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
    """θ x - z1 and x - z2 disagree at x* = (θ z1 + z2) / (θ² + 1): linear in x, so H is
    exact, and the Jacobian term makes dL/dθ exact."""
    factor = ScaledPrior().cuda()
    z1, z2 = torch.tensor([1.0, -2.0], device="cuda"), torch.tensor([3.0, 0.5], device="cuda")
    a = torch.tensor([0.7, -1.1], device="cuda")
    t = factor.theta.detach()
    exact = (a * (z1 * (t * t + 1) - (t * z1 + z2) * 2 * t) / (t * t + 1) ** 2).sum()
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1)
    p.add_factor(factor, x, z=z1)
    p.add_factor(PRIOR, x, target=z2)
    (pt.Solver(**CONVERGED)(p)[x][0] * a).sum().backward()
    assert abs(factor.theta.grad.item() - exact.item()) < 1e-4


GROUPS = [pt.SO2, pt.SE2, pt.Sim2, pt.SO3, pt.SE3, pt.Sim3]


def group_factors(G):
    """A prior and a between on G (cached per group: one setup)."""
    if G not in _GROUP_FACTORS:
        class GPrior(pt.Factor):
            def residual(self, x, target):
                return x.minus(target)

        class GBetween(pt.Factor):
            def residual(self, a, b, delta):
                return (delta * a.between(b)).log()
        GPrior.residual.__annotations__ = {"x": G, "target": pt.Data(G)}
        GBetween.residual.__annotations__ = {"a": G, "b": G, "delta": pt.Data(G)}
        _GROUP_FACTORS[G] = (GPrior(), GBetween())
    return _GROUP_FACTORS[G]


_GROUP_FACTORS = {}


@pytest.mark.parametrize("G", GROUPS)
def test_group_data_and_fixed_state_gradients_match_finite_differences(G):
    """A fixed anchor A, a free state tied to it by a between and pulled by a weak prior to B
    (consistent at A: zero residual, exact gradients): dL/dA and dL/dB along X Exp(εd) equal
    central differences."""
    torch.manual_seed(5)
    prior, between = group_factors(G)
    A, D = (G.exp(0.4 * torch.randn(1, G.tangent_size, device="cuda")) for _ in range(2))
    B = A * D.inv()                                        # Log(D A⁻¹ B) = 0
    W = torch.randn(1, G._k, G._k, device="cuda")
    solver = pt.Solver(**CONVERGED)

    def loss(anchor, target):
        p = pt.Problem()
        a = p.add_state(G, 1, init=anchor, fixed=0)
        x = p.add_state(G, 1, init=B)
        p.add_factor(between, a, x, delta=D)
        p.add_factor(prior, x, target=target, weight=0.3)
        return (solver(p)[x].matrix() * W).sum()

    anchor = A.matrix().clone().requires_grad_(True)
    target = B.matrix().clone().requires_grad_(True)
    loss(G(anchor), G(target)).backward()
    for value, grad in ((A, anchor.grad), (B, target.grad)):
        d = torch.randn(1, G.tangent_size, device="cuda")
        analytic = (grad * (value.matrix() @ G._hat(d))).sum().item()
        eps = 1e-2
        with torch.no_grad():
            moved = [value.plus(s * eps * d) for s in (1, -1)]
            if value is A:
                fd = (loss(moved[0], B) - loss(moved[1], B)).item() / (2 * eps)
            else:
                fd = (loss(A, moved[0]) - loss(A, moved[1])).item() / (2 * eps)
        assert abs(analytic - fd) < 2e-2 * max(1.0, abs(fd)), (G.name, analytic, fd)


def test_pose_graph_gradient_is_exact_at_zero_residual():
    N = 6
    X = pt.SE3.exp(0.3 * torch.randn(N, 6, device="cuda"))
    ia, ib = list(range(N)), [(i + 1) % N for i in range(N)]
    D0 = X[ib].inv() * X[ia]
    W = torch.randn(N, 4, 4, device="cuda")
    solver = pt.Solver(**CONVERGED)

    def loss(eps):
        p = pt.Problem()
        x = p.add_state(pt.SE3, N, init=X, fixed=0)
        p.add_factor(POSE_BETWEEN, x[ia], x[ib], delta=D0 * pt.SE3.exp(eps))
        return (solver(p)[x].matrix() * W).sum()

    eps = torch.zeros(N, 6, device="cuda", requires_grad=True)
    loss(eps).backward()
    fd = torch.zeros(N, 6, device="cuda")
    with torch.no_grad():
        for i in range(N):
            for j in range(6):
                e = torch.zeros(N, 6, device="cuda")
                e[i, j] = 1e-2
                fd[i, j] = (loss(e) - loss(-e)) / 2e-2
    assert ((eps.grad - fd).norm() / fd.norm()).item() < 1e-3


class AX(pt.Factor):
    def residual(self, a: pt.Vector(1), x: pt.Vector(1)):
        return a * x - 1


def test_fixed_state_gradient_includes_its_effect_on_the_jacobian():
    """r = [a x - 1, x]: x* = a / (a² + 1), dx*/da = (1 - a²) / (a² + 1)² (0 at a = 1)."""
    class XPrior(pt.Factor):
        def residual(self, x: pt.Vector(1)):
            return x

    xprior = XPrior()
    for a0 in (1.0, 2.0):
        a = torch.tensor([[a0]], device="cuda", requires_grad=True)
        p = pt.Problem()
        A = p.add_state(pt.Vector(1), 1, init=a, fixed=0)
        x = p.add_state(pt.Vector(1), 1)
        p.add_factor(AX(), A, x)
        p.add_factor(xprior, x)
        pt.Solver(**CONVERGED)(p)[x].sum().backward()
        assert a.grad.item() == pytest.approx((1 - a0 ** 2) / (a0 ** 2 + 1) ** 2, abs=1e-4)


def test_fixed_state_in_the_solution_gets_its_output_gradient():
    a = torch.tensor([[3.0, 0.0]], device="cuda", requires_grad=True)
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 2, init=torch.cat([a, torch.zeros(1, 2, device="cuda")]),
                    fixed=0)
    p.add_factor(PRIOR, x[1], target=1.0)
    pt.Solver(**CONVERGED)(p)[x][0].sum().backward()
    assert a.grad.tolist() == [[1.0, 1.0]]


def test_a_second_solve_before_backward_keeps_the_first_gradient():
    """Two solves of one structure, then both backward: each gradient is that of its own solve
    (the buffers hold the second; the first is restored)."""
    solver = pt.Solver(**CONVERGED)
    zs = [torch.randn(1, 1, 2, device="cuda", requires_grad=True) for _ in range(2)]
    c = torch.randn(1, 1, 2, device="cuda")
    sols = []
    for z in zs:
        p, x = linear_problem(z, c, torch.zeros(2), weight=torch.tensor([[2.0]]), batch_size=1)
        sols.append(solver(p)[x])
    assert solver.num_structures == 1
    a = torch.randn(1, 1, 2, device="cuda")
    (sols[0] * a).sum().backward()
    (sols[1] * a).sum().backward()
    for z in zs:
        torch.testing.assert_close(z.grad, 4 / 5 * a, atol=1e-5, rtol=0)


# ------------------------------------------------------------------------------------------------
# Robust losses, bounds, constraints
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("by_name", [False, True])
@pytest.mark.parametrize("weight", [None, 1.5])
def test_robust_loss_gradient_is_exact_up_to_the_hessian(weight, by_name):
    """Cauchy prior to z_a (ρ = log(1 + s): ρ' = 1/(1+s), ρ'' = -ρ'²) and a plain prior to z_b.
    With the solve's Gauss-Newton H = ρ' w² I + I (it drops ρ'' < 0) and R = w (x - z_a):
    dL/dz_a = λᵀ (ρ' w² I + 2 ρ'' w⁴ d dᵀ), λ = a / (ρ' w² + 1), d = x* - z_a; and the weight's
    dL/dw = -λᵀ (2 ρ' w d + 2 ρ'' w³ |d|² d)."""
    za = torch.tensor([[2.0, -1.0]], device="cuda", requires_grad=True)
    w = None if weight is None else torch.tensor([weight], device="cuda", requires_grad=True)
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1)
    loss = dict(loss="cauchy", loss_scale=1.0) if by_name else dict(
        loss=pycunls.CauchyLossFunctionBatch(1.0, 1.0))
    p.add_factor(PRIOR, x, target=za, weight=w, **loss)
    p.add_factor(PRIOR, x, target=torch.tensor([[0.0, 0.5]]))
    sol = pt.Solver(**CONVERGED)(p)[x][0]
    a = torch.tensor([0.7, -1.3], device="cuda")
    (sol * a).sum().backward()
    ww = 1.0 if weight is None else weight
    d = (sol - za[0]).detach()
    s = ww * ww * (d * d).sum()
    rho1, rho2 = 1 / (1 + s), -1 / (1 + s) ** 2
    lam = a / (rho1 * ww * ww + 1)
    expected = rho1 * ww * ww * lam + 2 * rho2 * ww ** 4 * (d @ lam) * d
    torch.testing.assert_close(za.grad[0], expected, atol=1e-4, rtol=0)
    if w is not None:
        dw = -(lam @ (2 * rho1 * ww * d + 2 * rho2 * ww ** 3 * (d * d).sum() * d))
        torch.testing.assert_close(w.grad[0], dw, atol=1e-4, rtol=0)


def test_losses_by_name_share_one_setup():
    solver = pt.Solver()
    for _ in range(2):
        p = pt.Problem()
        x = p.add_state(pt.Vector(2), 1)
        p.add_factor(PRIOR, x, target=1.0, loss="huber", loss_scale=0.5)
        solver(p)
    assert solver.num_structures == 1
    with pytest.raises(ValueError, match="cauchy"):
        p.add_factor(PRIOR, x, target=1.0, loss="cauchi")


def test_active_bounds_have_zero_sensitivity():
    z = torch.tensor([2.0, 0.5], device="cuda", requires_grad=True)
    p = pt.Problem(batch_size=3)
    x = p.add_state(pt.Vector(2), 1, bounds=(-1.0, 1.0))
    p.add_factor(PRIOR, x, target=z[None, None])
    sol = pt.Solver()(p)[x][:, 0]
    torch.testing.assert_close(sol, torch.tensor([[1.0, 0.5]] * 3, device="cuda"), atol=1e-4,
                               rtol=0)
    (sol * torch.tensor([0.7, -1.3], device="cuda")).sum().backward()
    torch.testing.assert_close(z.grad, torch.tensor([0.0, -3 * 1.3], device="cuda"), atol=1e-4,
                               rtol=0)


class Plane(pt.Factor):
    def residual(self, x: pt.Vector(2), offset):
        return (x.sum(-1) - offset)[:, None]


def test_equality_constraint_matches_kkt():
    """x pulled to z under x₀ + x₁ = b: dL/dz = (I - aaᵀ/2) w, dL/db = aᵀw / 2 (a = (1, 1))."""
    z = torch.tensor([[2.0, 0.5]], device="cuda", requires_grad=True)
    b = torch.tensor([1.0], device="cuda", requires_grad=True)
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1)
    p.add_factor(PRIOR, x, target=z)
    p.add_constraint(Plane(), x, offset=b)
    sol = pt.Solver(constraint_tolerance=1e-6)(p)[x][0]
    torch.testing.assert_close(sol, torch.tensor([1.25, -0.25], device="cuda"), atol=1e-3,
                               rtol=0)
    w = torch.tensor([0.7, -1.3], device="cuda")
    (sol * w).sum().backward()
    aw = w.sum()
    torch.testing.assert_close(z.grad[0], w - aw / 2, atol=2e-2, rtol=0)
    torch.testing.assert_close(b.grad, (aw / 2).reshape(1), atol=2e-2, rtol=0)


def test_bounds_are_reloaded_for_a_reused_structure():
    class P1(pt.Factor):
        def residual(self, x: pt.Vector(1), target: pt.Data(1)):
            return x - target

    solver, out, factor = pt.Solver(**CONVERGED), [], P1()
    for upper in (1.0, 3.0):
        p = pt.Problem()
        x = p.add_state(pt.Vector(1), 1, bounds=(torch.tensor([-10.0]), torch.tensor([upper])))
        p.add_factor(factor, x, target=2.0)
        out.append(solver(p)[x].item())
    assert solver.num_structures == 1
    assert out == pytest.approx([1.0, 2.0], abs=1e-3)


# ------------------------------------------------------------------------------------------------
# The solver in models: recording, torch.compile, CUDA graphs
# ------------------------------------------------------------------------------------------------

def test_recorded_evaluation_matches_direct():
    outs = []
    for record in (False, True):
        solver = pt.Solver(record=record)
        z = torch.arange(8.0, device="cuda").reshape(4, 1, 2)
        for _ in range(3):
            p, x = linear_problem(z, torch.ones(4, 1, 2), torch.zeros(1, 1, 2), batch_size=4)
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
    names = dict(Model().named_modules())
    assert isinstance(names["solver"], pt.Solver)
    assert set(dict(Model().named_parameters())) == {"head.weight", "head.bias"}


def test_torch_compile_matches_eager():
    model = Model().cuda()
    goal = torch.randn(4, 1, 2, device="cuda")
    eager = model(goal)
    eager.backward()
    g_eager = model.head.weight.grad.clone()
    model.head.weight.grad = None
    compiled = torch.compile(model)(goal)
    compiled.backward()
    torch.testing.assert_close(compiled, eager, atol=1e-6, rtol=0)
    torch.testing.assert_close(model.head.weight.grad, g_eager, atol=1e-6, rtol=0)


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
    torch.testing.assert_close(model.head.weight.grad, ref, atol=1e-6, rtol=0)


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


# ------------------------------------------------------------------------------------------------
# ManifoldParameter
# ------------------------------------------------------------------------------------------------

def _rotation_fit(steps, optimizer_class, rebase=True, **kwargs):
    """Fits a rotation to point correspondences with a torch.optim optimizer."""
    truth = pt.SO3.from_rotvec(torch.tensor([0.5, -1.0, 2.0], device="cuda"))
    points = torch.randn(64, 3, device="cuda")
    observed = truth.act(points)
    R = pt.ManifoldParameter(pt.SO3.identity(device="cuda"), rebase=rebase)
    opt = optimizer_class(R.parameters(), **kwargs)

    def closure():
        opt.zero_grad()
        loss = (R.value.act(points) - observed).square().sum()
        loss.backward()
        return loss

    for _ in range(steps):
        opt.step(closure)
        if rebase:
            assert torch.count_nonzero(R.delta) == 0
    return R, truth


@pytest.mark.parametrize("optimizer, kwargs, steps", [
    (torch.optim.SGD, dict(lr=2e-3), 200),
    (torch.optim.Adam, dict(lr=0.05), 300),
    (torch.optim.Adam, dict(lr=0.05, foreach=True), 300),
    (torch.optim.Adam, dict(lr=0.05, fused=True), 300),
    (torch.optim.LBFGS, dict(lr=1.0, max_iter=20), 5),
])
def test_manifold_parameter_trains_with_torch_optim(optimizer, kwargs, steps):
    R, truth = _rotation_fit(steps, optimizer, **kwargs)
    torch.testing.assert_close(R.value.matrix(), truth.matrix(), atol=2e-3, rtol=0)
    eye = torch.eye(3, device="cuda")
    torch.testing.assert_close(R.value.matrix() @ R.value.matrix().T, eye, atol=1e-5, rtol=0)


def test_manifold_parameter_without_rebase_keeps_its_base():
    R, truth = _rotation_fit(300, torch.optim.Adam, rebase=False, lr=0.05)
    assert torch.equal(R.base, torch.eye(3, device="cuda"))
    assert torch.count_nonzero(R.delta) > 0
    torch.testing.assert_close(R.value.matrix(), truth.matrix(), atol=2e-3, rtol=0)


def test_manifold_parameter_is_left_alone_by_other_optimizers():
    R = pt.ManifoldParameter(pt.SE3.identity(device="cuda"))
    other = torch.nn.Parameter(torch.zeros(3, device="cuda"))
    opt = torch.optim.SGD([other], lr=0.1)
    R.delta.data.fill_(0.1)
    other.grad = torch.ones(3, device="cuda")
    opt.step()
    assert torch.count_nonzero(R.delta) == 6        # not rebased by an optimizer it is not in
    R.rebase()
    assert torch.count_nonzero(R.delta) == 0
    state = R.state_dict()
    copy = pt.ManifoldParameter(pt.SE3.identity(device="cuda"))
    copy.load_state_dict(state)
    torch.testing.assert_close(copy.value.matrix(), R.value.matrix())


def test_manifold_parameter_trains_through_a_solve():
    """A learned anchor (a fixed state's value) and a learned measurement (group data) get
    gradients through the solve; Adam brings the solution to the goal."""
    goal = pt.SE3.exp(torch.tensor([0.2, -0.1, 0.3, 1.0, 0.5, -0.2], device="cuda"))
    anchor = pt.ManifoldParameter(pt.SE3.identity(device="cuda"))
    step = pt.ManifoldParameter(pt.SE3.identity(device="cuda"))
    solver = pt.Solver(**CONVERGED)
    opt = torch.optim.Adam(list(anchor.parameters()) + list(step.parameters()), lr=0.05)
    for _ in range(300):
        p = pt.Problem()
        x = p.add_state(pt.SE3, 2, init=pt.SE3.stack([anchor.value, anchor.value]), fixed=0)
        p.add_factor(POSE_BETWEEN, x[0], x[1], delta=step.value.inv())
        loss = solver(p)[x][1].minus(goal).square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 1e-4


# ------------------------------------------------------------------------------------------------
# Errors
# ------------------------------------------------------------------------------------------------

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
        p.add_factor(PRIOR, x[1])
    with pytest.raises(TypeError, match="did you mean 'target'"):
        p.add_factor(PRIOR, x[1], targte=0.0)
    with pytest.raises(ValueError, match="every slot needs 3"):
        p.add_factor(PRIOR, x[[0, 1]], target=torch.zeros(3, 2))
    with pytest.raises(ValueError, match="not of this problem"):
        q = pt.Problem()
        p.add_factor(PRIOR, q.add_state(pt.Vector(2), 1), target=0.0)
    with pytest.raises(TypeError, match="pycunls.torch.Factor"):
        p.add_factor(pycunls.PriorVectorFactorBatch, x[1], target=0.0)
    with pytest.raises(TypeError, match="new manifolds are added in C\\+\\+"):
        p.add_state("quaternion", 1)
    with pytest.raises(ValueError, match="SQP and RANSAC have no backward"):
        pt.Solver("sqp")
    with pytest.raises(TypeError, match="expected SE3"):
        q = pt.Problem()
        s = q.add_state(pt.SE3, 1)
        q.add_factor(POSE_PRIOR, s, target=pt.SO3.identity())
    q = pt.Problem()
    s = q.add_state(pt.SE3, 1)
    q.add_factor(PRIOR, s, target=0.0)
    with pytest.raises(TypeError, match="connected to"):
        pt.Solver()(q)

    class ReturnsGroup(pt.Factor):
        def residual(self, x: pt.SE3):
            return x

    q = pt.Problem()
    q.add_factor(ReturnsGroup(), q.add_state(pt.SE3, 1))
    with pytest.raises(TypeError, match="return its log"):
        pt.Solver()(q)


def test_a_graph_break_in_a_residual_warns():
    class Breaks(pt.Factor):
        def residual(self, x: pt.Vector(2), target: pt.Data(2)):
            if float(x.sum()) > 1e9:            # a Python branch on a value: a graph break
                return x
            return x - target

    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1)
    p.add_factor(Breaks(), x, target=1.0)
    with pytest.warns(UserWarning, match="does not compile into one graph"):
        out = pt.Solver(**CONVERGED)(p)[x]
    torch.testing.assert_close(out, torch.ones(1, 2, device="cuda"), atol=1e-5, rtol=0)


class DataFirst(pt.Factor):
    """Data declared before the state: arguments bind by declaration, not states first."""

    def residual(self, target: pt.Data(1), x: pt.Vector(1)):
        return x - 2 * target


def test_arguments_bind_in_declared_order():
    p = pt.Problem()
    x = p.add_state(pt.Vector(1), 1, init=1.0)
    p.add_factor(DataFirst(), x, target=torch.tensor([[2.0]]))
    assert pt.Solver(**CONVERGED)(p)[x].item() == pytest.approx(4.0, abs=1e-4)


def test_data_defaults_and_int_data():
    class Offset(pt.Factor):
        def residual(self, x: pt.Vector(2), table: pt.Data(4, 2),
                     row: pt.Data(dtype=torch.int32) = 1, scale: pt.Data() = 2.0):
            picked = table[torch.arange(len(row), device=row.device), row.long()]
            return x - scale[:, None] * picked

    table = torch.tensor([[0.0, 0.0], [1.0, -1.0], [2.0, 2.0], [3.0, 3.0]])
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1)
    p.add_factor(Offset(), x, table=table)
    torch.testing.assert_close(pt.Solver(**CONVERGED)(p)[x][0],
                               torch.tensor([2.0, -2.0], device="cuda"), atol=1e-5, rtol=0)


def test_solution_of_a_float64_default_dtype():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        p, x = linear_problem(torch.ones(1, 2), torch.zeros(1, 2), torch.zeros(1, 2))
        out = pt.Solver(**CONVERGED)(p)[x]
    finally:
        torch.set_default_dtype(previous)
    torch.testing.assert_close(out, torch.full((1, 2), 0.5, device="cuda"), atol=1e-5, rtol=0)


@pytest.mark.parametrize("angle", [math.pi - 0.1, math.pi - 1e-4, math.pi])
def test_solves_near_a_half_turn(angle):
    target = pt.SO3.from_rotvec(torch.tensor([angle, 0.0, 0.0], device="cuda"))
    prior = group_factors(pt.SO3)[0]
    p = pt.Problem()
    x = p.add_state(pt.SO3, 1, init=pt.SO3.from_rotvec(torch.tensor([[2.5, 0.3, 0.0]])))
    p.add_factor(prior, x, target=target)
    torch.testing.assert_close(pt.Solver(**CONVERGED)(p)[x][0].matrix(), target.matrix(),
                               atol=1e-4, rtol=0)


# ------------------------------------------------------------------------------------------------
# Regressions (review of the rewrite)
# ------------------------------------------------------------------------------------------------

class Moded(pt.Factor):
    """x - (target + offset) in training mode, x - (target + offset + 3 * scale) in eval mode."""

    def __init__(self):
        super().__init__()
        self.scale = 1.0
        self.offset = torch.nn.Parameter(torch.zeros(2))

    def residual(self, x: pt.Vector(2), target: pt.Data(2)):
        shift = 0.0 if self.training else 3.0 * self.scale
        return x - target - self.offset - shift


def test_recorded_evaluations_follow_module_changes():
    """A reused structure replays recorded CUDA graphs: a changed mode, attribute or replaced
    parameter must be recorded again, not replayed."""
    factor, solver = Moded().cuda(), pt.Solver(**CONVERGED)

    def solve():
        p = pt.Problem()
        x = p.add_state(pt.Vector(2), 1)
        p.add_factor(factor, x, target=1.0)
        return solver(p)[x][0]

    for _ in range(3):                                   # set up, record, replay
        torch.testing.assert_close(solve(), torch.ones(2, device="cuda"), atol=1e-4, rtol=0)
    factor.eval()
    torch.testing.assert_close(solve(), torch.full((2,), 4.0, device="cuda"), atol=1e-4, rtol=0)
    factor.scale = 10.0
    torch.testing.assert_close(solve(), torch.full((2,), 31.0, device="cuda"), atol=1e-3,
                               rtol=0)
    factor.train()
    factor.offset.data = torch.full((2,), 5.0, device="cuda")      # a new tensor
    torch.testing.assert_close(solve(), torch.full((2,), 6.0, device="cuda"), atol=1e-4, rtol=0)
    with torch.no_grad():
        factor.offset.copy_(torch.full((2,), 7.0))                  # in place
    torch.testing.assert_close(solve(), torch.full((2,), 8.0, device="cuda"), atol=1e-4, rtol=0)
    assert solver.num_structures == 1


def test_a_second_solve_keeps_the_first_bounds_and_constraint_gradients():
    """Bounds and augmented-Lagrangian multipliers of a solve are those its backward pass
    uses, also after another solve of the same structure."""
    class P1(pt.Factor):
        def residual(self, x: pt.Vector(1), target: pt.Data(1)):
            return x - target

    prior, solver = P1(), pt.Solver(**CONVERGED)
    grads = []
    for second in (False, True):
        z = torch.tensor([[2.0]], device="cuda", requires_grad=True)
        p = pt.Problem()
        x = p.add_state(pt.Vector(1), 1, bounds=(torch.tensor([-10.0]), torch.tensor([1.0])))
        p.add_factor(prior, x, target=z)
        sol = solver(p)[x]
        if second:
            q = pt.Problem()
            y = q.add_state(pt.Vector(1), 1, bounds=(torch.tensor([-10.0]), torch.tensor([3.0])))
            q.add_factor(prior, y, target=2.0)
            solver(q)
        sol.sum().backward()
        grads.append(z.grad.item())
    assert grads == pytest.approx([0.0, 0.0], abs=1e-6)        # held at the bound: no effect

    plane, cgrads = Plane(), []
    for second in (False, True):
        z = torch.tensor([[2.0, 0.5]], device="cuda", requires_grad=True)
        b = torch.tensor([1.0], device="cuda", requires_grad=True)
        p = pt.Problem()
        x = p.add_state(pt.Vector(2), 1)
        p.add_factor(PRIOR, x, target=z)
        p.add_constraint(plane, x, offset=b)
        sol = solver(p)[x]
        if second:
            q = pt.Problem()
            y = q.add_state(pt.Vector(2), 1)
            q.add_factor(PRIOR, y, target=torch.tensor([[-3.0, 4.0]]))
            q.add_constraint(plane, y, offset=torch.tensor([-2.0]))
            solver(q)
        (sol * torch.tensor([0.7, -1.3], device="cuda")).sum().backward()
        cgrads.append(torch.cat([z.grad.reshape(-1), b.grad]))
    torch.testing.assert_close(cgrads[1], cgrads[0], atol=1e-4, rtol=0)


def test_cuda_graph_captures_a_step_with_per_instance_counts():
    counts = torch.tensor([2, 3, 1, 3])
    head = torch.nn.Linear(2, 2).cuda()
    solver = pt.Solver(iterations=5)
    goal = torch.randn(4, 1, 2, device="cuda")

    def step():
        p = pt.Problem(batch_size=4)
        x = p.add_state(pt.Vector(2), counts)
        p.add_factor(PRIOR, x, target=head(goal))
        out, mask = solver(p).padded(x)
        loss = (out.square().sum(-1) * mask).sum()
        loss.backward()
        return loss

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            head.zero_grad(set_to_none=False)
            step()
    torch.cuda.current_stream().wait_stream(side)
    ref = head.weight.grad.clone()
    graph = torch.cuda.CUDAGraph()
    head.zero_grad(set_to_none=False)
    with torch.cuda.graph(graph):
        step()
    head.zero_grad(set_to_none=False)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(head.weight.grad, ref, atol=1e-5, rtol=0)


def test_copies_of_a_manifold_parameter_rebase_and_stay_on_the_manifold():
    import copy
    original = pt.ManifoldParameter(pt.SO3.identity(device="cuda"))
    clone = copy.deepcopy(original)
    opt = torch.optim.SGD(clone.parameters(), lr=1e-2)
    target = pt.SO3.from_rotvec(torch.tensor([0.3, -0.2, 0.5], device="cuda"))
    for _ in range(3000):
        opt.zero_grad()
        clone.value.minus(target).square().sum().backward()
        opt.step()
        clone.delta.data.add_(1e-3)                  # keep rebasing nonzero steps
        opt.step()
    assert torch.count_nonzero(clone.delta) == 0
    R = clone.base
    torch.testing.assert_close(R @ R.T, torch.eye(3, device="cuda"), atol=2e-6, rtol=0)
    clone.auto_rebase = False                        # switched off after the first steps
    clone.delta.data.fill_(0.1)
    opt.step()
    assert torch.count_nonzero(clone.delta) == 3


def test_unannotated_integer_data_stays_integer():
    class Pick(pt.Factor):
        def residual(self, x: pt.Vector(2), table: pt.Data(4, 2), row):
            assert row.dtype == torch.int32
            return x - table[torch.arange(len(row), device=row.device), row.long()]

    table = torch.tensor([[0.0, 0.0], [1.0, -1.0], [2.0, 2.0], [3.0, 3.0]])
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1)
    p.add_factor(Pick(), x, table=table, row=torch.tensor([2]))
    torch.testing.assert_close(pt.Solver(**CONVERGED)(p)[x][0],
                               torch.tensor([2.0, 2.0], device="cuda"), atol=1e-5, rtol=0)


def test_default_solver_converges_tightly():
    """The differentiable layer's defaults stop at a stationary point (the C++ defaults stop at
    x = 0.999 for a target of 1 from 100)."""
    solver = pt.Solver()
    z = torch.ones(1, 2, device="cuda", requires_grad=True)
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1, init=torch.full((1, 2), 100.0))
    p.add_factor(PRIOR, x, target=z)
    sol = solver(p)[x]
    torch.testing.assert_close(sol, torch.ones(1, 2, device="cuda"), atol=1e-5, rtol=0)
    sol.sum().backward()
    torch.testing.assert_close(z.grad, torch.ones(1, 2, device="cuda"), atol=1e-5, rtol=0)


# ------------------------------------------------------------------------------------------------
# Failures, statuses and stale state
# ------------------------------------------------------------------------------------------------

class Linear(pt.Factor):
    """A (x + shift) - b, with a parameter every instance shares."""

    def __init__(self):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.zeros(2))

    def residual(self, x: pt.Vector(2), A: pt.Data(2, 2), b: pt.Data(2)):
        return (A @ (x + self.shift)[..., None])[..., 0] - b


@pytest.mark.parametrize("compile", [False, True])
@pytest.mark.parametrize("constraint", [False, True])
def test_a_singular_instance_does_not_affect_the_others(constraint, compile):
    """The middle instance has an infinite Jacobian: its gradients are zero, and the shared
    parameter gets the gradient of the others (x* = b - shift: -Σ a)."""
    factor = Linear().cuda()
    A = torch.eye(2, device="cuda").repeat(3, 1, 1, 1)
    A[1] *= float("inf")
    A[1].nan_to_num_(nan=float("inf"))
    b = torch.ones(3, 1, 2, device="cuda", requires_grad=True)
    p = pt.Problem(batch_size=3)
    x = p.add_state(pt.Vector(2), 1)
    if constraint:
        p.add_factor(PRIOR, x, target=0.0, weight=1e-3)
        p.add_constraint(factor, x, A=A, b=b)
    else:
        p.add_factor(factor, x, A=A, b=b)
    solver = pt.Solver(compile=compile, **CONVERGED)
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device="cuda")[:, None]
    (torch.nan_to_num(solver(p)[x]) * a).sum().backward()
    status = pycunls.BackwardStatus.SingularSystem
    assert solver.backward_summary.status == status
    assert solver.backward_summary.num_problems_by_status[int(status)] == 1
    expected = a * torch.tensor([1.0, 0.0, 1.0], device="cuda")[:, None, None]
    torch.testing.assert_close(b.grad, expected, atol=1e-2, rtol=0)
    torch.testing.assert_close(factor.shift.grad, -expected.sum((0, 1)), atol=2e-2, rtol=0)


def test_no_solved_instance_gives_zero_gradients():
    factor = Linear().cuda()
    b = torch.ones(1, 2, device="cuda", requires_grad=True)
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1)
    p.add_factor(factor, x, A=torch.full((2, 2), float("inf")), b=b)
    torch.nan_to_num(pt.Solver(**CONVERGED)(p)[x]).sum().backward()
    assert torch.equal(b.grad, torch.zeros_like(b))
    assert torch.equal(factor.shift.grad, torch.zeros_like(factor.shift))


def test_compiled_gradients_do_not_write_to_zeros_without_storage():
    """Inductor before PyTorch 2.14 may reuse a JVP's storage-less zeros as an output buffer (an
    illegal memory access, see `_compile_options`): it did for the second of these gradients,
    and only after the first."""
    test_group_data_and_fixed_state_gradients_match_finite_differences(pt.SE2)
    test_no_solved_instance_gives_zero_gradients()


def prior_solve(solver, target, factor=PRIOR, count=1, **kwargs):
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), count)
    p.add_factor(factor, x, target=target, **kwargs)
    return solver(p)[x]


def test_backward_summary_is_of_the_last_backward_pass():
    solver = pt.Solver(**CONVERGED)
    target = torch.ones(1, 2, device="cuda", requires_grad=True)
    first = prior_solve(solver, target)
    prior_solve(solver, torch.ones(3, 2), count=3)         # another structure
    assert solver.backward_summary is None
    first.sum().backward()
    assert solver.backward_summary.status == pycunls.BackwardStatus.Ok


@pytest.mark.parametrize("bounded", [False, True])
def test_backward_status_is_of_the_solve_differentiated(bounded):
    """Two solves of one structure, the second diverging (a NaN target): the first one's backward
    pass reports the first one's outcome, and the second one's its own."""
    solver = pt.Solver(**CONVERGED)

    def solve(value):
        target = torch.full((1, 2), value, device="cuda", requires_grad=True)
        p = pt.Problem()
        x = p.add_state(pt.Vector(2), 1, bounds=(-5.0, 5.0) if bounded else None)
        p.add_factor(PRIOR, x, target=target)
        return solver(p)[x], target

    first, target = solve(1.0)
    second, _ = solve(float("nan"))
    assert solver.num_structures == 1
    first.sum().backward()
    assert solver.backward_summary.status == pycunls.BackwardStatus.Ok
    torch.testing.assert_close(target.grad, torch.ones_like(target), atol=1e-5, rtol=0)
    second.sum().backward()
    assert solver.backward_summary.status == pycunls.BackwardStatus.NotConverged


def test_a_fixed_budget_does_not_report_convergence():
    solver = pt.Solver(iterations=5)
    target = torch.ones(1, 2, device="cuda", requires_grad=True)
    prior_solve(solver, target).sum().backward()
    assert solver.backward_summary.status == pycunls.BackwardStatus.NotDetermined


class Square(pt.Factor):
    fail = False

    def residual(self, x: pt.Vector(2), target: pt.Data(2)):
        if self.fail:
            raise RuntimeError("the residual failed")
        return x * x - target


def test_a_failed_solve_keeps_the_gradient_of_the_last_one():
    factor, solver = Square(), pt.Solver(compile=False, record=False, **CONVERGED)

    def solve(target):
        p = pt.Problem()
        x = p.add_state(pt.Vector(2), 1, init=1.5)
        p.add_factor(factor, x, target=target)
        return solver(p)[x]

    target = torch.tensor([[4.0, 9.0]], device="cuda", requires_grad=True)
    x = solve(target)
    factor.fail = True
    with pytest.raises(RuntimeError):
        solve(torch.full((1, 2), 100.0, device="cuda"))
    factor.fail = False
    x.sum().backward()                                     # x = √target: 1 / (2 x)
    torch.testing.assert_close(target.grad, torch.tensor([[1 / 4, 1 / 6]], device="cuda"),
                               atol=1e-4, rtol=0)


class Gain(pt.Factor):
    """gain x² - target: x* = sqrt(target / gain), dx*/dtarget = 1 / (2 gain x*)."""
    gain = 1.0

    def residual(self, x: pt.Vector(2), target: pt.Data(2)):
        return self.gain * x * x - target


def gain_solve(solver, factor, target):
    p = pt.Problem()
    x = p.add_state(pt.Vector(2), 1, init=1.5)
    p.add_factor(factor, x, target=target)
    return solver(p)[x]


@pytest.mark.parametrize("solve_again", [False, True])
@pytest.mark.parametrize("change", [lambda f: setattr(f, "gain", 4.0), lambda f: f.eval()])
def test_backward_rejects_a_factor_changed_since_the_solve(change, solve_again):
    factor, solver = Gain(), pt.Solver(**CONVERGED)
    target = torch.tensor([[4.0, 9.0]], device="cuda", requires_grad=True)
    x = gain_solve(solver, factor, target)
    change(factor)
    if solve_again:
        gain_solve(solver, factor, target.detach())
    with pytest.raises(RuntimeError, match="'Gain'.*changed between the solve.*Fix:"):
        x.sum().backward()
    factor.gain = 1.0                                      # as it was solved: the exact gradient
    factor.train()
    x = gain_solve(solver, factor, target)
    x.sum().backward()
    torch.testing.assert_close(target.grad, 0.5 / x.detach(), atol=1e-4, rtol=0)


def test_a_graph_replayed_before_backward_does_not_change_the_gradient():
    factor, solver = Gain(), pt.Solver(iterations=30)
    other = torch.tensor([[100.0, 400.0]], device="cuda", requires_grad=True)

    def step():
        other.grad.zero_()
        gain_solve(solver, factor, other).sum().backward()

    other.grad = torch.zeros_like(other)
    for _ in range(3):
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    target = torch.tensor([[4.0, 9.0]], device="cuda", requires_grad=True)
    x = gain_solve(solver, factor, target)
    graph.replay()
    x.sum().backward()
    assert solver.num_structures == 1
    torch.testing.assert_close(target.grad, 0.5 / x.detach(), atol=1e-4, rtol=0)
    graph.replay()                                         # the captured step still works
    torch.testing.assert_close(other.grad, 0.5 / other.detach().sqrt(), atol=1e-4, rtol=0)


def test_constraints_cannot_be_captured_bounds_can():
    def step(solver, constrained):
        p = pt.Problem()
        x = p.add_state(pt.Vector(2), 1, bounds=(-0.5, 0.5))
        p.add_factor(PRIOR, x, target=torch.ones(1, 2, device="cuda"))
        if constrained:
            p.add_constraint(PRIOR, x, target=torch.zeros(1, 2, device="cuda"))
        return solver(p)[x]

    for constrained in (False, True):
        solver, graph = pt.Solver(iterations=5), torch.cuda.CUDAGraph()
        for _ in range(3):
            step(solver, constrained)
        if constrained:
            with pytest.raises(ValueError, match="captured.*constraint batches.*Fix:"):
                with torch.cuda.graph(graph):
                    step(solver, constrained)
        else:
            with torch.cuda.graph(graph):
                out = step(solver, constrained)
            graph.replay()
            torch.testing.assert_close(out, torch.full((1, 2), 0.5, device="cuda"), atol=1e-3,
                                       rtol=0)


class Attributes(pt.Factor):
    shift = 0.0

    def __init__(self):
        super().__init__()
        self.register_buffer("W", torch.tensor([[1.0, 2.0], [0.0, 1.0]]))
        self._gain = 1.0
        self.offset = torch.zeros(2, device="cuda")        # a plain attribute, not a buffer

    def residual(self, x: pt.Vector(2), target: pt.Data(2)):
        return x - self._gain * (target @ self.W) - self.offset - self.shift


def test_recorded_evaluations_follow_layouts_private_tensor_and_class_attributes(monkeypatch):
    factor, solver = Attributes().cuda(), pt.Solver(**CONVERGED)

    def check(*expected):
        out = prior_solve(solver, torch.ones(1, 2), factor)
        torch.testing.assert_close(out, torch.tensor([expected], device="cuda"), atol=1e-4, rtol=0)

    for _ in range(3):                                     # set up, record, replay
        check(1.0, 3.0)
    factor.W = factor.W.T                                  # the same memory, other strides
    check(3.0, 1.0)
    factor._gain = 2.0
    check(6.0, 2.0)
    factor.offset = torch.full((2,), 10.0, device="cuda")
    check(16.0, 12.0)
    monkeypatch.setattr(Attributes, "shift", 1.0)          # of the class
    check(17.0, 13.0)
    assert solver.num_structures == 1


# ------------------------------------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------------------------------------

class Unannotated(pt.Factor):
    def residual(self, x: pt.Vector(2), target):
        return x - target


def test_float_data_after_integer_data_is_not_truncated():
    solver, factor = pt.Solver(**CONVERGED), Unannotated()
    prior_solve(solver, torch.ones(1, 2, dtype=torch.int32), factor)
    out = prior_solve(solver, torch.full((1, 2), 1.5), factor)
    torch.testing.assert_close(out, torch.full((1, 2), 1.5, device="cuda"), atol=1e-5, rtol=0)


@pytest.mark.parametrize("batched", [False, True])
def test_a_chain_of_one_state_has_no_between_factors(batched):
    lead = (2,) if batched else ()
    p = pt.Problem(batch_size=2 if batched else None)
    x = p.add_state(pt.Vector(2), 1)
    p.add_factor(PRIOR, x, target=1.0)
    p.add_factor(BETWEEN, x[1:], x[:-1], delta=torch.empty(lead + (0, 2)), weight=torch.empty(lead + (0,)))
    p.add_factor(Unannotated(), x[1:], target=torch.empty(lead + (0, 2)))
    out = pt.Solver(**CONVERGED)(p)[x]
    torch.testing.assert_close(out, torch.ones(lead + (1, 2), device="cuda"), atol=1e-5, rtol=0)


@pytest.mark.parametrize("factor", [PRIOR, Unannotated()])
@pytest.mark.parametrize("convert", [torch.as_tensor, np.asarray, lambda v: np.asarray(v).tolist()])
def test_arrays_and_lists_give_the_factor_count_like_tensors(factor, convert):
    target = [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]      # four factors on one state
    out = prior_solve(pt.Solver(**CONVERGED), convert(target), factor,
                      weight=convert([1.0, 1.0, 1.0, 1.0]))
    torch.testing.assert_close(out, torch.tensor([[1.5, 2.5]], device="cuda"), atol=1e-5, rtol=0)


def test_robust_loss_gradient_with_a_float64_default_dtype():
    target = torch.ones(1, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    torch.set_default_dtype(torch.float64)
    try:
        prior_solve(pt.Solver(**CONVERGED), target, loss="huber").sum().backward()
    finally:
        torch.set_default_dtype(torch.float32)
    torch.testing.assert_close(target.grad, torch.ones_like(target), atol=1e-4, rtol=0)


def test_an_annotation_that_does_not_evaluate_leaves_the_others():
    class DataOnly(pt.Factor):
        def residual(self, x: "pt.Vector(2)", target: "TypeCheckingOnly"):  # noqa: F821
            return x - target

    out = prior_solve(pt.Solver(**CONVERGED), torch.ones(1, 2), DataOnly())
    torch.testing.assert_close(out, torch.ones(1, 2, device="cuda"), atol=1e-5, rtol=0)

    class State(pt.Factor):
        def residual(self, x: "NotDefined", target: "pt.Data(2)"):  # noqa: F821
            return x - target

    with pytest.raises(TypeError, match="x: NotDefined.*did not evaluate"):
        prior_solve(pt.Solver(**CONVERGED), torch.ones(1, 2), State())


def test_an_articulation_without_dofs_is_rejected():
    identity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    topology = pycunls.ArticulationTopology(
        joint_type=[pycunls.ArticulationJointType.Fixed.value], joint_parent=[-1], joint_child=[0],
        joint_X_p=[identity], joint_X_c=[identity], joint_q_start=[0, 0], joint_qd_start=[0, 0],
        joint_axis=[])
    with pytest.raises(ValueError, match="no degrees of freedom.*Fix:"):
        pt.Articulation(topology)


def test_gradients_of_fixed_articulation_values_are_rejected_at_the_solve():
    identity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    topology = pycunls.ArticulationTopology(
        joint_type=[pycunls.ArticulationJointType.Revolute.value], joint_parent=[-1],
        joint_child=[0], joint_X_p=[identity], joint_X_c=[identity], joint_q_start=[0, 1],
        joint_qd_start=[0, 1], joint_axis=[[0.0, 0.0, 1.0]])

    class Difference(pt.Factor):
        def residual(self, a: pt.Articulation, b: pt.Articulation):
            return b.joint_q - a.joint_q - 0.25

    difference, solver = Difference(), pt.Solver(**CONVERGED)

    def solve(init):
        p = pt.Problem()
        q = p.add_state(pt.Articulation(topology, limits=False), 2, init=init, fixed=0)
        p.add_factor(difference, q[0], q[1])
        return solver(p)[q]

    init = torch.tensor([[0.5], [0.0]], device="cuda", requires_grad=True)
    with pytest.raises(NotImplementedError, match="no gradient.*Fix:"):
        solve(init)
    expected = torch.tensor([[0.5], [0.75]], device="cuda")
    for out in (solve(init.detach()), torch.no_grad()(solve)(init)):
        torch.testing.assert_close(out.joint_q, expected, atol=1e-4, rtol=0)


def test_gradient_views_are_not_larger_than_their_buffers():
    states = torch.zeros(4, 2, device="cuda")
    batch = pycunls.VectorStateBatch2(states, 4)
    batch.set_num_active_states(2)
    problem, stream = pycunls.Problem(), pycunls.CudaStream()
    problem.add_state_batch(batch)
    gradient = pycunls.SolutionGradient(pycunls.LevenbergMarquardtMinimizer())
    gradient.initialize(stream, problem)
    assert torch.from_dlpack(gradient.solution_cotangents(0)).shape == (2, 2)
    batch.set_num_active_states(4)
    for view in (gradient.solution_cotangents, gradient.adjoints,
                 gradient.constant_state_gradients):
        with pytest.raises(ValueError, match="sizes.*changed.*Fix:"):
            view(0)
