# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pycunls.torch with articulated robots: pt.Articulation states and the kinematic built-ins
(link targets, posture) with differentiable data."""

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("needs a CUDA device", allow_module_level=True)

import pycunls  # noqa: E402
import pycunls.torch as pt  # noqa: E402

JT = pycunls.ArticulationJointType
CONVERGED = dict(max_num_iterations=300, state_tolerance=1e-12, cost_tolerance=1e-14)


@pytest.fixture(autouse=True)
def _seeded():
    torch.manual_seed(0)


def arm(free_base: bool):
    """FREE base (or a fixed root), then revolute, BALL, revolute: every joint type."""
    first = [JT.Free.value] if free_base else [JT.Fixed.value]
    q0 = 7 if free_base else 0
    d0 = 6 if free_base else 0
    ident = [0, 0, 0, 0, 0, 0, 1]
    return pycunls.ArticulationTopology(
        joint_type=first + [JT.Revolute.value, JT.Ball.value, JT.Revolute.value],
        joint_parent=[-1, 0, 1, 2], joint_child=[0, 1, 2, 3],
        joint_X_p=ident + [0.0, 0, 0.3, 0, 0, 0, 1] + [0.5, 0, 0, 0, 0, 0, 1]
        + [0.4, 0, 0, 0, 0, 0, 1],
        joint_X_c=ident * 4,
        joint_q_start=[0, q0, q0 + 1, q0 + 5, q0 + 6],
        joint_qd_start=[0, d0, d0 + 1, d0 + 4, d0 + 5],
        joint_axis=[0.0] * (3 * d0) + [0, 0, 1] + [0.0] * 9 + [0, 1, 0])


def random_q(topology, n, scale=0.6):
    """Random joint_q: scalar coordinates and normalized quaternions."""
    kind = pt.Articulation(topology, limits=False)
    q = kind.identity(n, "cuda")
    return kind.plus(q, scale * torch.randn(n, topology.dof_count, device="cuda")) \
        .detach()


def normalized_quaternions(n, angle=0.4):
    """Rotations of up to about ``angle`` rad (residual rotations stay away from π, where Log
    is ambiguous)."""
    w = angle * torch.randn(n, 3, device="cuda")
    theta = w.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.cat([torch.sin(theta / 2) * w / theta, torch.cos(theta / 2)], -1)


def kinematic_case(name, topology, n):
    link = torch.randint(1, topology.link_count, (n,), device="cuda", dtype=torch.int32)
    w = lambda k: torch.rand(n, k, device="cuda") + 0.5           # noqa: E731
    return {
        "LinkPosition": {"link": link, "point": torch.randn(n, 3, device="cuda") * 0.2,
                         "target": torch.randn(n, 3, device="cuda"), "row_weight": w(3)},
        "LinkOrientation": {"link": link, "offset": normalized_quaternions(n),
                            "target": normalized_quaternions(n), "row_weight": w(3)},
        "LinkPose": {"link": link,
                     "offset": torch.cat([torch.randn(n, 3, device="cuda") * 0.2,
                                          normalized_quaternions(n)], -1),
                     "target": torch.cat([torch.randn(n, 3, device="cuda"),
                                          normalized_quaternions(n)], -1),
                     "row_weight": w(6)},
        "Posture": {"target": random_q(topology, n, 0.3), "row_weight": w(topology.dof_count)},
    }[name]


@pytest.mark.parametrize("free_base", [False, True])
@pytest.mark.parametrize("name", ["LinkPosition", "LinkOrientation", "LinkPose", "Posture"])
def test_reference_residuals_match_the_cpp_kernels(name, free_base):
    """Each kinematic built-in's PyTorch reference residual (its data gradients) equals its
    C++ kernel; the link factors' read the link pose from the state's cache."""
    topology, n = arm(free_base), 32
    factor = getattr(pt, name)(topology)
    kind = pt.Articulation(topology, limits=False)
    data = kinematic_case(name, topology, n)
    p = pt.Problem()
    q = p.add_state(kind, n, init=random_q(topology, n, 0.3))
    p.add_factor(factor, q, **data)
    solver = pt.Solver(max_num_iterations=1)
    solver(p)
    structure = solver._last.structure
    structure.load(p.values(), solver._stream.core)
    block = structure.factors[0]
    cpp = structure.raw_residuals(block)
    zeros = [torch.zeros(n, topology.dof_count, device="cuda")]
    states, _ = factor.reference_states(structure.factor_storage(block), [kind], zeros,
                                        block.data)
    ref = factor.reference()(*states, *block.data)
    torch.testing.assert_close(ref, cpp, atol=2e-5, rtol=1e-4)


def ik(topology, solver, targets, posture_target):
    """Reach a position and an orientation with the last link, near a posture."""
    kind = pt.Articulation(topology, limits=False)
    p = pt.Problem()
    q = p.add_state(kind, 1, init=posture_target[None].detach())
    last = topology.link_count - 1
    p.add_factor(pt.LinkPosition(topology), q, link=last, target=targets[0])
    p.add_factor(pt.LinkOrientation(topology), q, link=last, target=targets[1], row_weight=0.5)
    p.add_factor(pt.Posture(topology), q, target=posture_target, row_weight=0.3)
    return solver(p)[q][0]


def matrix_quaternion(R):
    """A rotation matrix's quaternion (x, y, z, w); the rotations here are far from π."""
    w = 0.5 * torch.sqrt(1 + R[0, 0] + R[1, 1] + R[2, 2])
    return torch.stack([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w),
                        (R[1, 0] - R[0, 1]) / (4 * w), w])


def last_link_pose(topology, q):
    """World pose of the last link at joint_q q, from the state's cache."""
    batch = pycunls.ArticulationStateBatch(topology, 1, apply_joint_limits=False)
    batch.set_num_active_states(1)
    stream = pycunls.CudaStream()
    batch.set_joint_q(q[None].contiguous(), 1, stream)
    torch.cuda.synchronize()
    offset = topology.link_pose_offset(topology.link_count - 1)
    X = torch.from_dlpack(batch.storage)[0, offset:offset + 12].reshape(3, 4).clone()
    return X[:, 3], matrix_quaternion(X[:, :3])


@pytest.mark.parametrize("free_base", [False, True])
def test_ik_gradients_match_finite_differences(free_base):
    """d(loss on the IK solution)/d(targets, posture): analytic against central differences.
    Consistent targets (those of the posture configuration: zero residual, so the
    Gauss-Newton gradient is exact); the loss reads joint_q, quaternions included."""
    topology = arm(free_base)
    solver = pt.Solver(**CONVERGED)
    posture = random_q(topology, 1, 0.3)[0]
    position, orientation = last_link_pose(topology, posture)
    w = torch.randn(topology.coord_count, device="cuda")

    def loss(pos, ori, post):
        return (ik(topology, solver, (pos, ori), post) * w).sum()

    inputs = [position.clone().requires_grad_(True), orientation.clone().requires_grad_(True),
              posture.clone().requires_grad_(True)]
    loss(*inputs).backward()
    eps = 1e-3
    for i, x in enumerate([position, orientation, posture]):
        for k in range(len(x)):
            if i == 2 and k not in topology.scalar_coord:      # quaternion coordinates of q*:
                continue                                       # off the manifold, skip
            e = torch.zeros_like(x)
            e[k] = eps
            plus = [position, orientation, posture]
            minus = list(plus)
            plus[i], minus[i] = x + e, x - e
            fd = (loss(*plus) - loss(*minus)).item() / (2 * eps)
            assert abs(inputs[i].grad[k].item() - fd) < 2e-2 * max(1.0, abs(fd)), (i, k, fd)


def test_row_weights_and_weights_are_learnable():
    """Per-row weights of a link target are data (a gradient), the factor weight a value."""
    topology = arm(False)
    kind = pt.Articulation(topology, limits=False)
    row = torch.tensor([1.0, 0.5, 2.0], device="cuda", requires_grad=True)
    weight = torch.tensor([0.8], device="cuda", requires_grad=True)
    p = pt.Problem()
    q = p.add_state(kind, 1)
    p.add_factor(pt.LinkPosition(topology), q, link=3, target=torch.tensor([0.6, 0.5, 0.4]),
                 row_weight=row, weight=weight)
    p.add_factor(pt.Posture(topology), q, target=kind.identity(1, "cuda")[0], row_weight=0.5)
    pt.Solver(**CONVERGED)(p)[q].sum().backward()
    assert torch.isfinite(row.grad).all() and row.grad.abs().sum() > 0
    assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0
