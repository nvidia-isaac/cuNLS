# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Factors written with the manifold API against the C++ factor kernels: the residuals and the
Jacobians (by autodiff through each state's ⊞) of the example factors and of priors and
betweens on every group equal the C++ ones. This checks the value types' conventions (Log, Exp,
⊞, the textbook similarity form, articulation link poses) against cuNLS's."""

import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover
    pytest.skip("needs a CUDA device", allow_module_level=True)

import pycunls  # noqa: E402
import pycunls.torch as pt  # noqa: E402

# A factor that does not compile into one graph runs silently slower: fail instead.
pytestmark = pytest.mark.filterwarnings("error:.*does not compile into one graph")
from pycunls.torch._evaluation import Linearizer  # noqa: E402
from pycunls.torch._factor import describe  # noqa: E402
from pycunls.torch._kinds import kind_of  # noqa: E402

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples" / "torch_factors.py"
if not EXAMPLES.is_file():  # pragma: no cover
    pytest.skip("source tree not available", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("torch_factors", EXAMPLES)
examples = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(examples)

JT = pycunls.ArticulationJointType


@pytest.fixture(autouse=True)
def _seeded():
    torch.manual_seed(0)


def pointer_table(storages, indices):
    """uint64 [n, slots]: the address of every factor's slot state."""
    columns = [s.data_ptr() + idx.long() * (s[0].numel() * 4) for s, idx in zip(storages, indices)]
    return torch.stack(columns, 1).contiguous().view(torch.uint64)


def compare(cpp, factor, kinds, storages, indices, data, atol=2e-5, rtol=1e-4):
    """The C++ batch ``cpp`` and the PyTorch ``factor`` at the same states (storage tensors per
    slot, rows ``indices``) agree in residuals and Jacobians."""
    n = len(indices[0])
    cpp.set_num_active_factors(n)
    m = cpp.residuals_size
    columns = sum(k.tangent for k in kinds)
    r = torch.empty(n, m, device="cuda")
    J = torch.empty(n, m, columns, device="cuda")
    assert cpp.evaluate_batch(r, J, pointer_table(storages, indices), pycunls.CudaStream())
    torch.cuda.synchronize()
    spec = describe(factor, kinds, data)
    lin = Linearizer(factor, spec, compile=False)
    rows = [s[i.long()] for s, i in zip(storages, indices)]
    r_pt, J_pt = lin.linearize(rows, data, [] if lin.reverse else lin.basis(n, "cuda"))
    torch.testing.assert_close(r_pt, r, atol=atol, rtol=rtol)
    torch.testing.assert_close(J_pt, J, atol=max(10 * atol, 1e-3), rtol=10 * rtol)


def group_factor(G, between: bool):
    """A prior (Log(target⁻¹ x)) or between (Log(δ a⁻¹ b); for SO(3) the C++ kernel's
    Log(aᵀ b δ)) on group G, written with the API."""
    if between and G is pt.SO3:
        class RotationBetween(pt.Factor):     # the C++ SO(3) between: Log(aᵀ b δ)
            def residual(self, a, b, delta):
                return (a.inv() * b * delta).log()
        RotationBetween.residual.__annotations__ = {"a": G, "b": G, "delta": pt.Data(G)}
        return RotationBetween()
    if between:
        class Between(pt.Factor):
            def residual(self, a, b, delta):
                return (delta * a.between(b)).log()
        Between.residual.__annotations__ = {"a": G, "b": G, "delta": pt.Data(G)}
        return Between()

    class Prior(pt.Factor):
        def residual(self, x, target):
            return x.minus(target)
    Prior.residual.__annotations__ = {"x": G, "target": pt.Data(G)}
    return Prior()


CPP = {
    "SO2": ("SO2PriorFactorBatch", "SO2BetweenFactorBatch"),
    "SE2": ("SE2PriorFactorBatch", "SE2BetweenFactorBatch"),
    "Sim2": ("Similarity2PriorFactorBatch", "Similarity2BetweenFactorBatch"),
    "SO3": ("SO3PriorFactorBatch", "SO3BetweenFactorBatch"),
    "SE3": ("SE3PriorFactorBatch", "SE3BetweenFactorBatch"),
    "Sim3": ("Similarity3PriorFactorBatch", "Similarity3BetweenFactorBatch"),
}


@pytest.mark.parametrize("between", [False, True])
@pytest.mark.parametrize("G", [pt.SO2, pt.SE2, pt.Sim2, pt.SO3, pt.SE3, pt.Sim3])
def test_group_priors_and_betweens_match_cpp(G, between):
    n = 64
    # Residuals of moderate size: the C++ Sim(3) inverse right Jacobian is a series that loses
    # accuracy far from the identity (~1% at |r| ~ 4).
    scale = 0.2 if G is pt.Sim3 else 0.5
    X = G.exp(scale * torch.randn(n, G.tangent_size, device="cuda"))
    meas = (X.inv() * G.exp(scale * torch.randn(n, G.tangent_size, device="cuda"))).matrix()
    storage = G._storage_from_matrix(X.matrix()).contiguous()     # the C++ layout
    meas_cpp = G._storage_from_matrix(meas).contiguous()
    cpp = getattr(pycunls, CPP[G.name][int(between)])(meas_cpp, n)
    idx = torch.arange(n, device="cuda", dtype=torch.int32)
    kind = kind_of(G)
    if between:
        other = torch.roll(idx, 1)
        compare(cpp, group_factor(G, True), [kind, kind], [storage, storage], [idx, other],
                [meas])
    else:
        compare(cpp, group_factor(G, False), [kind], [storage], [idx], [meas])


def test_vector_prior_matches_cpp():
    n = 32
    x = torch.randn(n, 3, device="cuda")
    target = torch.randn(n, 3, device="cuda")
    cpp = pycunls.PriorVectorFactorBatch(target, n, dim=3)
    compare(cpp, examples.VectorPrior(), [pt.Vector(3)], [x],
            [torch.arange(n, device="cuda", dtype=torch.int32)], [target])


def test_pose_between_matches_cpp():
    n = 32
    X = pt.SE3.exp(0.5 * torch.randn(n, 6, device="cuda"))
    delta = pt.SE3.exp(0.5 * torch.randn(n, 6, device="cuda")).matrix().contiguous()
    idx = torch.arange(n, device="cuda", dtype=torch.int32)
    compare(pycunls.SE3BetweenFactorBatch(delta, n), examples.PoseBetween(),
            [kind_of(pt.SE3)] * 2, [X.matrix().contiguous()] * 2, [idx, torch.roll(idx, 3)],
            [delta])


def test_point_to_plane_matches_cpp():
    n = 64
    pose = pt.SE3.exp(0.5 * torch.randn(1, 6, device="cuda")).matrix().contiguous()
    target, source = torch.randn(n, 3, device="cuda"), torch.randn(n, 3, device="cuda")
    normal = torch.nn.functional.normalize(torch.randn(n, 3, device="cuda"), dim=-1)
    cpp = pycunls.PointToPlaneFactorBatch(target, source, normal, n)
    compare(cpp, examples.PointToPlane(), [kind_of(pt.SE3)], [pose],
            [torch.zeros(n, device="cuda", dtype=torch.int32)], [target, source, normal])


def test_reprojection_matches_cpp():
    """With unit intrinsics the example is the C++ factor (normalized image coordinates), for
    points in front of the camera."""
    n = 64
    pose = pt.SE3.exp(0.2 * torch.randn(1, 6, device="cuda")).matrix().contiguous()
    points = torch.randn(n, 3, device="cuda") * 0.5 + torch.tensor([0.0, 0.0, 4.0], device="cuda")
    pixel = 0.1 * torch.randn(n, 2, device="cuda")
    cpp = pycunls.ReprojectionFactorBatch(pixel, n)
    idx = torch.arange(n, device="cuda", dtype=torch.int32)
    compare(cpp, examples.Reprojection().cuda(), [kind_of(pt.SE3), pt.Vector(3)],
            [pose, points], [torch.zeros_like(idx), idx], [pixel])


# ------------------------------------------------------------------------------------------------
# Articulations: link poses from the C++ forward kinematics, their first-order ⊞
# ------------------------------------------------------------------------------------------------

def arm(free_base: bool):
    """FREE base (or a fixed root), then revolute, BALL, revolute: every joint type."""
    first = [JT.Free.value] if free_base else [JT.Fixed.value]
    q0, d0 = (7, 6) if free_base else (0, 0)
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


def revolute_arm():
    """Three revolute joints (scalar coordinates only)."""
    ident = [0, 0, 0, 0, 0, 0, 1]
    return pycunls.ArticulationTopology(
        joint_type=[JT.Revolute.value] * 3, joint_parent=[-1, 0, 1], joint_child=[0, 1, 2],
        joint_X_p=ident + [0.5, 0, 0, 0, 0, 0, 1] + [0.4, 0, 0, 0, 0, 0, 1],
        joint_X_c=ident * 3, joint_q_start=[0, 1, 2, 3], joint_qd_start=[0, 1, 2, 3],
        joint_axis=[0, 0, 1, 0, 1, 0, 0, 0, 1])


def random_q(topology, n, scale=0.6):
    """Random joint_q: scalar coordinates, unit quaternions for BALL and FREE joints."""
    kind = pt.Articulation(topology, limits=False)
    q = kind.identity(n, "cuda")
    for q0, joint, _, count in kind._joints:
        if joint == "scalar":
            q[:, q0:q0 + count] = scale * torch.randn(n, count, device="cuda")
        else:
            rot = q0 + (3 if joint == "free" else 0)
            if joint == "free":
                q[:, q0:q0 + 3] = scale * torch.randn(n, 3, device="cuda")
            q[:, rot:rot + 4] = pt.SO3.from_rotvec(scale * torch.randn(n, 3, device="cuda")) \
                .quaternion(order="xyzw")
    return q


def articulation_storage(topology, q):
    """An ArticulationStateBatch at joint_q ``q`` and its storage rows (cache refreshed)."""
    n = len(q)
    batch = pycunls.ArticulationStateBatch(topology, n, apply_joint_limits=False)
    batch.set_num_active_states(n)
    batch.set_joint_q(q.contiguous(), n, pycunls.CudaStream())
    torch.cuda.synchronize()
    return batch, torch.from_dlpack(batch.storage)[:n]


class LinkPoseTarget(pt.Factor):
    """The C++ LinkPoseFactorBatch's residual (no offset, unit weights) with the API:
    [X.translation - t*; Log(R R*ᵀ)]."""

    def residual(self, q: pt.Articulation, link: pt.Data(dtype=torch.int32),
                 target: pt.Data(pt.SE3)):
        X = q.link(link)
        return torch.cat([X.translation - target.translation,
                          (X.rotation * target.rotation.inv()).log()], -1)


@pytest.mark.parametrize("free_base", [False, True])
def test_link_poses_match_the_cpp_kinematics(free_base):
    topology, n = arm(free_base), 32
    kind = pt.Articulation(topology, limits=False)
    batch, storage = articulation_storage(topology, random_q(topology, n))
    link = torch.randint(1, topology.link_count, (n,), device="cuda", dtype=torch.int32)
    target = pt.SE3.exp(0.4 * torch.randn(n, 6, device="cuda"))
    target7 = torch.cat([target.translation, target.rotation.quaternion(order="xyzw")], -1)
    cpp = pycunls.LinkPoseFactorBatch(topology, link, None, target7.contiguous(), None, n)
    compare(cpp, LinkPoseTarget(), [kind], [storage],
            [torch.arange(n, device="cuda", dtype=torch.int32)], [link, target.matrix()],
            atol=5e-5)


def test_posture_matches_cpp():
    topology, n = revolute_arm(), 16
    kind = pt.Articulation(topology, limits=False)
    _, storage = articulation_storage(topology, random_q(topology, n))
    target = random_q(topology, n, 0.3)
    cpp = pycunls.PostureFactorBatch(topology, target.contiguous(), None, n)
    compare(cpp, examples.Posture(), [kind], [storage],
            [torch.arange(n, device="cuda", dtype=torch.int32)], [target])


def test_grasp_pose_reaches_its_target():
    """IK with the example factor: the solved link pose is the target (a reachable one)."""
    topology = arm(False)
    kind = pt.Articulation(topology, limits=False)
    goal_q = random_q(topology, 1, 0.4)
    _, storage = articulation_storage(topology, goal_q)
    target = kind.wrap(storage).link(3)
    p = pt.Problem()
    q = p.add_state(kind, 1)
    p.add_factor(examples.GraspPose(), q, link=3, target=target)
    solver = pt.Solver(max_num_iterations=200, state_tolerance=1e-12, cost_tolerance=1e-14)
    sol = solver(p)[q]
    torch.testing.assert_close(sol.link(3).matrix(), target.matrix(), atol=1e-4, rtol=0)
