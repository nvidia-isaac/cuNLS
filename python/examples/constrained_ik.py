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

"""Constrained inverse kinematics of a batch of 7-DOF arms with SequentialQuadraticMinimizer.

For each of 1024 targets, find joint angles such that

* the tool reaches the target position exactly (an **equality** constraint: a built-in
  ``PriorVectorFactorBatch3`` on the tool's position through ``LinkFrameFactorBatch``);
* the tool points as close as possible to a target orientation (an SO(3) prior: the objective);
* the elbow keeps 0.15 m from a spherical obstacle (the built-in
  ``SE3SphereClearanceFactorBatch`` on the elbow's pose, an **inequality**);
* the wrist stays inside a cylindrical workspace (a **Warp function** of the wrist position,
  ``WarpFunctionFactorBatch``, an inequality with an autodiff Jacobian);
* the joints stay within their limits (hard bounds of the state);
* the arm stays near a nominal posture (a weak ``PostureFactorBatch``, for redundancy).

Every target is solved from two starts (the nominal posture and a mirrored one: two
subproblems in one batch); the better feasible solution wins. The same problem is then solved by
``AugmentedLagrangianMinimizer`` for comparison, and finally by a real-time SQP solve (a fixed
budget, no host synchronization) captured once in a CUDA graph and replayed for new targets.
"""

import os
import tempfile
import time

import numpy as np
import warp as wp

import pycunls
from pycunls.articulation import topology_from_urdf
from pycunls.warp import WarpFunctionFactorBatch
from example_utils import report

wp.init()

NUM_TARGETS = 1024
OBSTACLE = np.array([0.30, 0.0, 0.55, 0.08], np.float32)  # center (x, y, z), radius [m]
ELBOW_MARGIN = 0.07                                        # elbow radius: clearance 0.15 m
WORKSPACE_RADIUS = 0.62                                    # wrist within this cylinder [m]

ARM_URDF = """<robot name="arm7">
  <link name="base"/> <link name="l1"/> <link name="l2"/> <link name="l3"/> <link name="l4"/>
  <link name="l5"/> <link name="l6"/> <link name="l7"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>
    <origin xyz="0 0 0.15"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>
    <origin xyz="0 0 0.2"/><axis xyz="0 1 0"/><limit lower="-1.7" upper="1.7"/></joint>
  <joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/>
    <origin xyz="0 0 0.2"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/></joint>
  <joint name="j4" type="revolute"><parent link="l3"/><child link="l4"/>
    <origin xyz="0 0 0.2"/><axis xyz="0 1 0"/><limit lower="-2.9" upper="0.1"/></joint>
  <joint name="j5" type="revolute"><parent link="l4"/><child link="l5"/>
    <origin xyz="0 0 0.2"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/></joint>
  <joint name="j6" type="revolute"><parent link="l5"/><child link="l6"/>
    <origin xyz="0 0 0.15"/><axis xyz="0 1 0"/><limit lower="-0.1" upper="3.7"/></joint>
  <joint name="j7" type="revolute"><parent link="l6"/><child link="l7"/>
    <origin xyz="0 0 0.08"/><axis xyz="0 0 1"/><limit lower="-2.8" upper="2.8"/></joint>
</robot>
"""


@wp.func
def outside_workspace(p: wp.vec3) -> float:
    """<= 0 while the point is inside the vertical cylinder of radius WORKSPACE_RADIUS."""
    return wp.length(wp.vec2(p[0], p[1])) - 0.62


def rotation(q):
    """(n, 3, 3) rotation matrices of (n, 4) quaternions x, y, z, w."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                    axis=1).reshape(-1, 3, 3)


class Scene:
    """The batched IK problem: 2 * NUM_TARGETS arms (two starts per target), their factors and
    buffers. ``targets(...)`` writes new target poses into the measurement buffers."""

    def __init__(self, robot, stream):
        topo, n = robot.topology, 2 * NUM_TARGETS
        self.topo, self.n, self.stream = topo, n, stream
        self.tool, self.elbow = robot.link_names.index("l7"), robot.link_names.index("l4")
        self.wrist = robot.link_names.index("l6")
        self.nominal = np.array([0.0, 0.6, 0.0, -1.6, 0.0, 1.6, 0.0], np.float32)
        mirrored = self.nominal * np.array([1, -1, 1, 1, 1, 1, 1], np.float32)
        mirrored[3] = -1.0
        self.starts = np.concatenate([np.tile(self.nominal, (NUM_TARGETS, 1)),
                                      np.tile(mirrored, (NUM_TARGETS, 1))]).ravel()
        self.states = pycunls.ArticulationStateBatch(topo, n)
        self.states.set_num_active_states(n)

        self.positions = wp.zeros(n * 3, dtype=float)
        self.rotations = wp.zeros(n * 9, dtype=float)
        tool_links = wp.full(n, self.tool, dtype=wp.int32)
        reach = pycunls.PriorVectorFactorBatch3(self.positions, n)
        self.reach = pycunls.LinkFrameFactorBatch(topo, reach, [(0, pycunls.FrameView.Position)],
                                                  tool_links)
        self.reach.set_num_active_factors(n)
        orient = pycunls.SO3PriorFactorBatch(self.rotations, n)
        self.orient = pycunls.LinkFrameFactorBatch(topo, orient,
                                                   [(0, pycunls.FrameView.Orientation)], tool_links)
        self.orient.set_num_active_factors(n)
        sphere = pycunls.SE3SphereClearanceFactorBatch(wp.array(np.tile(OBSTACLE, n)),
                                                       ELBOW_MARGIN, n)
        self.elbow_frame = pycunls.LinkFrameFactorBatch(
            topo, sphere, [(0, pycunls.FrameView.Pose)], wp.full(n, self.elbow, dtype=wp.int32))
        self.elbow_frame.set_num_active_factors(n)
        workspace = WarpFunctionFactorBatch(outside_workspace, capacity=n)
        self.wrist_frame = pycunls.LinkFrameFactorBatch(
            topo, workspace, [(0, pycunls.FrameView.Position)],
            wp.full(n, self.wrist, dtype=wp.int32))
        self.wrist_frame.set_num_active_factors(n)
        self.posture = pycunls.PostureFactorBatch(topo, wp.array(np.tile(self.nominal, n)),
                                                  wp.full(n * topo.dof_count, 0.01, dtype=float),
                                                  n)
        self.posture.set_num_active_factors(n)
        self.keep = (reach, orient, sphere, workspace)
        constraints = [
            pycunls.ConstraintFactorBatch(self.reach, pycunls.ConstraintKind.Equality),
            pycunls.ConstraintFactorBatch(self.elbow_frame, pycunls.ConstraintKind.Inequality),
            pycunls.ConstraintFactorBatch(self.wrist_frame, pycunls.ConstraintKind.Inequality),
        ]
        self.constraints = constraints

        self.problem = pycunls.Problem()
        self.problem.add_state_batch(self.states)
        self.instance = wp.array(np.arange(n, dtype=np.int32))
        for factor in [self.orient, self.posture] + constraints:
            self.problem.add_factor_batch(factor, [self.states], self.instance)
        self.problem.set_problem_partition(n, [self.instance])

    def reset(self):
        """Every arm back to its start."""
        self.states.set_joint_q(wp.array(self.starts), self.n, self.stream)

    def targets(self, rng):
        """Reachable target poses: the tool poses of random configurations within the limits
        whose elbow and wrist satisfy the constraints; both starts of a target get the same."""
        lower, upper = np.asarray(self.topo.lower_limits), np.asarray(self.topo.upper_limits)
        n = self.n
        q = (lower + (upper - lower) * rng.uniform(0.15, 0.85, (n, lower.size))).astype(np.float32)
        q[NUM_TARGETS:] = q[:NUM_TARGETS]
        self.states.set_joint_q(wp.array(q.ravel()), n, self.stream)
        poses = wp.zeros((n, self.topo.link_count), dtype=wp.transform)
        self.states.get_link_transforms(poses, n, self.stream)
        poses = poses.numpy()
        self.positions.assign(poses[:, self.tool, :3].ravel())
        self.rotations.assign(rotation(poses[:, self.tool, 3:]).ravel())
        elbow_gap = (np.linalg.norm(poses[:, self.elbow, :3] - OBSTACLE[:3], axis=1)
                     - OBSTACLE[3] - ELBOW_MARGIN)
        inside = np.linalg.norm(poses[:, self.wrist, :2], axis=1) <= WORKSPACE_RADIUS
        return ((elbow_gap > 0) & inside)[:NUM_TARGETS]  # the targets known to be feasible

    def check(self):
        """Per target: the better of its two starts (feasible, smaller orientation error), as
        (solved, orientation error in degrees, position error, in limits), from the forward
        kinematics (independent of the solver)."""
        n, m = self.n, NUM_TARGETS
        poses = wp.zeros((n, self.topo.link_count), dtype=wp.transform)
        q = wp.zeros(n * self.topo.coord_count, dtype=float)
        self.states.get_link_transforms(poses, n, self.stream)
        self.states.get_joint_q(q, n, self.stream)
        poses, q = poses.numpy(), q.numpy().reshape(n, -1)
        target_p = self.positions.numpy().reshape(n, 3)
        target_R = self.rotations.numpy().reshape(n, 3, 3)
        R = rotation(poses[:, self.tool, 3:])
        cos = (np.trace(np.transpose(target_R, (0, 2, 1)) @ R, axis1=1, axis2=2) - 1) / 2
        angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        position = np.linalg.norm(poses[:, self.tool, :3] - target_p, axis=1)
        lower, upper = np.asarray(self.topo.lower_limits), np.asarray(self.topo.upper_limits)
        in_limits = np.all((q >= lower - 1e-5) & (q <= upper + 1e-5), axis=1)
        elbow_gap = (np.linalg.norm(poses[:, self.elbow, :3] - OBSTACLE[:3], axis=1)
                     - OBSTACLE[3] - ELBOW_MARGIN)
        wrist = np.linalg.norm(poses[:, self.wrist, :2], axis=1)
        feasible = ((position < 1e-3) & (elbow_gap > -1e-3) & (wrist < WORKSPACE_RADIUS + 1e-3)
                    & in_limits)
        score = np.where(feasible, angle, np.inf)
        best = np.where(score[:m] <= score[m:], np.arange(m), np.arange(m) + m)
        return feasible[best], angle[best], position[best], in_limits[best]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "arm7.urdf")
        with open(path, "w") as f:
            f.write(ARM_URDF)
        robot = topology_from_urdf(path)
    stream = wp.get_stream()  # solve on Warp's stream: uploads, solve and reads stay in order
    scene = Scene(robot, stream)
    rng = np.random.default_rng(0)
    known_feasible = scene.targets(rng)
    for issue in pycunls.diagnose(scene.problem, stream):
        print(issue)

    print(f"Constrained IK: {NUM_TARGETS} targets x 2 starts, 7-DOF arm (exact position, "
          "elbow obstacle, Warp workspace constraint, joint limits)")
    results = {}
    for name in ("SQP", "AL"):
        if name == "SQP":
            options = pycunls.SequentialQuadraticMinimizerOptions()
            options.base_options.max_num_iterations = 50
            solver = pycunls.SequentialQuadraticMinimizer(options)
        else:
            options = pycunls.AugmentedLagrangianMinimizerOptions()
            options.base_options.max_num_iterations = 100
            solver = pycunls.AugmentedLagrangianMinimizer(options)
        scene.reset()
        solver.minimize(stream, scene.problem)  # the first call sets the structure up
        scene.reset()
        wp.synchronize_stream(stream)
        start = time.perf_counter()
        summary = solver.minimize(stream, scene.problem)
        elapsed = (time.perf_counter() - start) * 1e3
        solved, angle, position, in_limits = scene.check()
        results[name] = solved
        # Some targets are out of reach by design, so the summary's most severe reason is
        # Infeasible; count the subproblems (2 starts per target) that converged.
        converged = sum(count for reason, count in enumerate(summary.num_problems_by_reason)
                        if pycunls.is_convergence(pycunls.TerminationReason(reason)))
        print(f"  {name:<4}: {converged} / {2 * NUM_TARGETS} subproblems converged, "
              f"{int(solved.sum())} / {NUM_TARGETS} targets solved "
              f"({int(solved[known_feasible].sum())} / {int(known_feasible.sum())} of the known "
              f"feasible), median orientation error {np.median(angle[solved]):.2f} deg, max "
              f"position error {position[solved].max() * 1e3:.3f} mm, {elapsed:.1f} ms")
        report.check(bool(np.all(in_limits)), f"{name}: a solution left the joint limits")

    # Real time: a fixed budget, captured once in a CUDA graph, replayed for new targets.
    options = pycunls.SequentialQuadraticMinimizerOptions()
    options.base_options.real_time = True
    options.base_options.reuse_structure = True
    options.base_options.max_num_iterations = 12
    options.base_options.max_line_search_steps = 2
    options.qp_iterations = 10
    realtime = pycunls.SequentialQuadraticMinimizer(options)
    realtime.initialize(stream, scene.problem)
    scene.reset()
    realtime.minimize(stream, scene.problem)  # one call outside the capture (Warp's checks)
    with wp.ScopedCapture(stream=stream) as capture:
        realtime.minimize(stream, scene.problem)
    rates = []
    for _ in range(3):
        known_feasible = scene.targets(rng)
        scene.reset()
        wp.synchronize_stream(stream)
        start = time.perf_counter()
        wp.capture_launch(capture.graph, stream=stream)
        wp.synchronize_stream(stream)
        elapsed = (time.perf_counter() - start) * 1e3
        solved, _, _, in_limits = scene.check()
        rates.append(solved[known_feasible].mean())
        report.check(bool(np.all(in_limits)), "real time: a solution left the joint limits")
        print(f"  real-time SQP graph (12 SQP x 10 interior-point iterations): {elapsed:.1f} ms, "
              f"{int(solved.sum())} / {NUM_TARGETS} solved")
    report.check(results["SQP"].mean() >= 0.9,
                 f"SQP solved only {int(results['SQP'].sum())} of {NUM_TARGETS} targets")
    report.check(min(rates) >= 0.8, "the real-time solves left too many feasible targets unsolved")


if __name__ == "__main__":
    main()
