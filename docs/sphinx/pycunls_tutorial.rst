###############################################################################
Tutorial
###############################################################################

.. important::

   **Capacity vs. active count** (the custom Warp examples and the full API).
   Factor and state batches are constructed with their *capacity* (how many
   factors / states their buffers hold) and start with **zero** active
   entries: call ``set_num_active_factors(n)`` / ``set_num_active_states(n)``
   before solving, and again whenever the problem size changes. See
   :ref:`capacity-and-active-count`. ``pycunls.ProblemBuilder`` (the first two
   examples) does this for you.

===============================================================================
Overview
===============================================================================

This tutorial walks through four complete pycunls examples, each demonstrating
a different optimization pattern. The first two build their problems with
:doc:`pycunls.ProblemBuilder <simple_api>` from NumPy arrays:

1. Add the states from their initial values (``add_states``).
2. Add the factors from their measurements and the states each one connects
   (``add_factors``).
3. Solve (``solve``: checks the problem, then runs a minimizer) and read the
   states back as NumPy.

The two custom Warp examples use the full API, which the builder sets up
underneath (the flow of the :doc:`introduction` and :doc:`pycunls_quick_start`):

1. Allocate state data on the GPU (Warp arrays).
2. Wrap the GPU memory in one or more
   :ref:`state batch <py-state-batch-interface>` objects.
3. Build one or more
   :ref:`factor batch <py-factor-batch-interface>` objects from observations.
4. Add state batches and factor batches to a
   :ref:`Problem <py-problem-label>`.
5. Run a :ref:`minimizer <py-lm-label>` and inspect
   :ref:`MinimizerSummary <py-minimizer-summary-label>`.

The examples increase in complexity. For problems with gross outliers, see
:doc:`ransac` and ``python/examples/ransac_pnp.py``; for visual-inertial
bundle adjustment, see :doc:`imu` and
``python/examples/imu_bundle_adjustment.py``; for frame-by-frame inertial PnP
with RANSAC, see ``python/examples/tartan_vio.py``; for the full custom-type
contract (needed by RANSAC), see :doc:`custom_factors_and_states`.

- :ref:`pycunls_tutorial:Sparse Bundle Adjustment` — uses
  :ref:`ReprojectionFactorBatch <py-reprojection-factor>` to jointly
  optimize camera poses and 3D landmarks from multi-view observations.
- :ref:`pycunls_tutorial:Pose Graph Optimization` — uses
  :ref:`SE3BetweenFactorBatch <py-se3-between-factor>` to recover a chain
  of SE(3) poses from consecutive relative-transform measurements.
- :ref:`pycunls_tutorial:Custom Warp Factor` — shows how to implement a
  user-defined factor kernel using `NVIDIA Warp
  <https://developer.nvidia.com/warp-python>`_ and
  :ref:`WarpFactorBatch <py-warp-factor-batch>`.
- :ref:`pycunls_tutorial:Custom Warp State` — shows how to implement a
  custom manifold retraction using `NVIDIA Warp
  <https://developer.nvidia.com/warp-python>`_ and
  :ref:`WarpStateBatch <py-warp-state-batch>`.

Full source code for all examples lives in the ``python/examples/``
directory.

.. note::

   **Using cuNLS from C++.** The C++ versions of these examples (and a custom
   factor written as a CUDA kernel) are in :doc:`tutorial`.

===============================================================================
Sparse Bundle Adjustment
===============================================================================

- **Source**: python/examples/sparse_bundle_adjustment.py

SBA problem statement
---------------------

This is the Python version of the C++ bundle adjustment example (see
:ref:`tutorial:Sparse Bundle Adjustment` for the full mathematical
formulation). Given :math:`M` cameras with poses
:math:`T_1, \ldots, T_M \in \mathrm{SE}(3)` (world_from_camera) and :math:`N` 3D landmarks
:math:`\mathbf{p}_1, \ldots, \mathbf{p}_N \in \mathbb{R}^3`, we minimize
the sum of squared reprojection errors across all :math:`K` observations:

.. math::

   \min_{T_1,\ldots,T_M,\; \mathbf{p}_1,\ldots,\mathbf{p}_N}
     \frac{1}{2} \sum_{k=1}^{K}
       \left\| \pi(T_{i_k}, \mathbf{p}_{j_k}) - \mathbf{z}_k \right\|^2

Poses :math:`T_0` and :math:`T_1` are held constant as gauge anchors (frame
and scale).

SBA API used
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Class
     - Role
   * - :doc:`ProblemBuilder <simple_api>`
     - Builds the problem from NumPy arrays, checks it, solves it and returns
       the states as NumPy.
   * - :ref:`SE3StateBatch <py-lie-state-batches>`
     - Camera poses (world_from_camera) on the SE(3) manifold; the first two
       are constant (frame and scale gauge).
   * - :ref:`VectorStateBatch3 <py-vector-state-batches>`
     - 3D landmark coordinates in :math:`\mathbb{R}^3`.
   * - :ref:`ReprojectionFactorBatch <py-reprojection-factor>`
     - Normalized reprojection residual and Jacobians of each (pose, point)
       pair.

SBA code walkthrough
~~~~~~~~~~~~~~~~~~~~

**Step 1 — Generate synthetic data.**
``bundle_adjustment_scene`` returns ground-truth SE(3) poses and 3D points,
a perturbed initial guess (pose 0 stays exact) and the normalized observation of
every point in every camera, as NumPy arrays.
The data comes from ``python/examples/example_utils/datasets.py``; the
generators are ordinary NumPy code and are not part of the lesson.

.. source: ../../python/examples/sparse_bundle_adjustment.py | :start-at: # 1. | :end-before: # 2. | :dedent: 4

.. code-block:: python

   # 1. Synthetic data: ground-truth cameras and points, a perturbed initial
   #    guess, and the normalized observation of every point in every camera.
   scene = datasets.bundle_adjustment_scene(num_poses=6, num_points=800)
   num_poses, num_points = len(scene.gt_poses), len(scene.gt_points)

**Step 2 — Add the state batches.**
``add_states`` takes the class and the initial values (``(N, 4, 4)`` row-major
poses, ``(M, 3)`` points); ``constant`` lists the states held fixed. It returns
a handle for connecting factors and reading the solution.

.. source: ../../python/examples/sparse_bundle_adjustment.py | :start-at: # 2. | :end-before: # 3. | :dedent: 4

.. code-block:: python

   # 2. Two state batches: camera poses (0 and 1 constant: frame and scale
   #    gauge) and 3D points.
   pb = pycunls.ProblemBuilder()
   cameras = pb.add_states(pycunls.SE3StateBatch, scene.initial_poses,  # (N, 4, 4)
                           constant=[0, 1])
   points = pb.add_states(pycunls.VectorStateBatch3, scene.initial_points)  # (M, 3)

**Step 3 — Add the reprojection factors.**
``add_factors`` takes the class, its measurement arrays (``pycunls.describe``
lists them) and ``connect``: which states each factor reads. A reprojection
factor reads ``[pose, point]`` from two batches, so ``connect`` has one
``(handle, indices)`` pair per slot. Shapes, state types and index ranges are
checked here, with the fix in the message.

.. source: ../../python/examples/sparse_bundle_adjustment.py | :start-at: # 3. | :end-before: # 4. | :dedent: 4

.. code-block:: python

   # 3. One reprojection factor per observation. Its two state slots live in
   #    different batches, so connect gives one (handle, indices) pair per slot:
   #    observation k is point pt_ids[k] seen by camera cam_ids[k] (camera-major).
   cam_ids = np.repeat(np.arange(num_poses), num_points)
   pt_ids = np.tile(np.arange(num_points), num_poses)
   pb.add_factors(pycunls.ReprojectionFactorBatch, scene.observations,  # (N * M, 2)
                  connect=[(cameras, cam_ids), (points, pt_ids)])

**Step 4 — Solve on the Schur complement.**
Options go by name (fields of ``MinimizerOptions`` and
``LevenbergMarquardtMinimizerOptions``). Eliminating the points is a setting
of the underlying ``Problem`` (``pb.problem``), the full API the builder
created. ``solve`` runs ``pycunls.diagnose`` first and writes the solution into
the state arrays.

.. source: ../../python/examples/sparse_bundle_adjustment.py | :start-at: # 4. | :end-before: # 5. | :dedent: 4

.. code-block:: python

   # 4. Solve with Levenberg-Marquardt on the Schur complement: the points are
   #    eliminated, the reduced camera system is factored. The elimination is a
   #    setting of the underlying pycunls.Problem (pb.problem; points.batch is
   #    the VectorStateBatch3).
   pb.problem.set_eliminated_state_batches([points.batch])
   result = pb.solve(max_num_iterations=80, state_tolerance=1e-8, cost_tolerance=1e-8,
                     initial_lambda=1e-3,
                     linear_system=pycunls.LinearSystemType.SchurComplement)

**Step 5 — Read back and validate.**
``result[points]`` is the solved ``(M, 3)`` NumPy array; ``result.converged``
and ``result.message`` say how the solve ended.

.. source: ../../python/examples/sparse_bundle_adjustment.py | :start-at: # 5. | :end-before: if __name__ | :dedent: 4

.. code-block:: python

   # 5. Results: the solved points as NumPy, compared with the ground truth.
   optimized_points = result[points]
   mse_before = metrics.mse(scene.initial_points, scene.gt_points)
   mse_after = metrics.mse(optimized_points, scene.gt_points)
   report.print_summary("Sparse Bundle Adjustment (pycunls)", result.summary,
                        Point_MSE=f"{mse_before:.6f} -> {mse_after:.6f}")
   print(result.message)
   report.check(result.converged, result.message)
   report.check(mse_after < 0.1 * mse_before, "point error did not decrease")

===============================================================================
Pose Graph Optimization
===============================================================================

- **Source**: python/examples/pose_graph_optimization.py

PGO problem statement
---------------------

This is the Python version of the C++ pose graph example (see
:ref:`tutorial:Pose Graph Optimization` for the full mathematical
formulation). A chain of :math:`N` SE(3) poses is connected by
:math:`N{-}1` between constraints. The residual for constraint :math:`i`
is:

.. math::

   r_i = \mathrm{Log}\!\left(
     \Delta_i \, T_i^{-1} \, T_{i+1}
   \right) \in \mathbb{R}^6

Pose :math:`T_0` is held constant as a gauge anchor.

PGO API used
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Class
     - Role
   * - :doc:`ProblemBuilder <simple_api>`
     - Builds, checks and solves the problem from NumPy arrays.
   * - :ref:`SE3StateBatch <py-lie-state-batches>`
     - The pose chain; the first pose is constant.
   * - :ref:`SE3BetweenFactorBatch <py-se3-between-factor>`
     - Relative-transform residual and its Jacobians w.r.t. both poses.

PGO code walkthrough
~~~~~~~~~~~~~~~~~~~~

**Step 1 — Generate the pose chain and its measurements.**
``pose_chain`` returns a ground-truth chain, the relative transform between
each consecutive pair, and a perturbed initial guess.
The data comes from ``python/examples/example_utils/datasets.py``; the
generators are ordinary NumPy code and are not part of the lesson.

.. source: ../../python/examples/pose_graph_optimization.py | :start-at: # 1. | :end-before: # 2. | :dedent: 4

.. code-block:: python

   # 1. Synthetic data: ground-truth chain, its relative measurements, a
   #    perturbed initial guess.
   chain = datasets.pose_chain(num_poses=201)
   num_poses = len(chain.gt_poses)

**Step 2 — Build the graph.**
One state batch with pose 0 constant; factor :math:`i` connects
``[T_i, T_{i+1}]`` through an ``(N-1, 2)`` edge array. Note the between
convention: ``Delta_i = T_{i+1}^-1 T_i``.

.. source: ../../python/examples/pose_graph_optimization.py | :start-at: # 2. | :end-before: # 3. | :dedent: 4

.. code-block:: python

   # 2. The graph: states from their initial values, factors from their
   #    measurements and the states each one connects. Between factor i reads
   #    [T_i, T_{i+1}] and measures Delta_i = T_{i+1}^-1 T_i.
   pb = pycunls.ProblemBuilder()
   poses = pb.add_states(pycunls.SE3StateBatch, chain.initial_poses,  # (N, 4, 4)
                         constant=[0])  # the gauge anchor
   edges = np.stack([np.arange(num_poses - 1), np.arange(1, num_poses)], axis=1)  # (N-1, 2)
   pb.add_factors(pycunls.SE3BetweenFactorBatch, chain.deltas, connect=(poses, edges))

**Step 3 — Solve with Levenberg-Marquardt.**
The checks run first: without ``constant=[0]`` the builder would warn about
the gauge freedom of the chain.

.. source: ../../python/examples/pose_graph_optimization.py | :start-at: # 3. | :end-before: # 4. | :dedent: 4

.. code-block:: python

   # 3. Solve with Levenberg-Marquardt (the default method). diagnose() runs
   #    first: a missing anchor, NaN data or a wrong state type raise or warn
   #    here. Each step factors the normal equations with BlockSparseCholesky
   #    (the default; exact steps).
   result = pb.solve(max_num_iterations=60, state_tolerance=1e-8, cost_tolerance=1e-8,
                     initial_lambda=1e-3)

**Step 4 — Read back and check.**
``result.evaluate()`` prints the residual statistics per factor batch (RMS,
worst factor), the first thing to look at when a solve disappoints.

.. source: ../../python/examples/pose_graph_optimization.py | :start-at: # 4. | :end-before: # 5. | :dedent: 4

.. code-block:: python

   # 4. Results: the solved poses as NumPy, the outcome, residuals per batch.
   optimized = result[poses]  # (N, 4, 4)
   summary = result.summary
   report.print_summary("Pose Graph Optimization (pycunls)", summary,
                        Num_poses=num_poses, Num_factors=len(edges))
   print(result.message)
   print(result.evaluate())
   report.check(result.converged, result.message)
   report.check(summary.final_cost < 1e-3 * summary.initial_cost, "cost did not decrease")
   # Position error against the ground truth; along an open chain it grows
   # slowly with the distance from the anchor (float32 composition).
   before = np.abs(chain.initial_poses[:, :3, 3] - chain.gt_poses[:, :3, 3]).max()
   after = np.abs(optimized[:, :3, 3] - chain.gt_poses[:, :3, 3]).max()
   print(f"  Max position error: {before:.3f} -> {after:.4f}")
   report.check(after < 0.1 * before, "position error did not decrease")

**Step 5 — The full API underneath.**
The builder's objects stay reachable for real-time use, where batches are
allocated once and re-solved with changing active counts (see
:doc:`pycunls_quick_start` and ``python/examples/tartan_vio.py``).

.. source: ../../python/examples/pose_graph_optimization.py | :start-at: # 5. | :end-before: if __name__ | :dedent: 4

.. code-block:: python

   # 5. Underneath is an ordinary pycunls.Problem: pb.problem, poses.batch (the
   #    SE3StateBatch) and poses.data (the Warp array the solve updates) are the
   #    full API, e.g. for real-time re-solves with fixed buffers (see
   #    tartan_vio.py and the quick start).

===============================================================================
Custom Warp Factor
===============================================================================

- **Source**: python/examples/custom_warp_factor.py

.. note::

   For the full ``evaluate`` / ``plus`` contract (items, ``factor_ids_ptr``,
   ``num_factor_ids``, ``num_replicas``), a self-contained custom factor and
   state, and how to use them with the RANSAC minimizers, see
   :doc:`custom_factors_and_states`.

Custom Warp factor problem statement
-------------------------------------

This is a Python port of the C++ custom factor example (see
:ref:`tutorial:Custom Factor`). It builds a chain of scalar states
connected by difference constraints implemented as an `NVIDIA Warp
<https://developer.nvidia.com/warp-python>`_ kernel
through :ref:`WarpFactorBatch <py-warp-factor-batch>` (from
``pycunls.warp``):

.. math::

   r_i = (x_{i+1} - x_i) - m_i, \qquad i = 0, \ldots, N{-}2

A prior factor anchors :math:`x_0` to its observed value:

.. math::

   r_{\mathrm{prior}} = x_0 - x_0^{\mathrm{obs}}

Warp factor API used
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Class
     - Role
   * - :ref:`VectorStateBatch1 <py-vector-state-batches>`
     - Stores all :math:`N` scalar states in :math:`\mathbb{R}^1`.
   * - :ref:`WarpFactorBatch <py-warp-factor-batch>`
     - A factor evaluated by a Warp kernel: the difference factors.
       Provides ``wrap_array`` and ``make_warp_stream`` helpers.
   * - :ref:`PriorVectorFactorBatch1 <py-prior-vector-factor>`
     - Built-in prior factor that anchors :math:`x_0`.
   * - :ref:`Problem <py-problem-label>`
     - Assembles the factor graph.
   * - :ref:`LevenbergMarquardtMinimizer <py-lm-label>`
     - Solves the nonlinear system.

Warp factor code walkthrough
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The solve lives in ``run_chain_example``, which ``main`` calls twice: Part 1
with ``scalar_diff_kernel``, Part 2 with the residual-only kernel and numeric
Jacobians.

**Step 1 — Define the Warp kernel.**
One thread per factor. The kernel's own parameter (``measurements``) comes
first; the last four are filled by pycunls, with shapes from the factor's sizes
(step 6): thread ``t`` evaluates factor ``factor_ids[t]``, reads its two scalar
states through ``states[t, 0]`` and ``states[t, 1]`` with
``pycunls.warp.scalar_at``, and writes ``residuals[t, 0]`` and, when
``jacobians`` has rows, ``jacobians[t, 0, :]``. ``jacobians`` has no rows when
only residuals are needed. The regular minimizers evaluate each factor once
(``factor_ids[t] == t``); the RANSAC minimizers evaluate the same factors
against several state sets, so ids repeat (see :doc:`custom_factors_and_states`).

.. source: ../../python/examples/custom_warp_factor.py | :pyobject: scalar_diff_kernel

.. code-block:: python

   @wp.kernel
   def scalar_diff_kernel(measurements: wp.array(dtype=wp.float32),    # the factor's own input
                          factor_ids: wp.array(dtype=wp.int32),          # (n,)       filled by
                          states: wp.array2d(dtype=wp.uint64),           # (n, 2)     pycunls
                          residuals: wp.array2d(dtype=wp.float32),       # (n, 1)
                          jacobians: wp.array3d(dtype=wp.float32)):      # (n, 1, 2)
       t = wp.tid()                                                # one thread per factor
       left = scalar_at(states[t, 0])                              # x_i: state 0
       right = scalar_at(states[t, 1])                             # x_{i+1}: state 1
       residuals[t, 0] = (right - left) - measurements[factor_ids[t]]
       if jacobians.shape[0] > 0:                                  # no rows: residuals only
           jacobians[t, 0, 0] = -1.0                               # d r / d x_i
           jacobians[t, 0, 1] = 1.0                                # d r / d x_{i+1}

**Step 2 — The factor batch: the kernel and its sizes.**
A ``WarpFactorBatch`` is constructed with the kernel, its own inputs and the
sizes that shape the arrays the kernel gets: ``residual_size=1`` gives
``residuals`` (n, 1), ``state_sizes=[1, 1]`` gives ``states`` (n, 2) and
``jacobians`` (n, 1, 2). The capacity is the number of measurements the data
holds; ``num_active_factors`` is the active count, 0 until
``set_num_active_factors`` (step 6).

.. code-block:: python

   diff = WarpFactorBatch(scalar_diff_kernel, inputs=[measurements_wp],
                          residual_size=1, state_sizes=[1, 1], capacity=diff_capacity)

**Step 3 — Generate synthetic data.**
``scalar_chain`` returns a monotonic chain, exact consecutive differences and a
noisy initial guess.
The data comes from ``python/examples/example_utils/datasets.py``; the
generators are ordinary NumPy code and are not part of the lesson.

.. source: ../../python/examples/custom_warp_factor.py | :start-at: # 1. | :end-before: # 2. | :dedent: 4

.. code-block:: python

   # 1. Synthetic data: monotonic chain, exact differences, noisy initial guess.
   chain = datasets.scalar_chain(num_states=256)
   num_states = len(chain.gt)

**Step 4 — Upload to the GPU.**
States, the prior target and the measurements (read inside the Warp kernel)
go to Warp arrays.

.. source: ../../python/examples/custom_warp_factor.py | :start-at: # 2. | :end-before: # 3. | :dedent: 4

.. code-block:: python

   # 2. Upload states, the anchor value and the measurements as Warp arrays.
   states_gpu = wp.array(chain.initial, dtype=wp.float32)
   prior_gpu = wp.array(chain.gt[:1], dtype=wp.float32)
   measurements_wp = wp.array(chain.measurements, dtype=wp.float32)

**Step 5 — Build states, factors and state pointers.**
Difference factors read ``[x_i, x_{i+1}]``; the built-in prior anchors
``x_0``. Every batch starts with 0 active entries and is activated with
``set_num_active_states`` / ``set_num_active_factors``.

.. source: ../../python/examples/custom_warp_factor.py | :start-at: # 3. | :end-before: # 4. | :dedent: 4

.. code-block:: python

   # 3. Scalar states; one difference factor per pair (x_i, x_{i+1}); a
   #    built-in prior anchoring x_0.
   #    Capacity vs. active count. A batch is constructed with its capacity: how many states (or
   #    factors) its bound device buffers hold. The capacity is fixed for the batch's lifetime;
   #    size it once for the largest problem you expect. Right after construction nothing is
   #    active: set_num_active_states / set_num_active_factors set the active count, how many of
   #    the first slots the next solve uses (a solve without it throws). The setter is host-only
   #    (no allocation, no device work) and may change the count between solves up to the capacity,
   #    which is what lets a real-time application allocate once and reuse the same buffers every
   #    frame while the problem size changes. This example solves every slot once, so each active
   #    count equals its capacity.
   states_capacity = num_states  # every slot solved: active = capacity
   states = pycunls.VectorStateBatch1(states_gpu, states_capacity)
   states.set_num_active_states(num_states)  # active count
   diff_pointers = []
   for i in range(num_states - 1):
       diff_pointers.append(states.state_device_ptr(i))
       diff_pointers.append(states.state_device_ptr(i + 1))
   num_diff_factors = num_states - 1
   diff_capacity = num_diff_factors  # used by the difference factor in step 4
   prior_capacity = 1
   prior = pycunls.PriorVectorFactorBatch1(prior_gpu, prior_capacity)
   num_prior_factors = 1
   prior.set_num_active_factors(num_prior_factors)

**Step 6 — Assemble the problem.**
Part 2 registers the residual-only kernel (same file,
``scalar_diff_residual_only_kernel``) with ``JacobianMode.numeric``; the prior
keeps its analytic Jacobian (see :doc:`numeric_jacobians`).

.. source: ../../python/examples/custom_warp_factor.py | :start-at: # 4. | :end-before: # 5. | :dedent: 4

.. code-block:: python

   # 4. Problem. Part 2 overrides the Jacobian mode of the difference factors
   #    only; the prior keeps its analytic Jacobian.
   problem = pycunls.Problem()
   problem.add_state_batch(states)
   kernel = scalar_diff_residual_only_kernel if use_numeric_jacobian else scalar_diff_kernel
   diff = WarpFactorBatch(kernel, inputs=[measurements_wp],
                          residual_size=1, state_sizes=[1, 1], capacity=diff_capacity)
   diff.set_num_active_factors(num_diff_factors)  # active count
   if use_numeric_jacobian:
       problem.add_factor_batch(diff, diff_pointers,
                                jacobian_mode_override=pycunls.JacobianMode.numeric)
   else:
       problem.add_factor_batch(diff, diff_pointers)
   problem.add_factor_batch(prior, [states.state_device_ptr(0)])
   assert problem.check_consistency(), "Problem consistency check failed"

**Step 7 — Solve with Levenberg-Marquardt.**
Same solver as in the previous examples. The uploads ran on Warp's stream and
the solve runs on its own ``CudaStream``, so Warp's stream is synchronized
first; ``minimize`` synchronizes its stream before returning.

.. source: ../../python/examples/custom_warp_factor.py | :start-at: # 5. | :end-before: # 6. | :dedent: 4

.. code-block:: python

   # 5. Solve with Levenberg-Marquardt.
   options = pycunls.LevenbergMarquardtMinimizerOptions()
   options.base_options.max_num_iterations = 50
   options.base_options.state_tolerance = 1e-8
   options.base_options.cost_tolerance = 1e-8
   options.initial_lambda = 1e-3
   stream = pycunls.CudaStream()
   wp.synchronize_stream(wp.get_stream())  # uploads ran on Warp's stream: finish them first
   summary = pycunls.LevenbergMarquardtMinimizer(options).minimize(stream, problem)  # syncs

**Step 8 — Report and check.**
Compare with the ground truth and check.

.. source: ../../python/examples/custom_warp_factor.py | :start-at: # 6. | :end-before: def main | :dedent: 4

.. code-block:: python

   # 6. Report and check.
   mse_before = metrics.mse(chain.initial, chain.gt)
   mse_after = metrics.mse(states_gpu.numpy(), chain.gt)
   report.print_summary(title, summary, State_MSE=f"{mse_before:.6f} -> {mse_after:.6f}")
   report.check(mse_after < 0.01 * mse_before, "state error did not decrease")



===============================================================================
Custom Warp State
===============================================================================

- **Source**: python/examples/custom_warp_state.py

Custom Warp state problem statement
-------------------------------------

This example demonstrates :ref:`WarpStateBatch <py-warp-state-batch>` (from ``pycunls.warp``) by
defining a **positive-scalar** manifold where the Plus (retraction)
operation is multiplicative:

.. math::

   x \oplus \delta = x \cdot \exp(\delta)

This makes the tangent space the reals (:math:`\delta \in \mathbb{R}`),
while states stay strictly positive — the natural parameterization for
quantities like scales, variances, or rates.

A chain of positive scalars is connected by log-ratio between-factors:

.. math::

   r_{\mathrm{prior}} = \log(x_0) - \log(t_0), \qquad
   r_i = \log(x_{i+1} / x_i) - m_i

All Jacobians equal :math:`\pm 1` because the problem is linear in the
tangent (log) space.

Warp state API used
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Class
     - Role
   * - :ref:`WarpStateBatch <py-warp-state-batch>`
     - The positive-scalar state: its Plus is a Warp kernel.
   * - :ref:`WarpFactorBatch <py-warp-factor-batch>`
     - The custom log-prior and log-ratio factors, a kernel each.
   * - :ref:`Problem <py-problem-label>`
     - Assembles the factor graph.
   * - :ref:`LevenbergMarquardtMinimizer <py-lm-label>`
     - Solves the nonlinear system.

Warp state code walkthrough
~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Step 1 — Define the Plus kernel.**
The retraction :math:`x \oplus \delta = x\,e^{\delta}` keeps every state
positive. One thread per state; pycunls fills the three parameters with
``x`` (n, 1), ``delta`` (n, 1) and ``x_plus_delta`` (n, 1), where n covers every
active state of every replica (1 replica for the regular minimizers, one per
hypothesis for RANSAC), so the kernel never deals with replicas.

.. source: ../../python/examples/custom_warp_state.py | :pyobject: positive_plus_kernel

.. code-block:: python

   @wp.kernel
   def positive_plus_kernel(x: wp.array2d(dtype=wp.float32),               # (n, 1)
                            delta: wp.array2d(dtype=wp.float32),           # (n, 1)
                            x_plus_delta: wp.array2d(dtype=wp.float32)):   # (n, 1)
       i = wp.tid()                                                        # one thread per state
       x_plus_delta[i, 0] = x[i, 0] * wp.exp(delta[i, 0])

**Step 2 — The state batch: the kernel and its sizes.**
A ``WarpStateBatch`` is constructed with the kernel, the state buffer and the
sizes that shape the kernel's arrays: ``ambient_size=1`` float stored per
state and ``tangent_size=1`` float per step (step 6 builds it). Like every
batch, it starts with 0 active states.

.. code-block:: python

   states = WarpStateBatch(positive_plus_kernel, data=states_gpu, ambient_size=1,
                           tangent_size=1, capacity=states_capacity)

**Step 3 — Define the factors.**
Two custom factors in log space, a kernel each: a prior on ``x_0`` and a
log-ratio between consecutive states, written as in the custom factor example
(data by ``factor_ids[t]``, states by ``states[t, k]``, outputs by ``t``). Step
6 builds a ``WarpFactorBatch`` from each.

.. source: ../../python/examples/custom_warp_state.py | :pyobject: log_ratio_kernel

.. code-block:: python

   @wp.kernel
   def log_ratio_kernel(measurements: wp.array(dtype=wp.float32),
                        factor_ids: wp.array(dtype=wp.int32), states: wp.array2d(dtype=wp.uint64),
                        residuals: wp.array2d(dtype=wp.float32),
                        jacobians: wp.array3d(dtype=wp.float32)):
       """residual = log(x_right / x_left) - m; two states."""
       t = wp.tid()
       left = scalar_at(states[t, 0])
       right = scalar_at(states[t, 1])
       residuals[t, 0] = wp.log(right) - wp.log(left) - measurements[factor_ids[t]]
       if jacobians.shape[0] > 0:
           jacobians[t, 0, 0] = -1.0
           jacobians[t, 0, 1] = 1.0

**Step 4 — Generate synthetic data.**
``positive_chain`` returns a growing positive chain, its log-ratio
measurements and a noisy initial guess.
The data comes from ``python/examples/example_utils/datasets.py``; the
generators are ordinary NumPy code and are not part of the lesson.

.. source: ../../python/examples/custom_warp_state.py | :start-at: # 1. | :end-before: # 2. | :dedent: 4

.. code-block:: python

   # 1. Synthetic data: growing positive chain, log-ratio measurements, noisy guess.
   chain = datasets.positive_chain(num_states=128)
   num_states = len(chain.gt)

**Step 5 — Upload to the GPU.**
States and factor data go to Warp arrays.

.. source: ../../python/examples/custom_warp_state.py | :start-at: # 2. | :end-before: # 3. | :dedent: 4

.. code-block:: python

   # 2. Upload states and factor data as Warp arrays.
   states_gpu = wp.array(chain.initial, dtype=wp.float32)
   log_ratios_wp = wp.array(chain.measurements, dtype=wp.float32)
   prior_wp = wp.array(chain.gt[:1], dtype=wp.float32)

**Step 6 — Build the custom state and factor batches.**
The custom state batch wraps the Warp array; the factors read
``[x_i, x_{i+1}]`` and ``x_0``. Custom batches follow the same capacity rule
as the built-in ones: 0 active entries until ``set_num_*`` is called.

.. source: ../../python/examples/custom_warp_state.py | :start-at: # 3. | :end-before: # 4. | :dedent: 4

.. code-block:: python

   # 3. The custom state batch and the two custom factor batches.
   #    Capacity vs. active count. A batch is constructed with its capacity: how many states (or
   #    factors) its bound device buffers hold. The capacity is fixed for the batch's lifetime;
   #    size it once for the largest problem you expect. Right after construction nothing is
   #    active: set_num_active_states / set_num_active_factors set the active count, how many of
   #    the first slots the next solve uses (a solve without it throws). The setter is host-only
   #    (no allocation, no device work) and may change the count between solves up to the capacity,
   #    which is what lets a real-time application allocate once and reuse the same buffers every
   #    frame while the problem size changes. This example solves every slot once, so each active
   #    count equals its capacity.
   states_capacity = num_states  # every slot solved: active = capacity
   between_capacity = num_states - 1
   prior_capacity = 1
   states = WarpStateBatch(positive_plus_kernel, data=states_gpu, ambient_size=1,
                           tangent_size=1, capacity=states_capacity)
   between = WarpFactorBatch(log_ratio_kernel, inputs=[log_ratios_wp], residual_size=1,
                             state_sizes=[1, 1], capacity=between_capacity)
   prior = WarpFactorBatch(log_prior_kernel, inputs=[prior_wp], residual_size=1,
                           state_sizes=[1], capacity=prior_capacity)
   num_between_factors = between_capacity
   num_prior_factors = 1
   states.set_num_active_states(num_states)  # active counts
   between.set_num_active_factors(num_between_factors)
   prior.set_num_active_factors(num_prior_factors)
   between_pointers = []
   for i in range(num_states - 1):
       between_pointers.append(states.state_device_ptr(i))
       between_pointers.append(states.state_device_ptr(i + 1))

**Step 7 — Assemble the problem.**
Register the state batch and both factor batches.

.. source: ../../python/examples/custom_warp_state.py | :start-at: # 4. | :end-before: # 5. | :dedent: 4

.. code-block:: python

   # 4. Problem.
   problem = pycunls.Problem()
   problem.add_state_batch(states)
   problem.add_factor_batch(between, between_pointers)
   problem.add_factor_batch(prior, [states.state_device_ptr(0)])
   assert problem.check_consistency(), "Problem consistency check failed"

**Step 8 — Solve with Levenberg-Marquardt.**
Same solver as in the previous examples; every step goes through the custom
``plus``.

.. source: ../../python/examples/custom_warp_state.py | :start-at: # 5. | :end-before: # 6. | :dedent: 4

.. code-block:: python

   # 5. Solve with Levenberg-Marquardt.
   options = pycunls.LevenbergMarquardtMinimizerOptions()
   options.base_options.max_num_iterations = 30
   options.base_options.state_tolerance = 1e-8
   options.base_options.cost_tolerance = 1e-8
   options.initial_lambda = 1e-3
   stream = pycunls.CudaStream()
   wp.synchronize_stream(wp.get_stream())  # uploads ran on Warp's stream: finish them first
   summary = pycunls.LevenbergMarquardtMinimizer(options).minimize(stream, problem)  # syncs

**Step 9 — Report and check.**
Errors are compared in log space; all states must stay positive.

.. source: ../../python/examples/custom_warp_state.py | :start-at: # 6. | :end-before: if __name__ | :dedent: 4

.. code-block:: python

   # 6. Report and check (errors measured in log space).
   optimized = states_gpu.numpy()
   mse_before = metrics.mse(np.log(chain.initial), np.log(chain.gt))
   mse_after = metrics.mse(np.log(optimized), np.log(chain.gt))
   report.print_summary(
       "Custom Warp State Batch Example (positive-scalar manifold)", summary,
       Num_states=num_states, Log_MSE=f"{mse_before:.6f} -> {mse_after:.6f}",
       Range_gt=f"[{chain.gt.min():.2f}, {chain.gt.max():.2f}]",
       Range_opt=f"[{optimized.min():.2f}, {optimized.max():.2f}]")
   report.check(mse_after < 0.01 * mse_before and optimized.min() > 0,
                "log error did not decrease or a state left the manifold")
