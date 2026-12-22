###############################################################################
PyTorch: manifolds, factors and differentiable solves
###############################################################################

``pycunls.torch`` makes a cuNLS solve a layer of a PyTorch model. You write
factors in PyTorch on cuNLS's manifolds, build the problem from tensors in the
model's ``forward``, and get a solution that is differentiable with respect to
everything the problem was built from. The solve runs in cuNLS (batched, on the
GPU); Jacobians come from PyTorch's autodiff, so you never write one.

.. code-block:: bash

   pip install torch --index-url https://download.pytorch.org/whl/cu130   # a CUDA 13 build
   pip install "pycunls-cu13[torch]"

``pycunls.torch`` is pure Python on PyTorch's public API (2.9 or newer); it
links nothing of PyTorch, so one ``pycunls`` wheel serves every PyTorch release.
Without PyTorch, ``import pycunls`` works as before and ``import pycunls.torch``
says how to install it.

===============================================================================
States live on manifolds
===============================================================================

A pose is not a vector: adding a vector to a rotation matrix leaves the
rotations. The solver moves every state on its manifold with ``x ⊞ δ``, a step
``δ`` in the tangent space at ``x``; for the groups ``x ⊞ δ = x Exp(δ)`` (the
right perturbation, as the C++ state batches). The inverse is ``x ⊟ y =
Log(y⁻¹ x)``: the tangent vector that takes ``y`` to ``x``. A residual written as
``⊟`` (``log()`` of a relative transform) is zero exactly where the factor is
satisfied and has one entry per degree of freedom.

Only the built-in manifolds exist; a new one is added in C++ (a state batch)
and then exposed here.

===============================================================================
The types
===============================================================================

=============================  ==================================  =========================================  ==========================
Kind                           Value (``.matrix()``)               Tangent, by ``log()`` / ``exp(xi)``          Named slices
=============================  ==================================  =========================================  ==========================
``pt.Vector(n)``               a tensor ``[..., n]``               the vector                                 —
``pt.SO2``                     ``[..., 2, 2]`` rotation             ``[θ]``                                    ``ROTATION``
``pt.SE2``                     ``[..., 3, 3]`` ``[R t; 0 1]``      ``[v_x, v_y, θ]``                          ``TRANSLATION``, ``ROTATION``
``pt.Sim2``                    ``[..., 3, 3]`` ``[sR t; 0 1]``     ``[u_x, u_y, θ, λ]``, ``λ = log s``        ``TRANSLATION``, ``ROTATION``, ``SCALE``
``pt.SO3``                     ``[..., 3, 3]`` rotation             ``[ω]`` (rotation vector)                  ``ROTATION``
``pt.SE3``                     ``[..., 4, 4]`` ``[R t; 0 1]``      ``[ω, v]``                                 ``ROTATION``, ``TRANSLATION``
``pt.Sim3``                    ``[..., 4, 4]`` ``[sR t; 0 1]``     ``[ω, u, λ]``, ``λ = log s``               ``ROTATION``, ``TRANSLATION``, ``SCALE``
``pt.Articulation(topology)``  ``q.joint_q``, link poses            the topology's ``joint_qd`` order          —
=============================  ==================================  =========================================  ==========================

Each group (``pt.SE3`` and the others) is a class with three roles: the
annotation of a factor's state argument, the kind of ``Problem.add_state``, and
the value type. A value is a batch of elements held as one tensor, the
textbook homogeneous matrix (for the similarity groups ``[sR t; 0 1]``, acting
as ``p ↦ sRp + t``, whatever the C++ storage layout).

**Build and read values from well-understood quantities**, so you never need
the tangent layout to make a value:

==============  ===========================================================================  ===========================================
Group           Build                                                                        Read
==============  ===========================================================================  ===========================================
``SO2``         ``from_angle(theta)``, ``from_matrix(R)``                                    ``.angle()``, ``.matrix()``
``SO3``         ``from_quaternion(q, order=)``, ``from_rotvec(r)``, ``from_matrix(R)``       ``.quaternion(order=)``, ``.rotvec()``
``SE2``         ``from_xytheta(x, y, theta)``, ``from_rt(R, t)``, ``from_matrix(T)``         ``.rotation``, ``.translation``
``SE3``         ``from_rt(R, t)``, ``from_quaternion(q, t, order=)``, ``from_matrix(T)``     ``.rotation``, ``.translation``
``Sim2/Sim3``   ``from_rts(R, t, s)``, ``from_matrix(S)``                                    ``.rotation``, ``.translation``, ``.scale``
==============  ===========================================================================  ===========================================

- ``order`` of a quaternion is required, ``"xyzw"`` (scipy, articulations) or
  ``"wxyz"``: a wrong guess would fail silently.
- ``from_matrix(M)`` wraps ``M`` without a copy (the shape is checked, the
  values are not); ``from_matrix(M, project=True)`` makes a roughly valid
  matrix exact, differentiably. ``.matrix()`` returns the tensor (no copy).
- There are no Euler angles: convert with a library you trust and pass a
  matrix or a quaternion.

===============================================================================
Tangent vectors
===============================================================================

You meet the tangent layout only when reading the numbers of ``log()`` /
``minus()`` or giving a whole tangent vector to ``exp``. Use the named slices
(``xi[..., pt.SE3.ROTATION]``), or give ``exp`` the parts by name, so no order
is involved:

.. code-block:: python

   X = pt.SE3.exp(rotation=w, translation=v)       # w, v [..., 3]
   S = pt.Sim3.exp(rotation=w, translation=u, scale=lam)

The solver does not care about the order of a residual's entries; per-entry
weights go with the named slices.

===============================================================================
Operations
===============================================================================

Every value is a batch: ``X.shape`` is the batch shape, and every operation is
element-wise over it and broadcasts like PyTorch.

==================================  ======================================================================
Operation                           Meaning
==================================  ======================================================================
``G.identity(*batch, device=)``     identity elements
``G.exp(xi)``, ``G.exp(**parts)``   ``Exp(ξ)``
``X.log()``                         ``Log(X)`` ``[..., d]``
``X.inv()``                         inverses
``X @ Y``                           composition (values of the same group)
``X.act(p)``                        the elements acting on points ``p [..., 2 or 3]``
``X.between(Y)``                    ``X⁻¹ Y``
``X.plus(xi)``, ``X.minus(Y)``      ``X Exp(ξ)`` (the solver's ⊞), ``Log(Y⁻¹ X)`` (⊟)
``X.adjoint()``                     ``Ad(X)`` ``[..., d, d]``
``X[idx]``, ``G.stack``, ``G.cat``  batch indexing and joining (torch functions take tensors, not values)
==================================  ======================================================================

.. code-block:: python

   X = pt.SE3.from_rt(R, t)        # R [B, N, 3, 3], t [B, N, 3]  ->  X.shape == (B, N)
   X[:, -1]                        # (B,): each instance's last pose
   X[:, :-1].between(X[:, 1:])     # (B, N-1): relative poses, one per edge
   X[0, 0].act(points)             # points [K, 3] -> [K, 3]

Points move with ``act``, not ``@``: with a tensor operand ``torch.compile``
would not reach the group's method inside the solver's autodiff and would run
the factor uncompiled, so ``X @ tensor`` raises with this fix.

===============================================================================
Writing a factor
===============================================================================

A factor is a ``torch.nn.Module`` subclass, ``pt.Factor``, whose
``residual`` maps a batch of factors to ``[n, m]`` residuals. The signature
declares it:

- arguments annotated with a state kind (``pt.SE3``, ``pt.Vector(3)``,
  ``pt.Articulation``) are the states one factor connects, in slot order; they
  arrive as values (an ``SE3``, a tensor, an articulation value);
- the other arguments are data (``Problem.add_factor`` keywords).
  ``pt.Data(3)`` gives an entry shape (values then broadcast, a number fills
  it), ``pt.Data(pt.SE3)`` group-valued data (a value or its matrices),
  ``pt.Data(dtype=torch.int32)`` indices; a Python default makes data
  optional.

Its parameters (``nn.Parameter``, submodules) train through the solve.
pycunls.torch ships no factor library: the examples below
(``python/examples/torch_factors.py``) show the patterns; copy the closest.

The minimal factor:

.. literalinclude:: ../../python/examples/torch_factors.py
   :language: python
   :pyobject: VectorPrior

Group-valued data and a ``log()`` residual (a pose graph). Write the relative
pose as ``a.between(b)``: it is also the faster evaluation order.

.. literalinclude:: ../../python/examples/torch_factors.py
   :language: python
   :pyobject: PoseBetween

Moving points; one pose shared by K factors (the factor count comes from the
data, ``add_factor(PointToPlane(), pose, target=p, source=q, normal=n)`` with
``[K, 3]`` data):

.. literalinclude:: ../../python/examples/torch_factors.py
   :language: python
   :pyobject: PointToPlane

A learnable parameter:

.. literalinclude:: ../../python/examples/torch_factors.py
   :language: python
   :pyobject: Reprojection

A network inside the residual:

.. literalinclude:: ../../python/examples/torch_factors.py
   :language: python
   :pyobject: LearnedOdometry

Mixed state kinds:

.. literalinclude:: ../../python/examples/torch_factors.py
   :language: python
   :pyobject: ConstantVelocity

**What the solver does with it.** Jacobians come from ``torch.func`` through
each state's ``x ⊞ δ`` at ``δ = 0`` (forward or reverse mode,
``Factor.jacobian``), compiled with ``torch.compile`` and replayed as CUDA
graphs once a problem structure is reused. A factor whose code does not
compile into one graph (``.item()``, Python branches on values) still runs, but
slower; the solver warns once.

===============================================================================
Problems and solutions
===============================================================================

.. code-block:: python

   p = pt.Problem(batch_size=B)                       # or pt.Problem() for one instance
   x = p.add_state(pt.SE3, N, init=init, fixed=0)     # init: a pt.SE3 [B, N] or its matrices
   v = p.add_state(pt.Vector(6), N - 1)
   p.add_factor(velocity_factor, x[:-1], v, x[1:], dt=0.1)
   sol = solver(p)                                    # solver = pt.Solver(), a submodule
   sol[x]                                             # a pt.SE3 [B, N]; sol[x].matrix() its tensor

- States connect like tensor slices (``x[:-1]``, ``x[1:]``, ``x[-1]``,
  ``x[[0, 4]]``); a single state (an integer index, or a set of one state)
  broadcasts to every factor.
- Counts may differ per instance (``count=horizons + 1``): values come padded,
  ``sol[x]`` is padded with identities and ``sol.mask(x)`` tells the real
  rows. Problems that differ beyond counts join with ``pt.Problem.batch``.
- ``weight=`` scales factors (a value: it gets a gradient), ``loss=`` a robust
  loss by name (``loss="cauchy", loss_scale=0.1``; also ``"huber"``,
  ``"soft_l1"``, ``"tukey"`` or a ``pycunls`` loss batch), ``add_constraint`` adds equality or inequality
  constraints and ``bounds=`` box bounds (solved by the augmented Lagrangian).
- ``pt.Solver`` options: ``method`` (``"lm"``, ``"gn"``), ``iterations`` (a
  fixed budget: nothing read back, capturable in a CUDA graph),
  ``linear_solver`` (e.g. ``"BlockTridiagonal"`` for trajectories),
  ``backward_damping``, and any minimizer option by name. Each problem
  structure is set up once: create factors once (as submodules), not per call.

===============================================================================
Articulated robots
===============================================================================

``pt.Articulation(topology)`` states are a robot's joint coordinates. A factor
reads them as an articulation value: ``q.link(i)`` is a link's world pose (an
``SE3``) from the solver's forward kinematics (C++, nothing in PyTorch),
``q.joint_q`` the coordinates, ``q.joint(j)`` one joint's. Annotate with the
class ``pt.Articulation``: the connected state set gives the robot.

.. literalinclude:: ../../python/examples/torch_factors.py
   :language: python
   :pyobject: GraspPose

.. literalinclude:: ../../python/examples/torch_factors.py
   :language: python
   :pyobject: Posture

===============================================================================
Data and gradients
===============================================================================

``solver(p)`` is differentiable by implicit differentiation at the solution:
one extra linear solve with the solve's Gauss-Newton matrix (``SolutionGradient``
of the C++ library). Gradients reach the factors' parameters, the data, the
weights, and the values of fixed states. The initial values of free states get
zero gradients: the solution does not depend on them.

The gradient is exact at zero residual and for linear least squares;
otherwise it drops the second-order residual terms of the Hessian (a bias
proportional to the residual at the solution). With bounds, a component at an
active bound has zero sensitivity; constraints are differentiated through their
augmented-Lagrangian rows. ``solver.backward_summary`` tells whether every
subproblem converged.

Group-valued inputs get the gradient of their matrices. To learn a pose,
predict a tangent vector and build the value with ``exp``:

.. code-block:: python

   out = odometry_net(images)                                       # [n, 6]
   delta = pt.SE3.exp(rotation=out[:, :3], translation=out[:, 3:])
   p.add_factor(pose_between, x[:-1], x[1:], delta=delta)

===============================================================================
Optimizing manifold values with torch.optim
===============================================================================

``pt.ManifoldParameter`` makes a group value a parameter of any
``torch.optim`` optimizer, in any loss, with no change to the training loop:

.. code-block:: python

   class Calibrated(torch.nn.Module):
       def __init__(self):
           super().__init__()
           self.extrinsic = pt.ManifoldParameter(pt.SE3.identity())

       def forward(self, scan, points):
           return chamfer(self.extrinsic.value.act(points), scan)

   opt = torch.optim.Adam(model.parameters(), lr=1e-2)
   for batch in data:                    # a standard loop
       model(*batch).backward()
       opt.step()
       opt.zero_grad()

The optimizer sees ``delta``, a tangent vector; the value is
``base ⊞ delta``. After every step of an optimizer that owns ``delta`` the step
is folded into ``base`` (a PyTorch optimizer step post-hook), so each step is a
gradient step in the tangent space followed by the exponential. It works with
SGD, Adam (default, ``foreach``, ``fused``), LBFGS and any
``torch.optim.Optimizer``; other optimizers call ``rebase()`` themselves.
``rebase=False`` keeps the base fixed. Adam's running averages are kept across
a rebase (an error of order ``|delta|`` per step, negligible at ordinary
learning rates). A ``ManifoldParameter`` can feed a solve as group data or a
fixed state's ``init``.

===============================================================================
Rules and pitfalls
===============================================================================

1. Return ``log()`` / ``minus()`` residuals, not matrix differences.
2. Do not normalize states in a residual; the solver keeps them on the
   manifold.
3. Batched operations only: no ``.item()``, no Python branches on values, no
   loops over factors (the solver warns when a factor does not compile into one
   graph).
4. ``SO3`` / ``SE3`` ``log()`` is valid at every angle; ``Sim3.log()`` not near a
   half-turn.
5. Residual entries are summed squared: scale them (``weight=`` or within the
   residual) so one unit means the same in every entry.
6. A ``residual`` that returns a group value raises: return its ``log()``.

===============================================================================
Examples
===============================================================================

- ``python/examples/torch_factors.py``: the factors above, each with a small solve.
- ``python/examples/learned_registration.py``: a network sets the weights and
  corrections of point-to-point factors; trained through the solve.
- ``python/examples/neural_dynamics_mpc.py``: a learned dynamics correction
  inside a quadrotor MPC, trained from the executed trajectories.

The C++ backward pass these build on, ``SolutionGradient`` (also in ``pycunls``
for problems built with factor batches), is documented in
:doc:`api/minimizer`.
