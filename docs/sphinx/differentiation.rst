Differentiating a solve
=======================

A solve is a function of its inputs: the solution ``x*`` of a problem depends on the factors'
data (measurements, targets, weights), on the values of its constant states, and on the
parameters of the factors' models. cuNLS differentiates it by *implicit differentiation*: at the
solution the cost's gradient vanishes, so the gradient of a loss ``L(x*)`` with respect to every
input follows from one extra linear solve with the minimizer's own system. It costs about one
iteration, whatever the number of iterations of the solve, and needs no memory per iteration.

What is differentiable
----------------------

=========================================================  ==========================================
Input                                                      Gradient
=========================================================  ==========================================
Factor data (measurements, references, targets)            yes for PyTorch factors and built-ins
                                                           with a PyTorch reference residual
                                                           (others: an error naming the fix)
Factor weights                                             yes
Values of constant (fixed) states                          yes (see below)
Parameters of factors written in PyTorch                   yes
Initial values of free states                              exactly zero: the solution does not
                                                           depend on them locally
Structure (connections, counts), loss type, options        no
=========================================================  ==========================================

The gradient uses the Gauss-Newton Hessian of the solve: it is exact for linear least squares and
at zero residual, and approximate (the second-order residual terms are dropped) where factors
disagree strongly at the solution.

* **Robust losses** (``pycunls.torch``): exact, ρ'' included (the solve's Hessian drops a loss's
  negative curvature, as Ceres does; the gradient does not). The low-level
  :class:`pycunls.SolutionGradient` freezes the robust weights: its outputs leave ρ'' out.
* **Fixed states** (``pycunls.torch``): exact where PyTorch evaluates the residual (PyTorch
  factors, built-ins with a reference residual); through a factor only C++ evaluates, the part
  through its Jacobian (how the fixed state changes the free states' Jacobian) is missing, which
  is exact where that factor's residual is zero.
* **Box bounds** (:class:`pycunls.AugmentedLagrangianMinimizer`): components held at an active
  bound have zero sensitivity.
* **Constraints**: differentiated through their augmented-Lagrangian rows at the final multipliers
  and penalties, the KKT sensitivity up to O(1/penalty).
* **Gauge freedom**: the gradient of a gauge-invariant loss is exact; otherwise hold a state
  constant, or set a damping (``SolutionGradient(minimizer, damping=...)``,
  ``pt.Solver(backward_damping=...)``).

PyTorch: a solve as a layer
---------------------------

``pycunls.torch`` builds problems from tensors inside a model's ``forward`` and solves them with
``pt.Solver``, an ``nn.Module`` (``torch.compile`` and CUDA graphs supported). Two ways to learn
through a solve, each with an example:

* **The network predicts the factors' inputs** (measurements, targets, weights):
  ``python/examples/learned_registration.py`` predicts a confidence and a correction for every
  point correspondence of a registration (``--factor builtin|custom``).
* **The network is inside a factor** (its residual): ``python/examples/neural_dynamics_mpc.py``
  learns a dynamics correction through a batched MPC (``--dynamics hybrid|torch``: a built-in
  with a PyTorch correction, or a factor written in PyTorch).

.. code-block:: python

   import torch
   import pycunls.torch as pt

   class Registration(torch.nn.Module):
       def __init__(self):
           super().__init__()
           self.net = torch.nn.Linear(7, 4)            # (q, p, score) -> weight, correction
           self.solver = pt.Solver(iterations=10)

       def forward(self, q, p, score, counts):         # [B, K, 3], [B, K, 3], [B, K], [B]
           out = self.net(torch.cat([q, p, score[..., None]], -1))
           weight = torch.nn.functional.softplus(out[..., 0])
           prob = pt.Problem(batch_size=q.shape[0])
           pose = prob.add_state(pt.SE3, 1)
           prob.add_factor(pt.PointToPoint(), pose, target=p - out[..., 1:], source=q,
                           weight=weight, count=counts)  # counts[b] factors of scene b's pose
           return self.solver(prob)[pose]              # [B, 1, 4, 4], differentiable

* **Building.** ``add_state(kind, count, init=, fixed=, bounds=, name=)`` returns states that
  slice like tensors to connect factors (``x[:-1]``, ``x[1:]``); ``add_factor(factor, *states,
  weight=, loss=, **data)`` takes the factor's data by name; ``add_constraint`` adds equality or
  inequality constraints. Values are ``[count, ...]`` / ``[n, ...]`` for one instance and get a
  leading ``B`` with ``Problem(batch_size=B)``; size-1 dimensions broadcast. The number of
  factors n is the most states a slot connects, else ``count=``, else the data's factor
  dimension (one state broadcasts to every factor).
* **Instances of different sizes** use the same code: give counts per instance
  (``add_state(kind, horizons + 1, ...)``, ``add_factor(..., count=K)`` with ``[B]`` tensors).
  Indices apply to each instance's own states (``x[:-1]``, ``x[-1]``, ``fixed=0``), values come
  padded to the largest count, and ``sol[x]`` returns padded values with ``sol.mask(x)``.
* **Weights** (a number or per factor ``[n]`` / ``[B, n]``) are values like the data: they get
  gradients (learned confidences), and new weight values never set the problem up again.
* **States.** ``pt.Vector(d)`` and the matrix Lie groups ``pt.SO2``, ``pt.SE2``, ``pt.Sim2``,
  ``pt.SO3``, ``pt.SE3``, ``pt.Sim3`` (values as matrices, right perturbation, cuNLS's tangent
  orders: SE(2) [v_x, v_y, θ], Sim(2) [u_x, u_y, θ, λ], SE(3) [ω, v], Sim(3) [ω, u, λ]), with
  their Lie maps for custom factors (``pt.se2_log``, ``pt.sim3_exp``, ...).
* **Factors.** A ``pt.Factor``'s ``residual`` declares its states by annotation (``pt.SE3``,
  ``pt.SE2``, ``pt.Vector(d)``, ...); the other arguments are its data (``pt.Data(*shape)`` lets
  numbers broadcast). Built-ins with differentiable data: the priors and betweens of every
  group (``pt.SE3Prior()``, ``pt.SE3Between()``, ``pt.SO2Prior()``, ..., ``pt.Sim3Between()``),
  ``pt.VectorPrior()``,
  ``pt.VectorBetween()``, ``pt.PointToPoint()``,
  ``pt.PointToPlane()``, ``pt.Reprojection()``, ``pt.PnP()``; any other ``pycunls`` factor batch
  through ``pt.Builtin`` (its weights differentiate, its data not). A hybrid factor adds a
  PyTorch correction to parts of a built-in's residual: its ``__init__`` calls
  ``super().__init__(base=pt.Quadrotor(params))`` and its ``residual`` returns
  ``pt.Quadrotor.Correction(velocity=...)``. Write per-item matrix products with
  ``pt.mm`` / ``pt.mv``, not ``@``. Create factors once (as submodules), not per call.
* **Articulated robots.** ``pt.Articulation(topology)`` states (values ``joint_q``) with
  ``pt.LinkPosition``, ``pt.LinkOrientation``, ``pt.LinkPose`` and ``pt.Posture``: their targets,
  points / offsets and per-row weights are differentiable (``link`` is an int index). For
  example, IK through a network-predicted target::

      q = p.add_state(pt.Articulation(topology), 1, init=q0)
      p.add_factor(pt.LinkPose(topology), q, link=hand, target=net(image))   # 7 floats
      p.add_factor(pt.Posture(topology), q, target=q0, row_weight=0.1)

* **Batches of different factor graphs** (other factors or state sets per instance): build one
  problem per instance or group and join them with ``pt.Problem.batch([...])``; read with
  ``sol[x]`` / ``sol.mask(x)``, ``sol.split(x)``, or ``sol.flat(x)`` with ``sol.counts(x)``.
  ``pt.Solver`` sets each structure up once; identical instances share one analysis.
* **Exactness.** The gradient differentiates the cost's gradient exactly (through the factors'
  residuals, their Jacobians, weights and robust losses): it is exact up to the Gauss-Newton
  Hessian of the solve, at any residual. Constraints are differentiated through their
  augmented-Lagrangian rows.

C++ and the low-level Python API
--------------------------------

:class:`pycunls.SolutionGradient` (C++ ``cunls::SolutionGradient``) differentiates the solutions
of one minimizer (any :class:`pycunls.Minimizer`, or a :class:`pycunls.AugmentedLagrangianMinimizer`);
the minimizer itself knows nothing about gradients:

.. code-block:: python

   gradient = pycunls.SolutionGradient(minimizer)           # damping=0.0: the exact gradient
   minimizer.minimize(stream, problem)
   gradient.initialize(stream, problem)                     # once per structure: sizes buffers
   torch.from_dlpack(gradient.solution_cotangents(0)).copy_(dL_dx)   # dL/dx*, tangent rows
   summary = gradient.backward(stream, problem)             # one linear solve
   rbar = torch.from_dlpack(gradient.residual_cotangents(0))         # dL/dr of factor batch 0

1. Write ``dL/dx*`` into ``solution_cotangents(k)`` (C++ ``SolutionCotangents(k)``), a CUDA
   array with one row per state in tangent coordinates.
2. Call ``backward``. It returns a :class:`pycunls.BackwardSummary`: the worst
   :class:`pycunls.BackwardStatus` over the subproblems (``Ok``, ``NoFreeStates``,
   ``NotConverged``, ``SingularSystem``) and a message with the fix.
3. Read ``residual_cotangents(i)``: ``dL/dr`` of every factor's raw residuals. The gradient of any
   input ``z`` of a factor is ``(∂r/∂z)ᵀ r̄`` plus, at a nonzero residual, ``-rᵀ ∂(Jλ)/∂z``
   with ``adjoints(k)`` (λ per state), and with a robust loss its ρ'' term: ``pycunls.torch``
   adds both. ``constant_state_gradients(k)`` is the constant states' part through the residual
   values (the same two terms are left out). With every state constant all outputs are zero.

The buffers belong to the ``SolutionGradient`` and are sized by ``initialize``: a backward pass
allocates nothing and, with ``real_time``, reads nothing back, so it can be captured in a CUDA
graph (with any linear solver but ``BlockSparsePCG``, which reads its residual norm back and
raises when captured).
