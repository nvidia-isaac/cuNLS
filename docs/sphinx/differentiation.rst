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
Factor data (measurements, references, targets, weights)   yes
Values of constant (fixed) states                          yes
Parameters of factors written in PyTorch                   yes
Initial values of free states                              exactly zero: the solution does not
                                                           depend on them locally
Structure (connections, counts), loss type, options        no
=========================================================  ==========================================

The gradient uses the Gauss-Newton Hessian of the solve: it is exact for linear least squares and
at zero residual, and approximate (the second-order residual terms are dropped) where factors
disagree strongly at the solution.

* **Robust losses**: the gradient with the robust weights frozen at the solution (the solve drops
  a loss's negative curvature, as Ceres does).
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
``pt.Solver``, an ``nn.Module`` (``torch.compile`` and CUDA graphs supported):

.. code-block:: python

   import torch
   import pycunls.torch as pt

   class Range(pt.Factor):                         # an nn.Module: its parameters train
       def __init__(self):
           super().__init__()
           self.scale = torch.nn.Parameter(torch.tensor(1.0))

       def residual(self, p: pt.Vector(2), anchor: pt.Vector(2), r):   # batched [n, ...]
           return ((p - anchor).norm(dim=-1) - self.scale * r)[:, None]

   class Locator(torch.nn.Module):
       def __init__(self):
           super().__init__()
           self.range, self.solver = Range(), pt.Solver()

       def forward(self, anchors, ranges):         # [B, 3, 2], [B, 3]
           p = pt.Problem(batch_size=anchors.shape[0])
           pos = p.add_state(pt.Vector(2), 1)
           anchor = p.add_state(pt.Vector(2), 3, init=anchors, fixed=[0, 1, 2])
           p.add_factor(self.range, pos, anchor, r=ranges)
           return self.solver(p)[pos]              # [B, 1, 2]

   loss(Locator().cuda()(anchors, ranges)).backward()   # anchors.grad, ranges.grad, scale

* **Building.** ``add_state(kind, count, init=, fixed=, bounds=, name=)`` returns states that
  slice like tensors to connect factors (``x[:-1]``, ``x[1:]``); ``add_factor(factor, *states,
  weight=, loss=, **data)`` takes the factor's data by name; ``add_constraint`` adds equality or
  inequality constraints. Values are ``[count, ...]`` / ``[n, ...]`` for one instance and get a
  leading ``B`` with ``Problem(batch_size=B)``; size-1 dimensions broadcast.
* **Factors.** A ``pt.Factor``'s ``residual`` declares its states by annotation (``pt.SE3``,
  ``pt.SO3``, ``pt.Vector(d)``); the other arguments are its data (``pt.Data(*shape)`` lets
  numbers broadcast). Built-ins: ``pt.SE3Prior()``, ``pt.SE3Between()``, ``pt.VectorPrior()``,
  ``pt.VectorBetween()``, and any ``pycunls`` factor batch through ``pt.Builtin``. A hybrid factor
  adds a PyTorch correction to a built-in (its ``base``). Write per-item matrix products with
  ``pt.mm`` / ``pt.mv``, not ``@``. Create factors once (as submodules), not per call.
* **Batches of different structures.** Build one problem per instance (or per group of identical
  instances) and join them with ``pt.Problem.batch([...])``; read the solution with
  ``sol.split(x)``, or ``sol.flat(x)`` with ``sol.counts(x)`` / ``sol.instance_index(x)``.
  ``pt.Solver`` sets each structure up once; identical instances share one analysis.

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
   input ``z`` of a factor is ``(∂r/∂z)ᵀ r̄``. Read ``constant_state_gradients(k)`` for the
   constant states.

The buffers belong to the ``SolutionGradient`` and are sized by ``initialize``: a backward pass
allocates nothing and, with ``real_time``, reads nothing back, so it can be captured in a CUDA
graph.
