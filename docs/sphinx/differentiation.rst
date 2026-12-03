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
  constant, or set a damping (``SolutionGradient(minimizer, damping=...)``, ``SolveLayer(...,
  backward_damping=...)``).

PyTorch: a solve as a layer
---------------------------

``pycunls.torch`` declares the problem of one instance and solves it for a batch as a
differentiable layer (``torch.compile`` and CUDA graphs supported):

.. code-block:: python

   import torch, pycunls
   import pycunls.torch as pt

   class Range(pt.Factor):                         # an nn.Module: its parameters train
       def __init__(self):
           super().__init__()
           self.scale = torch.nn.Parameter(torch.tensor(1.0))

       def residual(self, p: pt.Vector(2), anchor: pt.Vector(2), r):   # batched [n, ...]
           return ((p - anchor).norm(dim=-1) - self.scale * r)[:, None]

   prob = pt.Problem()                             # one instance
   p = prob.state("p", pt.Vector(2), 1)
   a = prob.state("a", pt.Vector(2), 3, fixed=[0, 1, 2])
   prob.factor(Range(), p, a, data={"r": torch.ones(3)})

   layer = pt.SolveLayer(prob, batch_size=256)
   sol = layer(a=anchors, r=ranges)                # [256, 3, 2], [256, 3]
   loss(sol.p).backward()                          # anchors.grad, ranges.grad, the factor's scale

States slice like tensors to connect factors (``pose[:-1]``, ``pose[1:]``). A factor's
``residual`` declares its states by annotation (``pt.SE3``, ``pt.SO3``, ``pt.Vector(d)``); the
other arguments are its data. A hybrid factor adds a PyTorch correction to a built-in factor
(``pt.Builtin``). Write per-item matrix products with ``pt.mm`` / ``pt.mv``, not ``@``.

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
