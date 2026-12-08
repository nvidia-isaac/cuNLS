# cuNLSDx documentation

cuNLSDx is a set of device functions for nonlinear least squares, called from your own CUDA (or
NVRTC, or Warp) kernels. It is header-only, needs no runtime, and allocates nothing. This page is
the map: find the module you need, then read its reference page or follow a tutorial.

## How a solve is split

```text
            your kernels                         cuNLSDx                       your choice
  ┌───────────────────────────┐   ┌──────────────────────────────────┐   ┌──────────────────┐
  │ residuals + Jacobians     │──▶│ loss      robust weighting       │   │                  │
  │ (or cuNLSDx's factor::)   │   │ normal    H = ΣJᵀJ, g = ΣJᵀr ────┼──▶│ linear solver    │
  │                           │   │           dense / CSR / BSR      │   │ cuSolverDx, cuDSS│
  │ the loop, buffers,        │   │ manifold  x ⊞ δ, box bounds  ◀───┼───│ Warp tile_chol...│
  │ when to stop launching    │◀──│ step      take/reject, stop,     │   └──────────────────┘
  │                           │   │           damping                │
  │                           │   │ al        constraints (outer)    │
  └───────────────────────────┘   └──────────────────────────────────┘
```

You write the loop as a pipeline of kernels over all problems. cuNLSDx supplies the math and the
decisions that are easy to get wrong:

- **Robust weighting**: the Triggs correction.
- **Float32-safe step tests**.
- **Damping schedules**.
- **Stopping rules**: with their reasons.
- **Multiplier and penalty updates**: in the correct order.

## Reference: one page per module

| Module | Page | Use it for |
|---|---|---|
| `core` | [core.md](reference/core.md) | Fast loads and coalesced stores |
| `lie` | [lie.md](reference/lie.md) | Exp, Log, Jacobians, inverses of SO(3), SE(2), SE(3), Sim(2/3), SL(4) |
| `manifold` | [manifold.md](reference/manifold.md) | x ⊞ δ for vectors and groups; box bounds |
| `factor` | [factor.md](reference/factor.md) | Built-in residuals with analytic Jacobians (priors, betweens, motion, IMU, kinematics, ...) |
| `loss` | [loss.md](reference/loss.md) | Huber, Cauchy, Tukey, ...; weighting a residual block |
| `normal` | [normal.md](reference/normal.md) | Accumulating H and g into dense, CSR or BSR; step curvature |
| `step` | [step.md](reference/step.md) | LM / GN step control: take or reject, converge, stop, damping |
| `al` | [al.md](reference/al.md) | Augmented Lagrangian: constraints, multipliers, penalties |

Each page has the same layout: a summary, **Conventions**, an **At a glance** table, then one
short section per function with its exact signature.

## Tutorials: from one residual to a constrained solve

| # | Tutorial | You will learn |
|---|---|---|
| 1 | [Residuals and robust losses](tutorials/01_residuals_and_losses.md) | Evaluate a factor, apply a loss, compute the cost |
| 2 | [Normal equations](tutorials/02_normal_equations.md) | Accumulate H and g for many small problems, a warp per factor |
| 3 | [A complete LM solve](tutorials/03_lm_solve.md) | The whole batched solve: damping, your solver, x ⊞ δ, `step::Decide` |
| 4 | [Your own residuals and bounds](tutorials/04_custom_residuals_and_bounds.md) | Hand-written residuals; keep parameters inside a box |
| 5 | [Large sparse systems](tutorials/05_sparse_systems.md) | CSR for cuDSS, BSR for Warp / cuSPARSE |
| 6 | [Constraints](tutorials/06_constraints.md) | Equality and inequality constraints with the augmented Lagrangian |

The tutorials build on each other. Their code is checked by compiling it against the headers.
The complete runnable program is
[`examples/batched_pose_graph_lm/`](../examples/batched_pose_graph_lm/README.md).

## Conventions shared by every module

- **Device only**: functions are `__device__` (a few `__host__ __device__`). They allocate
  nothing, launch nothing, and compile with NVRTC.
- **Storage**: row-major. Lie group elements are stored as their ambient matrices (SE(3): 4 x 4);
  Jacobians are row-major with columns state by state.
- **Right perturbation**: x ⊞ δ = x Exp(δ). Every factor's Jacobian is taken this way.
- **One thread, one factor**: unless a function says *warp* (its name ends in `Warp`, and all 32
  lanes call it with the same factor). There are no batch forms: your kernel picks the factor and
  gathers its pointers.
- **Outputs may be `nullptr`** only where the reference says so.
- **float32**: the step tests and the losses are written to stay correct at float32 precision.

## Finding things fast (for agents)

- Every public name is in the **At a glance** table of exactly one reference page. Search the
  `reference/` folder for the name.
- Namespaces match the folders: `cunlsdx::step` lives in `include/cunlsdx/step/`.
- `#include "cunlsdx/cunlsdx.cuh"` includes everything; each header also compiles on its own.
