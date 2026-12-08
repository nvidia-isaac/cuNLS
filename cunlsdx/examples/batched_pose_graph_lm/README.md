# Example: batched Levenberg-Marquardt on pose graphs

Solves 4096 independent least-squares problems at once with Levenberg-Marquardt (LM). Each problem
is a small SE(2) pose graph: a ring of 8 poses joined by relative-pose measurements (between
factors), with one pose fixed. Every problem converges in about 6 steps.

Names used throughout: a **problem** is one pose graph; a **factor** is one edge (one residual
block); `OptimizerState` is the per-problem state of cuNLSDx's step control; `LinearizedProblem` is
every problem linearized at one set of poses (residuals, Jacobians, H, g, cost).

This is the loop an engine such as Warp's `warp.optim.least_squares` runs around cuNLSDx. cuNLSDx
supplies the math: residuals and Jacobians, the normal equations, x ⊞ δ, and judging each step. The
engine owns the buffers, the kernel launches, the linear solver and when to stop.

## Reading order

| File | What it shows |
|---|---|
| [`main.cu`](main.cu) | **Start here.** The LM loop, with a table of which kernel calls which cuNLSDx function. |
| [`problem.cuh`](problem.cuh) | What is solved: the problems, how poses are stored and how they map to unknowns, the data kept per problem. |
| [`linearize.cuh`](linearize.cuh) | Residuals and Jacobians (`factor::`), then H = Σ JᵀJ and g = Σ Jᵀr (`normal::AddToNormalEquationsWarp`). |
| [`lm_step.cuh`](lm_step.cuh) | The step: damp and solve (H + λD) δ = −g, measure δ, trial = x ⊞ δ (`manifold::SE2Plus`), accept. |
| [`step_control.cuh`](step_control.cuh) | Judging the step: `step::Begin`, `step::Decide` (take or reject, converged, next λ), `step::Finish`. |
| [`utils/`](utils) | Not cuNLSDx: the dense linear solver, the engine's own choice (`linear_solver.cuh`: cuSolverDx `posv` or a small Cholesky), CUDA checks, buffers and a timer, the synthetic test data, the printed report. |

## The loop in one picture

```text
linearize at x                                   linearize.cuh
step::Begin                                      step_control.cuh
repeat while some problem is active:
  solve (H + λD) δ = -g, measure δ                lm_step.cuh
  trial = x ⊞ δ                                   lm_step.cuh
  linearize at trial (+ actual cost reduction)    linearize.cuh
  step::Decide: take or reject, converged?, λ     step_control.cuh
  taken: x = trial, its linearization = current   lm_step.cuh
step::Finish                                     step_control.cuh
```

Each iteration linearizes once, at the trial poses. If the step is taken, that linearization is the
one the next step starts from, so the problem is never evaluated twice at the same poses.

## Build and run

From `cunlsdx/`:

```bash
cmake -S . -B build && cmake --build build -j
./build/examples/cunlsdx_batched_pose_graph_lm   # or: ctest --test-dir build -R batched_pose_graph
# with cuSolverDx (MathDx 25.06+):
cmake -S . -B build -DCUNLSDX_MATHDX_DIR=/path/to/nvidia-mathdx/25.06
```

It prints the mean cost before and after and the number of converged problems, and exits non-zero if
the solve misses the noise floor. [Tutorial 3](../../docs/tutorials/03_lm_solve.md) walks through
the same solve step by step.
