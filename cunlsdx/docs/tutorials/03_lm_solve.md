# 3. A complete Levenberg-Marquardt solve

**You will learn:** how to run a batched LM solve as a pipeline of kernels: the linear solver
is yours, and step control (take or reject, stop, damping) is cuNLSDx's.
**Modules:** [`step`](../reference/step.md), [`manifold`](../reference/manifold.md),
[`normal`](../reference/normal.md).
**Full code:** [`examples/batched_pose_graph_lm/`](../../examples/batched_pose_graph_lm/README.md)
(4096 pose graphs, which converge in about 6 steps; built and checked by `ctest`). Start with its
`main.cu`; the other files follow the sections of this page.

## Who does what

| Step, a kernel over all problems | Who |
|---|---|
| residuals, Jacobians, loss | you (or `factor::`), `loss::ApplyLoss` |
| H, g | `normal::AddToNormalEquationsWarp` |
| damping | `step::DiagonalDampingTerm` |
| solve (H + damping D) δ = −g | your linear solver |
| trial states x ⊞ δ | `manifold::SE2Plus` (or another group) |
| the step's measurements | `normal::StepCurvatureRow`, your reductions |
| take or reject, converged, stop, next damping | `step::Decide` |
| the loop, buffers, when to stop launching | you |

## The loop

```text
linearize at x                         (tutorials 1 and 2)
Begin                                  per problem: State, λ = rule.initial_damping_factor
repeat while some problem is active:
  Solve:     damp H's diagonal, solve for δ, measure δᵀHδ, δᵀDδ, |δ|²
  Plus:      trial = x ⊞ δ
  linearize at trial                   (cost, actual reduction, |g|² there)
  Decide:    per problem; if taken, trial (and its linearization) becomes current
Finish
```

The loop linearizes once per iteration, at the trial states. When a step is taken, the trial
linearization becomes the current one, so there is no second evaluation.

## Step control state

Each problem has a `step::State` and a damping factor λ. Store them as you like; the example keeps
them in one struct per problem, with the step's `step::StepMeasurements`:

```cpp
const step::DampingRule rule{1e-4f, 1e-10f, 1e10f, 2.f, 1.f / 3.f, 0.25f, 1e-6f};
const step::StepTolerances tolerances{1e-12f, 1e-10f, 1e-8f, 1e-3f};
const step::Policy policy{/*max_consecutive_rejections=*/10, /*max_iterations=*/0, false};

// after the first linearization, a thread per problem:
step::State state = step::Begin(cost, tolerances.cost_tolerance, /*frozen=*/false);
float damping_factor = rule.initial_damping_factor;  // λ
```

## Solve: damping and the step's curvature

A block per problem. Damp a copy of H, keep the undamped H for the measurements, and solve with
any dense solver. The example has cuSolverDx's `posv` and a small Cholesky (`SolveSpd` in its
`utils/linear_solver.cuh`):

```cpp
for (int idx = threadIdx.x; idx < kN * kN; idx += blockDim.x) {
  const int i = idx / kN, j = idx % kN;
  A[idx] = H[idx] +
           (i == j ? step::DiagonalDampingTerm(H[idx], damping_factor, rule.min_diagonal) : 0.f);
}
// b = -g; solve A δ = b in place (cuSolverDx posv, tile_cholesky, ...)
for (int i = threadIdx.x; i < kN; i += blockDim.x) {
  const normal::StepCurvature row = normal::StepCurvatureRow(H + i * kN, kN, delta, i);
  atomicAdd(&step_curvature, row.curvature);                    // δᵀHδ
  atomicAdd(&step_diagonal_curvature, row.diagonal_curvature);  // δᵀDδ
  atomicAdd(&step_norm_squared, delta[i] * delta[i]);           // |δ|²
}
```

If the solve fails, write NaN into δ: step control rejects a non-finite step, and the damping
grows.

## Trial states and their linearization

```cpp
manifold::SE2Plus(x + 9 * pose, delta + Column(pose), trial + 9 * pose);  // pose 0: copy
```

Then linearize at `trial` as in tutorials 1 and 2. While doing so, sum the **actual reduction**
residual by residual, using the residuals at x:

```cpp
float reduction = 0.f;
for (int i = 0; i < 3; ++i) reduction += (r_at_x[i] - r[i]) {
  * (r_at_x[i] + r[i]);
}
atomicAdd(&optimizer[problem].last_step.actual_reduction, 0.5f * reduction);
```

This is exact where residuals don't change. `cost - new_cost` would lose small reductions to
float32 rounding.

## Decide

A thread per problem:

```cpp
step::StepMeasurements m;
m.new_cost = new_cost;                          // cost at the trial states
m.actual_reduction = actual_reduction;
m.step_norm_squared = step_norm_squared;
m.step_diagonal_curvature = step_diagonal_curvature;
m.step_curvature = step_curvature;
m.gradient_norm_squared = gradient_norm_squared_at_x;
m.new_gradient_norm_squared = gradient_norm_squared_at_trial;
const bool take = step::Decide(step::kLevenbergMarquardt, rule, tolerances, policy, m,
                               damping_factor, state);
// take: copy trial -> x and the trial linearization -> current
```

`Decide` judges the step and handles everything that follows from the verdict:

- **Judging**: the gain ratio, with a fallback to the gradient where float32 can't resolve the
  cost.
- **Never takes a non-finite step**.
- **Convergence**: stops a converged problem, keeping the last step only if it didn't raise the
  cost.
- **Rejections**: counts them in a row and stops at the limit.
- **Damping**: sets λ for the next solve (`NextDampingFactor`).

Count the active problems (`state.active`) with an atomic. The engine stops launching when the
count reaches zero, or when its own iteration budget runs out.

## Finish

```cpp
step::Finish(state);  // still active: termination = kMaxIterations
bool ok = step::IsConverged(state.termination);
```

`state.termination` says why each problem stopped (codes in the
[reference](../reference/step.md#codes)).

## Variations

- **Gauss-Newton**: pass `step::kGaussNewton`, and skip the damping and the curvatures.
- **Your own acceptance test or a line search**: build a `step::StepDecision` yourself, then
  call `step::Advance` (with `policy.line_search` and `shortened`) and `step::NextDampingFactor`.
- **Large sparse problems**: [tutorial 5](05_sparse_systems.md).

## Check

Run the example: `ctest --test-dir build -R batched_pose_graph`. It prints the mean cost before
and after, and the number of converged problems (4096 of 4096).

**Next:** [4. Your own residuals and box bounds](04_custom_residuals_and_bounds.md).
