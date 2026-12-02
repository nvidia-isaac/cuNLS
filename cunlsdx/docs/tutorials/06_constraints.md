# 6. Constraints with the augmented Lagrangian

**You will learn:** how to add equality and inequality constraints to a least-squares solve with
the augmented Lagrangian (AL) method. The constraints become residuals of the usual solve, and
two short kernels per outer step update the multipliers and the penalties.
**Modules:** [`al`](../reference/al.md).

## The method in one paragraph

For constraints c(x) = 0 or c(x) ≤ 0:

1. Each constraint row, with multiplier λ and penalty ρ, becomes the residual √ρ (c + λ/ρ).
2. Solve the least-squares problem with these extra residuals: the inner solve, which is the LM
   loop of [tutorial 3](03_lm_solve.md).
3. Update λ ← λ + ρ c, and grow ρ where the violation did not shrink enough.
4. Repeat until every violation is within tolerance.

## The problem

For each of many problems, find the point closest to a target that lies inside the unit disk:
the constraint |p|² − 1 ≤ 0. The objective's residual is p − target (a
`factor::VectorPriorLinearize`).

## Inner solve: the constraint as a residual

In the linearization kernel, next to the objective:

```cpp
const float x = points[2 * p], y = points[2 * p + 1];
constraint_values[p] = x * x + y * y - 1.f;          // keep c for the outer step
float r[1] = {constraint_values[p]}, J[2] = {2.f * x, 2.f * y};
al::AugmentedLagrangianItem(r, J, /*num_rows=*/1, /*num_columns=*/2, multipliers + p,
                            penalties[p], /*constraint_scale=*/1.f, /*is_inequality=*/true);
atomicAdd(cost + p, 0.5f * r[0] * r[0]);
// accumulate r, J into H, g like any residual block (normal::AccumulateItem*)
```

An inequality that is inactive (c + λ/ρ ≤ 0) contributes nothing: its residual and Jacobian
become zero. For constraints that come in batches (a `FactorItems` batch with a thread per row),
use `al::AugmentedLagrangianRow` instead.

## Outer step, pass 1: multipliers and violations

After the inner solve, a thread per constraint row:

```cpp
const float violation = al::UpdateRow(constraint_values[p], /*is_inequality=*/true,
                                      penalties[p], /*update_multiplier=*/inner_solve_ok[p] != 0,
                                      multipliers[p]);
atomicMax(violation_bits + p, __float_as_uint(violation));  // the group's max violation
```

`penalties[p]` must be the penalty that the inner solve used. The violation is non-negative, so
`atomicMax` on its bits gives the max. Zero `violation_bits` before this pass.

## Outer step, pass 2: penalties

A thread per problem and constraint group, after pass 1:

```cpp
const al::PenaltyRule rule{/*sufficient_decrease=*/0.25f, /*growth_factor=*/10.f,
                           /*max_penalty=*/1e8f, /*stagnation_ratio=*/0.9f};
const float violation = __uint_as_float(violation_bits[p]);
bool group_stalled = stalled[p] != 0;
al::UpdateGroup(rule, violation, tolerance, inner_solve_capped[p] != 0, previous_violation[p],
                penalties[p], group_stalled);
stalled[p] = group_stalled;
feasible[p] = violation <= tolerance;
```

Start with `previous_violation` = +inf and a moderate penalty (for example 10).

**Why two passes:** pass 2 grows the penalty, and the multiplier update must use the penalty
that the inner solve ran with. With a grown penalty, the multipliers overshoot and never settle.
The data dependency, where pass 2 needs pass 1's violations, enforces the order.

## The outer loop (yours)

```text
for outer in 0 .. max_outer:
  inner LM solve (tutorial 3), warm-started from the current x
  pass 1; pass 2
  stop a problem when feasible after a converged inner solve; give up when stalled
```

The policy is yours: how many outer and inner iterations, the tolerance, and what to do with a
stalled problem. cuNLS's `AugmentedLagrangianMinimizer` and Warp's `warp.optim.least_squares`
are two such policies built on these functions.

## Box bounds as constraints

`factor/bound.cuh` writes box bounds as inequality rows (lower − x ≤ 0, x − upper ≤ 0). An
unbounded side has c = −inf, which counts as satisfied. Alternatively, use the active-set
approach of [tutorial 4](04_custom_residuals_and_bounds.md), which needs no outer loop.

## Check

A target outside the disk ends on the circle, with multiplier λ = |target| − 1 (from the
stationarity condition). A target inside ends at the target, with λ = 0.

**Back to:** [the documentation index](../README.md).
