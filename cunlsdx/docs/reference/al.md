# `al`: augmented Lagrangian

**Namespace** `cunlsdx::al` · **Headers** `cunlsdx/al/residual.cuh` (inner solve),
`cunlsdx/al/outer.cuh` (outer step)

The augmented Lagrangian (AL) method solves least squares with constraints c(x) = 0 or
c(x) ≤ 0 as a sequence of unconstrained solves:

1. **Inner solve**: each constraint row, with multiplier λ and penalty ρ, becomes a residual
   √ρ (c + λ/ρ). These residuals are solved together with the objective's by the usual LM loop.
2. **Outer step**: per row, λ ← λ + ρ c; per constraint group, ρ grows if the violation did not
   shrink enough.
3. **Repeat** until every group's violation is within tolerance.

This module gives the math of steps 1 and 2. The engine owns the loop and its policy: budgets,
stopping, warm starts ([tutorial 6](../tutorials/06_constraints.md)).

## Conventions

- **Row**: one scalar constraint, with value c, multiplier λ and an equality/inequality flag.
- **Group**: the rows that share one penalty ρ, for example one constraint batch of one
  subproblem.
- **`constraint_scale`** multiplies c first: 1 keeps c, and −1 turns c ≥ 0 into −c ≤ 0.
- **Unbounded sides**: an inequality row with c = −inf is satisfied. That is the row of an
  unbounded side of a box bound (`factor/bound.cuh`).
- **Order matters**: update all multipliers with the penalty the inner solve used, and only then
  grow the penalties (`UpdateRow` before `UpdateGroup`). With a penalty grown in between (β ρ),
  each multiplier overshoots by about (β − 1) ρ c, the violation flips sign and grows back, and
  the multipliers end as noise.

## At a glance

| Name | Header | What it does |
|---|---|---|
| [`AugmentedLagrangianItem`](#augmentedlagrangianitem) | `residual.cuh` | An item's constraint rows to AL residuals, in place |
| [`AugmentedLagrangianRow`](#augmentedlagrangianrow) | `residual.cuh` | The same for one row of a `FactorItems` batch |
| [`UpdateRow`](#updaterow) | `outer.cuh` | Outer step, per row: violation and next multiplier |
| [`UpdateGroup`](#updategroup) | `outer.cuh` | Outer step, per group: next penalty |
| [`PenaltyRule`](#penaltyrule) | `outer.cuh` | How penalties grow |
| [`RowViolation`](#rowviolation) | `outer.cuh` | Violation of one row |
| [`NextMultiplier`](#nextmultiplier) | `outer.cuh` | λ + ρ c, clamped for inequalities |
| [`NextPenalty`](#nextpenalty) | `outer.cuh` | The penalty growth rule |

## Inner solve (`residual.cuh`)

### `AugmentedLagrangianItem`

```cpp
__device__ void AugmentedLagrangianItem(float *values, float *jacobian, int num_rows,
                                        int num_columns, const float *multipliers, float penalty,
                                        float constraint_scale, bool is_inequality);
```

Turns one item's constraint rows into AL residuals, in place, on the calling thread:

- `values[i]` (c_i) becomes √ρ (scale · c_i + λ_i/ρ);
- Jacobian row i is multiplied by scale · √ρ;
- an inequality row with scale · c_i + λ_i/ρ ≤ 0 is inactive: its residual and Jacobian row
  become zero.

Call it in the inner solve's linearization, after computing the constraint values and their
Jacobian. Then treat the item like any residual block (cost, `normal::AccumulateItem*`).

| Parameter | | Meaning |
|---|---|---|
| `values` | in, out | `num_rows` floats: in, the constraint values c; out, the AL residuals |
| `jacobian` | in, out | `num_rows x num_columns` floats, row-major: in, ∂c/∂x; out, the residuals' Jacobian. `nullptr` when only residuals are needed |
| `num_rows` | in | Constraint rows of the item |
| `num_columns` | in | Jacobian columns (the item's tangent size); unused without a Jacobian |
| `multipliers` | in | `num_rows` floats: the rows' multipliers λ |
| `penalty` | in | The item's penalty ρ (> 0) |
| `constraint_scale` | in | Multiplies c first: 1, or −1 to flip c ≥ 0 into −c ≤ 0 |
| `is_inequality` | in | The rows are c ≤ 0 (else c = 0) |

### `AugmentedLagrangianRow`

```cpp
__device__ void AugmentedLagrangianRow(const FactorItems &items, int rows_per_item,
                                       int jacobian_columns, bool is_inequality,
                                       float constraint_scale, const float *multipliers,
                                       const float *penalties, size_t row_index);
```

`AugmentedLagrangianItem` for one row of a [`FactorItems`](core.md#factoritems) batch, with a
thread per row, in place. Row `row_index` is row `row_index % rows_per_item` of item
`row_index / rows_per_item`. The multipliers and the penalty belong to the item's factor
(`items.Factor(item)`).

| Parameter | | Meaning |
|---|---|---|
| `items` | in, out | The batch. `items.residuals` holds the constraint values (`rows_per_item` per item) and becomes the AL residuals. `items.jacobians` (or `nullptr`) holds their rows, `jacobian_columns` floats each, scaled in place |
| `rows_per_item` | in | Constraint rows per item |
| `jacobian_columns` | in | Floats per Jacobian row |
| `is_inequality` | in | The rows are c ≤ 0 (else c = 0) |
| `constraint_scale` | in | Multiplies c first (1, or −1) |
| `multipliers` | in | `rows_per_item` floats per factor: the multipliers λ |
| `penalties` | in | One float per factor: the penalty ρ (> 0) |
| `row_index` | in | The row this thread handles, in [0, `items.num_items` · `rows_per_item`) |

## Outer step (`outer.cuh`)

### `UpdateRow`

```cpp
__device__ float UpdateRow(float constraint_value, bool is_inequality, float penalty,
                           bool update_multiplier, float &multiplier);
```

Pass 1, run per constraint row (a thread per row) after the inner solve: the row's violation,
and its multiplier for the next inner solve. If c or the updated multiplier is not finite, the
multiplier keeps its old value.

| Parameter | | Meaning |
|---|---|---|
| `constraint_value` | in | c at the inner solve's result |
| `is_inequality` | in | The row is c ≤ 0 (else c = 0) |
| `penalty` | in | ρ the inner solve used, not one grown since |
| `update_multiplier` | in | Update the multiplier. Pass false for a subproblem that skipped the inner solve or whose solve failed |
| `multiplier` | in, out | λ: in, the one the inner solve used; out, `NextMultiplier(...)` |

**Returns** the row's violation (`RowViolation`). Reduce the violations to a max per subproblem
and group. They are non-negative, so an integer `atomicMax` on the float bits works.

### `UpdateGroup`

```cpp
__device__ void UpdateGroup(const PenaltyRule &rule, float violation, float tolerance,
                            bool inner_solve_capped, float &previous_violation, float &penalty,
                            bool &stalled);
```

Pass 2, run per subproblem and constraint group after pass 1: sets the penalty for the next inner
solve, and remembers the violation for the next outer step.

| Parameter | | Meaning |
|---|---|---|
| `rule` | in | The penalty growth rule |
| `violation` | in | The group's violation: the max of its rows' `UpdateRow` results |
| `tolerance` | in | The group is feasible at a violation of at most this |
| `inner_solve_capped` | in | The inner solve stopped at its iteration cap |
| `previous_violation` | in, out | In: the violation after the previous outer step (+inf at the first). Out: `violation` |
| `penalty` | in, out | In: ρ the inner solve used. Out: ρ of the next inner solve (`NextPenalty`) |
| `stalled` | in, out | Set when the group stagnates at `max_penalty`; never cleared here, so one flag can collect all of a subproblem's groups |

What happens next is the engine's policy: stop when every group is feasible after a converged
inner solve, and give up on a stalled subproblem.

### `PenaltyRule`

How the penalty ρ of a constraint group grows between outer steps. Typical values:
`{0.25f, 10.f, 1e8f, 0.9f}`.

| Field | Meaning |
|---|---|
| `float sufficient_decrease` | The violation must fall to at most this · the previous one, else ρ grows (in (0, 1)) |
| `float growth_factor` | ρ is multiplied by this when it grows (> 1) |
| `float max_penalty` | ρ never exceeds this |
| `float stagnation_ratio` | A violation above this · the previous one is stagnating (in (sufficient_decrease, 1]) |

### `RowViolation`

```cpp
__device__ float RowViolation(float constraint_value, bool is_inequality);
```

| Parameter | | Meaning |
|---|---|---|
| `constraint_value` | in | c at the current states |
| `is_inequality` | in | The row is c ≤ 0 (else c = 0) |

**Returns** the violation:

- |c| for an equality;
- max(c, 0) for an inequality (so c = −inf counts as satisfied);
- +inf for a NaN c, so a failed evaluation never counts as satisfied.

### `NextMultiplier`

```cpp
__device__ float NextMultiplier(float multiplier, float penalty, float constraint_value,
                                bool is_inequality);
```

| Parameter | | Meaning |
|---|---|---|
| `multiplier` | in | λ the inner solve used |
| `penalty` | in | ρ the inner solve used |
| `constraint_value` | in | c at the inner solve's result |
| `is_inequality` | in | The row is c ≤ 0 (else c = 0) |

**Returns** λ + ρ c, the first-order update. It is clamped at 0 for an inequality.

### `NextPenalty`

```cpp
__device__ float NextPenalty(const PenaltyRule &rule, float violation, float previous_violation,
                             float penalty, float tolerance, bool inner_solve_capped,
                             bool &stalled);
```

ρ grows by `growth_factor`, up to `max_penalty`, when both hold:

- the group is infeasible (violation > tolerance);
- the violation did not fall to `sufficient_decrease` · previous.

After a capped inner solve, only a stagnating violation grows ρ: a violation still falling is
limited by the solve, not by ρ, and a larger ρ would only worsen the conditioning. A group that
stagnates at `max_penalty` sets `stalled`.

| Parameter | | Meaning |
|---|---|---|
| `rule` | in | The growth rule |
| `violation` | in | The group's violation after this inner solve |
| `previous_violation` | in | The violation after the previous outer step (+inf at the first) |
| `penalty` | in | ρ the inner solve used |
| `tolerance` | in | Feasibility threshold |
| `inner_solve_capped` | in | The inner solve stopped at its iteration cap |
| `stalled` | in, out | Set to true when the group stagnates at `max_penalty`; never cleared |

**Returns** ρ for the next inner solve.
