# `step`: step control

**Namespace** `cunlsdx::step` · **Headers** `cunlsdx/step/lm_gn.cuh` (one step),
`cunlsdx/step/control.cuh` (a whole solve; includes `lm_gn.cuh`)

Step control decides, for one subproblem, what happens after a Levenberg-Marquardt (LM) or
Gauss-Newton (GN) step:

- is the step taken?
- has the subproblem converged, or should it stop?
- what damping factor λ does the next solve use?

The engine owns the loop, the buffers and the linear solve. It calls these functions with one
thread per subproblem.

Most engines need four calls ([tutorial 3](../tutorials/03_lm_solve.md)):

1. `Begin` at the start;
2. `DiagonalDampingTerm` before each solve;
3. `Decide` after each step;
4. `Finish` at the end.

## Conventions

- **Cost**: ½ Σ ρ(|r|²) over the subproblem's residual blocks, with ρ(s) = s when there is no
  robust loss.
- **H, g, D**: H δ = -g are the *undamped* normal equations (`normal::`), and D = diag(H).
- **λ**: the damping factor. LM solves (H + λ D) δ = -g, with D floored at `min_diagonal`.
- **Codes**: `StepOutcome`, `Convergence` and `Termination` are plain `int` enums, so an engine
  can store them in `int` arrays. Values 0, 1 and 6–9 are `Termination`; 2–5 are `Convergence`.
  cuNLS's `TerminationReason` has the same values.
- **Host/device**: everything is `__device__`, except `IsConverged`, which also runs on the host.

## At a glance

| Name | Header | What it is |
|---|---|---|
| [`DampingRule`](#dampingrule) | `lm_gn.cuh` | The LM damping schedule |
| [`DiagonalDampingTerm`](#diagonaldampingterm) | `lm_gn.cuh` | The term λ max(H_ii, min) added to a diagonal entry of H |
| [`NextDampingFactor`](#nextdampingfactor) | `lm_gn.cuh` | λ of the next solve, from the last step's outcome |
| [`StepTolerances`](#steptolerances) | `lm_gn.cuh` | Acceptance and convergence thresholds |
| [`StepMeasurements`](#stepmeasurements) | `lm_gn.cuh` | What the engine measures of a step |
| [`StepDecision`](#stepdecision) | `lm_gn.cuh` | The verdict on a step |
| [`ClassifyLmStep`](#classifylmstep) | `lm_gn.cuh` | LM verdict, robust to float32 rounding (recommended) |
| [`ClassifyGnStep`](#classifygnstep) | `lm_gn.cuh` | GN verdict, robust to float32 rounding (recommended) |
| [`ClassifyLmStepByCost`](#classifylmstepbycost) | `lm_gn.cuh` | Classic LM verdict from two costs |
| [`ClassifyGnStepByCost`](#classifygnstepbycost) | `lm_gn.cuh` | Classic GN verdict from two costs |
| [`kCostResolution`](#kcostresolution) | `lm_gn.cuh` | Cost fraction below which float32 differences are noise |
| [`StepOutcome`, `Convergence`, `Termination`](#codes) | both | Result codes |
| [`State`](#state) | `control.cuh` | A subproblem's step-control state between iterations |
| [`Policy`](#policy) | `control.cuh` | Rejection and iteration limits |
| [`Begin`](#begin) | `control.cuh` | The state at the start of a solve |
| [`Decide`](#decide) | `control.cuh` | The whole decision after a step |
| [`Advance`](#advance) | `control.cuh` | `Decide` with the engine's own verdict (custom test, line search) |
| [`Finish`](#finish) | `control.cuh` | Marks subproblems that ran out of iterations |
| [`IsConverged`](#isconverged) | `control.cuh` | Whether a termination code means converged |

## One step (`lm_gn.cuh`)

### `DampingRule`

The LM damping schedule: the first λ, its bounds, and how λ grows after rejected steps and
shrinks after good ones. Typical values: `{1e-4f, 1e-10f, 1e10f, 2.f, 1.f / 3.f, 0.25f, 1e-6f}`.

| Field | Meaning |
|---|---|
| `float initial_damping_factor` | λ of the first solve (≥ 0) |
| `float min_damping_factor` | λ never falls below this after a good step (> 0) |
| `float max_damping_factor` | λ never rises above this |
| `float increase_factor` | After the k-th rejection in a row, λ is multiplied by increase_factor · 2^(k−1) (> 1) |
| `float decrease_factor` | After a good step, λ is multiplied by this (in (0, 1]) |
| `float decrease_threshold` | A taken step is good when its gain ratio exceeds this |
| `float min_diagonal` | Floor of H_ii in the damping term, so unknowns the residuals do not observe (H_ii ≈ 0) are still damped |

### `DiagonalDampingTerm`

```cpp
__device__ float DiagonalDampingTerm(float undamped_diagonal, float damping_factor,
                                     float min_diagonal);
```

The term λ · max(H_ii, min_diagonal) that LM adds to diagonal entry H_ii before the solve, giving
(H + λ D) δ = −g. Call it once per row, from any thread mapping.

| Parameter | | Meaning |
|---|---|---|
| `undamped_diagonal` | in | H_ii before damping: the diagonal entry of Σ JᵀJ (≥ 0) |
| `damping_factor` | in | λ of this solve (≥ 0) |
| `min_diagonal` | in | Floor of H_ii in the term (`DampingRule::min_diagonal`) |

**Returns** the value to add to H_ii.

Keep the undamped H: the step's curvatures (`StepMeasurements`) are measured with it.

### `NextDampingFactor`

```cpp
__device__ float NextDampingFactor(const DampingRule &rule, float damping_factor, int outcome,
                                   int consecutive_rejections, float gain_ratio);
```

λ for the next solve, from what happened to the last step:

| Last step | Next λ |
|---|---|
| rejected, k-th time in a row | max(λ, min_damping_factor) · increase_factor · 2^(k−1), at most max_damping_factor (Nielsen's escalation; the floor lets an initial λ = 0 grow) |
| taken, gain_ratio > decrease_threshold | λ · decrease_factor, within [min_damping_factor, max_damping_factor] |
| anything else (weak taken step, line-search step, inactive) | λ unchanged |

| Parameter | | Meaning |
|---|---|---|
| `rule` | in | The damping schedule |
| `damping_factor` | in | λ the last step was solved with |
| `outcome` | in | The last step's `StepOutcome` (`State::outcome` after `Advance`) |
| `consecutive_rejections` | in | Rejections in a row including this one (`State::consecutive_rejections` after `Advance`); read only for a rejected step |
| `gain_ratio` | in | The last step's `StepDecision::gain_ratio` |

**Returns** λ for the next solve. The first solve uses `rule.initial_damping_factor` instead.
`Decide` calls this for you.

### `StepTolerances`

When a step is taken and when a subproblem has converged. Typical values:
`{1e-12f, 1e-10f, 1e-8f, 1e-3f}`.

| Field | Meaning |
|---|---|
| `float state_tolerance` | Converged once \|δ\|² is below this |
| `float cost_tolerance` | Converged once the new cost is below this |
| `float relative_reduction_tolerance` | LM: converged once predicted reduction / cost is below this |
| `float min_gain_ratio` | LM: a step is taken iff its gain ratio is at least this (typically 1e-3 to 0.25) |

### `StepMeasurements`

What the engine measures of a step δ solved at x, and at the trial states x ⊞ δ. The fields
keep this order, because engines fill the struct positionally.

| Field | Meaning | How to get it |
|---|---|---|
| `float new_cost` | Cost at x ⊞ δ | The trial linearization |
| `float actual_reduction` | cost − new_cost | Sum ½ (r_old − r_new)·(r_old + r_new) block by block, or ½ (ρ_old − ρ_new) for a robust block. Exact where residuals do not change; a float32 difference of two costs is not |
| `float step_norm_squared` | \|δ\|² | A reduction over δ |
| `float step_diagonal_curvature` | δᵀDδ (LM) | Σ over rows of `normal::StepCurvatureRow(...).diagonal_curvature` |
| `float step_curvature` | δᵀHδ (LM) | Σ over rows of `normal::StepCurvatureRow(...).curvature` |
| `float gradient_norm_squared` | \|g\|² at x | Leave out components held at a bound |
| `float new_gradient_norm_squared` | \|g\|² at x ⊞ δ | Same, at the trial linearization |

The classic `...ByCost` tests read only `new_cost`, `step_norm_squared` and the two curvatures.

### `StepDecision`

The verdict on one step, from a `Classify...` function or the engine's own test.

| Field | Meaning |
|---|---|
| `float gain_ratio` | LM: actual / predicted reduction (1 means the model was exact). GN: new_cost / cost |
| `bool rejected` | The step is rejected; keep the old states |
| `int convergence` | A `Convergence` code; `kNotConverged` means keep iterating |

### `ClassifyLmStep`

```cpp
__device__ StepDecision ClassifyLmStep(float cost, const StepMeasurements &step,
                                       float damping_factor, const StepTolerances &tolerances);
```

The LM verdict on a step δ solved from (H + λ D) δ = −g, robust to float32 rounding. This is the
recommended LM test, and the one `Decide` uses.

- **Gain ratio**: the predicted reduction is ½ δᵀHδ + λ δᵀDδ, and gain_ratio =
  actual_reduction / predicted.
- **Taken** iff gain_ratio ≥ `min_gain_ratio`.
- **Below float32 resolution**: if the predicted reduction is below `kCostResolution` · cost, the
  cost cannot judge the step. The step is then taken iff it lowers |g|² (gain ratio 1, else 0).
- **Always rejected**: a non-positive predicted reduction, or a non-finite `new_cost`.

| Parameter | | Meaning |
|---|---|---|
| `cost` | in | Cost at x (`State::cost`), > 0 |
| `step` | in | The step's measurements; every field is read |
| `damping_factor` | in | λ the step was solved with |
| `tolerances` | in | Acceptance and convergence thresholds |

**Returns** the verdict. Convergence is checked in this order:

1. |δ|² < `state_tolerance` → `kStateTolerance`;
2. predicted / cost < `relative_reduction_tolerance` → `kRelativeReductionTolerance`;
3. new_cost < `cost_tolerance` → `kCostTolerance`.

### `ClassifyGnStep`

```cpp
__device__ StepDecision ClassifyGnStep(float cost, const StepMeasurements &step,
                                       const StepTolerances &tolerances);
```

The GN verdict on a full step, robust to float32 rounding. This is the recommended GN test, and
the one `Decide` uses.

- **Taken** iff `actual_reduction` > 0.
- **Below float32 resolution**: if |actual_reduction| < `kCostResolution` · cost, the step is
  taken iff it lowers |g|².
- **Always rejected**: a non-finite new cost.

| Parameter | | Meaning |
|---|---|---|
| `cost` | in | Cost at x, > 0 |
| `step` | in | `new_cost`, `actual_reduction`, `step_norm_squared` and both gradient norms are read |
| `tolerances` | in | `state_tolerance` and `cost_tolerance` are read |

**Returns** the verdict, with gain_ratio = new_cost / cost. Convergence is checked in this order:

1. `kStateTolerance`;
2. `kCostTolerance`;
3. `kNoCostDecrease`, when the step is not taken.

### `ClassifyLmStepByCost`

```cpp
__device__ StepDecision ClassifyLmStepByCost(float cost, const StepMeasurements &step,
                                             float damping_factor,
                                             const StepTolerances &tolerances);
```

The classic LM verdict, from two costs: gain_ratio = (1 − new_cost/cost) / (predicted/cost),
and the step is taken iff gain_ratio ≥ `min_gain_ratio`. Convergence is checked as in
`ClassifyLmStep`.

This test cannot judge reductions below about 1e-7 of the cost (float32 resolution). For tight
convergence, prefer `ClassifyLmStep`.

| Parameter | | Meaning |
|---|---|---|
| `cost` | in | Cost at x, > 0 |
| `step` | in | `new_cost`, `step_norm_squared`, `step_curvature` and `step_diagonal_curvature` are read |
| `damping_factor` | in | λ the step was solved with |
| `tolerances` | in | Acceptance and convergence thresholds |

**Returns** the verdict. A non-finite cost gives a NaN gain ratio, which rejects.

### `ClassifyGnStepByCost`

```cpp
__device__ StepDecision ClassifyGnStepByCost(float cost, const StepMeasurements &step,
                                             const StepTolerances &tolerances);
```

The classic GN verdict: the step is taken iff new_cost < cost. Convergence is checked as in
`ClassifyGnStep`.

| Parameter | | Meaning |
|---|---|---|
| `cost` | in | Cost at x, > 0 |
| `step` | in | `new_cost` and `step_norm_squared` are read |
| `tolerances` | in | `state_tolerance` and `cost_tolerance` are read |

**Returns** the verdict, with gain_ratio = new_cost / cost. A NaN cost rejects.

### `kCostResolution`

```cpp
constexpr float kCostResolution = 2e-6f;
```

The fraction of the cost below which a float32 cost difference is rounding noise. Residuals
carry a relative error of a few ulps, so cost − new_cost is uncertain by about
`kCostResolution` · cost.

### Codes

```cpp
enum StepOutcome : int {
  kStepInactive = 0, kStepTaken = 1, kStepLineSearched = 2, kStepRejected = 3, kStepConverged = 4 };
enum Convergence : int {
  kNotConverged = 0, kCostTolerance = 2, kStateTolerance = 3,
  kRelativeReductionTolerance = 4, kNoCostDecrease = 5 };
enum Termination : int {
  kNotDetermined = 0, kNoFreeStates = 1, kMaxIterations = 6, kMaxRejectedSteps = 7,
  kNonFiniteStep = 8, kNonFiniteCost = 9 };
```

| `StepOutcome` | What happened to the last step |
|---|---|
| `kStepInactive` | The subproblem was not iterating |
| `kStepTaken` | Passed the test, taken |
| `kStepLineSearched` | Taken because the engine's line search lowered the cost |
| `kStepRejected` | Rejected; the states are unchanged |
| `kStepConverged` | The subproblem converged (the step is taken if the cost did not rise) |

| `Termination` (`State::termination`) | Why the subproblem stopped |
|---|---|
| `kNotDetermined` | Still iterating, or never started (frozen) |
| `kNoFreeStates` | Nothing to optimize (set by the engine) |
| 2–5 (`Convergence`) | Converged: `kCostTolerance`, `kStateTolerance`, `kRelativeReductionTolerance` (LM), `kNoCostDecrease` (GN) |
| `kMaxIterations` | Still active when the iteration budget ran out |
| `kMaxRejectedSteps` | `max_consecutive_rejections` steps rejected in a row |
| `kNonFiniteStep` | As above, and the last step or its cost was not finite |
| `kNonFiniteCost` | Never started: the initial cost was not finite |

## A whole solve (`control.cuh`)

### `State`

A subproblem's step-control state between iterations. Store it in any layout (a struct array,
one array per field). The fields keep this order, because engines fill the struct positionally.

| Field | Meaning |
|---|---|
| `float cost` | Cost at the current states; updated when a step is taken |
| `int active` | 1 while the subproblem iterates, else 0 |
| `int consecutive_rejections` | Steps rejected in a row |
| `int outcome` | `StepOutcome` of the last step |
| `int termination` | `Termination` or `Convergence` code (`kNotDetermined` while active) |
| `int iterations` | Steps decided so far |

### `Policy`

The engine's limits on a subproblem's steps. Typical values: `{10, 0, false}`.

| Field | Meaning |
|---|---|
| `int max_consecutive_rejections` | Stop after this many rejections in a row (0: never) |
| `int max_iterations` | Stop after this many steps (0: the engine's loop decides) |
| `bool line_search` | `Advance` only: take a shortened or rejected step that still lowers the cost |

### `Begin`

```cpp
__device__ State Begin(float cost, float cost_tolerance, bool frozen);
```

The step-control state at the start of a solve, after the first linearization.

| Parameter | | Meaning |
|---|---|---|
| `cost` | in | Cost at the initial states |
| `cost_tolerance` | in | `StepTolerances::cost_tolerance` |
| `frozen` | in | The engine does not solve this subproblem in this call |

**Returns** the initial `State`, with no iterations, no rejections and outcome `kStepInactive`.
The subproblem is active unless one of these holds:

| Condition | `termination` |
|---|---|
| `frozen` (its states stay) | `kNotDetermined` |
| cost is not finite | `kNonFiniteCost` |
| cost < `cost_tolerance` (converged without a step) | `kCostTolerance` |

### `Decide`

```cpp
enum Method : int { kLevenbergMarquardt = 0, kGaussNewton = 1 };
__device__ bool Decide(Method method, const DampingRule &rule, const StepTolerances &tolerances,
                       const Policy &policy, const StepMeasurements &step,
                       float &damping_factor, State &state);
```

The whole decision on one subproblem's step, and the one call an engine needs after each step:

1. `ClassifyLmStep` or `ClassifyGnStep` against `state.cost`;
2. `Advance`, without line search;
3. for LM, `NextDampingFactor`.

| Parameter | | Meaning |
|---|---|---|
| `method` | in | `kLevenbergMarquardt` or `kGaussNewton` |
| `rule` | in | The damping schedule (ignored for GN) |
| `tolerances` | in | Acceptance and convergence thresholds |
| `policy` | in | Rejection and iteration limits (`line_search` is ignored) |
| `step` | in | The step's measurements |
| `damping_factor` | in, out | LM: in, the λ the step was solved with; out, the λ of the next solve. Unused for GN |
| `state` | in, out | The subproblem's state (see `Advance`) |

**Returns** whether the engine takes x ⊞ δ: copy the trial states, and the trial linearization
if the engine keeps one. An inactive subproblem only gets `kStepInactive` and returns false.

### `Advance`

```cpp
__device__ bool Advance(const StepDecision &decision, float new_cost, float step_norm_squared,
                        bool shortened, const Policy &policy, State &state);
```

Applies a step verdict the engine computed itself: its own acceptance test, or a line search.
Afterwards, update λ with `NextDampingFactor`. The first rule that applies wins:

1. A non-finite `new_cost` or `step_norm_squared` counts as rejected.
2. With `policy.line_search`, a finite step that lowers the cost and was shortened or rejected
   is taken → `kStepLineSearched`.
3. A converged verdict stops the subproblem (`termination = decision.convergence`). The step is
   taken if it was not rejected or did not raise the cost → `kStepConverged`.
4. A rejection counts toward `max_consecutive_rejections`. At the limit, the subproblem stops
   with `kMaxRejectedSteps`, or `kNonFiniteStep` if the step was not finite → `kStepRejected`.
5. Any other step is taken → `kStepTaken`.

After these rules, `iterations` grows by one, and `max_iterations` may stop the subproblem
(`kMaxIterations`). A taken step's `new_cost` becomes `state.cost`.

| Parameter | | Meaning |
|---|---|---|
| `decision` | in | The verdict (`ClassifyLmStep`, `ClassifyGnStep` or the engine's own) |
| `new_cost` | in | Cost at x ⊞ δ |
| `step_norm_squared` | in | \|δ\|² |
| `shortened` | in | The engine's line search shortened this step |
| `policy` | in | Rejection and iteration limits; `line_search` enables rule 2 |
| `state` | in, out | The subproblem's state; every field may change |

**Returns** whether the engine takes x ⊞ δ.

### `Finish`

```cpp
__device__ void Finish(State &state);
```

Ends a solve: a subproblem still active ran out of the engine's iteration budget.

| Parameter | | Meaning |
|---|---|---|
| `state` | in, out | If still active, `termination` becomes `kMaxIterations` |

### `IsConverged`

```cpp
__host__ __device__ bool IsConverged(int termination);
```

| Parameter | | Meaning |
|---|---|---|
| `termination` | in | `State::termination` at the end of a solve |

**Returns** true for the `Convergence` codes 2–5.
