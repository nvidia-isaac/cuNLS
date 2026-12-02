# `loss`: robust losses

**Namespace** `cunlsdx::loss` · **Header** `cunlsdx/loss/robust_loss.cuh`

A robust loss ρ(s) replaces the squared norm s = |r|² of a residual block, so that outliers pull
less on the solution. `ApplyLoss` rewrites a block's residuals and Jacobian in place, so that the
normal equations built from them (`normal::`) are those of ρ. The block's cost becomes ½ ρ(s).

## Conventions

- **Functors**: a loss is a small functor; `loss(s)` returns a [`LossValue`](#lossvalue)
  (ρ, ρ', ρ'').
- **Parameters**: the fields are the constants of each formula. `FromScale(k)` builds a loss
  from a scale k, the residual norm where it starts to bend. Every loss except `Tolerant` has
  one.
- **Positive weights**: weights are floored at `kMinWeight` (FLT_MIN), so a far outlier keeps a
  positive weight. `Tukey` is the exception: it gives zero weight beyond its scale.

## At a glance

| Loss | ρ(s) | `FromScale(k)` |
|---|---|---|
| [`Trivial`](#losses) | s | — (no robustness) |
| [`Huber`](#losses) | s for s ≤ δ², else 2δ√s − δ² | `{k}` |
| [`Cauchy`](#losses) | b log(1 + c s) | `{k², 1/k²}` |
| [`SoftL1`](#losses) | 2b (√(1 + c s) − 1) | `{k², 1/k²}` |
| [`Arctan`](#losses) | a atan(s / a) | `{k², 1/k⁴}` |
| [`Tukey`](#losses) | (a²/3)(1 − (1 − s/a²)³) for s ≤ a², else a²/3 | `{k²}` |
| [`Tolerant`](#losses) | b log(1 + e^((s−a)/b)) − c | — |

| Function | What it does |
|---|---|
| [`ApplyLoss`](#applyloss) | Weights one residual block and its Jacobian in place; returns ρ |
| [`TriggsJacobianAlpha`](#triggsjacobianalpha) | The Jacobian part of the Triggs correction |
| [`TriggsResidualScale`](#triggsresidualscale) | The residual part of the Triggs correction |

## `LossValue`

| Field | Meaning |
|---|---|
| `float value` | ρ(s): twice the block's cost |
| `float derivative` | ρ'(s): the block's weight (≥ `kMinWeight` when positive) |
| `float second_derivative` | ρ''(s) |

`constexpr float kMinWeight = 1.17549435e-38f;` (FLT_MIN) is the smallest positive weight.

## Losses

Every loss has `__device__ LossValue operator()(float s) const`:

| Parameter | | Meaning |
|---|---|---|
| `s` | in | The block's squared residual norm \|r\|² (≥ 0) |

**Returns** ρ(s), ρ'(s) and ρ''(s).

The `FromScale` factories are `__host__ __device__`, so a host can build a loss and pass it to a
kernel by value:

```cpp
const loss::Cauchy cauchy = loss::Cauchy::FromScale(0.5f);  // bends at |r| ≈ 0.5
```

| `FromScale` parameter | | Meaning |
|---|---|---|
| `k` | in | The residual norm where the loss departs from \|r\|² (> 0) |

Fields of each loss:

| Loss | Field | Meaning |
|---|---|---|
| `Huber` | `float delta` | δ: the residual norm where the loss turns from quadratic to linear |
| `Cauchy` | `float b` | Multiplies the log (k²) |
| | `float c` | Inverse squared scale inside the log (1/k²) |
| `SoftL1` | `float b` | Multiplies the root (k²) |
| | `float c` | Inverse squared scale inside the root (1/k²) |
| `Arctan` | `float a` | Saturation: ρ → a π/2 as s → ∞ (k²) |
| | `float b` | 1/a² (1/k⁴) |
| `Tukey` | `float a_squared` | a²: blocks with s > a² get zero weight (k²) |
| `Tolerant` | `float a` | Tolerance: ρ ≈ 0 for s well below a, ≈ s − a above |
| | `float b` | Width of the transition around s = a (> 0) |
| | `float c` | b log(1 + e^(−a/b)), so that ρ(0) = 0 |

`Huber` and `Tukey` behave exactly like `Trivial` inside their knee.

## `ApplyLoss`

```cpp
template <typename Loss>
__device__ LossValue ApplyLoss(const Loss &loss, float *residuals, float *jacobian,
                               int num_residuals, int num_columns);
__device__ LossValue ApplyLoss(const Trivial &, float *residuals, float *, int num_residuals,
                               int);
```

Applies a robust loss to one residual block in place, on the calling thread, so that the normal
equations built from the block are those of ρ(|r|²) (the Triggs correction):

1. s = |r|², and ρ, ρ', ρ'' at s;
2. jacobian ← √ρ' (J − α r (rᵀJ)), with the original r and α = `TriggsJacobianAlpha`;
3. residuals ← `TriggsResidualScale` · r.

Call it after evaluating the block and before its normal-equation terms. With `Trivial`, the
block is unchanged.

| Parameter | | Meaning |
|---|---|---|
| `Loss` | template | A loss functor: `LossValue operator()(float s) const` |
| `loss` | in | The loss |
| `residuals` | in, out | `num_residuals` floats: the block's residuals, weighted in place |
| `jacobian` | in, out | `num_residuals x num_columns` floats, row-major, weighted in place. `nullptr` for a residual-only evaluation (e.g. the trial cost) |
| `num_residuals` | in | Residuals of the block |
| `num_columns` | in | Jacobian columns; unused without a Jacobian |

**Returns** ρ and its derivatives at s. Add ½ `value` to the cost. With `Trivial`, the return is
{s, 1, 0}.

## `TriggsJacobianAlpha`

```cpp
__device__ float TriggsJacobianAlpha(float squared_norm, const LossValue &loss);
```

The Jacobian part of the Triggs correction. It is for engines that store each block's
`LossValue` and weight residuals and Jacobians in separate passes (cuNLS does); `ApplyLoss`
does both for one block.

| Parameter | | Meaning |
|---|---|---|
| `squared_norm` | in | s = \|r\|² of the block |
| `loss` | in | The loss evaluated at s |

**Returns** α = (1 − √D) / s with D = 1 + 2 s ρ''/ρ'. The weighted Jacobian is
√ρ' (J − α r rᵀJ). α is 0 when the correction does not apply (s = 0 or ρ'' ≤ 0).

## `TriggsResidualScale`

```cpp
__device__ float TriggsResidualScale(float squared_norm, const LossValue &loss);
```

| Parameter | | Meaning |
|---|---|---|
| `squared_norm` | in | s = \|r\|² of the block |
| `loss` | in | The loss evaluated at s |

**Returns** the factor the block's residuals are multiplied by: √ρ' / √D, or √ρ' when s = 0 or
ρ'' ≤ 0.
