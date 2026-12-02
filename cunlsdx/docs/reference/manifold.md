# `manifold`: state updates and box bounds

**Namespace** `cunlsdx::manifold` · **Headers** `cunlsdx/manifold/plus.cuh`,
`cunlsdx/manifold/bounds.cuh`

The update x ⊞ δ moves a state x by a step δ that lives in its tangent space: x + δ for a
vector, x Exp(δ) for a Lie group. Box bounds keep the components of a vector state inside
[lower, upper].

## Conventions

- **Per thread**: each call handles one state, on the calling thread.
- **Layout**: states are row-major ambient matrices. Tangent orders are those of
  [`lie`](lie.md#conventions).
- **Right perturbation**: x ⊞ δ = x Exp(δ), which matches every factor's Jacobian.
- **Unbounded sides**: ±inf.

## At a glance

| Function | Ambient floats | Tangent floats (order) | `result` may alias `x` |
|---|---|---|---|
| [`VectorPlus`](#vectorplus) | dim | dim | yes |
| [`SO2Plus`](#group-updates) | 4 (2 x 2) | 1 (θ) | yes |
| [`SO3Plus`](#group-updates) | 9 (3 x 3) | 3 (φ) | yes |
| [`SE2Plus`](#group-updates) | 9 (3 x 3) | 3 ([v_x, v_y, θ]) | no |
| [`SE3Plus`](#group-updates) | 16 (4 x 4) | 6 ([φ, ρ]) | no |
| [`Sim2Plus`](#group-updates) | 9 (3 x 3) | 4 ([u, θ, λ]) | no |
| [`Sim3Plus`](#group-updates) | 16 (4 x 4) | 7 ([w, u, λ]) | no |
| [`SL4Plus`](#group-updates) | 16 (4 x 4) | 15 (sl(4) basis) | no |
| [`SL4Multiply`](#sl4multiply) | 16 | — (takes Exp(δ)) | no |

| Function | What it does |
|---|---|
| [`ProjectToBox`](#projecttobox) | Clamps one component to [lower, upper] |
| [`HeldAtBound`](#heldatbound) | Whether a component stays at its bound for the next solve |

## `VectorPlus`

```cpp
__device__ void VectorPlus(const float *x, const float *delta, float *result, int vector_index,
                           int dim, const float *lower, const float *upper,
                           size_t num_bound_values);
```

The update x ⊞ δ = x + δ of one vector state. Each component that δ moves is projected onto its
box (`ProjectToBox`); components with δ_i = 0, such as those held at a bound, are copied
unchanged.

The bounds of component i of vector `vector_index` are at index
k = (vector_index · dim + i) % `num_bound_values`, so both layouts work:

- one set of bounds for every vector: `num_bound_values = dim`;
- one set per vector: `num_bound_values = vectors · dim`.

| Parameter | | Meaning |
|---|---|---|
| `x` | in | `dim` floats: the current vector |
| `delta` | in | `dim` floats: the step δ |
| `result` | out | `dim` floats: x ⊞ δ; may alias `x` |
| `vector_index` | in | The vector's position in the batch (selects its bounds) |
| `dim` | in | Components of the vector |
| `lower` | in | Lower bounds (−inf: unbounded), or `nullptr` for no bounds |
| `upper` | in | Upper bounds (+inf: unbounded); `nullptr` when `lower` is |
| `num_bound_values` | in | Length of `lower` and `upper`; ignored without bounds |

## Group updates

```cpp
__device__ void SO2Plus(const float *x, const float *delta, float *result);
__device__ void SO3Plus(const float *x, const float *delta, float *result);
__device__ void SE2Plus(const float *x, const float *delta, float *result);
__device__ void SE3Plus(const float *x, const float *delta, float *result);
__device__ void Sim2Plus(const float *x, const float *delta, float *result);
__device__ void Sim3Plus(const float *x, const float *delta, float *result);
__device__ void SL4Plus(const float *x, const float *delta, float *result);
```

The update x ⊞ δ = x Exp(δ) of one group element, using small-angle series where Exp needs
them.

| Parameter | | Meaning |
|---|---|---|
| `x` | in | The current element, row-major ambient matrix (sizes in the table above) |
| `delta` | in | The step δ, in the group's tangent order |
| `result` | out | x Exp(δ), row-major; may alias `x` only for `SO2Plus` and `SO3Plus` |

## `SL4Multiply`

```cpp
__device__ void SL4Multiply(const float *x, const float *exp_delta, float *result);
```

The second half of `SL4Plus`: the product x E for a given E = Exp(δ). It is for engines that
compute Exp(δ) separately (`lie::SL4Exp`).

| Parameter | | Meaning |
|---|---|---|
| `x` | in | 16 floats: the current SL(4) element, row-major 4 x 4 |
| `exp_delta` | in | 16 floats: E = Exp(δ), row-major |
| `result` | out | 16 floats: x E; must not alias `x` or `exp_delta` |

## `ProjectToBox`

```cpp
__device__ float ProjectToBox(float x, float lower, float upper);
```

| Parameter | | Meaning |
|---|---|---|
| `x` | in | The component's value |
| `lower` | in | Lower bound (−inf: unbounded) |
| `upper` | in | Upper bound (+inf: unbounded), ≥ `lower` |

**Returns** min(max(x, lower), upper).

## `HeldAtBound`

```cpp
__device__ bool HeldAtBound(float x, float lower, float upper, float descent_direction);
```

The active-set rule for bounded components. A component is held at its bound for the next solve
when both hold:

- it sits at a bound, within a relative 1e-6, which catches the round-off of a projection;
- the descent direction of its row points out of the box.

| Parameter | | Meaning |
|---|---|---|
| `x` | in | The component's current value |
| `lower` | in | Lower bound (−inf: unbounded) |
| `upper` | in | Upper bound (+inf: unbounded) |
| `descent_direction` | in | −g_i: minus the component's gradient entry |

**Returns** true if the component keeps its bound in the next solve.

A bounded solve, per iteration ([tutorial 4](../tutorials/04_custom_residuals_and_bounds.md)):

1. Before the solve, for each held component: set its row and column of H to the identity's
   and g_i = 0, so its step is zero.
2. After the solve, `VectorPlus` with the bounds projects the rest.
3. Leave held components out of the gradient norms in
   [`StepMeasurements`](step.md#stepmeasurements).
