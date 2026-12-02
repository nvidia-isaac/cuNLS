# `factor`: residuals and Jacobians

**Namespace** `cunlsdx::factor` · **Headers** `cunlsdx/factor/<family>.cuh`, `cunlsdx/factor/articulation.h`
(all: `cunlsdx/cunlsdx.cuh`)

A factor is a residual block r(x₁, …, x_B) of B states with its analytic Jacobian, evaluated in
float32 on the device. The module has three API levels: (1) **one-call** functions
`<Kind>PriorLinearize` / `<Kind>BetweenLinearize` that linearize one item into caller memory
(registers, shared or global); (2) **item forms** `…Item(items, item, …)` that evaluate one item of a
batch in the [FactorItems layout](#the-factoritems-layout), one thread per item; (3) **warp-level
templates and `__global__` kernel templates** for the heavy families (motion priors, rigid-body
dynamics, IMU preintegration, articulated kinematics), which stage outputs through shared memory
for coalesced stores. Start with the one-call functions (or the item form when one exists); move
to level 3 when the factor family only exists there or profiling says so.

All headers are device code only and compile with NVRTC (`articulation.h` and `core/items.h` are
plain data, usable from host code too).

## The FactorItems layout

`cunlsdx/core/items.h`, namespace `cunlsdx`. A batch has N factors (measurements); each reads B
states and produces m residuals with a Jacobian of J = Σ (tangent sizes of the B states) columns.
One call evaluates n **items**:

```cpp
struct FactorItems {
  int num_items = 0;                             // n: items to evaluate
  int num_factors = 0;                           // N: factors (measurements) in the batch
  const int *factor_ids = nullptr;               // f(t) per item, or null for t % N
  float const *const *state_pointers = nullptr;  // n * B state pointers
  float *residuals = nullptr;                    // n * m residuals
  float *jacobians = nullptr;                    // n * m * J Jacobian entries, or null
  CUNLSDX_HD int Factor(int t) const;            // f(t): factor_ids[t], else t % N
};
```

| What | Where |
|---|---|
| Factor of item t | `items.Factor(t)` = `factor_ids[t]`, or `t % N` without `factor_ids` (n = k N evaluates the batch k times) |
| State b of item t | `state_pointers[t * B + b]`, each state stored as its ambient floats |
| Residual r of item t | `residuals[t * m + r]` |
| Jacobian (r, c) of item t | `jacobians[(t * m + r) * J + c]`: a row-major m x J block per item |

Measurements (and every other per-factor input) are indexed by f(t); states and outputs by t.
cuNLS's `FactorBatch::Evaluate` has the same contract, so cuNLS batches, cuNLSDx primitives and
user kernels interoperate.

## Conventions

- **State storage** (row-major, ambient floats): vector `dim`; SO(2) 2 x 2 (4); SO(3) 3 x 3 (9);
  SE(2) 3 x 3 (9); Sim(2) 3 x 3 (9); SE(3), Sim(3), SL(4) 4 x 4 (16); Sim(n) = [R t; 0 1/s].
  4 x 4 states and measurements are read with 16-byte vector loads when 16-byte aligned, scalar
  loads otherwise.
- **Tangent orders** (see [`lie` reference](lie.md)): SO(2) [θ]; SO(3) [φ]; SE(2) [v, θ];
  SE(3) [φ, ρ] (rotation first); Sim(2) [u, θ, λ]; Sim(3) [w, u, λ]; SL(4) 15.
- **Right perturbation** X Exp(δ) for every Lie state, unless a family says otherwise
  (articulation instances use the cache's world-frame motion columns).
- **Jacobians** are row-major, columns state by state in the item's state order.
- **Null outputs**: a function skips a null output only where the table or signature says so;
  several write the residual unconditionally (marked "residual required" or "must not be
  nullptr").
- **Per-factor inputs** (measurements, dt, axes, obstacles, …) are indexed by `items.Factor(t)`.
- Functions are `__device__ __forceinline__` unless shown as `__global__`.

## At a glance

| Family | Header | Residual | Size (rows x columns) | API level(s) |
|---|---|---|---|---|
| Vector prior | `prior.cuh` | x - z | dim x dim | 1, 2 |
| Lie priors SO(2) … SL(4) | `prior.cuh` | Log(Z⁻¹ X) | d x d (d: tangent) | 1 (+ vector / SO(2) item forms, `*PriorError`) |
| Vector between | `between.cuh` | left - right - Δ | dim x 2 dim | 1, 2 |
| Lie betweens SO(2) … SL(4) | `between.cuh` | Log(Δ L⁻¹ R) | d x 2d | 1 (+ `*BetweenError`, `*BetweenJacobian[Item]`) |
| Motion priors (const. velocity / accel.) | `motion.cuh` | twist - dt vel …; J_l⁻¹ vel' - vel … | k D x 2 k D (k = 2, 3) | 3 (warp) |
| Square-root information | `information.cuh` | y = S x on residuals / Jacobian columns | m x m per factor | 2 (thread per vector) |
| Kinematic step models | `dynamics.cuh` | Log((X_k Exp(dt ξ))⁻¹ X_{k+1}) (+ Euler rows) | 3–6 x 8–18 | 2-like (`Item` per thread, row output) |
| Quadrotor, quadruped | `dynamics.cuh` | step defect + Euler v̇, ω̇ rows | 12 x 28 / 12 x 36 | 3 (warp) |
| Clearance | `clearance.cuh` | radius + margin - ‖p - o‖ | 1 x 3 / 1 x 6 | 2-like (`Item` per thread) |
| Joint axis | `joint_axis.cuh` | R₁ a - R₀ a; (R₀ b_k)·(p₁ - p₀) | 3 x 12 / 2 x 12 | 2 |
| Registration | `registration.cuh` | p - T q; n·(p - T q); symmetric | 3 x 6 / 1 x 6 / 1 x 6 | 2 |
| Projection (BA, PnP) | `reprojection.cuh` | p_c.xy / p_c.z - obs | 2 x 9 / 2 x 6 | 2 |
| IMU preintegration | `imu.cuh` | whitened [e_R, e_v, e_p], bias walk | 15 x 30 | 3 (`__global__`) |
| Link target, posture, mimic joint | `kinematics.cuh` | link pose - target; q - q*; q_m - (a + b q_r) | 3/6 x T, T x T, 1 x T | 3 (`__global__`) |
| Link-frame wrapper | `kinematics.cuh` | any inner factor on link frames | m x (T + passed-through) | 3 (`__global__`, two steps) |
| Box bound, half-space | `bound.cuh` | x - u, l - x; aᵀ x - b | 2 dim x dim / 1 x dim | 2 |

## Priors (`prior.cuh`)

r = Log(Z⁻¹ X) for a state X and its measured prior mean Z (SO(2), SO(3): Log(Zᵀ X)); vectors:
r = x - z. One state per item, one measurement per factor. Jacobians are for the right
perturbation X Exp(δ).

### `<Kind>PriorLinearize`: one item into caller memory

```cpp
__device__ void VectorPriorLinearize(const float *state, const float *measured, int dim,
                                     float *residual, float *jacobian);
__device__ void SO2PriorLinearize(const float *state, const float *measured, float *residual,
                                  float *jacobian);
// SO3PriorLinearize, SE2PriorLinearize, SE3PriorLinearize, Sim2PriorLinearize,
// Sim3PriorLinearize, SL4PriorLinearize: the SO2PriorLinearize signature.
```

Linearizes one item, in any thread mapping; outputs may live in registers, shared or global
memory. For many items, stage `residual` and `jacobian` in shared memory and store a warp's items
coalesced (`cunlsdx/README.md`, Efficiency).

| Parameter | | Meaning |
|---|---|---|
| `state` | in | The state X (ambient floats, table below) |
| `measured` | in | The prior mean Z, same layout as `state` |
| `dim` | in | Vector kind only: vector size (>= 1) |
| `residual` | out | d floats: Log(Z⁻¹ X) (vector: x - z). Vector and SO(2): nullptr skips it; other kinds: always written, must not be nullptr |
| `jacobian` | out | d x d floats, row-major: ∂residual/∂δ; nullptr skips it |

| Kind | `state`, `measured` | Residual (d floats) | Jacobian |
|---|---|---|---|
| `VectorPriorLinearize` | `dim` floats | x - z (`dim`) | I |
| `SO2PriorLinearize` | 2 x 2 rotation (4); reads entries 0, 2 | θ_X - θ_Z in (-π, π] (1) | 1 |
| `SO3PriorLinearize` | 3 x 3 rotation (9) | Log(Zᵀ X) = φ (3) | J_r⁻¹(φ) |
| `SE2PriorLinearize` | 3 x 3 transform (9) | [v_x, v_y, θ] (3) | J_r⁻¹(r) |
| `SE3PriorLinearize` | 4 x 4 transform (16) | [φ, ρ] (6) | J_r⁻¹(r) |
| `Sim2PriorLinearize` | 3 x 3 [R t; 0 1/s] (9) | [u, θ, λ] (4) | J_r⁻¹(r) |
| `Sim3PriorLinearize` | 4 x 4 [R t; 0 1/s] (16) | [w, u, λ] (7) | J_r⁻¹(r) |
| `SL4PriorLinearize` | 4 x 4, det 1 (16) | 15 | I (15 x 15): exact at a zero residual; a singular Z gives E = 0 |

### `VectorPriorItem`, `SO2PriorItem`

```cpp
__device__ void VectorPriorItem(const FactorItems &items, int item, const float *measurements,
                                int dim);
__device__ void SO2PriorItem(const FactorItems &items, int item, const float *measurements);
```

The one-call function for item `item` of a batch, one thread per item: reads
`items.state_pointers[item]` and the measurement of `items.Factor(item)`, writes
`items.residuals[d item ..]` and `items.jacobians[d² item ..]` (d = `dim` or 1). Either of
`items.residuals` / `items.jacobians` may be nullptr (skipped).

| Parameter | | Meaning |
|---|---|---|
| `items` | in | The batch (one state per item); its `residuals` / `jacobians` are written through |
| `item` | in | Item index in [0, `items.num_items`) |
| `measurements` | in | Prior means: `dim` floats (vector) or 4 floats (SO(2), row-major 2 x 2) per factor |
| `dim` | in | Vector size (>= 1) |

### `<Kind>PriorError`: the group error element

```cpp
__device__ void SO3PriorError(const float *state, const float *measured, float *error);
// SE2PriorError, SE3PriorError, Sim2PriorError, Sim3PriorError, SL4PriorError: same signature.
```

E = Z⁻¹ X (SO(3): Zᵀ X), for callers that take r = Log(E) and J = J_r⁻¹(r) with
`cunlsdx/lie/` themselves.

| Parameter | | Meaning |
|---|---|---|
| `state` | in | The state X (layouts as in the `<Kind>PriorLinearize` table) |
| `measured` | in | The prior mean Z |
| `error` | out | 9 (SO(3), SE(2), Sim(2)) or 16 (SE(3), Sim(3), SL(4)) floats, row-major: E |

SE(2) / SE(3) read rows 0..1 / 0..2 and write the constant last row. SE(3), Sim(3), SL(4) use
16-byte vector loads and stores when the pointers are 16-byte aligned (scalar otherwise).
`SL4PriorError` gives E = 0 for a singular Z.

## Betweens (`between.cuh`)

Two states L (left, `state_pointers[2 item]`) and R (right, `[2 item + 1]`) and a measured
relative element Δ per factor, one convention for every kind: r = Log(Δ L⁻¹ R) for the Lie
groups (L⁻¹ = Lᵀ for rotations), r = left - right - Δ for vectors. Both are zero when L = R Δ,
so Δ = R⁻¹ L is the left state seen from the right one. Jacobian columns [∂/∂left | ∂/∂right],
right perturbation X Exp(δ).

### `<Kind>BetweenLinearize`: one item into caller memory

```cpp
__device__ void VectorBetweenLinearize(const float *left, const float *right, const float *measured,
                                       int dim, float *residual, float *jacobian);
__device__ void SE3BetweenLinearize(const float *left, const float *right, const float *measured,
                                    float *residual, float *jacobian);
// SO2…, SO3…, SE2…, Sim2…, Sim3…, SL4BetweenLinearize: the SE3BetweenLinearize signature.
```

| Parameter | | Meaning |
|---|---|---|
| `left` | in | The left state L (ambient floats, as for the priors) |
| `right` | in | The right state R |
| `measured` | in | The measured relative element Δ, same layout (vector: the difference left - right) |
| `dim` | in | Vector kind only: vector size (>= 1) |
| `residual` | out | d floats (table). Vector kind: nullptr skips it; Lie kinds: always written, must not be nullptr |
| `jacobian` | out | d x 2d floats, row-major, columns [∂/∂left \| ∂/∂right]; nullptr skips it |

| Kind | Residual (d) | Jacobian |
|---|---|---|
| `VectorBetweenLinearize` | left - right - Δ (`dim`) | [I \| -I] |
| `SO2BetweenLinearize` | Log(Δ Lᵀ R) (1) | [-1 \| 1] |
| `SO3BetweenLinearize` | Log(Δ Lᵀ R) = φ (3) | [-J_l⁻¹(r) Δ \| J_r⁻¹(r)] |
| `SE2BetweenLinearize` | [v_x, v_y, θ] (3) | [-J_l⁻¹(r) Ad(Δ) \| J_r⁻¹(r)] |
| `SE3BetweenLinearize` | [φ, ρ] (6) | [-J_l⁻¹(r) Ad(Δ) \| J_r⁻¹(r)], 3 x 3 block products |
| `Sim2BetweenLinearize` | [u_1, u_2, θ, λ] (4) | [-J_l⁻¹(r) Ad(Δ) \| J_r⁻¹(r)] |
| `Sim3BetweenLinearize` | [w, u, λ] (7) | [-J_r⁻¹(-r) Ad(Δ) \| J_r⁻¹(r)] |
| `SL4BetweenLinearize` | 15 | [-Ad(Δ) \| I], **approximate** |

The SL(4) Jacobian omits the inverse right Jacobian of the residual: exact at zero residual; a
large residual converges slower and a nonzero-residual optimum is slightly biased.

### `VectorBetweenItem`

```cpp
__device__ void VectorBetweenItem(const FactorItems &items, int item, const float *measurements,
                                  int dim);
```

`VectorBetweenLinearize` for item `item`, one thread per item: writes `items.residuals[dim item ..]`
and the dim x 2 dim block at `items.jacobians[2 dim² item]`; either may be nullptr (skipped).

| Parameter | | Meaning |
|---|---|---|
| `items` | in | The batch (two states per item); its `residuals` / `jacobians` are written through |
| `item` | in | Item index in [0, `items.num_items`) |
| `measurements` | in | `dim` floats per factor: the measured differences |
| `dim` | in | Vector size (>= 1) |

### `<Kind>BetweenError`: the group error element

```cpp
__device__ void SE3BetweenError(const float *left, const float *right, const float *measured,
                                float *error);
// SO2…, SO3…, SE2…, Sim2…, Sim3…, SL4BetweenError: same signature.
```

| Parameter | | Meaning |
|---|---|---|
| `left`, `right`, `measured` | in | L, R, Δ as for `<Kind>BetweenLinearize` |
| `error` | out | 4 (SO(2)), 9 (SO(3), SE(2), Sim(2)) or 16 (SE(3), Sim(3), SL(4)) floats, row-major: E = Δ L⁻¹ R; the residual is Log(E) |

SE(2) / SE(3) read only the active rows (~78 FMAs instead of 128 for SE(3)). `SL4BetweenError`
inverts L in registers; a singular L gives E = 0.

### `<Kind>BetweenJacobian`: the Jacobian from a computed residual

```cpp
__device__ void SE3BetweenJacobian(const float *residual, const float *measured, float *jacobian);
// SO3…, SE2…, Sim2…, Sim3BetweenJacobian: same signature.
__device__ void SL4BetweenJacobian(const float *measured, float *jacobian);
__device__ void SL4BetweenJacobianColumn(const float *measured, const float *measured_inverse,
                                         bool invertible, int column, float *jacobian);
```

The Jacobian of the table above when the residual is already known (e.g. from a residual-only
pass); one thread per item, except `SL4BetweenJacobianColumn`: one column per thread, 15 threads
(a half-warp) fill one item's 15 x 30 Jacobian.

| Parameter | | Meaning |
|---|---|---|
| `residual` | in | d floats: the item's residual r = Log(E) |
| `measured` | in | Δ (9 floats for SO(3), SE(2), Sim(2); 16 for SE(3), Sim(3), SL(4)) |
| `measured_inverse` | in | Δ⁻¹, 16 floats (unused when `invertible` is false) |
| `invertible` | in | Whether Δ is invertible; false uses Ad = I |
| `column` | in | Column in [0, 15): writes columns `column` and 15 + `column` of every row |
| `jacobian` | out | d x 2d floats, row-major, columns [∂/∂left \| ∂/∂right] |

### `<Kind>BetweenJacobianItem`

```cpp
__device__ void SO3BetweenJacobianItem(const FactorItems &items, int item, const float *residuals,
                                       const float *measurements, float *jacobians);
// SE2BetweenJacobianItem, Sim2BetweenJacobianItem, Sim3BetweenJacobianItem: same signature.
__device__ void SO2BetweenJacobianItem(float *jacobians, int item);
```

`<Kind>BetweenJacobian` for item `item`: reads `residuals[d item ..]` and the measurement of
`items.Factor(item)`, writes `jacobians[2 d² item ..]`. There are no item forms for SE(3) and SL(4).

| Parameter | | Meaning |
|---|---|---|
| `items` | in | The batch: only its factor map is read |
| `item` | in | Item index |
| `residuals` | in | d floats per item: residuals already computed for this batch |
| `measurements` | in | 9 floats per factor (Sim(3): 16) |
| `jacobians` | out | 2 d² floats per item; `SO2BetweenJacobianItem` writes [-1, 1] at `jacobians[2 item]` (independent of residual and measurement) |

## Motion priors (`motion.cuh`)

Constant-velocity (order 2) and constant-acceleration (order 3) priors on SO(2), SO(3), SE(2),
SE(3). With twist = Log(pose_k⁻¹ pose_{k+1}), J_l⁻¹ / J_r⁻¹ of the twist and the factor's dt:

```
r_pose  = twist - dt vel_k (- dt²/2 accel_k)
r_vel   = J_l⁻¹ vel_{k+1} - vel_k (- dt accel_k)
r_accel = J_l⁻¹ accel_{k+1} - accel_k
```

States per item (2 kOrder): pose_k, pose_{k+1}, vel_k, vel_{k+1} (, accel_k, accel_{k+1});
velocities and accelerations are vectors in the group's tangent layout. Jacobian columns in that
order: ∂r_pose/∂pose_k = -J_l⁻¹, ∂r_pose/∂pose_{k+1} = J_r⁻¹; the pose blocks of r_vel and r_accel
are treated as zero (a documented simplification). kOrder · D rows, 2 · kOrder · D columns.

**Group policies** `MotionSO2` (D = 1, [θ]), `MotionSO3` (3, [φ]), `MotionSE2` (3, [v_x, v_y, θ]),
`MotionSE3` (6, [φ, ρ]), each with

```cpp
static constexpr int kDim;                                           // D: tangent size
__device__ static void Twist(const float *left, const float *right, float *twist);
__device__ static void LeftInverse(const float *twist, float *jacobian);   // J_l⁻¹(twist)
__device__ static void RightInverse(const float *twist, float *jacobian);  // J_r⁻¹(twist)
```

| Parameter | | Meaning |
|---|---|---|
| `left`, `right` | in | pose_k, pose_{k+1}: row-major rotations / transforms (SO(2) 4, SO(3) 9, SE(2) 9, SE(3) 16 floats) |
| `twist` | out / in | D floats: Log(left⁻¹ right) (Twist writes it, the Jacobians read it) |
| `jacobian` | out | D x D floats, row-major |

```cpp
template <class Group, int kOrder>
struct MotionPriorShape {  // kDim, kRows = kOrder D, kCols = 2 kOrder D,
                           // kRowStride = kCols | 1, kStageFloats = 32 * kRowStride
};

template <class Group, int kOrder, bool kJacobian>
__device__ void MotionPriorWarp(const FactorItems &items, const float *time_steps,
                                float const *const *state_pointers, float *residuals,
                                float *jacobians, int warp_first, float *stage);
```

**Threading: warp scope.** Every lane of the warp must call it; lane `threadIdx.x % 32` (1D
blocks) handles item `warp_first + lane`; lanes past `items.num_items` only take part in the
stores. Outputs are written row by row through `stage` (`WriteWarpRows`, coalesced). Typical
kernel: blocks of 128 threads, `warp_first = blockIdx.x * 128 + 32 * warp`.

| Parameter | | Meaning |
|---|---|---|
| `Group`, `kOrder`, `kJacobian` | template | Group policy; 2 (velocity) or 3 (acceleration); write Jacobians or residuals only |
| `items` | in | The batch: item count and factor map |
| `time_steps` | in | One dt per factor (> 0), indexed by `items.Factor(t)` |
| `state_pointers` | in | `items.state_pointers` (2 kOrder per item), passed separately so the kernel can restrict-qualify it |
| `residuals` | out | `items.residuals`: kRows floats per item (passed separately, as above) |
| `jacobians` | out | `items.jacobians`: kRows x kCols per item, row-major; only written with kJacobian |
| `warp_first` | in | First item of this warp |
| `stage` | in,out | `MotionPriorShape<Group, kOrder>::kStageFloats` floats of shared memory owned by the warp |

## Square-root information (`information.cuh`)

Weights by the row-major m x m square-root information S of the item's factor: y = S x in place,
with a fixed summation order (an item gives bitwise the same result however many items are
evaluated together). A **vector** v is either an item's residual (1 vector per item, element
stride 1, item stride m) or one Jacobian column (J vectors per item, element stride J, item
stride m J). Vector v starts at `data[(v / vectors_per_item) * item_stride + v % vectors_per_item]`.
One thread per vector.

```cpp
__device__ float *SqrtInformationVector(float *data, int vector_index, int vectors_per_item,
                                        int item_stride);
__device__ void SqrtInformationStagedVector(const FactorItems &items, const float *sqrt_information,
                                            float *data, int residual_size, int vectors_per_item,
                                            int item_stride, int element_stride, int vector_index,
                                            float *staging, int staging_stride);
__device__ void SqrtInformationDirectVector(const FactorItems &items, const float *sqrt_information,
                                            float *data, int residual_size, int vectors_per_item,
                                            int item_stride, int element_stride, int vector_index,
                                            float *scratch);
```

`SqrtInformationVector` **returns** the start of vector `vector_index` in `data`.
`SqrtInformationStagedVector` copies x into `staging` first; `SqrtInformationDirectVector` is for
residual sizes too large to stage: it writes y = S x to `scratch`, then copies it over x (same
summation order).

| Parameter | | Meaning |
|---|---|---|
| `items` | in | The batch: only its factor map is read (factor of vector v: `items.Factor(v / vectors_per_item)`) |
| `sqrt_information` | in | `residual_size`² floats per factor: the row-major S |
| `data` | in,out | The residuals or Jacobians being weighted |
| `residual_size` | in | m: rows of S |
| `vectors_per_item` | in | 1 for residuals; the Jacobian column count J for Jacobians |
| `item_stride` | in | Floats between two items in `data`: m (residuals) or m J (Jacobians) |
| `element_stride` | in | Floats between two elements of a vector: 1 (residuals) or J (Jacobians) |
| `vector_index` | in | The vector v, in [0, `num_items * vectors_per_item`) |
| `staging` | in,out | Scratch for x: `residual_size` floats, `staging_stride` apart, owned by the thread (typically shared memory, `block_staging + threadIdx.x`) |
| `staging_stride` | in | Floats between entries of `staging` (typically `blockDim.x`) |
| `scratch` | out | `residual_size` floats owned by the thread: receives y before the copy back |

Closed-form S of the motion priors, one thread per factor:

```cpp
template <int Dim>
__device__ void ConstantVelocitySqrtInformationItem(const float *time_steps, const float *qc_diag,
                                                    int factor, float *sqrt_information_out);
template <int Dim>
__device__ void ConstantAccelerationSqrtInformationItem(const float *time_steps,
                                                        const float *qc_diag, int factor,
                                                        float *sqrt_information_out);
```

S = L_M(dt)ᵀ ⊗ diag(1/√qc), L_M(dt) the lower Cholesky factor of M(dt), so Sᵀ S = M(dt) ⊗ Qc⁻¹;
M(dt) = [[12/dt³, -6/dt²], [-6/dt², 4/dt]] (constant velocity, k = 2) or [[720/dt⁵, -360/dt⁴,
60/dt³], [-360/dt⁴, 192/dt³, -36/dt²], [60/dt³, -36/dt², 9/dt]] (constant acceleration, k = 3).

| Parameter | | Meaning |
|---|---|---|
| `Dim` | template | Tangent size of the motion prior's group (e.g. 1, 3, 6) |
| `time_steps` | in | One dt per factor (> 0) |
| `qc_diag` | in | `Dim` floats: diagonal of the process-noise PSD Qc (> 0), shared by every factor |
| `factor` | in | Factor index |
| `sqrt_information_out` | out | (k Dim)² floats per factor: writes the whole row-major block at `sqrt_information_out[factor (k Dim)²]` |

## Dynamics (`dynamics.cuh`)

Factors between consecutive knots k and k+1 with a time step dt per factor (`time_steps[factor]`).
Pose residuals are step defects e = Log((X_k Exp(dt ξ))⁻¹ X_{k+1}) on the right-perturbed tangent
([v_x, v_y, θ] for SE(2), [φ, ρ] for SE(3)). Jacobian columns follow the item's states in order.

### Step models: one thread per item

Each model is a struct with `kStates` (state pointers per item), `kRows`, `kColumns`, optional
parameters, and

```cpp
template <bool kJacobian>
__device__ void Item(float const *const *states, const float *time_step, float *output_row) const;
```

| Parameter | | Meaning |
|---|---|---|
| `kJacobian` | template | Write the Jacobian too (false: residual only) |
| `states` | in | The item's `kStates` state pointers (`items.state_pointers + kStates * item`), table below |
| `time_step` | in | Pointer to the item's dt (`time_steps + items.Factor(item)`, > 0) |
| `output_row` | out | `kRows` floats of residual, then (with kJacobian) the row-major kRows x kColumns Jacobian |

The calling kernel stages `output_row` in shared memory and writes it to the FactorItems layout
with coalesced stores (no kernel is provided).

| Struct | Parameters | States (Jacobian columns) | Rows x cols | Residual |
|---|---|---|---|---|
| `SE2Kinematics` | – | X_k (3), ξ_k = [v_x, v_y, ω] (3), X_{k+1} (3) | 3 x 9 | Log((X_k Exp(dt ξ_k))⁻¹ X_{k+1}) |
| `SE2DifferentialDrive` | `wheel_radius` r, `track_width` b [m] | T_k (3), u_k = [ω_L, ω_R] (2), T_{k+1} (3) | 3 x 8 | defect with ξ = [r (ω_R + ω_L)/2, 0, r (ω_R - ω_L)/b] |
| `SE2KinematicBicycle` | `wheelbase` L [m] | T_k (3), z_k = [v, δ] (2), u_k = [a, δ̇] (2), T_{k+1} (3), z_{k+1} (2) | 5 x 12 | defect with ξ = [v, 0, v tan δ / L]; z_{k+1} - z_k - dt u_k |
| `SE3Kinematics` | – | T_k (6), ξ_k = [ω, v] (6), T_{k+1} (6) | 6 x 18 | Log((T_k Exp(dt ξ_k))⁻¹ T_{k+1}) |
| `SE3DifferentialDrive` | `wheel_radius`, `track_width` | T_k (6), u_k = [ω_L, ω_R] (2), T_{k+1} (6) | 4 x 14 | rows 2..5 of the defect, ξ = [0, 0, ω, v, 0, 0] |
| `SE3KinematicBicycle` | `wheelbase` | T_k (6), z_k (2), u_k (2), T_{k+1} (6), z_{k+1} (2) | 6 x 18 | rows 2..5 of the defect, ξ = [0, 0, v tan δ / L, v, 0, 0]; 2 Euler rows |
| `SO3Kinematics` | – | R_k (3), ω_k (3), R_{k+1} (3) | 3 x 9 | Log((R_k Exp(dt ω_k))ᵀ R_{k+1}) |

Step-defect Jacobians: ∂e/∂X_k = -J_l⁻¹(e) Ad(E⁻¹); ∂e/∂ξ = -dt J_l⁻¹(e) J_r(dt ξ);
∂e/∂X_{k+1} = J_r⁻¹(e), chained through ∂ξ/∂u or ∂ξ/∂z for the vehicle models.

### Rigid bodies: one warp per 32 items

```cpp
struct QuadrotorParameters { float mass; float inertia[3]; float arm_length;
                             float torque_coefficient; float linear_drag; float gravity; };
struct QuadrupedParameters { float mass; float inertia[3]; float gravity; };

// Quadrotor::Warp and Quadruped::Warp:
template <bool kJacobian>
__device__ void Warp(const FactorItems &items, const float *time_steps,
                     float const *const *state_pointers, float *residuals, float *jacobians,
                     int warp_first, int lane, float *stage) const;
```

| Field | Meaning |
|---|---|
| `mass` | m [kg] (> 0) |
| `inertia` | Diagonal body inertia (J_x, J_y, J_z) [kg m²] |
| `arm_length` | Quadrotor: rotor distance from the center [m] |
| `torque_coefficient` | Quadrotor: k_m, yaw reaction torque per unit thrust [m] |
| `linear_drag` | Quadrotor: D, v̇ gets -D v [1/s] |
| `gravity` | g [m/s²], along -z of the world frame |

| Parameter | | Meaning |
|---|---|---|
| `kJacobian` | template | Write the Jacobians too |
| `items` | in | The batch: item count and factor map |
| `time_steps` | in | One dt per factor (> 0) |
| `state_pointers` | in | `items.state_pointers` (7 per item), passed separately so the kernel can restrict-qualify it |
| `residuals` | out | `items.residuals`: 12 floats per item (passed separately, as above) |
| `jacobians` | out | `items.jacobians`: 12 x kColumns per item; only written with kJacobian |
| `warp_first` | in | First item of this warp |
| `lane` | in | `threadIdx.x % 32`, computed once by the caller |
| `stage` | in,out | 32 x `kRowStride` floats of shared memory owned by the warp |

Every lane of the warp must call `Warp`; lane `lane` evaluates item `warp_first + lane`.

| Struct | Members | States (7) | Rows x cols | Residual rows |
|---|---|---|---|---|
| `Quadrotor` | `prm` (`QuadrotorParameters`); `kRowStride` 29 | T_k, v_k (world), ω_k (body), f_k (4 thrusts), T_{k+1}, v_{k+1}, ω_{k+1} | 12 x 28 | step defect, ξ = [ω; Rᵀ v] (6); v' - v - dt (R e₃ Σf/m - D v - g e₃) (3); ω' - ω - dt J⁻¹(τ(f) - ω × Jω) (3) |
| `Quadruped` | `contacts` (4 flags s_i per factor), `foot_positions` (12 floats per factor, world), `prm`; `kRowStride` 37 | T_k, v_k, ω_k, F_k (4 x 3 forces), T_{k+1}, v_{k+1}, ω_{k+1} | 12 x 36 | step defect (6); m v̇ = Σ s_i f_i - m g e₃ (3); J ω̇ = Rᵀ Σ s_i (p_i - p) × f_i - ω × Jω (3) |

Quadrotor in X configuration: rotor i at a (s_x, s_y), a = arm_length / √2, (s_x, s_y) = (+1, -1),
(-1, +1), (+1, +1), (-1, -1); rotors 0, 1 exert yaw torque -k_m f_i, rotors 2, 3 +k_m f_i.
`Quadruped::Cross(left, right, product)` is a public product = left × right helper.

## Clearance (`clearance.cuh`)

c = radius + margin - ‖p - o‖ for the position p of a pose and an obstacle (center o, radius) per
factor; c > 0 means the pose is too close. Meant as an inequality constraint c ≤ 0.

```cpp
struct SE2DiskClearance {    // obstacle [o_x, o_y, radius]; Jacobian 1 x 3 ([v_x, v_y, θ])
  static constexpr int kObstacleSize = 3, kColumns = 3;
  float margin;
  template <bool kJacobian>
  __device__ void Item(const float *pose, const float *obstacle, float *output_row) const;
};
struct SE3SphereClearance {  // obstacle [o_x, o_y, o_z, radius]; Jacobian 1 x 6 ([φ, ρ])
  static constexpr int kObstacleSize = 4, kColumns = 6;
  float margin;
  template <bool kJacobian>
  __device__ void Item(const float *pose, const float *obstacle, float *output_row) const;
};
```

One thread per item. Jacobian (right perturbation, d = p - o): -(dᵀ/‖d‖) R on the translation
columns, 0 on rotation; 0 when d = 0. The caller copies `output_row` into the FactorItems layout.

| Parameter / field | | Meaning |
|---|---|---|
| `margin` | field | Safety distance added to every radius (>= 0) |
| `kJacobian` | template | Write the Jacobian row too |
| `pose` | in | The item's state: SE(2) 3 x 3 (9 floats) or SE(3) 4 x 4 (16) |
| `obstacle` | in | `kObstacleSize` floats of the item's factor (`obstacles + kObstacleSize * items.Factor(item)`) |
| `output_row` | out | c at `output_row[0]`; with kJacobian the row at `output_row[1, 1 + kColumns)` |

## Joint axis (`joint_axis.cuh`)

Two SE(3) poses X₀ = (R₀, p₀), X₁ = (R₁, p₁) per item (`state_pointers[2 item]`, `[2 item + 1]`)
and a unit axis a per factor (`axes[3 factor]`, normalized on read). Jacobian columns
[φ₀, ρ₀, φ₁, ρ₁]: the right-perturbation tangent [φ, ρ] (rotation first) of each pose. One thread
per item.

```cpp
__device__ void SE3AxisAlignmentItem(int item, int factor, const float *axes,
                                     float const *const *state_pointers, float *residuals,
                                     float *jacobians);
__device__ void SE3AxisOffsetItem(int item, int factor, const float *axes,
                                  float const *const *state_pointers, float *residuals,
                                  float *jacobians);
```

| Function | Residual | Rows x cols | Meaning |
|---|---|---|---|
| `SE3AxisAlignmentItem` | R₁ a - R₀ a | 3 x 12 | the axis has the same world direction in both frames (revolute joint) |
| `SE3AxisOffsetItem` | r_k = (R₀ b_k)·(p₁ - p₀), k = 1, 2; b_k ⟂ a | 2 x 12 | p₁ lies on the line through p₀ along R₀ a |

| Parameter | | Meaning |
|---|---|---|
| `item` | in | Item index (states and output rows) |
| `factor` | in | `items.Factor(item)`, computed by the caller (selects the axis) |
| `axes` | in | 3 floats per factor: the axis a in the pose frames (nonzero) |
| `state_pointers` | in | 2 per item, each a row-major 4 x 4 SE(3) transform |
| `residuals` | out | 3 (alignment) or 2 (offset) floats per item; always written |
| `jacobians` | out | 3 x 12 or 2 x 12 floats per item, row-major; nullptr skips them |

The functions take the FactorItems arrays separately (not a `FactorItems`) so the kernel can
restrict-qualify them. `detail::joint_axis` (`ReadPose`, `ReadAxis`, `Mul`, `MulSkew`,
`Perpendiculars`) is internal.

## Registration (`registration.cuh`)

One SE(3) state T = [R t; 0 1] (row-major 4 x 4, 16 floats) per item; 3D points and normals per
factor, 3 floats each. Jacobians are row-major, columns [∂/∂φ | ∂/∂ρ] of the right perturbation
T Exp([φ, ρ]). One thread per item. `items.residuals` and `items.jacobians` are each skipped when
null (the Jacobian is written even without residuals).

| Function | Residual | Size | Jacobian [∂/∂φ \| ∂/∂ρ] |
|---|---|---|---|
| `PointToPointItem` | p - (R q + t) | 3 x 6 | [R [q]x \| -R] |
| `PointToPlaneItem` | n · (p - (R q + t)) | 1 x 6 | [n'ᵀ [q]x \| -n'ᵀ], n' = Rᵀ n |
| `SymmetricPointToPlaneItem` | (T⁻¹ p - T q) · N, N = n_p + n_q | 1 x 6 | [n_Rᵀ [q]x + Nᵀ [u]x \| -(n_R + N)ᵀ], n_R = Rᵀ N, u = Rᵀ (p - t) |

### `PointToPointItem`

```cpp
__device__ void PointToPointItem(const FactorItems &items, int item, const float *p_points,
                                 const float *q_points);
```

r = p - T q: zero when T maps q onto p (T maps q's frame to p's).

| Parameter | | Meaning |
|---|---|---|
| `items` | in, out | The batch: reads the pose `state_pointers[item]`; writes `residuals[3 item, +3)` and the 3 x 6 block `jacobians[18 item, +18)`; either output may be null |
| `item` | in | The item to evaluate, in [0, `items.num_items`) |
| `p_points` | in | 3 floats per factor: p, in the frame T maps to |
| `q_points` | in | 3 floats per factor: q, in the frame T maps from |

### `PointToPlaneItem`

```cpp
__device__ void PointToPlaneItem(const FactorItems &items, int item, const float *p_points,
                                 const float *q_points, const float *plane_normals);
```

r = n · (p - T q): the signed distance of T q from the plane through p with normal n. n is not
rotated by T: pass the target cloud's normal at p; a normal estimated at q must first be rotated
into p's frame.

| Parameter | | Meaning |
|---|---|---|
| `items` | in, out | The batch: reads the pose `state_pointers[item]`; writes `residuals[item]` and `jacobians[6 item, +6)`; either may be null |
| `item` | in | The item to evaluate |
| `p_points` | in | 3 floats per factor: p, a point on the plane |
| `q_points` | in | 3 floats per factor: q, in the frame T maps from |
| `plane_normals` | in | 3 floats per factor: the plane normal n at p, in p's frame (unit length for a metric residual) |

### `SymmetricPointToPlaneItem`

```cpp
__device__ void SymmetricPointToPlaneItem(const FactorItems &items, int item,
                                          const float *p_points, const float *q_points,
                                          const float *p_normals, const float *q_normals);
```

r = (T⁻¹ p - T q) · (n_p + n_q). T is the **half** transform: r = 0 when p = T² q, so T² maps q's
frame to p's, the same direction as the T of the two factors above (the registration result is
T²).

| Parameter | | Meaning |
|---|---|---|
| `items` | in, out | The batch: reads the pose `state_pointers[item]`; writes `residuals[item]` and `jacobians[6 item, +6)`; either may be null |
| `item` | in | The item to evaluate |
| `p_points` | in | 3 floats per factor: p |
| `q_points` | in | 3 floats per factor: q |
| `p_normals` | in | 3 floats per factor: the surface normal n_p at p |
| `q_normals` | in | 3 floats per factor: the surface normal n_q at q |

## Reprojection (`reprojection.cuh`)

Pinhole projection through a world_from_rig SE(3) pose T = (R, t), an optional camera_from_rig
pose E per factor, observations in **normalized** image coordinates ((u - c_x)/f_x,
(v - c_y)/f_y):

```
p_r = Rᵀ (P - t),   p_c = E p_r,   r = p_c.xy / p_c.z - observation
```

Right perturbation T Exp([φ, ρ]) (rig frame). With A = ∂(x/z, y/z)/∂p_c · E_R (2 x 3), row i of
the Jacobian is [A_i × p_r, -A_i | A_i Rᵀ]: columns 0–2 rotation, 3–5 translation, 6–8 point.

### `ProjectionItem`

```cpp
template <bool kPointState>
__device__ void ProjectionItem(const FactorItems &items, int item, const float *observations,
                               const float *points_world, const float *camera_from_rig,
                               float z_threshold);
```

Residual (2 rows) and row-major Jacobian of item `item`: 2 x 9 for bundle adjustment, 2 x 6 for
PnP. One thread per item.

| `kPointState` | States | Point | Size |
|---|---|---|---|
| `true` (bundle adjustment) | pose `state_pointers[2 item]`, point `state_pointers[2 item + 1]` (3 floats) | the point state | 2 x 9 |
| `false` (PnP) | pose `state_pointers[item]` | `points_world[3 f]` | 2 x 6 |

| Parameter | | Meaning |
|---|---|---|
| `items` | in, out | The batch: reads the states above (pose: row-major 4 x 4, 16 floats); writes `residuals[2 item, +2)` and the Jacobian block at `jacobians[18 item]` (2 x 9) or `[12 item]` (2 x 6) |
| `item` | in | The item to evaluate, in [0, `items.num_items`) |
| `observations` | in | 2 floats per factor: the observation in normalized image coordinates |
| `points_world` | in | 3 floats per factor: the world point (PnP); unused, may be null, with `kPointState` |
| `camera_from_rig` | in | 16 floats per factor: row-major 4 x 4 camera_from_rig; null for the identity |
| `z_threshold` | in | Smallest camera depth p_c.z of a valid projection (e.g. 1e-3, in the points' units) |

A point with p_c.z < `z_threshold` gives a zero residual and a zero Jacobian. Nothing is written
when `items.residuals` is null; the Jacobian is skipped when `items.jacobians` is null.
`detail::projection` (`RigAndCameraPoint`, `ProjectionJacobian`) is internal.

## IMU preintegration (`imu.cuh`)

The IMU factor between keyframes a and b integrates its raw samples (marginalizing intermediate
states) at every evaluation. Namespace `cunlsdx::factor::imu` except `ImuParameters`.

**States** per item (6, in this order): T_a (SE(3) world_from_rig, row-major 4 x 4), v_a (3,
world velocity of the IMU), b_a = [b_g, b_a] (6, gyro then accel bias), T_b, v_b, b_b. Tangent
SE(3) [φ, ρ] (right perturbation), vectors additive. 15 rows, Jacobian 15 x 30 (columns
6 + 3 + 6 + 6 + 3 + 6).

- Rows 0–8: L⁻¹ e, e = [e_R, e_v, e_p] the defect of keyframe b against the prediction from a
  (world frame, IMU mounted at `body_from_imu`), Σ = L Lᵀ the propagated covariance.
- Rows 9–14: (b_b - b_a) / (σ_b √T), gyro then accel bias random walk, T the chain's duration.
- A chain without duration (no samples, or only Δt ≤ 0) gives all-zero rows.

**Samples**: factor f integrates `samples[7 k, +7)` for k in [`offsets[f]`, `offsets[f + 1]`):
ω (3, gyro rate in the IMU frame, rad/s), a (3, specific force in the IMU frame, m/s²), Δt (s).
`offsets` has N + 1 nondecreasing entries.

### `ImuParameters`

24 floats, passed by value. Densities are continuous-time: a step of Δt has variance σ² Δt.

| Field | Meaning |
|---|---|
| `gravity[3]` | World-frame gravity [m/s²], e.g. (0, 0, -9.81) |
| `gyro_noise_density` | σ_g [rad/s/√Hz] |
| `accel_noise_density` | σ_a [m/s²/√Hz] |
| `integration_noise_density` | σ_i [m/√s]: position noise of the Euler step |
| `gyro_bias_random_walk` | σ_bg [rad/s²/√Hz] |
| `accel_bias_random_walk` | σ_ba [m/s³/√Hz] |
| `body_from_imu[16]` | Row-major 4 x 4 pose of the IMU in the body (rig) frame |

### `ImuKernel`

```cpp
template <bool kJacobian>
__global__ void __launch_bounds__(kBlockSize, kJacobian ? 2 : 3)
    ImuKernel(const float *__restrict__ samples, const int *__restrict__ offsets,
              ImuParameters parameters, float const *const *__restrict__ state_pointers,
              float *__restrict__ residuals, float *__restrict__ jacobians, int num_items,
              const int *__restrict__ factor_ids, int num_factors, int group_size);
```

| Parameter | | Meaning |
|---|---|---|
| `kJacobian` | tparam | Whether to write the Jacobian (false: residuals only, `jacobians` unused) |
| `samples` | in | 7 floats per sample: ω (3), a (3), Δt |
| `offsets` | in | N + 1 ints: factor f integrates samples [offsets[f], offsets[f + 1]) |
| `parameters` | in | Gravity, noise densities, mounting |
| `state_pointers` | in | 6 per item: T_a (16), v_a (3), b_a (6), T_b, v_b, b_b |
| `residuals` | out | num_items · 15 floats |
| `jacobians` | out | num_items · 15 · 30 floats, row-major 15 x 30 per item |
| `num_items` | in | n: items to evaluate |
| `factor_ids` | in | n factor indices, or null for f(t) = t % N |
| `num_factors` | in | N |
| `group_size` | in | Lanes per item: a power of 2 in [1, `kMaxGroupSize`]. Any other value writes NaN to every output, so the solve stops on a non-finite cost |

**Launch**: `kBlockSize` (128) threads per block (required); ⌈n / (128 / group_size)⌉ blocks
(block b evaluates items b · (128 / group_size) + [0, 128 / group_size)); `SharedFloats(kJacobian,
group_size) * sizeof(float)` bytes of dynamic shared memory (at most 29952 bytes).

Each lane of an item's group integrates at least `kMinSamplesPerLane` (4) samples into an
`imu::Summary`; the group combines the summaries in a binary tree, the leader writes the outputs
through a per-warp stage (coalesced stores). Use `group_size` 1 for large batches; larger groups
cut the sequential depth for batches too small to fill the GPU: pick the largest power of 2 with
N · group_size ≤ SMs · `kTargetThreadsPerSM` (256) and group_size · 4 ≤ samples per factor.

### `SharedFloats`

```cpp
__host__ __device__ constexpr int SharedFloats(bool jacobian, int group_size);
```

| Parameter | | Meaning |
|---|---|---|
| `jacobian` | in | The kernel's `kJacobian` |
| `group_size` | in | The kernel's `group_size` |

**Returns** the floats of dynamic shared memory per block of `ImuKernel`.

### Constants

| Constant | Value | Meaning |
|---|---|---|
| `kBlockSize` | 128 | Threads per block of `ImuKernel` (required) |
| `kRows`, `kColumns` | 15, 30 | Rows and Jacobian columns per item |
| `kSampleSize` | 7 | Floats per sample |
| `kMaxGroupSize` | 32 | Largest `group_size` |
| `kTargetThreadsPerSM` | 256 | Resident threads per SM to aim for when choosing `group_size` |
| `kMinSamplesPerLane` | 4 | Fewest samples worth a lane of their own |
| `kMinVariance` | 1e-36 | Variance floor of chains with positive duration (keeps a singular Σ finite) |

`imu::Summary`, `Step`, `Combine`, `Propagate`, `WriteGroupRows`, `WarpRegionFloats`, `Identity`,
the 3 x 3 helpers (`Mul`, `MulBt`, `MulAt`, `MulRotation`, `MulRotationT`, `Rotate`, `RowMul`,
`MulSkew`, `Tri`) and `kRowStride`, `kSummaryFloats`, `kResidualSummaryFloats` are internal
building blocks of the kernel (documented in the header).

## Kinematics / articulations (`kinematics.cuh`, `articulation.h`)

Factors on articulated robots. State 0 of every item is an **instance**; its tangent has T =
`view.num_dofs` columns. Primitives read the instance's cache of link poses and motion columns
(filled by the caller's forward kinematics); they run no forward kinematics.

**Instance state** (J joints = links, C coordinates, T DOFs; `ambient` = C + 12 J + 6 T floats):

| Floats | Content |
|---|---|
| x[0, C) | joint_q, the coordinates (ball: quaternion x, y, z, w; free: position, then quaternion; others: one per DOF) |
| x[C + 12 l, +12) | world pose of link l, row-major 3 x 4 [R \| p] |
| x[C + 12 J + 6 j, +6) | motion column of DOF j, [ω, v]: world angular velocity and velocity of the point at the world origin, per unit of DOF j |

### `ArticulationView`

Namespace `cunlsdx`; device arrays, no ownership; passed by value. Joints are in topological
order of `order`; joint j moves link `child[j]`.

| Field | Meaning |
|---|---|
| `num_joints` | J, equal to the number of links |
| `num_coords` | C: coordinates per instance |
| `num_dofs` | T: DOFs, the tangent size of an instance |
| `ambient` | Floats per instance state: C + 12 J + 6 T |
| `ancestor_words` | W = ⌈T / 32⌉: words of one link's ancestor-DOF bitset |
| `order` | J joint indices, parents first |
| `type` | J joint type codes (`kArticulationBall` = 2: quaternion x, y, z, w, 3 DOFs; `kArticulationFree` = 4: position then quaternion, 6 DOFs) |
| `parent`, `child` | J parent links (-1: root frame) and child links |
| `q_start`, `qd_start` | J + 1 coordinate and DOF offsets per joint |
| `dof_dim` | 2 J (linear, angular) axis counts |
| `X_p`, `X_c_inv` | 12 J floats each: parent-to-joint and inverse child-to-joint transforms, row-major 3 x 4 |
| `axis` | 3 T floats: unit axis of each DOF (zero for ball and free DOFs) |
| `root` | 12 floats: root pose, row-major 3 x 4 |
| `scalar_coord` | T: coordinate of each scalar DOF, -1 for ball and free DOFs |
| `dof_joint` | T: the joint that owns each DOF |
| `ancestors` | J W words: bit j % 32 of word j / 32 of link l set iff DOF j moves link l |

### Common to the kernels

Each kernel takes the FactorItems fields as its last, restrict-qualified parameters:

| Parameter | | Meaning |
|---|---|---|
| `state_pointers` | in | Per item: the instance (and, for the wrapper, the passed-through states) |
| `residuals` | out | n · m floats |
| `jacobians` | out | n · m · columns floats, row-major per item; unused without `kJacobian` |
| `num_items` | in | n: items to evaluate |
| `factor_ids` | in | n factor indices, or null for f(t) = t % N |
| `num_factors` | in | N |

`view` (`ArticulationView`) is the kinematic tree. A link or DOF outside the topology gives a NaN
residual (`KinematicNaN()`, quiet NaN 0x7fc00000) and a zero Jacobian.

Thread mapping of `LinkTargetKernel`, `PostureKernel`, `MimicJointKernel`: one group of
`kLanesPerItem` lanes (`kMimicJointGroup` = 8 for mimic) per item, item = (blockIdx.x ·
`kKinematicsBlock` + threadIdx.x) / lanes. They index with `kKinematicsBlock` (128), not
blockDim.x: **launch with exactly 128 threads per block**, ⌈n · lanes / 128⌉ blocks, no shared
memory. Lane 0 writes the residual; lane l writes Jacobian columns l, l + lanes, … of every row.
The wrapper kernels take any block size.

### `LinkTargetKernel`

```cpp
enum class LinkTargetRows { kPosition, kOrientation, kPose };

template <LinkTargetRows kRows, int kLanesPerItem, bool kJacobian>
__global__ void __launch_bounds__(kKinematicsBlock)
    LinkTargetKernel(ArticulationView view, const int *__restrict__ links,
                     const float *__restrict__ frames, const float *__restrict__ targets,
                     const float *__restrict__ weights,
                     float const *const *__restrict__ state_pointers,
                     float *__restrict__ residuals, float *__restrict__ jacobians, int num_items,
                     const int *__restrict__ factor_ids, int num_factors);
```

A point or frame on a link against a world target; m = 3 (kPosition, kOrientation) or 6 (kPose,
position rows first) rows, m x T Jacobian. kPosition r = R_L c + p_L - target; kOrientation
r = Log(R_L R_off R_targetᵀ); each row times its weight. Column j: ω_j × x_w + v_j (position
rows), J_l⁻¹(r) ω_j (orientation rows), zero for DOFs that do not move the link.

| Parameter | | Meaning |
|---|---|---|
| `kRows` | tparam | kPosition, kOrientation or kPose |
| `kLanesPerItem` | tparam | Lanes per item, a power of 2 in [1, 32] (more for many DOFs) |
| `kJacobian` | tparam | Whether to write the Jacobian |
| `view` | in | Kinematic tree |
| `links` | in | N ints: the link of each factor, in [0, J) |
| `frames` | in | Per factor: point c (kPosition, 3), rotation offset R_off as quaternion x, y, z, w (kOrientation, 4) or both (kPose, 7); null for none |
| `targets` | in | Per factor: position (3), quaternion (4) or both (7) |
| `weights` | in | m floats per factor (row weights), or null for ones |

### `PostureKernel`

```cpp
template <int kLanesPerItem, bool kJacobian>
__global__ void __launch_bounds__(kKinematicsBlock)
    PostureKernel(ArticulationView view, const float *__restrict__ targets,
                  const float *__restrict__ weights,
                  float const *const *__restrict__ state_pointers, float *__restrict__ residuals,
                  float *__restrict__ jacobians, int num_items, const int *__restrict__ factor_ids,
                  int num_factors);
```

r = joint_q - target per joint in the tangent (ball joints and free-joint rotations:
Log(R(q) R(q*)ᵀ)), times the per-DOF weight; T rows. T x T Jacobian, block diagonal: J_l⁻¹ for
rotation blocks, the identity otherwise, times the row weight.

| Parameter | | Meaning |
|---|---|---|
| `kLanesPerItem` | tparam | Lanes per item, a power of 2 in [1, 32] |
| `kJacobian` | tparam | Whether to write the Jacobian |
| `view` | in | Kinematic tree |
| `targets` | in | C floats per factor: the target joint_q |
| `weights` | in | T floats per factor (per-DOF weights), or null for ones |

### `MimicJointKernel`

```cpp
template <bool kJacobian>
__global__ void __launch_bounds__(kKinematicsBlock)
    MimicJointKernel(ArticulationView view, const int *__restrict__ mimic_dofs,
                     const int *__restrict__ reference_dofs, const float *__restrict__ coefficients,
                     float const *const *__restrict__ state_pointers,
                     float *__restrict__ residuals, float *__restrict__ jacobians, int num_items,
                     const int *__restrict__ factor_ids, int num_factors);
```

One row r = q_m - (a + b q_r) for the scalar coordinates of DOFs `mimic_dofs[f]` and
`reference_dofs[f]`; Jacobian row e_mᵀ - b e_rᵀ. A DOF out of range or of a ball or free joint
gives a NaN residual and a zero row.

| Parameter | | Meaning |
|---|---|---|
| `kJacobian` | tparam | Whether to write the Jacobian |
| `view` | in | Kinematic tree |
| `mimic_dofs` | in | N ints: the DOF m that follows |
| `reference_dofs` | in | N ints: the DOF r it follows |
| `coefficients` | in | 2 floats per factor: offset a, multiplier b |

### `PostureQuatError`

```cpp
__device__ void PostureQuatError(const float *quaternion, const float *target_quaternion,
                                 float *error);
```

φ = Log(R(q) R(q*)ᵀ), the rotation residual of a ball joint in `PostureKernel` (both quaternions
normalized first; Jacobian J_l⁻¹(φ)).

| Parameter | | Meaning |
|---|---|---|
| `quaternion` | in | 4 floats: current rotation q (x, y, z, w) |
| `target_quaternion` | in | 4 floats: target rotation q* (x, y, z, w) |
| `error` | out | 3 floats: φ |

### Link-frame wrapper (two kernels)

Feeds frames on the links of an instance to any inner factor. The wrapper's state 0 is the
instance; its other states are the inner factor's non-frame slots. `FrameView` says what an inner
frame slot receives:

| `FrameView` | Floats | Tangent |
|---|---|---|
| `kPose` | 16, row-major 4 x 4 world_from_frame (SE(3)) | 6, [φ, ρ] of F Exp([φ, ρ]) (rotation first, in the frame) |
| `kPosition` | 3, frame origin in the world | 3, additive |
| `kOrientation` | 9, row-major 3 x 3 rotation (SO(3)) | 3, φ of R Exp(φ) (in the frame) |

`LinkFrameViewTangent(view)` returns the tangent size (6 or 3). Limits: `kLinkFrameMaxSlots` (8)
slots, `kLinkFrameFloats` (16) scratch floats per item and frame slot.

`LinkFrameSlotMap` (plain data, by value):

| Field | Meaning |
|---|---|
| `num_inner` | State slots of the inner factor (≤ 8) |
| `num_outer` | State slots of the wrapper: 1 + passed-through slots |
| `num_frame_slots` | Inner slots that receive a link frame |
| `inner_cols`, `outer_cols` | Jacobian columns of the inner factor and of the wrapper (T + passed-through tangents) |
| `frame_inner[s]`, `frame_view[s]` | Inner slot and view of frame slot s |
| `outer_of_inner[k]` | Outer slot of inner slot k, -1 for a frame slot |
| `inner_col[k]` | First Jacobian column of inner slot k |
| `inner_of_outer[o]`, `outer_col[o]` | Inner slot and first Jacobian column of outer slot o ≥ 1 |

Steps: (1) `GatherLinkFramesKernel`; (2) the caller evaluates the inner factor on
`inner_state_pointers` (m rows, `map.inner_cols` columns, Jacobian to `inner_jacobians`; its
residuals are the wrapper's); (3) `CarryLinkFrameJacobianKernel`. `kUnused` (leave the default)
makes each `__global__` a template, so the header can be included in several translation units.

```cpp
template <int kUnused = 0>
__global__ void GatherLinkFramesKernel(ArticulationView view, LinkFrameSlotMap map,
                                       const int *__restrict__ topology_links,
                                       const float *__restrict__ frame_offsets,
                                       float const *const *__restrict__ state_pointers,
                                       float *__restrict__ frames,
                                       float **__restrict__ inner_state_pointers, int num_items,
                                       const int *__restrict__ factor_ids, int num_factors);
```

One thread per item (item = blockIdx.x · blockDim.x + threadIdx.x), any block size. For each
frame slot s writes the view of F_s = X_L X_off (link -1: the world; NaN for a link outside
[-1, J)) and the inner state pointers.

| Parameter | | Meaning |
|---|---|---|
| `view`, `map` | in | Kinematic tree; slot map |
| `topology_links` | in | `num_frame_slots` ints per factor: the link of each frame slot, -1 for the world |
| `frame_offsets` | in | 7 floats per factor and slot at (f · num_frame_slots + s) · 7: position, quaternion x, y, z, w; null for identity |
| `state_pointers` | in | `map.num_outer` per item: instance, then passed-through states |
| `frames` | out | n · num_frame_slots · 16 floats: slot s of item t at (t · num_frame_slots + s) · 16; keep until step 3 |
| `inner_state_pointers` | out | `map.num_inner` per item: frame slots into `frames`, others to the passed-through states |

```cpp
template <int kUnused = 0>
__global__ void CarryLinkFrameJacobianKernel(ArticulationView view, LinkFrameSlotMap map,
                                             int num_inner_residuals,
                                             const int *__restrict__ topology_links,
                                             float const *const *__restrict__ state_pointers,
                                             const float *__restrict__ frames,
                                             const float *__restrict__ inner_jacobians,
                                             float *__restrict__ jacobians, int num_items,
                                             const int *__restrict__ factor_ids, int num_factors);
```

One thread per item and output column (thread = item · `map.outer_cols` + column), any block
size, ⌈n · outer_cols / blockDim.x⌉ blocks. Column c < T sums, over frame slots whose link DOF c
moves, the inner slot's columns times the view's motion per unit of DOF c (u = ω × p + v:
kPosition u, kOrientation Rᵀ ω, kPose [Rᵀ ω, Rᵀ u]); later columns copy the passed-through
slot's inner columns. An item with a link outside the topology gets zero columns.

| Parameter | | Meaning |
|---|---|---|
| `view`, `map` | in | Kinematic tree; slot map |
| `num_inner_residuals` | in | m: rows of the inner factor (and of the wrapper) |
| `topology_links` | in | As in the gather step |
| `state_pointers` | in | `map.num_outer` per item |
| `frames` | in | The views the gather step wrote |
| `inner_jacobians` | in | n · m · `map.inner_cols` floats, row-major per item |
| `jacobians` | out | n · m · `map.outer_cols` floats, row-major per item |

## Bounds and half-spaces (`bound.cuh`)

Inequality-constraint rows (≤ 0) on vector states (`dim` floats).

```cpp
__device__ void BoundComponent(const FactorItems &items, const float *lower, const float *upper,
                               int dim, size_t flat_index);
__device__ void HalfspaceItem(const FactorItems &items, const float *normals, const float *offsets,
                              int dim, size_t item);
```

| Function | Threading | Residual | Size per item |
|---|---|---|---|
| `BoundComponent` | one thread per (item, component): `flat_index` = item · dim + i | row i: x_i - upper_i; row dim + i: lower_i - x_i | 2 dim x dim, rows ±e_iᵀ |
| `HalfspaceItem` | one thread per item | aᵀ x - b | 1 x dim, J = aᵀ |

| Parameter | | Meaning |
|---|---|---|
| `items` | in | The batch (one vector state per item); `items.residuals` must not be nullptr, a nullptr `items.jacobians` skips the Jacobian |
| `lower`, `upper` | in | `dim` floats per factor: the box bounds |
| `normals` | in | `dim` floats per factor: the normal a |
| `offsets` | in | 1 float per factor: the offset b |
| `dim` | in | Vector size (>= 1) |
| `flat_index` | in | item · dim + i, in [0, n · dim) |
| `item` | in | Item index in [0, n) |
