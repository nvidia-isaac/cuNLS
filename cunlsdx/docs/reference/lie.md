# `lie`: Lie groups

**Namespace** `cunlsdx::lie` · **Headers** `cunlsdx/lie/so3.cuh`, `se2.cuh`, `se3.cuh`, `sim.cuh`,
`sl4.cuh`, `quaternion.cuh` (all: `cunlsdx/lie/lie.cuh`)

Exp, Log, inverses, adjoints and Jacobians of SO(3), SE(2), SE(3), Sim(2), Sim(3) and SL(4), as
float32 device functions that one thread (or one
warp lane) calls on one element. Most users reach this module through `factor::` (residuals and
Jacobians) and `manifold::` (the plus operation). Call it directly to write a custom factor on a
Lie group or a new manifold update.

## Conventions

- **Storage** (all row-major, float32):
  - SO(3): R, 3x3 (9 floats).
  - SE(2): T = [R t; 0 0 1], 3x3 (9 floats).
  - SE(3): T = [R t; 0 0 0 1], 4x4 (16 floats). Several functions read or write only rows 0..2
    (12 floats, pitch 4): `SE3Compose`.
  - Sim(2): T = [R t; 0 0 1/s], 3x3; the inverse scale 1/s sits at `T[8]`.
  - Sim(3): T = [R t; 0 0 0 1/s], 4x4; 1/s sits at `T[15]`.
  - SL(4): 4x4 with det = 1 (16 floats).
  - Quaternions: (x, y, z, w), w the scalar part.
- **Tangent ordering**:
  - SO(3): φ ∈ R³ (axis times angle).
  - SE(2): [v_x, v_y, θ].
  - SE(3): [φ, ρ] (rotation first), with t = J_l(φ) ρ.
  - Sim(2): [u_x, u_y, θ, λ], λ = log s.
  - Sim(3): [w, u, λ] (rotation, translation, log scale).
  - SL(4): ξ ∈ R¹⁵ in an orthonormal basis of sl(4): ξ[0..5] antisymmetric (E_ij − E_ji)/√2,
    ξ[6..11] symmetric (E_ij + E_ji)/√2, both over the pairs (0,1), (0,2), (0,3), (1,2), (1,3),
    (2,3); ξ[12..14] traceless diagonals diag(1,−1,0,0)/√2, diag(1,1,−2,0)/√6, diag(1,1,1,−3)/√12.
- **Names**: `T` is a group element (transform), `xi` a tangent ξ, `phi` a rotation vector φ;
  `jacobian` / `jacobian_inverse` are the outputs of the Jacobian functions.
- **Perturbation**: right, X ⊕ δ = X Exp(δ). Jacobians follow from J_r(ξ) = J_l(−ξ) and
  J_r⁻¹(ξ) = J_l⁻¹(−ξ): each group provides one side, negate the argument for the other.
- **`pitch`**: the distance in floats between consecutive rows of a matrix argument, so a block can
  be read from or written into a larger matrix (for example a 6x6 block of a Jacobian). Pass 3 for
  a contiguous 3x3, 4 for a contiguous 4x4, 6 for a contiguous 6x6. Functions without a `pitch`
  use contiguous storage.
- **Aliasing**: outputs must not overlap inputs unless stated. Outputs that may alias their input:
  `SE2Log`, `Sim2Log`, `Sim3Log`, `SL4Log` (`xi` may alias `T`), `QuaternionToRotation`.
- **Execution**: every function is `__device__`, works on one element in registers, uses no shared
  memory and no synchronization, and compiles with NVRTC.
- **float32 at small angles**: every coefficient with a cancelling closed form (sin θ/θ,
  (1 − cos θ)/θ², (θ/2) cot(θ/2), the SE(3) Q coefficients, the Sim(2/3) V coefficients) switches
  to a Taylor series below a threshold, so Exp, Log and Jacobians stay accurate down to 0. `SO3Log`
  is accurate at every angle, half-turns included.

## At a glance

The public functions, per group. Everything else in the headers (matrix helpers, small-angle
coefficients, the dynamics step defects) is in `lie::detail`: building blocks, not API.

**SO(3)** (`so3.cuh`)

| Function | What it computes |
|---|---|
| [`SO3Exp`](#so3exp) | R = Exp(φ) |
| [`SO3Log`](#so3log) | φ = Log(R) |
| [`SO3LeftJacobian`](#so3leftjacobian) | J_l(φ) |
| [`SO3LeftJacobianInverse`](#so3leftjacobianinverse) | J_l⁻¹(φ) |

**SE(2)** (`se2.cuh`)

| Function | What it computes |
|---|---|
| [`SE2Exp`](#se2exp) | T = Exp(ξ) |
| [`SE2Log`](#se2log) | ξ = Log(T) |
| [`SE2Inverse`](#se2inverse) | T⁻¹ |
| [`SE2RightJacobian`](#se2rightjacobian) | J_r(ξ) |
| [`SE2RightJacobianInverse`](#se2rightjacobianinverse) | J_r⁻¹(ξ) |

**SE(3)** (`se3.cuh`)

| Function | What it computes |
|---|---|
| [`SE3Exp`](#se3exp) | T = Exp(ξ) |
| [`SE3Log`](#se3log) | ξ = Log(T) |
| [`SE3Inverse`](#se3inverse) | T⁻¹ |
| [`SE3Compose`](#se3compose) | left · right (rows 0..2) |
| [`SE3LeftJacobian`](#se3leftjacobian) | J_l(ξ), 6x6 |
| [`SE3LeftJacobianInverse`](#se3leftjacobianinverse) | J_l⁻¹(ξ), 6x6 |

**Sim(2) and Sim(3)** (`sim.cuh`)

| Function | What it computes |
|---|---|
| [`Sim2Inverse`](#sim2inverse) | T⁻¹ of Sim(2) |
| [`Sim3Inverse`](#sim3inverse) | T⁻¹ of Sim(3) |
| [`Sim2Log`](#sim2log) | ξ = Log(T) of Sim(2) |
| [`Sim3Log`](#sim3log) | ξ = Log(T) of Sim(3) |
| [`Sim3Adjoint`](#sim3adjoint) | Ad(T), 7x7 |
| [`Sim2RightJacobianInverse`](#sim2rightjacobianinverse) | J_r⁻¹(ξ), 4x4 |
| [`Sim3RightJacobianInverse`](#sim3rightjacobianinverse) | J_r⁻¹(ξ), 7x7 |

**SL(4)** (`sl4.cuh`)

| Function | What it computes |
|---|---|
| [`SL4Exp`](#sl4exp) | T = Exp(ξ) |
| [`SL4Log`](#sl4log) | ξ = Log(T) |
| [`SL4Hat`](#sl4hat) | R¹⁵ → sl(4) |
| [`SL4Vee`](#sl4vee) | sl(4) → R¹⁵ |
| [`SL4Project`](#sl4project) | M / det(M)^¼ |

**Quaternions** (`quaternion.cuh`)

| Function | What it computes |
|---|---|
| [`QuaternionToRotation`](#quaterniontorotation) | R of q = (x, y, z, w) |

## SO(3)

### `SO3Exp`

```cpp
__device__ __forceinline__ void SO3Exp(const float *phi, float *rotation, const size_t pitch);
```

R = Exp(φ) = I + (sin θ/θ)[φ]ₓ + ((1 − cos θ)/θ²)[φ]ₓ², θ = |φ| (Rodrigues). Series below θ = 0.3;
first-order form I + [φ]ₓ below θ = 1e-5.

| Parameter | | Meaning |
|---|---|---|
| `phi` | in | 3 floats: rotation vector φ (axis times angle, radians) |
| `rotation` | out | 3x3 R, row-major, rows `pitch` apart; must not overlap `phi` |
| `pitch` | in | Row distance of `rotation` (3 for a 3x3, 4 for the rotation block of a 4x4) |

### `SO3Log`

```cpp
__device__ __forceinline__ void SO3Log(const float *rotation_matrix, const size_t rotation_pitch,
                                       float *phi);
```

φ = Log(R), |φ| ≤ π, accurate at every angle in float32: θ = atan2(|v|, (tr R − 1)/2) with
v = vee((R − Rᵀ)/2). Near a half-turn (cos θ < 0, sin θ < 1e-3) the axis comes from the symmetric
part (R + Rᵀ)/2 − cos θ I, its sign from v; if that part is zero (R is not a rotation), φ = 0.

| Parameter | | Meaning |
|---|---|---|
| `rotation_matrix` | in | 3x3 R, row-major, rows `rotation_pitch` apart |
| `rotation_pitch` | in | Row distance of R (3 for a 3x3, 4 for the rotation block of a 4x4) |
| `phi` | out | 3 floats: φ; must not overlap R (it is zeroed before R is fully read) |

### `SO3LeftJacobian`

```cpp
__device__ __forceinline__ void SO3LeftJacobian(const float *phi, float *jacobian,
                                                const size_t pitch);
```

J_l(φ) = I + ((1 − cos θ)/θ²)[φ]ₓ + ((θ − sin θ)/θ³)[φ]ₓ²; I + [φ]ₓ/2 below θ = 1e-5.
J_r(φ) = J_l(−φ).

| Parameter | | Meaning |
|---|---|---|
| `phi` | in | 3 floats: φ |
| `jacobian` | out | 3x3 J_l(φ), row-major, rows `pitch` apart; must not overlap `phi` |
| `pitch` | in | Row distance of `jacobian` (3 if contiguous, 6 for a block of a 6x6) |

### `SO3LeftJacobianInverse`

```cpp
__device__ __forceinline__ void SO3LeftJacobianInverse(const float *phi, float *jacobian_inverse,
                                                       const size_t pitch);
```

J_l⁻¹(φ) = h I − [φ]ₓ/2 + k φφᵀ, h = (θ/2) cot(θ/2), k = (1 − h)/θ²; I − [φ]ₓ/2 below θ = 1e-5.
J_r⁻¹(φ) = J_l⁻¹(−φ). Valid for θ < 2π.

| Parameter | | Meaning |
|---|---|---|
| `phi` | in | 3 floats: φ, \|φ\| < 2π |
| `jacobian_inverse` | out | 3x3 J_l⁻¹(φ), row-major, rows `pitch` apart; must not overlap `phi` |
| `pitch` | in | Row distance of `jacobian_inverse` (3 if contiguous) |

## SE(2)

### `SE2Exp`

```cpp
__device__ __forceinline__ void SE2Exp(const float *xi, float *T);
```

T = Exp(ξ) for ξ = [v_x, v_y, θ]: R(θ), t = V(θ) v with V = [[sin θ/θ, −(1 − cos θ)/θ],
[(1 − cos θ)/θ, sin θ/θ]]. Series below |θ| = 1e-2.

| Parameter | | Meaning |
|---|---|---|
| `xi` | in | 3 floats: ξ = [v_x, v_y, θ] |
| `T` | out | 9 floats: Exp(ξ), contiguous 3x3 (row 2 = [0 0 1]); must not overlap `xi` |

### `SE2Log`

```cpp
__device__ __forceinline__ void SE2Log(const float *T, float *xi);
```

ξ = Log(T) = [v_x, v_y, θ]: θ = atan2(sin, cos) ∈ (−π, π], v = V⁻¹ t with
V⁻¹ = [[h, θ/2], [−θ/2, h]], h = (θ/2) cot(θ/2).

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 9 floats: contiguous 3x3 (reads T[0], T[2], T[3], T[5]) |
| `xi` | out | 3 floats: ξ = [v_x, v_y, θ]; may alias `T` |

### `SE2Inverse`

```cpp
__device__ __forceinline__ void SE2Inverse(const float *T, float *inverse);
```

T⁻¹ = [Rᵀ, −Rᵀ t; 0 0 1] in 3x3 storage.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 9 floats: contiguous 3x3 |
| `inverse` | out | 9 floats: T⁻¹, contiguous 3x3; must not overlap `T` |

### `SE2RightJacobian`

```cpp
__device__ __forceinline__ void SE2RightJacobian(float v_x, float v_y, float theta,
                                                 float *jacobian);
```

J_r(ξ) for ξ = [v_x, v_y, θ], computed as the inverse of `SE2RightJacobianInverse`. The tangent is
passed as scalars (unlike `SE2Exp` / `SE2Log`) so a negated tangent needs no copy:
J_l(ξ) = J_r(−ξ). Valid for |θ| < 2π.

| Parameter | | Meaning |
|---|---|---|
| `v_x`, `v_y` | in | Translation components of ξ |
| `theta` | in | Rotation component θ of ξ, radians |
| `jacobian` | out | 9 floats: J_r(ξ), contiguous 3x3, columns [v_x, v_y, θ] |

### `SE2RightJacobianInverse`

```cpp
__device__ __forceinline__ void SE2RightJacobianInverse(float v_x, float v_y, float theta,
                                                        float *jacobian_inverse);
```

J_r⁻¹(ξ) = [[c, −θ/2, v_x r + v_y/2], [θ/2, c, v_y r − v_x/2], [0, 0, 1]], c = (θ/2) cot(θ/2),
r = (1 − c)/θ (series near 0). J_l⁻¹(ξ) = J_r⁻¹(−ξ). Valid for |θ| < 2π.

| Parameter | | Meaning |
|---|---|---|
| `v_x`, `v_y` | in | Translation components of ξ |
| `theta` | in | Rotation component θ of ξ, radians |
| `jacobian_inverse` | out | 9 floats: J_r⁻¹(ξ), contiguous 3x3, columns [v_x, v_y, θ] |

## SE(3)

### `SE3Exp`

```cpp
__device__ __forceinline__ void SE3Exp(const float *xi, float *T, const size_t pitch);
```

T = Exp(ξ) for ξ = [φ, ρ]: R = Exp(φ), t = J_l(φ) ρ. Writes all four rows (row 3 = [0 0 0 1]).

| Parameter | | Meaning |
|---|---|---|
| `xi` | in | 6 floats: ξ = [φ, ρ] |
| `T` | out | 4x4 Exp(ξ), row-major, rows `pitch` apart; must not overlap `xi` |
| `pitch` | in | Row distance of `T` (4 if contiguous) |

### `SE3Log`

```cpp
__device__ __forceinline__ void SE3Log(const float *T, const size_t pitch, float *xi);
```

ξ = Log(T) = [φ, ρ]: φ = Log(R) (`SO3Log`), ρ = J_l⁻¹(φ) t. Reads rows 0..2 of T.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | Rows 0..2 of the transform, rows `pitch` apart (12 floats used) |
| `pitch` | in | Row distance of `T` (4 if contiguous) |
| `xi` | out | 6 floats: ξ = [φ, ρ]; must not overlap `T` |

### `SE3Inverse`

```cpp
__device__ __forceinline__ void SE3Inverse(const float *T, size_t pitch, float *inverse);
```

T⁻¹ = [Rᵀ, −Rᵀ t; 0 1]. Reads rows 0..2 of T; writes a full contiguous 4x4.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | Rows 0..2 of the transform, rows `pitch` apart |
| `pitch` | in | Row distance of `T` (4 if contiguous) |
| `inverse` | out | 16 floats: T⁻¹, contiguous 4x4; must not overlap `T` |

### `SE3Compose`

```cpp
__device__ __forceinline__ void SE3Compose(const float *left, const float *right, float *composed);
```

left · right for poses stored as rows 0..2 of row-major 4x4 matrices (pitch 4). Row 3 is the
implied [0 0 0 1], neither read nor written, so 12-float buffers suffice.

| Parameter | | Meaning |
|---|---|---|
| `left` | in | 12 floats: rows 0..2 of the left pose |
| `right` | in | 12 floats: rows 0..2 of the right pose |
| `composed` | out | 12 floats: rows 0..2 of left · right; must not overlap `left` or `right` |

### `SE3LeftJacobian`

```cpp
__device__ __forceinline__ void SE3LeftJacobian(const float *xi, float *jacobian,
                                                const size_t pitch);
```

J_l(ξ) = [[J_l(φ), 0], [Q(ξ), J_l(φ)]]. J_r(ξ) = J_l(−ξ).

| Parameter | | Meaning |
|---|---|---|
| `xi` | in | 6 floats: ξ = [φ, ρ] |
| `jacobian` | out | 6x6 J_l(ξ), row-major, rows `pitch` apart, ordered [φ, ρ]; must not overlap `xi` |
| `pitch` | in | Row distance of `jacobian` (6 if contiguous) |

### `SE3LeftJacobianInverse`

```cpp
__device__ __forceinline__ void SE3LeftJacobianInverse(const float *xi, float *jacobian_inverse,
                                                       const size_t pitch);
```

J_l⁻¹(ξ) = [[J_l⁻¹, 0], [−J_l⁻¹ Q J_l⁻¹, J_l⁻¹]], J_l⁻¹ = J_l⁻¹(φ). J_r⁻¹(ξ) = J_l⁻¹(−ξ). Valid for
|φ| < 2π.

| Parameter | | Meaning |
|---|---|---|
| `xi` | in | 6 floats: ξ = [φ, ρ] |
| `jacobian_inverse` | out | 6x6 J_l⁻¹(ξ), row-major, rows `pitch` apart; must not overlap `xi` |
| `pitch` | in | Row distance of `jacobian_inverse` (6 if contiguous) |

## Sim(2) and Sim(3)

The module has no `Sim2Exp` / `Sim3Exp`: Exp(ξ) is `manifold::Sim2Plus` / `Sim3Plus` of the
identity element and ξ (x ⊞ ξ = x Exp(ξ)).

### `Sim2Inverse`

```cpp
__device__ __forceinline__ void Sim2Inverse(const float *T, float *inverse);
```

T⁻¹ = [Rᵀ, −s Rᵀ t; 0 0 s] for T = [R t; 0 0 1/s]; s = 1/T[8] via `__frcp_rn` (bitwise 1.0f / T[8]).

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 9 floats: contiguous 3x3, T[8] = 1/s > 0 |
| `inverse` | out | 9 floats: T⁻¹, contiguous 3x3; must not overlap `T` |

### `Sim3Inverse`

```cpp
__device__ __forceinline__ void Sim3Inverse(const float *T, float *inverse);
```

T⁻¹ = [Rᵀ, −s Rᵀ t; 0 s] for T = [R t; 0 1/s]; s = 1/T[15] via `__frcp_rn`.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 16 floats: contiguous 4x4, T[15] = 1/s > 0 |
| `inverse` | out | 16 floats: T⁻¹, contiguous 4x4; must not overlap `T` |

### `Sim2Log`

```cpp
__device__ inline void Sim2Log(const float *T, float *xi);
```

ξ = [u_x, u_y, θ, λ]: θ = atan2, λ = log s = log(1/T[8]), u = V(θ, λ)⁻¹ t with V from
the V coefficients; u = t if det V = X² + Y² ≤ 1e-10.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 9 floats: contiguous 3x3, T[8] = 1/s > 0 |
| `xi` | out | 4 floats: ξ = [u_x, u_y, θ, λ]; may alias `T` |

### `Sim3Log`

```cpp
__device__ inline void Sim3Log(const float *T, float *xi);
```

ξ = [w, u, λ]: w = Log(R) (`SO3Log`, half-turns included), λ = log s = log(1/T[15]), u = V⁻¹ t with
V = P I + Q [w]ₓ + R_V [w]ₓ² (built as (P − R_V θ²) I + Q [w]ₓ + R_V w wᵀ, the
same matrix). u = t if V is singular.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 16 floats: contiguous 4x4, T[15] = 1/s > 0 |
| `xi` | out | 7 floats: ξ = [w, u, λ]; may alias `T` |

### `Sim3Adjoint`

```cpp
__device__ __forceinline__ void Sim3Adjoint(const float *T, float *adjoint);
```

Ad(T) = [[R, 0, 0], [s [t]ₓ R, s R, −s t], [0, 0, 1]] in the [w, u, λ] ordering
(T Exp(δ) = Exp(Ad(T) δ) T); s = 1/T[15] via `__frcp_rn`.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 16 floats: contiguous 4x4 [R t; 0 1/s] |
| `adjoint` | out | 49 floats: Ad(T), contiguous 7x7; must not overlap `T` |

### `Sim2RightJacobianInverse`

```cpp
__device__ __forceinline__ void Sim2RightJacobianInverse(float u_x, float u_y, float theta,
                                                         float lambda, float *jacobian_inverse);
```

J_r⁻¹(ξ) for ξ = [u_x, u_y, θ, λ]: [[f(M), g(M) N], [0, I]] with M = [[λ, −θ], [θ, λ]],
N = [[u_y, −u_x], [−u_x, −u_y]], f(z) = z/(1 − e^{−z}), g(z) = (f(z) − 1)/z, z = λ + iθ. Exact
closed form, Bernoulli series for |z|² < 0.25. J_l⁻¹(ξ) = J_r⁻¹(−ξ).

| Parameter | | Meaning |
|---|---|---|
| `u_x`, `u_y` | in | Translation components of ξ |
| `theta` | in | Rotation component θ, radians |
| `lambda` | in | Log-scale component λ |
| `jacobian_inverse` | out | 16 floats: J_r⁻¹(ξ), contiguous 4x4, ordered [u_x, u_y, θ, λ] |

### `Sim3RightJacobianInverse`

```cpp
__device__ __forceinline__ void Sim3RightJacobianInverse(const float *xi, float *jacobian_inverse);
```

J_r⁻¹(ξ) for ξ = [w, u, λ] by the Bernoulli series I + Σ_{n=1..6} (B_n⁺/n!) ad(ξ)ⁿ, evaluated in
blocks; the rotation block is the closed-form SO(3) J_r⁻¹ (not truncated). **Truncated after n = 6**:
the error grows like |ξ|⁸, accurate for the small residuals of a converging solve, not for large
tangents. First order I + ad(ξ)/2 when θ² + λ² < 1e-6. J_l⁻¹(ξ) = J_r⁻¹(−ξ).

| Parameter | | Meaning |
|---|---|---|
| `xi` | in | 7 floats: ξ = [w, u, λ] |
| `jacobian_inverse` | out | 49 floats: J_r⁻¹(ξ), contiguous 7x7, ordered [w, u, λ]; must not overlap `xi` |

## SL(4)

### `SL4Exp`

```cpp
__device__ inline void SL4Exp(const float *xi, float *T);
```

T = `SL4Project`(exp(`SL4Hat`(ξ))), exp the matrix exponential: the projection removes the float32 drift of det T.

| Parameter | | Meaning |
|---|---|---|
| `xi` | in | 15 floats: ξ in the sl(4) basis |
| `T` | out | 16 floats: Exp(ξ), contiguous 4x4, det 1; must not overlap `xi` |

### `SL4Log`

```cpp
__device__ inline bool SL4Log(const float *T, float *xi);
```

ξ = `SL4Vee`(log(T)), log the principal matrix logarithm: T must have no eigenvalues on the negative real
axis. When the logarithm fails, ξ is NaN, so a residual built from it makes the cost non-finite and
step control rejects the step.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 16 floats: contiguous 4x4 |
| `xi` | out | 15 floats: ξ in the sl(4) basis, NaN on failure; may alias `T` |

**Returns** true on success, false when the logarithm failed.

### `SL4Hat`

```cpp
__device__ inline void SL4Hat(const float *xi, float *algebra);
```

ξ ∈ R¹⁵ → traceless 4x4 A in the basis of [Conventions](#conventions): for pair k = (i, j), i < j,
A[i,j] = (ξ_k + ξ_{k+6})/√2, A[j,i] = (ξ_{k+6} − ξ_k)/√2, plus the three diagonal basis matrices.

| Parameter | | Meaning |
|---|---|---|
| `xi` | in | 15 floats: ξ |
| `algebra` | out | 16 floats: A, contiguous 4x4, trace 0; must not overlap `xi` |

### `SL4Vee`

```cpp
__device__ inline void SL4Vee(const float *algebra, float *xi);
```

The inverse of `SL4Hat`. On a matrix with nonzero trace it returns the coordinates of its
orthogonal projection onto sl(4) (the trace part is dropped).

| Parameter | | Meaning |
|---|---|---|
| `algebra` | in | 16 floats: A, contiguous 4x4 |
| `xi` | out | 15 floats: ξ; must not overlap `algebra` |

### `SL4Project`

```cpp
__device__ inline void SL4Project(float *matrix);
```

In place M ← M / det(M)^¼, so det M = 1. **A no-op** (M stays outside SL(4)) when det M ≤ 0 or is not
finite.

| Parameter | | Meaning |
|---|---|---|
| `matrix` | in, out | 16 floats: M, contiguous 4x4 |

## Quaternions

### `QuaternionToRotation`

```cpp
template <bool kNormalize>
__device__ __forceinline__ void QuaternionToRotation(const float *quaternion, float *rotation);
```

The rotation matrix of a Hamilton quaternion (x, y, z, w), w the scalar part.

| Parameter | | Meaning |
|---|---|---|
| `kNormalize` | template | true: normalize first (any nonzero quaternion; zero gives non-finite output); false: must have unit length |
| `quaternion` | in | 4 floats: (x, y, z, w) |
| `rotation` | out | 9 floats: R, contiguous 3x3; may overlap `quaternion` |
