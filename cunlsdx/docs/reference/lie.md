# `lie`: Lie groups

**Namespace** `cunlsdx::lie` · **Headers** `cunlsdx/lie/so3.cuh`, `se2.cuh`, `se3.cuh`, `sim.cuh`,
`sl4.cuh`, `quaternion.cuh`, `step_defect.cuh` (all: `cunlsdx/lie/lie.cuh`)

Exp, Log, inverses, adjoints and Jacobians of SO(3), SE(2), SE(3), Sim(2), Sim(3) and SL(4), and
the Euler step defects of rigid-body motion, as float32 device functions that one thread (or one
warp lane) calls on one element. Most users reach this module through `factor::` (residuals and
Jacobians) and `manifold::` (the plus operation). Call it directly to write a custom factor on a
Lie group, a new manifold update, or a dynamics residual.

## Conventions

- **Storage** (all row-major, float32):
  - SO(3): R, 3x3 (9 floats).
  - SE(2): T = [R t; 0 0 1], 3x3 (9 floats). `SE2Element` holds only (cos θ, sin θ, x, y).
  - SE(3): T = [R t; 0 0 0 1], 4x4 (16 floats). Several functions read or write only rows 0..2
    (12 floats, pitch 4): `SE3Compose`, `SE3LoadRows`, the step defects.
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
  `SE2Log`, `Sim2Log`, `Sim3Log`, `SL4Log` (`xi` may alias `T`), `QuaternionToRotation`,
  `Mat3ScaleAdd`. `Mat3Vec`, `Mat3Inverse` and `Mat4Mul` take `__restrict__` pointers.
- **Execution**: every function is `__device__`, works on one element in registers, uses no shared
  memory and no synchronization, and compiles with NVRTC. Functions that take a runtime row index
  (`SE3AdjointRowFromTransform`, `SO3LeftJacobianInverseRow`, `SL4AdjointColumn`) avoid
  dynamically indexed local arrays.
- **float32 at small angles**: every coefficient with a cancelling closed form (sin θ/θ,
  (1 − cos θ)/θ², (θ/2) cot(θ/2), the SE(3) Q coefficients, the Sim(2/3) V coefficients) switches
  to a Taylor series below a threshold, so Exp, Log and Jacobians stay accurate down to 0. `SO3Log`
  is accurate at every angle, half-turns included.

## At a glance

Implementation helpers are listed separately under [Internal helpers](#internal-helpers).

**SO(3)** (`so3.cuh`)

| Function | What it computes |
|---|---|
| [`SkewMatrix`](#skewmatrix) | [v]ₓ |
| [`SO3Exp`](#so3exp) | R = Exp(φ) |
| [`SO3Log`](#so3log) | φ = Log(R) |
| [`SO3LeftJacobian`](#so3leftjacobian) | J_l(φ) |
| [`SO3LeftJacobianInverse`](#so3leftjacobianinverse) | J_l⁻¹(φ) |
| [`SO3LeftJacobianInverseCoefficients`](#so3leftjacobianinversecoefficients) | h, k of J_l⁻¹(φ) = h I − [φ]ₓ/2 + k φφᵀ |
| [`SO3LeftJacobianInverseRow`](#so3leftjacobianinverserow) | One row of J_l⁻¹(φ) |

**SE(2)** (`se2.cuh`)

| Function | What it computes |
|---|---|
| [`SE2Exp`](#se2exp) | T = Exp(ξ) |
| [`SE2Log`](#se2log) | ξ = Log(T) |
| [`SE2Inverse`](#se2inverse) (3x3 overload) | T⁻¹ |
| [`SE2RightJacobian`](#se2rightjacobian) | J_r(ξ) |
| [`SE2RightJacobianInverse`](#se2rightjacobianinverse) | J_r⁻¹(ξ) |
| [`SE2Element`](#se2element) | Compact (cos θ, sin θ, x, y) element |
| [`SE2Load`](#se2load) | `SE2Element` from 3x3 storage |
| [`SE2Compose`](#se2compose) | left · right |
| [`SE2Inverse`](#se2inverse-se2element-overload) (`SE2Element` overload) | element⁻¹ |

**SE(3)** (`se3.cuh`)

| Function | What it computes |
|---|---|
| [`SE3Exp`](#se3exp) | T = Exp(ξ) |
| [`SE3Log`](#se3log) | ξ = Log(T) |
| [`SE3Inverse`](#se3inverse) | T⁻¹ |
| [`SE3Compose`](#se3compose) | left · right (rows 0..2) |
| [`SE3LoadRows`](#se3loadrows) | Rows 0..2 of T through the read-only cache |
| [`SE3AdjointRow`](#se3adjointrow) | One row of Ad(T) from R, t |
| [`SE3AdjointRowFromTransform`](#se3adjointrowfromtransform) | One row of Ad(T) from T |
| [`SE3LeftJacobian`](#se3leftjacobian) | J_l(ξ), 6x6 |
| [`SE3LeftJacobianInverse`](#se3leftjacobianinverse) | J_l⁻¹(ξ), 6x6 |
| [`SE3LeftJacobianQ`](#se3leftjacobianq) | The Q(ξ) block of J_l(ξ) |

**Sim(2) and Sim(3)** (`sim.cuh`)

| Function | What it computes |
|---|---|
| [`Sim2Inverse`](#sim2inverse) | T⁻¹ of Sim(2) |
| [`Sim3Inverse`](#sim3inverse) | T⁻¹ of Sim(3) |
| [`Sim2Log`](#sim2log) | ξ = Log(T) of Sim(2) |
| [`Sim3Log`](#sim3log) | ξ = Log(T) of Sim(3) |
| [`Sim2VCoefficients`](#sim2vcoefficients) | X, Y of V in the Sim(2) Exp |
| [`Sim3VCoefficients`](#sim3vcoefficients) | A1, A2, P, Q, R_V of the Sim(3) Exp |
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
| [`SL4AdjointColumn`](#sl4adjointcolumn) | One column of Ad(T) |
| [`SL4BasisColumnSupport`](#sl4basiscolumnsupport) | Nonzeros of one sl(4) basis matrix |
| [`kInvSqrt2`, `kInvSqrt6`, `kInvSqrt12`](#kinvsqrt2-kinvsqrt6-kinvsqrt12) | sl(4) basis scales |

**Quaternions** (`quaternion.cuh`)

| Function | What it computes |
|---|---|
| [`QuaternionToRotation`](#quaterniontorotation) | R of q = (x, y, z, w) |

**Rigid-body step defects** (`step_defect.cuh`)

| Function | What it computes |
|---|---|
| [`SE2StepDefect`](#se2stepdefect) | r = Log((X Exp(step))⁻¹ Y) on SE(2) |
| [`SE2StepDefectJacobian`](#se2stepdefectjacobian) | Matrices of its Jacobians |
| [`SE2StepDefectJacobianInit`](#se2stepdefectjacobianinit) | Fills them |
| [`SE2StepDefectRow`](#se2stepdefectrow) | Row i of ∂r/∂X, ∂r/∂step, ∂r/∂Y |
| [`SE3StepDefect`](#se3stepdefect) | r = Log((X Exp(step))⁻¹ Y) on SE(3) |
| [`SE3StepDefectJacobian`](#se3stepdefectjacobian) | Matrices of its Jacobians |
| [`SE3StepDefectJacobianInit`](#se3stepdefectjacobianinit) | Fills them |
| [`SE3StepDefectRow`](#se3stepdefectrow) | Row i of J_l⁻¹ Ad(E⁻¹) and J_l⁻¹ J_r(step) |
| [`RigidBodyPoseRow`](#rigidbodyposerow) | Pose row of the quadrotor / quadruped Euler defect |

**Small matrix helpers** (`so3.cuh`, `sl4.cuh`)

| Function | What it computes |
|---|---|
| [`Mat3Mul`](#mat3mul) | left · right |
| [`Mat3MulAdd`](#mat3muladd) | accumulator += scale · left · right |
| [`Mat3ScaleAdd`](#mat3scaleadd) | accumulator += scale · addend |
| [`Mat3Vec`](#mat3vec) | M v |
| [`Mat3Inverse`](#mat3inverse) | M⁻¹ |
| [`Mat4Mul`](#mat4mul) | left · right |
| [`Mat4Copy`](#mat4copy) | destination = source |
| [`Mat4Determinant`](#mat4determinant) | det M |
| [`Mat4Inverse`](#mat4inverse) | M⁻¹ |
| [`Mat4Exp`](#mat4exp) | Matrix exponential |
| [`Mat4Log`](#mat4log) | Matrix logarithm |
| [`Mat4Sqrt`](#mat4sqrt) | Matrix square root (Denman–Beavers iteration) |

## SO(3)

### `SkewMatrix`

```cpp
__device__ __forceinline__ void SkewMatrix(const float *vector, float *skew, const size_t pitch);
```

Writes the skew-symmetric matrix [v]ₓ = [[0, −v_z, v_y], [v_z, 0, −v_x], [−v_y, v_x, 0]], so
[v]ₓ a = v × a.

| Parameter | | Meaning |
|---|---|---|
| `vector` | in | 3 floats: v |
| `skew` | out | 3x3, row-major, rows `pitch` apart; must not overlap `vector` |
| `pitch` | in | Row distance of `skew` in floats (3 if contiguous) |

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

### `SO3LeftJacobianInverseCoefficients`

```cpp
__device__ __forceinline__ void SO3LeftJacobianInverseCoefficients(const float *phi,
                                                                   float *identity_coefficient,
                                                                   float *outer_coefficient);
```

The scalars h, k of J_l⁻¹(φ) = h I − [φ]ₓ/2 + k φφᵀ (k = 1/12 at θ = 0). Compute them once per
thread, then build rows with `SO3LeftJacobianInverseRow`. Even in φ, so they serve J_r⁻¹ too.

| Parameter | | Meaning |
|---|---|---|
| `phi` | in | 3 floats: φ, \|φ\| < 2π |
| `identity_coefficient` | out | h = (θ/2) cot(θ/2), the coefficient of I |
| `outer_coefficient` | out | k = (1 − h)/θ², the coefficient of φφᵀ |

### `SO3LeftJacobianInverseRow`

```cpp
__device__ __forceinline__ void SO3LeftJacobianInverseRow(const float *phi,
                                                          float identity_coefficient,
                                                          float outer_coefficient, int row_index,
                                                          float *row);
```

One row of J_l⁻¹(φ) from its coefficients; same values as `SO3LeftJacobianInverse` above
θ = 1e-5. For kernels that need one row per thread: `row_index` may be a runtime value (selects,
no dynamically indexed array). Pass −φ for a row of J_r⁻¹(φ).

| Parameter | | Meaning |
|---|---|---|
| `phi` | in | 3 floats: φ |
| `identity_coefficient` | in | h from `SO3LeftJacobianInverseCoefficients` |
| `outer_coefficient` | in | k from `SO3LeftJacobianInverseCoefficients` |
| `row_index` | in | Row to compute, 0..2 |
| `row` | out | 3 floats: that row of J_l⁻¹(φ) |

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

T⁻¹ = [Rᵀ, −Rᵀ t; 0 0 1] in 3x3 storage. For the compact form see the
[`SE2Element` overload](#se2inverse-se2element-overload).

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

### `SE2Element`

```cpp
struct SE2Element {
  float c;
  float s;
  float x;
  float y;
};
```

An SE(2) element in registers: the four non-trivial entries of [[c, −s, x], [s, c, y], [0, 0, 1]].

| Field | Meaning |
|---|---|
| `c` | cos θ (storage `T[0]`) |
| `s` | sin θ (storage `T[3]`) |
| `x` | Translation x (storage `T[2]`) |
| `y` | Translation y (storage `T[5]`) |

### `SE2Load`

```cpp
__device__ __forceinline__ SE2Element SE2Load(const float *T);
```

Loads an `SE2Element` through the read-only cache, for transforms the kernel does not write.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 9 floats: contiguous 3x3 (reads T[0], T[2], T[3], T[5]) |

**Returns** (c, s, x, y) = (T[0], T[3], T[2], T[5]).

### `SE2Compose`

```cpp
__device__ __forceinline__ SE2Element SE2Compose(const SE2Element &left, const SE2Element &right);
```

| Parameter | | Meaning |
|---|---|---|
| `left` | in | Left factor |
| `right` | in | Right factor |

**Returns** left · right (the rotation is not re-normalized).

### `SE2Inverse` (`SE2Element` overload)

```cpp
__device__ __forceinline__ SE2Element SE2Inverse(const SE2Element &element);
```

The compact-form overload of [`SE2Inverse`](#se2inverse): (R, t)⁻¹ = (Rᵀ, −Rᵀ t).

| Parameter | | Meaning |
|---|---|---|
| `element` | in | Element to invert ((c, s) of unit length) |

**Returns** element⁻¹.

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

### `SE3LoadRows`

```cpp
__device__ __forceinline__ void SE3LoadRows(const float *T, float *rows);
```

Copies rows 0..2 (R and t) of an SE(3) transform through the read-only cache: the input format of
`SE3Compose` and the step defects.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | Contiguous 4x4 transform, read-only during the kernel (first 12 floats read) |
| `rows` | out | 12 floats: rows 0..2 of T, pitch 4 |

### `SE3AdjointRow`

```cpp
__device__ __forceinline__ void SE3AdjointRow(const float *rotation, const float *translation,
                                              int row, float *adjoint_row);
```

One row of Ad(T) = [[R, 0], [[t]ₓ R, R]] in the [φ, ρ] ordering (T Exp(δ) = Exp(Ad(T) δ) T).
Explicit FMA order, so the bits match `SE3AdjointRowFromTransform`; prefer that one for a runtime
`row` (this one builds a local 3x3 array).

| Parameter | | Meaning |
|---|---|---|
| `rotation` | in | 9 floats: R, contiguous 3x3 |
| `translation` | in | 3 floats: t |
| `row` | in | Row of Ad(T), 0..5 (0..2 φ rows, 3..5 ρ rows) |
| `adjoint_row` | out | 6 floats: that row, columns [φ, ρ] |

### `SE3AdjointRowFromTransform`

```cpp
__device__ __forceinline__ void SE3AdjointRowFromTransform(const float *T, size_t pitch, int row,
                                                           float *adjoint_row);
```

Same values and bits as `SE3AdjointRow`, reading R and t straight from T (global or shared memory
is fine) and building the skew row with selects: a runtime `row` spills nothing to local memory.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | Rows 0..2 of the transform, rows `pitch` apart |
| `pitch` | in | Row distance of `T` (4 if contiguous) |
| `row` | in | Row of Ad(T), 0..5 |
| `adjoint_row` | out | 6 floats: that row, columns [φ, ρ] |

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

### `SE3LeftJacobianQ`

```cpp
__device__ __forceinline__ void SE3LeftJacobianQ(const float *xi, const size_t pitch,
                                                 float *q_block);
```

The lower-left block of J_l(ξ): Q = ½V + A(WV + VW + WVW) + B(W²V + VW² − 3WVW) +
C(WVW² + W²VW), W = [φ]ₓ, V = [ρ]ₓ, with A, B, C from `SE3LeftJacobianQCoefficients`.

| Parameter | | Meaning |
|---|---|---|
| `xi` | in | 6 floats: ξ = [φ, ρ] |
| `pitch` | in | Row distance of `q_block` (3 if contiguous) |
| `q_block` | out | 3x3 Q(ξ), row-major, rows `pitch` apart; must not overlap `xi` |

## Sim(2) and Sim(3)

The module has no `Sim2Exp` / `Sim3Exp`: build Exp from `Sim2VCoefficients` / `Sim3VCoefficients`
(translation V u, scale s = e^λ, stored as 1/s), as `manifold::Sim2Plus` / `Sim3Plus` do.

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
`Sim2VCoefficients`; u = t if det V = X² + Y² ≤ 1e-10.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 9 floats: contiguous 3x3, T[8] = 1/s > 0 |
| `xi` | out | 4 floats: ξ = [u_x, u_y, θ, λ]; may alias `T` |

### `Sim3Log`

```cpp
__device__ inline void Sim3Log(const float *T, float *xi);
```

ξ = [w, u, λ]: w = Log(R) (`SO3Log`, half-turns included), λ = log s = log(1/T[15]), u = V⁻¹ t with
V = P I + Q [w]ₓ + R_V [w]ₓ² (`Sim3VCoefficients`; built as (P − R_V θ²) I + Q [w]ₓ + R_V w wᵀ, the
same matrix). u = t if V is singular (`Mat3Inverse` fails).

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 16 floats: contiguous 4x4, T[15] = 1/s > 0 |
| `xi` | out | 7 floats: ξ = [w, u, λ]; may alias `T` |

### `Sim2VCoefficients`

```cpp
__device__ __forceinline__ void Sim2VCoefficients(float theta, float lambda, float *v_diagonal,
                                                  float *v_off_diagonal);
```

The translation of Exp([u, θ, λ]) is V u with V = [[X, −Y], [Y, X]], X + iY = e^{−λ}(e^z − 1)/z at
z = λ + iθ. Float32-safe for all angles and scales (Taylor series for |z|² < 0.25).

| Parameter | | Meaning |
|---|---|---|
| `theta` | in | Rotation angle θ, radians |
| `lambda` | in | Log scale λ = log s |
| `v_diagonal` | out | X, the diagonal entry of V (1 at θ = λ = 0) |
| `v_off_diagonal` | out | Y, the lower off-diagonal entry of V (the upper one is −Y) |

### `Sim3VCoefficients`

```cpp
__device__ __forceinline__ void Sim3VCoefficients(float theta2, float lambda, float *rotation_skew,
                                                  float *rotation_skew_squared, float *v_identity,
                                                  float *v_skew, float *v_skew_squared);
```

The coefficients of Exp of Sim(3): R = I + A1 W + A2 W² and V = P I + Q W + R_V W², W = [w]ₓ,
V = ∫₀¹ exp(τW) e^{−(1−τ)λ} dτ. Q and R_V are the exact blend a·(θ → 0 limit) + (1 − a)·(λ → 0 limit),
a = λ²/(λ² + θ²); each cancelling ratio has a series branch (θ² < 0.0625, |λ| < 0.5), so it is
float32-safe for all angles and scales.

| Parameter | | Meaning |
|---|---|---|
| `theta2` | in | θ² = \|w\|², the squared angle (not the angle) |
| `lambda` | in | Log scale λ = log s |
| `rotation_skew` | out | A1 = sin θ/θ, coefficient of W in R |
| `rotation_skew_squared` | out | A2 = (1 − cos θ)/θ², coefficient of W² in R |
| `v_identity` | out | P = (1 − e^{−λ})/λ, coefficient of I in V |
| `v_skew` | out | Q, coefficient of W in V |
| `v_skew_squared` | out | R_V, coefficient of W² in V |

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

T = `SL4Project`(`Mat4Exp`(`SL4Hat`(ξ))): the projection removes the float32 drift of det T.

| Parameter | | Meaning |
|---|---|---|
| `xi` | in | 15 floats: ξ in the sl(4) basis |
| `T` | out | 16 floats: Exp(ξ), contiguous 4x4, det 1; must not overlap `xi` |

### `SL4Log`

```cpp
__device__ inline bool SL4Log(const float *T, float *xi);
```

ξ = `SL4Vee`(`Mat4Log`(T)), the principal logarithm: T must have no eigenvalues on the negative real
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

### `SL4AdjointColumn`

```cpp
__device__ inline void SL4AdjointColumn(const float *T, const float *T_inverse, int basis_index,
                                        float *column);
```

Column j of Ad(T): Vee(T E_j T⁻¹), E_j the j-th basis matrix (2 to 4 nonzeros, so at most four
outer products). When `basis_index` varies at run time, keep T and T⁻¹ in shared or global memory:
indexing registers with the basis indices would put them in local memory.

| Parameter | | Meaning |
|---|---|---|
| `T` | in | 16 floats: contiguous 4x4 |
| `T_inverse` | in | 16 floats: T⁻¹, contiguous 4x4 (e.g. from `Mat4Inverse`) |
| `basis_index` | in | j, the column, 0..14 |
| `column` | out | 15 floats: column j of Ad(T) |

### `SL4BasisColumnSupport`

```cpp
__device__ __forceinline__ int SL4BasisColumnSupport(int column, int *flat_indices, float *values);
```

The nonzeros of basis matrix E_j, i.e. column j of the 16x15 matrix that maps ξ to the flattened
(row-major) algebra element.

| Parameter | | Meaning |
|---|---|---|
| `column` | in | j, 0..14 (values above 13 are treated as 14) |
| `flat_indices` | out | Up to 4 ints: flat indices 4·row + col of the nonzeros |
| `values` | out | Up to 4 floats: the matching values |

**Returns** the number of pairs written: 2 (j ≤ 12), 3 (j = 13) or 4 (j = 14).

### `kInvSqrt2`, `kInvSqrt6`, `kInvSqrt12`

```cpp
constexpr float kInvSqrt2 = 0.7071067811865475244f;
constexpr float kInvSqrt6 = 0.4082482904638630164f;
constexpr float kInvSqrt12 = 0.2886751345948128823f;
```

1/√2, 1/√6, 1/√12: the scales of the sl(4) basis matrices (off-diagonal pairs and diag(1,−1,0,0);
diag(1,1,−2,0); diag(1,1,1,−3)).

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

## Rigid-body step defects

Euler step defect between consecutive poses X, Y with right perturbations:
r = Log((X Exp(step))⁻¹ Y), E = Exp(step), and
∂r/∂X = −J_l⁻¹(r) Ad(E⁻¹), ∂r/∂Y = J_r⁻¹(r), ∂r/∂step = −J_l⁻¹(r) J_r(step). A dynamics factor
chains ∂step/∂(its inputs), for example step = dt ξ. Workflow: `SE*StepDefect` for the residual,
then `SE*StepDefectJacobianInit` once, then `SE*StepDefectRow` per residual row.

### `SE2StepDefect`

```cpp
__device__ __forceinline__ void SE2StepDefect(const SE2Element &pose, const SE2Element &next_pose,
                                              const float *step, SE2Element *step_exp,
                                              float *defect);
```

r = Log((X Exp(step))⁻¹ Y), zero when Y = X Exp(step).

| Parameter | | Meaning |
|---|---|---|
| `pose` | in | X, the pose at the start of the step |
| `next_pose` | in | Y, the pose at the end of the step |
| `step` | in | 3 floats: SE(2) tangent [v_x, v_y, θ] in the body frame of X |
| `step_exp` | out | E = Exp(step), for `SE2StepDefectJacobianInit` |
| `defect` | out | 3 floats: r = [v_x, v_y, θ]; must not overlap `step` |

### `SE2StepDefectJacobian`

```cpp
struct SE2StepDefectJacobian {
  float Jl_inv[9];
  float Jr_inv[9];
  float Jr_step[9];
  float Ad[9];
};
```

The matrices the SE(2) step defect's Jacobians are built from (contiguous row-major 3x3 each).

| Field | Meaning |
|---|---|
| `Jl_inv` | J_l⁻¹(r) |
| `Jr_inv` | J_r⁻¹(r) = ∂r/∂Y |
| `Jr_step` | J_r(step) |
| `Ad` | Ad(E⁻¹) |

### `SE2StepDefectJacobianInit`

```cpp
__device__ __forceinline__ void SE2StepDefectJacobianInit(const float *defect, const float *step,
                                                          const SE2Element &step_exp,
                                                          SE2StepDefectJacobian *jacobian);
```

Fills the matrices from the outputs of `SE2StepDefect`.

| Parameter | | Meaning |
|---|---|---|
| `defect` | in | 3 floats: r from `SE2StepDefect` |
| `step` | in | 3 floats: the step passed to `SE2StepDefect` |
| `step_exp` | in | E = Exp(step) from `SE2StepDefect` |
| `jacobian` | out | The four matrices |

### `SE2StepDefectRow`

```cpp
__device__ __forceinline__ void SE2StepDefectRow(const SE2StepDefectJacobian &jacobian, int row,
                                                 float dt, float *d_pose, float *d_step,
                                                 float *d_next_pose);
```

Row i of the three Jacobians: −(J_l⁻¹ Ad(E⁻¹))_i, −dt (J_l⁻¹ J_r(step))_i and (J_r⁻¹)_i.

| Parameter | | Meaning |
|---|---|---|
| `jacobian` | in | Matrices from `SE2StepDefectJacobianInit` |
| `row` | in | Defect component i, 0..2 |
| `dt` | in | Scale of the step Jacobian (the time step when step = dt ξ; 1 for ∂r_i/∂step itself) |
| `d_pose` | out | 3 floats: ∂r_i/∂X |
| `d_step` | out | 3 floats: dt ∂r_i/∂step |
| `d_next_pose` | out | 3 floats: ∂r_i/∂Y |

### `SE3StepDefect`

```cpp
__device__ __forceinline__ void SE3StepDefect(const float *pose, const float *next_pose,
                                              const float *step, float *step_exp, float *defect);
```

r = Log((X Exp(step))⁻¹ Y) for poses stored as rows 0..2 (pitch 4, as from `SE3LoadRows`).

| Parameter | | Meaning |
|---|---|---|
| `pose` | in | 12 floats: rows 0..2 of X |
| `next_pose` | in | 12 floats: rows 0..2 of Y |
| `step` | in | 6 floats: SE(3) tangent [φ, ρ] in the body frame of X |
| `step_exp` | out | 16 floats: E = Exp(step), contiguous 4x4 |
| `defect` | out | 6 floats: r = [φ, ρ] |

### `SE3StepDefectJacobian`

```cpp
struct SE3StepDefectJacobian {
  float Jl_inv[36];
  float Jr_inv[36];
  float Jr_step[36];
  float E_inv[16];
};
```

The matrices the SE(3) step defect's Jacobians are built from (row-major; 124 floats in all).

| Field | Meaning |
|---|---|
| `Jl_inv` | J_l⁻¹(r), 6x6 |
| `Jr_inv` | J_r⁻¹(r) = ∂r/∂Y, 6x6 |
| `Jr_step` | J_r(step), 6x6 |
| `E_inv` | E⁻¹ = Exp(step)⁻¹, 4x4 (its adjoint rows are built on demand) |

### `SE3StepDefectJacobianInit`

```cpp
__device__ __forceinline__ void SE3StepDefectJacobianInit(const float *defect, const float *step,
                                                          const float *step_exp,
                                                          SE3StepDefectJacobian *jacobian);
```

Fills the matrices from the outputs of `SE3StepDefect`.

| Parameter | | Meaning |
|---|---|---|
| `defect` | in | 6 floats: r from `SE3StepDefect` |
| `step` | in | 6 floats: the step passed to `SE3StepDefect` |
| `step_exp` | in | 16 floats: E from `SE3StepDefect` |
| `jacobian` | out | The three 6x6 matrices and E⁻¹ |

### `SE3StepDefectRow`

```cpp
__device__ __forceinline__ void SE3StepDefectRow(const SE3StepDefectJacobian &jacobian, int row,
                                                 float *jl_inv_ad, float *jl_inv_jr_step);
```

Row i of J_l⁻¹ Ad(E⁻¹) and J_l⁻¹ J_r(step): ∂r_i/∂X = −`jl_inv_ad`, ∂r_i/∂step = −`jl_inv_jr_step`,
∂r_i/∂Y = row i of `jacobian.Jr_inv`. Entries the caller never reads are eliminated by the compiler.

| Parameter | | Meaning |
|---|---|---|
| `jacobian` | in | Matrices from `SE3StepDefectJacobianInit` |
| `row` | in | Defect component i, 0..5 |
| `jl_inv_ad` | out | 6 floats: (J_l⁻¹(r) Ad(E⁻¹))_i |
| `jl_inv_jr_step` | out | 6 floats: (J_l⁻¹(r) J_r(step))_i |

### `RigidBodyPoseRow`

```cpp
template <int kColumns, int kNextPoseColumn>
__device__ __forceinline__ void RigidBodyPoseRow(const SE3StepDefectJacobian &jacobian,
                                                 int row_index, float dt, const float *rotation,
                                                 const float *rho, float (&row)[kColumns]);
```

Pose row i of the rigid-body Euler defect r = Log((T Exp(dt ξ))⁻¹ T_next), ξ = [ω; ρ], ρ = Rᵀ v
(world velocity v, body rates ω), as used by the quadrotor and quadruped factors. Columns: 0..5
∂r/∂T, 6..8 ∂r/∂v, 9..11 ∂r/∂ω, `kNextPoseColumn`..+5 ∂r/∂T_next; all others zero.

| Parameter | | Meaning |
|---|---|---|
| `kColumns` | template | Columns of the factor's Jacobian row (≥ `kNextPoseColumn` + 6) |
| `kNextPoseColumn` | template | First column of ∂r/∂T_next (≥ 12) |
| `jacobian` | in | Matrices from `SE3StepDefectJacobianInit` for step = dt ξ |
| `row_index` | in | Defect component i, 0..5 |
| `dt` | in | Time step of the Euler step |
| `rotation` | in | R of T: rows 0..2 of T, pitch 4 (first 3 floats of each row read) |
| `rho` | in | 3 floats: ρ = Rᵀ v, the body-frame velocity of the step |
| `row` | out | `kColumns` floats: row i of the factor's Jacobian |

## Small matrix helpers

### `Mat3Mul`

```cpp
__device__ __forceinline__ void Mat3Mul(const float *left, const float *right, float *product);
```

| Parameter | | Meaning |
|---|---|---|
| `left` | in | 9 floats: contiguous 3x3 |
| `right` | in | 9 floats: contiguous 3x3 |
| `product` | out | 9 floats: left · right; must not overlap either input |

### `Mat3MulAdd`

```cpp
__device__ __forceinline__ void Mat3MulAdd(const float *left, const float *right, float scale,
                                           float *accumulator);
```

| Parameter | | Meaning |
|---|---|---|
| `left`, `right` | in | 9 floats each: contiguous 3x3 factors |
| `scale` | in | Weight of the product |
| `accumulator` | in, out | 9 floats: += scale · left · right; must not overlap `left` or `right` |

### `Mat3ScaleAdd`

```cpp
__device__ __forceinline__ void Mat3ScaleAdd(const float *addend, float scale, float *accumulator);
```

| Parameter | | Meaning |
|---|---|---|
| `addend` | in | 9 floats: matrix to add |
| `scale` | in | Its weight |
| `accumulator` | in, out | 9 floats: += scale · addend (elementwise, may alias `addend`) |

### `Mat3Vec`

```cpp
__device__ inline void Mat3Vec(const float *__restrict__ matrix, const float *__restrict__ vector,
                               float *__restrict__ product);
```

| Parameter | | Meaning |
|---|---|---|
| `matrix` | in | 9 floats: M, contiguous 3x3 |
| `vector` | in | 3 floats: v |
| `product` | out | 3 floats: M v (`__restrict__`: no overlap) |

### `Mat3Inverse`

```cpp
__device__ inline bool Mat3Inverse(const float *__restrict__ matrix, float *__restrict__ inverse);
```

M⁻¹ by cofactors. The threshold on |det M| is absolute (1e-12): scale M to order 1 if its entries
are tiny.

| Parameter | | Meaning |
|---|---|---|
| `matrix` | in | 9 floats: M, contiguous 3x3 |
| `inverse` | out | 9 floats: M⁻¹ (`__restrict__`: no overlap); untouched on failure |

**Returns** true if M⁻¹ was written, false if |det M| < 1e-12.

### `Mat4Mul`

```cpp
__device__ inline void Mat4Mul(const float *__restrict__ left, const float *__restrict__ right,
                               float *__restrict__ product);
```

| Parameter | | Meaning |
|---|---|---|
| `left`, `right` | in | 16 floats each: contiguous 4x4 factors |
| `product` | out | 16 floats: left · right (`__restrict__`: no overlap) |

### `Mat4Copy`

```cpp
__device__ inline void Mat4Copy(const float *source, float *destination);
```

| Parameter | | Meaning |
|---|---|---|
| `source` | in | 16 floats to copy |
| `destination` | out | 16 floats: receives `source` |

### `Mat4Determinant`

```cpp
__device__ inline float Mat4Determinant(const float *matrix);
```

Six 2x2 minors of rows 2 and 3, combined by a cofactor expansion along row 0.

| Parameter | | Meaning |
|---|---|---|
| `matrix` | in | 16 floats: M, contiguous 4x4 |

**Returns** det M.

### `Mat4Inverse`

```cpp
__device__ __forceinline__ bool Mat4Inverse(const float *matrix, float *inverse);
```

M⁻¹ by adjugate / determinant from the 12 2x2 minors of rows {0, 1} and {2, 3}. The absolute
threshold 1e-7 is looser than `Mat3Inverse`'s 1e-12 (the 4x4 determinant sums more rounded
products; SL(4) elements have det 1).

| Parameter | | Meaning |
|---|---|---|
| `matrix` | in | 16 floats: M, contiguous 4x4 |
| `inverse` | out | 16 floats: M⁻¹; must not overlap `matrix`; untouched on failure |

**Returns** true if M⁻¹ was written, false if |det M| < 1e-7.

### `Mat4Exp`

```cpp
__device__ inline void Mat4Exp(const float *matrix, float *exponential);
```

exp(A) by scaling and squaring: halve A until its mean |entry| ≤ 0.5 (at most 32 times), order-20
Taylor polynomial in Horner form, square back.

| Parameter | | Meaning |
|---|---|---|
| `matrix` | in | 16 floats: A, contiguous 4x4 |
| `exponential` | out | 16 floats: exp(A); must not overlap `matrix` |

### `Mat4Log`

```cpp
__device__ inline bool Mat4Log(const float *matrix, float *logarithm);
```

log(T) by inverse scaling and squaring: square roots until ‖T − I‖_F ≤ 0.45, then an order-24
series, times 2^s. It fails, writing NaN, when a square root fails (`Mat4Sqrt`) or 32 roots do not
bring T within 0.45 of I (the series would be evaluated outside its radius).

| Parameter | | Meaning |
|---|---|---|
| `matrix` | in | 16 floats: T, contiguous 4x4, no eigenvalues on (−∞, 0] |
| `logarithm` | out | 16 floats: log(T), NaN on failure; must not overlap `matrix` |

**Returns** true on success, false on failure.

### `Mat4Sqrt`

```cpp
__device__ inline bool Mat4Sqrt(const float *matrix, float *root);
```

√A by the Denman–Beavers iteration (stable for non-normal A): stops when the step is below 1e-6 in
Frobenius norm or after 32 iterations (then the last iterate is returned). It fails, writing NaN,
when an iterate is singular (|det| < 1e-7) or not finite.

| Parameter | | Meaning |
|---|---|---|
| `matrix` | in | 16 floats: A, contiguous 4x4, no eigenvalues on (−∞, 0] |
| `root` | out | 16 floats: √A, NaN on failure; must not overlap `matrix` |

**Returns** true on success, false on failure.

## Internal helpers

Building blocks of the functions above. They are in the namespace and usable, but most callers
never need them.

### `HalfCotCoefficients` (`so3.cuh`)

```cpp
__device__ __forceinline__ void HalfCotCoefficients(float angle, float *half_cot,
                                                    float *one_minus_half_cot_over_angle);
```

h = (a/2) cot(a/2) and (1 − h)/a, with Taylor series below |a| = 0.5 (where the second cancels).
Valid for |a| < 2π.

| Parameter | | Meaning |
|---|---|---|
| `angle` | in | a, radians, \|a\| < 2π |
| `half_cot` | out | h (1 at 0) |
| `one_minus_half_cot_over_angle` | out | (1 − h)/a (a/12 near 0) |

### `SO3Coefficients` (`so3.cuh`)

```cpp
__device__ __forceinline__ void SO3Coefficients(float theta, float *sin_over_theta,
                                                float *one_minus_cos_over_theta2,
                                                float *theta_minus_sin_over_theta3);
```

The Rodrigues coefficients for the angle θ (the caller passes |φ|), series below θ = 0.3.

| Parameter | | Meaning |
|---|---|---|
| `theta` | in | θ ≥ 0, radians |
| `sin_over_theta` | out | sin θ/θ |
| `one_minus_cos_over_theta2` | out | (1 − cos θ)/θ² |
| `theta_minus_sin_over_theta3` | out | (θ − sin θ)/θ³ |

### `RodriguesMatrix` (`so3.cuh`)

```cpp
__device__ __forceinline__ void RodriguesMatrix(const float *phi, float k1, float k2, float k3,
                                                float k4, float *matrix, const size_t pitch,
                                                float tol = 1e-5f);
```

k1 I + k2 [φ]ₓ + k3 φφᵀ, the common form of `SO3Exp`, `SO3LeftJacobian`, `SO3LeftJacobianInverse`;
I + k4 [φ]ₓ below |φ| = `tol` (k1..k3 ignored there).

| Parameter | | Meaning |
|---|---|---|
| `phi` | in | 3 floats: φ |
| `k1`, `k2`, `k3` | in | Coefficients of I, [φ]ₓ, φφᵀ |
| `k4` | in | Coefficient of [φ]ₓ in the first-order form |
| `matrix` | out | 3x3, row-major, rows `pitch` apart; must not overlap `phi` |
| `pitch` | in | Row distance of `matrix` |
| `tol` | in | Angle below which the first-order form is written |

### `SE3LeftJacobianQCoefficients` (`se3.cuh`)

```cpp
__device__ __forceinline__ void SE3LeftJacobianQCoefficients(float angle, float *coefficient_a,
                                                             float *coefficient_b,
                                                             float *coefficient_c);
```

The scalars of `SE3LeftJacobianQ`, Taylor series below |φ| = 0.3 (the closed forms lose ~1e-2
relative at 0.05).

| Parameter | | Meaning |
|---|---|---|
| `angle` | in | θ = \|φ\| (a scalar, not the vector), radians |
| `coefficient_a` | out | A = (θ − sin θ)/θ³ |
| `coefficient_b` | out | B = (θ²/2 + cos θ − 1)/θ⁴ |
| `coefficient_c` | out | C = (2θ − 3 sin θ + θ cos θ)/(2θ⁵) |

### `Mat4MeanAbs` (`sl4.cuh`)

```cpp
__device__ inline float Mat4MeanAbs(const float *matrix);
```

| Parameter | | Meaning |
|---|---|---|
| `matrix` | in | 16 floats |

**Returns** the mean |a_ij|, the scaling criterion of `Mat4Exp`.

### `Mat4IsDiagonalIndex` (`sl4.cuh`)

```cpp
__device__ __forceinline__ bool Mat4IsDiagonalIndex(int flat_index);
```

| Parameter | | Meaning |
|---|---|---|
| `flat_index` | in | 4·row + col, 0..15 |

**Returns** true if row == col.

### `Mat4FrobeniusDiffFromIdentity` (`sl4.cuh`)

```cpp
__device__ inline float Mat4FrobeniusDiffFromIdentity(const float *matrix);
```

| Parameter | | Meaning |
|---|---|---|
| `matrix` | in | 16 floats: A, contiguous 4x4 |

**Returns** ‖A − I‖_F, the stopping test of `Mat4Log`.
