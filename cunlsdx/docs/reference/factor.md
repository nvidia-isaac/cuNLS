# `factor`: residuals and Jacobians

**Namespace** `cunlsdx::factor` · **Headers** `cunlsdx/factor/<family>.cuh`
(all: `cunlsdx/cunlsdx.cuh`)

A factor is a residual block r(x₁, …, x_B) of B states with its analytic Jacobian, evaluated in
float32 on the device. **Every factor is one function**, which linearizes one factor into
caller memory:

```cpp
<Name>Linearize(state(s)..., measurement / parameters..., float *residual, float *jacobian);
```

- **Inputs** are pointers to the factor's states (ambient floats, see Conventions) and its
  measurement, in any memory: registers, local, shared or global.
- **Outputs**: `residual` (m floats, always written: it must not be nullptr) and `jacobian`
  (m x J floats, row-major, columns state by state; a nullptr `jacobian` skips the Jacobian). One
  rule for every factor.
- **Any thread mapping**: one thread per factor is the usual one. The function does not know
  about batches: your kernel picks the factor, gathers its pointers, calls the function and
  decides where the outputs go (for many factors, stage them in shared memory and store a warp's
  rows coalesced, `core/memory.cuh`, `WriteWarpRows`).
- **Factors with parameters** (dynamics models, clearance) are small structs holding the
  parameters and the sizes (`kStates`, `kRows`, `kColumns`), with one member function,
  `Linearize`.

```cpp
// A thread per between factor of a pose graph.
const int t = blockIdx.x * blockDim.x + threadIdx.x;
factor::SE2BetweenLinearize(poses + 9 * first[t], poses + 9 * second[t], measured + 9 * t,
                            residuals + 3 * t, jacobians + 18 * t);
```

All headers are device code only and compile with NVRTC. Functions are
`__device__ __forceinline__`. Names in `detail::` are building blocks of these functions, not
API.

## Conventions

- **State storage** (row-major, ambient floats): vector `dim`; SO(2) 2 x 2 (4); SO(3) 3 x 3 (9);
  SE(2) 3 x 3 (9); Sim(2) 3 x 3 (9); SE(3), Sim(3), SL(4) 4 x 4 (16); Sim(n) = [R t; 0 1/s].
  4 x 4 states and measurements are read with 16-byte vector loads when 16-byte aligned, scalar
  loads otherwise.
- **Tangent orders** (see [`lie` reference](lie.md)): SO(2) [θ]; SO(3) [φ]; SE(2) [v, θ];
  SE(3) [φ, ρ] (rotation first); Sim(2) [u, θ, λ]; Sim(3) [w, u, λ]; SL(4) 15.
- **Right perturbation** X Exp(δ) for every Lie state.
- **Jacobians** are row-major, columns state by state in the order of the states.

## At a glance

| Family | Header | Function | Residual | Rows x columns |
|---|---|---|---|---|
| Priors (vector, SO(2) … SL(4)) | `prior.cuh` | `<Kind>PriorLinearize` | x - z; Log(Z⁻¹ X) | d x d (d: tangent) |
| Betweens (vector, SO(2) … SL(4)) | `between.cuh` | `<Kind>BetweenLinearize` | left - right - Δ; Log(Δ L⁻¹ R) | d x 2d |
| Motion priors (const. velocity / accel.) | `motion.cuh` | `MotionPriorLinearize<Group, kOrder>` | twist - dt vel …; J_l⁻¹ vel' - vel … | k D x 2 k D (k = 2, 3) |
| Motion-prior square-root information | `motion.cuh` | `ConstantVelocitySqrtInformation`, `ConstantAccelerationSqrtInformation` | S with Sᵀ S = M(dt) ⊗ Qc⁻¹ | (k D)² per factor |
| Kinematic step models | `dynamics.cuh` | `SE2Kinematics{}.Linearize`, … | Log((X_k Exp(dt ξ))⁻¹ X_{k+1}) (+ Euler rows) | 3–6 x 8–18 |
| Quadrotor, quadruped | `dynamics.cuh` | `Quadrotor{prm}.Linearize`, `Quadruped{prm}.Linearize` | step defect + Euler v̇, ω̇ rows | 12 x 28 / 12 x 36 |
| Clearance | `clearance.cuh` | `SE2DiskClearance{margin}.Linearize`, `SE3SphereClearance{margin}.Linearize` | radius + margin - ‖p - o‖ | 1 x 3 / 1 x 6 |
| Joint axis | `joint_axis.cuh` | `SE3AxisAlignmentLinearize`, `SE3AxisOffsetLinearize` | R₁ a - R₀ a; (R₀ b_k)·(p₁ - p₀) | 3 x 12 / 2 x 12 |
| Registration | `registration.cuh` | `PointToPointLinearize`, `PointToPlaneLinearize`, `SymmetricPointToPlaneLinearize` | p - T q; n·(p - T q); symmetric | 3 x 6 / 1 x 6 / 1 x 6 |
| Projection (BA, PnP) | `reprojection.cuh` | `ProjectionLinearize<kPointState>` | p_c.xy / p_c.z - obs | 2 x 9 / 2 x 6 |
| Box bound, half-space | `bound.cuh` | `BoxBoundLinearize`, `HalfspaceLinearize` | x - u, l - x; aᵀ x - b | 2 dim x dim / 1 x dim |

The IMU preintegration and the kinematic factors on articulated robots are tuned batch kernels,
not one-factor functions; they are part of cuNLS (`cunls/factor/imu_device.cuh`,
`cunls/factor/kinematics/kinematics_device.cuh`).

## Priors (`prior.cuh`)

r = Log(Z⁻¹ X) for a group state X and its measured prior mean Z (x - z for a vector), with the
Jacobian J_r⁻¹(r) of the right perturbation X Exp(δ).

```cpp
__device__ void VectorPriorLinearize(const float *state, const float *measured, int dim,
                                     float *residual, float *jacobian);
__device__ void SO2PriorLinearize(const float *state, const float *measured, float *residual,
                                  float *jacobian);
// SO3PriorLinearize, SE2PriorLinearize, SE3PriorLinearize, Sim2PriorLinearize,
// Sim3PriorLinearize, SL4PriorLinearize: the SO2PriorLinearize signature.
```

| Parameter | | Meaning |
|---|---|---|
| `state` | in | The state X (ambient floats, table below) |
| `measured` | in | The prior mean Z, same layout as `state` |
| `dim` | in | Vector kind only: vector size (>= 1) |
| `residual` | out | d floats: Log(Z⁻¹ X) (vector: x - z) |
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

## Betweens (`between.cuh`)

Two states L (left) and R (right) and a measured relative element Δ, one convention for every
kind: r = Log(Δ L⁻¹ R) for the Lie groups (L⁻¹ = Lᵀ for rotations), r = left - right - Δ for
vectors. Both are zero when L = R Δ, so Δ = R⁻¹ L is the left state seen from the right one.
Jacobian columns [∂/∂left | ∂/∂right], right perturbation X Exp(δ).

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
| `residual` | out | d floats (table) |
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

## Motion priors (`motion.cuh`)

Constant-velocity (order 2) and constant-acceleration (order 3) priors on SO(2), SO(3), SE(2),
SE(3). With twist = Log(pose_k⁻¹ pose_{k+1}), J_l⁻¹ / J_r⁻¹ of the twist and the factor's dt:

```
r_pose  = twist - dt vel_k (- dt²/2 accel_k)
r_vel   = J_l⁻¹ vel_{k+1} - vel_k (- dt accel_k)
r_accel = J_l⁻¹ accel_{k+1} - accel_k
```

States (2 kOrder): pose_k, pose_{k+1}, vel_k, vel_{k+1} (, accel_k, accel_{k+1}); velocities and
accelerations are vectors in the group's tangent layout. Jacobian columns in that order:
∂r_pose/∂pose_k = -J_l⁻¹, ∂r_pose/∂pose_{k+1} = J_r⁻¹; the pose blocks of r_vel and r_accel are
treated as zero (a documented simplification). kOrder · D rows, 2 · kOrder · D columns.

```cpp
template <class Group, int kOrder>
__device__ void MotionPriorLinearize(float const *const *states, float dt, float *residual,
                                     float *jacobian);

template <class Group, int kOrder>
struct MotionPriorShape {  // kDim = D, kStates = 2 kOrder, kRows = kOrder D, kCols = 2 kOrder D
};
```

| Parameter | | Meaning |
|---|---|---|
| `Group` | template | Group policy: `MotionSO2`, `MotionSO3`, `MotionSE2`, `MotionSE3` |
| `kOrder` | template | 2: constant velocity; 3: constant acceleration |
| `states` | in | 2 kOrder state pointers, in the order above |
| `dt` | in | The factor's time step (> 0) |
| `residual` | out | kOrder D floats (must not be nullptr) |
| `jacobian` | out | kOrder D x 2 kOrder D floats, row-major; nullptr skips it |

**Group policies** `MotionSO2` (D = 1, [θ]), `MotionSO3` (3, [φ]), `MotionSE2` (3, [v_x, v_y, θ]),
`MotionSE3` (6, [φ, ρ]); poses are row-major rotations / transforms (SO(2) 4, SO(3) 9, SE(2) 9,
SE(3) 16 floats). Each has `kDim`, `Twist(left, right, twist)` (Log(left⁻¹ right)),
`LeftInverse(twist, jacobian)` (J_l⁻¹) and `RightInverse(twist, jacobian)` (J_r⁻¹, D x D
row-major).

### Square-root information of the motion priors

The closed-form square-root information S of a motion prior, Sᵀ S = M(dt) ⊗ Qc⁻¹, with M(dt) the
information of the white-noise-on-acceleration (velocity) or white-noise-on-jerk (acceleration)
model. Weight the factor by multiplying its residual and Jacobian by S.

```cpp
template <int Dim>
__device__ void ConstantVelocitySqrtInformation(float time_step, const float *qc_diag,
                                                float *sqrt_information);
template <int Dim>
__device__ void ConstantAccelerationSqrtInformation(float time_step, const float *qc_diag,
                                                    float *sqrt_information);
```

| Parameter | | Meaning |
|---|---|---|
| `Dim` | template | Tangent size of the motion prior's group (1, 3 or 6) |
| `time_step` | in | The factor's dt (> 0) |
| `qc_diag` | in | Dim floats: the diagonal of the process-noise power spectral density Qc (> 0) |
| `sqrt_information` | out | (2 Dim)² (velocity) or (3 Dim)² (acceleration) floats, row-major S; every entry written |

M(dt) = [[12/dt³, -6/dt²], [-6/dt², 4/dt]] (velocity) and [[720/dt⁵, -360/dt⁴, 60/dt³],
[-360/dt⁴, 192/dt³, -36/dt²], [60/dt³, -36/dt², 9/dt]] (acceleration); S = L_Mᵀ ⊗ diag(1/√qc),
L_M the lower Cholesky factor of M.

## Dynamics (`dynamics.cuh`)

Factors between consecutive knots k and k+1 with a time step dt. Pose residuals are step defects
e = Log((X_k Exp(dt ξ))⁻¹ X_{k+1}) on the right-perturbed tangent ([v_x, v_y, θ] for SE(2), [φ, ρ]
for SE(3)). Jacobian columns follow the states in order. Each model is a struct with `kStates`,
`kRows`, `kColumns`, its parameters, and one function:

```cpp
__device__ void Linearize(float const *const *states, float time_step, float *residual,
                          float *jacobian) const;
// Quadruped: Linearize(states, time_step, contacts, foot_positions, residual, jacobian)
```

| Parameter | | Meaning |
|---|---|---|
| `states` | in | `kStates` state pointers, table below |
| `time_step` | in | The factor's dt (> 0) |
| `residual` | out | `kRows` floats (must not be nullptr) |
| `jacobian` | out | `kRows` x `kColumns` floats, row-major; nullptr skips it |

| Struct | Parameters | States (Jacobian columns) | Rows x cols | Residual |
|---|---|---|---|---|
| `SE2Kinematics` | – | X_k (3), ξ_k = [v_x, v_y, ω] (3), X_{k+1} (3) | 3 x 9 | Log((X_k Exp(dt ξ_k))⁻¹ X_{k+1}) |
| `SE2DifferentialDrive` | `wheel_radius` r, `track_width` b [m] | T_k (3), u_k = [ω_L, ω_R] (2), T_{k+1} (3) | 3 x 8 | defect with ξ = [r (ω_R + ω_L)/2, 0, r (ω_R - ω_L)/b] |
| `SE2KinematicBicycle` | `wheelbase` L [m] | T_k (3), z_k = [v, δ] (2), u_k = [a, δ̇] (2), T_{k+1} (3), z_{k+1} (2) | 5 x 12 | defect with ξ = [v, 0, v tan δ / L]; z_{k+1} - z_k - dt u_k |
| `SE3Kinematics` | – | T_k (6), ξ_k = [ω, v] (6), T_{k+1} (6) | 6 x 18 | Log((T_k Exp(dt ξ_k))⁻¹ T_{k+1}) |
| `SE3DifferentialDrive` | `wheel_radius`, `track_width` | T_k (6), u_k = [ω_L, ω_R] (2), T_{k+1} (6) | 4 x 14 | rows 2..5 of the defect, ξ = [0, 0, ω, v, 0, 0] |
| `SE3KinematicBicycle` | `wheelbase` | T_k (6), z_k (2), u_k (2), T_{k+1} (6), z_{k+1} (2) | 6 x 18 | rows 2..5 of the defect, ξ = [0, 0, v tan δ / L, v, 0, 0]; 2 Euler rows |
| `SO3Kinematics` | – | R_k (3), ω_k (3), R_{k+1} (3) | 3 x 9 | Log((R_k Exp(dt ω_k))ᵀ R_{k+1}) |
| `Quadrotor` | `prm` (`QuadrotorParameters`) | T_k (6), v_k (3), ω_k (3), f_k (4), T_{k+1} (6), v_{k+1} (3), ω_{k+1} (3) | 12 x 28 | defect with ξ = [ω; Rᵀ v]; v̇ = R e₃ Σf / m - D v - g e₃; J ω̇ = τ(f) - ω × J ω |
| `Quadruped` | `prm` (`QuadrupedParameters`) | T_k (6), v_k (3), ω_k (3), F_k (12), T_{k+1} (6), v_{k+1} (3), ω_{k+1} (3) | 12 x 36 | defect; m v̇ = Σ s_i f_i - m g e₃; J ω̇ = Rᵀ Σ s_i (p_i - p) × f_i - ω × J ω |

Step-defect Jacobians: ∂e/∂X_k = -J_l⁻¹(e) Ad(E⁻¹); ∂e/∂ξ = -dt J_l⁻¹(e) J_r(dt ξ);
∂e/∂X_{k+1} = J_r⁻¹(e), chained through ∂ξ/∂u or ∂ξ/∂z for the vehicle models.

```cpp
struct QuadrotorParameters { float mass; float inertia[3]; float arm_length;
                             float torque_coefficient; float linear_drag; float gravity; };
struct QuadrupedParameters { float mass; float inertia[3]; float gravity; };
```

| Field | Meaning |
|---|---|
| `mass` | m [kg] (> 0) |
| `inertia` | Diagonal body inertia (J_x, J_y, J_z) [kg m²] |
| `arm_length` | Quadrotor: rotor distance from the center [m]; rotors in X layout, a = arm_length / √2 |
| `torque_coefficient` | Quadrotor: k_m, yaw reaction torque per unit thrust [m] |
| `linear_drag` | Quadrotor: D, v̇ gets -D v [1/s] |
| `gravity` | g [m/s²], along -z of the world frame |

The quadruped's `contacts` (4 floats: s_i, 1 in contact, 0 in the air) and `foot_positions`
(12 floats: the world foot positions p_i) belong to the factor. The rigid-body `Linearize` bodies,
`detail::QuadrotorRows` / `QuadrupedRows`, hand each row to a sink, so a warp-staged kernel can store
the rows its own way.

## Clearance (`clearance.cuh`)

c = radius + margin - ‖p - o‖ for the position p of a pose and an obstacle (center o, radius); c > 0
means the pose is too close. Meant as an inequality constraint c ≤ 0.

```cpp
struct SE2DiskClearance {    // obstacle [o_x, o_y, radius]; Jacobian 1 x 3 ([v_x, v_y, θ])
  static constexpr int kObstacleSize = 3, kColumns = 3;
  float margin;
  __device__ void Linearize(const float *pose, const float *obstacle, float *residual,
                            float *jacobian) const;
};
struct SE3SphereClearance {  // obstacle [o_x, o_y, o_z, radius]; Jacobian 1 x 6 ([φ, ρ])
  static constexpr int kObstacleSize = 4, kColumns = 6;
  float margin;
  __device__ void Linearize(const float *pose, const float *obstacle, float *residual,
                            float *jacobian) const;
};
```

Jacobian (right perturbation, d = p - o): -(dᵀ/‖d‖) R on the translation columns, 0 on rotation;
0 when d = 0.

| Parameter / field | | Meaning |
|---|---|---|
| `margin` | field | Safety distance added to every radius (>= 0) |
| `pose` | in | SE(2) 3 x 3 (9 floats) or SE(3) 4 x 4 (16) |
| `obstacle` | in | `kObstacleSize` floats |
| `residual` | out | 1 float: c (must not be nullptr) |
| `jacobian` | out | 1 x `kColumns` floats; nullptr skips it |

## Joint axis (`joint_axis.cuh`)

Two SE(3) poses X₀ = (R₀, p₀), X₁ = (R₁, p₁) and a unit axis a (normalized on read). Jacobian
columns [φ₀, ρ₀, φ₁, ρ₁]: the right-perturbation tangent [φ, ρ] (rotation first) of each pose.

```cpp
__device__ void SE3AxisAlignmentLinearize(const float *pose0, const float *pose1,
                                          const float *axis, float *residual, float *jacobian);
__device__ void SE3AxisOffsetLinearize(const float *pose0, const float *pose1, const float *axis,
                                       float *residual, float *jacobian);
```

| Function | Residual | Rows x cols | Meaning |
|---|---|---|---|
| `SE3AxisAlignmentLinearize` | R₁ a - R₀ a | 3 x 12 | the axis has the same world direction in both frames (revolute joint) |
| `SE3AxisOffsetLinearize` | r_k = (R₀ b_k)·(p₁ - p₀), k = 1, 2; b_k ⟂ a | 2 x 12 | p₁ lies on the line through p₀ along R₀ a |

| Parameter | | Meaning |
|---|---|---|
| `pose0`, `pose1` | in | X₀, X₁: row-major 4 x 4 SE(3) transforms (rows 0..2 read) |
| `axis` | in | 3 floats: the axis a in the pose frames (nonzero) |
| `residual` | out | 3 (alignment) or 2 (offset) floats; must not be nullptr |
| `jacobian` | out | 3 x 12 or 2 x 12 floats, row-major; nullptr skips it |

## Registration (`registration.cuh`)

One SE(3) state T = [R t; 0 1] (row-major 4 x 4, 16 floats) and 3D points and normals, 3 floats
each. Jacobian columns [∂/∂φ | ∂/∂ρ] of the right perturbation T Exp([φ, ρ]) (rotation first).

```cpp
__device__ void PointToPointLinearize(const float *pose, const float *p, const float *q,
                                      float *residual, float *jacobian);
__device__ void PointToPlaneLinearize(const float *pose, const float *p, const float *q,
                                      const float *normal, float *residual, float *jacobian);
__device__ void SymmetricPointToPlaneLinearize(const float *pose, const float *p, const float *q,
                                               const float *p_normal, const float *q_normal,
                                               float *residual, float *jacobian);
```

| Function | Residual | Rows x cols | Jacobian |
|---|---|---|---|
| `PointToPointLinearize` | p - (R q + t) | 3 x 6 | [R [q]x \| -R] |
| `PointToPlaneLinearize` | n · (p - (R q + t)) | 1 x 6 | [n'ᵀ [q]x \| -n'ᵀ], n' = Rᵀ n |
| `SymmetricPointToPlaneLinearize` | (T⁻¹ p - T q) · (n_p + n_q) | 1 x 6 | [n_Rᵀ [q]x + Nᵀ [u]x \| -(n_R + N)ᵀ], N = n_p + n_q, n_R = Rᵀ N, u = T⁻¹ p |

T maps q's frame to p's: the point-to-point and point-to-plane residuals are zero at p = T q. n is
the plane normal at p, in p's frame (a normal estimated at q must first be rotated into p's
frame). For the symmetric form T is the half transform: zero at p = T² q, so the full transform of
a symmetric solve is T².

## Reprojection (`reprojection.cuh`)

Pinhole projection of a world point P with a world_from_rig SE(3) pose T = (R, t) and an optional
camera_from_rig pose E, observations in **normalized** image coordinates
(x_n, y_n) = ((u - c_x)/f_x, (v - c_y)/f_y):

```
p_r = Rᵀ (P - t),   p_c = E p_r,   r = [p_c.x / p_c.z, p_c.y / p_c.z] - observation
```

```cpp
template <bool kPointState>
__device__ void ProjectionLinearize(const float *world_from_rig, const float *point_world,
                                    const float *camera_from_rig, const float *observation,
                                    float z_threshold, float *residual, float *jacobian);
```

| Parameter | | Meaning |
|---|---|---|
| `kPointState` | template | true (bundle adjustment): the point is a state, 2 x 9 Jacobian [pose \| point]; false (PnP): fixed point, 2 x 6 |
| `world_from_rig` | in | The pose state T, row-major 4 x 4 (rows 0..2 read) |
| `point_world` | in | 3 floats: P |
| `camera_from_rig` | in | E, row-major 4 x 4; nullptr for the identity (camera = rig) |
| `observation` | in | 2 floats, normalized image coordinates |
| `z_threshold` | in | Smallest valid camera depth p_c.z (e.g. 1e-3); closer points give a zero residual and Jacobian |
| `residual` | out | 2 floats (must not be nullptr) |
| `jacobian` | out | 2 x 9 or 2 x 6 floats, row-major; nullptr skips it |

With A = ∂(x/z, y/z)/∂p_c · E_R (2 x 3), row i of the Jacobian is [A_i × p_r, -A_i | A_i Rᵀ]:
columns 0-2 rotation, 3-5 translation, 6-8 the point. The rotation columns scale with the depth
p_r, not with the distance from the world origin.

## Bounds and half-spaces (`bound.cuh`)

Inequality-constraint rows (≤ 0) on vector states (`dim` floats).

```cpp
__device__ void BoxBoundLinearize(const float *state, const float *lower, const float *upper,
                                  int dim, float *residual, float *jacobian);
__device__ void HalfspaceLinearize(const float *state, const float *normal, float offset, int dim,
                                   float *residual, float *jacobian);
```

| Function | Residual | Rows x cols |
|---|---|---|
| `BoxBoundLinearize` | row i: x_i - upper_i; row dim + i: lower_i - x_i | 2 dim x dim, rows ±e_iᵀ |
| `HalfspaceLinearize` | aᵀ x - b | 1 x dim, J = aᵀ |

| Parameter | | Meaning |
|---|---|---|
| `state` | in | `dim` floats: x |
| `lower`, `upper` | in | `dim` floats each: the box bounds |
| `normal`, `offset` | in | `dim` floats: the normal a; the offset b |
| `dim` | in | Vector size (>= 1) |
| `residual` | out | 2 dim or 1 floats (must not be nullptr) |
| `jacobian` | out | 2 dim x dim or 1 x dim floats, row-major; nullptr skips it |
