# 4. Your own residuals and box bounds

**You will learn:** how to write a residual and Jacobian by hand, solve over a plain parameter
vector, and keep parameters inside bounds.
**Modules:** [`normal`](../reference/normal.md), [`manifold`](../reference/manifold.md).

## The problem

Fit a damped oscillation to each of thousands of sensor channels:

y(t) = A e^(−bt) cos(wt + φ) + c, with the parameters (A, b, w, φ, c).

Each channel is one problem with one 5-vector state, and each sample is a residual block of
size 1. Two parameters have physical limits: the amplitude and damping are non-negative, and
the frequency lies within the sensor's band.

## Residual and Jacobian, by hand

A thread per (channel, sample). The residual is measured − model; its Jacobian is one row of 5:

```cpp
constexpr int kParams = 5;  // A, b, w, phi, c

const float *p = params + kParams * channel;
const float time = samples[t].x, measured = samples[t].y;
const float envelope = expf(-p[1] * time), phase = p[2] * time + p[3];
const float wave = cosf(phase), model = p[0] * envelope * wave + p[4];
float r[1] = {measured - model};
float J[kParams] = {-envelope * wave,                      // ∂r/∂A
                    time * p[0] * envelope * wave,         // ∂r/∂b
                    time * p[0] * envelope * sinf(phase),  // ∂r/∂w
                    p[0] * envelope * sinf(phase),         // ∂r/∂φ
                    -1.f};                                 // ∂r/∂c
```

A robust loss would go here (`loss::ApplyLoss(..., r, J, 1, kParams)`, tutorial 1).

## Accumulate

The factor has a single state slot (the parameter vector), starting at row 0 of the channel's
5 x 5 system. With a 1 x 5 Jacobian, a thread per factor is right: `AddToNormalEquations<true>`, which
uses atomics because many samples add to one system.

```cpp
const int state_offsets[1] = {0}, state_tangent_sizes[1] = {kParams};
normal::AddToNormalEquations</*kAtomic=*/true>(
    J, r, /*num_residuals=*/1, /*num_states=*/1, state_tangent_sizes,
    normal::DenseStorage{state_offsets, hessians + 25 * channel, kParams,
                         gradients + kParams * channel});
```

## Bounds

The bounds, with ±inf for unbounded sides:

```cpp
const float lower[kParams] = {0.f, 0.f, 2.f, -INFINITY, -INFINITY};
const float upper[kParams] = {INFINITY, INFINITY, 12.f, INFINITY, INFINITY};
```

Bounds take two steps per iteration.

**Before the solve**, a parameter that sits at a bound and that the gradient pushes outward is
held: its row and column become the identity's and g_i = 0, so its step is zero.

```cpp
// a thread per (channel, parameter i)
float *H = hessians + 25 * channel, *g = gradients + kParams * channel;
if (manifold::HeldAtBound(params[t], lower[i], upper[i], /*descent_direction=*/-g[i])) {
  for (int k = 0; k < kParams; ++k) {
    H[i * kParams + k] = H[k * kParams + i] = 0.f;
  }
  H[i * kParams + i] = 1.f;
  g[i] = 0.f;
}
```

**After the solve**, the update projects onto the box:

```cpp
manifold::VectorPlus(params + kParams * channel, delta + kParams * channel,
                     trial + kParams * channel, channel, kParams, lower, upper,
                     /*num_bound_values=*/kParams);  // one set of bounds for every channel
```

For per-channel bounds, pass arrays of `num_channels * kParams` values and
`num_bound_values = num_channels * kParams`.

Use the gradient with held components zeroed when computing `gradient_norm_squared` for step
control. That way a parameter pinned at its bound does not stall convergence.

## The rest

Everything else is the loop of [tutorial 3](03_lm_solve.md), with a 5 x 5 solve per channel.
Warp's `warp.optim.least_squares` runs exactly this problem in
`warp/examples/optim/example_least_squares_fit.py`.

## Check

- Compare the Jacobian with finite differences of the model (relative step about 1e-3).
- Start a channel with the frequency at its upper bound and a gradient pointing outward: its
  step in w must be exactly zero.

**Next:** [5. Large sparse systems](05_sparse_systems.md).
