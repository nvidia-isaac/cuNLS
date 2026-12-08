# 1. Residuals and robust losses

**You will learn:** how to evaluate a built-in factor on the device, apply a robust loss, and
compute a cost. These are the first steps of every solve.
**Modules:** [`factor`](../reference/factor.md), [`loss`](../reference/loss.md).

## The problem

A pose graph: SE(2) poses connected by edges, each edge measuring the relative pose Δ between
two poses. An edge's residual is r = Log(Δ L⁻¹ R): zero when the poses agree with the
measurement. Some measurements are wrong (outliers), so we use a Huber loss.

## Step 1: evaluate the factor

Every built-in factor is one function, `<Name>Linearize`, that writes one factor's residual and
Jacobian to memory you choose: registers, shared memory or global memory.

```cpp
#include "cunlsdx/factor/between.cuh"
#include "cunlsdx/loss/robust_loss.cuh"
using namespace cunlsdx;

float r[3], J[3 * 6];  // 3 residuals; 3 x 6 Jacobian, columns [left pose | right pose]
factor::SE2BetweenLinearize(left_pose, right_pose, measured, r, J);
```

- **Storage**: poses and measurements are row-major 3 x 3 matrices (9 floats).
- **Jacobian**: row-major, with the columns of the left state first. It is taken with respect to
  right perturbations X Exp(δ), so it matches `manifold::SE2Plus`.
- **Residual only**: pass `nullptr` for `J` when you need just the residual, for example to
  evaluate a trial cost.

## Step 2: apply the loss

```cpp
const loss::LossValue rho = loss::ApplyLoss(loss::Huber{huber_delta}, r, J, 3, 6);
cost += 0.5f * rho.value;
```

`ApplyLoss` rewrites `r` and `J` in place, so that the normal equations you build from them
are those of the robust cost ½ ρ(|r|²). It returns ρ, and the block's cost is ½ ρ. Inside
Huber's knee (|r| ≤ δ) the block is unchanged. To build a loss from the residual norm where it
starts to bend, use `loss::Cauchy::FromScale(k)` and the like.

## Putting it together

A thread per edge, the cost summed per problem:

```cpp
__global__ void EdgeCostKernel(int num_edges, const float *poses, const int *edge_left,
                               const int *edge_right, const float *measured, float huber_delta,
                               float *residuals, float *jacobians, float *cost) {
  const int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= num_edges) {
    return;
  }
  float r[3], J[3 * 6];
  factor::SE2BetweenLinearize(poses + 9 * edge_left[edge], poses + 9 * edge_right[edge],
                              measured + 9 * edge, r, J);
  const loss::LossValue rho = loss::ApplyLoss(loss::Huber{huber_delta}, r, J, 3, 6);
  atomicAdd(cost, 0.5f * rho.value);
  for (int i = 0; i < 3; ++i) {
    residuals[3 * edge + i] = r[i];
  }
  for (int k = 0; k < 18; ++k) {
    jacobians[18 * edge + k] = J[k];
  }
}
```

## Your own residuals

Nothing requires cuNLSDx's factors. Any code that produces a residual block and its row-major
Jacobian, with columns state by state, works with everything that follows: your own CUDA, a
Warp kernel, autodiff. [Tutorial 4](04_custom_residuals_and_bounds.md) writes one by hand.

## Check

- With a perfect measurement and poses that agree with it, `r` is zero.
- A finite-difference check of `J` (perturb with `manifold::SE2Plus`) agrees to about 1e-3.

**Next:** [2. Normal equations](02_normal_equations.md).
