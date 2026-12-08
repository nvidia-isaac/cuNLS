# cuNLS Core Source Tree

## Purpose

This directory contains all core library modules and the public umbrella header
`cunls.h`.

## Public include

- `cunls.h`: includes the primary public classes used by applications
  (factors, states, minimizers, robustifiers).

## Submodules

- `common/AGENTS.md`: CUDA handles, device vectors, sparse/dense type aliases.
- `factor/AGENTS.md`: factor interfaces and built-in factor implementations.
- `linear_solver/AGENTS.md`: sparse solver interface, BlockSparseCholesky
  direct solver (default), BlockSparsePCG iterative solver, BlockTridiagonal
  (trajectories / MPC), cuDSS direct solver, and dense fallbacks.
- `math/AGENTS.md`: Lie and matrix math kernels/utilities.
- `minimizer/AGENTS.md`: `Problem` (with subproblem partitions), residual wrappers, GN/LM
  solvers, the assembled and Schur-complement linear systems, RANSAC minimizers and
  `AugmentedLagrangianMinimizer` (constraints, bounds).
- `robustifier/AGENTS.md`: robust loss batches.
- `state/AGENTS.md`: manifold state batch implementations and update orchestration.

## Kernels and cuNLSDx

The per-item math (Lie groups, x ⊞ δ, factor residuals and Jacobians, robust losses, LM / GN
step control, the augmented-Lagrangian rules) is cuNLSDx's (`cunlsdx/include/cunlsdx/<module>/`,
see `cunlsdx/README.md`). cuNLSDx's factors are one-factor functions (`<Name>Linearize` on
pointers); the batch layout (`FactorItems`, `factor/factor_items.h`) and the thread mappings are
cuNLS's: each kernel gathers an item's inputs and calls the function, or, where a tuned mapping
needs it (warp-staged rows, a row per thread), calls cuNLSDx's `detail::` building blocks of that
function. The IMU and kinematic factors are tuned batch kernels and live here
(`factor/imu_device.cuh`, `factor/kinematics/kinematics_device.cuh`). Each module launches it
from internal `*_kernels.cuh` headers next to its classes (`factor/**/<family>_kernels.cuh`,
`state/state_kernels.cuh`, `math/lie_batch.cuh`, `robustifier/robust_loss_kernels.cuh`,
`minimizer/{step_control,reduce}_kernels.cuh`), in namespace `cunls::kernels`: CUB-style
launchers that never allocate, never synchronize, and return a `kernels::Status`
(`common/kernel_status.h`) that the classes turn into exceptions (`THROW_ON_KERNEL_ERROR`). A
kernel keeps its math, thread mapping and launch bounds when it moves between the two: compare
SASS and the factor benchmarks (`tests/factor_benchmark*_test.cpp`). Kernel headers declare
`namespace dx = ::cunlsdx;` and qualify every cuNLSDx name (`dx::factor::SE3BetweenLinearize`,
`dx::step::DampingRule`): no `using namespace` of cuNLSDx, so a name that exists in both
(`QuadrotorParameters`, `ApplyAugmentedLagrangian`) is never resolved to the wrong one, and the
cuNLSDx calls are visible at a glance.

cuNLSDx is general purpose and cuNLS need not use all of it: cuNLS keeps its own kernel where a
benchmark shows it is faster (the sparse Cholesky in `linear_solver/sparse_cholesky*`,
`minimizer/block_hessian_assembler`, the BA products), and a cuNLSDx function is not bent to
fit one cuNLS kernel. Moving a kernel either way needs the benchmark, not just the tests.

## Typical dependency direction

`factor/state` -> `minimizer` -> `linear_solver`/`math` + `common`. Two exceptions:
`SparseLinearSolver::Initialize` takes the `Problem` (to derive the block layout or
the stages), so `linear_solver` includes `minimizer/problem.h`; the PCG solver multiplies
with the minimizer's BSR product (`minimizer/bsr_matrix.h`, one implementation for both).
