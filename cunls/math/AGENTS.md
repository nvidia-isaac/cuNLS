# Module: math

## Purpose

Low-level math kernels and Lie-group utilities used by factors/states.

## Key files

- `so_se_lie_math.h` / `.cu`: SO(2), SO(3), SE(2), SE(3) operations (exp, log,
  adjoints, Jacobians); `sim_lie_math.h` / `.cu`: Sim(2), Sim(3);
  `sl_lie_math.h` / `.cu`: SL(4). The per-element device math they use lives in cuNLSDx (`cunlsdx/include/cunlsdx/lie/`, one header per group, namespace `cunlsdx::lie`), shared by
  the kernels (Lie maps, `QuaternionToRotation`, `Sim3RightJacobianInverse`, the SO(3) row-wise `J_l^{-1}`, the
  dynamics step defects and rigid-body pose rows in `cunlsdx/include/cunlsdx/lie/step_defect.cuh`; the coalesced
  `WriteWarpRows` is in `cunlsdx/include/cunlsdx/core/memory.cuh`).

## Usage notes

- Mostly internal APIs; external applications should prefer high-level factor
  and state classes.
- Functions are designed for batched GPU execution and often assume contiguous
  device memory layouts.

## Dependents

- `state/*_state_batch.*`
- `factor/*_factor_batch.*`
- `minimizer/*` (for some algebra utilities)
