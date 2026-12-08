# AGENTS.md: cunlsdx

Header-only device functions for nonlinear least squares, Dx style; cuNLS's kernels call them
(`add_subdirectory` in the top-level `CMakeLists.txt`). Its own CMake project: builds, tests
and benchmarks standalone. Read `README.md` first.

## Scope

General purpose: the nonlinear side of a least-squares solver, for any engine (Warp, cuNLS,
third parties). Lie groups, x ⊞ δ, factor residuals and Jacobians, robust losses, the normal
equations into the storages NVIDIA's solvers take (dense, CSR, BSR), LM / GN step control, and
the augmented Lagrangian (constraint rows, violations, multipliers, the penalty rule). Warp's
NLS minimizers are to be built on it, as cuNLS's kernels are.

What belongs: the math of an NLS method, free of engine policy. A function is in if it is part
of a model, a linearization, a step or a constrained formulation; it is out if it encodes how
one engine runs its loop: iteration counts and caps, phases (cuNLS's AL polishing), stopping
and status bookkeeping, warm starts, real-time modes, active-set heuristics. Those live with the
minimizer (cuNLS's, or Warp's). Not here either: linear solvers (the caller's choice), sparsity
patterns (host work), host-side launchers (cuNLS's `*_kernels.cuh`, see `cunls/AGENTS.md`). Add
a feature when an engine needs it, not because one could; a storage or mapping no NVIDIA solver
uses stays out.

cuNLS does not have to use every function here, and may keep its own kernel where a benchmark
shows it is faster (its sparse Cholesky, `BlockHessianAssembler`, the BA products). The reverse
also holds: a cuNLSDx function is not changed to fit one cuNLS kernel at the cost of generality.

## Layout

`include/cunlsdx/<module>/`, one namespace per module (`core` is the base `cunlsdx`
namespace): `core`, `lie`, `manifold`, `factor`, `loss`, `normal`, `step`, `al`;
`cunlsdx.cuh` includes everything. A new header goes into its module and into `cunlsdx.cuh`.

## Rules

- Device code only: no host functions, no CUDA runtime calls, no allocation, no host-only
  headers, no `math.h` macros (`INFINITY`: use `__int_as_float(0x7f800000)`).
  `tests/device_nvrtc_test.cpp` compiles every header alone and the kernels of each module with
  NVRTC; keep it passing.
- Each header includes what it uses (the NVRTC test checks it header by header).
- Inputs may live in any memory (registers, local, shared, global): never `__ldg` directly, read
  through `LoadReadOnly` (`core/memory.cuh`), which uses the read-only cache only for global
  addresses (`__ldg` on a local address is CUDA error 717). An engine whose inputs are all global
  defines `CUNLSDX_INPUTS_IN_GLOBAL_MEMORY` (cuNLS does) to skip the address-space test.
  `tests/api_test.cu` calls the factors on local arrays.
- **One form per function, no batch forms.** A factor is one function of one factor's pointers,
  `<Name>Linearize(states..., measurement..., residual, jacobian)` (a model with parameters: a
  struct with one member `Linearize`); no `Item` / batch-layout overloads, no public `Error` /
  `Jacobian` / `Column` pieces. The engine owns the batch layout and the thread mapping. A tuned
  mapping that needs the inside of a function (warp-staged rows, a row per thread) calls its
  `detail::` building blocks; a factor that only exists as a tuned batch kernel (cuNLS's IMU and
  kinematic factors) does not belong here.
- Functions work on one factor, warp or block; the caller picks the threads and owns the memory
  (outputs through pointers, so the caller can pass registers or shared memory).
- `__global__` functions in headers, if any, are templates, so the headers can be included in
  several translation units.
- No dependency on cuNLS: no `cunls/` includes, no spdlog, no `dvector`.

## Naming

- Functions: `<Group><Operation>` in `lie` and `manifold` (`SE3Exp`, `SE2RightJacobianInverse`,
  `SO3Plus`), `<Kind><Factor>Linearize` in `factor` (`SE3PriorLinearize`), a verb for the rest
  (`ApplyLoss`, `AddToNormalEquationsWarp`, `UpdateRow`). A function that needs a whole warp ends in
  `Warp`; its single-thread twin has the same name without it.
- Parameters say what they hold: `residual`, `jacobian`, `measured`, `state_offsets`,
  `num_residuals`, `damping`, `penalty`, `multiplier`. Single letters only for math inside a
  function body (`H`, `g`, `J`, `r`), never for a public parameter, and never one letter for two
  things (λ was both the LM damping and the AL multiplier: they are `damping` and `multiplier`).
- Inputs with many floats go in a struct with named fields (`step::StepMeasurements`), not a long
  positional argument list. Do not reorder struct fields: engines initialize them positionally.

## Documentation

`docs/` holds one reference page per module (`docs/reference/<module>.md`) and the tutorials
(`docs/tutorials/`). A change to a public name, signature or behaviour updates the module's page
(its **At a glance** table and its section) in the same change; a new public function gets a row
and a section. Signatures in the docs are copied from the headers. Tutorial code must compile
against the headers.

## Speed is measured, not assumed

- `benchmarks/` report every primitive's bandwidth as % of the GPU's copy bandwidth (L2 flushed
  between runs); the README's table holds the current numbers. A change to a primitive reruns
  its benchmark on an idle GPU, both GPU generations when available.
- A kernel moved between cuNLS and here keeps its math, thread mapping, block size and launch
  order; compare SASS (`cuobjdump -sass`) and run cuNLS's factor benchmarks
  (`tests/factor_benchmark*_test.cpp`, `--gtest_also_run_disabled_tests`). Keep `__restrict__`
  on the pointers in the kernel itself: qualifiers on an inlined function's parameters can be
  lost.

## Testing

Build standalone (`cmake -S cunlsdx -B <dir>`) and run `ctest` (NVRTC, normal equations, AL,
the batched pose-graph example). Then run cuNLS's C++ tests, which evaluate every factor, state,
loss, step-control and augmented-Lagrangian path through these functions.
