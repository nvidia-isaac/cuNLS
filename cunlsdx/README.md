# cuNLSDx

Device functions for nonlinear least squares, in the style of NVIDIA's Dx libraries (cuBLASDx,
cuFFTDx, cuSolverDx). **Header-only, device code only**: no host code, no CUDA runtime calls,
no allocation. Everything compiles with NVRTC, so a JIT system such as Warp can call it from its
own kernels. CUDA 12.6+ and 13, C++17.

It is general purpose: the nonlinear side of a least-squares solver, for any engine. The linear
solve is the caller's choice (cuSolverDx `potrf` / `potrs`, Warp's `tile_cholesky`, cuDSS,
cuNLS). cuNLS's kernels are built on it, and keep their own kernels where those are faster
(its sparse Cholesky, its Hessian assembler).

## Modules

One directory per module, one namespace per directory (`cunlsdx::<module>`);
`cunlsdx/cunlsdx.cuh` includes everything. Every header compiles on its own.

| Module | Headers | What one thread, warp or block gets |
|---|---|---|
| `core` | `items.h`, `memory.cuh` | `FactorItems`, the residual and Jacobian layout every factor writes; 16-float vector loads / stores and coalesced warp row stores |
| `lie` | `so3` `se2` `se3` `sim` `sl4` `quaternion` `step_defect` (`lie.cuh`: all) | Exp, Log (SO(3), SE(2/3), Sim(2/3), SL(4)), Jacobians, adjoints, inverses; rigid-body step defects with their Jacobians |
| `manifold` | `plus.cuh` | x ⊞ δ of vectors (with box bounds) and every group |
| `factor` | `prior` `between` `motion` `information` `dynamics` `clearance` `joint_axis` `registration` `reprojection` `imu` `kinematics` `bound`, `articulation.h` | residuals and analytic Jacobians per item (or per warp; some families ship their tuned `__global__` kernel templates); every prior and between (vectors, SO(2), and every Lie group) is one call, `<Kind>PriorLinearize(X, Z, r, J)` / `<Kind>BetweenLinearize(L, R, Δ, r, J)` |
| `loss` | `robust_loss.cuh` | ρ, ρ', ρ'' and the Triggs correction; `WeightItem` applies a loss to one item's residual and Jacobian |
| `normal` | `assembly.cuh`, `pattern.cuh`, `curvature.cuh` | H += JᵀJ, g += Jᵀr into dense, CSR or BSR storage; write offsets from a sorted pattern; δᵀHδ and δᵀ diag(H) δ |
| `step` | `lm_gn.cuh` | LM damping and its update, accept or reject a step, convergence |
| `al` | `residual.cuh`, `multipliers.cuh`, `penalty.cuh` | augmented Lagrangian, the method's math: constraint rows as residuals, violations, multiplier updates, the penalty rule (with its stall signal). The outer loop and its policy (caps, stopping, warm starts) are the engine's |

## One LM iteration of a subproblem

```cpp
#include "cunlsdx/cunlsdx.cuh"
using namespace cunlsdx;

// 1. linearize one item, then apply the robust loss to it (ρ: the item's cost is ½ ρ)
factor::SE3BetweenLinearize(L, R, D, r, J);
const loss::LossValue rho = loss::WeightItem(loss::Huber{1.f}, r, J, m, cols);
// 2. H = Σ JᵀJ, g = Σ Jᵀr: a warp per item, into the caller's storage
normal::ScatterItemWarp(J, r, m, num_states, dims, stage, lane,
                        normal::DenseStorage{columns, H, n, g});
// 3. damping
lambda = step::UpdatedLambda(rule, first, lambda, outcome, rejected, quality);
H[i * n + i] += step::DampingEntry(lambda, H[i * n + i], rule.min_diagonal);
// 4. solve (H + λD) δ = -g with your linear solver (cuSolverDx, Warp tile_cholesky, ...)
// 5. x ⊞ δ (manifold::), the new cost, then
const step::StepDecision d = step::ClassifyLmStep(cost, new_cost, step_squared, dDd, dHd,
                                                  lambda, tolerances);
```

`examples/batched_pose_graph_lm.cu` is the whole loop: 4096 SE(2) pose graphs, one thread block
each, solved in one kernel (a small in-block Cholesky stands in for the caller's solver).

For constrained problems, the augmented-Lagrangian outer loop wraps that inner solve:
`al::AugmentedLagrangianRow` turns constraint rows into residuals, then per subproblem
`al::RowViolation`, `al::UpdatedPenalty` and `al::UpdatedMultiplier` (the sequence is spelled out
in `al/penalty.cuh`). The engine owns the loop: how many outer and inner iterations, when to
stop, how to warm-start (cuNLS's choices live in its `AugmentedLagrangianMinimizer`).

## Normal equations: storage and mapping

| Storage | Layout | Solvers |
|---|---|---|
| `DenseStorage` | row-major n x n (column-major: swap the view) | cuSolverDx `potrf` / `potrs`, Warp `tile_cholesky` |
| `CsrStorage` | scalar CSR, base zero, 32- or 64-bit offsets | cuDSS (`cudssMatrixCreateCsr`, any view), cuSOLVER, AmgX |
| `BsrStorage` | square s x s tiles, row-major tiles | Warp `BsrMatrix`, cuSPARSE BSR, AmgX block CSR |
| your struct | `Hessian(a, i, b, j)` and `Gradient(a, i)` return an address or nullptr | anything else |

Each storage takes a view (`View::kFull`, `kLower`, `kUpper`, cuDSS's names); a triangle halves
the atomics. The sparse storages take a per-item table of write offsets that `FindWriteOffsets`
fills by binary search in the caller's sorted pattern, once per pattern; BSR needs the tile size
to divide every free state's tangent size (s = 3 for poses of 6 and points of 3). Building the
pattern is the caller's work (`warp.sparse.bsr_from_triplets`, your own).

Two mappings: `ScatterItemWarp` (a warp per item, the default) and `ScatterItem` (a thread per
item, for very small Jacobians or callers that already run one item per thread). For a pose
graph (J = 12) the warp mapping is 4x to 28x faster (table below).

## Efficiency

The functions are cheap in arithmetic; what decides speed is how a kernel moves the data. The
benchmarks run each primitive one element per thread, with elements stored one after another
(as cuNLS's batches are), and compare the bandwidth they reach with the GPU's device-to-device
copy bandwidth (L2 flushed between runs):

- **Write group elements through registers.** Pass a local array as the output, then store it
  with `Store16` (16-float elements: SE(3), Sim(3), SL(4)) or `WriteWarpRows` (other sizes,
  through a shared-memory stage). Writing a 9- or 16-float result straight to global memory one
  float at a time reaches only 38-66% of the copy bandwidth.
- **Normal equations: a warp per item** (`ScatterItemWarp`), for the coalesced Jacobian loads and
  the spread of atomics over lanes.
- **BSR over CSR** when the solver takes it: whole tiles per atomic cache line.

Measured (`benchmarks/`, % of copy bandwidth; in parentheses the slower pattern):

| Primitive | RTX A6000 | RTX PRO 5000 Blackwell |
|---|---|---|
| Log SO(3), SE(2), SE(3) | 100-102% | 98-101% |
| Exp SO(3), SE(2) through `WriteWarpRows` (direct stores) | 99% (50-58%) | 93-94% (54-66%) |
| Exp SE(3) through `Store16` (direct stores) | 99% (38%) | 93% (51%) |
| x ⊞ δ: SO(3), vector, SE(3) and Sim(3) through `Store16` | 92-100% | 96-103% |
| Robust loss, step decisions, AL rows and subproblem rules | 95-100% | 98-102% |
| Normal equations, pose graph, BSR 6 x 6, warp (thread) | 61% (2%) | 85% (14%) |
| Normal equations, CSR, lower view, warp (thread) | 32% (2%) | 58% (11%) |
| Normal equations, 8192 dense 42 x 42 systems in shared memory, warp (thread) | 51% (15%) | 56% (9%) |

The normal-equation bytes count each accumulated entry as an atomic read and write; CSR spreads
an item's entries over more cache lines than BSR.

## Build

```bash
cmake -S cunlsdx -B build                  # tests, examples and benchmarks are on at top level
cmake --build build -j
ctest --test-dir build                     # needs a GPU
./build/benchmarks/cunlsdx_normal_bench    # on an idle GPU
./build/benchmarks/cunlsdx_primitives_bench
```

From another CMake project: `add_subdirectory(cunlsdx)` or `find_package(cunlsdx)`, then
`target_link_libraries(app PRIVATE cunlsdx::cunlsdx)`. Include the headers from CUDA sources or
NVRTC programs.

## Tests and benchmarks

- `tests/device_nvrtc_test.cpp`: every header compiles alone with NVRTC (found by walking the
  include directory), and kernels calling each module compile through `cunlsdx.cuh`.
- `tests/normal_equations_test.cu`: dense, CSR and BSR storages in every view, with both
  mappings, against a host reference (states of tangent 6 and 3, fixed states, one state in
  both slots of an item); the curvature; the LM and GN step decisions.
- `tests/al_test.cu`: residual rows, violations, multipliers, penalty growth and stalling.
- `tests/api_test.cu`: the vector and SO(2) one-call factors, `WeightItem`, `SL4Plus`, the pointer
  forms of `ScatterItem`.
- `examples/batched_pose_graph_lm.cu` checks its own result and runs under `ctest`.
- `benchmarks/normal_bench.cu`, `benchmarks/primitives_bench.cu`: the table above. Factor
  families are benchmarked through cuNLS (`tests/factor_benchmark*_test.cpp`, with a bandwidth
  column).

cuNLS's test suite runs every factor, state, loss, step-control and augmented-Lagrangian path
through these functions.
