# cuNLSDx

**Device functions for nonlinear least squares**, in the style of NVIDIA's Dx libraries
(cuBLASDx, cuFFTDx, cuSolverDx). You call them from your own CUDA kernels to build solvers for
many small problems at once (robots, environments, sensor channels) or for one large sparse
problem.

- **Header-only, device-only**: no runtime calls and no allocation. Everything compiles with
  NVRTC, so JIT systems such as Warp can use it.
- **Any linear solver**: cuNLSDx assembles the normal equations into the storage your solver
  takes (dense, CSR, BSR) and does everything around the solve.
- CUDA 12.6+ and 13, C++17. cuNLS's own kernels are built on it.

## What it provides

| Module | Provides |
|---|---|
| `factor` | Residuals with analytic Jacobians, one function per factor (`<Name>Linearize`): priors and betweens of vectors and every group, motion priors, reprojection, registration, joint axes, dynamics, clearance, bounds |
| `lie` | SO(3), SE(2), SE(3), Sim(2), Sim(3), SL(4): Exp, Log, Jacobians, inverses, adjoints |
| `manifold` | x ⊞ δ for vectors and every group; box bounds (projection and active set) |
| `loss` | Huber, Cauchy, Soft L1, Arctan, Tukey, Tolerant; weighting with the Triggs correction |
| `normal` | H = Σ JᵀJ, g = Σ Jᵀr into dense, CSR (cuDSS) or BSR (Warp, cuSPARSE) storage, a warp per factor |
| `step` | Levenberg-Marquardt and Gauss-Newton step control: float32-robust step tests, damping, convergence, stopping with a reason |
| `al` | Augmented Lagrangian: constraint rows as residuals, multiplier and penalty updates |
| `core` | Vectorized and coalesced memory helpers |

## How to use it

A solve is a pipeline of kernels you launch. cuNLSDx does the per-factor and per-problem work in
each:

```cpp
#include "cunlsdx/cunlsdx.cuh"
using namespace cunlsdx;

// linearize: a thread (or warp) per residual block
factor::SE2BetweenLinearize(left, right, measured, r, J);          // or your own residual
loss::ApplyLoss(loss::Huber{0.1f}, r, J, 3, 6);
normal::AddToNormalEquationsWarp(J, r, 3, 2, tangent_sizes, stage, lane,
                                 normal::DenseStorage{offsets, H, n, g});

// solve: damp, then your linear solver (cuSolverDx posv, Warp tile_cholesky, cuDSS, ...)
H[i * n + i] += step::DiagonalDampingTerm(H[i * n + i], damping_factor, rule.min_diagonal);

// update and decide: a thread per problem
manifold::SE2Plus(x, delta, trial);
bool take = step::Decide(step::kLevenbergMarquardt, rule, tolerances, policy, measurements,
                         damping_factor, state);  // take/reject, converged, stop, next λ
```

Start with the documentation: **[docs/README.md](docs/README.md)** has a reference page per
module and six tutorials, from one residual to a constrained solve.
[`examples/batched_pose_graph_lm/`](examples/batched_pose_graph_lm/README.md) is a complete
program that solves 4096 pose graphs at once, with cuSolverDx or a built-in Cholesky, split into one
commented file per stage of the solve.

## Get it

- **Release archive**: every cuNLS release (and nightly) ships `cunlsdx-<version>.tar.gz`: the
  headers, these docs, examples, tests, benchmarks and the CMake package. Extract it and build or
  install it with CMake (`cmake -S cunlsdx-<version> -B build`), or copy `include/` into your
  project.
- **From the cuNLS repository**: the `cunlsdx/` directory (`scripts/package_cunlsdx.sh <dir>`
  builds the archive).

## Build and test

```bash
cmake -S cunlsdx -B build      # tests, examples and benchmarks are on at top level
cmake --build build -j
ctest --test-dir build         # needs a GPU
# the example with cuSolverDx (MathDx 25.06+, the directory that holds lib/cmake/mathdx):
cmake -S cunlsdx -B build -DCUNLSDX_MATHDX_DIR=/path/to/nvidia-mathdx/25.06
```

From another CMake project, use `add_subdirectory(cunlsdx)` or `find_package(cunlsdx)`, then
`target_link_libraries(app PRIVATE cunlsdx::cunlsdx)`.

What the tests cover:

| Test | Covers |
|---|---|
| `tests/device_nvrtc_test.cpp` | Every header compiles alone with NVRTC |
| `tests/normal_equations_test.cu` | Every storage, view and mapping against a host reference |
| `tests/control_test.cu` | Step control |
| `tests/al_test.cu` | The augmented Lagrangian, including a converging outer loop |
| `tests/api_test.cu` | The factors and losses |

The example checks its own result. cuNLS's test suite runs every factor, state, loss and solver
path through these functions.

## Performance

The functions are cheap in arithmetic; what decides speed is how a kernel moves data. Three
rules, measured in `benchmarks/` as a percentage of the GPU's copy bandwidth:

- **Store group elements from registers**: `Store16` (16-float elements) or `WriteWarpRows`
  (other sizes). Direct per-float stores reach 38–66%; staged stores reach 93–100%.
- **Normal equations, a warp per factor** (`AddToNormalEquationsWarp`): 4–28x faster than a thread per
  factor.
- **BSR over CSR** when the solver takes it: about 2x the bandwidth.

| Primitive | RTX A6000 | RTX PRO 5000 Blackwell |
|---|---|---|
| Log / Exp / x ⊞ δ of SO(3), SE(2), SE(3), Sim(3) | 92–102% | 93–103% |
| Robust loss, step decisions, AL updates | 95–100% | 98–102% |
| Normal equations, pose graph, BSR 6 x 6, warp (thread) | 61% (2%) | 85% (14%) |
| Normal equations, CSR, lower view, warp (thread) | 32% (2%) | 58% (11%) |
| 8192 dense 42 x 42 systems in shared memory, warp (thread) | 51% (15%) | 56% (9%) |

Run `./build/benchmarks/cunlsdx_primitives_bench` and `cunlsdx_normal_bench` on an idle GPU.
