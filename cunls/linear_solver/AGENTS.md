# Module: linear_solver

Sparse linear solvers for the normal equations (SPD systems as CSR, or BSR where
`AcceptsBlockPattern()`). Design guide: `docs/sphinx/linear_solvers.rst`.

## Contract (`sparse_linear_solver_base.h`)

`SparseLinearSolver` has five methods and nothing else: `AcceptsBlockPattern()`;
`Analyze(stream, problem, SparsityPattern{csr | bsr})` once per pattern (kept by pointer);
`MatrixStorage(stream)`: the solver's own matrix buffer, zeroed, plus the map from each pattern
value to its slot (null = identity), which `NormalEquations` and `SchurSystem` write the working
matrix straight into (no copy on the solve path); `Factorize(stream, row_active)`; `Solve(stream,
rhs, x)` any number of times with that factorization (the SQP's predictor and corrector share
one). `row_active` is advisory. Safety checks (a status read back per factorization) are a
constructor argument, from `SparseLinearSolverConfig::safety_checks`. `BlockSparseCholesky` and
`BlockTridiagonal` factor lazily: `Factorize` records the request, the first `Solve` runs the fused
factor-and-solve program, later ones substitute only; the others factor in `Factorize` (PCG:
nothing; every `Solve` runs CG). Tests write whole matrices with `tests/solver_matrix.h`.
Factory: `sparse_linear_solver.h` (`SparseLinearSolverType`, `CreateSparseLinearSolver`).

## Backends

- Dense (`dense_linear_solver_base.h` owns the dense matrix and the entry map; subclasses supply
  `Factor` and `SolveWithFactors`): `DenseLDLTSolver` (pivoted, indefinite OK), `DenseCholeskySolver`,
  `DenseQRSolver` (cuSOLVER).
- `cuDSSLinearSolver` (CSR only; `Analyze`, `Factorize`, `Solve` are its three phases).
- `BlockSparsePCGSolver`: block-Jacobi LDLT preconditioner, `H p` by
  `MultiplyBSRValuesByDenseVector` (`minimizer/linear_system/bsr_matrix.h`), cuSPARSE
  (`CUSPARSE_SPMV_CSR_ALG2` in `deterministic_mode`) or `BaHessianProduct`
  (`ba_hessian_vector_product.h`: bundle adjustment, fixed-point sums, bit-identical); block
  layout as `(count, size)` segments; convergence polled every K iterations.
- `BlockTridiagonalSolver`: Riccati recursion for systems block tridiagonal in time (needs
  `Problem::SetStateStages`; stage blocks <= 32); one warp per subproblem, cp.async prefetch;
  graph-capturable unless safety checks read back the singular-pivot count.
- `BlockSparseCholeskySolver` (`block_sparse_cholesky_{solver,analysis}.h`): the default solver
  for both assembled normal equations and the Schur complement. `Analyze`: supervariables and their graph on the GPU,
  minimum-degree or nested-dissection ordering by a cost model (`AnalyzeCholesky`, host),
  supernodes amalgamated and cut into panels of <= 64 columns, level schedule, assembly and
  update maps. Every policy of the numeric phase (warps or CTAs, warp width, which panels have
  a backward step) is decided there, once, as `CholeskyPlan::program`, a list of
  launches over one `Task` array; the first `Solve` after `Factorize` replays it from one launch
  site (`KernelOf`). Per level a factor kernel (one CTA per panel and 64 rows, forward
  substitution folded in) and an update kernel (64 x 64 tiles), then backward substitution by
  level. A root panel (no rows below) is solved backward by its factor task, CTA or warp. A
  later `Solve` with the same factorization replays the program without updates, the factor
  kernels in their `kSubstitute` form: a panel with rows below substitutes forward with its
  stored L_D and B L_D^{-T} (`ForwardTask`, `ForwardPanelByWarp`), a root factors again from its
  storage (it writes nothing back, so that still holds A with the updates from below; storing
  root L_D cost 5-15% on batches of small roots). Backward launches as is.

## BlockSparseCholesky executors and measured lessons

A level with >= 256 panels of <= 32 rows (`kCholeskyMinSmallPanelsPerLevel`,
`kCholeskySmallPanelRows`) gives each one warp, a row per lane in registers
(`FactorKernelByWarp`, `UpdateKernelByWarp`, `BackwardKernelByWarp`); fewer stay on the CTA
kernels (less latency per panel). Both executors follow the same rules: every kernel checks
its panel's row activity itself; a leaf panel (no updates reach it) reads A's diagonal in its
own storage, the others from `original` (copied by `PermuteKernel`); `L_D` is column-major
(none for a root); updates are reductions (`atomicAdd` without a result). Keep these
measured lessons:

- Time is per-kernel latency, not launch gaps (the host runs ahead, 0.26 us between kernels):
  CUDA graphs would not shorten a solve on x86. Benchmark the solver alone with
  `BlockSparseCholeskyBenchmark.DISABLED_SolveTime` (minimum of repeated solves per structure).
- Programmatic dependent launch (`AwaitPredecessor` / `StartSuccessor`, sm_90+): prologues read
  only what the predecessor does not write; the successor is started after the main work. Started
  right after the wait it gained up to 16% on short kernels but lost 4-10% where a long kernel
  ran next to hundreds of waiting CTAs.
- Updates always reduce: no load on the critical path, 3-18% faster than a read-modify-write.
- A warp of the update tile skips the product past the run's columns (short runs of small
  panels); skipping by rows instead needs a remap whose transposed store conflicts 16-way.
- A root warp keeps its columns of L in shared memory (a shuffle per entry cost W^2 shuffles).

- Keep the column loop rolled (rows shift down a register per column): a fully unrolled 32 x 32
  nest is instruction-fetch bound with few warps (3x slower).
- Predicate the inner loops, never early-exit: a branch per column serializes the shuffles (2x).
- One launch per level and phase, compiled for the level's widest panel (8 / 16 / 32 columns,
  `Launch::warp_width`): one size for all took 96 registers for 7-wide panels; one launch per
  class cost large graphs 2-4%.
- Small panels store L_D column-major (row-major stores cost 2x once the panels exceed L2).
- The diagonal-block lanes own the forward-substitution entries (a per-lane copy cost 5-25%).
- 33-64-row panels on one warp lost to the CTA kernels (a 64-row panel is what a CTA is sized for).

`row_active` skips panels whose rows are all idle (no factorization, no updates, zero
solution); exact because a panel never mixes connected components (supernodes merge only along the
elimination tree): keep it that way when changing the analysis.
