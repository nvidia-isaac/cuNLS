# Module: minimizer

Problem assembly, normal equations, and the GN / LM / augmented-Lagrangian / SQP / RANSAC loops.
User guides: `docs/sphinx/constraints.rst`, `docs/sphinx/ransac.rst`.

## Layout

- top level: `minimizer.h` (the `Minimizer` interface, options, summary, the GN / LM loop),
  `problem_partition.h` (subproblems, step control), `device_reduction.h`;
- `problem/`: the problem a minimizer solves (`Problem`, residual batches, Jacobian modes,
  numeric differentiation, state snapshots);
- `linear_system/`: the linear system of an iteration (normal equations, Schur complement,
  Hessian structure and assembly, BSR / CSR helpers);
- `unconstrained/`: Gauss-Newton and Levenberg-Marquardt;
- `constrained/`: the augmented Lagrangian and SQP (with its interior-point QP);
- `ransac/`: the RANSAC minimizers and their internals;
- `backward/`: `SolutionGradient`, the backward pass of a solve.

## Files

- `problem/problem.h`: `Problem` (non-owning graph of states and factors; `FindStructureError`
  returns the first structural problem with its fix). `problem/residual_batch.h`: `ResidualBatch`
  (factor + loss), `EvaluateFactorCosts`.
- `minimizer.h`: `TerminationReason` (ordered by severity; `Infeasible` for the constrained
  minimizers), `MinimizerOptions`, `MinimizerSummary` (one summary for every minimizer:
  `num_inner_iterations`, `max_violation`, `NumProblems(reason)`), `Minimizer` (the interface every
  minimizer implements: virtual `Minimize` / `Initialize` / `SubproblemTerminationReasons` /
  `NumSubproblems`; options fixed at construction, no `Options()` getter), and
  `internal::UnconstrainedMinimizer` (the GN / LM loop: linear system, line search, structure reuse,
  per-subproblem bookkeeping; the private hooks `UpdateSystem` / `ClassifySteps` are the whole GN /
  LM difference; behaviour lives in free functions in `minimizer.cu`).
  `internal::CountTerminationReasons` / `SetTermination` give AL and SQP the same per-reason counts;
  `internal::StructureSignature` (the `reuse_structure` check) and `UpdateStates` (x ⊞ δ) are shared
  by every loop. `internal::InnerSolve` / `InnerMinimize` are the AL's channel into the loop;
  `Initialize` is the one structure setup (`InnerMinimize` runs it when the structure is not set up,
  the AL's `SetUp` for its inner solver; it accepts constraint batches and bounds, `Minimize`
  rejects them for GN / LM); `internal::SetUpStructure` / `BuildSystem` also serve tests
  (`BuildSystem` takes an optional subset of residual batches: the others are neither evaluated nor
  assembled).
- `unconstrained/gauss_newton_minimizer.h`, `unconstrained/levenberg_marquardt_minimizer.h`
  (per-subproblem λ, fused λ-update + damping kernel; all LM state lives there).
- `problem_partition.h`: `ProblemPartition` (subproblem maps and sums, the device step decision
  `StepControl`, deterministic reductions, one-subproblem fast paths); `ComputeFactorProblemIds`;
  `internal::FindConstraintBatches` / `RejectConstraintLosses`, the constraint-batch discovery the
  AL and the SQP share.
- `constrained/augmented_lagrangian_minimizer.h`: AL outer loop (a `Minimizer`) around its private
  LM; finds constraint batches by type; per-subproblem penalties and stopping on the device.
  Box-bounded states (SQP solves them too): clamps initial free states into the box, and
  `HoldActiveBounds` (as `InnerSolve::restrict_system`) holds active bounds plus up to
  `max_bound_refinements` active-set refinements. GN / LM / RANSAC reject bounded problems. Its own
  per-subproblem reasons (`control_kernel` records them: the final inner solve's reason when
  feasible after a full solve not cut off, Infeasible at the penalty cap, the inner NonFinite*;
  `finish_reasons_kernel` MaxIterations) and `SubproblemViolations()`.
- `constrained/sequential_quadratic_minimizer.h`: `SequentialQuadraticMinimizer` (a `Minimizer`; its
  status array holds `TerminationReason` values, NotDetermined while running). Per SQP iteration:
  `BuildSystem` of the objective batches only (H, -g), the constraint rows through
  `ConstraintFactorBatchBase::EvaluateConstraint` (numeric Jacobians through
  `NumericDiffJacobianBuilder::Compute`'s function argument), the QP, an l1 merit line search,
  `control_kernel` (per-subproblem status, damping = the curvature the model missed along the
  accepted step, capped at `kMaxDamping`; elastic penalty growth). The stationarity tests read only
  QPs that finished (not cut off by `qp_iterations`). Never calls `Evaluate()` on a constraint
  batch.
- `constrained/constrained_kernels.cuh` (internal, not installed): launch helpers (`Blocks`,
  `Fill`, `Zero`) and the warp-aggregated per-subproblem reductions (`WarpAdd`,
  `WarpMaxNonNegative`, `WarpMinStep`) of the four constrained files.
- `constrained/constraint_rows.h` (internal): `ConstraintRows`, the constraints of a problem
  as QP row pairs (constraint rows in natural factor order, then bounded free components; see
  `RowPairs` for the per-pair flags). `SetUp` once per structure, `Linearize(state)` (values,
  Jacobians A, right-hand sides), the QP's operators `Multiply` (A v), `MultiplyTransposed`
  (Aᵀu, inactive rows not read) and `AssembleWeighted` (AᵀWA: √W·a into the constraint
  batches' Jacobian slots as the system's constraint term, bound weights onto the damping);
  `Violations(state)` for the merit, `ClampToBounds`, `WriteMultipliers`.
- `constrained/interior_point_qp.h` (internal): `InteriorPointQp`, the batched Mehrotra
  predictor-corrector on the problem's `LinearSystem`. `Solve(system, rows, QpInputs,
  QpOptions)`: per iteration `Start` (once), residuals and μ, `Factorize` (H + (ε + λ)I + AᵀWA,
  one factorization), the predictor and corrector `Direction`s (two `Solve`s), `TakeStep`.
  Row variables (s, z, t, w), their step and the KKT terms are grouped in `RowVariables` /
  `RowTerms`; the per-subproblem result is a `QpOutcome` (Running, Converged, Stopped,
  Failed: failed before its first step, no solution). The kernels are grouped by these phases.
- `linear_system/linear_system.h`: `LinearSystem` (Initialize, Layout, Assemble,
  AssembleConstraintTerm, Factorize, Solve, MultiplyHessian, HessianDiagonal). H is never modified:
  each `Factorize` takes a `SystemModifications` (column scale S, damping d, mask m, row_active,
  constraint_term) and factors the working matrix N = S (H + C) S + diag(d), masked by m (header
  comment and `docs/sphinx/linear_solvers.rst`). The minimizers keep theirs in `MinimizerSystem::
  modifications`: `BuildSystem` sets the scale, `UpdateSystem` (LM) the damping, `restrict_system`
  (AL bounds) the mask, the loop the active rows.
- `linear_system/normal_equations.h`: `NormalEquations` owns H and its layout (BSR when tangent
  sizes share a factor and the solver accepts it, else CSR; chosen here only) and writes N into the
  solver's `MatrixStorage()` in one kernel. `Assemble` takes an optional subset of residual batches;
  `AssembleConstraintTerm` assembles C (JᵀJ of another subset) into a second value array.
- `linear_system/schur_system.h`: `SchurSystem` eliminates the landmarks; `Factorize` only stores
  the modifications, each `Solve` forms the reduced system of N with its right-hand side, writes it
  into the solver's storage, factors and solves (no constraint term).
- `linear_system/hessian_structure.h` (GPU sparsity), `linear_system/block_hessian_assembler.h`
  (one kernel for H and rhs), `linear_system/bsr_matrix.h`, `linear_system/sparse_matrix.h` (CSR
  diagonal positions / extraction, SpMV, element-wise ops), `problem/minimizer_state.h`
  (snapshots).
- `backward/solution_gradient.h`: `SolutionGradient` (with `BackwardStatus`, `BackwardSummary`):
  implicit differentiation of a GN / LM / AL solution. `internal::LinearizeAtSolution` (minimizer.h;
  the AL's overload holds its active bounds) rebuilds the minimizer's system at the solution;
  `Backward` solves (H + μ diag H) λ = x̄ with it (one factorization, `row_active` null) and
  writes λ, r̄ = -J λ (pulled back through robust losses by `ResidualBatch::PullBackCotangents`
  and through AL rows by `ConstraintFactorBatchBase::PullBackCotangents`) and the constant
  states' gradients. Allocates nothing after `Initialize`; nothing read back in real time.
  `BackwardStatus` per subproblem comes from λ (non-finite: singular; never the solver's bool,
  which is for the whole call) and the forward `termination` (the AL's outer reasons, not its
  inner solver's); `NotDetermined` in real time. Factors of a singular subproblem are skipped:
  their Jacobians may be Inf, and Inf * 0 is NaN.
- `ransac/ransac_minimizer.h`: RANSAC over an ordinary `Problem` (free tangent <= 64), a
  `Minimizer` (one subproblem; `Minimize` returns the refinement's summary, `Statistics()` the
  rounds and inliers, `Initialize` runs `Prepare`; it always synchronizes, so a capturing stream
  is rejected); internals in `ransac/` (`RansacLayout`, `SlotSet`,
  `HypothesisScorer`, `RunRansac`, kernels).

## Iteration

1. Evaluate residuals and per-factor dense Jacobian blocks; contract them locally into
   `H = JᵀJ`, `-Jᵀr` (the global Jacobian is never formed); solve; apply the manifold update.
2. Classify and take / reject each subproblem's step on the device (`StepControl`); one 2-float
   read-back per iteration. `ClassifySteps` writes a `TerminationReason` per subproblem;
   `FinishTermination` counts them in the final synchronization (none in real time).
3. With `max_line_search_steps > 0` a non-decreasing step is halved along its direction.
4. Stopped subproblems take no step and no factorization work: the loop declares the active rows
   (`ActiveRows` -> `SystemModifications::row_active`) and BlockSparseCholesky skips the rest.

## Invariants

- A subproblem never waits for another; without a partition the problem is one subproblem with
  single-problem results and iteration counts. The AL gives each feasible subproblem its own full
  inner solve while infeasible ones continue capped solves.
- Problem pointers are non-owning; all buffers are on the device.
- SQP: every decision per subproblem on the device; within the interior point only the
  constraint batches' Jacobian slots are rewritten (the objective's H is assembled once per SQP
  iteration); every buffer is sized by the setup (`SetUp` also creates the added term once), so a
  real-time call after `Initialize` is capturable; constraint values, Jacobians and multipliers
  are in natural factor order (the weighted slots are mapped through
  `JacobianLayout::evaluation_order`). Per-subproblem sums use warp-aggregated float atomics, like
  the Hessian assembly: results are not bit-reproducible run to run (neither are GN / LM).
- RANSAC uses only `FactorBatch::Evaluate` and `StateBatch::Plus` through their item
  (`factor_ids`) and replica (`num_replicas`) parameters, which every batch must honor. Each
  hypothesis owns a replica of every free state batch; samples are keyed Feistel permutations;
  per-hypothesis normal equations, factorization and scoring use fixed reduction orders (same
  seed, same bits). By default an inlier needs a non-zero Jacobian on a free state.
- Real time: `reuse_structure` skips structure setup when the caller vouches for it (a host size
  signature is checked). The setup (`Initialize`) sizes every buffer and creates every library
  handle a solve uses, so a real-time call on a set-up structure allocates nothing and can be
  captured (`TerminationTest.InitializeMakesTheFirstCallCapturable`; BlockSparsePCG reads back per
  solve and cannot); `MinimizerOptions::real_time` (`InnerSolve::fixed_iterations`, also the
  AL's `base_options.real_time`) fixes the line-search and refinement counts and reads nothing back
  until the end (summary costs NaN; AL without constraint batches reads nothing back at all).
  `internal::CheckCapture` is the one capture rule of every minimizer: a captured call throws
  before any work when it converges, has solver safety checks on, or is not set up; SQP also
  rejects numerically differentiated batches (its alternating iterate buffers). Decisions that
  must hold across graph replays live on the device (the QP warm start per subproblem).
- Failed linear solves stay in their subproblem: a solver whose factorization or solve fails
  returns false but still writes `x`, non-finite only in the entries that depend on the failed
  pivot (BlockSparseCholesky, BlockTridiagonal per subproblem; dense solvers everywhere). GN
  throws on a failed solve; LM rejects the non-finite steps (that subproblem's damping grows);
  the SQP stops the affected QPs (`QpOutcome::kStopped` / `kFailed`).
- `AugmentedLagrangianMinimizer` owns a private `LevenbergMarquardtMinimizer` built from its
  options (`AugmentedLagrangianMinimizerOptions` extends `LevenbergMarquardtMinimizerOptions`);
  `base_options.max_num_iterations` / `max_line_search_steps` / `real_time` / `reuse_structure` are
  the budget of the whole call (one rule with or without constraint batches; a problem without them
  starts every subproblem as feasible, so its first inner solve is the full solve). Options are
  fixed at construction. The warm-start state lives in the constraint batches (multipliers,
  per-factor penalties and previous violations, written back at the end of every call):
  `warm_start` adopts it in a minimizer's first call (penalties and violation history gathered
  per batch and subproblem), so a converged solve hands over to a second, real-time minimizer
  that continues its penalty schedule exactly.
