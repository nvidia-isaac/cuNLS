################################################################################
Linear Solver API
################################################################################

`cunls/linear_solver` hosts the sparse linear solvers (supernodal sparse
Cholesky, block-Jacobi PCG, cuDSS integration, block-tridiagonal Cholesky,
dense pivoted LDLT, dense Cholesky and dense QR) behind a common interface.
Every backend accepts a scalar CSR pattern; BlockSparsePCG and the dense
backends also accept a block BSR pattern, which is what
:cpp:func:`AcceptsBlockPattern` reports. How to choose a backend, and how BlockSparseCholesky and the Schur
complement work: :doc:`../linear_solvers`.

This page documents the C++ API only: ``pycunls`` does not expose the linear
solver classes. From Python, the backend is selected through the
``sparse_linear_solver_type`` field of
:ref:`pycunls.MinimizerOptions <py-minimizer-options-label>` (see
:ref:`pycunls.SparseLinearSolverType <py-enums-label>`).

SparseLinearSolverType
----------------------

Enum in `cunls/linear_solver/sparse_linear_solver.h`:

- `BlockSparseCholesky` — supernodal sparse Cholesky on the GPU without
  external dependencies.  Default backend for Gauss-Newton and
  Levenberg-Marquardt, and the solver of the reduced system of
  ``LinearSystemType::SchurComplement``: exact steps, faster than
  ``BlockSparsePCG`` and ``cuDSS`` on pose graphs, bundle adjustment and
  visual-inertial problems.  Requires an SPD system.
- `BlockSparsePCG` — iterative block-Jacobi preconditioned conjugate
  gradient solver (inexact steps).  Prefer it when the graph has no small
  separators (many long-range random edges, where a direct factor fills
  in) and for very large well-conditioned systems of small blocks.
- `cuDSS` — NVIDIA cuDSS sparse direct solver (optional dependency).
- `DenseLDLT` — densifies the coefficient matrix and solves with a custom
  CUDA pivoted LDLT kernel.
- `DenseCholesky` — densifies the coefficient matrix and solves with
  cuSOLVER Cholesky (requires SPD).
- `DenseQR` — densifies the coefficient matrix and solves with cuSOLVER QR.
- `BlockTridiagonal` — block Cholesky (Riccati recursion) of systems that are
  block tridiagonal in time: trajectory optimization and MPC, one subproblem per
  trajectory.  Needs every state's stage (``Problem::SetStateStages``); factors may
  only couple the same or adjacent stages, stage blocks of at most 32 unknowns.
  One warp per subproblem; ``Factorize`` and ``Solve`` have no host
  synchronization (CUDA-graph capturable) when safety checks are disabled.
  See `BlockTridiagonalSolver`_.

SparseLinearSolverConfig
------------------------

Struct in `sparse_linear_solver.h`. Only the member corresponding to the
chosen ``SparseLinearSolverType`` is used:

- `safety_checks` - [in] Detect a failed factorization (a non-positive or
  non-finite pivot) by reading a status back after it (dense backends,
  BlockSparseCholesky, BlockTridiagonal): one stream synchronization per
  factorization.  Off, nothing is read back and a failure shows as non-finite
  results.  The minimizers set it from
  ``MinimizerOptions::disable_safety_checks``.  Default: ``true``.
- `block_sparse_pcg_options` - [in] BlockSparsePCG-specific knobs;
  ignored when a different backend is selected.
- `cudss_solver_options` - [in] cuDSS-specific options; ignored when a
  different backend is selected.
- Dense backends take no extra configuration.

SparseLinearSolver
---------------------

Abstract base (`cunls/linear_solver/sparse_linear_solver_base.h`).  A solver of
the sparse symmetric positive (semi)definite system ``A x = b``.  Every backend
has the same four steps:

1. :cpp:func:`Analyze` once per sparsity pattern (ordering, storage, the entry
   map);
2. :cpp:func:`MatrixStorage`: the storage to write ``A`` into, and where each
   value of the pattern goes;
3. :cpp:func:`Factorize` the written ``A``;
4. :cpp:func:`Solve` any number of times with that factorization.

Steps 2 to 4 repeat for every new matrix of the same pattern.  The caller (the
minimizers' linear systems) writes the matrix straight into the solver's
storage, so no matrix is copied on the solve path.  What the minimizers build
and factor is described in :ref:`linear-system-working-matrix`.

.. cpp:function:: bool AcceptsBlockPattern() const

  Whether the backend reads a BSR pattern (any tile size).  A backend that
  does not is only ever given scalar CSR: the normal equations are then
  assembled natively in that layout, and no conversion runs on the solve path.

.. cpp:function:: bool Analyze(cudaStream_t stream, const Problem& problem, const SparsityPattern& pattern)

  Symbolic setup for ``pattern`` (``SparsityPattern::csr`` or
  ``SparsityPattern::bsr``, both triangles; values are not read), called
  whenever the pattern changes.  The solver keeps the pattern by pointer.

  :param ``problem``: [in] The problem the matrix comes from: BlockTridiagonal
    reads its stages, BlockSparsePCG its block sizes; a default-constructed
    ``Problem`` for a matrix of no problem.
  :returns: ``false`` if the backend rejects the pattern (the log says why).

.. cpp:function:: SolverMatrixStorage MatrixStorage(cudaStream_t stream)

  The storage the caller writes ``A`` into before :cpp:func:`Factorize`,
  zeroed where no pattern value maps (fill-in, padding).  Value ``e`` of the
  pattern (scalar CSR: entry ``e``; BSR: tile-major value ``e``) goes to
  ``values[entry_slot[e]]`` (or ``entry_slot64``), skipping slot ``-1``; with
  both maps null, to ``values[e]``.

.. cpp:function:: bool Factorize(cudaStream_t stream, const int* row_active)

  Factors the matrix written into :cpp:func:`MatrixStorage`.  ``row_active``
  (one int per row, or null for all) names the rows whose solution the
  following solves need; a backend may skip the work of the others
  (BlockSparseCholesky does), whose solution entries are then unspecified.

  :returns: ``false`` on a detected failure (a non-positive pivot with safety
    checks on).

.. cpp:function:: bool Solve(cudaStream_t stream, const dvector<float>& rhs, dvector<float>& x)

  Solves ``A x = b`` with the factorization of the last :cpp:func:`Factorize`;
  may be called any number of times.  ``x`` is allocated by the caller.

BlockSparsePCGOptions
---------------------

Struct in `cunls/linear_solver/block_sparse_pcg_solver.h`.  Convergence
and preconditioner-layout knobs for ``BlockSparsePCGSolver``.

- ``block_size`` - [in] Uniform diagonal tile size; used only when
  ``block_layout`` is empty.  Must divide the matrix dimension.
  ``block_size = 1`` reduces the preconditioner to scalar Jacobi.
  Default: ``6``.
- ``block_layout`` - [in] Optional ``std::vector<std::pair<int, int>>``
  describing a heterogeneous block-diagonal layout: each
  ``(count_i, size_i)`` element contributes ``count_i * size_i`` rows
  with ``size_i``-square diagonal tiles.  ``Analyze`` derives the
  layout from the ``Problem``'s state batches whenever it has any
  (segment per non-empty batch with ``size = TangentSize()``,
  ``count = NumActiveStates() - NumConstStates()``, consecutive equal
  sizes merged), and that layout takes precedence; ``block_layout``
  applies when the solver runs on a matrix with a ``Problem`` without
  state batches.  The solver never modifies its options.
- ``max_iterations`` - [in] PCG iteration cap.  Default: ``200``.
- ``relative_tolerance`` - [in] Stop when
  ``||r_k|| <= relative_tolerance * ||b||``.  Default: ``1e-3``.
- ``absolute_tolerance`` - [in] Stop also when
  ``||r_k|| <= absolute_tolerance``.  Default: ``1e-30``.
- ``pivot_floor`` - [in] Floor on ``|D_{kk}|`` during the per-tile
  LDLT pivoting; keeps the preconditioner invertible on near-singular
  diagonal tiles.  Default: ``1e-12``.
- ``check_period`` - [in] Number of PCG iterations between host-side
  convergence polls.  Higher values reduce host syncs but may do up to
  ``check_period - 1`` extra iterations after convergence.  Default:
  ``4``.
- ``deterministic_mode`` - [in] When ``true``, repeated ``Solve`` calls on
  the same ``H`` and ``b`` return the same bits (same GPU, build and sizes):
  the dot products add their per-CTA sums in a fixed order, and scalar CSR
  input uses ``CUSPARSE_SPMV_CSR_ALG2`` for ``H p``.  Block (BSR) ``H p`` is
  fixed-order either way.  When ``false``, the faster atomic dot products
  and default SpMV algorithm are used.  Covers only the PCG solve; the
  minimizer's Hessian assembly still uses atomics.  Default: ``false``.
- ``hessian_product`` - [in] ``H p`` kernel of the PCG loop.
  ``kGeneric`` (default): cuSPARSE for CSR, the block SpMV for block
  storage.  ``kBundleAdjustment``: a deterministic kernel for
  bundle-adjustment Hessians (layout ``{{num_cameras, 6}, {num_points,
  3}}``, CSR or 3x3 block storage, sm_80 or newer) that reads each
  camera-point block once.  Limits: at most 1379 cameras and 524287
  points, and the GPU must support cooperative launches.  ``Analyze``
  falls back to ``kGeneric`` when the matrix does not fit and logs the
  reason.  Calls on one solver instance are stream-ordered; instances are
  independent.

BlockSparsePCGSolver
--------------------

Concrete implementation in `block_sparse_pcg_solver.h`.  Solves
``H x = b`` for symmetric positive-(semi-)definite ``H`` with the
standard preconditioned conjugate gradient recurrence (Saad,
*Iterative Methods for Sparse Linear Systems*, §9.2) and a
block-Jacobi preconditioner formed from the dense diagonal tiles of
``H``.  Each tile is factored independently with an in-shared-memory
LDLT.  ``H p`` uses the in-house BSR kernels for block storage, cuSPARSE
for scalar CSR, or the bundle-adjustment kernel under
``hessian_product = kBundleAdjustment``.

All scalar quantities (``alpha``, ``beta``, ``<p, q>``, ``<r, r>``,
``<r, z>``) live on the device for the whole inner loop.  Only the
residual norm is copied to the host, and only once every
``check_period`` iterations.

.. cpp:function:: BlockSparsePCGSolver(BlockSparsePCGOptions options = BlockSparsePCGOptions())

  :param ``options``: [in] Convergence / preconditioner-layout knobs.
    See ``BlockSparsePCGOptions``.
  :returns: Constructor has no return value.

``Analyze`` builds the SpMV plan, allocates the PCG vectors and derives the
block-Jacobi layout from ``problem.GetStateBatches()`` when the problem has
state batches (otherwise ``options.block_layout`` or ``options.block_size``
applies).  ``Factorize`` does nothing; every ``Solve`` rebuilds the
block-Jacobi factor from the stored matrix and runs up to
``options.max_iterations`` PCG iterations from ``x_0 = 0``.  The minimizers log
a warning with this backend under ``SequentialQuadraticMinimizer``, whose
interior point needs exact steps.

.. cpp:function:: int BlockSparsePCGSolver::LastIterations() const

  :returns: Number of PCG iterations consumed by the most recent
    ``Solve`` call.  Useful for convergence diagnostics.

BlockSparseCholeskySolver
-------------------------

Concrete implementation in `block_sparse_cholesky_solver.h`, the default
backend (``SparseLinearSolverType::BlockSparseCholesky``) and the solver of the
reduced system of ``LinearSystemType::SchurComplement``. A supernodal sparse
Cholesky factorization ``P A Pᵀ = L Lᵀ`` on the GPU without external
dependencies: ``Analyze`` analyzes the pattern once (fill-reducing
ordering, supernodes cut into panels of at most 64 columns, a level
schedule).  The factorization is fused with the first solve after
``Factorize``: one level-scheduled program factors and forward-substitutes,
then back-substitutes.  Later solves with the same factorization run the
forward and back substitution alone.  Nothing is read back to the host unless
safety checks are on. Levels with many small
panels (batches of small subproblems) factor them one warp per panel. The
design is described in :doc:`../linear_solvers`.

A pivot within ``1e-5`` of its original diagonal entry (relative) is a rank
deficiency, such as a free gauge under Gauss-Newton: its unknown is fixed at
zero, which solves a consistent semidefinite system. A clearly negative or
non-finite pivot is a failure.

.. cpp:function:: BlockSparseCholeskySolver::BlockSparseCholeskySolver(bool safety_checks = true)

  :param ``safety_checks``: [in] Read back the pivot-failure flag after each
    factorization (one stream synchronization): the first ``Solve`` after
    ``Factorize`` then returns ``false`` when a pivot is clearly negative or
    non-finite.  Without it the result is non-finite instead.

``Analyze`` accepts scalar CSR only (``problem`` is not used) and throws
``std::runtime_error`` when the factor or its update maps would exceed
:math:`2^{31}` entries.

cuDSSLinearSolverOptions
------------------------

Struct fields:

- `nthreads` - [in] Host thread count for cuDSS host-side stages.
- `threading_lib_path` - [in] Optional threading runtime path for multi-threaded
  host processing. Empty string disables multi-threading.

cuDSSLinearSolver
-----------------

Concrete implementation in `cudss_sparse_linear_solver.h`.

.. cpp:function:: cuDSSLinearSolver(cuDSSLinearSolverOptions options = cuDSSLinearSolverOptions())

  :param ``options``: [in] Threading of the cuDSS host-side stages.
  :returns: Constructor has no return value.

``Analyze`` runs the cuDSS analysis phase (reordering, symbolic
factorization) of a scalar CSR pattern, ``Factorize`` the numeric
factorization and ``Solve`` the substitutions.  The cuDSS handle is created on
the first ``Analyze`` with its stream.

DenseLDLTSolver
---------------

Concrete implementation in `dense_linear_solver.h`.

Densifies the matrix (``MatrixStorage`` is the dense matrix; the entry map
places each CSR or BSR value) and computes a CUDA pivoted LDLT factorization
``P^T A P = L D L^T`` in ``Factorize``; ``Solve`` substitutes in the permuted
system.  Handles symmetric indefinite matrices too.  With safety checks on, a
singular pivot fails ``Factorize`` and a zero diagonal fails ``Solve``.

DenseCholeskySolver
-------------------

Concrete implementation in `dense_cholesky_solver.h`. Uses the cuSOLVER
``cusolverDnSpotrf`` / ``cusolverDnSpotrs`` routines (Cholesky factorization
``A = L L^T``). Requires the input matrix to be symmetric positive-definite.

Densifies the matrix like ``DenseLDLTSolver``; ``Factorize`` runs
``cusolverDnSpotrf``, ``Solve`` ``cusolverDnSpotrs``.  With safety checks on,
``Factorize`` fails when the matrix is not positive definite (``devInfo > 0``).

DenseQRSolver
-------------

Concrete implementation in `dense_qr_solver.h`. Uses the cuSOLVER
``cusolverDnSgeqrf`` / ``cusolverDnSormqr`` routines for QR factorization
(``A = Q R``) followed by a cuBLAS ``cublasStrsm`` upper-triangular solve.
Works for any non-singular square matrix (not limited to SPD).

Densifies the matrix like ``DenseLDLTSolver``; ``Factorize`` runs
``cusolverDnSgeqrf``, ``Solve`` applies ``Q^T`` (``cusolverDnSormqr``) and
solves ``R x = Q^T b`` (``cublasStrsm``).  With safety checks on, a singular
``R`` fails ``Factorize``.

Factory
-------

Function in `sparse_linear_solver.h`:

.. cpp:function:: SparseLinearSolverPtr CreateSparseLinearSolver(SparseLinearSolverType type, const SparseLinearSolverConfig& config)

  :param ``type``: [in] Backend type to instantiate.
  :param ``config``: [in] Backend-specific configuration blob.
  :returns: [out] Heap-allocated solver instance.

BlockTridiagonalSolver
----------------------

Header: :code:`cunls/linear_solver/block_tridiagonal_solver.h`

Direct solver selected by ``SparseLinearSolverType::BlockTridiagonal``.  The ordering
comes from the problem: ``Problem::SetStateStages`` gives every state a stage (time
index) and ``Problem::SetProblemPartition`` the subproblem.  Within a subproblem the
unknowns of stage :math:`k` form one block; factors may only couple the same or
adjacent stages, so each subproblem's matrix is block tridiagonal.  ``Analyze``
checks this and fails (``false``, with a logged error) otherwise.

The first ``Solve`` after ``Factorize`` runs the block Cholesky (the Riccati
recursion of LQR) per subproblem fused with the forward and back substitution;
later solves with the same factorization substitute only.  One warp per
subproblem, blocks in shared memory, :math:`O(K m^3)` work for :math:`K` stages
of at most :math:`m \le 32` unknowns.  A non-positive pivot is counted on the
device and replaced by a tiny positive one; with safety checks enabled the
factoring solve reads the count back and fails, otherwise nothing is read back.
BSR patterns are not supported.

.. cpp:member:: static constexpr int BlockTridiagonalSolver::kMaxStageSize = 32

  Largest stage block size supported (one warp per subproblem).
