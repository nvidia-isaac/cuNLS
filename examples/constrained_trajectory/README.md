# Constrained Trajectory Example

A batch of 256 differential-drive robots (`SE2DifferentialDriveFactorBatch`)
plans 40-step trajectories along straight paths that pass two disk obstacles
each, solved with `SequentialQuadraticMinimizer`
(`cunls/minimizer/constrained/sequential_quadratic_minimizer.h`) and, for comparison,
`AugmentedLagrangianMinimizer`. Every robot is its own subproblem
(`Problem::SetProblemPartition`).

| Part | Factor | Kind |
|---|---|---|
| dynamics | `SE2DifferentialDriveFactorBatch` in `ConstraintFactorBatch` | equality |
| obstacles | `SE2DiskClearanceFactorBatch` in `ConstraintFactorBatch` | inequality |
| wheel accelerations | `VectorBetweenFactorBatch<2>` rows in `ConstraintFactorBatch` | inequality |
| wheel speeds | `VectorStateBatch<2>::SetBounds` | bounds |
| tracking, effort | `SE2PriorFactorBatch`, `WeightedFactorBatch<PriorVectorFactorBatch<2>>` | objective |

Every pose starts at its robot's position: the solvers find the dynamics,
the detours and the speed profile. The example prints each solver's outcome,
largest constraint violation, objective and wall time (including the
structure setup of the first call), and fails unless SQP converges on every
robot with its constraints met. Both solvers run through the common
`cunls::Minimizer` interface.

```bash
./constrained_trajectory_example
```

Guide: [Constraints](../../docs/sphinx/constraints.rst) (Sequential quadratic programming).
