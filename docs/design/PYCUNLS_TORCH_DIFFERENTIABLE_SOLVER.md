# cuNLS as a differentiable PyTorch layer (`pycunls.torch`)

> **Competitor:** [Theseus](https://github.com/facebookresearch/theseus) (Meta AI): a PyTorch
> library for differentiable nonlinear least squares
> ([paper](https://arxiv.org/abs/2207.09442)). Section 10 compares the two.

| | |
|---|---|
| Branch | `dev/ak/differentiable-torch` (from `main` at `6fe0138`) |
| Commits | `fbf5599`, `6bc5840`, `4e6de36`, `d1b36df`, `0f38ef4`, `aaf7abf`, `02c7b93` |
| Size | 143 files, +6800 / −346 lines (C++ core ~1.2k, Python package ~2.9k, tests ~1.3k) |
| Hardware for all numbers | RTX PRO 5000 Blackwell (sm_120), PyTorch 2.14.1+cu130, Warp 1.20, CUDA 13; medians after warm-up on an idle machine |
| Status | Working and tested: 656 C++ tests and 426 Python tests pass. The open items are in section 11. |

This document is the hand-off for a developer joining the work. It covers:

- the problem and the task;
- what was built and the use cases it covers;
- what the API looks like, including how to write your own factors;
- how the implementation works;
- why it is fast.

---

## Contents

1. [The problem](#1-the-problem)
2. [The task (requirements)](#2-the-task-requirements)
3. [What was done (overview of changes)](#3-what-was-done)
4. [Use cases covered](#4-use-cases-covered)
5. [The API](#5-the-api)
6. [Custom factors](#6-custom-factors)
7. [How it works](#7-how-it-works)
8. [Why it is fast](#8-why-it-is-fast)
9. [Results](#9-results)
10. [Comparison with Theseus](#10-comparison-with-theseus)
11. [Limitations and open items](#11-limitations-and-open-items)
12. [Code map, tests, how to reproduce](#12-code-map-tests-how-to-reproduce)

---

## 1. The problem

cuNLS solves large batches of nonlinear least-squares problems on the GPU:

    x* = argmin_x  ½ Σᵢ ρ(‖wᵢ rᵢ(x; θ)‖²)

- x are manifold states: vectors, SO(3), SE(3), articulated robots.
- rᵢ are factor residuals with analytic Jacobians.
- wᵢ are weights and ρ is a robust loss.
- θ is everything the residuals read besides x: measurements, targets, weights, the parameters
  of a learned model.

The goal is to use such a solve as a **layer inside a PyTorch model**: `x* = solve(θ)` in the
forward pass, and `dL/dθ` for any loss `L(x*)` in the backward pass. Two kinds of models need
this:

- **Pattern 1, the network predicts factor inputs** ("predict, then optimize"). A network
  outputs measurements, targets, corrections or per-residual weights (confidences), and the
  solver turns them into a geometrically consistent answer. Training needs `dL/d(factor data)`
  and `dL/d(weights)`. Examples: learned correspondence weighting for registration, learned
  uncertainty for SLAM / bundle adjustment, learned IK targets.
- **Pattern 2, the network is inside a factor.** A residual contains a learned model, such as
  a dynamics correction in model-predictive control or a learned measurement model. Training
  needs `dL/d(module parameters)` through the solve.

What makes this hard:

1. **Unrolling the solver is the wrong tool.** Backpropagating through every LM iteration
   costs memory and time in proportion to the iterations, and it depends on the iteration
   path. Implicit differentiation at the optimum costs one extra linear solve with the
   solver's own system, whatever the number of iterations.
2. **The gradient has to be correct, not just plausible.** The textbook gradient is
   `r̄ = −Jλ`, then `dL/dθ = r̄ · ∂r/∂θ`. It drops the term through the Jacobians, which is
   zero only at zero residual. In practice the residual is rarely zero:
   - with conflicting costs (an MPC with unreachable goals), that simplified gradient was
     4.5–5.4× off;
   - for weights it is exactly 2× off;
   - with robust losses the weights ρ' change with θ.
3. **Batches whose structure differs.** Real data is ragged: a different number of
   correspondences per scene, a different horizon per drone, different factor graphs per
   sample. One batch must hold all of them and still be one GPU solve, with no per-instance
   Python loop and no full re-setup each step.
4. **PyTorch integration has sharp edges.** Several things have to cooperate:
   - autograd and `torch.compile`;
   - CUDA graphs and PyTorch's caching allocator on streams;
   - user-written residuals in PyTorch that the C++ solver must call during its iterations.
5. **Performance.** The point of cuNLS is speed. The layer must not lose it to Python
   overhead, recompilation, host synchronization or re-analysis of the sparse system.

---

## 2. The task (requirements)

These are the requirements the work was done against, as agreed during the work:

| # | Requirement | Status |
|---|---|---|
| R1 | A cuNLS solve as an idiomatic PyTorch layer (`nn.Module`); problems built from tensors in `forward`, gradients through autograd | done |
| R2 | **Pattern 1** (the network predicts factor inputs) and **pattern 2** (the network inside a factor), each with its own example | done: `learned_registration.py`, `neural_dynamics_mpc.py` |
| R3 | Both patterns work with **built-in** (C++) and **user-defined** (PyTorch) factors, and the examples show both | done: `--factor builtin\|custom`, `--dynamics hybrid\|torch` |
| R4 | **One API** for a batch of a single structure and for structures that change across the batch | done: per-instance counts plus `Problem.batch` |
| R5 | Data gradients for the built-in priors and betweens (and geometry factors) | done: 10 built-ins |
| R6 | Kinematics (articulated robots) with data gradients | done: `pt.Articulation`, `LinkPosition`, `LinkOrientation`, `LinkPose`, `Posture` |
| R7 | **Exact** gradients under robust losses, including the term through the Jacobian | done: one unified objective (section 7.3) |
| R8 | Constraints and bounds (augmented Lagrangian) | done: gradients through the AL rows |
| R9 | Performance first: nothing allocated, recompiled or re-analyzed per step for a known structure; cheap new structures | done (section 8) |
| R10 | Clean architecture: differentiation separate from the minimizers; no redundant code | done (section 7) |
| — | IMU data gradients, a second-order Hessian, mixed precision | out of scope (section 11) |

---

## 3. What was done

### 3.1 C++ library

| Change | Where | Why |
|---|---|---|
| **`SolutionGradient`**, a standalone backward pass | `cunls/minimizer/backward/solution_gradient.{h,cu}`, `backward.h` | Implicit differentiation as its own class, composed with any minimizer. It solves `(H + μ diag H) λ = x̄` with the minimizer's own linear system, then writes λ per state, `r̄` per residual batch, and the gradients of constant states |
| Internal hook `internal::LinearizeAtSolution` | `minimizer.{h,cu}`, `augmented_lagrangian_minimizer.{h,cu}` | The minimizers only expose "rebuild your system at x*". The AL version also holds active bounds (`HoldActiveBounds`). The old backward members inside the minimizers were removed |
| **Per-component Cholesky analysis** | `linear_solver/block_sparse_cholesky_analysis.{h,cpp}` | The batch is ordered per connected component (one subproblem = one component). Identical components share one analysis, copied with offsets. A new batch structure goes from 54 to 4 ms at 1024 instances |
| GPU entry-slot map for the block-tridiagonal solver | `linear_solver/block_tridiagonal_solver.cu` (`EntrySlotKernel`) | It was a host loop over 13M entries at 1024 drones |
| `CustomFactorBatch` can replay a registered CUDA graph | `python/src/py_factor_wrappers.{h,cpp}` | Once recorded, a PyTorch factor evaluation is launched from C++ with no Python on the solve path |
| Constraint pullbacks, residual-batch helpers | `factor/constraint_factor_batch.*`, `minimizer/problem/residual_batch.*` | `r̄` of constraint values; the minimizer folder split (`problem/`, `linearization/`, `backward/`, `ransac/`) |
| Articulation accessors | `state/articulation_topology.{h,cpp}` | Host copies of the joint layout and of the ancestor bitsets (`MovesLink`), for kinematic gradients |
| Partition diagnostic | `minimizer/problem_partition.cu` | The "factor connects different subproblems" error names the factor, its residual batch and both subproblems (section 11) |

### 3.2 Python bindings

- `pycunls.SolutionGradient(minimizer, damping=0.0)` with `initialize`, `backward`, and
  zero-copy DLPack views: `solution_cotangents(k)`, `residual_cotangents(i)`,
  `constant_state_gradients(k)`, `adjoints(k)`.
- `ArticulationTopology.joint_types` / `joint_q_start` / `joint_qd_start` / `ancestor_dofs()`.
- `ArticulationStateBatch.storage`, a zero-copy view of the batch's memory.
- `FactorBatch.evaluate_items` (a built-in evaluated on raw device pointers, so a hybrid can
  run its C++ base inside a PyTorch evaluation) and `CustomFactorBatch.register_graph` /
  `clear_graphs` (C++ replays a recorded CUDA graph instead of calling Python). The existing
  `loss.evaluate` gives ρ, ρ', ρ'' on the device.

### 3.3 The new Python package `pycunls.torch`

About 2,900 lines in 8 modules (section 12):

- the problem builder;
- structure caching;
- PyTorch factor evaluation inside the solve;
- the gradient map;
- state types (including articulations);
- the built-in factor wrappers with PyTorch reference residuals;
- Lie-group helpers.

### 3.4 Examples, benchmark, docs, tests

- `python/examples/learned_registration.py` (pattern 1).
- `python/examples/neural_dynamics_mpc.py` (pattern 2).
- `python/benchmarks/torch_layer_benchmark.py`.
- `docs/sphinx/differentiation.rst` (user docs); `cunls/*/AGENTS.md` updated.
- Tests:
  - `tests/backward_test.cpp`;
  - `python/tests/test_torch_solver.py` (43 tests);
  - `python/tests/test_torch_kinematics.py` (11 tests).

---

## 4. Use cases covered

| Scenario | How | Gradient quality |
|---|---|---|
| The network predicts **data** of a built-in factor (targets, measurements, points) | `p.add_factor(pt.SE3Prior(), x, target=net(...))` | exact up to the Gauss-Newton H (section 7.3) |
| The network predicts **weights / confidences** of any factor | `weight=net(...)`, also for built-ins without a PyTorch reference | same |
| The network predicts data of a **custom PyTorch factor** | `pt.Factor` subclass; data are tensors | same |
| A **network inside a residual** (custom factor) | `pt.Factor` with submodules; its parameters train | same |
| A **hybrid**: C++ built-in rows plus learned PyTorch correction rows | `pt.Factor` with `base = pt.Builtin(...)`, `rows = slice(...)` | same |
| **Robust losses** (Cauchy, Huber, ...) on any of the above | `loss=pycunls.CauchyLossFunctionBatch(...)` | same: ρ'' included |
| **Fixed states** whose values come from the network (a start pose, a fixed landmark) | `add_state(..., init=net(...), fixed=0)` | through the residual values (first order) |
| **Bounds and constraints** | `bounds=(lo, hi)`, `p.add_constraint(...)` | through the AL rows (KKT up to O(1/penalty)); active bounds have zero sensitivity |
| **Articulated robots** (IK with learned targets, posture priors) | `pt.Articulation(topology)` with `pt.LinkPose` and the other kinematic factors | exact up to the Gauss-Newton H |
| **Ragged batches**: a per-instance number of factors or states | `count=` / `add_state(kind, counts)` with a `[B]` tensor | same as uniform |
| **Different factor graphs per instance** | `pt.Problem.batch([p1, p2, ...])` (also a `collate_fn`) | same |
| Trajectory problems | `linear_solver="BlockTridiagonal"` | — |
| Real-time / CUDA-graph training steps | `pt.Solver(iterations=10)` (fixed budget, no read-back) | — |
| `torch.compile` of the surrounding model | the solver is a graph break; residuals are compiled separately | — |

Not covered: gradients with respect to the initial guess of free states (the solution does
not depend on it), the structure itself, or solver options.

---

## 5. The API

### 5.1 Minimal example

```python
import torch
import pycunls.torch as pt

class Dynamics(pt.Factor):                      # an nn.Module: its parameters train
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(4, 2)

    def residual(self, x0: pt.Vector(2), u: pt.Vector(2), x1: pt.Vector(2), dt: pt.Data()):
        return x1 - x0 - dt[:, None] * self.net(torch.cat([x0, u], -1))

class Planner(torch.nn.Module):
    def __init__(self, N=20):
        super().__init__()
        self.N = N
        self.dynamics = Dynamics()              # factors are created ONCE (submodules)
        self.solver = pt.Solver(iterations=10)  # no parameters; caches per structure

    def forward(self, x0, goal):                # [B, 2], [B, 2]
        p = pt.Problem(batch_size=x0.shape[0])  # rebuilt every forward: it is data
        x = p.add_state(pt.Vector(2), self.N + 1, init=x0[:, None], fixed=0)
        u = p.add_state(pt.Vector(2), self.N)
        p.add_factor(self.dynamics, x[:-1], u, x[1:], dt=0.1)
        p.add_factor(pt.VectorPrior(), x[-1], target=goal[:, None], weight=10.0)
        return self.solver(p)[u]                # [B, N, 2], differentiable

loss = cost(Planner()(x0, goal)); loss.backward()   # -> Dynamics.net, and x0 / goal if they require grad
```

Three design decisions show in this snippet:

1. **A problem is data.** It is built from tensors inside `forward`, like a batch of graphs in
   a GNN library. Gradients follow autograd back to whatever it was built from. There are no
   string-named inputs and no "declare once, then feed" step.
2. **The solver is a module with no parameters.** It holds the configuration and a cache of
   everything that depends only on the problem's **structure**: counts, connections, fixed
   masks, factor identities and item shapes, never values. Repeating a structure costs only
   the solve.
3. **Factors with parameters are the user's submodules.** The solver never owns them, so
   `model.parameters()`, `state_dict` and optimizers work as usual.

### 5.2 Building problems

| Call | Meaning |
|---|---|
| `pt.Problem(batch_size=None)` | One instance (`None`) or B instances |
| `add_state(kind, count, *, init=None, fixed=None, bounds=None, name=None) -> States` | `count` states per instance: an int or a `[B]` tensor. `init` broadcasts to `[count, *shape]` (batched: `[B, max_count, *shape]`, padded). `fixed`: an index, list, slice or bool mask, applied per instance. `bounds=(lo, hi)` for vectors. `name` matches sets across `Problem.batch` |
| `States[...]` | Tensor-like slicing **per instance**: `x[:-1]`, `x[1:]`, `x[0]`, `x[-1]`, `x[[0, 3]]`. With per-instance counts, `x[-1]` is each instance's own last state |
| `add_factor(factor, *states, weight=None, loss=None, count=None, **data)` | n factors per instance; n is the most states a slot connects, else `count`, else the data's leading dimension. A slot with one state broadcasts. Data are passed by the factor's own names, as `[n, *item]` (batched `[B, n, *item]`); size-1 dimensions broadcast. `weight` is a number or `[n]` / `[B, n]`, and differentiable |
| `add_constraint(factor, *states, kind="equality"\|"inequality", scale=1.0, **data)` | `scale·r = 0` or `scale·r ≤ 0` per residual row; the problem is then solved by the augmented Lagrangian |
| `pt.Problem.batch(problems)` | Joins problems of any structures into one batch (usable as a `DataLoader` `collate_fn`) |

**Kinds of state:**

- `pt.SE3` (values `[4, 4]`), `pt.SO3` (`[3, 3]`), `pt.Vector(d)`;
- `pt.Articulation(topology, limits=True)`, whose values are `joint_q` and whose joint limits
  become bounds.

### 5.3 One API for uniform and ragged batches

The same model code runs for one structure and for structures that vary per instance:

```python
# Registration: K_b correspondences per scene b (counts: [B] tensor)
pose = prob.add_state(pt.SE3, 1)
prob.add_factor(pt.PointToPoint(), pose, target=p, source=q, weight=w, count=counts)
#   p, q: [B, K_max, 3] padded; rows past counts[b] are ignored

# MPC: a horizon per drone
N = horizons                                     # int or [B] tensor
pose = p.add_state(pt.SE3, N + 1, init=start[:, None], fixed=0)
thrust = p.add_state(pt.Vector(4), N)
p.add_factor(dyn, pose[:-1], ..., thrust, pose[1:], ...)   # per-instance slicing
p.add_factor(pt.SE3Prior(), pose[-1], target=goal[:, None])  # each drone's own last pose

# Completely different graphs
batch = pt.Problem.batch([make_problem(sample) for sample in samples])
```

Either way, the batch becomes **one** cuNLS problem with one subproblem per instance, solved in
one call.

### 5.4 Solving and reading the solution

```python
solver = pt.Solver(method="lm",                  # or "gn"
                   iterations=10,                # fixed budget: no read-back, CUDA-graph capturable
                   linear_solver="BlockSparseCholesky",   # or "BlockTridiagonal" for trajectories
                   backward_damping=0.0,         # μ in (H + μ diag H) λ = x̄ (gauge freedoms)
                   compile=True,                 # torch.compile the PyTorch factors
                   record=True,                  # CUDA-graph the factor evaluations of reused structures
                   max_structures=8,             # LRU of set-up structures
                   **minimizer_options)          # max_num_iterations, cost_tolerance, ...
sol = solver(problem)
sol[x]               # [count, *shape], or [B, max_count, *shape] padded with zeros
sol.mask(x)          # [B, max_count] bool: the real rows
sol.flat(x), sol.counts(x), sol.instance_index(x), sol.split(x), sol.padded(x, fill)
solver.summary, solver.backward_summary, solver.num_structures
```

### 5.5 Built-in factors

| Factor | Residual | Differentiable data |
|---|---|---|
| `pt.SE3Prior()` | Log(target⁻¹ pose) | `target` |
| `pt.SE3Between()` | Log(delta a⁻¹ b) | `delta` |
| `pt.SO3Prior()`, `pt.SO3Between()` | the SO(3) analogues | `target`, `delta` |
| `pt.VectorPrior()`, `pt.VectorBetween()` | x − target, (b − a) − delta | `target`, `delta` |
| `pt.PointToPoint()`, `pt.PointToPlane()` | point registration | `target`, `source` (+ `normal`) |
| `pt.Reprojection()` (slots pose, point), `pt.PnP()` (slot pose) | normalized-image reprojection | `observation`; PnP also `point` |
| `pt.LinkPosition(topo)`, `pt.LinkOrientation(topo)`, `pt.LinkPose(topo)` | link frame vs target | `target`, `point` / `offset`, `row_weight` (`link`: an int index) |
| `pt.Posture(topo)` | joint_q vs target | `target`, `row_weight` |
| `pt.Builtin(cls, slots, data, **kwargs)` | **any** pycunls `FactorBatch` | weights only (data, too, once a reference residual is registered: section 6.4) |

The weights of every factor are differentiable.

---

## 6. Custom factors

### 6.1 A factor written in PyTorch

```python
class PointToPoint(pt.Factor):
    def residual(self, pose: pt.SE3, target: pt.Data(3), source: pt.Data(3)):
        return target - pt.mv(pose[:, :3, :3], source) - pose[:, :3, 3]
```

The **signature is the declaration**:

- **Arguments annotated with a state type** (`pt.SE3`, `pt.Vector(3)`, ...) are the slots, in
  order. `add_factor(f, a, b, ...)` binds states to them positionally.
- **The other arguments are data**, passed as `add_factor` keywords by name. A `pt.Data(*shape)`
  annotation declares the shape of one item, so a value broadcasts like a tensor (a number fills
  the whole item). Without it, data come per factor.
- **Everything arrives batched over factors.** States as `[n, *shape]` (an SE(3) is
  `[n, 4, 4]`), data as `[n, *item]`. The residual returns `[n, m]`.
- **Jacobians come from `torch.func`** through each state's own `x ⊞ δ` (the same retraction
  cuNLS uses), so they are consistent with the solver's manifold. The class attribute
  `jacobian = "auto" | "forward" | "reverse"` picks the mode. `"auto"` uses reverse mode when
  the residual has fewer rows than tangent columns.
- **It is an `nn.Module`.** Parameters, buffers and submodules work normally and receive
  gradients.

**Rules that matter:**

- Write per-item matrix products with `pt.mm` / `pt.mv`, not `@`. They fuse under
  `torch.compile` and avoid batched GEMM calls on tiny matrices.
- Use `pt.so3_log`, `pt.se3_exp` and the other Lie maps. They are float32-safe near the
  singularities, where naive formulas produce NaN gradients.
- **Create factor objects once**, as submodules in `__init__`. The factor identity is part of
  the structure key, so a new instance every forward means a new setup every call. The solver
  warns when this happens.

### 6.2 Network inside a factor (pattern 2)

```python
class TorchQuadrotor(pt.Factor):
    def __init__(self):
        super().__init__()
        self.net = mlp(64)                       # learned acceleration correction
    def residual(self, T0: pt.SE3, v0: pt.Vector(3), w0: pt.Vector(3), f: pt.Vector(4),
                 T1: pt.SE3, v1: pt.Vector(3), w1: pt.Vector(3), dt: pt.Data()):
        ...                                      # Euler step + self.net(...) on the velocity rows
        return torch.cat([r_pose, r_vel, r_rate], -1)
```

The gradient reaches `self.net`'s parameters through the solve (section 7.3).

### 6.3 Hybrid factors: C++ physics plus a learned correction

When a fast analytic C++ factor exists, keep it and add learned rows in PyTorch:

```python
class HybridQuadrotor(pt.Factor):
    base = pt.Builtin(pycunls.QuadrotorFactorBatch,
                      slots=("T0", "v0", "w0", "f", "T1", "v1", "w1"),
                      data=("dt",), parameters=quad)
    rows = slice(6, 9)                            # the velocity rows

    def __init__(self):
        super().__init__()
        self.net = mlp(64)

    def residual(self, v0, w0, f, dt):            # reads base slots BY NAME
        return -dt[:, None] * self.net(torch.cat([v0, w0, f], -1))
```

- **Forward:** the base C++ kernel evaluates the residual and Jacobian. Then the module's
  residual is **added** to rows `rows`, and its Jacobian is added to the columns of the slots
  it reads.
- **Backward:** PyTorch differentiates only the correction. The C++ factor supplies `r` and
  `J` for the base rows.
- **Speed:** a hybrid MPC is about 2× faster than writing the whole model in PyTorch (section 9).

### 6.4 Wrapping any C++ factor batch, and adding data gradients to it

```python
quad = pt.Builtin(pycunls.QuadrotorFactorBatch, slots=(...), data=("dt",), parameters=params)
p.add_factor(quad, pose[:-1], vel[:-1], rate[:-1], thrust, pose[1:], vel[1:], rate[1:], dt=0.05)
```

- **Weights:** a `pt.Builtin` gets weight gradients for free.
- **Data:** data gradients need a **reference residual**, the same function as the C++ kernel
  written in PyTorch, registered in `REFERENCE_RESIDUALS` (`_factors.py`) or returned by
  overriding `Builtin.reference()`. A test checks each reference against its kernel
  (`test_reference_residuals_match_the_cpp_kernels`).
- **The forward solve never uses the reference.** It only runs in the backward pass, so
  built-ins keep their analytic C++ speed in the solve.
- **Errors:** asking for the gradient of data that has no reference raises an error with three
  fixes: drop `requires_grad`, model the quantity as a fixed state, or write the factor as a
  `pt.Factor`.

For factors whose reference reads something other than plain state values, override
`reference_kinds` / `reference_states`. The kinematic factors do this to read the link pose
from the articulation cache (section 7.5).

---

## 7. How it works

### 7.1 The forward pass

```
model.forward
  └─ Problem.add_state / add_factor          (Python bookkeeping; tensors kept by reference)
  └─ solver(problem)                          (@torch.compiler.disable: one graph break)
       ├─ key = problem.structure_key()       (counts, connections, fixed masks, factor ids;
       │                                       never values)
       ├─ engine = LRU[key] or _Engine(Structure(problem))       (setup once per structure)
       └─ pycunls::solve  (torch.library custom op over flat tensors = problem.values())
            on the solver stream (fork/join with PyTorch's current stream by events):
            ├─ Structure.load(values)        copy values into persistent cuNLS buffers
            ├─ minimizer.initialize(...)     first use only: Cholesky analysis, buffers
            └─ minimizer.minimize(...)       LM/GN iterations on the GPU; each PyTorch factor
                                             is a CustomFactorBatch whose evaluate() callback
                                             runs the compiled residual+Jacobian, or, once
                                             recorded, C++ replays its CUDA graph (no Python)
       └─ Solution  (made on the caller's stream after the join)
```

**Problem layout** (`_problem.py`):

- A state or factor set is a list of **segments**: runs of instances with per-instance counts,
  values padded to the largest count.
- Per-instance indices (`x[:-1]` for each instance's own count) are computed once per distinct
  count combination and cached.
- Rows of counts are encoded as one int64, so finding unique combinations is a 1-D unique
  rather than a lexicographic sort (9.1 → 3.4 ms at 4096 drones).
- Flattening padded values uses host-computed index rows, not boolean masks. Boolean masks
  would make PyTorch synchronize with the device.

**Structure** (`_structure.py`):

- One cuNLS `Problem` with **persistent buffers** for states, data and weights.
- `load` copies the step's values into them, so the cuNLS objects and the recorded graphs
  stay valid across steps.
- The structure keeps no values of its own.

### 7.2 PyTorch factors inside the C++ solve

`TorchFactorBatch` (`_evaluation.py`) is a `CustomFactorBatch`. When cuNLS needs residuals and
Jacobians at a **call site** (a given set of output buffers, state pointers and item ids):

1. A Warp kernel gathers the read slots' states from cuNLS's state pointers into PyTorch
   tensors.
2. The site's data rows are selected.
3. `Linearizer.linearize` runs: `torch.func` Jacobians of `r(x ⊞ δ)` at δ = 0, with one JVP
   per tangent column (forward mode) or one VJP per row (reverse mode), vmapped and compiled.
4. Hybrids get the C++ base evaluated first, then the correction added.

Once a structure is reused, each call site's work is **recorded as a CUDA graph** and
registered with C++. Later iterations launch the graph directly, with no Python on the solve
path. Inside a user's own CUDA-graph capture, the evaluation runs in place, so it becomes part
of the user's graph.

### 7.3 The backward pass: the math

At the solution, the gradient of the cost vanishes:

    ∇F(x*, θ) = Σᵢ ρ'(sᵢ) J̃ᵢᵀ R̃ᵢ = 0,       R̃ = w r,  J̃ = w J,  s = ‖R̃‖²

By the implicit function theorem, for a loss L(x*) and any input θ:

    λ = H⁻¹ dL/dx*                          (one linear solve, H = the solve's Gauss-Newton matrix)
    dL/dθ = −λᵀ ∂(∇F)/∂θ
          = ∂/∂θ [ −Σᵢ ρ'(sᵢ(θ)) · (J̃ᵢ(θ) λᵢ) · R̃ᵢ(θ) ]          (λ held constant)

**One scalar objective per factor set** gives the gradient of every input exactly, up to the
Gauss-Newton H. It covers:

- **the residual values:** the classic `r̄ · ∂r/∂θ` term;
- **the Jacobians:** `J̃λ` is a JVP along λ, so its θ-dependence is captured. This term is
  zero only at zero residual. Without it the MPC gradient was 4.5–5.4× off at unreachable
  goals;
- **the weights:** `R̃ = w r` and `J̃ = w J` both depend on w. Their sum is `2 r̄·r`, which is
  why a values-only gradient is exactly 2× off for weights;
- **the robust loss:** `ρ'(s(θ))` varies through `ρ''`, which is evaluated by the C++ loss at
  the solution. Earlier revisions froze the robust weights, which is inexact.

What stays approximate:

- H is Gauss-Newton: `Σ r ∂²r/∂x²` and the negative curvature of `ρ''` are dropped, as in
  the solve itself.
- Constraints are differentiated through their augmented-Lagrangian rows.
- Fixed states get only the values term.

The derivation is in `docs/sphinx/differentiation.rst`.

### 7.4 The backward pass: implementation

```
loss.backward()
  └─ pycunls::solve_backward (custom op), on the solver stream:
       1. x̄ → tangent rows (StateType.to_tangent: the VJP of x ⊞ δ) → SolutionCotangents(k)
       2. C++ SolutionGradient.Backward:
            LinearizeAtSolution (the minimizer rebuilds its system at x*; AL holds active bounds)
            → solve (H + μ diag H) λ = x̄ with the minimizer's own linear solver
              (column scaling and masks respected; per-subproblem status: singular rows zeroed)
            → scatter λ per state (Adjoints), r̄ per residual batch, constant-state gradients
       3. GradientMap.prepare: only where needed, C++ r / J for hybrids and for built-ins
          without a reference; ρ, ρ', ρ'' of robust losses
  └─ on the caller's stream: GradientMap(...)
       per factor set ONE compiled function: autograd of the objective of 7.3 with respect to
       (data, weights, module parameters), gathering λ per factor from the slots' adjoints
```

- **`GradientMap.plan`** decides per factor set what is differentiated: which data arrays,
  module parameters and weights. It also decides where `r` and `J` come from: the PyTorch
  module or reference, or the C++ kernel.
- **Unused inputs cost nothing.** Factor sets with nothing to differentiate are skipped.
- **Inputs without a gradient path fail early.** Data that need a gradient but have no
  reference raise an error before any work.
- **Gradients reach the user's tensors through autograd.** The custom op returns the gradients
  of the flat `problem.values()`. Broadcasts and joins of the user's tensors happened before
  the op, so autograd sums the gradients of shared tensors.
- **Free states get zero gradient** for their initial values.

### 7.5 Kinematics without forward kinematics in PyTorch

A link factor's residual depends on the link's world pose X(q), a forward-kinematics chain.
Instead of reimplementing forward kinematics in PyTorch:

- The **reference residual reads X from the articulation state's cache.** cuNLS already
  computes it, and it is zero-copy through `ArticulationStateBatch.storage`.
- **The tangent along λ** is the link twist `ξ = Σ_j A[link, j] · col_j · λ_j`. The motion
  columns `col_j` come from the cache, and the ancestor bitsets `A` (which joints move which
  link) from the topology.
- The link pose is then treated as a state perturbed by `X ⊞ ξ = X + se3_hat(ξ) X`, so the
  general objective of 7.3 applies unchanged.
- `pt.Articulation.plus` follows the joint types: scalar coordinates add, and BALL/FREE
  quaternions are left-multiplied by Exp(δ). `to_tangent` / `to_ambient` are derived from it.

### 7.6 Streams, autograd, compile, graphs

- **Streams.** The solver runs on cuNLS's own *blocking* stream, forked from PyTorch's
  current stream and joined back by events.
  - Every tensor handed back to PyTorch (solutions, gradients) is **created on the caller's
    stream after the join**. PyTorch's caching allocator then never hands out that memory on
    the solver stream while the caller still reads it.
  - A non-blocking stream raced with cuNLS work left on the legacy stream (an illegal memory
    access at 4096 scenes), so it was reverted.
- **Autograd.** `pycunls::solve` and `pycunls::solve_backward` are `torch.library` custom ops
  with fake (meta) implementations.
- **`torch.compile`.** `Solver.forward` is one graph break; the model around it compiles.
- **CUDA graphs.** With `iterations=` (a fixed budget, `real_time`: nothing read back), a
  training step whose structures are already set up can be captured whole. Setting up a new
  structure inside a capture raises an error with the fix.
- **No reference cycles.** Linearizers are closures and call sites do not hold their batch. A
  garbage-collector pass freeing a cycle during a user's capture once invalidated the capture.

---

## 8. Why it is fast

| Technique | Effect |
|---|---|
| **Implicit differentiation**, not unrolling | Backward = one linear solve with the solver's own matrix, independent of the iteration count; 10–45% of the forward |
| **Structure / value separation with an LRU of engines** | Repeating a structure costs only the solve: no allocation, no analysis, no recompilation. Building the Python problem: 0.4 ms (1024 drones) |
| **One batched GPU solve for the whole batch**, one subproblem per instance | No per-instance loops; per-subproblem convergence and status |
| **Per-component Cholesky analysis; identical components share it** (panels copied with offsets) | B instances of K distinct structures cost K small analyses plus linear bookkeeping. New structure at 1024 instances: 54 → 3.7 ms (4096: 233 → 15.7 ms). Numeric factorization unchanged (±0.4%) |
| **Built-ins stay C++ in the forward pass**; PyTorch references only run in the backward | Analytic, coalesced kernels inside the LM iterations |
| **Hybrid factors** | Keep the C++ model and learn only the correction: ~2× faster than a full PyTorch model at 4096 |
| **CUDA-graph replay of PyTorch factor evaluations from C++** | No Python per LM iteration once a structure repeats |
| **Compiled residual/Jacobian (`torch.func` + `torch.compile`)** and **one compiled gradient function per factor set** | Many tiny kernels fused; forward mode or reverse mode, whichever needs fewer passes |
| **Bucketed item counts** (8 per octave, ≤ 12.5% padding) | `torch.func` under `torch.compile` specializes the item count; without buckets a mixed full-PyTorch step took 8.2 s (now 17 ms of compile-free work) |
| **Per-function code objects** | `torch.compile`'s recompile limit counts per code object; shared closures had pushed the mixed backward to eager (14.5 → 4.5 ms) |
| **Compiled code keyed by factor, shared across structures** | A new batch structure recompiles nothing |
| **No host synchronization on the hot path** | Index-based flatten, 1-D unique of count rows, GPU entry-slot map, `real_time` backward; outputs on the caller's stream |
| **Only what is needed is differentiated** | The gradient plan skips factor sets and inputs without `requires_grad`; C++ re-evaluations only for hybrids and reference-less built-ins. The exact objective costs 0.1–1.0 ms per backward over the values-only term |

---

## 9. Results

### 9.1 Training results (both patterns)

| | Before training | After training | Training step |
|---|---|---|---|
| **Registration**, pattern 1, 1024 test scenes, 64–160 correspondences, 30% outliers, systematic target distortion | 14.1° / 467 mm (least squares); 2.2° / 31 mm (Cauchy) | **0.71° / 11 mm**, built-in or custom factor (better than the 2.1° / 30 mm of an oracle that knows the inliers, because the network also learns the distortion) | 6.9 ms built-in, 11.3 ms custom (512 scenes) |
| **MPC**, pattern 2, 1024 drones, 20 steps, final error flying the plan in a simulator with drag | 0.449 m | **0.092 m**, hybrid or PyTorch dynamics | 46.9 ms hybrid, 84.7 ms PyTorch |
| **MPC with mixed horizons** 10–20 (a new batch structure every step) | 0.449 / 0.371 m at 20 / 15 steps | **0.103 / 0.187 m** | 62.5 ms hybrid, 129 ms PyTorch |

### 9.2 Gradient accuracy

- **Closed forms (tests):** linear problems with built-in and PyTorch factors; weights; the
  Jacobian term (error 7e-7 with it, 1.8e-2 without); robust losses with ρ''; mixed batches
  equal to individual solves; every reference residual equal to its C++ kernel.
- **Kinematics:** IK gradients (position, orientation, posture targets) match central finite
  differences with a fixed and a floating base.

MPC directional derivative with respect to the MLP, against central finite differences (256
drones):

| Horizon | Finite differences | Values term only | Exact objective |
|---|---|---|---|
| 20 steps | −0.0087 | −0.0081 | −0.0084 |
| 15 steps | −0.0090 … −0.0096 | −0.0095 | −0.0082 |
| 10 steps (goal out of reach) | −0.0037 … −0.0044 | **−0.0241 (4.5–5.4× off)** | −0.0037 |

### 9.3 Speed

Quadrotor MPC benchmark (`python/benchmarks/torch_layer_benchmark.py`): 20 steps, 10 LM
iterations, BlockTridiagonal. Each cell is forward (problem building included) / backward.
"Mixed" draws a random horizon in [10, 20] per drone, so every step is a new structure, setup
included.

| Dynamics | 64 drones | 1024 | 4096 |
|---|---|---|---|
| uniform, built-in C++ | 3.58 / 1.11 ms | 10.4 / 1.60 | 40.8 / 4.82 |
| uniform, hybrid (C++ + MLP 64) | 4.37 / 2.00 | 12.4 / 2.60 | 48.2 / 8.22 |
| uniform, full PyTorch + MLP 64 | 5.29 / 2.07 | 21.3 / 3.49 | 99.1 / 13.0 |
| mixed, built-in | 8.03 / 1.22 | 18.0 / 1.70 | 56.6 / 4.04 |
| mixed, hybrid | 13.1 / 3.48 | 21.5 / 3.79 | 65.7 / 7.26 |
| mixed, full PyTorch | 18.1 / 3.34 | 30.7 / 3.48 | 109 / 10.8 |

---

## 10. Comparison with Theseus

[Theseus](https://github.com/facebookresearch/theseus) is the closest existing library: a
PyTorch framework for differentiable nonlinear least squares, with Gauss-Newton and
Levenberg-Marquardt solvers, Lie groups, and several backward modes. The backward modes are
unrolling, implicit, truncated, and direct loss minimization.

The table below compares design choices only. **No head-to-head benchmark has been run yet;**
doing one is a suggested next step.

| | Theseus | `pycunls.torch` |
|---|---|---|
| Where the solver runs | PyTorch tensor ops (Python loop over iterations); sparse linear solvers via extensions | cuNLS C++/CUDA: LM/GN, linear solvers and analytic built-in factors on the GPU; Python only to build the problem |
| Backward | Unroll, implicit, truncated, DLM | Implicit (one solve with the forward's own linear solver), including the Jacobian and robust-loss (ρ'') terms |
| Problem definition | Declare an objective of cost functions over named variables, then feed values in a dict | Build the problem from tensors in `forward`, like a GNN batch; no names to feed |
| Batches of different structures | One objective structure per layer, with values batched | Per-instance counts and joined graphs in one solve; Cholesky analysis shared across identical instances |
| Custom factors | Python cost functions (autodiff or user Jacobians) | `pt.Factor` (autodiff via `torch.func`, compiled, CUDA-graph replayed from C++) **plus** hybrids that add learned rows to a C++ factor |
| Built-in factors | Python | C++ with analytic Jacobians, including kinematics, IMU and quadrotor factors; PyTorch references only for the gradient |
| Constraints / bounds | Limited | Augmented Lagrangian with bounds and equality / inequality constraints |

---

## 11. Limitations and open items

**Known approximation:**

- **The Gauss-Newton H.** The second-order residual terms are dropped from H.
  - On strongly nonlinear problems with large residuals, the gradient is biased. Example: IK
    with conflicting targets, one component 0.038 vs 0.105 by finite differences.
  - Remedy, if ever needed: iterative refinement with Hessian-vector products.

**Open bug (rare, not reproduced):** "factor connects states of different subproblems"

- **Occurrence:** it was raised once in about 4,500 new-structure setups, in one of nine
  `neural_dynamics_mpc.py --mixed` runs.
- **Checks, all clean:**
  - table consistency over 120 random structures;
  - 0 failures in 8 reruns, and 0 in 6 reruns with a cold compile cache;
  - 0 failures in a 1,500-step stress run;
  - `compute-sanitizer` memcheck and racecheck: 0 errors.
- **Leading hypothesis:** a rare stream race.
- **What happens if it recurs:** the error now names the factor, its residual batch and both
  subproblem ids (`02c7b93`). That distinguishes a stale id array from a wrong Python layout.

**Out of scope for this work (recorded for later):**

- Cheaper new structures: about 5 ms of Python setup plus the C++ setup per new structure. A
  C++ cache per instance structure would make new mixes of known instances nearly free.
- Custom PyTorch factors that read articulation states (the building blocks exist, untested),
  and data gradients for `LinkFrameFactorBatch` and mimic joints.
- IMU data gradients.
- `AGENT_GUIDE.md`, README and agent-eval tasks for `pycunls.torch`.
- Stage-block storage for the block-tridiagonal solver (prototype: 39 → 28 ms at 4096 drones).
- Mixed precision.

---

## 12. Code map, tests, how to reproduce

### 12.1 Python package `python/pycunls/torch/`

| Module | Responsibility |
|---|---|
| `__init__.py` | Public API |
| `_problem.py` | `Problem`, segments with per-instance counts, `add_state` / `add_factor` / `add_constraint`, `Problem.batch`, `structure_key()`, `values()` |
| `_structure.py` | `Structure`: the cuNLS problem of one structure on persistent buffers; `load`, `solution`, raw-residual evaluation, slot lookups |
| `_solver.py` | `Solver` (module, structure LRU), `_Engine` (minimizer + `SolutionGradient`, fork/join), `Solution`, the custom ops |
| `_gradients.py` | `GradientMap`: `plan`, `prepare`, one compiled objective per factor set, constraint path |
| `_evaluation.py` | `Linearizer`, `_CallSite`, `TorchFactorBatch` (graph recording), `bucket`, `compiled` |
| `_factors.py` | `Factor`, `Data`, `Builtin`, named built-ins, kinematic factors, `REFERENCE_RESIDUALS` |
| `_states.py`, `_lie.py` | State types (`SE3`, `SO3`, `Vector`, `Articulation`), handles, Lie maps, `mm` / `mv` |

### 12.2 C++

- `cunls/minimizer/backward/`: `SolutionGradient`.
- `cunls/minimizer/{minimizer,augmented_lagrangian_minimizer}.*`: the `LinearizeAtSolution`
  hook.
- `cunls/linear_solver/block_sparse_cholesky_analysis.*`: the per-component analysis.
- Module notes: `cunls/minimizer/AGENTS.md` and `cunls/linear_solver/AGENTS.md`.

### 12.3 Tests

**C++** (656 pass):

- `tests/backward_test.cpp`: closed forms over every linear solver and column scaling, gauge,
  iteration cap, robust loss, bounds, KKT, adjoints;
- `CopiesShareTheAnalysisOfOne`;
- the partition diagnostic.

**Python** (426 pass):

- `test_torch_solver.py` (43 tests):
  - closed forms (data, weights, the Jacobian term, robust losses);
  - mixed batches against individual solves;
  - finite differences (nonlinear, SE(3), hybrid);
  - bounds and constraints;
  - reference residuals against their kernels;
  - compile and CUDA-graph capture;
  - errors.
- `test_torch_kinematics.py` (11 tests).

The 2 remaining Python failures come from the symlinked development install, not from the code.

### 12.4 Reproduce

```bash
./scripts/build_pycunls_in_docker.sh && ./scripts/test_pycunls_in_docker.sh ./dist
python -m pytest python/tests/test_torch_solver.py python/tests/test_torch_kinematics.py
python python/examples/learned_registration.py [--factor custom]                 # pattern 1
python python/examples/neural_dynamics_mpc.py [--dynamics torch] [--mixed 10]    # pattern 2
python python/benchmarks/torch_layer_benchmark.py --drones 4096
```
