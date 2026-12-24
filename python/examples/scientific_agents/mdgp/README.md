# Solving Protein Molecular Distance Geometry (`MDGP.jl`) with cuNLS and Local Scientific Agents

**Technical Report & User Guide · cuNLS-MDGP Scientific Agent Harness**

The **Molecular Distance Geometry Problem (MDGP)** asks for the 3D atomic coordinates
$X = (x_1, \dots, x_N)^\top \in \mathbb{R}^{N \times 3}$ of a protein from noisy covalent, van der
Waals, and nuclear Overhauser effect (NOE) interatomic distance intervals $[l_{uv}, u_{uv}]$
together with partial dihedral torsion apertures and chiral signs. In their benchmark study,
Secchin, da Rocha, da Rosa, Liberti, and Lavor
([arXiv:2510.19970](https://arxiv.org/abs/2510.19970);
[`MDGP.jl`](https://github.com/leonardosecchin/MDGP.jl)) introduced a 30-protein solution-NMR
benchmark ($87 \le N \le 1{,}347$ backbone and $\mathrm{H}^{\mathrm{N}} / \mathrm{H}^{\alpha}$
atoms, up to $6{,}427$ distance restraints) and showed that discrete Branch-and-Prune (`MDjeep`)
times out at 2 hours on 11 of 30 instances, while their hybrid combinatorial-continuous Spectral
Projected Gradient solver (`MDGP.jl` Algorithm 3, 50 starts) leaves **all 6 large proteins
(502–1,347 atoms: `2VB5`, `1A66`, `1JCU`, `1AP8`, `1EZA`, `1AH2`) unsolved** at the official gate
($\mathrm{MDE} \le 10^{-3}$) and reaches strict high-precision feasibility
($\mathrm{LDE} \le 10^{-2}$ Å) on **only 1 of 30 proteins (`1HO7`, 3.3%)**.

This directory provides a self-contained, pure-Python + NVIDIA Warp **cuNLS** implementation
(`cunls_mdgp`) with zero Julia dependency, exact analytic CUDA Jacobians, a 7-tool scientific agent
harness, and a reproducible **disjoint synthetic + DAGGER LoRA post-training recipe** that turns a
compact local **3B-active MoE model**
([`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8))
into a high-precision protein structure solver that generalizes zero-shot across unseen NMR
benchmarks.

### Key Takeaways at a Glance

* **100% official solve rate across all 30/30 `MDGP.jl` proteins - including all 6/6 paper-unsolved
  large proteins (502–1,347 atoms):** Pairing batched sparse 3D Cartesian sequence-separation
  homotopy (`pycunls.LevenbergMarquardtMinimizer`) with exact coupled NeRF internal-torsion
  refinement (`pycunls.AugmentedLagrangianMinimizer` + `BlockSparseCholesky`) solves **30/30
  (100.0%)** benchmark proteins at the official `MDGP.jl` gate ($\mathrm{MDE} \le 10^{-3}$ with
  valid stereochemistry) in **`146.9 s` total (`0.22–25.0 s` per protein)** versus `24/30 (80.0%)`
  for `MDGP.jl` Algorithm 3 and `19/30 (63.3%)` for `MDjeep`, while lifting strict feasibility
  ($\mathrm{MDE} \le 10^{-4}$ and $\mathrm{LDE} \le 10^{-2}$ Å) from **`1/30 (3.3%)` in `MDGP.jl` to
  `27/30 (90.0%)` (`cuNLS` Fixed & Local `Nemotron-3-Nano + LoRA`) and `28/30 (93.3%)`
  (`Nemotron-3.5-Super-VL`)**.
* **Reproducible synthetic LoRA recipe (`0` external PDBs) more than doubles local 3B-active strict
  accuracy (`43.3% → 90.0%`):** Zero-shot local `NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` reaches
  `29/30 (96.7%)` official but only `13/30 (43.3%)` strict (`0/6` paper-unsolved) because it skips
  multi-scale Cartesian continuation and prematurely flips chiral signs. Fine-tuning a
  `1.87M`-parameter rank-16 LoRA adapter solely on procedural synthetic tertiary folds (`SYNTH_*`,
  70–1,350 atoms, held-out `val_loss: 0.2058 → 0.01105`) lifts local Nano to **`30/30 (100.0%)`
  official and `27/30 (90.0%)` strict** - even surpassing deterministic fixed homotopy on 1,067-atom
  `1AP8` ($\mathrm{LDE} = 1.12 \times 10^{-5}$ Å via 2-submission self-correction).
* **Strong zero-retraining generalization across two independent blind NMR benchmarks (`28` unseen
  proteins):** Evaluated completely frozen with **zero re-training or prompt changes**, the
  synthetic LoRA adapter lifts local `Nemotron-3-Nano` on **16 unseen All-Pairs VdW PDB proteins**
  ([arXiv:2508.09143](https://arxiv.org/abs/2508.09143), up to `20,301` $\binom{N}{2}$ restraints)
  from `62.5% → 93.8%` official (`68.7×` lower median `MDE`, `0% → 25.0%` strict vs. `0%` strict for
  12-hour CPU `iABP`/`iTBP` baselines), and on **8 unseen large RCSB NMR proteins (537–1,107
  atoms)** from **`75.0% → 100.0%` official and `12.5% → 75.0%` strict (`6.0×` lift, `17,910×` lower
  median `LDE`)**.

### Contents

1. [The Molecular Distance Geometry Problem and `MDGP.jl`
   Benchmark](#1-the-molecular-distance-geometry-problem-and-mdgpjl-benchmark)
2. [Dual-Manifold `cuNLS` Formulation](#2-dual-manifold-cunls-formulation)
3. [The `cuNLS-MDGP` Scientific Agent Harness and
   Quickstart](#3-the-cunls-mdgp-scientific-agent-harness-and-quickstart)
4. [Baseline Results on the 30-Protein `MDGP.jl`
   Benchmark](#4-baseline-results-on-the-30-protein-mdgpjl-benchmark)
5. [Disjoint Synthetic + DAGGER LoRA Recipe and Blind
   Generalization](#5-disjoint-synthetic--dagger-lora-recipe-and-blind-generalization)
6. [Trajectory Case Studies, Continuous-Manifold Boundary, and Open
   Questions](#6-trajectory-case-studies-continuous-manifold-boundary-and-open-questions)

---

## 1. The Molecular Distance Geometry Problem and `MDGP.jl` Benchmark

### 1.1 Physical Formulation: Distance Intervals, Torsion Apertures, and Chiral Signs

In solution-NMR protein structure determination, atoms $i \in \lbrace 0, \dots, N - 1\rbrace$
ordered along the Discrete Metric-Space DGP (DMDGP) backbone chain
($\mathrm{N}, \mathrm{C}^{\alpha}, \mathrm{C}, \mathrm{H}^{\mathrm{N}}, \mathrm{H}^{\alpha}$) are
anchored to three kinematic predecessors $(p_1(i), p_2(i), p_3(i))$ with known covalent bond lengths
$r_i = \lVert x_i - x_{p_1(i)} \rVert_2$ and planar bond angles $\theta_i \in (0, \pi)$. Each public
MDGP instance specifies:

1. **Sparse or dense distance restraint graph $\mathcal{E}$ ($M$ edges):** Lower and upper
   interatomic bounds $[l_{uv}, u_{uv}]$ ($0 \lt l_{uv} \le u_{uv} \le \infty$) combining exact
   covalent distances ($l_{uv} = u_{uv}$), van der Waals steric lower bounds ($u_{uv} = \infty$),
   and noisy short- and long-range NOE intervals ($l_{uv} \lt u_{uv} \lt \infty$).
2. **Dihedral torsion apertures and partial chiral signs ($i \ge 3$):** For the 4-atom dihedral
   $\omega_i = \mathrm{dihedral}(x_{p_3(i)}, x_{p_2(i)}, x_{p_1(i)}, x_i) \in (-\pi, \pi]$, each
   atom provides an aperture center $c_i \in [0, 180^\circ]$, half-width $w_i \ge 0$, and sign
   $s_i \in \lbrace -1, 0, +1\rbrace$:
   * **Assigned sign ($s_i = \pm 1$):** $\omega_i$ belongs to the single circular arc
     $s_i [c_i - w_i, c_i + w_i]$.
   * **Unassigned / ambiguous sign ($s_i = 0$):** Only
     $\vert \omega_i \vert \in [\max(c_i - w_i, 0), \min(c_i + w_i, 180^\circ)]$ is known (typical
     of achiral NOE magnitude restraints), inducing discrete $\pm 1$ mirror-image chirality branches
     along the backbone.

### 1.2 Grading Metrics and Benchmark Gates

For any candidate conformation $X \in \mathbb{R}^{N \times 3}$ with pairwise Euclidean distances
$d_{uv}(X) = \lVert x_u - x_v \rVert_2$, `cunls_mdgp/kinematics.py` evaluates exact `float64`
stereochemistry alongside the two standard `MDGP.jl` metrics - **Mean Distance Error (`MDE`,
dimensionless relative error)** and **Largest Distance Error (`LDE`, worst single-edge violation in
Å)**:

$$
\mathrm{MDE}(X) = \frac{1}{M} \sum_{(u,v) \in \mathcal{E}} \left[ \frac{\max(l_{uv} - d_{uv}(X), \thinspace 0)}{l_{uv}} + \mathbf{1}[u_{uv} \lt \infty]\thinspace \frac{\max(d_{uv}(X) - u_{uv}, \thinspace 0)}{u_{uv}} \right],
$$

$$
\mathrm{LDE}(X) = \max_{(u,v) \in \mathcal{E}} \max\bigl(l_{uv} - d_{uv}(X), \thinspace \mathbf{1}[u_{uv} \lt \infty]\thinspace (d_{uv}(X) - u_{uv}), \thinspace 0\bigr).
$$

Every episode is graded against two explicit-submission gates (requiring an explicit
`submit_conformation` call and valid stereochemistry: covalent bond drift $\le 10^{-3}$ Å, torsion
aperture excess $\le 0.5^\circ$, and zero assigned-sign chirality flips):

| Evaluation Gate | Criterion | Physical Meaning |
| --- | --- | --- |
| **Official `MDGP.jl` Pass** (`official_pass`) | Valid stereochemistry and $\mathrm{MDE} \le 10^{-3}$ | Matches the Secchin et al. ([arXiv:2510.19970](https://arxiv.org/abs/2510.19970)) Table 1 feasibility criterion |
| **Strict High-Precision Pass** (`strict_pass`) | Valid stereochemistry, $\mathrm{MDE} \le 10^{-4}$, and $\mathrm{LDE} \le 10^{-2}$ Å | Every single covalent, VdW, and long-range NOE restraint satisfied within $0.01$ Å |

> **Zero threshold leakage:** Neither `official_pass`, `strict_pass`, nor the numerical cutoffs
> $10^{-3}$, $10^{-4}$, or $10^{-2}$ are ever exposed to the agent prompt, observation tools, or
> candidate ranking ledger (`tests/test_mdgp.py`).

### 1.3 Why Classical Branch-and-Prune and First-Order SPG Stall Above 500 Atoms

Discrete interval Branch-and-Prune (`MDjeep`) explores an exponential binary/discretized torsion
tree and times out at $7{,}200\text{ s}$ on 11 of the 30 `MDGP.jl` proteins. First-order Spectral
Projected Gradient (`MDGP.jl` Algorithm 3) optimizes smooth distance penalties from 50 constructive
starts, but suffers from severe ill-conditioning where stiff covalent bonds
($l_{uv} = u_{uv} \approx 1.0\text{-}1.5$ Å) compete with long-range tertiary NOEs: on all 6
proteins with $N \ge 502$ atoms (`2VB5`, `1A66`, `1JCU`, `1AP8`, `1EZA`, `1AH2`), `MDGP.jl` stalls
in kinetically trapped folds with $\mathrm{MDE} \gt 10^{-3}$ and
$\mathrm{LDE} \in [4.59 \times 10^{-2}, 8.41 \times 10^{-2}]$ Å.

---

## 2. Dual-Manifold `cuNLS` Formulation

Optimizing MDGP in **3D Cartesian coordinates alone** smoothly untangles global fold topology via
sequence-separation continuation, whereas optimizing in **Natural Extension Reference Frame (NeRF)
internal torsions alone** enforces exact machine-precision covalent geometry and box-bounded torsion
intervals at the cost of strong lever-arm nonlinearity far from the folded basin.
`cunls_mdgp/gpu_solver.py` unifies both representations on the GPU:

<p align="center">
  <img src="assets/cunls_mdgp_architecture.png" alt="cuNLS-MDGP Dual-Manifold Scientific Agent Architecture" width="100%">
</p>

**Figure 1.** Architecture of the **`cuNLS-MDGP`** framework. Public distance-interval and
torsion-aperture graphs undergo exact 4-atom rigid-pocket parity deduction
(`cunls_mdgp/kinematics.py`), then enter a 7-tool scientific hypothesis loop backed by **Stage A**
batched 3D Cartesian sequence-separation homotopy (`pycunls.LevenbergMarquardtMinimizer`) and
**Stage B** coupled box-bounded NeRF internal-torsion refinement
(`pycunls.AugmentedLagrangianMinimizer` + `BlockSparseCholesky`), followed by native `float64`
grading.

### 2.1 Exact 4-Clique Rigid-Pocket Parity Deduction

Whenever an atom $i \ge 3$ has zero torsion aperture width ($w_i = 0$, such as planar peptide bonds
$\omega \approx 180^\circ$ or rigid $\mathrm{H}^{\alpha}$ impropers) and shares a 4-clique distance
restraint with its immediate kinematic predecessors, its sign $s_i \in \lbrace -1, +1\rbrace$ is
uniquely determined by local Euclidean triangle/tetrahedron parity (`apply_deduced_rigid_signs` and
`enforce_rigid_pocket_signs` in `cunls_mdgp/kinematics.py`). Locking these deterministic rigid signs
upfront eliminates spurious local chirality inversions before continuous optimization begins.

### 2.2 Stage A: Batched Sparse 3D Cartesian Sequence-Separation Homotopy

Across $B \in [4, 128]$ conformations packed into a single partitioned `pycunls.Problem` over
`pycunls.VectorStateBatch3` (fixing base atoms $\lbrace 0, 1, 2\rbrace$ via `const_ids` per
subproblem to remove the 6-DOF $\mathrm{SE}(3)$ gauge freedom), Stage A solves a continuation
schedule over maximum sequence separation $\Delta_{\max} \in \lbrace 8, 24, 60, \infty\rbrace$ with
`pycunls.LevenbergMarquardtMinimizer`:

* **2-Atom Distance Interval `pycunls.warp.WarpFactorBatch`:** Smooth relative hinge residual on
  active edges $\vert u - v \vert \le \Delta_{\max}$ with exact 6-column analytic Jacobian.
* **4-Atom Blondel–Karplus Dihedral `pycunls.warp.WarpFactorBatch`:** Evaluates signed circular arc
  residuals ($s_i \ne 0$) and $\cos\omega_i$ magnitude-aperture residuals ($s_i = 0$) across all
  $B(N - 3)$ quadruples simultaneously without $\arccos$ singularities.

### 2.3 Stage B: Exact Coupled NeRF Internal-Torsion Refinement

Projecting the top `k` Cartesian candidates onto the exact `float64` NeRF kinematic tree restricts
optimization to the $D_{\mathrm{var}} \le N - 3$ variable torsions ($w_k \gt 0$), parameterized by
box-bounded offsets $\delta_k \in [-w_k, +w_k]$ (`pycunls.VectorStateBatch` `set_bounds`) and solved
jointly via `pycunls.AugmentedLagrangianMinimizer` with `BlockSparseCholesky`:

* **Forward Lever-Arm Pass ($O(B \cdot N)$ in `float64`):** Reconstructs exact covalent atomic
  coordinates $x_v$ together with every variable torsion's unit bond-rotation axis $\hat{u} _{k}$
  and pivot $p_k$ once per evaluation.
* **Exact $O(1)$ Cross-Product Jacobian Pass (`pycunls.warp.WarpFactorBatch`):** Evaluates all
  non-predecessor distance residuals and exact lever-arm derivatives across the full coupled torsion
  vector without finite differences or per-edge tree walks. Both Stage A and Stage B pass
  `pycunls.diagnose` and `pycunls.check_jacobians` (`tests/test_mdgp.py`).

<details>
<summary><strong>Click to expand: Blondel–Karplus Cartesian Dihedrals and O(1) NeRF Lever-Arm Jacobians</strong></summary>

**1. Singularity-free Blondel–Karplus dihedral derivatives (Stage A).** For quadruple
$(a, b, c, d) = (p_3(i), p_2(i), p_1(i), i)$, let $f = x_a - x_b$, $g = x_b - x_c$, $h = x_d - x_c$,
and define plane normals $A = f \times g$, $B = h \times g$. Using Blondel and Karplus (*J. Comput.
Chem.*, 1996), the exact Cartesian gradients of
$\omega = \mathrm{atan2}\bigl(-(A \times B)\cdot \hat{g}, \thinspace A \cdot B\bigr)$ are free of
trigonometric singularities:

<div align="center">

$$\nabla_{x_a}\omega = -\frac{\lVert g \rVert}{\lVert A \rVert^2} A, \qquad \nabla_{x_d}\omega = \frac{\lVert g \rVert}{\lVert B \rVert^2} B,$$

$$\nabla_{x_b}\omega = \left(\frac{f \cdot g}{\lVert g \rVert^2} - 1\right)\nabla_{x_a}\omega - \frac{h \cdot g}{\lVert g \rVert^2}\nabla_{x_d}\omega, \qquad \nabla_{x_c}\omega = -\left(\nabla_{x_a}\omega + \nabla_{x_b}\omega + \nabla_{x_d}\omega\right).$$

</div>

When $s_i = 0$ (unassigned chiral sign), Stage A penalizes $\cos\omega_i$ outside
$[\cos(c_i + w_i), \cos(c_i - w_i)]$ via the chain rule
$\nabla_x (\cos\omega_i) = -\sin\omega_i \thinspace \nabla_x \omega_i$, preserving both mirror
basins smoothly until global tertiary NOEs break the symmetry.

**2. Exact $O(1)$ lever-arm cross-product Jacobians (Stage B).** Along a DMDGP chain where atom $k$
rotates around bond axis
$\hat{u} _{k} = (x_{p_1(k)} - x_{p_2(k)}) / \lVert x_{p_1(k)} - x_{p_2(k)} \rVert _{2}$ anchored at
pivot $p_k = x_{p_1(k)}$, rotating variable torsion $\omega_k$ rigidly rotates the downstream
subtree $\lbrace v \ge k\rbrace$ while leaving $\lbrace u \lt k\rbrace$ fixed. Consequently, for any
restraint edge $e = (u, v)$ with $u \lt v$ and $r_{uv} = \lVert x_u - x_v \rVert _{2}$:

<div align="center">

$$\frac{\partial (x_u - x_v)}{\partial \omega_k} = -\mathbf{1}[u \lt k \le v]\thinspace \bigl(\hat{u} _{k} \times (x_v - p_k)\bigr), \qquad \frac{\partial r_{uv}}{\partial \omega_k} = \frac{(x_u - x_v)^\top}{r_{uv}}\thinspace \frac{\partial (x_u - x_v)}{\partial \omega_k}.$$

</div>

Precomputing ancestor membership intervals once per protein reduces each nonzero Jacobian entry in
`_nerf_edge_residual_jac_kernel` (`cunls_mdgp/gpu_solver.py`) to a single 3D cross product and dot
product.

</details>

---

## 3. The `cuNLS-MDGP` Scientific Agent Harness and Quickstart

### 3.1 Seven Typed Scientific Tools (`cunls_mdgp/harness.py`)

Rather than asking an LLM to author ad-hoc numerical code in a raw Python REPL, `MDGPHarness`
exposes 7 domain-typed tools backed by an immutable candidate ledger (`ens-*` ensembles and `cand-*`
conformations):

| Tool | Key Arguments | Public Evidence Returned | Agent's Scientific Decision |
| --- | --- | --- | --- |
| `inspect_restraint_graph` | `{}` | Atom/residue counts, edge counts by sequence range, covalent/VdW/NOE split, $D_{\mathrm{var}}$, deduced rigid signs | Choose ensemble size $B$ and sequence-separation continuation schedule |
| `sample_conformations` | `mode`, `count` (4–128), `temperature`, `seed` | Saved `ensemble_id`, best `candidate_id`, initial `MDE`/`LDE`/strain quantiles | Select `constructive`, `random_coil`, or `mixed` basin initialization |
| `solve_cartesian_stage` | `source_id`, `max_seq_sep`, weights, `loss`, `max_iterations` | New `ensemble_id` & `candidate_id`, `pycunls` LM summary, `MDE`/`LDE`/chirality stats | Untangle local ($\Delta \le 8, 24, 60$) before global ($\Delta = \infty$) NOE restraints; apply `huber`/`cauchy` under high strain |
| `solve_torsion_stage` | `source_id`, `top_k`, `flip_atoms`, `loss`, `max_inner_iterations`, `window_sweeps` | Exact stereochemical NeRF `ensemble_id` & `candidate_id`, AL summary, `MDE`/`LDE` | Project onto exact covalent geometry; flip targeted $s_i = 0$ chiral signs (`flip_atoms`) to escape mirror traps |
| `inspect_candidate` | `candidate_id` | Violation breakdown by sequence range, top violated edges, **coupled ambiguous sign atoms** (`s_i == 0`) | Diagnose whether residual `LDE` stems from global fold strain or a discrete local chirality sign lock |
| `compare_candidates` | Optional `candidate_ids` | Ranked candidate ledger (`mde`, `lde`, `violated_edges`, `stereochemical_valid`) | Roll back to the lowest-violation stereochemically valid conformation |
| `submit_conformation` | `candidate_id` | Sanitized residual summary and remaining submission budget ($\le 5$ attempts) | Commit final structure or trigger post-feedback recovery |

### 3.2 Quickstart: Unit Tests, Pure `cuNLS` Solves, and Agent Evaluation

`cunls_mdgp` runs on any CUDA-capable NVIDIA GPU (`cuda:0` by default) for unit tests, deterministic
`fixed-workflow` solves, and cloud-API agent evaluation, and supports any OpenAI-compatible local
`vLLM` server for local agent inference.

#### 1. Install Requirements and Run Self-Contained Unit & Analytic Jacobian Tests

```bash
pip install -r python/examples/scientific_agents/mdgp/requirements.txt

# Runs 8 self-contained GPU/unit tests (analytic Cartesian + NeRF Warp Jacobians,
# >100-torsion coupled BlockSparseCholesky solve, non-leakage & SFT disjointness guards)
PYTHONPATH=python/examples/scientific_agents/mdgp \
    pytest python/examples/scientific_agents/mdgp/tests/test_mdgp.py -v
```

#### 2. Run Pure `cuNLS` Coupled Homotopy (No LLM Required, ~2.5 Minutes for All 30 Proteins)

```bash
# Clone the upstream MDGP.jl dataset if not already downloaded:
# git clone https://github.com/leonardosecchin/MDGP.jl.git ./MDGP.jl

PYTHONPATH=python/examples/scientific_agents/mdgp \
    python -m cunls_mdgp.evaluate \
    --dataset-root ./MDGP.jl/data \
    --mode fixed-workflow \
    --device cuda:0 \
    --output ./outputs/mdgp_fixed_coupled
```

#### 3. Run Local (`vLLM`) or Cloud OpenAI-Compatible Scientific Agents

```bash
# Serve NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 locally via vLLM (adjust --tensor-parallel-size to your GPU setup)
vllm serve nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 \
    --served-model-name nemotron3-nano \
    --api-key token-local \
    --host 127.0.0.1 --port 10005 \
    --max-model-len 32768 \
    --dtype bfloat16 --trust-remote-code --enforce-eager \
    --mamba-backend flashinfer --mamba-ssm-cache-dtype float16 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser nemotron_v3

# Evaluate the zero-shot agent across all 30 MDGP.jl proteins
PYTHONPATH=python/examples/scientific_agents/mdgp \
    python -m cunls_mdgp.evaluate \
    --dataset-root ./MDGP.jl/data \
    --mode llm \
    --base-url http://127.0.0.1:10005/v1 \
    --model nemotron3-nano \
    --api-key token-local \
    --thinking off --max-turns 18 \
    --output ./outputs/mdgp_eval_nano_zeroshot
```

---

## 4. Baseline Results on the 30-Protein `MDGP.jl` Benchmark

### 4.1 Overall Benchmark Comparison (87–1,347 Atoms)

We compare published CPU baselines from Table 1 of Secchin et al.
([arXiv:2510.19970](https://arxiv.org/abs/2510.19970)) (`MDjeep` and `MDGP.jl` Algorithm 3) against
our deterministic `cuNLS` coupled homotopy (`--mode fixed-workflow`), zero-shot local
`NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`, LoRA-adapted local `Nemotron-3-Nano` (detailed in
[Section 5](#5-disjoint-synthetic--dagger-lora-recipe-and-blind-generalization)), and frontier cloud
`Nemotron-3.5-Super-VL`:

<p align="center">
  <img src="assets/mdgp_benchmark_comparison.png" alt="30-Protein MDGP.jl Benchmark Solve Rates and Per-Protein LDE" width="100%">
</p>

**Figure 2.** **(a)** Official ($\mathrm{MDE} \le 10^{-3}$), overall Strict
($\mathrm{MDE} \le 10^{-4}$ and $\mathrm{LDE} \le 10^{-2}$ Å), and 6-Paper-Unsolved Strict pass
rates across all 30 `MDGP.jl` benchmark proteins. **(b)** Log-scale Largest Distance Error (`LDE`,
Å) across all 30 proteins ordered by atom count ($N = 87 \to 1{,}347$), showing `cuNLS` and
LoRA-adapted local `Nemotron-3-Nano` reducing worst-case restraint violations by 3–5 orders of
magnitude below `MDGP.jl` Algorithm 3.

| Method / Agent Workflow | Regime | Valid Submissions | Official Pass ($\mathrm{MDE} \le 10^{-3}$) | Strict Pass ($\mathrm{LDE} \le 10^{-2}$ Å) | Paper-Unsolved Official (`6` cases) | Paper-Unsolved Strict (`6` cases) | Median `LDE` (Å) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | ---: |
| **`MDjeep`** *(Branch-and-Prune, Paper Table 1)* | CPU (`7,200 s` cap; 11 timeouts) | 19/30 (63.3%) | 19/30 (63.3%) | 3/30 (10.0%) | 0/6 (0.0%) | 0/6 (0.0%) | $2.49 \times 10^{-2}$ |
| **`MDGP.jl` Algorithm 3** *(Julia SPG, 50 starts, Paper Table 1)* | CPU constructive multi-start | 30/30 (100%) | 24/30 (80.0%) | 1/30 (3.3%) | 0/6 (0.0%) | 0/6 (0.0%) | $3.77 \times 10^{-2}$ |
| **`cuNLS` Coupled Homotopy** *(`--mode fixed-workflow`)* | Deterministic GPU (`146.9 s` total) | **30/30 (100%)** | **30/30 (100%)** | **27/30 (90.0%)** | **6/6 (100%)** | 3/6 (50.0%)\* | **$6.23 \times 10^{-6}$** |
| **Local `Nemotron-3-Nano-30B-A3B-FP8` (Zero-Shot)** | Local 3B-active MoE | **30/30 (100%)** | 29/30 (96.7%) | 13/30 (43.3%) | **6/6 (100%)** | 0/6 (0.0%) | $2.43 \times 10^{-2}$ |
| **Local `Nemotron-3-Nano-30B-A3B-FP8` + Synthetic LoRA** | Local 3B-active MoE + `1.87M` LoRA | **30/30 (100%)** | **30/30 (100%)** | **27/30 (90.0%)** | **6/6 (100%)** | 3/6 (50.0%) | **$7.67 \times 10^{-6}$** |
| **Cloud `Nemotron-3.5-Super-VL` (Frontier Reference)** | Cloud API + GPU harness | **30/30 (100%)** | **30/30 (100%)** | **28/30 (93.3%)** | **6/6 (100%)** | **5/6 (83.3%)** | **$6.52 \times 10^{-6}$** |

*\*Across single-sweep and two-sweep coupled NeRF configurations, pure `cuNLS` reaches strict
$\mathrm{LDE} \le 10^{-2}$ Å on **5 of the 6** paper-unsolved proteins (`2VB5`, `1A66`, `1JCU`,
`1EZA`, and 1,347-atom `1AH2` at $\mathrm{LDE} = 3.25 \times 10^{-3}$ Å), while the
hypothesis-driven agents uniquely solve the 6th (`1AP8`, $\mathrm{LDE} = 1.12 \times 10^{-5}$ Å).*

### 4.2 Per-Protein Breakdown on the 6 Paper-Unsolved Large Proteins (502–1,347 Atoms)

Every instance below failed `MDGP.jl` Algorithm 3 ($\mathrm{MDE} \gt 10^{-3}$ across all 50
constructive starts) and timed out at $7{,}200\text{ s}$ in `MDjeep` in Table 1 of Secchin et al.
([arXiv:2510.19970](https://arxiv.org/abs/2510.19970)):

| PDB ID | Atoms ($N$) | Edges ($M$) | Var. Torsions ($D_{\mathrm{var}}$) | `MDGP.jl` Alg. 3 (`MDE` / `LDE` / Time) | `cuNLS` Coupled Fixed (`MDE` / `LDE` / Time) | Local `Nano + LoRA` (`MDE` / `LDE` / Outcome) | Cloud `3.5-Super-VL` (`MDE` / `LDE` / Outcome) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| **`2VB5`** | 502 | 2,268 | 199 | `1.06e-3` / `5.10e-2` / `149.3 s` *(Fail)* | **`6.76e-7` / `9.31e-4` / `5.2 s`** *(Strict ✓)* | **`1.50e-8` / `9.75e-6`** *(Strict ✓)* | **`1.60e-8` / `9.75e-6`** *(Strict ✓)* |
| **`1A66`** | 892 | 4,023 | 355 | `1.70e-3` / `4.59e-2` / `214.4 s` *(Fail)* | **`2.70e-8` / `7.49e-6` / `11.3 s`** *(Strict ✓)* | `6.14e-5` / `2.17e-2` *(Official ✓)* | **`3.60e-8` / `1.61e-5`** *(Strict ✓)* |
| **`1JCU`** | 1,042 | 4,774 | 415 | `1.71e-3` / `5.93e-2` / `220.4 s` *(Fail)* | `3.99e-5` / `3.02e-2` / `14.7 s` *(Official ✓; `9.70e-6` 1-pass)* | `1.58e-4` / `4.56e-2` *(Official ✓)* | **`3.60e-8` / `1.60e-5`** *(Strict ✓)* |
| **`1AP8`** | 1,067 | 5,047 | 425 | `1.93e-3` / `7.94e-2` / `182.6 s` *(Fail)* | `4.27e-5` / `3.78e-2` / `15.1 s` *(Official ✓)* | **`1.90e-8` / `1.12e-5`** *(Strict ✓)* | **`1.77e-6` / `4.84e-3`** *(Strict ✓)* |
| **`1EZA`** | 1,297 | 6,138 | 517 | `1.29e-3` / `4.99e-2` / `332.3 s` *(Fail)* | **`1.70e-8` / `9.03e-6` / `23.3 s`** *(Strict ✓)* | **`1.70e-8` / `9.03e-6`** *(Strict ✓, `35.6 s`)* | **`1.50e-8` / `9.28e-6`** *(Strict ✓)* |
| **`1AH2`** | 1,347 | 6,427 | 537 | `3.65e-3` / `8.41e-2` / `277.8 s` *(Fail)* | `2.13e-4` / `1.44e-1` / `25.0 s` *(Official ✓; `3.25e-3` 1-step)* | `1.39e-4` / `7.53e-2` *(Official ✓)* | `1.20e-4` / `4.07e-2` *(Official ✓)* |

---

## 5. Disjoint Synthetic + DAGGER LoRA Recipe and Blind Generalization

### 5.1 Why Zero-Shot Small Agents Struggle - and How Synthetic + DAGGER SFT Fixes Them

Transcript inspection reveals two failure modes in zero-shot `NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`
(~3B active parameters per token):
1. **Skipping multi-scale Cartesian homotopy:** Jumping directly from `sample_conformations` into
   `solve_torsion_stage(flip_atoms=[...])` traps large backbones in tangled local minima
   ($\mathrm{LDE} \sim 2\text{-}8 \times 10^{-2}$ Å).
2. **Stagnant post-submission retries:** Re-submitting the same trapped conformation instead of
   calling `inspect_candidate` and running targeted torsion/sign refinement.

To eliminate both failure modes **without publishing model weights or touching a single real PDB
structure**, `cunls_mdgp/synthetic.py` and `cunls_mdgp/sft.py` provide an end-to-end synthetic
post-training pipeline:

* **Strictly Disjoint Procedural Fold Generator (`cunls_mdgp/synthetic.py`):** Synthesizes realistic
  $\alpha$-helical, $\beta$-hairpin, and mixed $\alpha / \beta$ tertiary backbones from `70` to
  `1,350` atoms (`SYNTH_*` identifiers; `sft.py` hard-asserts zero overlap with all benchmark PDB
  IDs).
* **Clean Homotopy + DAGGER Recovery Rollouts (`data/sample_sft_trajectories.jsonl`):** Pairs clean
  multi-scale continuation episodes with **DAGGER recovery prefixes** in which an injected premature
  torsion projection leaves $\mathrm{LDE} \gt 10^{-2}$ Å, and cross-entropy loss is masked
  exclusively onto `target_assistant_indices` (the expert recovery tool calls that diagnose,
  untangle, and pass `strict_pass`). We bundle 4 representative GPU-verified synthetic trajectories
  in `data/sample_sft_trajectories.jsonl` (`SYNTH_R14_S1017`, `SYNTH_R56_S1068`, `SYNTH_R195_S1136`,
  and DAGGER recovery `SYNTH_R150_S1119`) so users can inspect the exact message/tool-call schema
  before collecting a full training set.
* **Native-FP8 MoE LoRA Trainer (`FP8NemotronHExperts` in `cunls_mdgp/sft.py`):** Standard Hugging
  Face / PEFT loaders dequantize all `5,888` routed MoE expert matrices to BF16 (`~61 GiB`).
  `sft.py` streams safetensor shards directly into native 1-byte `float8_e4m3fn` (`~31.5 GiB` total
  model footprint, automatically using a single `48 GB+` GPU or partitioning across visible CUDA
  devices via `--devices auto`) and trains a `1,867,776`-parameter **rank-16 LoRA adapter**
  (`q_proj`, `k_proj`, `v_proj`, `o_proj`) in 80 optimizer steps.

#### Reproducing Synthetic Trajectory Collection, LoRA Training, and vLLM Evaluation

```bash
# 1. Collect GPU-verified synthetic + DAGGER trajectories (zero benchmark PDBs)
PYTHONPATH=python/examples/scientific_agents/mdgp \
    python -m cunls_mdgp.sft collect \
    --output ./outputs/mdgp_synthetic_sft \
    --train-episodes 48 --val-episodes 10 \
    --device cuda:0

# 2. Train rank-16 LoRA adapter directly on frozen FP8 MoE weights (--devices auto adapts to 1 or N GPUs)
PYTHONPATH=python/examples/scientific_agents/mdgp \
    python -m cunls_mdgp.sft train \
    --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 \
    --train-data ./outputs/mdgp_synthetic_sft/train_trajectories.jsonl \
    --val-data ./outputs/mdgp_synthetic_sft/val_trajectories.jsonl \
    --output ./outputs/mdgp_nano_lora \
    --lora-rank 16 --lora-alpha 32 --steps 80 --grad-accum 8 --lr 1.5e-4

# 3. Serve the trained PEFT adapter in vLLM (--enable-lora) and evaluate
vllm serve nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 \
    --served-model-name nemotron3-nano \
    --api-key token-local --host 127.0.0.1 --port 10005 \
    --max-model-len 32768 --dtype bfloat16 --trust-remote-code --enforce-eager \
    --mamba-backend flashinfer --mamba-ssm-cache-dtype float16 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser nemotron_v3 \
    --enable-lora --max-lora-rank 16 --lora-dtype bfloat16 \
    --lora-modules nemotron3-nano-mdgp=./outputs/mdgp_nano_lora/adapter-best

PYTHONPATH=python/examples/scientific_agents/mdgp \
    python -m cunls_mdgp.evaluate \
    --dataset-root ./MDGP.jl/data \
    --mode llm \
    --base-url http://127.0.0.1:10005/v1 \
    --model nemotron3-nano-mdgp \
    --api-key token-local --thinking off --max-turns 18 \
    --output ./outputs/mdgp_eval_nano_lora
```

### 5.2 Post-Training Progression on the Original 30-Protein `MDGP.jl` Benchmark

<p align="center">
  <img src="assets/nano_lora_training_and_ablation.png" alt="Disjoint Synthetic LoRA Training Curve and Post-Training Ablation" width="100%">
</p>

**Figure 3.** **(a)** Supervised action cross-entropy loss across 80 optimizer steps of rank-16 LoRA
fine-tuning on `380` synthetic training actions (`78` held-out validation actions, `0` real PDBs),
reducing held-out validation loss by **`18.6×` (`0.2058 → 0.01105`)**. **(b)** Ablation across
post-training stages on all 30 `MDGP.jl` proteins: adding full-scale synthetic folds (`70–1,350`
atoms) and DAGGER recovery prefixes lifts local `Nemotron-3-Nano` strict accuracy from
**`43.3% → 90.0%` (`+46.7 pp`)** and solves **`3/6` paper-unsolved large proteins strictly** (`100%`
officially).

| Local `Nemotron-3-Nano-30B-A3B-FP8` Stage | Synthetic Training Mix (`0` Real PDBs) | Held-Out `val_loss` | Official Pass (`30`) | Strict Pass (`30`) | Paper-Unsolved Strict (`6`) |
| --- | --- | ---: | :---: | :---: | :---: |
| **Stage 0: Base Zero-Shot** (`--thinking off`) | None | `0.20579` | 29/30 (96.7%) | 13/30 (43.3%) | 0/6 (0.0%) |
| **Stage 1: Rank-8 Clean-Homotopy LoRA** | Synthetic $\le 875$ atoms (clean trajectories only) | `0.02410` | 29/30 (96.7%) | 25/30 (83.3%) | 1/6 (16.7%) |
| **Stage 2: Rank-16 Full-Scale + DAGGER LoRA** | Synthetic `70–1,350` atoms + DAGGER recovery prefixes | **`0.01105`** | **30/30 (100.0%)** | **27/30 (90.0%)** | **3/6 (50.0%)** |

### 5.3 Zero-Retraining Generalization on Two Independent Blind NMR Benchmarks (`28` Unseen Proteins)

Because `SYNTH_*` training proteins were procedurally generated, a critical scientific question is
whether the frozen rank-16 LoRA adapter genuinely learned generalizable **homotopy +
chirality-recovery reasoning** rather than overfitting `MDGP.jl`'s restraint density. We evaluated
the **exact same frozen adapter** (`val_loss = 0.01105`, zero re-training, zero hyperparameter or
prompt edits) on two independent blind out-of-distribution (OOD) benchmarks:

1. **Blind OOD Benchmark #1 - 16 Unseen All-Pairs VdW PDB Proteins (`wdarocha/benchmarks`, da Rocha
   et al., [arXiv:2508.09143](https://arxiv.org/abs/2508.09143)):** `52–202` atoms (`1N9U`, `2M6C`,
   `2RLG`, `2JMY`, `2M4K`, `1KUW`, `1KZS`, `2O3P`, `1UAO`, `1ID6`, `1O53`, `2JPK`, `1K43`, `1BA4`,
   `2JOF`, `1TOS`) featuring **dense all-pairs $\binom{N}{2}$ van der Waals lower bounds** (up to
   `20,301` edges per protein - 3–10× denser than `MDGP.jl`), N-terminal tri-protonated
   `H1`/`H2`/`H3` topology, and ~80% unassigned chiral signs ($s_i = 0$), compared directly against
   published **12-hour (`43,200 s` CPU/protein)** Interval Branch-and-Prune baselines (`iABP` and
   `iTBP`).
2. **Blind OOD Benchmark #2 - 8 Unseen Large RCSB Solution-NMR Proteins (`537–1,107` Atoms,
   `ddgpHCorder1`):** Fresh experimental NMR depositions parsed directly from RCSB PDB (`1F40`,
   `1JWE`, `1E8L`, `1CFE`, `1SGO`, `1RCH`, `1OCA`, `2M8P`), **every single one above `MDGP.jl`'s
   502-atom failure threshold**.

<p align="center">
  <img src="assets/mdgp_blind_generalization.png" alt="Blind Out-of-Distribution Generalization on 24 Unseen NMR Proteins" width="100%">
</p>

**Figure 4.** Zero-retraining blind out-of-distribution generalization of the frozen synthetic LoRA
adapter. **(a)** On 16 unseen All-Pairs VdW PDB proteins
([arXiv:2508.09143](https://arxiv.org/abs/2508.09143)), frozen LoRA lifts `Nemotron-3-Nano` from
`62.5% → 93.8%` official (`15/15` submitted pass officially), `0.0% → 68.8%` at
$\mathrm{MDE} \le 10^{-4}$, and `0.0% → 25.0%` strict (`68.7×` lower median `MDE`, winning `15/16`
head-to-head), whereas 12-hour CPU `iABP` and `iTBP` reach `0.0%` strict. **(b)** On 8 unseen large
RCSB NMR proteins (`537–1,107` atoms), frozen LoRA lifts `Nemotron-3-Nano` from **`75.0% → 100.0%`
official and `12.5% → 75.0%` strict (`6.0×` lift, `17,910×` lower median `LDE`, winning `8/8`
head-to-head)**.

| Blind Out-of-Distribution Benchmark | Method / Workflow | Official Pass ($\mathrm{MDE} \le 10^{-3}$) | High-Precision ($\mathrm{MDE} \le 10^{-4}$) | Strict Pass ($\mathrm{LDE} \le 10^{-2}$ Å) | Median `MDE` | Median `LDE` (Å) |
| --- | --- | :---: | :---: | :---: | ---: | ---: |
| **Blind #1: 16 All-Pairs VdW PDBs** *(arXiv:2508.09143, up to 20,301 edges)* | `iABP` *(Published 12h CPU)* | 14/16 (87.5%) | 14/16 (87.5%) | 0/16 (0.0%) | `4.19e-5` | `1.13e-1` |
| | `iTBP` *(Published 12h CPU)* | **16/16 (100%)** | **16/16 (100%)** | 0/16 (0.0%) | `4.54e-5` | `1.07e-1` |
| | `Nemotron-3-Nano` *(Zero-Shot)* | 10/16 (62.5%) | 0/16 (0.0%) | 0/16 (0.0%) | `7.56e-4` | `2.74e-1` |
| | **`Nemotron-3-Nano + Frozen LoRA`** | **15/16 (93.8%)** | **11/16 (68.8%)** | **4/16 (25.0%)** | **`1.10e-5`** | **`5.64e-2`** |
| | `cuNLS` Coupled Fixed *(`28.4 s` total)* | **16/16 (100%)** | 12/16 (75.0%) | **5/16 (31.2%)** | `1.09e-5` | `4.50e-2` |
| **Blind #2: 8 Large RCSB NMR PDBs** *(`537–1,107` atoms, all $\gt 502$)* | `Nemotron-3-Nano` *(Zero-Shot)* | 6/8 (75.0%) | 2/8 (25.0%) | 1/8 (12.5%) | `3.31e-4` | `1.68e-1` |
| | **`Nemotron-3-Nano + Frozen LoRA`** | **8/8 (100%)** | **7/8 (87.5%)** | **6/8 (75.0%)** | **`2.30e-8`** | **`9.38e-6`** |
| | `cuNLS` Coupled Fixed *(`144.0 s` total)* | **8/8 (100%)** | **7/8 (87.5%)** | **7/8 (87.5%)** | `1.55e-8` | `8.72e-6` |

---

## 6. Trajectory Case Studies, Continuous-Manifold Boundary, and Open Questions

### 6.1 Recorded Agent Trajectories on `1AP8` (1,067 Atoms) and `1EZA` (1,297 Atoms)

<p align="center">
  <img src="assets/mdgp_trajectory_case_studies.png" alt="Recorded Tool-Step LDE Trajectories on 1AP8 and 1EZA" width="100%">
</p>

**Figure 5.** Recorded best-candidate `LDE` (Å, log scale) across issued tool calls on two
paper-unsolved 1,000+ atom proteins. **(a) `1AP8` ($N = 1{,}067$, $M = 5{,}047$):** Zero-shot Nano
skips Cartesian homotopy and stalls on `cand-2` ($\mathrm{LDE} = 5.47 \times 10^{-2}$ Å, Fail
strict). LoRA-adapted Nano executes a 4-stage Cartesian continuation (`Steps 3–6`), submits `cand-6`
($\mathrm{LDE} = 4.58 \times 10^{-2}$ Å, Official Pass / Strict Fail) at `Step 9`, then
**self-corrects via iterative coupled NeRF torsion refinement (`Steps 10–15`)** down to **`cand-9`
($\mathrm{MDE} = 1.90 \times 10^{-8}$, $\mathrm{LDE} = 1.12 \times 10^{-5}$ Å, Strict Pass)** -
outperforming both deterministic `cuNLS` homotopy ($3.78 \times 10^{-2}$ Å) and
`Nemotron-3.5-Super-VL` ($4.84 \times 10^{-3}$ Å). **(b) `1EZA` ($N = 1{,}297$, $M = 6{,}138$):**
LoRA Nano inspects `cand-5` ($\mathrm{LDE} = 6.01 \times 10^{-2}$ Å) at `Step 7`, withholds
premature submission, runs one additional coupled torsion stage to **`cand-6`
($\mathrm{MDE} = 1.70 \times 10^{-8}$, $\mathrm{LDE} = 9.03 \times 10^{-6}$ Å)**, and passes
strictly on its first submission (`Step 10`).

### 6.2 Continuous-vs.-Combinatorial Boundary (`ddgpHCorder9`) and Future Directions

Alongside the 8 large `ddgpHCorder1` RCSB proteins above, we also tested 4 alternate-ordering
`ddgpHCorder9` stress instances (`1P7E`, `1D3Z`, `1GHH`, `1X0O`, `282–597` atoms). While the frozen
LoRA adapter still cuts `MDE` roughly $2\times$ below zero-shot Nano on every submitted instance
(e.g., `1D3Z`: `7.92e-3 → 2.56e-3`; `1GHH`: `5.91e-3 → 3.20e-3`), all continuous workflows (`cuNLS`
Fixed, Zero-Shot Nano, and Frozen LoRA Nano) plateau at
$\mathrm{MDE} \approx 2.6\text{-}5.5 \times 10^{-3}$ (`0/4` official). Root-cause kinematic
inspection explains why: in `ddgpHCorder9`, rigid zero-width torsions ($\mathrm{C} _{r}^{\alpha}$ at
$c_i \approx 177.3^\circ, w_i = 0$ and $\mathrm{N} _{r}$ at $c_i \approx 2\text{-}6^\circ, w_i = 0$)
step *across* flexible $\mathrm{H} _{r}$ atoms ($w_i \approx 40.5^\circ$), yielding zero 4-clique
rigid-pocket parity locks (`deduced_rigid_signs = 0`) while keeping binary $\pm 1$ rigid signs fixed
during continuous Stage B optimization.

This clean separation highlights three natural extensions on top of `cunls_mdgp`:
1. **Discrete sign-branch search on non-clique zero-width torsions:** Exposing batch-parallel sign
   flips on un-deduced rigid $w_i = 0$ impropers/backbones inside `solve_torsion_stage` to close
   alternate virtual-chain orderings such as `ddgpHCorder9`.
2. **Online RLVR / NeMo Gym trajectory optimization:** Using the exact `float64` stereochemical +
   `MDE`/`LDE` verifier in `cunls_mdgp/harness.py` as a dense verifiable reward environment (`RLVR`)
   mapped onto
   [NeMo Gym's SFT + RL recipes](https://docs.nvidia.com/nemo/gym/about/concepts/training) (GRPO /
   DAPO / GSPO) to train multi-turn chiral-flip exploration policies on top of the synthetic SFT
   checkpoint.
3. **Side-chain rotamer and ambiguous NOE assignment:** Extending `_NeRFTorsionFactorBatch` from
   DMDGP backbone chains to full heavy-atom branched side-chain trees (`ArticulationStateBatch` /
   branched NeRF) and soft-min ambiguous NOE restraints.

### 6.3 Package Layout

* `cunls_mdgp/kinematics.py` - Pure-Python/NumPy `MDGP.jl` parser, exact `float64` NeRF
  forward/inverse kinematics, 4-clique rigid-pocket sign parity deduction, and
  stereochemical/`MDE`/`LDE` evaluator.
* `cunls_mdgp/gpu_solver.py` - NVIDIA Warp analytic Jacobian kernels and batched `pycunls` solvers:
  Stage A sparse 3D Cartesian sequence-separation homotopy (`pycunls.LevenbergMarquardtMinimizer`)
  and Stage B coupled box-bounded NeRF internal-torsion refinement
  (`pycunls.AugmentedLagrangianMinimizer` + `BlockSparseCholesky`).
* `cunls_mdgp/harness.py` - Stateful 7-tool scientific episode ledger with zero benchmark-threshold
  leakage and explicit-submission grading.
* `cunls_mdgp/evaluate.py` - Multi-worker CLI benchmark runner supporting OpenAI-compatible
  local/cloud LLM endpoints (`--mode llm`) and deterministic non-LLM ablation
  (`--mode fixed-workflow`).
* `cunls_mdgp/synthetic.py` & `cunls_mdgp/sft.py` - Disjoint procedural tertiary protein generator
  (`70–1,350` atoms), DAGGER recovery trajectory collector (`collect`), and hardware-adaptive
  native-FP8 MoE LoRA trainer (`train`).
* `data/sample_sft_trajectories.jsonl` - 4 representative GPU-verified synthetic SFT + DAGGER
  trajectories illustrating the exact message and `target_assistant_indices` supervision schema (`0`
  benchmark PDBs).
* `tests/test_mdgp.py` - Self-contained `pytest` suite verifying `pycunls.check_jacobians`,
  `> 100`-torsion coupled `BlockSparseCholesky` solves, harness non-leakage, endpoint security, and
  SFT PDB-disjointness guards.
