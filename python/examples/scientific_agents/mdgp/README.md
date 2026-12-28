# Solving Protein Molecular Distance Geometry with cuNLS and Scientific Agents

> **Technical Report & User Guide** · `cuNLS-MDGP` Scientific Agent Harness

The **Molecular Distance Geometry Problem (MDGP)** asks for the 3D atomic coordinates
$X = (x_1, \dots, x_N)^\top \in \mathbb{R}^{N \times 3}$ of a protein from noisy covalent, van der
Waals, and nuclear Overhauser effect (NOE) interatomic distance intervals $[l_{uv}, u_{uv}]$,
together with partial dihedral torsion apertures and chiral signs. In their benchmark study,
[Secchin et al.](https://arxiv.org/abs/2510.19970) introduced a 30-protein solution-NMR benchmark
spanning 87 to 1,347 backbone and $\mathrm{H}^{\mathrm{N}} / \mathrm{H}^{\alpha}$ atoms (up to
6,427 distance restraints).

This directory provides a self-contained pure-Python + NVIDIA Warp **cuNLS** solver (`cunls_mdgp`),
a [7-tool scientific agent harness](#63-package-layout-and-harness), and a reproducible
**synthetic + DAGGER LoRA post-training recipe** that adapts **Nemotron Cascade 3 30B**
([`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B))
into a high-precision `<think>` + tool-calling protein structure solver that generalizes zero-shot
across unseen NMR benchmarks.

## Key Takeaways at a Glance

* **100% official solve rate across all 30 benchmark proteins, including all 6 large proteins
  (502–1,347 atoms) unsolved in the [original paper](https://arxiv.org/abs/2510.19970):** Pairing
  batched sparse 3D Cartesian sequence-separation homotopy with coupled NeRF internal-torsion
  refinement ([Section 2](#2-dual-manifold-cunls-formulation)) satisfies `30/30` official
  feasibility and exceeds `86%` strict solve rate ($\mathrm{MDE} \le 10^{-4}$,
  $\mathrm{LDE} \le 10^{-2}$) across `cuNLS`-based workflows (vs.
  `80.0%` official and `3.3%` strict for `MDGP.jl`,
  [Section 4](#4-baseline-results-on-the-30-protein-mdgpjl-benchmark)).
* **Agentic Nemotron workflows on the `cuNLS-MDGP` harness surpass fixed-schedule `cuNLS` on both
  original and independent benchmarks:**
  * `Nemotron 3.5 Super VL` improves strict solve rate over fixed-schedule `cuNLS` on `MDGP.jl`
    (`93.3%` vs. `90.0%` overall; `83.3%` vs. `50.0%` on the 6 paper-unsolved large cases,
    [Section 4](#4-baseline-results-on-the-30-protein-mdgpjl-benchmark)).
  * `Nemotron Cascade 3 LoRA` achieves the highest strict solve rate of any method on the
    independent 16-protein dense VdW benchmark (`37.5%` vs. `31.2%`,
    [Section 5.3](#53-zero-retraining-generalization-on-two-blind-nmr-benchmarks-24-unseen-proteins)).
* **Synthetic + DAGGER LoRA lifts `Nemotron Cascade 3 30B` from `85.2% → 98.1%` official and
  `50.0% → 68.5%` strict across all 54 benchmark proteins
  ([Section 5.2](#52-synthetic--dagger-lora-fine-tuning-and-evaluation)):** Fine-tuning a
  `6.58M`-parameter rank-16 LoRA adapter solely on synthetic episodes reduces average episodes from
  `13.7 → 9.6` turns and reaches `30/30` (`100%`) official pass on `MDGP.jl`.
* **Strong generalization of synthetic sample training across two blind NMR benchmarks
  ([Section 5.3](#53-zero-retraining-generalization-on-two-blind-nmr-benchmarks-24-unseen-proteins)):**
  With no retraining or prompt changes, `Nemotron Cascade 3 LoRA` improves from `68.8% → 93.8%`
  official and `0.0% → 37.5%` strict on 16 unseen dense all-pairs van der Waals PDB proteins
  ([da Rocha et al.](https://arxiv.org/abs/2508.09143);
  [`wdarocha/benchmarks`](https://github.com/wdarocha/benchmarks/tree/main/ibp-iabp-itbp)), and from
  `75.0% → 100.0%` official and `37.5% → 62.5%` strict on 8 unseen large
  [RCSB PDB](https://www.rcsb.org/) solution-NMR proteins (`537–1,107` atoms).

## Contents

1. [The Molecular Distance Geometry Problem and MDGP
   Benchmark](#1-the-molecular-distance-geometry-problem-and-mdgp-benchmark)
2. [Dual-Manifold cuNLS Formulation](#2-dual-manifold-cunls-formulation)
3. [Quickstart: Classic cuNLS Solves and Agent
   Evaluation](#3-quickstart-classic-cunls-solves-and-agent-evaluation)
4. [Baseline Results on the 30-Protein MDGP.jl
   Benchmark](#4-baseline-results-on-the-30-protein-mdgpjl-benchmark)
5. [Disjoint Synthetic + DAGGER LoRA Recipe and Blind
   Generalization](#5-disjoint-synthetic--dagger-lora-recipe-and-blind-generalization)
6. [Trajectory Case Studies, Continuous-Manifold Boundary, and Package
   Layout](#6-trajectory-case-studies-continuous-manifold-boundary-and-package-layout)

---

## 1. The Molecular Distance Geometry Problem and MDGP Benchmark

### 1.1 Physical Formulation: Distance Intervals, Torsion Apertures, and Chiral Signs

In solution-NMR protein structure determination, atoms $i \in \lbrace 0, \dots, N - 1\rbrace$
ordered along the Discrete Metric-Space DGP (DMDGP) backbone chain
($\mathrm{N}, \mathrm{C}^{\alpha}, \mathrm{C}, \mathrm{H}^{\mathrm{N}}, \mathrm{H}^{\alpha}$) are
anchored to three kinematic predecessors $(p_1(i), p_2(i), p_3(i))$ with known covalent bond lengths
$r_i = \lVert x_i - x_{p_1(i)} \rVert_2$ and planar bond angles $\theta_i \in (0, \pi)$. Each MDGP
instance specifies:

1. **Distance restraint graph** ($\mathcal{E}$, $M$ edges): Lower and upper interatomic bounds
   $[l_{uv}, u_{uv}]$ ($0 \lt l_{uv} \le u_{uv} \le \infty$) combining exact covalent distances
   ($l_{uv} = u_{uv}$), van der Waals steric lower bounds ($u_{uv} = \infty$), and noisy short- and
   long-range NOE intervals ($l_{uv} \lt u_{uv} \lt \infty$).
2. **Dihedral torsion apertures and partial chiral signs** ($i \ge 3$): For the 4-atom dihedral
   $\omega_i = \mathrm{dihedral}(x_{p_3(i)}, x_{p_2(i)}, x_{p_1(i)}, x_i) \in (-\pi, \pi]$, each
   atom provides an aperture center $c_i \in [0, 180^\circ]$, half-width $w_i \ge 0$, and sign
   $s_i \in \lbrace -1, 0, +1\rbrace$:
   * **Assigned sign** ($s_i = \pm 1$): $\omega_i$ belongs to the single circular arc
     $s_i [c_i - w_i, c_i + w_i]$.
   * **Unassigned / ambiguous sign** ($s_i = 0$): Only
     $\vert \omega_i \vert \in [\max(c_i - w_i, 0), \min(c_i + w_i, 180^\circ)]$ is known (typical
     of achiral NOE magnitude restraints), inducing discrete $\pm 1$ mirror-image chirality branches
     along the backbone.

### 1.2 Grading Metrics and Benchmark Gates

For any candidate conformation $X \in \mathbb{R}^{N \times 3}$ with pairwise Euclidean distances
$d_{uv}(X) = \lVert x_u - x_v \rVert_2$, `cunls_mdgp/kinematics.py` evaluates stereochemistry
alongside the two standard dimensionless `MDGP.jl` relative-error metrics — **Mean Distance Error
(`MDE`)** and **Largest Distance Error (`LDE`)**:

<!-- markdownlint-disable MD013 -->
$$
\mathrm{MDE}(X) = \frac{1}{M} \sum_{(u,v) \in \mathcal{E}} \left[ \frac{\max(l_{uv} - d_{uv}(X), \thinspace 0)}{l_{uv}} + \mathbf{1}[u_{uv} \lt \infty]\thinspace \frac{\max(d_{uv}(X) - u_{uv}, \thinspace 0)}{u_{uv}} \right],
$$

$$
\mathrm{LDE}(X) = \max_{(u,v) \in \mathcal{E}} \left[ \frac{\max(l_{uv} - d_{uv}(X), \thinspace 0)}{l_{uv}} + \mathbf{1}[u_{uv} \lt \infty]\thinspace \frac{\max(d_{uv}(X) - u_{uv}, \thinspace 0)}{u_{uv}} \right].
$$
<!-- markdownlint-enable MD013 -->

Every episode is graded against two explicit-submission gates, both requiring an explicit
`submit_conformation` call and valid covalent, torsion, and chiral stereochemistry:

| Evaluation Gate | Criterion | Physical Meaning |
| --- | --- | --- |
| **Official `MDGP.jl` Pass** (`official_pass`) | Valid stereochemistry and $\mathrm{MDE} \le 10^{-3}$ | Matches the Secchin et al. ([Table 1](https://arxiv.org/html/2510.19970#S4.T1)) feasibility criterion |
| **Strict High-Precision Pass** (`strict_pass`) | Valid stereochemistry, $\mathrm{MDE} \le 10^{-4}$, and $\mathrm{LDE} \le 10^{-2}$ | Worst-case relative violation $\le 1\%$ across every covalent, VdW, and long-range NOE restraint |

> **Zero threshold leakage:** Neither `official_pass`, `strict_pass`, nor the numerical cutoffs
> $10^{-3}$, $10^{-4}$, or $10^{-2}$ are ever exposed to the agent prompt, observation tools, or
> candidate ranking ledger (`tests/test_mdgp.py`).

### 1.3 Why Classical Branch-and-Prune and First-Order SPG Stall Above 500 Atoms

Discrete interval Branch-and-Prune explores an exponential binary/discretized torsion tree and times
out at 2 hours on 11 of the 30 proteins. First-order Spectral Projected Gradient (`MDGP.jl`
[Algorithm 3](https://arxiv.org/html/2510.19970#S3.SS2.SSS3)) refines smooth distance penalties from
50 constructive starts, but suffers from severe ill-conditioning where stiff covalent bonds compete
with long-range tertiary NOEs: on all 6 proteins with $N \ge 502$ atoms (`2VB5`, `1A66`, `1JCU`,
`1AP8`, `1EZA`, `1AH2`), `MDGP.jl` stalls in kinetically trapped folds with
$\mathrm{MDE} \gt 10^{-3}$.

---

## 2. Dual-Manifold cuNLS Formulation

Optimizing MDGP in **3D Cartesian coordinates alone** smoothly untangles global fold topology via
sequence-separation continuation, whereas optimizing in **Natural Extension Reference Frame (NeRF)
internal torsions alone** enforces covalent geometry and box-bounded torsion intervals at the cost
of strong lever-arm nonlinearity far from the folded basin. `cunls_mdgp/gpu_solver.py` unifies both
representations on the GPU:

<p align="center">
  <!-- markdownlint-disable-next-line MD013 -->
  <img src="assets/cunls_mdgp_architecture.png" alt="cuNLS-MDGP Dual-Manifold Scientific Agent Architecture" width="100%">
</p>

> **Figure 1 — Dual-Manifold Architecture.** Along the bottom pipeline, NMR restraints pass through
> **Parity Pre-Pass (§2.1)**, **Stage A: Cartesian homotopy (§2.2)**, **Stage B: Coupled NeRF
> refinement (§2.3)**, and the **Structure Verifier (§1.2)**. Above, the **Nemotron Agent & 7-Tool
> Candidate Ledger (§6.3)** observes graph and strain diagnostics, dispatches continuation and
> chiral-flip actions, and recovers from unsolved submissions via residual feedback.

### 2.1 Rigid-Pocket Parity Pre-Pass (`deduce_rigid_pocket_signs`)

A 4-clique of distances over $(p_1, p_2, p_3, i)$ alone still admits reflection of atom $i$ across
the $(p_1, p_2, p_3)$ plane ($s_i \mapsto -s_i$). Whenever an atom $i \ge 3$ has zero torsion
aperture width ($w_i = 0$, such as planar peptide bonds $\omega \approx 180^\circ$ or rigid
$\mathrm{H}^{\alpha}$ impropers) and **additional non-predecessor rigid distance constraints**
distinguish the two reflection branches, `deduce_rigid_pocket_signs` (`cunls_mdgp/kinematics.py`)
locks its sign $s_i \in \lbrace -1, +1\rbrace$ deterministically (making no deduction when no
qualifying non-predecessor rigid edges exist). Locking these rigid signs upfront eliminates
resolvable local chirality inversions before continuous optimization begins.

### 2.2 Stage A: Batched Sparse 3D Cartesian Sequence-Separation Homotopy

Across a batch of $B$ conformations packed into a single partitioned `pycunls.Problem` over
`pycunls.VectorStateBatch3`, Stage A solves a continuation schedule over maximum sequence separation
$\Delta_{\max} \in \lbrace 8, 24, 60, \infty\rbrace$ with `pycunls.LevenbergMarquardtMinimizer`:

* **2-Atom Distance Interval `pycunls.warp.WarpFactorBatch`:** Smooth relative hinge residual on
  active edges $\vert u - v \vert \le \Delta_{\max}$ with exact 6-column analytic Jacobian.
* **4-Atom Blondel–Karplus Dihedral `pycunls.warp.WarpFactorBatch`:** Evaluates signed circular arc
  residuals ($s_i \ne 0$) and $\cos\omega_i$ magnitude-aperture residuals ($s_i = 0$) across all
  $B(N - 3)$ quadruples simultaneously without $\arccos$ singularities.

### 2.3 Stage B: Exact Coupled NeRF Internal-Torsion Refinement

Projecting the top `k` Cartesian candidates onto the NeRF kinematic tree restricts optimization to
the $D_{\mathrm{var}} \le N - 3$ variable torsions ($w_k \gt 0$), parameterized by box-bounded
offsets $\delta_k \in [-w_k, +w_k]$ (`pycunls.VectorStateBatch` `set_bounds`) and solved jointly via
`pycunls.AugmentedLagrangianMinimizer` with `BlockSparseCholesky`:

* **Forward Lever-Arm Pass** ($O(B \cdot N)$ in `float64`): Reconstructs exact covalent atomic
  coordinates $x_v$ together with every variable torsion's unit bond-rotation axis $\hat u_k$ and
  pivot $p_k$ once per evaluation.
* **Exact Cross-Product Jacobian Pass** ($O(1)$ per edge, `pycunls.warp.WarpFactorBatch`): Evaluates
  all non-predecessor distance residuals and exact lever-arm derivatives across the full coupled
  torsion vector without finite differences or per-edge tree walks.

<!-- markdownlint-disable MD013 -->
<details>
<summary><strong>Click to expand: Blondel–Karplus Cartesian Dihedrals and O(1) NeRF Lever-Arm Jacobians</strong></summary>

**1. Singularity-free Blondel–Karplus dihedral derivatives (Stage A).** For quadruple
$(a, b, c, d) = (p_3(i), p_2(i), p_1(i), i)$, let $f = x_a - x_b$, $g = x_b - x_c$, $h = x_d - x_c$,
and define plane normals $A = f \times g$, $B = h \times g$. Using Blondel and Karplus (*J. Comput.
Chem.*, 1996), the exact Cartesian gradients of
$\omega = \mathrm{atan2}\bigl(-(A \times B)\cdot \hat g, \thinspace A \cdot B\bigr)$ are free of
trigonometric singularities:

<div align="center">

$\displaystyle \nabla_{x_a}\omega = -\frac{\lVert g \rVert}{\lVert A \rVert^2} A, \qquad \nabla_{x_d}\omega = \frac{\lVert g \rVert}{\lVert B \rVert^2} B,$

$\displaystyle \nabla_{x_b}\omega = \left(\frac{f \cdot g}{\lVert g \rVert^2} - 1\right)\nabla_{x_a}\omega - \frac{h \cdot g}{\lVert g \rVert^2}\nabla_{x_d}\omega, \qquad \nabla_{x_c}\omega = -\left(\nabla_{x_a}\omega + \nabla_{x_b}\omega + \nabla_{x_d}\omega\right).$

</div>

When $s_i = 0$ (unassigned chiral sign), Stage A penalizes $\cos\omega_i$ outside
$[\cos(c_i + w_i), \cos(c_i - w_i)]$ via the chain rule
$\nabla_x (\cos\omega_i) = -\sin\omega_i \thinspace \nabla_x \omega_i$, preserving both mirror
basins smoothly until global tertiary NOEs break the symmetry.

**2. Exact lever-arm cross-product Jacobians** ($O(1)$ per edge, Stage B). Along a DMDGP chain where
atom $k$ rotates around unit bond axis
$\hat u_k = (x_{p_1(k)} - x_{p_2(k)}) / \lVert x_{p_1(k)} - x_{p_2(k)} \rVert_2$ anchored at pivot
$p_k = x_{p_1(k)}$, rotating variable torsion $\omega_k$ rigidly rotates the downstream subtree
$\lbrace v \ge k\rbrace$ while leaving $\lbrace u \lt k\rbrace$ fixed. Consequently, for any
restraint edge $e = (u, v)$ with $u \lt v$ and $r_{uv} = \lVert x_u - x_v \rVert_2$:

<div align="center">

$\displaystyle \frac{\partial (x_u - x_v)}{\partial \omega_k} = -\mathbf{1}[u \lt k \le v]\thinspace \bigl(\hat u_k \times (x_v - p_k)\bigr), \qquad \frac{\partial r_{uv}}{\partial \omega_k} = \frac{(x_u - x_v)^\top}{r_{uv}}\thinspace \frac{\partial (x_u - x_v)}{\partial \omega_k}.$

</div>

Precomputing ancestor membership intervals once per protein reduces each nonzero Jacobian entry in
`_nerf_edge_residual_jac_kernel` (`cunls_mdgp/gpu_solver.py`) to a single 3D cross product and dot
product.

</details>
<!-- markdownlint-enable MD013 -->

---

## 3. Quickstart: Classic `cuNLS` Solves and Agent Evaluation

`cunls_mdgp` runs on any CUDA-capable NVIDIA GPU (`cuda:0` by default) and connects to any
OpenAI-compatible `vLLM` or inference endpoint for agent evaluation (see
[Section 6.3](#63-package-layout-and-harness) for the 7-tool harness interface).

### 3.1 Install Requirements and Run Self-Contained Unit & Analytic Jacobian Tests

```bash
pip install -r python/examples/scientific_agents/mdgp/requirements.txt

# Runs 9 self-contained GPU/unit tests (analytic Cartesian + NeRF Warp Jacobians,
# >100-torsion coupled BlockSparseCholesky solve, non-leakage & SFT disjointness guards)
PYTHONPATH=python/examples/scientific_agents/mdgp \
    pytest python/examples/scientific_agents/mdgp/tests/test_mdgp.py -v
```

### 3.2 Run Pure `cuNLS` Coupled Homotopy (No LLM Required, ~2.5 Minutes for All 30 Proteins)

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

### 3.3 Run OpenAI-Compatible Scientific Agents

```bash
# Serve Nemotron Cascade 3 30B via vLLM (adjust --tensor-parallel-size to your GPU setup;
# PARSER_PATH points to scripts/nano_v3_reasoning_parser.py inside the HF snapshot)
MODEL_DIR=/path/to/Nemotron-Labs-Cascade-3-30B-A3B
vllm serve "$MODEL_DIR" \
    --served-model-name nemotron-cascade-3 \
    --api-key token-local \
    --host 127.0.0.1 --port 10005 \
    --tensor-parallel-size 2 \
    --max-model-len 32768 \
    --dtype bfloat16 --trust-remote-code \
    --mamba-cache-mode align --mamba-ssm-cache-dtype float32 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser nano_v3 \
    --reasoning-parser-plugin "$MODEL_DIR/scripts/nano_v3_reasoning_parser.py"

# Evaluate zero-shot Nemotron Cascade 3 across all 30 MDGP.jl proteins
PYTHONPATH=python/examples/scientific_agents/mdgp \
    python -m cunls_mdgp.evaluate \
    --dataset-root ./MDGP.jl/data \
    --mode llm \
    --base-url http://127.0.0.1:10005/v1 \
    --model nemotron-cascade-3 \
    --api-key token-local \
    --thinking on --max-turns 18 --max-tokens 4096 \
    --output ./outputs/mdgp_eval_cascade3_zeroshot
```

---

## 4. Baseline Results on the 30-Protein MDGP.jl Benchmark

### 4.1 Overall Benchmark Comparison (87–1,347 Atoms)

We compare published CPU baselines from [Table 1](https://arxiv.org/html/2510.19970#S4.T1) of
Secchin et al. ([arXiv:2510.19970](https://arxiv.org/abs/2510.19970)) (`MDjeep` and `MDGP.jl`
[Algorithm 3](https://arxiv.org/html/2510.19970#S3.SS2.SSS3)) against deterministic `cuNLS` coupled
homotopy and Nemotron agents running on the `cuNLS-MDGP` harness: `Nemotron 3.5 Super VL` (Teacher),
zero-shot `Nemotron Cascade 3`, and `Nemotron Cascade 3 LoRA` (trained solely on synthetic folds in
[Section 5](#5-disjoint-synthetic--dagger-lora-recipe-and-blind-generalization)).

<p align="center">
  <!-- markdownlint-disable-next-line MD013 -->
  <img src="assets/cascade3_mdgp_benchmark_comparison.png" alt="30-Protein MDGP.jl Benchmark Solve Rates and Per-Protein LDE" width="100%">
</p>

> **Figure 2 — 30-Protein Benchmark Comparison.** **(a)** Official ($\mathrm{MDE} \le 10^{-3}$),
> overall Strict ($\mathrm{MDE} \le 10^{-4}$ and $\mathrm{LDE} \le 10^{-2}$), and
> 6-Paper-Unsolved Official pass rates across all 30
> [MDGP benchmark](https://arxiv.org/html/2510.19970#S4.T1) proteins. **(b)** Log-scale Largest
> Distance Error (`LDE`, relative) across all 30 proteins ordered by atom count ($N = 87 \to 1{,}347$),
> showing `cuNLS`, `Nemotron 3.5 Super VL`, and `Nemotron Cascade 3 LoRA` reducing worst-case
> restraint violations by 3–5 orders of magnitude below `MDGP.jl` Algorithm 3 across all 24
> paper-solved proteins (`87–1,002` atoms, through `1BC9`) and solving all 6 paper-unsolved large
> cases officially.

<!-- markdownlint-disable-next-line MD013 -->
| Method / Agent Workflow | Regime | Valid Submissions | Official Pass (Valid Stereo, $\mathrm{MDE} \le 10^{-3}$) | Strict Pass (Valid Stereo, $\mathrm{MDE} \le 10^{-4}$, $\mathrm{LDE} \le 10^{-2}$) | Paper-Unsolved Official (`6` cases) | Paper-Unsolved Strict (`6` cases) | Median `LDE` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | ---: |
| `MDjeep` *(Branch-and-Prune)* | CPU (`7,200 s` cap; 11 timeouts) | 19/30 (63.3%) | 19/30 (63.3%) | 3/30 (10.0%) | 0/6 (0.0%) | 0/6 (0.0%) | $2.49 \times 10^{-2}$ |
| `MDGP.jl` Algorithm 3 *(Julia SPG, 50 starts)* | CPU constructive multi-start | **30/30 (100%)** | 24/30 (80.0%) | 1/30 (3.3%) | 0/6 (0.0%) | 0/6 (0.0%) | $3.77 \times 10^{-2}$ |
| `cuNLS` *(Coupled Homotopy)* | Deterministic GPU (`146.9 s` total) | **30/30 (100%)** | **30/30 (100%)** | 27/30 (90.0%) | **6/6 (100%)** | 3/6 (50.0%)\* | $\mathbf{6.48 \times 10^{-6}}$ |
| `Nemotron 3.5 Super VL` *(Teacher)* | `cuNLS` harness (Zero-Shot) | **30/30 (100%)** | **30/30 (100%)** | **28/30 (93.3%)** | **6/6 (100%)** | **5/6 (83.3%)** | $6.52 \times 10^{-6}$ |
| `Nemotron Cascade 3` *(Zero-Shot)* | `cuNLS` harness (30B-A3B, avg `11.6` turns) | 29/30 (96.7%) | 29/30 (96.7%) | 24/30 (80.0%) | **6/6 (100%)** | 4/6 (66.7%) | $9.11 \times 10^{-6}$ |
| `Nemotron Cascade 3 LoRA` | `cuNLS` harness (30B-A3B + LoRA, avg `8.1` turns) | **30/30 (100%)** | **30/30 (100%)** | 26/30 (86.7%) | **6/6 (100%)** | 2/6 (33.3%) | $7.25 \times 10^{-6}$ |

> **\*Footnote:** Across single-sweep and two-sweep coupled NeRF configurations, pure `cuNLS`
> reaches strict $\mathrm{LDE} \le 10^{-2}$ on **5 of the 6** paper-unsolved proteins (`2VB5`,
> `1A66`, `1JCU`, `1EZA`, and 1,347-atom `1AH2` at $\mathrm{LDE} = 3.25 \times 10^{-3}$), while
> `Nemotron 3.5 Super VL` solves `5/6` strictly including `1AP8`
> ($\mathrm{LDE} = 4.84 \times 10^{-3}$), and `Nemotron Cascade 3 LoRA` solves all **`24/24`
> paper-solved proteins strictly**, plus `2VB5` and `1,297`-atom `1EZA` (`LDE = 9.03e-6`),
> for `26/30` strict (`30/30` officially).

### 4.2 Per-Protein Breakdown on the 6 Paper-Unsolved Large Proteins (502–1,347 Atoms)

Every instance below failed `MDGP.jl` [Algorithm 3](https://arxiv.org/html/2510.19970#S3.SS2.SSS3)
($\mathrm{MDE} \gt 10^{-3}$ across all 50 constructive starts) and timed out at $7{,}200\text{ s}$
in `MDjeep` in [Table 1](https://arxiv.org/html/2510.19970#S4.T1) of Secchin et al.
([arXiv:2510.19970](https://arxiv.org/abs/2510.19970)):

| PDB ID | Atoms ($N$) | Edges ($M$) | Torsions ($D_{\mathrm{var}}$) | `MDGP.jl` Alg. 3 (`MDE` / `LDE`) | `cuNLS` (`MDE` / `LDE`) | `Nemotron 3.5 Super VL` (`MDE` / `LDE`) | `Nemotron Cascade 3` (`MDE` / `LDE`) | `Nemotron Cascade 3 LoRA` (`MDE` / `LDE`) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `2VB5` | 502 | 2,268 | 199 | `1.06e-3` / `5.10e-2` *(Fail)* | `6.76e-7` / `9.31e-4` *(Strict ✓)* | **`1.60e-8` / `9.75e-6`** *(Strict ✓)* | `1.04e-7` / `4.36e-5` *(Strict ✓)* | `1.49e-5` / `7.49e-3` *(Strict ✓)* |
| `1A66` | 892 | 4,023 | 355 | `1.70e-3` / `4.59e-2` *(Fail)* | **`2.70e-8` / `7.49e-6`** *(Strict ✓)* | `3.60e-8` / `1.61e-5` *(Strict ✓)* | `3.10e-8` / `8.90e-6` *(Strict ✓)* | `2.31e-4` / `5.49e-2` *(Official ✓)* |
| `1JCU` | 1,042 | 4,774 | 415 | `1.71e-3` / `5.93e-2` *(Fail)* | `3.99e-5` / `3.02e-2` *(Official ✓)* | `3.60e-8` / `1.60e-5` *(Strict ✓)* | **`3.40e-8` / `9.64e-6`** *(Strict ✓)* | `1.84e-4` / `6.46e-2` *(Official ✓)* |
| `1AP8` | 1,067 | 5,047 | 425 | `1.93e-3` / `7.94e-2` *(Fail)* | `4.27e-5` / `3.78e-2` *(Official ✓)* | **`1.77e-6` / `4.84e-3`** *(Strict ✓)* | `2.01e-5` / `2.38e-2` *(Official ✓)* | `2.40e-4` / `6.93e-2` *(Official ✓)* |
| `1EZA` | 1,297 | 6,138 | 517 | `1.29e-3` / `4.99e-2` *(Fail)* | `1.70e-8` / `9.03e-6` *(Strict ✓)* | `1.50e-8` / `9.28e-6` *(Strict ✓)* | `1.40e-8` / `9.28e-6` *(Strict ✓)* | **`1.30e-8` / `9.03e-6`** *(Strict ✓)* |
| `1AH2` | 1,347 | 6,427 | 537 | `3.65e-3` / `8.41e-2` *(Fail)* | `2.13e-4` / `1.44e-1` *(Official ✓)* | **`1.20e-4` / `4.07e-2`** *(Official ✓)* | `7.50e-4` / `2.41e-1` *(Official ✓)* | `7.19e-4` / `2.61e-1` *(Official ✓)* |

---

## 5. Disjoint Synthetic + DAGGER LoRA Recipe and Blind Generalization

Inspecting zero-shot `Nemotron Cascade 3` (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) transcripts
across sparse NMR, dense all-pairs van der Waals (`0/16` strict zero-shot), and large RCSB NMR
(`3/8` strict zero-shot) benchmarks reveals three recurring failure modes:

1. **Unproductive cross-manifold thrashing:** Oscillating repeatedly between `solve_cartesian_stage`
   and `solve_torsion_stage` without diagnosing restraint-band strain or chiral parity flips,
   exhausting the 18-turn budget before calling `submit_conformation` (e.g., `1J0F`, `1UAO`, `1ID6`).
2. **Dense van der Waals steric trapping:** Applying unscheduled global Cartesian solves on dense
   $\binom{N}{2}$ steric cages instead of staged sequence-separation continuation followed by
   coupled box-bounded NeRF refinement (`0/16` strict zero-shot on All-Pairs VdW).
3. **Accepting loose official candidates without Stage B polish:** Submitting candidates with
   $\mathrm{LDE} \sim 2\text{-}30 \times 10^{-2}$ instead of inspecting top restraint violations
   and running targeted coupled NeRF torsion/chirality recovery.

To eliminate all three failure modes, `cunls_mdgp/synthetic.py` and `cunls_mdgp/sft.py` provide a
single, self-contained synthetic post-training pipeline **without touching a single real PDB
structure**:

* **Bundled Synthetic Proteins & Sharded SFT Dataset (`data/synthetic_proteins/` & `data/sft_dataset/`):**
  To let users run LoRA post-training immediately (with every file under `2.2 MiB`), this directory
  ships:
  * **`data/synthetic_proteins/`** — 3 ready-to-load procedural protein examples (`SYNTH_MIXED_90`,
    dense all-pairs VdW `SYNTH_VDW_100`, and `SYNTH_HELIX_320`) in standard `I_*.dat` / `T_*.dat`
    format (`0` real PDBs).
  * **`data/sft_dataset/`** — the complete **`437`-episode SFT dataset** split into
    `train_part1.jsonl` (`133` episodes), `train_part2.jsonl` (`132` episodes), `train_part3.jsonl`
    (`132` episodes; **`397` training episodes / `2,351` turns** total), and `val.jsonl` (**`40`
    validation episodes / `279` turns**), collected using large Nemotron models alongside adaptive
    sequence-separation continuation and DAGGER recovery (`0` overlap with all `58` benchmark PDBs).
* **Streaming FP8-Expert + Attention & Shared-Expert LoRA Trainer (`cunls_mdgp/sft.py`):** Streams
  `Nemotron-Labs-Cascade-3-30B-A3B` (`52` hybrid layers: `23` Mamba-2, `23` MoE with `128` routed +
  `1` shared expert, `6` Attention) onto visible GPUs, quantizing all `5,888` routed MoE expert
  matrices on the fly into 1-byte `float8_e4m3fn` buffers (`31.48 GiB` total VRAM across `1` or `N`
  GPUs via `--devices auto`) while training a **`6,578,176`-parameter BF16 rank-16 LoRA adapter**
  across all **`29` Attention + MoE `shared_experts` layers** (`q_proj, k_proj, v_proj, o_proj,
  up_proj, down_proj`) in `280` optimizer steps (~1 epoch, `max_length=16384`), fully compatible
  with `vLLM` Punica LoRA (`TP >= 1`).

### 5.1 Synthetic Protein Generation and Teacher Trajectory Collection

Users who want to generate new synthetic proteins (`48–1,350` atoms) and collect additional
`<think>` + tool-call trajectories from any OpenAI-compatible provider can run the reference loop
below. Each stored SFT JSONL row records `instance`, `strict_pass`, `target_assistant_indices`
(which assistant turns receive cross-entropy supervision), `tools`, and `messages` (preserving
`reasoning_content` and `tool_calls`), validated through `filter_sft_episode`.

* **Coarse Token Budget per Synthetic Example:** A typical solved synthetic episode takes **`~7–9`
  tool-calling turns**, consuming roughly **`~30k–45k` cumulative billed API tokens** per protein
  (`~28k–40k` cumulative input prompt tokens across turns with tool schemas and observations +
  `~2k–4k` `<think>` and tool-call output tokens; final serialized JSONL transcript length is
  `~5k–6k` tokens).

<details>
<!-- markdownlint-disable-next-line MD013 -->
<summary><b>Show reference Python code: synthetic protein generation, OpenAI-compatible rollout loop, and SFT filtering</b></summary>

```python
import json, os
from pathlib import Path
from openai import OpenAI
from cunls_mdgp import filter_sft_episode, make_synthetic_mdgp_instance, save_mdgp_instance
from cunls_mdgp.evaluate import _validate_endpoint_security
from cunls_mdgp.harness import MDGPHarness, SYSTEM_PROMPT, _json_safe, tools

# (a) Generate a procedural polypeptide MDGP instance and optionally export I_*.dat / T_*.dat files
inst, _coords_gt = make_synthetic_mdgp_instance(
    n_residues=48, seed=1024, fold_family="mixed", all_pairs_vdw=False, ambiguous_sign_prob=0.35
)
save_mdgp_instance(inst, Path("./outputs/custom_synthetic_proteins"))

# (b) Solve the synthetic instance via any OpenAI-compatible chat-completions endpoint
base_url = os.environ.get("OPENAI_BASE_URL", "https://api.example.com/v1")
api_key = os.environ.get("OPENAI_API_KEY", "token-local")
_validate_endpoint_security(base_url, api_key)
client = OpenAI(base_url=base_url, api_key=api_key)
harness = MDGPHarness(inst, device="cuda:0")
tool_schemas = tools()
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {
        "role": "user",
        "content": (
            f"Solve molecular distance geometry instance '{inst.name}'. "
            "Inspect the public restraint graph, construct and refine candidate conformations "
            "with cuNLS, verify stereochemical validity and residual distance strain, and "
            "explicitly call submit_conformation before finishing."
        ),
    },
]

for _turn in range(16):
    if harness.done:
        break
    resp = client.chat.completions.create(
        model="<your-reasoning-model>",
        messages=messages,
        tools=tool_schemas,
        tool_choice="auto",
        temperature=0.55,
        top_p=0.95,
        max_tokens=4096,
    )
    msg = resp.choices[0].message
    entry = {"role": "assistant", "content": msg.content or ""}
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    if isinstance(reasoning, str) and reasoning.strip():
        entry["reasoning_content"] = reasoning
    executed_calls = []
    tool_msgs = []
    for tc in msg.tool_calls or []:
        executed_calls.append(tc.model_dump())
        result = harness.execute(tc.function.name, tc.function.arguments or "{}")
        tool_msgs.append(
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.function.name,
                "content": json.dumps(_json_safe(result), allow_nan=False),
            }
        )
        if harness.done:
            break
    if executed_calls:
        entry["tool_calls"] = executed_calls
    messages.append(entry)
    messages.extend(tool_msgs)

# (c) Validate and format for SFT (returns None if unsolved or redundant; else JSONL-ready dict)
sft_row = filter_sft_episode(
    instance_name=inst.name,
    n_atoms=inst.n_atoms,
    n_residues=48,
    outcome=harness.episode_outcome(),
    raw_messages=messages,
    tool_schemas=tool_schemas,
    enable_thinking=True,
)
if sft_row is not None:
    Path("./outputs/custom_train.jsonl").open("a", encoding="utf-8").write(json.dumps(sft_row) + "\n")
```

</details>

> **Practical Sampling & Solver `top_k` Recommendations:**
>
> * **Teacher sampling (`temperature ∈ [0.25, 0.80]`, `top_p ∈ [0.90, 0.96]`):** ~`2×` more unique
>   multi-stage homotopy, robust-loss (`huber`/`cauchy`), and recovery plans than greedy/low-`T`
>   (`< 0.25`) while keeping **`75–85%` post-filter yield**. Avoid `T ≥ 0.90` (redundant
>   post-convergence calls spike).
> * **Ensemble width (`solve_torsion_stage(top_k ∈ {6, 8, 12})`,
>   `sample_conformations(count ∈ {48, 64, 96})`):** Preserves alternative chiral basins on dense
>   VdW and large backbones (`>99%` filter survival). Avoid `top_k ≤ 2` or `count < 48` (collapses
>   chiral diversity early).

### 5.2 Synthetic + DAGGER LoRA Fine-Tuning and Evaluation

```bash
# 1. Train rank-16 Attention + shared-expert LoRA directly on the bundled 397-episode dataset
PYTHONPATH=python/examples/scientific_agents/mdgp \
    python -m cunls_mdgp.sft train \
    --model /path/to/Nemotron-Labs-Cascade-3-30B-A3B \
    --train-data python/examples/scientific_agents/mdgp/data/sft_dataset/train_part*.jsonl \
    --val-data python/examples/scientific_agents/mdgp/data/sft_dataset/val.jsonl \
    --output ./outputs/mdgp_cascade3_lora \
    --lora-rank 16 --lora-alpha 32 --steps 280 --grad-accum 8 --lr 1.2e-4 \
    --max-length 16384 --enable-thinking \
    --target-modules q_proj k_proj v_proj o_proj up_proj down_proj

# 2. Serve the trained PEFT adapter in vLLM (--enable-lora) and evaluate
MODEL_DIR=/path/to/Nemotron-Labs-Cascade-3-30B-A3B
vllm serve "$MODEL_DIR" \
    --served-model-name nemotron-cascade-3 \
    --api-key token-local --host 127.0.0.1 --port 10005 \
    --tensor-parallel-size 2 --max-model-len 32768 \
    --dtype bfloat16 --trust-remote-code \
    --mamba-cache-mode align --mamba-ssm-cache-dtype float32 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser nano_v3 \
    --reasoning-parser-plugin "$MODEL_DIR/scripts/nano_v3_reasoning_parser.py" \
    --enable-lora --max-lora-rank 16 --lora-dtype bfloat16 \
    --lora-modules nemotron-cascade-3-mdgp=./outputs/mdgp_cascade3_lora/adapter-best

PYTHONPATH=python/examples/scientific_agents/mdgp \
    python -m cunls_mdgp.evaluate \
    --dataset-root ./MDGP.jl/data \
    --mode llm \
    --base-url http://127.0.0.1:10005/v1 \
    --model nemotron-cascade-3-mdgp \
    --api-key token-local --thinking on --max-turns 18 --max-tokens 4096 \
    --output ./outputs/mdgp_eval_cascade3_lora
```

<p align="center">
  <!-- markdownlint-disable-next-line MD013 -->
  <img src="assets/cascade3_lora_training_and_ablation.png" alt="Zero-Leakage Synthetic LoRA Training Curve and 54-Protein Progression" width="100%">
</p>

> **Figure 3 — Synthetic LoRA Training & 54-Protein Progression.** **(a)** Supervised `<think>` +
> tool-call cross-entropy loss across `280` optimizer steps (`grad_accum=8`) on `397` synthetic
> training episodes (`2,351` actions; `40` held-out validation episodes / `279` actions / `45,105`
> tokens, `0` real PDBs), reducing held-out `val_loss` monotonically from `0.4253 → 0.1071`
> (`4.0×` drop). **(b)** Aggregate solve rates across all `54` solvable NMR benchmark proteins
> (`30 MDGP.jl + 16 All-Pairs VdW + 8 Large RCSB`): synthetic LoRA lifts `Nemotron Cascade 3` from
> `85.2% → 98.1%` official, `63.0% → 81.5%` high-precision ($\mathrm{MDE} \le 10^{-4}$), and
> `50.0% → 68.5%` strict while reducing mean episode length by `30%` (`13.7 → 9.6` turns).

| Method / Agent Workflow | Aggregate Official (`54` PDBs) | Aggregate High-Precision ($\mathrm{MDE} \le 10^{-4}$) | Aggregate Strict (`54` PDBs) | Mean Turns / Protein |
| --- | :---: | :---: | :---: | ---: |
| `cuNLS` *(Coupled Homotopy)* | **54/54 (100.0%)** | 46/54 (85.2%) | **39/54 (72.2%)** | — |
| `Nemotron 3.5 Super VL` *(Teacher)* | **54/54 (100.0%)** | **49/54 (90.7%)** | **39/54 (72.2%)** | `10.1` |
| `Nemotron Cascade 3` *(Zero-Shot)* | 46/54 (85.2%) | 34/54 (63.0%) | 27/54 (50.0%) | `13.7` |
| `Nemotron Cascade 3 LoRA` *(Rank-16)* | 53/54 (98.1%) | 44/54 (81.5%) | 37/54 (68.5%) | **`9.6`** |

### 5.3 Zero-Retraining Generalization on Two Blind NMR Benchmarks (24 Unseen Proteins)

Because `SYNTH_*` training proteins were procedurally generated, a critical question is whether the
frozen rank-16 LoRA adapter learned generalizable **homotopy + chirality-recovery reasoning** rather
than memorizing `MDGP.jl`'s restraint density. We evaluated the **exact same frozen
`Nemotron Cascade 3 LoRA` adapter** (`val_loss = 0.10706`, zero retraining, zero hyperparameter or
prompt edits) on two independent blind out-of-distribution (OOD) benchmarks:

1. **Blind OOD Benchmark #1 — 16 Unseen All-Pairs VdW PDB Proteins**
   ([`wdarocha/benchmarks`](https://github.com/wdarocha/benchmarks/tree/main/ibp-iabp-itbp), da
   Rocha et al., [arXiv:2508.09143](https://arxiv.org/abs/2508.09143)): `52–202` atoms (`1N9U`,
   `2M6C`, `2RLG`, `2JMY`, `2M4K`, `1KUW`, `1KZS`, `2O3P`, `1UAO`, `1DNG`, `1ID6`, `1O53`, `2JPK`,
   `1CKZ`, `2JOF`, `1TOS`) featuring **dense all-pairs van der Waals lower bounds** ($\binom{N}{2}$
   pairs, up to `20,301` edges per protein — 3–10× denser than `MDGP.jl`), N-terminal
   tri-protonated `H1`/`H2`/`H3` topology, and ~80% unassigned chiral signs ($s_i = 0$), compared
   directly against published **12-hour (`43,200 s` CPU/protein)** Interval Branch-and-Prune
   baselines (`iABP` and `iTBP`).
2. **Blind OOD Benchmark #2 — 8 Unseen Large [RCSB PDB](https://www.rcsb.org/) Solution-NMR
   Proteins** (`537–1,107` atoms, `ddgpHCorder1` via
   [`wdarocha/pdb-parser`](https://github.com/wdarocha/pdb-parser)): Experimental NMR depositions
   parsed directly from RCSB PDB (`1F40`, `1JWE`, `1E8L`, `1CFE`, `1SGO`, `1RCH`, `1OCA`, `2M8P`),
   **every single one above `MDGP.jl`'s 502-atom failure threshold**.

<p align="center">
  <!-- markdownlint-disable-next-line MD013 -->
  <img src="assets/cascade3_mdgp_blind_generalization.png" alt="Blind Out-of-Distribution Generalization on 24 Unseen NMR Proteins" width="100%">
</p>

> **Figure 4 — Blind Out-of-Distribution Generalization.** **(a)** On 16 unseen All-Pairs VdW PDB
> proteins ([arXiv:2508.09143](https://arxiv.org/abs/2508.09143)), `Nemotron Cascade 3 LoRA`
> improves over zero-shot `Nemotron Cascade 3` from `68.8% → 93.8%` official, `25.0% → 75.0%` at
> $\mathrm{MDE} \le 10^{-4}$, and **`0.0% → 37.5%` strict (`6/16`)** — achieving the **highest
> strict solve rate of any method tested** (ahead of both `cuNLS` and `Nemotron 3.5 Super VL` at
> `5/16 = 31.2%`, and 12-hour CPU `iABP`/`iTBP` at `0/16`). **(b)** On 8 unseen large RCSB NMR
> proteins (`537–1,107` atoms), `Nemotron Cascade 3 LoRA` lifts solve rates from `75.0% → 100.0%`
> official and `37.5% → 62.5%` strict (`42%` fewer turns than zero-shot, including 1,107-atom
> `2M8P` to $\mathrm{LDE} = 7.66 \times 10^{-6}$ in 6 turns).

<!-- markdownlint-disable-next-line MD013 -->
| Blind Out-of-Distribution Benchmark | Method / Workflow | Official Pass (Valid Stereo, $\mathrm{MDE} \le 10^{-3}$) | High-Precision ($\mathrm{MDE} \le 10^{-4}$) | Strict Pass (Valid Stereo, $\mathrm{MDE} \le 10^{-4}$, $\mathrm{LDE} \le 10^{-2}$) | Median `MDE` | Median `LDE` |
| --- | --- | :---: | :---: | :---: | ---: | ---: |
| **Blind #1: 16 All-Pairs VdW PDBs** *(arXiv:2508.09143, up to 20,301 edges)* | `iABP` *(Published 12h CPU)* | 14/16 (87.5%) | 14/16 (87.5%) | 0/16 (0.0%) | `4.19e-5` | `1.13e-1` |
| | `iTBP` *(Published 12h CPU)* | **16/16 (100%)** | **16/16 (100%)** | 0/16 (0.0%) | `4.54e-5` | `1.07e-1` |
| | `cuNLS` *(`28.4 s` total)* | **16/16 (100%)** | 12/16 (75.0%) | 5/16 (31.2%) | **`1.02e-5`** | **`2.88e-2`** |
| | `Nemotron 3.5 Super VL` *(Teacher)* | **16/16 (100%)** | 14/16 (87.5%) | 5/16 (31.2%) | `2.56e-5` | `3.33e-2` |
| | `Nemotron Cascade 3` *(Zero-Shot, `18.0` turns)* | 11/16 (68.8%) | 4/16 (25.0%) | 0/16 (0.0%) | `2.88e-4` | `1.84e-1` |
| | `Nemotron Cascade 3 LoRA` *(`12.6` turns)* | 15/16 (93.8%) | 12/16 (75.0%) | **6/16 (37.5%)** | `1.62e-5` | `3.34e-2` |
| **Blind #2: 8 Large RCSB NMR PDBs** (`537–1,107` atoms, all $\gt 502$) | `cuNLS` *(`144.0 s` total)* | **8/8 (100%)** | **7/8 (87.5%)** | **7/8 (87.5%)** | **`1.55e-8`** | **`8.72e-6`** |
| | `Nemotron 3.5 Super VL` *(Teacher)* | **8/8 (100%)** | 6/8 (75.0%) | 6/8 (75.0%) | `2.80e-8` | `1.74e-5` |
| | `Nemotron Cascade 3` *(Zero-Shot, `15.4` turns)* | 6/8 (75.0%) | 4/8 (50.0%) | 3/8 (37.5%) | `3.75e-4` | `5.92e-2` |
| | `Nemotron Cascade 3 LoRA` *(`9.0` turns)* | **8/8 (100%)** | 5/8 (62.5%) | 5/8 (62.5%) | `2.56e-7` | `1.16e-4` |

---

## 6. Trajectory Case Studies, Continuous-Manifold Boundary, and Package Layout

### 6.1 Recorded Agent Trajectories on `1BC9` (1,002 Atoms) and `1E8L` (647-Atom Blind RCSB OOD)

<p align="center">
  <!-- markdownlint-disable-next-line MD013 -->
  <img src="assets/cascade3_mdgp_trajectory_case_studies.png" alt="Recorded Tool-Step LDE Trajectories on 1BC9 and 1E8L_HC1" width="100%">
</p>

> **Figure 5 — Recorded Tool-Step Trajectories.** Best-candidate `LDE` (relative, log scale) across
> issued tool calls on two large NMR proteins. **(a) `1BC9`** ($N = 1{,}002$, $M = 4{,}674$,
> `MDGP.jl`): Zero-shot `Nemotron Cascade 3` spends 18 turns bouncing between Cartesian and torsion
> stages without untangling the 1,002-atom backbone, stalling at $\mathrm{LDE} = 2.75 \times 10^{-2}$
> (and submitting $2.29 \times 10^{-1}$, Fail strict). `Nemotron Cascade 3 LoRA` runs medium-range
> Cartesian continuation (`max_seq_sep=5`, Step 3) followed by coupled Stage B NeRF torsion
> refinement (`Step 4`), dropping `LDE` to **`9.88e-6` (`MDE = 3.20e-8`, Strict Pass)** in just
> **7 turns** (`2.6×` fewer turns than zero-shot), matching `Nemotron 3.5 Super VL`. **(b)
> `1E8L_HC1`** ($N = 647$, $M = 3{,}121$, Blind RCSB NMR OOD #2): Zero-shot `Nemotron Cascade 3`
> stalls across 18 turns at $\mathrm{LDE} = 1.60 \times 10^{-1}$ (`3.26e-1` submitted, Fail
> official & strict). `Nemotron Cascade 3 LoRA` executes a 3-stage Cartesian homotopy (`Steps 4–6`),
> submits $\mathrm{LDE} = 1.17 \times 10^{-1}$ at `Step 10`, diagnoses the remaining residual
> violation, and **self-corrects via Stage B coupled torsion refinement at `Step 11`** down to
> **`9.12e-6` (`MDE = 2.30e-8`, Strict Pass)** — `48×` tighter than `Nemotron 3.5 Super VL`
> ($4.35 \times 10^{-4}$). Similarly, on dense All-Pairs VdW `1O53`, `Nemotron Cascade 3 LoRA`
> reaches $\mathrm{LDE} = 1.57 \times 10^{-5}$ in 7 turns (`2,900×` tighter than
> `Nemotron 3.5 Super VL`'s $4.57 \times 10^{-2}$).

### 6.2 Continuous-vs.-Combinatorial Boundary (`ddgpHCorder9`) and Future Directions

Alongside the 8 large `ddgpHCorder1` RCSB proteins above, we also tested 4 alternate-ordering
`ddgpHCorder9` stress instances (`1P7E`, `1D3Z`, `1GHH`, `1X0O`, `282–597` atoms). All continuous
workflows (`cuNLS`, `Nemotron 3.5 Super VL`, `Nemotron Cascade 3`, and `Nemotron Cascade 3 LoRA`)
plateau at $\mathrm{MDE} \approx 2.6\text{-}5.5 \times 10^{-3}$ (`0/4` official). Root-cause kinematic
inspection explains why: in `ddgpHCorder9`, rigid zero-width torsions ($C_r^{\alpha}$ at
$c_i \approx 177.3^\circ, w_i = 0$ and $N_r$ at $c_i \approx 2\text{-}6^\circ, w_i = 0$) step
*across* flexible $H_r$ atoms ($w_i \approx 40.5^\circ$), yielding zero 4-clique rigid-pocket parity
locks (`deduced_rigid_signs = 0`) while keeping binary $\pm 1$ rigid signs fixed during continuous
Stage B optimization.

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

### 6.3 Package Layout and Harness

#### Seven Typed Scientific Tools (`cunls_mdgp/harness.py`)

`MDGPHarness` exposes 7 domain-typed tools backed by an immutable candidate ledger (`ens-*`
ensembles and `cand-*` conformations):

| Tool | Key Arguments | Public Evidence Returned | Agent's Scientific Decision |
| --- | --- | --- | --- |
| `inspect_restraint_graph` | `{}` | Atom/residue counts, edge counts by sequence range, covalent/VdW/NOE split, $D_{\mathrm{var}}$, deduced rigid signs | Choose ensemble size $B$ and sequence-separation continuation schedule |
| `sample_conformations` | `mode`, `count` (4–128), `temperature`, `seed` | Saved `ensemble_id`, best `candidate_id`, initial `MDE`/`LDE`/strain quantiles | Select `constructive`, `random_coil`, or `mixed` basin initialization |
| `solve_cartesian_stage` | `source_id`, `max_seq_sep`, weights, `loss`, `max_iterations` | New `ensemble_id` & `candidate_id`, `pycunls` LM summary, `MDE`/`LDE`/chirality stats | Untangle local ($\Delta \le 8, 24, 60$) before global ($\Delta = \infty$) NOE restraints; apply `huber`/`cauchy` under high strain |
| `solve_torsion_stage` | `source_id`, `top_k`, `flip_atoms`, `loss`, `max_inner_iterations`, `window_sweeps` | Exact stereochemical NeRF `ensemble_id` & `candidate_id`, AL summary, `MDE`/`LDE` | Project onto exact covalent geometry; flip targeted $s_i = 0$ chiral signs (`flip_atoms`) to escape mirror traps |
| `inspect_candidate` | `candidate_id` | Violation breakdown by sequence range, top violated edges, **coupled ambiguous sign atoms** (`s_i == 0`) | Diagnose whether residual `LDE` stems from global fold strain or a discrete local chirality sign lock |
| `compare_candidates` | Optional `candidate_ids` | Ranked candidate ledger (`mde`, `lde`, `violated_edges`, `stereochemical_valid`) | Roll back to the lowest-violation stereochemically valid conformation |
| `submit_conformation` | `candidate_id` | Sanitized residual summary and remaining submission budget ($\le 5$ attempts) | Commit final structure or trigger post-feedback recovery |

#### Repository Structure

* `cunls_mdgp/kinematics.py` — Pure-Python/NumPy `MDGP.jl` parser, exact `float64` NeRF
  forward/inverse kinematics, 4-clique rigid-pocket sign parity deduction, and
  stereochemical/`MDE`/`LDE` evaluator.
* `cunls_mdgp/gpu_solver.py` — NVIDIA Warp analytic Jacobian kernels and batched `pycunls` solvers:
  Stage A sparse 3D Cartesian sequence-separation homotopy (`pycunls.LevenbergMarquardtMinimizer`)
  and Stage B coupled box-bounded NeRF internal-torsion refinement
  (`pycunls.AugmentedLagrangianMinimizer` + `BlockSparseCholesky`).
* `cunls_mdgp/harness.py` — Stateful 7-tool scientific episode ledger with zero benchmark-threshold
  leakage and explicit-submission grading.
* `cunls_mdgp/evaluate.py` — Multi-worker CLI benchmark runner supporting OpenAI-compatible LLM
  endpoints (`--mode llm`) and deterministic non-LLM ablation (`--mode fixed-workflow`).
* `cunls_mdgp/synthetic.py` & `cunls_mdgp/sft.py` — Disjoint procedural tertiary protein generator
  (`48–1,350` atoms), `I_*.dat`/`T_*.dat` exporter (`save_mdgp_instance`), OpenAI-compatible SFT
  episode filter (`filter_sft_episode`), and streaming FP8-expert + Attention/shared-expert LoRA
  trainer (`train`).
* `data/synthetic_proteins/` — 3 ready-to-load synthetic protein examples (`SYNTH_MIXED_90`,
  `SYNTH_VDW_100`, `SYNTH_HELIX_320`) in `MDGP.jl` format (`0` real PDBs).
* `data/sft_dataset/` & `data/sample_sft_trajectories.jsonl` — Full `437`-episode SFT dataset split
  into `< 2.2 MiB` shards (`train_part1..3.jsonl` = `397` episodes; `val.jsonl` = `40` episodes)
  collected on large Nemotron models alongside adaptive continuation and DAGGER recovery (`0`
  benchmark PDBs), plus a 4-row quick-inspection sample file.
* `tests/test_mdgp.py` — Self-contained `pytest` suite verifying `pycunls.check_jacobians`,
  `> 100`-torsion coupled `BlockSparseCholesky` solves, harness non-leakage, endpoint security, and
  SFT PDB-disjointness guards.
