# Scientific Agent Harnesses on cuNLS

This directory collects end-to-end **scientific discovery and inverse-modeling agent harnesses**
powered by `cuNLS` (`pycunls`). Each task pairs an LLM hypothesis-generation loop with batched,
GPU-accelerated nonlinear least-squares solvers, analytic or NVIDIA Warp Jacobians, and domain-safe
candidate ledgers.

Every task lives in its own self-contained subdirectory with:
- A technical report & user guide (`README.md`) covering problem formulation, `cuNLS`
  parameterization, harness architecture, benchmark results, and trajectory case studies.
- Clean, standalone Python harness and GPU solver modules (`pycunls` + NVIDIA Warp).
- Automated numerical and public-contract unit tests (`tests/`).

## Available Harnesses

| Task / Benchmark | Scientific Domain | `cuNLS` Formulation | Evaluated Agent | Benchmark Solve Rate (Baseline → `cuNLS` Harness) | Directory |
| --- | --- | --- | --- | --- | --- |
| [**Stargazer**](https://arxiv.org/abs/2604.15664v2) | Multi-planet exoplanet radial-velocity (RV) discovery & orbital fitting | Regular $(u, v)$ eccentric-longitude `WarpFactorBatch` + `VectorStateBatch` with partitioned multi-start LM (`set_problem_partition`) | Nemotron 30B ([`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), local FP8) | **4.4% → 28.3%** overall (**6.4×**, `16/360 → 102/360`) · **15.0% → 78.3%** Easy | [`stargazer/`](stargazer/README.md) |
| [**MDGP.jl**](https://arxiv.org/abs/2510.19970) | 3D protein NMR structure determination from noisy distance & torsion intervals (`87–1,347` atoms) | Dual-manifold Stage A 3D Cartesian homotopy (`VectorStateBatch3` + Blondel–Karplus `WarpFactorBatch`) & Stage B coupled box-bounded NeRF torsion AL (`AugmentedLagrangianMinimizer` + `BlockSparseCholesky`) | Local [`NVIDIA-Nemotron-3-Nano-30B-A3B-FP8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8) (+ disjoint synthetic LoRA) & `Nemotron-3.5-Super-VL` | **80.0% → 100.0%** official (`30/30`, incl. **6/6** paper-unsolved `502–1,347` N) · **3.3% → 90.0% / 93.3%** strict ($\mathrm{LDE} \le 10^{-2}$ Å) | [`mdgp/`](mdgp/README.md) |

## Design Conventions Across Harnesses

1. **Strict public-only boundary:** Harnesses expose only benchmark-permitted public observations;
   hidden ground-truth parameters, simulation seeds, and catalog references are never accessible to
   initialization, ranking, or model feedback.
2. **Batched multi-start GPU optimization:** Rather than asking an LLM to write fragile numerical
   loops in a raw REPL, each tool call packs candidate parameter hypotheses and multi-start
   perturbations into a partitioned `pycunls.Problem` solved in parallel on the GPU.
3. **Self-explaining diagnostics & persistent ledgers:** Native `pycunls` convergence summaries,
   rank checks, and physical residual metrics are retained in an episode ledger so agents can
   compare hypotheses, refine discrete symmetry branches, and recover cleanly after submission
   feedback.
