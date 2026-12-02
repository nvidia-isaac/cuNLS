# Scientific Agent Harnesses on cuNLS

This directory collects end-to-end **scientific discovery and inverse-modeling agent harnesses** powered by `cuNLS` (`pycunls`). Each task pairs an LLM hypothesis-generation loop with batched, GPU-accelerated nonlinear least-squares solvers, analytic or NVIDIA Warp Jacobians, and domain-safe candidate ledgers.

Every task lives in its own self-contained subdirectory with:
- A technical report & user guide (`README.md`) covering problem formulation, `cuNLS` parameterization, harness architecture, benchmark results, and trajectory case studies.
- Clean, standalone Python harness and GPU solver modules (`pycunls` + NVIDIA Warp).
- Automated numerical and public-contract unit tests (`tests/`).

## Available Harnesses

| Task / Benchmark | Scientific Domain | `cuNLS` Formulation | Evaluated Agent | Official Solve Rate (Default → `cuNLS` Harness) | Directory |
| --- | --- | --- | --- | --- | --- |
| [**Stargazer**](https://arxiv.org/abs/2604.15664v2) | Multi-planet exoplanet radial-velocity (RV) discovery & orbital fitting | Regular $(u, v)$ eccentric-longitude `WarpFactorBatch` + `VectorStateBatch` with partitioned multi-start LM (`set_problem_partition`) | Nemotron 30B ([`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), local FP8) | **4.4% → 28.3%** overall (**6.4×**, `16/360 → 102/360`) · **15.0% → 78.3%** Easy | [`stargazer/`](stargazer/README.md) |

## Design Conventions Across Harnesses

1. **Strict public-only boundary:** Harnesses expose only benchmark-permitted public observations; hidden ground-truth parameters, simulation seeds, and catalog references are never accessible to initialization, ranking, or model feedback.
2. **Batched multi-start GPU optimization:** Rather than asking an LLM to write fragile numerical loops in a raw REPL, each tool call packs candidate parameter hypotheses and multi-start perturbations into a partitioned `pycunls.Problem` solved in parallel on the GPU.
3. **Self-explaining diagnostics & persistent ledgers:** Native `pycunls` convergence summaries, rank checks, and information criteria (`BIC`, `RMS`, $\chi^2_\nu$) are retained in an episode ledger so agents can compare model orders and recover cleanly after submission feedback.
