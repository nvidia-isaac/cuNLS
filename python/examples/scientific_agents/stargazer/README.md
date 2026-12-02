# Solving Stargazer Exoplanet Inference Tasks with cuNLS

**Technical Report & User Guide · cuNLS-Stargazer Harness**

Stargazer ([Liu et al., arXiv:2604.15664v2](https://arxiv.org/abs/2604.15664v2)) benchmarks AI agents on end-to-end exoplanet discovery from noisy stellar radial-velocity (RV) time series. An agent must determine how many planets orbit a host star and recover their physical orbital elements under irregular sampling, multi-instrument offsets, stellar activity, and strict resource budgets.

This document serves as a self-contained technical overview and user guide for the **cuNLS-Stargazer harness**: a structured agent workflow that pairs LLM hypothesis search with batched, GPU-accelerated nonlinear least-squares orbital fitting in **cuNLS** (`pycunls`).

### Key Takeaways at a Glance

* **Dramatically lifting valid submissions (9.7% → 96.7%) and solved tasks (6.4×):** Under Stargazer's default `PythonREPL` workflow, local Nemotron 30B fails to produce *any* valid submission in **90.3% of episodes** (submitting in only **35/360 = 9.7%** of runs and solving **16/360 = 4.4%**). Equipping the exact same 30B model with the `cuNLS-Stargazer` harness raises valid episode submissions to **348/360 (96.7%)** with **zero execution errors** and lifts official solved episodes to **102/360 (28.3%)** - solving **66** episodes on the first submission and salvaging **36** more via candidate-ledger rollback (**76/360 = 21.1%** under the stricter full-system Equation 5 audit vs. **4.4%** default).
* **Open-weights 30B approaches proprietary frontier models on Easy & Medium:** Even with a compact 30B MoE model (~3B active parameters, thinking disabled), `cuNLS-Stargazer` reaches **78.3%** on Easy - nearly matching **GPT-5.3-codex (80.0%)** and surpassing **Claude-Sonnet-4.6 (68.3%)** - and achieves **26.7%** on Medium, ahead of **Claude-Sonnet-4.6 (22.5%)** and close to **GPT-5.3-codex (30.8%)**.
* **Hard-tier solve rate beats unassisted frontier models and matches skills-assisted proprietary agents:** On Hard tasks, `cuNLS-Stargazer` lifts Nemotron 30B from **0.0% → 16.7%**, beating every unassisted model in Paper Table 1 (**≤ 5.8%**) and matching the reported performance of **Gemini-3.1-Pro** with curated domain `skills.md` assistance (**16.7%** in Paper Table 2), while also solving **1 of 20 (5.0%)** archival Real tasks (**0/20** across all 8 baseline models in Paper Table 1).

### Contents

1. [Stargazer: Scientific Problem and Agent Environment](#1-stargazer-scientific-problem-and-agent-environment)
2. [Formulating Multi-Planet Orbital Fitting in cuNLS](#2-formulating-multi-planet-orbital-fitting-in-cunls)
3. [The cuNLS-Stargazer Harness: Architecture and Step-by-Step Workflow](#3-the-cunls-stargazer-harness-architecture-and-step-by-step-workflow)
4. [Evaluation Protocol, Metrics, and Benchmark Results](#4-evaluation-protocol-metrics-and-benchmark-results)
5. [Trajectory Case Studies: Successes, Failure Modes, and Scientific Limits](#5-trajectory-case-studies-successes-failure-modes-and-scientific-limits)

---

## 1. Stargazer: Scientific Problem and Agent Environment

> **Reference:** Task equations, dataset specifications, and grading rules follow Liu et al., *Stargazer: A Scalable Model-Fitting Benchmark Environment for AI Agents under Astrophysical Constraints* ([arXiv:2604.15664v2](https://arxiv.org/abs/2604.15664v2), CC BY 4.0) and the pinned benchmark repository ([`AIPS-UofT/Stargazer@7c59e57`](https://github.com/AIPS-UofT/Stargazer/tree/7c59e572e15648aeb4965dd39d1f557036cb6b53)).

### 1.1 Radial-Velocity Inference Problem

Gravitational tug from orbiting planets causes a host star to wobble around the system's barycenter, shifting its line-of-sight radial velocity (RV) via the Doppler effect. Following **Equation (1)** of the [Stargazer paper (Section 3)](https://arxiv.org/html/2604.15664v2#S3), the observed stellar radial velocity at time $t$ is modeled as

$$
v(t) = \sum_{p=1}^{N_p} v_p(t; \theta_p) + \gamma + \epsilon(t),
$$

where:
* $N_p \in \mathbb{Z}_{\ge 0}$ is the **unknown** number of planets in the system,
* $v_p(t; \theta_p)$ is the reflex velocity induced by planet $p$ with orbital parameter vector $\theta_p$,
* $\gamma$ is the systemic velocity zero point (replaced by an instrument-specific offset $\gamma_{j(i)}$ when observations span $J$ spectrographs), and
* $\epsilon(t)$ aggregates white photon-noise uncertainties, unmodeled instrumental jitter, and correlated stellar activity.

At the start of an episode, the agent receives the public dataset and stellar mass:

$$
\mathcal{D} = \bigl\lbrace (t_i, y_i, \sigma_i, j(i)) \bigr\rbrace_{i=1}^{N}, \qquad M_\star,
$$

with observation timestamps $t_i$ in days, measured radial velocities $y_i$ in $\mathrm{m/s}$, reported measurement uncertainties $\sigma_i \gt 0$ in $\mathrm{m/s}$, anonymous spectrograph indices $j(i) \in \lbrace 1, \dots, J\rbrace$, and host-star mass $M_\star$ in solar masses ($M_\odot$).

Under non-interacting Keplerian dynamics, planet $p$'s deterministic RV signal is

$$
v_p(t; \theta_p) = K_p \bigl[\cos\bigl(\nu_p(t) + \omega_p\bigr) + e_p \cos \omega_p\bigr],
$$

parameterized by orbital period $P_p \gt 0$, RV semi-amplitude $K_p \gt 0$, eccentricity $e_p \in [0, 1)$, argument of periastron $\omega_p \in [0, 2\pi)$, and mean anomaly $M_{0,p}$ at reference epoch $t_0$. The true anomaly $\nu_p(t)$ is coupled to time through Kepler's transcendental equation for the eccentric anomaly $E_p(t)$:

$$
\begin{aligned}
M_p(t) &= M_{0,p} + \frac{2\pi(t - t_0)}{P_p}, \qquad E_p - e_p \sin E_p = M_p(t), \\
\nu_p &= 2\thinspace\mathrm{atan2}\left(\sqrt{1 + e_p}\sin\frac{E_p}{2}, \sqrt{1 - e_p}\cos\frac{E_p}{2}\right).
\end{aligned}
$$

Because RV observations alone cannot separate orbital inclination $i$ from true mass $m$, Stargazer grades physical submissions via the **minimum mass** $m \sin i$ (in Jupiter masses, $M_{\mathrm{Jup}}$) together with $(P, e, \omega, \lambda_0)$ at the first observation epoch $t_0 = t_1$.

Solving a Stargazer task requires tackling **two coupled problems**:
1. **Continuous nonlinear optimization:** Given a candidate planet count $n$ and rough period guesses, jointly refine all $5n + J$ orbital and offset parameters on a highly multimodal likelihood surface riddled with sampling aliases.
2. **Discrete scientific model selection:** Decide how many signals represent genuine planets versus eccentric harmonics, window aliases, or correlated stellar rotation noise.

### 1.2 Benchmark Task Suites: Synthetic and Archival Real Data

Stargazer comprises **120 tasks** split into **100 procedurally generated synthetic systems** ([Appendices A.1–A.2](https://arxiv.org/html/2604.15664v2#A1)) and **20 anonymized real-world archival datasets** ([Appendix A.3](https://arxiv.org/html/2604.15664v2#A1.SS3)).

| Stratum | Tasks | Planets ($N_p$) | Observations ($N$) | Instruments ($J$) | Key Physical & Statistical Challenges | Paper Reference |
| --- | ---: | :---: | :---: | :---: | --- | --- |
| **Easy** | 20 | 1–2 | 40–100+ | 1 | High SNR, well-sampled inner orbits, low activity | App. A.1–A.2, Table 3 |
| **Medium** | 40 | 1–3 | 40–114 | 1 | Moderate SNR, incomplete outer orbits ($P \gt T_{\mathrm{span}}$), moderate eccentricity | App. A.1–A.2, Table 3 |
| **Hard** | 40 | 2–4 | 40–114 | 1 | Sub-m/s signals ($\mathrm{SNR} \le 1$), near-resonant chains (2:1, 3:2, 5:3), quasi-periodic GP stellar noise | App. A.1–A.2, Table 3 |
| **Real** | 20 | 1–7 | 21–639 | 1–6 | Multi-spectrograph offsets, sparse cadence, stellar activity, $N$-body resonances | App. A.3, Tables 4–5 |

* **Synthetic generation (Appendix A.2):** Each synthetic system is controlled by a seed that draws log-uniform periods ($2\text{-}300\text{ d}$), near-resonant period ratios, minimum masses ($0.01\text{-}1.0\thinspace M_{\mathrm{Jup}}$), Kipping Beta eccentricities ($\alpha = 0.867, \beta = 3.03$), white uncertainties ($\sim 0.5\text{-}5\text{ m/s}$), optional quadrature jitter, and (in 40% of tasks) correlated stellar activity from a quasi-periodic `celerite2` Gaussian process. Tasks are scored on an integer rubric $d \in [1, 10]$ summing six difficulty drivers (multiplicity, SNR, resonance, period coverage, observation count, and GP amplitude; see Paper Table 3) and filtered for physical identifiability. To ensure exact reproducibility, all evaluations in this report load the **frozen released task JSON files** from the pinned repository (where the 100 synthetic tasks use the `rebound` signal engine and span $N \in [40, 114]$ points).
* **Archival real tasks (Appendix A.3):** Drawn from the NASA Exoplanet Archive and VizieR with peer-reviewed literature solutions verified via RadVel (see Paper Tables 4–5 for full provenance). All star names, catalog identifiers, and spectrograph names are stripped so agents cannot solve tasks via memorization. Representative challenges include fitting six independent spectrograph zero points on 51 Peg (`real_001`, $N=639$), extracting three sub-4 m/s Neptune-mass signals on HD 69830 (`real_018`, $N=74$), handling sparse 21-point coverage on HD 88133 (`real_020`), and confronting strong planet–planet interactions in GJ 876's four-planet Laplace resonance (`real_004`), where Keplerian superposition itself breaks down.

### 1.3 Native Agent Environment and Grading Criteria

In the Stargazer authors' baseline environment ([Section 3.2](https://arxiv.org/html/2604.15664v2#S3.SS2)), an LLM operates in a ReAct loop with two general tools:
1. `PythonREPL`: an open-ended Python execution sandbox where the agent writes its own Lomb–Scargle periodograms, SciPy curve-fitting scripts, and residual diagnostics from scratch.
2. `submit_action`: a submission endpoint accepting a list of physical planet dictionaries (`P_days`, `m_sin_i_mjup`, `e`, `omega_rad`, `l_rad`, `Omega_rad`, `inc_rad`).

Multiple submissions are permitted within tier-specific token, wall-clock, and submission budgets. For each submission, the native evaluator forward-models the Keplerian RV curve, fits maximum-likelihood per-instrument offsets, and checks a **four-criterion conjunction gate** ([Section 3.3](https://arxiv.org/html/2604.15664v2#S3.SS3)):

1. **BIC improvement (`ok_delta_bic`):** $\Delta\mathrm{BIC}/N = (\mathrm{BIC}_ {\mathrm{null}} - \mathrm{BIC}_ {\mathrm{model}})/N \gt 0$, penalizing over-parameterized fits ($k = 5n_{\mathrm{guess}} + J$ free parameters) relative to weighted per-instrument constants.
2. **Residual quality (`ok_rms`):** Raw residual root-mean-square $\mathrm{RMS} \le 1.5\thinspace\mathrm{median}(\sigma_i)$.
3. **Physical orbital match (`ok_match`):** Pairwise Hungarian matching score $S_{\mathrm{native}} \ge 0.8$ between predicted and ground-truth single-planet RV curves and orbital parameters (defined in Section 4.1).
4. **Exact planet count (`ok_count`):** $n_{\mathrm{guess}} = n_{\mathrm{truth}}$.

An episode succeeds officially if and only if **all four checks pass simultaneously on the same submission**. After a failed submission, the environment returns pass/fail flags and sanitized diagnostic hints so the agent can revise its hypothesis while budget remains.

---

## 2. Formulating Multi-Planet Orbital Fitting in cuNLS

**cuNLS** (`pycunls`) is a GPU-accelerated C++/CUDA library for nonlinear least squares over factor graphs. It knows nothing about astrophysics natively: variables live in `StateBatch` containers, measurement residuals and Jacobians are evaluated in parallel by `FactorBatch` kernels, and `Problem` connects them for Gauss–Newton or Levenberg–Marquardt optimization. This chapter derives the exact mathematical formulation that maps multi-planet Keplerian RV fitting onto cuNLS (`cunls_stargazer/kepler.py`, `cunls_stargazer/gpu_solver.py`).

### 2.1 From an Orbital Hypothesis to Whitened Residuals

Suppose the agent proposes a candidate system with $n \in \lbrace 0, \dots, 7\rbrace$ planets on a dataset with $N$ observations across $J \in \lbrace 1, \dots, 6\rbrace$ instruments. Packing five regular orbital coordinates $q_p \in \mathbb{R}^5$ per planet alongside one velocity zero point $\gamma_j \in \mathbb{R}$ per instrument into a single unconstrained state $\theta \in \mathbb{R}^{5n + J}$ (with reference epoch fixed at $t_0 = t_1$ and reported uncertainties $\sigma_i \gt 0$ held fixed), cuNLS solves the joint weighted nonlinear least-squares problem:

$$
\min_{\theta \in \mathbb{R}^{5n + J}} \quad L(\theta) = \frac{1}{2} \sum_{i=1}^{N} r_i(\theta)^2, \qquad r_i(\theta) = \frac{\gamma_{j(i)} + \sum_{p=1}^{n} V(t_i - t_0; q_p) - y_i}{\sigma_i}.
$$

<details>
<summary><strong>Click to expand: State vector layout, forward model definitions, and Stargazer task sizing</strong></summary>

We assemble the continuous Euclidean state vector $\theta \in \mathbb{R}^d$ ($d = 5n + J$) as

<div align="center">

$$\theta = (q_1, \dots, q_n, \gamma_1, \dots, \gamma_J)^\top \in \mathbb{R}^d, \qquad d = 5n + J.$$

</div>

Fixing the reference epoch at the first observation timestamp $t_0 = t_1$, the predicted radial velocity $\widehat{y}_i(\theta)$ and uncertainty-whitened scalar residual $r_i(\theta)$ at observation $i \in \lbrace 1, \dots, N\rbrace$ are

<div align="center">

$$\widehat{y} _{i}(\theta) = \gamma _{j(i)} + \sum _{p=1}^{n} V(t_i - t_0; q_p), \qquad r_i(\theta) = \frac{\widehat{y} _{i}(\theta) - y_i}{\sigma_i},$$

</div>

where $V(\Delta t; q_p)$ is planet $p$'s Keplerian RV contribution at elapsed time $\Delta t = t_i - t_0$.

**Concrete sizing on Stargazer tasks:**
* **`seed96_diff3` ($N = 75$ observations, $J = 1$ instrument):** A 1-planet hypothesis has $d = 6$ parameters; a 2-planet hypothesis has $d = 11$. Escalating from 1 to 2 planets requires **jointly optimizing all 11 parameters** - fitting a second 1-planet curve to the raw data or frozen residuals leaves the outer period biased.
* **`real_001` / 51 Peg ($N = 639$ observations, $J = 6$ instruments):** Even a 1-planet model has $d = 5(1) + 6 = 11$ coupled parameters because all six spectrograph zero points must be solved alongside the orbit.
* **Maximum supported layout ($n = 7$ planets, $J = 6$ instruments):** $d = 41$ parameters per restart.

</details>

### 2.2 Nonsingular Orbital Coordinates (Regular at $e = 0$)

Optimizing standard Keplerian elements $(P, K, e, \omega, M_0)$ directly fails near circular orbits ($e \to 0$), where the argument of periastron $\omega$ becomes undefined and Jacobians lose rank right where circular warm-starts begin. Instead, each planet is parameterized by unconstrained log-scales $(\ell_P, \ell_K)$, bounded Poincaré disk coordinates $(u, v) \mapsto (h, k) = (e\cos\omega, e\sin\omega)$ inside $e \lt e_{\max} = 0.8$, and mean longitude $\lambda_0 = \omega + M_0$, yielding a smooth radial-velocity law everywhere including $e = 0$:

$$
q_p = (\ell_P, \ell_K, u, v, \lambda_0)^\top \in \mathbb{R}^5 \quad \Longrightarrow \quad V(\Delta t; q_p) = K \left(\frac{C}{D} + h\right),
$$

where $F = E + \omega$ solves the nonsingular eccentric-longitude Kepler equation $F - h \sin F + k \cos F = \lambda(\Delta t)$ without ever referencing $\omega$ separately, and $D = 1 - h\cos F - k\sin F \gt 0.2$.

<details>
<summary><strong>Click to expand: Coordinate transformations, eccentric-longitude Kepler equation, and RV scalars (Steps 1-4)</strong></summary>

**1. Guarded log-period and log-semi-amplitude.** With $\tilde{\ell}_P = \mathrm{clip}(\ell_P, -20, 20)$ and $\tilde{\ell}_K = \mathrm{clip}(\ell_K, -20, 20)$ acting as numerical `float32`/`float64` overflow guards,

<div align="center">

$$P = \exp(\tilde{\ell}_P) \quad\text{[days]}, \qquad K = \exp(\tilde{\ell}_K) \quad\text{[m/s]}.$$

</div>

Any solution touching $\vert \ell_P \vert \ge 20$ or $\vert \ell_K \vert \ge 20$ is flagged with an `overflow_guard_hit` warning rather than treated as a clean fit.

**2. Smooth disk map for the eccentricity vector.** Let $z = (u, v)^\top \in \mathbb{R}^2$ and $\rho = \sqrt{u^2 + v^2}$. We map $\mathbb{R}^2$ smoothly onto the open disk of radius $e_{\max} = 0.8$ via

<div align="center">

$$(h, k)^\top = g(\rho)\thinspace (u, v)^\top, \qquad g(\rho) = e_{\max}\thinspace\frac{\tanh \rho}{\rho}, \qquad e_{\max} = 0.8,$$

</div>

where $(h, k) = (e \cos \omega, e \sin \omega)$ are the Poincaré eccentricity components and $e = \sqrt{h^2 + k^2} = e_{\max} \tanh \rho \lt 0.8$. Near the origin ($\rho \lt 10^{-4}$ in `float32`, $\rho \lt 10^{-5}$ in `float64`), $g(\rho)$ is evaluated via its analytic Taylor series $e_{\max}\bigl(1 - \frac{\rho^2}{3} + \frac{2\rho^4}{15}\bigr)$, giving a well-conditioned identity Jacobian $e_{\max} I_2$ right at circular orbits ($u = v = 0$). Capping eccentricity at $e_{\max} = 0.8$ keeps Kepler's equation uniformly well-conditioned on GPU hardware, at the deliberate cost of excluding extreme $e \ge 0.8$ orbits.

**3. Eccentric-longitude Kepler equation.** Here $\lambda_0 = \omega + M_0$ (in radians) is the **mean longitude** at epoch $t_0$. At elapsed time $\Delta t = t - t_0$, the mean longitude is

<div align="center">

$$\lambda(\Delta t) = \lambda_0 + \frac{2\pi\thinspace\Delta t}{P}.$$

</div>

Defining the **eccentric longitude** $F = E + \omega$, the trigonometric identity $h \sin F - k \cos F = e \cos\omega \sin(E + \omega) - e \sin\omega \cos(E + \omega) = e \sin E$ transforms Kepler's equation $E - e \sin E = M$ into the nonsingular implicit equation

<div align="center">

$$F - h \sin F + k \cos F = \lambda(\Delta t),$$

</div>

which never references $\omega$ separately. After wrapping $\tilde{\lambda} = \mathrm{rem}(\lambda(\Delta t), 2\pi) \in [-\pi, \pi]$, the unique root $F \in [\tilde{\lambda} - e, \tilde{\lambda} + e]$ is found via safeguarded Newton–bisection (falling back to midpoint bisection whenever a Newton step leaves the bracket; up to 40 iterations to tolerance $2 \times 10^{-7}$ in `float32` on GPU, and 64 iterations to $2 \times 10^{-14}$ in `float64` on CPU).

**4. Singularity-free Keplerian RV evaluation.** Writing $c = \cos F$, $s = \sin F$, and introducing the auxiliary scalars

<div align="center">

$$b = \sqrt{1 - h^2 - k^2}, \qquad \beta = \frac{1}{1 + b}, \qquad a_1 = 1 - \beta k^2, \qquad a_2 = \beta h k,$$

$$C = a_1 c + a_2 s - h, \qquad D = 1 - h c - k s,$$

</div>

standard elliptic-motion identities express $\cos(\nu + \omega) = C / D$, so planet $p$'s radial velocity is simply $V(\Delta t; q_p) = K (C / D + h)$. At circular orbits ($h = k = 0$), $\beta = \frac{1}{2}$, $a_1 = 1$, $a_2 = 0$, $D = 1$, $F = \lambda$, and $V$ reduces smoothly to $K \cos \lambda(\Delta t)$. Because $e \lt 0.8$, the denominator satisfies $D \ge 1 - e \gt 0.2$ everywhere, preventing division-by-zero instabilities in both forward evaluation and differentiation.

</details>

### 2.3 Analytic CUDA Jacobians and Partitioned GPU Optimization

<p align="center">
  <img src="assets/cunls_gpu_solver_pipeline.png" alt="Inside fit_rv_candidates: Multi-Start Orbital Optimization on the GPU with pycunls" width="100%">
</p>

**Figure 1.** Numerical pipeline inside a single `fit_rv_candidates` call: weighted linear circular warm-start and multi-start perturbation (Stage A), regular nonsingular coordinates (Stage B), batched partitioned Levenberg–Marquardt optimization in `pycunls` on the GPU (Stage C), and exact `float64` rescoring with automatic residual peak extraction (Stage D).

Rather than relying on finite differences over an iterative root-finder, a single `pycunls.warp.WarpFactorBatch` kernel differentiates the implicit Kepler equation analytically in closed form across all $B \times N$ observation-restart pairs simultaneously. Packing all $B \in [1, 64]$ starting vectors into one `VectorStateBatch` and calling `Problem.set_problem_partition(B, [problem_ids])` decomposes the GPU solve into $B$ **independent Levenberg–Marquardt subproblems**:

$$
L_{\mathrm{batch}}\bigl(\theta^{(1)}, \dots, \theta^{(B)}\bigr) = \sum_{b=1}^{B} L\bigl(\theta^{(b)}\bigr), \qquad \bigl(J_b^\top J_b + \lambda_b D_b\bigr)\delta_b = -J_b^\top r_b,
$$

so each restart $b$ maintains its own trust-region damping $\lambda_b$, step acceptance, and `TerminationReason` without cross-talk from ill-conditioned starts.

<details>
<summary><strong>Click to expand: Closed-form analytic CUDA Jacobians and partitioned solver configuration</strong></summary>

**1. Eccentricity disk Jacobian.** With $z = (u, v)^\top$, the $2 \times 2$ derivative of $(h, k)$ with respect to $(u, v)$ is

<div align="center">

$$\frac{\partial(h, k)}{\partial(u, v)} = g(\rho)\thinspace I_2 + g_{\mathrm{rad}}(\rho)\thinspace z z^\top, \qquad g_{\mathrm{rad}}(\rho) = \frac{g'(\rho)}{\rho} = e_{\max}\thinspace\frac{\rho(1 - \tanh^2\rho) - \tanh\rho}{\rho^3},$$

</div>

using the smooth Taylor expansion $g_{\mathrm{rad}}(\rho) \approx e_{\max}\bigl(-\frac{2}{3} + \frac{8\rho^2}{15}\bigr)$ near $\rho = 0$.

**2. Implicit differentiation of eccentric longitude $F$.** Differentiating $F - h \sin F + k \cos F = \lambda(\Delta t)$ yields

<div align="center">

$$dF = \frac{d\lambda + s\thinspace dh - c\thinspace dk}{D}, \qquad d\lambda = d\lambda_0 - \mathbf{1}[\vert \ell_P \vert \lt 20]\thinspace\frac{2\pi\thinspace\Delta t}{P}\thinspace d\ell_P.$$

</div>

**3. Chain rule for $V(\Delta t; q_p)$ and whitened residuals.** Propagating differentials through $\beta, a_1, a_2, C,$ and $D$ gives

<div align="center">

$$d\beta = \frac{\beta^2}{b}(h\thinspace dh + k\thinspace dk), \qquad da_1 = -k^2\thinspace d\beta - 2\beta k\thinspace dk, \qquad da_2 = h k\thinspace d\beta + \beta(k\thinspace dh + h\thinspace dk),$$

$$dC = c\thinspace da_1 + s\thinspace da_2 + (-a_1 s + a_2 c)\thinspace dF - dh, \qquad dD = -c\thinspace dh - s\thinspace dk + (h s - k c)\thinspace dF,$$

$$dV = \mathbf{1}[\vert \ell_K \vert \lt 20]\thinspace V\thinspace d\ell_K + K\left(\frac{D\thinspace dC - C\thinspace dD}{D^2} + dh\right).$$

</div>

Dividing by $\sigma_i$ produces the exact whitened residual gradient $\frac{\partial r_i}{\partial q_p} = \frac{1}{\sigma_i}\frac{\partial V(t_i - t_0; q_p)}{\partial q_p}$, while the instrument-offset derivatives are simply $\frac{\partial r_i}{\partial \gamma_j} = \frac{1}{\sigma_i}\mathbf{1}[j(i) = j]$.

**Partitioned `pycunls` batch execution:** For a fixed candidate period list of length $n$ and restart count $B \in [1, 64]$, all $B$ starting vectors $\lbrace \theta^{(b)}\rbrace_{b=1}^{B} \subset \mathbb{R}^{5n + J}$ are packed into `pycunls.VectorStateBatch(states_gpu, B, dim=5*n + J)` and solved via `pycunls.LevenbergMarquardtMinimizer` (`max_num_iterations = 80`, `state_tolerance = 1e-6`, `cost_tolerance = 1e-8`). When an agent requests multiple candidate models with *different* planet counts in one tool call, each candidate runs its own $B$-restart GPU batch.

</details>

### 2.4 Linear Circular Initialization and Multi-Start Perturbations

Given a candidate period vector $(P_1, \dots, P_n)$, we first solve a weighted linear least-squares problem ($w_i = 1/\sigma_i$) for circular harmonic amplitudes $(A_p, B_p)$ and instrument offsets $\gamma_j^{(0)}$ to construct a deterministic circular warm-start $\theta^{(0)}$, then generate $B - 1$ perturbed starts around $\theta^{(0)}$ to explore local period curvature and eccentric basins:

$$
q_p^{(0)} = \left(\ln P_p, \thinspace \ln \max\left(\sqrt{A_p^2 + B_p^2}, 0.1\right), \thinspace 0, \thinspace 0, \thinspace \mathrm{atan2}(-B_p, A_p)\right)^\top.
$$

Note that $\pm 1.5$% period perturbations refine local period curvature and eccentricity trade-offs; they are **not** a global period search and will not jump from a wrong daily alias to the true period automatically.

<details>
<summary><strong>Click to expand: Harmonic linear regression model and multi-start perturbation distributions</strong></summary>

At fixed candidate periods $(P_1, \dots, P_n)$, the circular-orbit model is linear in $(A_p, B_p)$ and $(\gamma_1, \dots, \gamma_J)$:

<div align="center">

$$y_i \approx \sum_{p=1}^{n} \bigl(A_p \cos \phi_{ip} + B_p \sin \phi_{ip}\bigr) + \gamma_{j(i)}, \qquad \phi_{ip} = \frac{2\pi(t_i - t_0)}{P_p}.$$

</div>

Using $A_p \cos \phi + B_p \sin \phi = \sqrt{A_p^2 + B_p^2}\cos(\phi + \lambda_{0,p})$ with $\lambda_{0,p} = \mathrm{atan2}(-B_p, A_p)$, the baseline circular state $\theta^{(0)}$ sets

<div align="center">

$$\ell_{P,p}^{(0)} = \ln P_p, \qquad \ell_{K,p}^{(0)} = \ln \max\left(\sqrt{A_p^2 + B_p^2}, 0.1\right), \qquad u_p^{(0)} = 0, \qquad v_p^{(0)} = 0, \qquad \lambda_{0,p}^{(0)} = \mathrm{atan2}(-B_p, A_p),$$

</div>

retaining the linear-least-squares offsets $\gamma_j^{(0)}$. The $0.1\text{ m/s}$ amplitude floor prevents $\ln K_p^{(0)}$ from diverging if a proposed period initially has near-zero harmonic projection.

* **Restart $b = 0$** optimizes directly from $\theta^{(0)}$.
* **Restarts $b = 1, \dots, B - 1$** explore nearby basins and nonzero eccentricities by adding zero-mean Gaussian perturbations per planet: $\Delta \ell_P \sim \mathcal{N}(0, 0.015^2)$, $\Delta \ell_K \sim \mathcal{N}(0, 0.10^2)$, $(u, v) \sim \mathcal{N}(0, 0.18^2 I_2)$, and $\Delta \lambda_0 \sim \mathcal{N}(0, 0.15^2)$, seeded deterministically via a SHA-256 hash of the public observations, proposed periods, and $B$.

</details>

### 2.5 `float64` Rescoring, Model Comparison, and Physical Orbit Decoding

GPU optimization runs in `float32` for throughput, after which every returned restart $\theta^{(b)}$ is rescored in `float64` on the CPU (`cunls_stargazer/kepler.py`). The best in-domain restart is saved under a persistent identifier (`cunls-fit-k`) by exact Gaussian **Bayesian Information Criterion (BIC)** and decoded into Stargazer's physical `submit_action` schema upon submission:

$$
\mathrm{BIC} = \chi^2 + \sum_{i=1}^{N} \ln(2\pi \sigma_i^2) + (5n + J)\ln N, \qquad \chi^2 = \sum_{i=1}^{N} r_i^2.
$$

<details>
<summary><strong>Click to expand: Log-likelihood, closed-form null baseline, rank diagnostics, and mass decoding</strong></summary>

From the `float64` whitened residuals $r_i$, we evaluate the Gaussian log-likelihood and BIC:

<div align="center">

$$\chi^2 = \sum_{i=1}^{N} r_i^2, \qquad -2 \ln \widehat{\mathcal{L}} = \chi^2 + \sum_{i=1}^{N} \ln(2\pi \sigma_i^2), \qquad \mathrm{BIC} = -2 \ln \widehat{\mathcal{L}} + (5n + J)\ln N,$$

</div>

alongside the unweighted residual $\mathrm{RMS} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i - \widehat{y}_i)^2}$ and the numerical rank of the whitened $(N \times d)$ Jacobian $J_r$ (emitting `rank_deficient` if $\mathrm{rank}(J_r) \lt 5n + J$, or `period_below_native_floor` if any planet lands at $P \le 0.5\text{ d}$). The zero-planet null baseline (`public-null-0`) uses the exact closed-form weighted instrument means:

<div align="center">

$$\widehat{\gamma} _{j}^{\mathrm{null}} = \frac{\sum _{i : j(i) = j} y_i / \sigma_i^2}{\sum _{i : j(i) = j} 1 / \sigma_i^2}.$$

</div>

When the agent later submits `cunls-fit-k`, each planet's fitted state $q_p$ is decoded to Stargazer's physical `submit_action` schema via the standard small-planet mass relation ($m_p \ll M_\star$):

<div align="center">

$$\frac{m \sin i}{M_{\mathrm{Jup}}} = \frac{K}{28.4329\thinspace\mathrm{m/s}} \sqrt{1 - e^2} \left(\frac{M_\star}{M_\odot}\right)^{2/3} \left(\frac{P}{365.25\thinspace\mathrm{d}}\right)^{1/3},$$

</div>

with $\omega = \mathrm{atan2}(k, h) \bmod 2\pi$, mean longitude $\ell = \lambda_0 \bmod 2\pi$ referenced to $t_0 = t_1$, and $\Omega = i_{\mathrm{inc}} = 0$ (matching Stargazer's `rv_only` convention $\ell = \omega + M_0$ at $t_{\mathrm{ref}} = t_1$).

</details>

---

## 3. The cuNLS-Stargazer Harness: Architecture and Step-by-Step Workflow

### 3.1 System Architecture and Division of Roles

Rather than asking an LLM to write error-prone numerical optimization scripts inside a raw REPL on every turn, the **`cuNLS-Stargazer` harness** separates scientific hypothesis decisions (owned by the LLM agent) from batched orbital optimization, book-keeping, and schema hygiene (owned by typed tools backed by `pycunls`).

<p align="center">
  <img src="assets/cunls_stargazer_framework.png" alt="cuNLS-Stargazer Framework Schematic" width="100%">
</p>

**Figure 2.** End-to-end architecture of the **cuNLS-Stargazer** framework (structured analogously to Figure 2 of the [Stargazer paper](https://arxiv.org/html/2604.15664v2#S3.SS2)). **Left:** Synthetic and anonymized archival RV tasks project strictly public arrays to the episode. **Center:** The agent iterates through six typed workflow stages backed by batched `pycunls` GPU solves and a persistent candidate ledger. **Right:** Explicit submissions are graded by the unmodified Stargazer forward model and 4-criterion gate, returning sanitized diagnostic feedback within tier budgets.

### 3.2 Typed Tool Interface

The harness exposes **six typed JSON tools** (`cunls_stargazer/harness.py`). No hidden ground-truth fields, star names, catalog metadata, or planet counts are ever exposed by the analysis tools:

| Tool | Inputs | Returned Evidence | Agent's Scientific Decision |
| --- | --- | --- | --- |
| `get_rv_observations` | `{}` | Public arrays (`times_days`, `rvs_ms`, `sigmas_ms`, `instrument_0..`), $M_\star$, and units | Inspect baseline time span, cadence gaps, scatter, and spectrograph count |
| `compute_periodogram` | Optional `fit_id`, `min_period_days`, `max_period_days` | Up to 8 deduplicated weighted Lomb–Scargle period peaks on raw RVs or `fit_id` residuals | Distinguish candidate orbital periods from harmonics, daily aliases, or long trends |
| `fit_rv_candidates` | `candidates`: 1–4 dicts of `{periods_days, restarts}` | Saved `fit_id`s, compact ledger, `pycunls` termination summary, and **top-4 residual peaks** of the best new fit | Specify **joint** multi-planet period lists and restart effort ($B \in [1, 64]$) |
| `compare_rv_candidates` | Optional `fit_ids` (up to 24) | Best-BIC fit at every explored planet count $n \in [0, 7]$, requested fits, rank/cap warnings, and advisory parsimony check | Weigh BIC gain and $\mathrm{RMS}/\tilde{\sigma}$ against overfitting and rank warnings |
| `get_rv_candidate_details` | `fit_id` | Full decoded physical parameters ($P, K, m\sin i, e, \omega, \lambda_0$), offsets, and solver diagnostics | Audit eccentricities, amplitudes, and convergence before submitting |
| `submit_planetary_system` | `fit_id` | Sanitized native Stargazer pass/fail flags and metrics; remaining submission count | Choose which saved model to commit and whether to revise after feedback |

### 3.3 Step-by-Step Walkthrough of an Episode

1. **Step 1 - Establish Public Data & Zero-Planet Null (`public-null-0`):**
   On episode reset, the harness projects public fields, anonymizes spectrographs to `instrument_0, instrument_1, ...`, locks the phase epoch $t_0 = t_1$, and pre-computes `public-null-0` (the exact weighted-offset 0-planet fit, costing zero GPU calls). The initial prompt immediately shows dataset summary statistics and `public-null-0`'s baseline BIC and $\mathrm{RMS}/\tilde{\sigma}$; calling `get_rv_observations` retrieves the full arrays.

2. **Step 2 - Propose Periods via Weighted Lomb–Scargle (`compute_periodogram`):**
   After subtracting weighted per-instrument means (or subtracting the full predicted RV curve of a saved `fit_id`), `compute_periodogram` runs Astropy's uncertainty-weighted Lomb–Scargle periodogram over $[0.5\text{ d}, 2 T_{\mathrm{span}}]$ by default (or user-specified bounds $\ge 0.5\text{ d}$). Local maxima are deduplicated within $\vert \ln(P_a / P_b) \vert \lt 0.03$ and the top 8 peaks are returned as *uncalibrated proposals*.

3. **Step 3 - Jointly Refine Multi-Planet Hypotheses on GPU (`fit_rv_candidates`):**
   Each entry in `candidates` specifies a **complete joint planetary system** via `periods_days`. For example, on `seed96_diff3`, an agent can test both single-period hypotheses and their joint 2-planet combination in a single tool call:

   ```json
   {
     "candidates": [
       {"periods_days": [106.65], "restarts": 32},
       {"periods_days": [31.60], "restarts": 32},
       {"periods_days": [106.65, 31.60], "restarts": 32}
     ]
   }
   ```

   Here, the third entry jointly optimizes both orbits and the shared offset ($d = 11$ parameters $\times 32$ restarts on GPU), allowing the outer period to relax from the $106.65\text{ d}$ window-span peak to $116.58\text{ d}$ once the $31.14\text{ d}$ inner signal is accounted for. In the same response, the harness automatically computes a residual periodogram on the best-BIC fit of the batch and returns its top 4 residual peaks to guide the next step.

4. **Step 4 - Compare Saved Models & Check Parsimony (`compare_rv_candidates`):**
   Every fitted candidate stays permanently addressable in an episode-wide ledger (`cunls-fit-1`, `cunls-fit-2`, ...). To keep LLM context compact without losing earlier hypotheses, `compare_rv_candidates` surfaces a summary table containing the best-BIC candidate at **each** planet count $n \in \lbrace 0, \dots, 7\rbrace$, displaying $P_p, K_p, e_p$, $\mathrm{BIC}$, $\Delta\mathrm{BIC}$ vs. null, $\mathrm{RMS}$, $\mathrm{RMS}/\mathrm{median}(\sigma_i)$, $\chi^2_\nu$, warnings (`rank_deficient`, `overflow_guard_hit`), and `pycunls` subproblem convergence counts.
   The ledger also computes an **advisory** `provisional_adequate_fit_id` - the simplest (fewest-planet) saved fit satisfying four public sanity checks:
   * $\mathrm{RMS} / \mathrm{median}(\sigma_i) \le 1.5$,
   * zero fit warnings,
   * whitened Jacobian $\mathrm{rank}(J_r) = 5n + J$, and
   * $\mathrm{BIC} \le \mathrm{BIC}_{\min} + 10$.

   This indicator is strictly non-binding: the agent remains free to submit any saved `fit_id`.

5. **Step 5 - Revise the Hypothesis:**
   Guided by residual peaks, BIC changes, or native submission feedback, the agent can append a residual peak to an existing period list, test daily aliases ($1 / \vert 1 \pm 1/P \vert$), widen `max_period_days` when an orbit exceeds the observing baseline, or drop an extra low-amplitude planet that overfits stellar jitter.

6. **Step 6 - Explicitly Submit a Saved Fit (`submit_planetary_system`):**
   Submitting requires passing a `fit_id` to `submit_planetary_system`. Before calling Stargazer's native evaluator, a **duplicate-submission guard** checks whether a physically equivalent system (matching planet count and sorted orbits within $10^{-5}$ in $\ln P$, $\ln \max(m\sin i, 10^{-3})$, $h$, $k$, and wrapped $\lambda_0$) was already submitted, preventing wasted submission slots while still counting the issued tool call. Prose responses never auto-submit; the agent must reserve at least one tool call to submit before exhausting its 20-tool budget.

### 3.4 Why the `cuNLS-Stargazer` Harness Matters vs. Raw `PythonREPL` or Bare `cuNLS`

Calling `pycunls` alone solves a numerical optimization problem once a residual kernel and initial vector exist; conversely, Stargazer's default `PythonREPL` gives an LLM maximum freedom but forces it to re-implement orbital mechanics, epoch conventions, multi-start loops, and JSON formatting under tight token limits. Combining both in a domain-structured harness resolves six recurring failure modes:

| Failure Mode in Ad-Hoc Agent Workflows | How `cuNLS` Contributes | How the `cuNLS-Stargazer` Harness Contributes |
| --- | --- | --- |
| **Circular-orbit gradient singularities & slow SciPy loops** | Coalesced `float32` CUDA kernel + analytic implicit Kepler derivatives | Smooth $(u, v) \mapsto (h, k)$ disk coordinates ($e \lt 0.8$) and `float64` likelihood rescoring |
| **Trapping in local period/eccentricity minima** | `set_problem_partition(B)` solves up to 64 independent LM trust regions per GPU call | Weighted linear harmonic warm-start + deterministic multi-start perturbations |
| **Epoch & phase-angle convention bugs** | Agnostic to physical units | Locks $t_0 = t_1$ episode-wide and exports $\ell = \lambda_0 \bmod 2\pi$ matching `simulate_rv_keplerian` |
| **Context bloat & forgetting simpler hypotheses** | Returns compact `MinimizerSummary` and per-subproblem `TerminationReason` | Persistent `cunls-fit-k` ledger retaining best BIC per planet count for instant rollback |
| **Malformed JSON or repetitive identical submissions** | Strict input shape/finiteness validation | Typed tool schemas + pre-submission physical equivalence blocker |
| **Missing secondary signals in residuals** | Fast joint $(5n + J)$ re-optimization | Automatic top-4 residual periodogram peaks returned with every `fit_rv_candidates` call |

**Known implementation boundaries of the evaluated harness:**
* **Proposal bound vs. unconstrained optimization:** `fit_rv_candidates` requires proposed `periods_days >= 0.5`, whereas $\ell_P$ is unconstrained inside $[-20, 20]$ during optimization. In the recorded 360-episode campaign, a noisy fit drifting below $0.5\text{ d}$ (e.g., $P = 0.4937\text{ d}$ on `seed22_diff4` in Section 5.4) could win BIC ranking; `PublicRVFitter.fit` and `review` now tag $P \le 0.5\text{ d}$ restarts with `period_below_native_floor` and exclude them from best-restart and `provisional_adequate_fit_id` selection.
* **Keplerian white-noise likelihood & $e \lt 0.8$ cap:** The fitter models independent Gaussian errors $\sigma_i$ and non-interacting Keplerians with $e \lt 0.8$; it does not fit free jitter terms, GP stellar-activity kernels, linear RV trends, or $N$-body interactions.

### 3.5 Running Tests and Benchmark Evaluations

#### Model Checkpoint, VRAM Requirements, and Local Serving

Our reference open-weights evaluation uses [**`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`**](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), a hybrid Mamba–Attention Mixture-of-Experts model (~30B total parameters, ~3B active per token) supporting native tool calling and a `32K`+ context window:

* **FP8 serving (`--quantization fp8`, recommended):** Requires **~31 GiB** for model weights plus **~6–8 GiB** for a `32,768`-token KV/Mamba cache and in-process `pycunls` solver workspaces, comfortably fitting on a single **48 GB+ GPU** (e.g., RTX 6000 Ada, L40S, A100/H100 80 GB, or RTX PRO 6000 96 GB).
* **Full BF16 serving (`--dtype bfloat16`):** Requires **~61.3 GiB** for weights plus cache/solver headroom, fitting on a single **80 GB+ GPU**.
* **Co-locating vLLM and `pycunls`:** When serving the LLM and running `pycunls` on the same GPU, set `--gpu-memory-utilization 0.80` (rather than vLLM's `0.90` default) so NVIDIA Warp and `cuNLS` have ample headroom for multi-start Jacobian and Cholesky buffers, or pass `--device <gpu_id>` to place `pycunls` on a separate GPU.

Example single-GPU vLLM launch (OpenAI-compatible endpoint on port `10035` with tool-call parsing enabled):

```bash
vllm serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
    --served-model-name nemotron3.5-lightning \
    --host 127.0.0.1 --port 10035 \
    --dtype bfloat16 --quantization fp8 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.80 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser nemotron_v3 \
    --trust-remote-code
```

#### Installing Dependencies, Running Tests, and Evaluating Episodes

Install `pycunls` (see [`INSTALL.md`](../../../../INSTALL.md)), the harness dependencies, and a checkout of the pinned Stargazer benchmark ([`AIPS-UofT/Stargazer@7c59e57`](https://github.com/AIPS-UofT/Stargazer/tree/7c59e572e15648aeb4965dd39d1f557036cb6b53)):

```bash
pip install -r python/examples/scientific_agents/stargazer/requirements.txt

# 1. Run unit, analytic Warp Jacobian, and partitioned GPU solver tests
pytest python/examples/scientific_agents/stargazer/tests/test_stargazer.py -v

# 2. Quick smoke check on 2 representative tasks (1 seed)
PYTHONPATH=python/examples/scientific_agents/stargazer python -m cunls_stargazer.evaluate \
    --stargazer-root /path/to/Stargazer \
    --base-url http://127.0.0.1:10035/v1 \
    --model nemotron3.5-lightning \
    --tasks seed96_diff3 seed26_diff5 \
    --runs 1 --seeds 42 \
    --output ./outputs/stargazer_smoke

# 3. Complete 360-episode benchmark suite (all 120 tasks x 3 seeds)
PYTHONPATH=python/examples/scientific_agents/stargazer python -m cunls_stargazer.evaluate \
    --stargazer-root /path/to/Stargazer \
    --base-url http://127.0.0.1:10035/v1 \
    --model nemotron3.5-lightning \
    --tier all --runs 3 --seeds 42 43 44 \
    --output ./outputs/stargazer_full
```

---

## 4. Evaluation Protocol, Metrics, and Benchmark Results

### 4.1 Evaluation Metrics: Official vs. Strict Full-System Matching

**1. Official Pass Rate (`native_success`, primary metric).** Percentage of task-runs where at least one permitted submission simultaneously passes `ok_delta_bic`, `ok_rms`, `ok_match`, and `ok_count` ([Paper Section 3.3](https://arxiv.org/html/2604.15664v2#S3.SS3)). Pairwise planet distance (**Equation (2)**) combines single-planet RV-curve discrepancy (after removing an optimal constant offset) with log-period, log-amplitude, and eccentricity errors:

$$
d_{ab} = 4.0\thinspace\frac{\mathrm{RMS}(\mathrm{RV}_a - \mathrm{RV}_b)}{K_a} + \left\vert \ln\frac{P_b}{P_a} \right\vert + 0.5\thinspace\left\vert \ln\frac{K_b}{K_a} \right\vert + 0.5\thinspace\vert e_b - e_a \vert.
$$

After optimal Hungarian assignment and rejecting pairs with $d_{ab} \gt 5$, let $\mathcal{M}$ denote the set of accepted reference–candidate pairs. Stargazer's official matching score (**Equation (3)**) averages over accepted pairs (with $S_{\mathrm{native}} = 0$ if $\mathcal{M} = \emptyset$):

$$
S_{\mathrm{native}} = \frac{1}{\vert \mathcal{M} \vert} \sum_{(a, b) \in \mathcal{M}} \exp(-d_{ab}) - 0.25\thinspace\vert n_{\mathrm{truth}} - n_{\mathrm{guess}} \vert \ge 0.8.
$$

**2. Strict Reference-Normalized Pass Rate (`strict_success`, secondary offline diagnostic).** Because $S_{\mathrm{native}}$ divides by $\vert \mathcal{M} \vert$ rather than $n_{\mathrm{truth}}$, a 3-planet submission that accurately recovers 2 planets ($e^{-d} \approx 0.90$) while its 3rd planet misses completely ($d \gt 5$, rejected from $\mathcal{M}$) still achieves $n_{\mathrm{guess}} = n_{\mathrm{truth}} = 3$ and $S_{\mathrm{native}} = 0.90 \ge 0.8$. In [Appendix B.1, Equation (5)](https://arxiv.org/html/2604.15664v2#A2.SS1), the **Stargazer authors propose** normalizing by $n_{\mathrm{truth}}$ to diagnose partial recovery:

$$
S_{\mathrm{strict}} = \frac{1}{n_{\mathrm{truth}}} \sum_{(a, b) \in \mathcal{M}} \exp(-d_{ab}) - 0.25\thinspace\vert n_{\mathrm{truth}} - n_{\mathrm{guess}} \vert \ge 0.8.
$$

We report `strict_success` (requiring `native_success` **and** $S_{\mathrm{strict}} \ge 0.8$ on that same winning submission) alongside the official metric. Whenever $n_{\mathrm{truth}} = 1$ or every true planet is matched ($\vert \mathcal{M} \vert = n_{\mathrm{truth}}$), $S_{\mathrm{strict}}$ and $S_{\mathrm{native}}$ are identical.

**3. Natural Completion (`Env Done`) and `Pass@3`.**
* `Env Done (%)`: fraction of task-runs terminating cleanly via the native environment rather than hitting an external token, wall-clock, tool-call, or transport limit.
* `Pass@3 (%)`: fraction of **distinct tasks** ($20 / 40 / 40 / 20$) solved officially in at least one of the three independent seeded runs.

### 4.2 Experimental Protocol, Model, and Budgets

Every full evaluation covers all **120 tasks × 3 independent runs** (seeds `42`, `43`, `44`) = **360 task-runs** (`60` Easy, `120` Medium, `120` Hard, `60` Real). All planned runs - including any setup, token-accounting, wall-clock timeout, or transport errors - are recorded as failed rows and remain in the denominator. Cumulative prompt and completion tokens are metered strictly on every response: if a response pushes cumulative usage past the tier token cap (or if wall-clock time expires), the over-budget turn is dropped before any tool call or submission in that response executes, and missing provider `usage` counters abort the episode as an accounting error.

| Evaluated Model | Hugging Face Identifier | Serving & Decoding Protocol |
| --- | --- | --- |
| **Nemotron 30B (Local)** | [`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) (A3B MoE, rev `a9904d24...`) | Local vLLM FP8, base weights (no LoRA/SFT), `temp=0.1`, `top_p=0.95`, `max_tokens=8192`, `enable_thinking=False`, auto tool choice |

**Why `enable_thinking=False`?** In both recorded 360-episode Nemotron 30B evaluations (`Stargazer Default` and `cuNLS-Stargazer`). Disabling `<think>` traces serves two purposes: (1) under Stargazer's `8,192`-token per-response cap and `200K–900K` cumulative episode token budgets across up to 20 tool turns, long internal reasoning traces can truncate structured JSON tool arguments mid-call or exhaust episode token budgets prematurely, whereas quantitative state (`BIC`, `RMS`, residual peaks) is already externalized in the candidate ledger; and (2) holding non-thinking decoding fixed across both `Stargazer Default` and `cuNLS-Stargazer` isolates the **6.4×** solve-rate gain strictly to GPU multi-start optimization and harness design rather than extra test-time reasoning tokens.

Resource envelopes follow Section 3.2 of the Stargazer paper (assigning Real the Hard-tier budget):

| Difficulty Tier | Cumulative Tokens (In + Out) | Max Native Submissions | Wall-Clock Limit | Max Issued Tool Calls (`cuNLS-Stargazer`) | Solver Caps per `fit_rv_candidates` |
| --- | ---: | ---: | ---: | ---: | --- |
| **Easy** | 200,000 | 3 | 600 s | 20 | $\le 4$ candidates × $\le 64$ starts × 80 LM iters |
| **Medium** | 450,000 | 5 | 900 s | 20 | $\le 4$ candidates × $\le 64$ starts × 80 LM iters |
| **Hard** | 900,000 | 10 | 1,500 s | 20 | $\le 4$ candidates × $\le 64$ starts × 80 LM iters |
| **Real** | 900,000 | 10 | 1,500 s | 20 | $\le 4$ candidates × $\le 64$ starts × 80 LM iters |

### 4.3 Main Comparison Against Stargazer Table 1

<p align="center">
  <img src="assets/stargazer_benchmark_results.png" alt="Stargazer Benchmark Pass Rates and Strict Matching Comparison" width="100%">
</p>

**Figure 3.** **(a)** Official Stargazer pass rates (%) across difficulty tiers for local Nemotron 30B with Stargazer's default tools vs. the `cuNLS-Stargazer` harness, alongside published baselines from [Table 1 of Liu et al.](https://arxiv.org/html/2604.15664v2#S4). **(b)** Comparison of official pass rates (Eq. 3) against the stricter full-system match diagnostic (Eq. 5) on Nemotron 30B.

The table below reports **official pass rates (%)** across all four tiers. **All baseline rows except the two Nemotron 30B rows are taken directly from [Table 1 of Liu et al. (arXiv:2604.15664v2)](https://arxiv.org/html/2604.15664v2#S4)**; the two Nemotron 30B rows are complete 360-episode (`120 × 3`) evaluations on the pinned task suite (`-` denotes aggregate cells not tabulated in Paper Table 1).

| Model / Workflow | Easy (20) | Medium (40) | Hard (40) | Real (20) | Overall (360 runs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical Pipeline *(no LLM)* | **95.0** | **35.0** | 5.0 | - | - |
| Nested Sampling *(no LLM)* | **95.0** | 32.5 | 0.0 | - | - |
| o3-mini | 40.0 | 24.2 | 0.0 | 0.0 | - |
| Kimi-K2.5 | 13.3 | 17.9 | 0.8 | 0.0 | - |
| Qwen-3.5-Plus | 26.7 | 25.0 | 1.6 | 0.0 | - |
| Claude-Sonnet-4.6 | 68.3 | 22.5 | 0.8 | 0.0 | - |
| GPT-5.2 | 40.0 | 30.0 | 5.8 | 0.0 | - |
| Gemini-3.1-Pro | 71.7 | **35.0** | 5.0 | 0.0 | - |
| GPT-5-mini | 76.7 | 33.6 | 2.5 | 0.0 | - |
| GPT-5.3-codex | 80.0 | 30.8 | 4.2 | 0.0 | - |
| **Nemotron 30B (Local) · Stargazer Default** | 15.0 | 5.8 | 0.0 | 0.0 | 16/360 (4.4%) |
| **Nemotron 30B (Local) · `cuNLS-Stargazer` Harness** | 78.3 | 26.7 | **16.7** | **5.0** | **102/360 (28.3%)** |

**Key findings from Table 1 comparison:**
* **6.4× overall solve-rate lift on an open-weights 30B model:** Replacing open-ended `PythonREPL` scripting with the `cuNLS-Stargazer` harness lifts local Nemotron 30B from **15.0% → 78.3%** on Easy (+63.3 pp), **5.8% → 26.7%** on Medium (+20.9 pp), **0.0% → 16.7%** on Hard, and **0.0% → 5.0%** on Real - competitive with default proprietary frontier models from Paper Table 1 on Easy (`78.3%` vs. `80.0%` GPT-5.3-codex and `71.7%` Gemini-3.1-Pro) and Medium (`26.7%`).
* **Eliminating submission collapse:** In Stargazer Default, Nemotron 30B exhausts its context or REPL iterations without ever issuing a valid submission in **325/360 episodes (90.3%)** (`40` total submissions across `7,135` tool calls). Under `cuNLS-Stargazer`, it reaches valid evaluated submissions in **348/360 episodes (96.7%)** (`826` evaluated submissions across `6,418` tool calls), solving **66** episodes on its first submission and recovering **36** additional passes on follow-up submissions after native grading feedback.
* **Context with skills-assisted frontier agents (Paper Table 2):** While `16.7%` Hard exceeds every unassisted default row in Paper Table 1, [Section 4.3 / Table 2 of the Stargazer paper](https://arxiv.org/html/2604.15664v2#S4.SS3) shows that injecting curated domain-expert `skills.md` prompts boosts Gemini-3.1-Pro to **16.7%** Hard and GPT-5.3-codex to **25.6%** Hard. Both results point to the same conclusion: structured domain scaffolding and reliable multi-start optimization dramatically reduce wasted episodes, though physical model selection on Hard/Real tasks remains far from saturated.

### 4.4 Official vs. Strict Full-System Matching by Tier

Inspecting `strict_success` (Equation 5) alongside official `native_success` (Equation 3) separates complete planetary system recovery from partial multi-planet matches:

| Nemotron 30B Workflow & Metric | Easy (60 runs) | Medium (120 runs) | Hard (120 runs) | Real (60 runs) | Total (360 runs) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Stargazer Default** - Official (Eq. 3) | 9/60 (15.0%) | 7/120 (5.8%) | 0/120 (0.0%) | 0/60 (0.0%) | 16/360 (4.4%) |
| **Stargazer Default** - Strict (Eq. 5) | 9/60 (15.0%) | 7/120 (5.8%) | 0/120 (0.0%) | 0/60 (0.0%) | 16/360 (4.4%) |
| **`cuNLS-Stargazer` Harness** - Official (Eq. 3) | **47/60 (78.3%)** | **32/120 (26.7%)** | **20/120 (16.7%)** | **3/60 (5.0%)** | **102/360 (28.3%)** |
| **`cuNLS-Stargazer` Harness** - Strict (Eq. 5) | **47/60 (78.3%)** | **29/120 (24.2%)** | 0/120 (0.0%) | 0/60 (0.0%) | **76/360 (21.1%)** |

* **Easy & Medium represent genuine full-system recovery:** 100% of Easy passes (`47/47`) and 91% of Medium passes (`29/32`) survive the strict full-system audit, confirming that `cuNLS-Stargazer` accurately recovers every reference planet on these tiers (**4.8×** overall strict lift over Default).
* **Hard & Real official passes reflect partial multi-planet recovery:** All 20 Hard official passes submit the exact planet count $n_{\mathrm{truth}}$ and recover the dominant 1–2 planets accurately enough that $S_{\mathrm{native}} \ge 0.8$, while missing a weak or resonant companion ($d_{ab} \gt 5$), dropping $S_{\mathrm{strict}}$ below $0.8$. Likewise, the 3 Real passes are all three seeded runs on **HD 69830 (`real_018`)**, matching 2 of its 3 low-amplitude planets in full orbital phase (detailed in Section 5.5).

### 4.5 Completion Rates (`Env Done`), `Pass@3`, and Compute Footprint

| Nemotron 30B Workflow | `Env Done` (%)<br>Easy / Med / Hard / Real | `Pass@3` (%) *(distinct tasks)*<br>Easy / Med / Hard / Real | Episodes w/ $\ge 1$ Submission | Cumulative Tokens (In + Out) | GPU Optimizer Starts | Exec/Timeout Errors |
| --- | :---: | :---: | :---: | ---: | ---: | ---: |
| **Stargazer Default** | 15.0 / 5.8 / 0.0 / 0.0 | 35.0 / 15.0 / 0.0 / 0.0 | 35/360 (9.7%) | 58,531,649 | N/A | 1 |
| **`cuNLS-Stargazer` Harness** | **88.3 / 30.8 / 16.7 / 5.0** | **85.0 / 37.5 / 25.0 / 5.0** | **348/360 (96.7%)** | 74,887,494 | 25,880 | **0** |

Across all 360 episodes, local Nemotron 30B with `cuNLS-Stargazer` completed with **zero execution or timeout errors**, issued **1,560** batched `fit_rv_candidates` calls totaling **25,880 multi-start Levenberg–Marquardt optimizations** (~72 starts per episode on average), and solved **85.0%** of distinct Easy tasks and **37.5%** of distinct Medium tasks within three runs (`Pass@3`).

---

## 5. Trajectory Case Studies: Successes, Failure Modes, and Scientific Limits

Following the case-study format in [Section 4.4 and Appendix E of the Stargazer paper](https://arxiv.org/html/2604.15664v2#S4.SS4), we inspect five concrete **Nemotron 30B** episodes under the `cuNLS-Stargazer` harness, covering ledger-assisted recovery from correlated noise (`seed26_diff5`), the paper's featured incomplete-orbit and resonant tasks (`seed96_diff3` and `seed196_diff10`), a harness domain-boundary defect (`seed22_diff4`), and real archival discovery on HD 69830 (`real_018`). *(Ground-truth orbits shown below were never visible to the agent.)*

<p align="center">
  <img src="assets/stargazer_case_studies_rv.png" alt="Recorded Nemotron 30B RV Trajectory Fits on seed96_diff3 and seed196_diff10" width="100%">
</p>

**Figure 4.** Recorded Nemotron 30B + `cuNLS-Stargazer` RV fits compared against Stargazer ground truth (analogous to [Figure 6 of Liu et al.](https://arxiv.org/html/2604.15664v2#A5.F6)). **(a) `seed96_diff3` (Medium):** Even though the $117.6\text{ d}$ outer period exceeds the $106.7\text{ d}$ observing span, Nemotron 30B's joint 2-planet fit in `run1` (`cunls-fit-6`, green dashed) closely tracks the ground truth both inside and beyond the window ($S_{\mathrm{native}} = S_{\mathrm{strict}} = 0.932$, Pass), whereas `run0` fits signals separately before seeding a runaway $1303\text{ d}$ outer period (`cunls-fit-7`, red dotted, Fail). **(b) `seed196_diff10` (Hard):** In `run2`, Nemotron 30B cleanly recovers the $112.4\text{ d}$ and $166.9\text{ d}$ planets via a 2-planet fit (`cunls-fit-3`, teal dashed, $\mathrm{RMS} = 0.84\text{ m/s}$), while adding a 3rd planet (`cunls-fit-4`, red crosses at observation epochs) latches onto a $0.54\text{ d}$ high-frequency alias ($\mathrm{RMS} = 0.55\text{ m/s}$) instead of the sub-noise $76.5\text{ d}$ companion ($K_1 = 0.87\text{ m/s} \lt \sigma_i$, Fail).

---

### 5.1 Case 1 - `seed26_diff5` (Medium): Ledger Rollback After Overfitting Correlated Noise

| Task Profile | `seed26_diff5` (Medium) · **Nemotron 30B (`run0`)** · ✓ **Pass** (Official & Strict; Default 30B: `0/3` pass, `0` submissions) |
| --- | --- |
| **Ground Truth** | $N_{\mathrm{truth}} = 1$ planet ($P = 2.806\text{ d}$, $e = 0.376$) · $N = 43$ obs · $\sigma_i = 1.66\text{ m/s}$ (+ jitter & stellar GP) · RMS limit $\le 2.49\text{ m/s}$ |
| **Core Challenge** | Stellar GP noise and unmodeled jitter create residual periodogram peaks that lower fixed $\sigma_i$ BIC when extra planets are added. |

| Tool Step | Agent Action | Harness Evidence / Evaluator Outcome |
| :---: | --- | --- |
| **1–2** | `get_rv_observations`, `compute_periodogram` | Strong raw Lomb–Scargle peak at $P = 2.844\text{ d}$. |
| **3** | `fit_rv_candidates`: `[2.844]` (16 starts) | Saves **`cunls-fit-2`** (1 planet): $P = 2.816\text{ d}$, $K = 47.16\text{ m/s}$, $\mathrm{RMS} = 2.17\text{ m/s}$, $\mathrm{BIC} = 218.70$. |
| **5–7** | Escalates to 2-planet and 3-planet joint fits on residual peaks | Saves 2-planet `cunls-fit-3` ($\mathrm{RMS} = 1.85$, $\mathrm{BIC} = 217.36$) and 3-planet `cunls-fit-4` ($\mathrm{RMS} = 1.48\text{ m/s}$, $\mathrm{BIC} = 217.08$). |
| **11** | `submit_planetary_system` (`cunls-fit-4`, 3 planets) | **Fail:** ✓ `bic` · ✓ `rms` · ✗ `match` ($0.363 \lt 0.8$) · ✗ `count` ($3 \ne 1$). |
| **12** | Rolls back and submits saved 1-planet **`cunls-fit-2`** | **Pass:** ✓ `bic` · ✓ `rms` ($2.17 \le 2.49$) · ✓ `match` ($S_{\mathrm{native}} = 0.898, S_{\mathrm{strict}} = 0.903$) · ✓ `count` ($1 = 1$). |

> **Takeaway *(12 tools · 48 GPU starts · 2 submissions · 75.5K tokens)*:** Because the white-noise likelihood fixes $\sigma_i$ without a separate jitter or GP variance parameter, unmodeled stellar activity allowed 2- and 3-planet models to beat the true 1-planet model on raw BIC (`217.08` vs. `218.70`). Preserving `cunls-fit-2` in the persistent ledger let Nemotron 30B roll back immediately after one failed submission, a pattern responsible for **36** post-feedback passes across the 360-episode campaign.

---

### 5.2 Case 2 - `seed96_diff3` (Medium): Joint vs. Sequential Fitting on an Incomplete Outer Orbit

| Task Profile | `seed96_diff3` (Medium, featured in Paper §4.4) · **Nemotron 30B: `2/3` Runs Pass** (`run1, run2` ✓ Pass vs. `run0` ✗ Fail) |
| --- | --- |
| **Ground Truth** | $N_{\mathrm{truth}} = 2$ planets ($P_1 = 31.20\text{ d}, K_1 = 13.87\text{ m/s}$; $P_2 = 117.58\text{ d}, K_2 = 29.53\text{ m/s}, e_2 = 0.247$) · $N = 75$ obs over $106.65\text{ d}$ · $\sigma_i = 1.05\text{ m/s}$ (RMS limit $\le 1.58\text{ m/s}$) |
| **Core Challenge** | Outer period ($117.6\text{ d}$) exceeds the $106.7\text{ d}$ data span: fitting the outer signal alone drifts to runaway long periods ($\gt 750\text{ d}$) unless optimized **jointly** with the $31.2\text{ d}$ inner planet (see Figure 4a). |

| 30B Seeded Run | Tool Step | Agent Action | Harness Evidence / Evaluator Outcome |
| --- | :---: | --- | --- |
| **`run1` & `run2`**<br>*(✓ Pass)* | **3–5** | Tests 1-planet peaks `[103.22]` and `[31.60]` separately | `[103.22]` alone drifts to $751.6\text{ d}$ ($\mathrm{RMS} = 9.15\text{ m/s}$), while `[31.60]` alone leaves $\mathrm{RMS} = 19.04\text{ m/s}$. |
| | **9** | Pairs raw periodogram peaks in **joint `[31.29, 103.22]`** (16 starts) | Saves **`cunls-fit-6`**: $P = [31.14, 116.57]\text{ d}$, $K = [13.97, 29.28]\text{ m/s}$, $e = [0.020, 0.251]$, $\mathrm{RMS} = 1.13\text{ m/s}$, $\mathrm{BIC} = 278.80$ (`provisional_adequate_fit_id`). |
| | **12** | `submit_planetary_system` (`cunls-fit-6`) | **Pass:** ✓ `bic` ($\Delta\mathrm{BIC}/N = 512.1$) · ✓ `rms` ($1.13 \le 1.58$) · ✓ `match` ($S_{\mathrm{native}} = S_{\mathrm{strict}} = 0.932$) · ✓ `count` ($2 = 2$). |
| **`run0`**<br>*(✗ Fail)* | **3–12** | Fits `[103.22]`, `[31.29]`, `[83.11]`, `[31.60]` only as **1-planet** models | Never combines the raw $31.3\text{ d}$ and $103.2\text{ d}$ peaks before the outer period drifts to $751.6\text{ d}$. |
| | **17–20** | Seeds joint fit with corrupted **`[31.29, 751.63]`** (`cunls-fit-7`) and submits | Converges to $P = [30.95, 1303.4]\text{ d}$ ($e_2 = 0.80$ at cap, `rank_deficient` $10/11$). **Fail:** ✗ `rms` ($1.77 \gt 1.58$) · ✗ `match` ($0.430$). |

> **Takeaway:** Comparing `run1`/`run2` against `run0` on the exact same 30B weights isolates why hypothesis composition governs multi-planet success: when seeded with the raw periodogram pair `[31.29, 103.22]`, `pycunls` converges in 16 GPU starts to $P = [31.14, 116.57]\text{ d}$ ($S = 0.932$); when seeded with the drifted 1-planet estimate `751.63 d`, the outer orbit becomes unidentifiable over a $106.7\text{ d}$ baseline.

---

### 5.3 Case 3 - `seed196_diff10` (Hard): Sub-Noise Companion in a Double-Resonance Chain

| Task Profile | `seed196_diff10` (Hard, featured in Paper §4.4) · **Nemotron 30B: `0/3` Runs Pass** |
| --- | --- |
| **Ground Truth** | $N_{\mathrm{truth}} = 3$ planets ($P = 76.46, 112.44, 166.92\text{ d}$; $K = \mathbf{0.87}, 12.03, 9.86\text{ m/s}$) · $N = 43$ obs · $\sigma_i = 0.93\text{ m/s}$ (RMS limit $\le 1.39\text{ m/s}$) |
| **Core Challenge** | Near $3:2:1$ resonant period ratios with only 43 epochs, and the inner planet's amplitude ($0.87\text{ m/s}$) lies **below** the per-point measurement uncertainty ($\sigma_i = 0.93\text{ m/s}$). |

| 30B Seeded Run | Trajectory Summary | Submissions & Outcome |
| --- | --- | --- |
| **`run2`**<br>*(Physical noise limit)* | Step 5 joint 2-planet fit (`cunls-fit-3`) cleanly recovers the two strong planets ($P = [114.84, 167.30]\text{ d}$, $\mathrm{RMS} = 0.84\text{ m/s}$, $\mathrm{BIC} = 149.0$). Step 7 3-planet fit (`cunls-fit-4`) latches onto a $0.535\text{ d}$ alias ($\mathrm{RMS} = 0.55\text{ m/s}$, $\mathrm{BIC} = 148.1$) rather than $76.46\text{ d}$ (Figure 4b). | Submits `cunls-fit-4` (3pl), `cunls-fit-5` (4pl), and `cunls-fit-3` (2pl); 2 duplicate retries blocked. Best score on `cunls-fit-4`: ✓ `bic` · ✓ `rms` ($0.55 \le 1.39$) · ✓ `count` ($3 = 3$) · ✗ **`match` ($0.400 \lt 0.8$)**. |
| **`run0`**<br>*(Tool-budget limit)* | Repeatedly fits 1-planet candidates around $116.2\text{ d}$ and $169.3\text{ d}$ individually without combining them jointly, exhausting all 20 tool calls. | **0 submissions** across 20 tools (112 GPU starts) → **Fail** (`max_tool_calls`, 1 of only 12 zero-submission episodes in the 360-run campaign). |

> **Takeaway:** `seed196_diff10` exposes both a fundamental identifiability ceiling and an operational budget lesson: on 43 noisy points, a $0.54\text{ d}$ high-frequency alias achieves lower $\chi^2$ and BIC (`148.1` vs. `149.0`) than a genuine $0.87\text{ m/s}$ planet buried below $\sigma_i = 0.93\text{ m/s}$, while `run0` shows why a hard tool-countdown nudge is valuable before `max_tool_calls` is reached.

---

### 5.4 Case 4 - `seed22_diff4` (Medium): Harness Domain Mismatch Near the $0.5\text{ d}$ Period Floor

| Task Profile | `seed22_diff4` (Medium) · **Nemotron 30B (`run0` & `run1` Fail)** *(Harness Boundary Defect)* |
| --- | --- |
| **Ground Truth** | $N_{\mathrm{truth}} = 1$ planet ($P = 3.117\text{ d}$) · In both `run0` and `run1`, Nemotron 30B immediately recovers a clean 1-planet fit (`cunls-fit-2`, $P = 3.101\text{ d}$, $\mathrm{RMS} = 4.03\text{ m/s}$, $\mathrm{BIC} = 329.98$) at tool step 3. |

| Trajectory Stage (`run0` / `run1`) | Saved Fit / Tool Event | Mechanism of Failure |
| --- | --- | --- |
| **Step 3 (1-planet fit)** | `cunls-fit-2`: $P = 3.101\text{ d}$, $\mathrm{BIC} = 329.98$ | Valid 1-planet candidate saved in ledger as initial adequate fit. |
| **Step 5 (2-planet fit)** | `cunls-fit-3`: $P = [3.099, \mathbf{0.4937}]\text{ d}$, $\mathrm{BIC} = 318.46$ | Unconstrained $\ell_P$ optimization pushes the second period across $0.5\text{ d}$; its lower BIC (`318.46` vs. `329.98`, $\Delta\mathrm{BIC} \gt 10$) displaces `cunls-fit-2` as `provisional_adequate_fit_id`. |
| **Tools 7–20** | Follow-up `fit_rv_candidates` & `submit_planetary_system("cunls-fit-3")` | Reusing `0.4937` in 3-planet proposals fails input validation (`P >= 0.5`), and submitting `cunls-fit-3` (Tool 19 in `run0`, Tools 14 & 18 in `run1`) is rejected by Stargazer's semantic check (`expected P_days > 0.5`), leaving **0 evaluated submissions**. |

> **Takeaway:** Enforcing $P \gt 0.5\text{ d}$ at input/submission validation without enforcing the same lower bound inside candidate ranking created an avoidable boundary trap in the recorded campaign. In the shipped harness (`cunls_stargazer/harness.py`), restarts with any planet $P \le 0.5\text{ d}$ are tagged with `period_below_native_floor` and excluded from best-restart and `provisional_adequate_fit_id` selection whenever an in-domain restart exists.

---

### 5.5 Case 5 - `real_018` (Real / HD 69830): Official Pass vs. Incomplete Phase Recovery

| Task Profile | `real_018` (Archival HD 69830, Lovis et al. 2006) · **Nemotron 30B (`3/3` Runs: `run0, run1, run2`)** · ✓ **Official Pass** / ✗ **Strict Fail** |
| --- | --- |
| **Archival System** | $N_{\mathrm{truth}} = 3$ Neptune-mass planets ($P_{\mathrm{lit}} \approx 8.667, 31.56, 197\text{ d}$; $K_{\mathrm{lit}} \approx 3.51, 2.66, 2.20\text{ m/s}$) · $N = 74$ obs · $J = 1$ instrument · $\mathrm{median}(\sigma_i) = 0.77\text{ m/s}$ (RMS limit $\le 1.155\text{ m/s}$) |
| **Paper Context** | In Paper Table 1, **0/8 frontier models** passed any Real task; in Paper Table 6, the closest submissions on `real_018` (GPT-5.2, Gemini-3.1-Pro, GPT-5.3-codex) found the periods but overestimated amplitudes at $K \approx 6.6\text{-}8.3\text{ m/s}$. |

After 12 tool calls and 96 GPU starts using only anonymized data, Nemotron 30B + `cuNLS-Stargazer` submits a 3-planet candidate with accurate periods **and** literature-consistent amplitudes:

| Planet | Fitted Period $P$ (d) | Fitted Amplitude $K$ (m/s) | Fitted Eccentricity $e$ | Grading Criterion | Recorded Value | Result |
| :---: | ---: | ---: | ---: | --- | --- | :---: |
| **1** | 8.6674 | 3.513 | 0.100 | `ok_delta_bic` | $\Delta\mathrm{BIC}/N = 18.72 \gt 0$ | ✓ **Pass** |
| **2** | 31.5632 | 2.662 | 0.126 | `ok_rms` | $0.921 \le 1.155\text{ m/s}$ | ✓ **Pass** |
| **3** | 196.6901 | 2.200 | 0.071 | `ok_count` | $n_{\mathrm{guess}} = n_{\mathrm{truth}} = 3$ | ✓ **Pass** |
| - | - | - | - | `ok_match` *(Official Eq. 3)* | $S_{\mathrm{native}} = 0.869 \ge 0.8$ (2 pairs: $d = 0.102, 0.181$) | ✓ **Pass** |
| - | - | - | - | *Strict Audit (Eq. 5)* | $S_{\mathrm{strict}} = \frac{2}{3}(0.869) = 0.579 \lt 0.8$ *(outer phase mismatch)* | ✗ **Fail** |

> **Takeaway:** Joint multi-start Keplerian refinement in `cuNLS-Stargazer` resolves the amplitude inflation reported in Paper Table 6 ($K = 3.51, 2.66, 2.20\text{ m/s}$ vs. literature $3.51, 2.66, 2.20\text{ m/s}$) and achieves an official Stargazer pass across all three seeded runs. At the same time, offline verification shows why Equation (5) is an essential scientific audit: the outer $196.7\text{ d}$ planet's phase/curve distance exceeds $d \gt 5$ relative to the catalog reference, so only two of the three planets are fully phase-aligned.

### 5.6 Summary of Behavioral Lessons and Open Questions

#### Summary of Behavioral Lessons

1. **Compact 30B + batched GPU optimization rivals much larger models:** Pairing Nemotron 30B (~3B active parameters, thinking off) with `cuNLS-Stargazer` raises valid submissions from **9.7% → 96.7%** and official solves from **4.4% → 28.3%**, showing that reliable multi-start optimization and state bookkeeping - not LLM scale alone - are the primary bottleneck.
2. **On Easy and Medium, model selection - not curve fitting - drives most misses:** Failed episodes frequently store a passing orbit on the very first fit call, then lose by either chasing small raw-BIC gains onto higher-order models (`218.70` to `217.08`, $\Delta\mathrm{BIC} = 1.62$, on `seed26_diff5`) or letting unmodeled noise/aliases pull BIC down by $\Delta\mathrm{BIC} \gt 10$ (`329.98` to `318.46` on `seed22_diff4`), displacing the true simpler candidate.
3. **Post-feedback rollback recovers a third of all passes:** Rolling back to a simpler saved fit when a multi-planet submission fails `ok_match` salvaged **36/102** passes, whereas continuing to add planets or perturb periods at the wrong multiplicity quickly exhausts submission budgets.
4. **On Hard and Real, physical identifiability and unmodeled physics set the ceiling:** Sub-noise ($\sigma_i$) companions (`seed196_diff10`), sampling aliases, correlated stellar activity, and $N$-body interactions (`real_004`) limit full-system recovery, explaining why Hard (**16.7%**) and Real (**5.0%**, `real_018`) recover dominant planets officially while remaining **0.0%** under the strict full-system audit (Eq. 5).

#### Open Questions and Suggestions for the Community

* **Decoupling deeper search from overfitting:** Agents or larger models that explore more hypotheses often uncover deeper in-sample $\chi^2$ minima on jitter or aliases, hurting final accuracy unless paired with calibrated stopping rules.
* **Joint jitter and stellar-activity modeling on GPU:** Fitting per-instrument jitter ($\sigma_{\mathrm{jit}}$) or lightweight GP correlated-noise kernels inside `cuNLS` would stop stellar noise from mimicking additional planets under fixed $\sigma_i$ BIC, directly benefiting Medium, Hard, and Real tasks.
* **Calibrated model selection and submission diversity:** Replacing fixed `within 10 BIC` rules with cross-validated log-likelihood or periodogram false-alarm thresholds - and testing simpler adequate models *before* higher-order variants across the submission budget - can recover missed orbits with zero extra solver cost.
* **Advancing Hard and Real archival recovery:** Combining resonant period-ratio search, long-period RV trend terms, and weak $N$-body forward kernels (alongside smooth $P \gt 0.5\text{ d}$ bounds and final-turn auto-submission safeguards) is key to unlocking strict full-system recovery on Hard and Real systems.
* **Post-training scientific `cuNLS` agents with NeMo Gym SFT/DPO and verifiable RL recipes:** Because `cuNLS-Stargazer` already decomposes into a procedural RV task generator, a millisecond-latency GPU tool/ledger harness (`RVSolverPool`), and a deterministic physics verifier ($S_{\mathrm{strict}}$, multiplicity, and BIC/RMS gates), it maps directly onto [NeMo Gym's SFT + RL training concepts](https://docs.nvidia.com/nemo/gym/about/concepts/training) and [Training Tutorials](https://docs.nvidia.com/nemo/gym/tutorials/training-tutorials). Specifically, practitioners can: (1) generate multi-seed rollouts on synthetic RV systems (strictly disjoint from the 120 Stargazer benchmark tasks) to curate [offline SFT demonstrations and DPO preference pairs](https://docs.nvidia.com/nemo/gym/tutorials/training-tutorials/offline-training-w-rollouts) - contrasting joint raw-peak pairing and parsimonious ledger rollback against sequential drift and BIC-chasing overfitting - and (2) expose the GPU solver pool as a stateful NeMo Gym Resources Server for critic-free verifiable RL (**GRPO**, **DAPO**, or sequence-level **GSPO** for MoE stability) using [NeMo RL](https://docs.nvidia.com/nemo/gym/tutorials/training-tutorials/nemo-rl-grpo) and the [Nemotron 3 Nano 30B recipe](https://docs.nvidia.com/nemo/gym/model-recipes/nemotron-3-nano) (or single-GPU Unsloth / VeRL recipes) to teach compact models principled `pycunls` tool use and calibrated model selection.
