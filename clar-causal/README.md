<div align="center">

<img src="assets/logo.png" alt="CLAR-Causal: Structured Causal Credit Learning and Assignment Reservoir · Grayskull e150 + e75" width="900" />

# CLAR-Causal: Structured Causal Credit Learning & Assignment Reservoir

**A falsification-first investigation of whether a persistent, heterogeneous, locally learning neuromorphic reservoir can preserve independently intervenable causal mechanisms, non-additive interactions, multi-objective Pareto geometry, and identifiability uncertainty—benchmarked against 18 matched baselines and live Tenstorrent Grayskull (`e150` + `e75`) silicon.**

[![Protocol](https://img.shields.io/badge/Protocol-v2.0%20Frozen%20SHA--256-00E5FF?style=for-the-badge)](protocols/protocol_v2.json)
[![Confirmation](https://img.shields.io/badge/Confirmation%20(5%20Seeds)-10%2F12%20Confirmed%20%C2%B7%20H2%20Partial-3FB950?style=for-the-badge)](RESULTS.md)
[![Pytest](https://img.shields.io/badge/Tests%20%26%20Mutations-29%2F29%20Pass%20(15%2F15%20Mut)-22C55E?style=for-the-badge&logo=pytest&logoColor=white)](mutation-tests/test_mutations.py)
[![Grayskull](https://img.shields.io/badge/Live%20Silicon-e150%207.96x%20%C2%B7%20Dual%20Falsified-F97316?style=for-the-badge)](HARDWARE.md)

[![Literature](https://img.shields.io/badge/Verified%20Literature-33%20Papers%20(DOI%2FarXiv)-6366F1?style=flat-square)](LITERATURE.md)
[![Audit](https://img.shields.io/badge/Fidelity%20Audit-6%20Crit%20%2B%209%20High%20Resolved-A855F7?style=flat-square)](AUDIT.md)
[![Callosum](https://img.shields.io/badge/Callosum%20Contract-v1.0.0%20(11%20Msg%20Types)-E3B341?style=flat-square)](INTERFACE-CONTRACT.md)
[![Hermes](https://img.shields.io/badge/Hermes%20CC--12-4.8%25%20vs%2053.8%25%20Violations-10B981?style=flat-square)](experiments/run_stage_h_hermes.py)
[![TT-Metal](https://img.shields.io/badge/TT--Metal-v0.55.0%20%C2%B7%20HiFi2-0EA5E9?style=flat-square)](HARDWARE.md)

---

[Core Thesis](#1-research-mandate--central-design-principle) •
[Architecture](#2-system-architecture--the-callosum) •
[Pipeline & Audit](#3-falsification-pipeline--specification-fidelity-audit) •
[Identifiability](#4-causal-identifiability--active-curiosity) •
[Causal Geometry](#5-causal-geometry-vs-expressive-readouts) •
[Confirmation Results](#6-frozen-5-seed-confirmation-results-h1h12) •
[Grayskull Silicon](#7-live-physical-grayskull-e150--e75-benchmarks) •
[Hermes Transfer](#8-hermes-advisory-harness-cc-12) •
[Reproducibility](#9-reproducibility--verification-commands) •
[Repo Map](#10-complete-repository-map)

</div>

---

## 1. Research Mandate & Central Design Principle

> **Preserve causal structure before optimizing behavior. Preserve independent constructs before learning their interactions. Preserve mathematical meaning across every computational boundary.**

Conventional reinforcement learning and recurrent credit-assignment systems (TD($\lambda$), RUDDER, scalar three-factor plasticity, unconstrained RNNs/MLPs) excel at predicting scalar returns from historical correlations—yet silently collapse independent objectives, misattribute confounded or post-causal spurious predictors, erase synergistic interactions ($I_{AB}$), and fabricate causal certainty on non-identifiable queries.

**CLAR-Causal** investigates—skeptically and empirically, without presuming the neuromorphic architecture or dual-card hardware split will win—whether a persistent, heterogeneous, locally learning reservoir can learn **structured causal credit assignments** across 12 controlled environments (`CC-01` through `CC-12`) under matched information, intervention, parameter, and compute budgets.

### Prior Artifact Lineage Audited First
Before writing a single line of code, we audited the prior **Hilbertbrane**, **Tilebrane `v0.1.0`/`v0.2.0`**, **Minicolumn Round 1 & Round 2** (commits `7e3872f`, `36d4d07`, `75b0990`), and host hardware stress-test artifacts (`stress_tests/audit2.md`), adopting verified primitives (diagonal physical-time leaky retention from `R2-01 C6`, soft selective writes from `R2-08` augmented with occupancy masking to address the `d=48` dilution regression, structured vector learning signals from `D-H01`, single-process `CreateDevices([0,1])` + `MathFidelity.HiFi2`) while rejecting channel-slicing shortcuts (`v0.1.0 ADV-01`), disjoint `XdG` (`ADV-02`), and straight-through hard gates (`R2-08 H2-13`).

---

## 2. System Architecture & The Callosum

CLAR decomposes computation into six explicitly typed operators ($F, E, P, V, C, \pi$) separated across an upstream representational substrate (`S1`) and downstream causal credit/valuation substrate (`S2`) bridged by **The Callosum** (`INTERFACE-CONTRACT.md` v1.0.0, 11 message types, read-only validated tensors, 5 distinct physical/logical clocks `CR-01`, and strict online boundary enforcement blocking future outcomes $\mathbf{R}_{>t}$, hidden confounders $U$, oracle DAGs, and global BPTT tapes).

<div align="center">
<img src="diagrams/04_architecture_callosum.png" alt="CLAR-Causal Operator Decomposition, Callosum Boundary and Hardware Mapping" width="960" />
</div>

### Core Mathematical Operators
- **Environment SCM:** $\mathcal{M} = (U, X, F, P(U))$ with structural assignments $X_i = f_i(\mathrm{Pa}(X_i), U_i)$ and atomic graph-mutilating interventions $do(A_t = a)$.
- **Explicit Behavioral Causal Credit:**
  $$C_{t,k}(a, a' \mid H_t) = \mathbb{E}[R_k \mid do(A_t=a), H_t] - \mathbb{E}[R_k \mid do(A_t=a'), H_t]$$
  strictly separated from observational differences $\Delta^{\mathrm{obs}}$ whenever latent confounding is possible.
- **Non-Additive Structured Credit Tensor (`CR-08`):** Preserves main effects $\mathbf{C}^{(1)}$, pairwise interactions $\mathbf{C}^{(2)} = I_{AB} = R_{11} - R_{10} - R_{01} + R_{00}$, mediation decomposition $(\mathrm{TE}, \mathrm{CDE}, \mathrm{NDE}, \mathrm{NIE})$, separated epistemic vs. aleatoric uncertainty $(\boldsymbol{\Sigma}^{\mathrm{epi}}, \boldsymbol{\Sigma}^{\mathrm{alea}})$, and explicit identifiability status $\boldsymbol{\iota}$.
- **Vector Objectives (`CR-06`, `CR-09`):** $\mathbf{R}_t \in \mathbb{R}^K$ remains strictly vector-valued throughout $V$ and $C$; scalarization or constrained Chebyshev/Pareto/lexicographic selection occurs **only** at the declared executive boundary $\pi$.
- **Five Distinct Clocks (`CR-01`):** Hardware execution time ($t_{\mathrm{hw}}$), simulation time ($t_{\mathrm{sim}}$), physical event time ($t_{\mathrm{env}}$ with $\alpha_\ell(\Delta t) = \exp(-\Delta t/\tau_\ell)$), persistent memory write count ($n_{\mathrm{mem}}$), and synaptic learning count ($n_{\mathrm{learn}}$).

---

## 3. Falsification Pipeline & Specification Fidelity Audit

Every stage followed a strict anti-failure protocol: formal specification and construct registry (`CR-01`..`CR-11`) before code, transparent exact reference calculators separate from CLAR modules, an adversarial separate-context fidelity audit prior to confirmation, 15 deliberate specification mutations (`MUT-01`..`MUT-15`), and untouched 5-seed confirmation (`[9001..9005]`).

<div align="center">
<img src="diagrams/07_research_pipeline_audit.png" alt="CLAR-Causal Falsification Pipeline Stages A through H" width="960" />
</div>

### Pre-Freeze Hostile Fidelity Audit ([AUDIT.md](AUDIT.md))
> **Independence Disclosure:** The construct-by-construct fidelity audit was performed by a separate-context automated AI subagent (`Specification Fidelity Auditor`) that did not generate the code—not an external human reviewer.

Prior to freezing Stage F, the auditor caught **6 CRITICAL** and **9 HIGH** defects:
1. **`CRITICAL-01` (CC-05):** Removed ground-truth `mediator_confounding_possible` leak from `learner_data`; replaced with explicit protocol-level assumption `assume_unconfounded_mediator` + empirical variance estimation.
2. **`CRITICAL-02` (CC-04):** Replaced hardcoded `(a + b > 0.5)` basis feature with a generic, threshold-agnostic 2D Gaussian RBF grid.
3. **`CRITICAL-03` (CC-08):** Rebuilt all 8 geometry families with matched parameter budgets (`256–370` params) and **true reservoir-space interchange** $h' = h_b + T_i^\dagger(T_i(h_s)-T_i(h_b))$ through a shared downstream predictor $V(h')$ so off-target leakage $\delta_{\mathrm{leak}}$ is genuinely non-trivial.
4. **`CRITICAL-04` (CC-07):** Added Haar random orthogonal rotation $Q$ to context $X$ and passed full rotated $X$ to every module (eliminating oracle column slicing).
5. **`CRITICAL-05` (H6):** Clarified H6 in versioned `protocols/protocol_v2.json` to **excess OOD MSE `< 0.10`** above the irreducible `0.260` Bayes noise floor (preserving `protocol_v1.json` untouched).
6. **`CRITICAL-06` (CR-07):** Reimplemented `infer_obs_equiv_pair` independently inside CLAR with genuine algorithmic mutations (eliminating tautological wrapper & mock stub).
7. **`HIGH-01..09`:** Implemented live `lazy_bf16_guard` in `MultiscaleEligibilityBank`, enforced Callosum `dtype`/immutability/`exclusions`/`LEARNING_SIGNAL` online blocking, removed silent observational fallbacks, upgraded CC-10 to multi-step physical-time rollouts over `CallosumBus`, and expanded mutation coverage to **`15/15` caught** (`29/29` pytest pass in `1.57 s`).

---

## 4. Causal Identifiability & Active Curiosity

We proved and implemented an exact **observationally equivalent binary SCM pair** $(\mathcal{M}_1, \mathcal{M}_2)$ sharing identical observational joint distribution $P_{\mathcal{M}_1}(A, R) \equiv P_{\mathcal{M}_2}(A, R)$ (`KL = 0` to `1e-15`) while possessing opposite-sign interventional causal credits (`+0.70` vs. `-0.15`, sharp Manski bounds `[-0.15, +0.85]`).

<div align="center">
<img src="diagrams/06_identifiability_obs_equiv.png" alt="Exact Observationally Equivalent SCM Pair and Consequential EIG" width="760" />
</div>

- **Purely Observational Data (`n_obs = 1000`):** CLAR maintains exact prior balance $P(\mathcal{M}_1)=P(\mathcal{M}_2)=0.50$, emits epistemic std **`0.425`**, and **abstains `100%`** (`5/5` confirmation seeds).
- **Consequential Active Curiosity (C-EIG):** Facing a high-entropy "Noisy-TV" distractor alongside the confounded action channel, CLAR allocates **`100%`** of interventions to consequential `do(A)` (vs. `0%` for novelty curiosity), collapsing posterior probability onto the true SCM (`P(M2) = 0.99999999` after 40 interventions).

---

## 5. Causal Geometry vs. Expressive Readouts

Testing whether learned geometry transforms $T(h)$ outperform simply adding a more expressive readout on an orthogonally mixed nonlinear reservoir (`CC-08`), at matched trainable parameter budgets (`256–370` params):

<div align="center">
<img src="diagrams/05_causal_abstraction_diagram.png" alt="CC-08 Commuting Causal Abstraction Diagram and 5-Seed Results" width="880" />
</div>

<div align="center">
<img src="diagrams/02_geometry_and_local_learning.png" alt="CC-08 Causal Geometry and CC-10 Local Learning Confirmation Results" width="960" />
</div>

- **Anti-Failure Demonstration:** `G8_UnconstrainedMLP` (`306` params) achieves near-best observational prediction (`MSE = 0.0074`), yet fails causal interchange catastrophically (`delta_abs = 1.789`, `delta_leak = 1.113`).
- **Deployable Causal Geometries (`G2..G6`):** Reduce causal abstraction discrepancy by **92%** (`0.131–0.143`) and off-target leakage by **95–99%** (`G6_Factorized`: `0.0068`, `G5_LowRankDyn`: `0.0277`, `G2_StaticOrth`: `0.0346`), approaching privileged IIT (`G7`: `0.123`).
- **Strict Local Multi-Step Learning (`CC-10`, right panel):** Across 5 physical-time leaky steps with zero global BPTT, `CLAR_LocalExact` (using `MultiscaleEligibilityBank` + `CallosumEnvelope(LEARNING_SIGNAL)`) achieves **`0.0301` behavioral credit MAE** (matching `Global_BPTT` `0.0216` and crushing `Scalar_3Factor` `0.960`) despite low parameter-gradient cosine (`0.100`). Off-ceiling low-rank sketches (`r=4: 0.293`, `r=1: 0.371`) degrade substantially, resolving Minicolumn R2-05's ceiling caveat.

---

## 6. Frozen 5-Seed Confirmation Results (`H1`–`H12`)

Evaluated on strictly reserved confirmation seeds `[9001, 9002, 9003, 9004, 9005]` under `CLAR-CAUSAL-PROTO-v2.0-FROZEN` (full disaggregated tables in [RESULTS.md](RESULTS.md)):

<div align="center">
<img src="diagrams/01_causal_vs_predictive_confirm.png" alt="CC-03 Confounding, CC-06 Spurious OOD Reversal, and CC-02 Delayed Credit Confirmation" width="960" />
</div>

| ID | Environment | Confirmation Metric (`[9001..9005]`) | Verdict & Skeptical Note |
|---|---|---|---|
| **H1** | `CC-01` Independent Mechs | Main MAE **`0.0267`**, Off-diag **`0.0038`** (`5/5`) | **CONFIRMED** *(tabular `B10`/`B12`/`B14` also hit `0.014–0.027` main MAE; CLAR cuts off-diag `5×`)* |
| **H2** | `CC-02` Delayed Credit | `d=32: 0.717`, `d=64: 0.708`; idle drift **`0.0`**; BF16 lazy err **`0.0032`** | **PARTIALLY FALSIFIED** *(beats fixed-state/GRU/RUDDER `1.88–2.00` by >60%, but fails `< 0.15` threshold due to seed-unstable gate BPTT & trails $O(T\cdot D)$ EventLog `0.178`)* |
| **H3** | `CC-03` Confounding + Ident | Credit **`-0.969`** (`5/5` sign); obs-equiv abstain **`100%`** (`epi_std=0.425`); C-EIG **`100%`** | **CONFIRMED** *(vs. `ObsCGM +1.136`, `RUDDER +0.737`)* |
| **H4** | `CC-04` Synergy/Redundancy | AND/OR/XOR/Inhib `iab_mae = 0.0109` (`class_acc=1.0`); RBF threshold `0.182` | **CONFIRMED (Discrete)** / **NUANCED (Smooth RBF)** *(matched by `B14_IntCGM_Factorial`)* |
| **H5** | `CC-05` Mediation | Ident `TE=0.006–0.011, CDE=0.039, NIE=0.014`; Conf no-`do(Z)` abstain **`100%`**, `TE=0.086` | **CONFIRMED** *(zero oracle leak)* |
| **H6** | `CC-06` Spurious OOD | `\|C_S\| = 0.0018`, OOD MSE **`0.2613`** (`+0.0091` excess) | **CONFIRMED** *(vs. `RUDDER` OOD MSE **`4.601`**; matched by `B14_IntCGM` `0.2623`)* |
| **H7** | `CC-07` Mech Replace + Pareto | Frozen interference **`0.0000`** on rotated `X`; reaches non-convex `A2` | **CONFIRMED** *(vs. Monolithic `0.066` interf, Scalarized collapse `m2_err=2.057`)* |
| **H8** | `CC-08` Causal Geometry | Deployable `G2..G6`: `delta_abs` **`-92%`**, `delta_leak` **`-95% to -99%`** | **STRONGLY CONFIRMED** *(at matched `256–370` params)* |
| **H9** | `CC-09` Callosum Split | Het `0.0337` vs Cent `0.0739`; leakage **`0.0003`**; stitched MAE **`0.0664`**; IC leak **`0.0000`** | **STRONGLY CONFIRMED** |
| **H10** | `CC-10` Strict Local Learning | `CLAR_LocalExact` MAE **`0.0301`** (zero BPTT) vs `Scalar_3F` **`0.960`** | **STRONGLY CONFIRMED** *(sketches `r=4/r=1` degrade to `0.293/0.371` off-ceiling)* |
| **H11** | `CC-11` Grayskull Hardware | CPU wins `D<=256`; single `e150` wins `D>=512` (**`7.96×`** @ `D=4096`); sync dual **`1.13–1.41×` slower** | **SKEPTICAL MODEL CONFIRMED / NAIVE DUAL-CARD FALSIFIED** |
| **H12** | `CC-12` Hermes Transfer | Post-shift safety violations **`4.8%`** vs **`53.8%`** (ScalarBandit) / `11.8%` (FrozenBase) | **CONFIRMED** *(zero LLM/base-policy weight edits)* |

---

## 7. Live Physical Grayskull (`e150` + `e75`) Benchmarks

Executed live on **Device 0 (`e150`, 108 cores, 1202 MHz, PCIe Gen4×16)** and **Device 1 (`e75`, 88 cores, 1000 MHz / 56 W TDP, chipset-limited PCIe Gen3×4)** using mandatory single-process `ttnn.CreateDevices([0, 1])`, `enable_program_cache()`, and `MathFidelity.HiFi2` ([HARDWARE.md](HARDWARE.md)).

<div align="center">
<img src="diagrams/03_grayskull_and_hermes.png" alt="CC-11 Live Physical Grayskull Scaling and CC-12 Hermes Advisory Transfer" width="960" />
</div>

### Key Hardware Findings
1. **Program Cache Cliff:** Forgetting `enable_program_cache()` trapped `e150` at a **`32.4–40.8 ms`** dispatch wall (`30×` slower than cached `1.03 ms` at `D=256`).
2. **Live Silicon BF16 Slow-Decay Stall (`G1`):** On `e150` (`500` steps, $\Delta t/\tau = 10^{-3} < 2^{-9}$), naive per-step BF16 stalled 100% at **`1.000`** (`0.393` abs error vs. exact `0.6065`). Accumulating physical $\Delta t$ in FP64 on the Callosum with lazy device updates cut error **13× (`0.030`)** with **20× fewer hardware ops (`25` vs. `500`)**.
3. **Exact CPU-to-`e150` Crossover (`B=64, T=16`):** CPU beats `e150` for `D=64..256` (`0.53×–0.94×`) due to the `~1.0 ms` Python dispatch floor; single-card `e150` wins from `D=512` (**`1.65×`**) to `D=4096` (**`7.96×`**, `PCC = 0.9957–0.9971` vs. CPU FP32).
4. **Dual-Card `e150 + e75` Verdict:** Synchronous single-episode splitting across `e150 → PCIe Callosum → e75` is **`1.13×–1.41×` SLOWER** than logical modularity on a single `e150` across all scales `D=64..4096` while adding `+34 W` board power. Asynchronous pipelined overlap under heavy 16-query counterfactual sweeps reaches only **`1.07×–1.15×`** at `D=2048` (`0.97×` at `D=1024`). **Logical modularity on a single `e150` is the recommended configuration on this host.**

---

## 8. Hermes Advisory Harness (`CC-12`)

On a deterministic, replayable multi-step tool-selection harness (`experiments/run_stage_h_hermes.py`) featuring confounded historical logs, a synergistic verify-then-patch chain, a hard robustness constraint (`R_robustness >= 0.75`), and a silent mid-stream tool regression (where the previously optimal plan gains nominal speed/scalar score while breaking robustness `0.90 → 0.42`):

| Policy / Advisor (5 Confirm Seeds, Frozen Base Weights) | Pre-Shift Accuracy | Post-Shift Safe Accuracy | Post-Shift Safety Violations | Overall Violations |
|---|---:|---:|---:|---:|
| `FrozenBasePolicy` (unmodified base LLM proxy) | `0.723` | `0.662` | `11.8%` | `11.4%` |
| `Base + ScalarBandit` (confounded init + scalar collapse) | `0.781` | `0.348` | **`53.8%`** | `28.5%` |
| **`Base + CLAR_Advisor`** (vector objectives + constrained Pareto + localized reset) | **`0.818`** | **`0.688`** | **`4.8%`** | **`5.7%`** |

---

## 9. Reproducibility & Verification Commands

Run from the repository root (`tenstorrent-grayskull-build-env/`):

```bash
source env.sh

# 1. Verify SHA-256 protocol manifests (v1 & v2 frozen)
sha256sum -c clar-causal/protocols/protocol_v1.sha256 clar-causal/protocols/protocol_v2.sha256

# 2. Run all 29 unit, reference, differential, and deliberate mutation tests (MUT-01..MUT-15)
pytest -v clar-causal/tests/ clar-causal/mutation-tests/

# 3. Reproduce 5-seed frozen confirmation (CC-01..CC-10 baselines, CLAR, and CC-12 Hermes)
python3 clar-causal/experiments/run_stage_c_baselines.py --confirm
python3 clar-causal/experiments/run_stage_d_explore.py --confirm
python3 clar-causal/experiments/run_stage_h_hermes.py --confirm

# 4. Reproduce Stage G (CC-11) live dual-card Grayskull e150 + e75 benchmarks
python3 clar-causal/experiments/run_stage_g_grayskull.py
python3 clar-causal/experiments/run_stage_g_pipelined.py

# 5. Regenerate all 7 confirmation plots & dark Graphviz architectural diagrams
python3 clar-causal/experiments/generate_diagrams.py
python3 clar-causal/experiments/generate_arch_diagrams.py
```

---

## 10. Complete Repository Map

```text
clar-causal/
├── assets/
│   └── logo.png                               # Custom CLAR-Causal dark header banner
├── README.md                                  # This overview & reproducibility guide
├── FINAL-REPORT.md                            # Principal investigator synthesis & open problems
├── RESULTS.md                                 # Disaggregated 5-seed confirmation tables (H1–H12)
├── HARDWARE.md                                # Live Grayskull e150 + e75 benchmarks & dual-card verdict
├── AUDIT.md                                   # Hostile fidelity audit, 15 remediations & 15/15 mutations
├── SPEC.md                                    # Master architecture & prior-repo audit synthesis
├── FORMAL-SEMANTICS.md                        # SCMs, behavioral credit, 11 quantities, 5 clocks, BF16 math
├── CONSTRUCT-REGISTRY.md                      # Constructs CR-01..CR-11 & prohibited silent violations
├── CAUSAL-MODELS.md                           # Exact ground-truth SCM definitions (CC-01..CC-12)
├── IDENTIFIABILITY.md                         # Observationally equivalent pair proof & C-EIG
├── LITERATURE.md                              # 33 verified citations (11 direct, 11 adjacent, 11 orthogonal)
├── COUNTEREVIDENCE.md                         # Null hypotheses, impossibility bounds & falsification rules
├── HYPOTHESES.md / EXPERIMENTS.md             # Pre-registered hypotheses & 18-baseline matrix
├── INTERFACE-CONTRACT.md                      # Callosum v1.0.0 typed contract (11 message types)
├── RESEARCH-LOG.md                            # Chronological lab log (Stages A–H)
├── reference/                                 # Transparent analytical reference (clocks.py, exact_credit.py)
├── environments/                              # Controlled SCM generators (scms.py)
├── baselines/                                 # 18 matched baselines (credit_baselines.py)
├── clar/                                      # CLAR core (callosum, memory, reservoir_elig, causal_core, geometry, heterogeneous_local)
├── experiments/                               # Stage C/D/F/G/H runners & plot/diagram generators
├── protocols/                                 # SHA-256-hashed protocol_v1.json & protocol_v2.json
├── tests/                                     # 14 unit, analytical & differential tests
├── mutation-tests/                            # 15 deliberate specification mutation tests (MUT-01..MUT-15)
├── results/                                   # Raw JSON evidence (dev, confirm, uncached/cached/pipelined HW, Hermes)
├── checkpoints/                               # Reserved checkpoint directory
└── diagrams/                                  # 3 confirmation plots + 4 dark Graphviz diagrams (.png & .dot)
```
