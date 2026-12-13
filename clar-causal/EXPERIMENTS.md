# CLAR-Causal Experimental Protocol & Baseline Matrix

**Document Status:** Stage A — Experimental Specification (Sections 12, 13, 15)

---

## 1. Fair Comparison & Anti-Confounding Protocol

1. **Matched Information Access:** Every non-oracle baseline receives the *exact* same `(O_t, A_t, R_t, dt, intervention_flag)` stream as CLAR. Methods that use observational data only are compared against CLAR in observational-only mode; methods granted randomized intervention episodes are compared under identical interventional budgets $N_{\mathrm{int}}$.
2. **Oracle Controls Explicitly Labeled:** `OracleCausalGraph` (true DAG + exact Bayes/interventional adjustment) and `IIT_Privileged` (known counterfactual supervision during training) are separated into a **Privileged Control** tier and never presented as deployable learners.
3. **Matched Resource & Optimization Budgets:** Neural baselines (`GRU`, `CentralizedMLP`, `ModularGlobalBP`, `FixedReservoir`, `LinearReservoir`, `RUDDER_LSTM`, `AssociativeMemory`) match trainable parameter count (within $\pm 15\%$), persistent state floats, training episodes, and optimizer schedule where applicable.
4. **No Aggregate Score:** All 23 metrics in Section 15 (applicable per environment) are logged individually in structured JSON/CSV tables—never collapsed into a single composite benchmark score.

---

## 2. Baseline Suite (Section 13 Coverage)

| Baseline ID | Method | Category | Key Role in Experimental Matrix |
|---|---|---|---|
| `B01_Random` | Random credit assignment | Trivial control | Lower bound on CC-01..CC-06 |
| `B02_Uniform` | Uniform temporal/channel credit | Trivial control | Tests whether credit localization beats uniform spread (CC-01, CC-02, CC-04) |
| `B03_Recency` | Exponentially recency-weighted credit | Heuristic | Exposes recency bias on delayed credit (CC-02) |
| `B04_TDLambda` | TD($\lambda$) with decaying eligibility trace | Classical RL | Delayed credit & scalar bootstrapping baseline (CC-02, CC-06) |
| `B05_ConvElig` | Conventional single-timescale 3-factor eligibility | Local neuro-RL | Hilbertbrane failure control (CC-01, CC-02, CC-10) |
| `B06_RUDDER` | RUDDER-style predictive return decomposition | Delayed RL | Expected to succeed on CC-02, **fail on CC-06 spurious predictors** |
| `B07_COCOA` | Counterfactual Contribution Analysis / CCA | Counterfactual RL | Strong scalar counterfactual baseline (CC-02, CC-03, CC-04, CC-06) |
| `B08_FixedRes` | Fixed random tanh reservoir + ridge readout | Reservoir | Tests memory-nonlinearity & fading-memory limits (CC-01, CC-02, CC-04) |
| `B09_LinRes` | Linear multi-timescale recurrent reservoir + readout | Reservoir | Separates linear temporal capacity from nonlinear interaction (CC-02, CC-04) |
| `B10_GRU` | Standard GRU trained with BPTT | Recurrent NN | Conventional deep sequence baseline (CC-01..CC-07, CC-09, CC-10) |
| `B11_AssocMem` | Conventional key-value associative memory (Hebbian/delta) | Memory | Tests un-gated vs selective memory under distractors (CC-02) |
| `B12_EventLog` | Explicit exact event log + learned ridge/MLP credit estimator | Strong non-neuromorphic | Critical null-hypothesis challenger! (CC-01..CC-06) |
| `B13_ObsCGM` | Observational causal graphical model (naive adjustment / PC-style) | Causal baseline | Tests observational bias under latent confounding (CC-03, CC-05) |
| `B14_IntCGM` | Interventional Bayesian causal graphical model | Strong causal challenger | Null-hypothesis challenger with matched intervention access (CC-01, CC-03..CC-05) |
| `B15_OracleCGM` | Privileged true-DAG causal oracle | **Privileged Oracle** | Exact theoretical ceiling on CC-01..CC-06 |
| `B16_CentBP` | Centralized MLP/GRU with end-to-end global BP | Neural centralized | Control for CC-07, CC-09, CC-10 |
| `B17_ModGlobalBP` | Modular mechanism network with global BP | Neural modular | Isolates modularity vs local learning (CC-07, CC-09, CC-10) |
| `B18_ScalarObj` | CLAR/RL with premature linear scalarization $\mathbf{w}^\top \mathbf{R}$ | Multi-objective ablation | Demonstrates loss of non-convex Pareto solutions & CC-07 transfer |

---

## 3. Environment-by-Environment Experiment Matrix

- **CC-01 (Independent Mechanisms):** `B01`, `B02`, `B05`, `B08`, `B10`, `B12`, `B14`, `B15_Oracle`, `CLAR` (standard + rotated inputs; correlated observational actions $\rho=0.7$ + interventional probes).
- **CC-02 (Delayed Credit):** `B02`, `B03`, `B04`, `B05`, `B06`, `B07`, `B08`, `B09`, `B10`, `B11`, `B12`, `CLAR` (factorially varying $N_{\mathrm{dist}} \in \{0, 4, 16, 32, 64\}$, $T_{\mathrm{phys}} \in \{0.5, 5.0, 50.0\}\text{ s}$, plus eligibility comparison: single-$\tau$, multiscale exp, power-law cascade, event-gated, low-rank sketch, soft selective write, and BF16 vs FP32 vs lazy-guard decay).
- **CC-03 (Confounding & Identifiability):** `B06`, `B07`, `B10`, `B12`, `B13_ObsCGM`, `B14_IntCGM`, `B15_Oracle`, `CLAR` across: (a) Simpson sign reversal (`obs` vs `int`), (b) Observationally equivalent pair $(\mathcal{M}_1, \mathcal{M}_2)$ uncertainty/abstention, (c) Active curiosity (C-EIG vs random vs novelty-TV curiosity).
- **CC-04 (Synergy & Redundancy):** `B02`, `B07`, `B08`, `B10`, `B12`, `B14`, `B15_Oracle`, `CLAR_AdditiveAblation`, `CLAR` across AND, OR, XOR, Inhibition, Continuous Threshold.
- **CC-05 (Mediation):** `B10`, `B13_ObsCGM`, `B14_IntCGM`, `B15_Oracle`, `CLAR` on linear mediation, interactive mediation, and mediator-confounded ($U_{ZR}$) regimes.
- **CC-06 (Spurious Predictors):** `B04`, `B06_RUDDER`, `B07_COCOA`, `B10_GRU`, `B12_EventLog`, `B14_IntCGM`, `CLAR` under train correlation $+0.95$ vs OOD reversal $-0.95$ & zero correlation.
- **CC-07 (Mechanism Replacement & Multi-Objective Pareto):** `B16_CentBP`, `B17_ModGlobalBP`, `B18_ScalarObj`, `CLAR_VectorModular` — Phase 1 learn 3 mechanisms, Phase 2 flip Mechanism 2, measure adaptation steps & interference on Mechanisms 1 & 3; separate non-convex 2D/5D Pareto frontier test (`linear scalarization` vs `Pareto / constrained / lexicographic / Chebyshev`).
- **CC-08 (Causal Abstraction Geometry):** All 8 geometries (`G1_Fixed`, `G2_StaticOrth`, `G3_ContextMetric`, `G4_SparseProj`, `G5_LowRankDyn`, `G6_Factorized`, `G7_IIT_Privileged`, `G8_UnconstrainedMLP`) at matched trainable parameters.
- **CC-09 (Heterogeneous Callosum & Stability):** `Centralized_CLAR` vs `Heterogeneous_Callosum_CLAR` + cross-seed CKA, SVCCA, forbidden-variable leakage probe ($U$ and future $R$), linear model stitching, and cross-Callosum causal interchange interventions.
- **CC-10 (Local Learning):** `Global_BPTT`, `Modular_GlobalBP`, `Scalar_3Factor`, `CLAR_LocalExact`, `CLAR_LocalSketch_r1`, `CLAR_LocalSketch_r4` — separate reporting of Behavioral Credit MAE and Parameter-Gradient Cosine Similarity.
- **CC-11 (Grayskull Hardware):** CPU FP32 vs Single-Card `e150` vs Single-Card `e75` vs Dual-Card `e150+e75` (`CreateDevices([0,1])`) across $D \in \{64, 128, 256, 512, 1024, 2048\}$ + BF16 slow-decay quantization study.
- **CC-12 (Hermes Advisory Transfer):** Frozen Base Policy vs Base + Scalar Bandit Advisor vs Base + CLAR-Causal Advisory Substrate on replayable multi-objective tool-workflow benchmark with confounding, delayed failure, synergy, and mid-stream tool replacement.
