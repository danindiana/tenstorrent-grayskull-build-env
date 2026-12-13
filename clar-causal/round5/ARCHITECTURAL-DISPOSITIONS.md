# CLAR-Causal Round 5 — Architectural Component Dispositions (`ARCHITECTURAL-DISPOSITIONS.md`)

Every mechanism investigated across Rounds 1–4 receives an explicit operational disposition for **`CLAR-Minimal`** based strictly on empirical evidence rather than architectural ideology.

| Component | Rounds Evaluated | Disposition | Justification & Operational Role in Round 5 |
|---|---|---|---|
| **Exact Append-Only Event Ledger ($\mathcal E_t$)** | R1–R4 | **`RETAIN`** | Indispensable across all replacement ablations (retrained GRU/delta-memory/reservoir collapse to `2.28–2.36` vs `0.102`). Forms **Layer 0** of `CLAR-Minimal`. |
| **Lazy Exact Temporal Decay (`exp(-dt/tau)` FP64)** | R1–R3 | **`RETAIN`** | `13×` lower error than naive BF16 decay; eliminates slow-decay stall at `1.0`. Forms **Layer 1**. |
| **Statistical Drift-Triggered Correction (`P06`)** | R3–R4 | **`RETAIN`** | Strictly Pareto-dominated learned contextual learning-operator bandit (`0.129` MAE at `0.037×` FLOPs vs `0.147` at `1.157×`). Default **Layer 1/3** scheduler in `CLAR-Minimal`. |
| **Norm-Free Outcome-Verified Directional SVD** | R4 | **`RETAIN`** | `0/20` failures across all 5 adversarial regimes (CP 95% UB `0.1391`); clean-room replicated (`1.000` recall). Replaces R3 L2-norm shortcut. |
| **Orthogonal Polynomial + OLS `|t|>3.5` + Active `do(X)`** | R3–R4 | **`RETAIN`** | Exact recovery (`F1=1.000, FDR=0.000`) on continuous O3 Hermite/Legendre & active deconfounding (`153×` CF-MSE drop). Forms **Layer 1**. |
| **Compact Internal-Val-Guarded Neural Residual** | R4 | **`RETAIN`** | Only neural component that earns its cost: matches `9.45B`-FLOP neural-only MSE (`0.133` vs `0.130`) at `236×` fewer FLOPs (`40M`) while refusing to overfit exogenous noise. Forms **Layer 2**. |
| **Typed Semantic Operator Contracts (`SemanticTensor`)** | R4 | **`RETAIN`** | Statically & dynamically blocks invalid compositions (`OBSERVATIONAL_CORR -> INTERVENTIONAL_EFFECT`) with identical shapes (`20/20` confirm). Core of **Layer 3**. |
| **Handwritten Solver Rule (`S7`) + Online Bandit (`S8`)** | R4 | **`RETAIN_CONDITIONALLY`** | Keep `S7` as stationary default (`0.030` regret); investigate learned operator composition (`R5-07`) where fixed rules cannot enumerate novel multi-step pipelines. |
| **Typed 9-Op Procedural Learner + `ABSTAIN`** | R4 | **`RETAIN_CONDITIONALLY`** | Unique `69.5%` unsolvable abstention & lowest safety violations (`4.4%`); must now be tested with a **real live LLM (`qwen3:4b-q4_K_M`)** in `R5-09`/`R5-10`. |
| **Inter-Module Cooperation (`M0, M1, M2, M3`)** | R4 | **`RETAIN_CONDITIONALLY`** | Strong positive transfer (`M0->M2/M3`, `M3->M1`), but negative `M2->M3 (-0.262)` without `M0` requires context-gated communication (`R5-01`). |
| **Retrospective Clue-A/B EM (`R4-03`)** | R4 | **`INVESTIGATE`** | `96.1%` recall but `1/20` partial EM tail (`49012`, `mean MAE 0.276 > 0.20`). Upgrade to CV-shrunk weighted multi-hypothesis inference (`R5-02`, `n=60` confirm). |
| **Level-III Continuous Meta-Learning (`R4-10`)** | R4 | **`INVESTIGATE`** | Strong `-0.200` MAE gain over `M1b`, but at `2.86×` FLOPs and without $\theta$/$\psi$ transplant isolation. Primary scientific test of Round 5 (`R5-04`, `R5-05`, `R5-06`). |
| **Grayskull Precision-Aware Accelerator Execution** | R1–R4 | **`INVESTIGATE`** | Precision reranking works (`0.00%` flips), but single matmuls are PCIe-bound (`0.28–0.42×`) and 4-layer chain needed `99.6%` rerank (`4.31–4.63× < 5×`). Investigate **persistent device-resident pipelines & calibrated rerank thresholds** (`R5-08`). |
| **Fixed Recurrent Reservoirs (`Family D`)** | R1–R4 | **`REJECT`** | Collapse on unit-norm delayed credit (`2.357` MAE) and smooth nonlinear regression (`0.871` MSE). Pruned from `CLAR-Minimal`. |
| **Explicit Causal Geometry (`CC-08`)** | R1–R2 | **`REJECT`** | Outperformed by matched-supervision IIT MLP (`0.057` vs `0.080–0.097`). |
| **R3 L2-Norm-Max Salience Shortcut** | R3–R4 | **`REJECT`** | Collapses to `0.00%` recall (`20/20` failures) under unit normalization. |
| **Learned Bandit Over Learning Ops (`R4-05 P10`)** | R4 | **`REJECT`** | Strictly Pareto-dominated by 2-line drift trigger `P06` (`10×–31×` cheaper FLOPs). |
| **Pure Local Three-Factor Learning** | R1–R3 | **`REJECT`** | Consistently fails global BPTT and drift-triggered analytical adaptation parity. |
