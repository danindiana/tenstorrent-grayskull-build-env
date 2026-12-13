# CLAR-Causal Round 4
## Architectural Minimality, Cooperative Learning, and Adaptive Computational Allocation

> **Research Question:** *Can a persistent learning architecture acquire the ability to choose how it learns, rather than merely learning parameters within a predetermined computational architecture?*

Round 4 investigates CLAR-Causal across 10 controlled experiments (`R4-01`..`R4-10`), an independent Round 3 reproduction & regression corpus (`CLAR-R4-00`), live physical dual-card Tenstorrent Grayskull (`e150` + `e75`) precision-aware execution (`R4-08`), 20 production-boundary behavioral mutation tests (`MUT-R4-01..20`), a two-pass separate-context adversarial audit (`AUDIT-R4.md`: Pass 1 **`HOLD`** [19 defects] -> Pass 2 **`PASS_WITH_LIMITATIONS`** [19/19 verified fixed]), and an **untouched one-shot confirmation run** on `n = 20` fresh seeds `[49001..49020]` (exact Clopper-Pearson 95% upper bound `0.1391` at `0/20` failures).

---

## Key Visual Findings (`n = 20` Untouched Confirmation + Live Grayskull Hardware)

| Cooperative Transfer & Shuffled Controls (`R4-01`) | Norm-Free Salience (`R4-02`) & Retrospective Discovery (`R4-03`) |
|---|---|
| ![R4-01 Transfer Matrix](diagrams/fig_r4_01_cooperation_transfer_matrix.png) | ![R4-02 and R4-03](diagrams/fig_r4_02_adversarial_salience_and_retrospective.png) |

| Architectural Minimality (`R4-06`) & Interactions (`R4-04`) | Contradicted Allocation (`R4-05`) & Solver Regret (`R4-07`) |
|---|---|
| ![R4-06 and R4-04](diagrams/fig_r4_03_minimality_pareto_and_interactions.png) | ![R4-05 and R4-07](diagrams/fig_r4_04_adaptive_allocation_and_solver_regret.png) |

| Live Grayskull Precision & Crossover (`R4-08`) | Hermes Procedural (`R4-09`) & Level-III Meta-Learning (`R4-10`) |
|---|---|
| ![R4-08 Grayskull](diagrams/fig_r4_05_grayskull_precision_crossover.png) | ![R4-09 and R4-10](diagrams/fig_r4_06_hermes_procedural_and_level3_meta.png) |

---

## Headline Summary (Honest Confirmed + Negative/Partial Findings)

- **Confirmed (`6`):**
  - `H-R4-01` (`R4-01`): 3 strong positive single-edge transfers (`M0->M2 +1.378`, `M0->M3 +0.557`, `M3->M1 +0.561`) surviving shuffled-message and post-training lesion controls (`95% CIs` excl. 0; `[LIM-05]`).
  - `H-R4-02` (`R4-02`): `0/20` failures across all 5 adversarial norm-free regimes (`MAE 0.065–0.083`, recall `99.7%–99.8%`, exact CP 95% UB `0.1391`) while Round 3's norm shortcut fails `20/20` (`MAE 2.29–2.32`); causal online salience verified bit-exact (`0.0` future perturbation error).
  - `H-R4-04` (`R4-04`): Non-binary continuous/nonlinear interaction discovery (`F1 = 0.980–1.000`); active `do(X)` breaks confounding in `G5` (`FDR 0.510 -> 0.000`, `153×` lower CF-MSE).
  - `H-R4-06` (`R4-06`): Minimal analytical-neural hybrid (`Family C`, `5.0 KB` inference state, `40M` FLOPs) matches `Family B` (`9.45B` FLOPs, `236×` cheaper) on smooth nonlinearities while solving unit-norm delayed credit where neural-only, reservoirs, and R3 CLAR all collapse (`2.36` MAE). Classical-only (`Family A`) edges Task 1 at `3.19M` FLOPs (`[LIM-07]`).
  - `H-R4-09` (`R4-09`): Learned 9-op typed procedures (`A09 = 0.895`) crush Round 3's handwritten rule `A02 (0.212)` and frozen event log `A03 (0.325)` under diagnostic/safety shifts, uniquely learning calibrated `ABSTAIN (69.5% vs 0%)` and lowest safety violations (`4.4%`); narrow completion margin vs fair `A07/A08` (`[LIM-04]`).
  - `H-R4-10` (`R4-10`): Genuine Level-III continuous meta-learning (`M3 = 0.8379`) strictly outperforms **strong tuned frozen Level-I** (`M1b`, `-0.1995`, **20/20 seeds negative**, CI `[-0.228, -0.170]`) and Level-II bandit (`-0.0612`) on unseen multi-regime generators with zero shift-timestamp leakage, at `2.86×` total FLOPs (`[LIM-08]`).
- **Partially Confirmed / Contradicted (`4` — preserved verbatim):**
  - `H-R4-05` (`R4-05`): **Contradicted** — simple observable drift triggers (`P06 = 0.1293`, `0.037×` FLOPs) strictly Pareto-dominate learned contextual operator bandits (`P10 = 0.1470`, `0.373×` online / `1.157×` total FLOPs) (`[LIM-02]`).
  - `H-R4-08` (`R4-08`): **Precision confirmed (`0.00%` BF16 flips at `15.6%–21.1%` rerank), Speedup target contradicted** — single matmuls with D2H `to_torch` + rerank are PCIe-bound (`0.28×–0.42×` CPU FP64); 4-layer device-resident chain reaches `4.31×` (e150) / `4.63×` (dual), below `5.0×`, with `99.6%` rerank (`[LIM-01]`).
  - `H-R4-03` (`R4-03`): **Partially confirmed** — full-$D$ rotation-invariant EM hits `96.1%` mean recall (`19/20 >= 94.4%`) and `0.1895` median MAE, but 1/20 partial EM seed (`49012: rec 0.611, MAE 1.932`) raises mean MAE to `0.2761 > 0.20`.
  - `H-R4-07` (`R4-07`): **Partially confirmed** — 1-arm online bandit `S8` passes `<= 0.15` regret (`0.1279`) and beats all fixed solvers by `> 19×`, yet correctly ordered `S7_HandwrittenRule (0.0299)` still wins on stationary mixtures (`[LIM-03]`).

---

## Complete 28-Document Index (`clar-causal/round4/`)

- **Executive & Synthesis:** [FINAL-REPORT-R4.md](FINAL-REPORT-R4.md) | [RESULTS-R4.md](RESULTS-R4.md) | [AUDIT-R4.md](AUDIT-R4.md) | [COUNTEREVIDENCE-R4.md](COUNTEREVIDENCE-R4.md) | [RESEARCH-LOG-R4.md](RESEARCH-LOG-R4.md)
- **Foundations & Formal Specifications:** [SPEC-R4.md](SPEC-R4.md) | [CONSTRUCT-REGISTRY-R4.md](CONSTRUCT-REGISTRY-R4.md) | [FORMAL-SEMANTICS-R4.md](FORMAL-SEMANTICS-R4.md) | [OPERATOR-CONTRACTS.md](OPERATOR-CONTRACTS.md) | [CAUSAL-INFORMATION-LEDGER-R4.md](CAUSAL-INFORMATION-LEDGER-R4.md) | [IDENTIFIABILITY-R4.md](IDENTIFIABILITY-R4.md) | [HYPOTHESES-R4.md](HYPOTHESES-R4.md) | [EXPERIMENTS-R4.md](EXPERIMENTS-R4.md) | [LITERATURE-R4.md](LITERATURE-R4.md) | [REPRODUCTION-R4.md](REPRODUCTION-R4.md)
- **Experiment Reports (`R4-01`..`R4-10`):** [COOPERATIVE-LEARNING.md](COOPERATIVE-LEARNING.md) | [TRANSFER-MATRIX.md](TRANSFER-MATRIX.md) | [RETROSPECTIVE-SALIENCE.md](RETROSPECTIVE-SALIENCE.md) | [INTERACTION-GENERALIZATION.md](INTERACTION-GENERALIZATION.md) | [ADAPTIVE-LEARNING.md](ADAPTIVE-LEARNING.md) | [ARCHITECTURAL-MINIMALITY.md](ARCHITECTURAL-MINIMALITY.md) | [SOLVER-SELECTION.md](SOLVER-SELECTION.md) | [PRECISION-AWARE-COMPUTATION.md](PRECISION-AWARE-COMPUTATION.md) | [HARDWARE-R4.md](HARDWARE-R4.md) | [PROCEDURAL-LEARNING.md](PROCEDURAL-LEARNING.md) | [HERMES-EVALUATION-R4.md](HERMES-EVALUATION-R4.md) | [META-LEARNING.md](META-LEARNING.md)

---

## Reproducibility & Verification Commands

```bash
source env.sh
# 1. Verify cryptographic protocol hashes
(cd clar-causal/round4/protocols && sha256sum -c protocol_r4_dev.sha256 protocol_r4_confirm.sha256)
# 2. Run all 34 Round 4 tests (6 R3 regression + 8 R4 unit + 20 production-boundary mutations)
pytest -v clar-causal/round4/regression-corpus/ clar-causal/round4/tests/ clar-causal/round4/mutation-tests/
# 3. Inspect untouched one-shot confirmation results (do NOT overwrite historical confirm artifact!)
cat clar-causal/round4/results/r4_confirm_all.json | head -n 40
```
