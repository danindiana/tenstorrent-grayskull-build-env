# CLAR-Causal Round 3
## Compositional Sufficiency, Persistent Learning, and Structural Credit Discovery

Round 3 investigates whether **one continuously operating CLAR instance** $\mathcal S_t = (H_t, E_t, M_t, \mathcal E_t, Q_t, \mathcal G_t, \Theta_t)$ — operating with **zero resets** and **zero experiment-specific routing** — can compose latent causal discovery, reliable delayed credit assignment, unknown higher-order interaction discovery, two-timescale hybrid learning, semantic interface stability, blind localized structural revision, adaptive dual-card Tenstorrent Grayskull (`e150` + `e75`) scheduling, and persistent zero-shot Hermes advisory learning across unseen software-engineering bug families.

> **Research Integrity:** All Round 1 (`../`) and Round 2 (`../round2/`) files are preserved strictly read-only. Confirmation seeds `[39001..39005]`, unseen procedural DAG topologies `G_confirm_0..4`, horizons `d=64 & d=96`, and unseen Hermes bug families `F09..F12` remained cryptographically locked until after a 3-pass independent separate-context adversarial audit (`AUDIT-R3.md`, `PASS_WITH_LIMITATIONS`, `0` open `CRITICAL`/`HIGH` defects) and SHA-256 freeze of `protocols/protocol_r3_confirm.json`, then executed **EXACTLY ONCE**.

![CLAR-Causal Round 3 Unified Architecture](diagrams/fig_r3_01_unified_architecture.png)

---

## Executive Confirmation Scorecard (`G_confirm_0..4`, `[39001..39005]`)

| Hypothesis | Experiment | Untouched Confirmation Headline | Verdict |
|---|---|---|---|
| **H-R3-01** Compositional Sufficiency | `R3-02` | MCC `0.9497`, Delay MAE `0.0404`, XOR MSE `0.0000`, Shift ID `1.000`, Drift `0.0000`, `0` resets | **Supported w/ Limitations** |
| **H-R3-02** Structural Persistence | `R3-07` | R6 recurrence `7.2 ± 2.6` steps (`10.3×` vs SGD `73.8`), R8 unid drift `0.0000`, R9 dorm `0.0000` | **Partially Supported** |
| **H-R3-03** Unknown Higher-Order Discovery | `R3-03` | Zero-marginal 3-way XOR up to $K=64$: `F1 = 1.000`, `FDR = 0.000`, `MSE = 0.00001` (`9.99 ms`) | **Supported** *(binary Walsh)* |
| **H-R3-04** Reliable Delayed Credit | `R3-04` | `0/30` failures (`20` dev $d=64$ + `5` confirm $d=64$ + `5` confirm $d=96$, worst `0.1521` vs R2 `1.9182`/`0.6036`) | **Supported** |
| **H-R3-05** Hybrid Local + Global Learning | `R3-05` | `Hybrid_Every16`: `0.0806` MAE at `0.65×` BPTT FLOPs; `Hybrid_Drift`: best imm. shift `0.2314` at `0.45×` | **Supported (Pareto)** |
| **H-R3-06** Semantic Interface Stability | `R3-06` | Blind `I09_IIT`: `0.0061–0.0084` linear, `0.0884` nonlinear; exposes `CKA = 1.000` raw failure (`2.57`) | **Supported** |
| **H-R3-07** Blind Structural Revision | `R3-02/07` | `1.000` blind shift ID, `0` FP, `0.0000` unaffected drift, `0.0000` unidentifiable drift | **Supported** |
| **H-R3-08** Adaptive Grayskull Scheduling | `R3-08` | Live `e150+e75`: `1.50×–1.52×` heavy async; `1.43×` stream & `17.1%` p95 cut vs `e150`; `100%` stale reject | **Supported w/ Limitations** |
| **H-R3-09** Architectural Necessity | `R3-09` | Ablations prove every component necessary (`-Ledger: 72×` worse), but classical spectral/ModularBPTT rival CLAR | **Partially Supported / Mixed** |
| **H-R3-10** Persistent Hermes (Unseen `F09..F12`) | `R3-10` | Zero oracle labels: CLAR `comp=0.928, viol=0.016, rec=4.2` beats EventLog (`0.906`), Bandits & ConvCausal | **Supported w/ Limitations** |

---

## Visual Highlights

| Compositional Interference & Competitors | Unknown XOR & Delayed-Credit Reliability |
|---|---|
| ![R3-02 & R3-09](diagrams/fig_r3_02_compositional_and_competitors.png) | ![R3-03 & R3-04](diagrams/fig_r3_03_interactions_and_reliability.png) |

| Hybrid Two-Timescale & Semantic Interfaces | 10-Regime Zero-Reset Persistent Trajectory |
|---|---|
| ![R3-05 & R3-06](diagrams/fig_r3_04_hybrid_and_interfaces.png) | ![R3-07](diagrams/fig_r3_05_persistent_10regime.png) |

| Live Dual-Card Grayskull & Unseen Hermes Transfer |
|---|
| ![R3-08 & R3-10](diagrams/fig_r3_06_hardware_and_hermes.png) |

---

## Complete Document & Artifact Index (24 Reports)

- **Executive & Synthesis:** [`FINAL-REPORT-R3.md`](FINAL-REPORT-R3.md) (answers all 15 questions) | [`RESULTS-R3.md`](RESULTS-R3.md) | [`AUDIT-R3.md`](AUDIT-R3.md) | [`COUNTEREVIDENCE-R3.md`](COUNTEREVIDENCE-R3.md) | [`RESEARCH-LOG-R3.md`](RESEARCH-LOG-R3.md)
- **Formal Specifications:** [`SPEC-R3.md`](SPEC-R3.md) | [`CONSTRUCT-REGISTRY-R3.md`](CONSTRUCT-REGISTRY-R3.md) | [`FORMAL-SEMANTICS-R3.md`](FORMAL-SEMANTICS-R3.md) | [`CAUSAL-INFORMATION-LEDGER-R3.md`](CAUSAL-INFORMATION-LEDGER-R3.md) | [`UNIFIED-ENVIRONMENT.md`](UNIFIED-ENVIRONMENT.md) | [`IDENTIFIABILITY-R3.md`](IDENTIFIABILITY-R3.md) | [`INTERFACE-CONTRACT-R3.md`](INTERFACE-CONTRACT-R3.md) | [`HYPOTHESES-R3.md`](HYPOTHESES-R3.md) | [`EXPERIMENTS-R3.md`](EXPERIMENTS-R3.md) | [`LITERATURE-R3.md`](LITERATURE-R3.md)
- **Experimental Deep-Dives:** [`REPRODUCTION-R3.md`](REPRODUCTION-R3.md) | [`COMPOSITIONAL-SUFFICIENCY.md`](COMPOSITIONAL-SUFFICIENCY.md) | [`INTERACTION-DISCOVERY.md`](INTERACTION-DISCOVERY.md) | [`DELAYED-CREDIT-ANALYSIS.md`](DELAYED-CREDIT-ANALYSIS.md) | [`HYBRID-LEARNING.md`](HYBRID-LEARNING.md) | [`PERSISTENT-LEARNING.md`](PERSISTENT-LEARNING.md) | [`HARDWARE-R3.md`](HARDWARE-R3.md) | [`HERMES-EVALUATION-R3.md`](HERMES-EVALUATION-R3.md)
- **Protocols & Checkpoints:** `protocols/protocol_r3_dev.json` + `.sha256` | `protocols/protocol_r3_confirm.json` + `.sha256` | `checkpoints/r3_{dev,val,confirm}_checkpoints.npz`
- **Verification Suites (`32/32` passing):** `tests/test_r3_units.py` (`6`), `mutation-tests/test_mutations_r3.py` (`18` behavioral mutations `MUT-R3-01..18`), `regression-corpus/test_r2_regression_corpus.py` (`8` preserved Round 2 regression traps `REG-01..08`).

## Quick Verification Commands

```bash
source env.sh
# 1. Verify cryptographic protocol hashes
(cd clar-causal/round3/protocols && sha256sum -c protocol_r3_dev.sha256 protocol_r3_confirm.sha256)
# 2. Run ALL Round 1, Round 2, and Round 3 unit, mutation & regression suites (isolated per round)
pytest -v clar-causal/tests/ clar-causal/mutation-tests/
pytest -v clar-causal/round2/tests/ clar-causal/round2/mutation-tests/
pytest -v clar-causal/round3/tests/ clar-causal/round3/mutation-tests/ clar-causal/round3/regression-corpus/
```
