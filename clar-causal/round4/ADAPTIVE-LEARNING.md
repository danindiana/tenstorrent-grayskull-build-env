# CLAR-R4-05: Adaptive Learning-Operator Allocation (`ADAPTIVE-LEARNING.md`)

**Hypothesis Tested:** `H-R4-04` — A learned sequential policy over 6 learning operators $\mathbb L = \{L_{\mathrm{none}}, L_{\mathrm{local}}, L_{\mathrm{replay}}, L_{\mathrm{global}}, L_{\mathrm{structural}}, L_{\mathrm{interface}}\}$ outperforms fixed schedules and handwritten heuristics under matched total FLOPs and unseen shift schedules.
**Confirmation Split:** Untouched one-shot `confirm` (`n = 20`, seeds `[49001..49020]`).
**Verdict:** **CONTRADICTED HYPOTHESIS (`[LIM-02]`)** — preserved verbatim as a core negative scientific finding.

---

## 1. Confirmation Results (`n = 20`, Unseen Shift Schedule & Standard Schedule)

All pretraining FLOPs, Sherman-Morrison bandit update FLOPs, and native-dtype replay/optimizer bytes are billed in consistent true FLOP units (Pass 1 `HIGH-01` remediated; zero target-stream `W_init`/`cov_init` leakage).

| Policy | Std Future MAE | Unseen Future MAE (± SD) | Unseen Post-Flip MAE | Online FLOP Ratio vs Global | Total FLOP Ratio (incl. Pretrain) | Memory Bytes |
|---|---:|---:|---:|---:|---:|---:|
| `P01_NeverLearn` | `1.1654` | `1.2851 ± 0.2053` | `1.7337` | `0.000x` | `0.000x` | `9,632 B` |
| `P02_AlwaysLocal` | `0.2389` | `0.2392 ± 0.0294` | `0.4223` | `0.118x` | `0.118x` | `9,632 B` |
| `P03_AlwaysGlobal` | `0.1208` | `0.1220 ± 0.0099` | `0.1845` | `1.000x` | `1.000x` | `9,632 B` |
| `P04_FixedPeriodic_16` | `0.1845` | `0.1830 ± 0.0255` | `0.2484` | `0.176x` | `0.176x` | `9,632 B` |
| `P05_ErrorTriggered` | `0.1370` | `0.1391 ± 0.0097` | `0.1823` | `0.055x` | `0.055x` | `9,632 B` |
| **`P06_DriftTriggered` (Pareto Winner)** | **`0.1293`** | **`0.1293 ± 0.0099`** | **`0.1692`** | **`0.037x`** | **`0.037x`** | `9,632 B` |
| `P07_UncertaintyTriggered` | `0.1888` | `0.1916 ± 0.0143` | `0.2726` | `0.137x` | `0.137x` | `9,632 B` |
| **`P08_HandwrittenAdaptive`** | `0.1455` | `0.1410 ± 0.0143` | `0.1819` | **`0.037x`** | **`0.037x`** | `9,632 B` |
| `P09_ContextualBandit_PiLearn` | `0.2050` | `0.2106 ± 0.0299` | `0.2298` | `0.408x` | `0.408x` | `11,648 B` |
| `P10_CLAR_SequentialMetaPolicy` | `0.1503` | `0.1470 ± 0.0286` | `0.1889` | `0.373x` | `1.157x` | `11,648 B` |
| `P11_OracleScheduler` *(Privileged)* | `0.1176` | `0.1176 ± 0.0104` | `0.1453` | `0.043x` | `0.043x` | `9,632 B` |

---

## 2. Why `H-R4-04` Failed (Key Scientific Insight)

1. **Simple Observable Error/Drift Triggers Beat Contextual Bandits Here:** Once target-stream leakage was removed and pretraining + bandit FLOPs were billed honestly, `P06_DriftTriggered` (`0.1293` MAE at `3.7%` of global FLOPs!) and `P08_HandwrittenAdaptive` (`0.1410` MAE at `3.7%` FLOPs) **strictly Pareto-dominate** `P10_CLAR_SequentialMetaPolicy` (`0.1470` MAE at `37.3%` online / `115.7%` total FLOPs!).
2. **Why:** Learning a 6-arm contextual UCB policy over a delayed $H=4$-episode horizon requires exploration across all 6 operators and carries continual Sherman-Morrison + exploration overhead. When sudden shifts produce large, clean prediction-error spikes relative to EMA error, a 2-line drift trigger (`P06`) achieves near-oracle efficiency (`0.1293` vs `P11_Oracle = 0.1176`) at **10× lower online FLOPs and 31× lower total FLOPs**.
3. **Partial Positive:** `P10` *does* beat fixed periodic retraining (`P04_FixedPeriodic_16 = 0.1830`) and `P02_AlwaysLocal (0.2392)` on MAE, and `MUT-R4-07` confirms that multidimensional cost weighting prevents FLOP runaway vs scalar flattening. Nevertheless, **we reject complex learned learning-operator bandits whenever low-dimensional drift/error statistics are directly observable**.

![R4-05 Contradicted Adaptive Allocation and R4-07 Solver Regret](diagrams/fig_r4_04_adaptive_allocation_and_solver_regret.png)
