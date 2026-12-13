# CLAR-R4-06: Architectural Minimality & Resource-Matched Replacement Ablations (`ARCHITECTURAL-MINIMALITY.md`)

**Hypothesis Tested:** `H-R4-05` — A reduced analytical-neural hybrid (`Family C`) retains CLAR's capabilities across unit-norm delayed credit (Task 1) and smooth nonlinear regression (Task 2) at dramatically lower compute and inference state than neural-only (`Family B`), while exposing exactly where analytical operators already suffice (`[LIM-07]`).
**Confirmation Split:** Untouched one-shot `confirm` (`n = 20`, seeds `[49001..49020]`).
**Verdict:** **Confirmed experimental result (with Limitation `[LIM-07]`)**.

---

## 1. Five Competing Architectural Families (`n = 20` Confirm, Complete Native-Dtype Resource Accounting)

All byte counts use native `.nbytes` (no `float32` halving) and explicitly separate 1-episode inference buffer (`infB`) from the full `n_tr = 182` training replay ledger (`fullB`, `~626 KB`), plus Adam moment buffers and exact `_reward_contrastive_direction` FLOPs (`CRITICAL-07`, `HIGH-08` remediated).

| Architectural Family | Task 1: Unit-Norm Delayed MAE | Task 2: Smooth Nonlinear MSE | Inference Memory (`infB`, incl. opt state) | Total incl. `n_tr` Training Ledger (`fullB`) | Total FLOPs |
|---|---:|---:|---:|---:|---:|
| **`A_ClassicalOnly_Minimal`** *(general deg-2 poly + RBF)* | **`0.0985 ± 0.0233`** | `0.2537 ± 0.0326` *(RBF `~0.23`)* | `5,544 B` | `626,736 B` | **`3.19M`** |
| `B_NeuralOnly_EndToEnd` *(tuned GRU + CosineLR + MLP)* | `2.3579 ± 0.1485` | **`0.1295 ± 0.0359`** | `51,960 B` | `676,584 B` | `9,453.10M` |
| **`C_AnalyticalNeural_MinimalHybrid`** | **`0.1015 ± 0.0408`** | **`0.1325 ± 0.0295`** | **`5,012 B`** | `626,204 B` | `40.01M` |
| `D_ReservoirHybrid` *(32-unit ESN + ridge)* | `2.3574 ± 0.1498` | `0.8708 ± 0.7709` | `24,320 B` | `648,944 B` | `10.80M` |
| `E_Reproduced_R3_CLAR` *(R3 L2-norm init + binary Walsh)* | `2.3574 ± 0.1498` | `1.0294 ± 0.0954` | `3,960 B` | `625,152 B` | `34.60M` |

---

## 2. Resource-Matched Replacement Ablations (Replacing the Exact Event Ledger)

To verify that exact historical provenance is genuinely necessary rather than an artifact of un-retrained ablation, we replaced the exact ledger with three fully retrained bounded-state memories (`n = 20` confirm):

| Memory Mechanism | Unit-Norm Delayed Credit MAE (Mean) |
|---|---:|
| **`C_AnalyticalNeural_MinimalHybrid` (Exact Ledger)** | **`0.1015`** |
| Retrained Delta-Rule Associative Memory (`D x D`) | `2.2798` |
| Retrained Random Recurrent Reservoir (`32` units) | `2.3574` |
| Retrained Tuned GRU (`24` units, CosineLR, 150 steps) | `2.3579` |

---

## 3. Minimal Sufficient Core Architecture (What Survives vs. What Is Pruned)

1. **Pruned (Unnecessary or Dominated):** Fixed recurrent reservoirs (`Family D`, `2.357` delayed MAE, `0.871` nonlinear MSE) and Round 3's L2-norm-max initialization (`Family E`, `2.357` delayed MAE) fail unit-norm delayed credit and are **pruned from the minimal core**.
2. **Classical-Only Parity on Task 1 (`[LIM-07]`):** On delayed credit alone, **Classical-Only `Family A` (`0.0985`) edges Hybrid `Family C` (`0.1015`) at `12.6×` fewer FLOPs (`3.19M` vs `40.0M`)**! Neural machinery is NOT needed for delayed credit or linear discovery.
3. **Where Neural Residuals Earn Their Cost:** On smooth nonlinear Task 2 ($\sin(1.8 z_0 z_2)$), `Family C`'s tiny 16-unit residual achieves **`0.1325` MSE** — matching end-to-end `Family B` (`0.1295`) at **`236×` fewer FLOPs** (`40.0M` vs `9.45B`) and **`10.4×` smaller inference memory** (`5.0 KB` vs `52.0 KB`), while cutting `Family A`'s error nearly in half (`0.2537 -> 0.1325`).

![R4-06 Minimality Pareto and R4-04 Interactions](diagrams/fig_r4_03_minimality_pareto_and_interactions.png)
