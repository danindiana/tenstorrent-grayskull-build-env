# CLAR-Causal Empirical Results (Stage F Frozen Confirmation & Stage G/H)

**Protocol:** `CLAR-CAUSAL-PROTO-v2.0-FROZEN` (`protocols/protocol_v2.json`, SHA-256 `3dc83429c4e3d0e30a046f7b1b31def5e890f2f9ef5005dc6aff04d8bb0501d2`)  
**Confirmation Seeds:** Reserved, untouched 5-seed family `[9001, 9002, 9003, 9004, 9005]` (zero overlap with `dev [1001..1003]` and `val [2001..2003]`).  
**Anti-Aggregation Rule:** All metrics are reported independently per environment—never collapsed into a single overall score. Earlier exploratory runs (`stage_c_baselines_dev.json`, `stage_d_clar_dev.json`, `stage_g_grayskull_cc11_uncached.json`) are preserved untouched in `results/`.

---

## 1. Pre-Registered Hypothesis Verdicts (H1–H12)

| ID | Target | Frozen Threshold (`protocol_v2.json`) | Measured Confirmation Value (`[9001..9005]`) | Verdict |
|---|---|---|---|---|
| **H1** | CC-01 | Main MAE `< 0.15`, Off-diag `< 0.10` | Main MAE = **`0.0267`**, Off-diag = **`0.0038`** (`5/5` seeds pass) | **CONFIRMED** *(note: tabular `B12`/`B14`/`B10` also achieve `0.014–0.027`)* |
| **H2** | CC-02 | `d=64, 50s` MAE `< 0.15`, idle drift `< 1e-7` | `d=32` MAE = **`0.717`**, `d=64` MAE = **`0.708`** (idle drift **`0.0`**, BF16 lazy err **`0.0032`**) | **PARTIALLY FALSIFIED** *(beats decaying/GRU/RUDDER `1.88–2.00` by >60%, but fails `< 0.15` threshold due to seed-unstable soft-gate BPTT & loses to $O(T\cdot D)$ EventLog `0.178`)* |
| **H3** | CC-03 | Obs-equiv abstain `= 1.0`, `epi_std >= 0.30`, post-int MAE `< 0.20`, C-EIG conseq frac `>= 0.80` | Abstain = **`1.0`**, `epi_std = 0.425`, post-int MAE = **`0.188`** (`5/5` sign), C-EIG = **`1.00`** | **CONFIRMED** *(stochastic note: at `N=25` budget, Random `0.951` edged EIG `0.851` on posterior mean despite EIG's 100% consequential targeting)* |
| **H4** | CC-04 | Discrete interaction MAE `< 0.12`, class acc `= 1.0` | AND/OR/XOR/Inhib `iab_mae = 0.0109` (`class_acc = 1.0`); unprivileged 2D RBF threshold `iab_mae = 0.182` (`class_acc = 1.0`) | **CONFIRMED (Discrete)** / **NUANCED (Smooth RBF on sharp step)** *(matched by `B14_IntCGM_Factorial` & `B08_FixedRes` on static 2×2)* |
| **H5** | CC-05 | Identifiable TE/CDE/NIE MAE `< 0.15`; confounded no-`do(Z)` abstain `= 1.0` | Linear/Inter `TE=0.006–0.011, CDE=0.039, NIE=0.014`; Conf no-`do(Z)`: `TE=0.086`, **abstain `1.0`**; with `do(Z)`: `TE=0.076, CDE=0.110, NIE=0.128` | **CONFIRMED** |
| **H6** | CC-06 | Spurious `|C_S| < 0.10`, excess OOD MSE `< 0.10` (above `0.260` floor) | `|C_S| = 0.0018`, OOD MSE = **`0.2613`** (`excess = 0.0091`) vs RUDDER `4.601` | **CONFIRMED** *(matched by `B14_IntCGM` `0.2623`)* |
| **H7** | CC-07 | Frozen interference `< 0.05` on rotated context; reaches non-convex Pareto `A2` | Interference = **`0.0000`** (vs Monolithic `0.066`, Scalarized collapses `m2_err=2.057`); selects exact non-convex `A2` | **CONFIRMED** *(note: Monolithic had slightly lower `m2_err`: `0.091` vs `0.111`)* |
| **H8** | CC-08 | Best deployable geometry cuts `delta_abs` & `delta_leak` by `>= 40%` vs Fixed/MLP at matched params | `G2..G6` cut `delta_abs` by **92%** (`1.789 → 0.131`) & `delta_leak` by **95–99%** (`1.113 → 0.0068`) at matched `256–370` params | **STRONGLY CONFIRMED** |
| **H9** | CC-09 | Het−Cent gap `< 0.10`, leakage `R^2 < 0.05` | Het `0.0337` vs Cent `0.0739` (gap **`-0.040`**), leakage **`0.0003`** (Ridge+MLP), stitched MAE **`0.0664`**, Callosum interchange leak **`0.0000`** | **STRONGLY CONFIRMED** |
| **H10** | CC-10 | Local behavioral MAE `< 0.20` (zero BPTT), beats scalar 3-factor by `> 50%` | `CLAR_LocalExact` = **`0.0301`** (vs Scalar 3F **`0.960`**, Global BPTT `0.0216`), despite `grad_cosine = 0.100` | **STRONGLY CONFIRMED** *(sketches `r=4/r=1` degrade to `0.293/0.371` off-ceiling!)* |
| **H11** | CC-11 | Skeptical hardware model + BF16 PCC `>= 0.99` | CPU wins `D<=256`; single `e150` wins `D>=512` (up to **`7.96×`**); `PCC = 0.9957–0.9971`; sync dual `e150+e75` **1.13–1.41× slower** | **CONFIRMED (Skeptical Model) / FALSIFIED (Naive Dual-Card Split)** |
| **H12** | CC-12 | Constrained accuracy & lower safety violations than FrozenBase & ScalarBandit (`5/5` seeds, zero LLM weight edits) | Pre acc `0.818` vs `0.781`/`0.723`; post safe acc `0.688` vs `0.348`/`0.662`; post safety violations **`4.8%`** vs **`53.8%`**/`11.8%` | **CONFIRMED** |

---

## 2. Detailed Disaggregated Tables (`confirm` Seeds `[9001..9005]`)

### CC-01 (Independent Mechanisms, Rotated Context, Correlated Observational Actions $\rho=0.75$)
| Model | Main Credit MAE | Off-Diagonal Leakage | Notes |
|---|---:|---:|---|
| `B01_Random` | `1.4541` | `0.8793` | Chance baseline |
| `B02_Uniform` | `2.0141` | `0.0248` | Fails magnitude |
| `B05_ConvElig_Scalar3F` | `0.5815` | `1.4185` | Scalar collapse destroys channel independence |
| `B13_ObsCGM_Marginal` | `0.0695` | `1.1978` | Correlated actions cause severe cross-channel bleed |
| `B08_FixedRes` | `0.1308` | `0.0253` | Moderate error |
| `B14_IntCGM` | `0.0265` | `0.0195` | Strong causal baseline |
| `B12_EventLog_Pooled` | `0.0172` | `0.0118` | Strong non-neuromorphic baseline |
| `B10_NeuralMLP_BP` | **`0.0141`** | `0.0121` | Strong global-BP baseline |
| **`CLAR` (Bayesian Shrinkage)** | `0.0267` | **`0.0038`** | Lowest cross-mechanism leakage (`5×` below `B14`) |

### CC-02 (Delayed Credit: $N_{\mathrm{dist}} \in \{32, 64\}$, Physical $T_{\mathrm{phys}} \in \{20, 50\}\text{ s}$)
| Model | State Scaling | `d=32, 20s` Step-0 MAE | Distractor Leakage | Notes |
|---|---|---:|---:|---|
| `B02_Uniform` | $O(1)$ | `2.0004` | `0.0304` | Fails localization |
| `B03_Recency` | $O(T)$ | `2.0000` | `0.7898` | Wrong temporal direction |
| `B04_TDLambda_085` | $O(D)$ | `2.0000` | `0.1842` | Decays to zero before outcome |
| `B05_ConvElig_SingleTau` | $O(D)$ | `1.9989` | `0.1615` | Decays to zero |
| `B08_FixedRes` | $O(H)$ | `2.0000` | `0.3032` | Fading memory washed out |
| `B09_LinRes_MultiTau` | $O(L)$ | `1.9061` | `0.2485` | Distractors swamp ungated sum |
| `B11_AssocMem_Ungated` | $O(D)$ | `2.0000` | `0.1807` | Distractor overwrite |
| `B10_GRU_BPTT` | $O(H)$ | `1.8943` | `0.1788` | Fails optimization under 32 distractors |
| `B06_RUDDER` | $O(H)$ | `1.8761` | `0.6130` | Fails under distractors |
| **`B12_EventLog_FullHistory`** | **$O(T\cdot D)$** | **`0.1778`** | **`0.0753`** | **Best overall accuracy (unbounded history cost)** |
| `CLAR` (`S=8` fixed slots) | $O(S\cdot D)$ | `0.7172` (`d=64: 0.7077`) | `0.1901` | Beats all fixed-state baselines (`>60%`), **fails H2 `< 0.15`** due to seed-unstable gate BPTT |
| `CLAR` (`S=24, d=48`, Masked vs Unmasked) | $O(S\cdot D)$ | **`0.3179`** vs `0.4255` | — | Occupancy mask improves large-slot stability (`-0.108` MAE); idle drift = **`0.0`** |

### CC-03 (Confounding Simpson Sign Reversal & Obs-Equiv Pair) & CC-06 (Spurious OOD Reversal)
| Benchmark & Model | Credit Estimate / `|C_S|` | MAE / OOD MSE | Sign Acc / Abstain |
|---|---:|---:|---:|
| **CC-03** `B13_ObsCGM` (true `-1.00`) | `+1.136` | MAE `2.136` | Sign **`0.0`** |
| **CC-03** `B06_RUDDER_Pooled` | `+0.737` | MAE `1.737` | Sign **`0.0`** |
| **CC-03** `B14_IntCGM` | `-0.944` | MAE `0.309` | Sign `1.0` |
| **CC-03** **`CLAR`** | **`-0.969`** | MAE **`0.188`** | Sign **`1.0`**, Confound Det `1.0` |
| **CC-03 Obs-Equiv** `CLAR` (Obs-only / +40 `do`) | `epi_std = 0.425` / `P(M2) = 1.000` | — | Abstain **`1.0`** / **`0.0`** |
| **CC-06** `B06_RUDDER` (true `C_A=2, C_S=0`) | `|C_S| = 1.015` | OOD MSE **`4.601`** | Catastrophic OOD failure |
| **CC-06** `B10_NeuralMLP_Pooled` | `|C_S| = 0.087` | OOD MSE `0.250` | Residual spurious leak |
| **CC-06** `B14_IntCGM` | `|C_S| = 0.000` | OOD MSE `0.262` | Matches Bayes floor `0.260` |
| **CC-06** **`CLAR`** | **`|C_S| = 0.0018`** | OOD MSE **`0.2613`** (`+0.009` excess) | Rejects spurious cue cleanly |

### CC-08 (Parameter-Matched Causal Geometry & True Reservoir-Space Interchange)
| Geometry Family | Params | Privileged? | Obs Pred MSE | Abstraction Discrepancy $\delta_{\mathrm{abs}}$ | Off-Target Leakage $\delta_{\mathrm{leak}}$ |
|---|---:|:---:|---:|---:|---:|
| `G1_Fixed` | 306 | No | `0.0074` | `1.6289` | `0.3750` |
| `G8_UnconstrainedMLP` | 306 | No | **`0.0074`** | **`1.7894`** | **`1.1126`** |
| `G2_StaticOrth` | 290 | No | `0.0109` | `0.1338` | `0.0346` |
| `G3_ContextMetric` | 370 | No | `0.0110` | `0.1357` | `0.0340` |
| `G4_SparseProj` | 256 | No | `0.0064` | **`0.1309`** | `0.0594` |
| `G5_LowRankDyn` | 338 | No | `0.0109` | `0.1320` | `0.0277` |
| `G6_Factorized` | 330 | No | `0.0109` | `0.1425` | **`0.0068`** |
| `G7_IIT_Privileged` | 290 | **Yes** | `0.0108` | `0.1227` | `0.0113` |

### CC-10 (Strict Local Multi-Step Learning: Behavioral Attribution vs. Gradient Alignment)
| Learning Rule | Global BPTT? | Behavioral Credit MAE | Off-Diag Leakage | Param-Grad Cosine (Mean) | Callosum Messages |
|---|:---:|---:|---:|---:|---:|
| `Global_BPTT` (5-step temporal) | **Yes** | **`0.0216`** | `0.0180` | `1.0000` | 0 |
| `Scalar_3Factor` (Hilbertbrane lock) | No | `0.9604` | `0.9471` | `0.0577` | 0 |
| **`CLAR_LocalExact`** | **No** | **`0.0301`** | **`0.0268`** | `0.1004` | 2 |
| `CLAR_LocalSketch_r4` | No | `0.2925` | `0.1607` | `-0.0136` | 2 |
| `CLAR_LocalSketch_r1` | No | `0.3714` | `0.1895` | `-0.0315` | 2 |

---

## 3. Diagnostic Figures

- [01_causal_vs_predictive_confirm.png](diagrams/01_causal_vs_predictive_confirm.png) — CC-03 Simpson sign reversal, CC-06 OOD reversal, CC-02 delayed credit.
- [02_geometry_and_local_learning.png](diagrams/02_geometry_and_local_learning.png) — CC-08 parameter-matched causal abstraction vs. off-target leakage; CC-10 behavioral MAE vs. gradient cosine.
- [03_grayskull_and_hermes.png](diagrams/03_grayskull_and_hermes.png) — CC-11 live physical Grayskull `e150`+`e75` scaling curve; CC-12 Hermes replayable advisory transfer.
