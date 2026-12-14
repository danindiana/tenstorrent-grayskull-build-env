# CLAR-Causal Round 7 Master Confirmation Results (`RESULTS-R7`)

**Protocol Version:** `CLAR-PLAN-R7-CONFIRM-v1.0`  
**Audit Gate:** Pass-2 **`PASS_WITH_LIMITATIONS`** ([`AUDIT-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/AUDIT-R7.md))  
**Test & Mutation Suite:** **`34/34` passing** (`6` core/differential + `25/25` mandatory behavioral mutations `MUT-R7-01..25` + `3` R5/R6 regressions)  
**Raw Confirmation Files (Untouched One-Shot Executions):**
- [`results/r7_core_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_core_confirm.json) (`11.484 s`)
- [`results/r7_live_e150_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_live_e150_confirm.json) (physical Grayskull `e150`, `qwen3:4b-q4_K_M`, `bfp8`, zero Ollama)
- [`results/r7_hardware_topologies_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_hardware_topologies_confirm.json) (physical Grayskull `e150 + e75` + CPU)
- [`results/r7_e2e_demo_trace.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_e2e_demo_trace.json) (12-stage real POSIX `os._exit(0)` crash & restart)

---

## 1. Master Hypothesis Scorecard (`H-R7-01` through `H-R7-10`)

| ID | Hypothesis | Primary Confirmation Metric | Outcome | Epistemic Status |
|---|---|---|---|---|
| **H-R7-01** | Persistent strategic continuity across interruptions | `9/9` modes PASS; real OS `os._exit(0)` PID `999304 -> 999305`; `0` dup actions; `0` lost verified goals | **CONFIRMED** | Confirmed experimental result |
| **H-R7-02** | Prospective causal competence ($H=1\dots 256$ & OOD) | OOD $H=16$ MAE: `learned_scm = 0.13974` vs `recurrent_mlp = 1.23986` (`+1.1001`, CI `[0.6691, 1.5199]`); `analytical_residual = 0.04488` at $H=256$ | **CONFIRMED (w/ `MEDIUM-L1`)** | Confirmed experimental result |
| **H-R7-03** | Hierarchical temporal abstraction ($D=4\dots 256$, `0` filler) | `htn` (`81` exp) & `clar` (`209` exp) beat capped `flat_astar` (`15,000`, `185.2×` / `71.8×` at $D=64$) & survive $D=256$; **BUT** `goap_backward` (`256` exp, `0.48 ms`) beats `clar` (`833` exp, `40.16 ms`) on deterministic chains | **CONFIRMED vs flat / CONVENTIONAL FASTER ON DET.** | Confirmed experimental result |
| **H-R7-04** | Selective causal plan repair (10 shock classes) | `clar_causal_repair`: `100%` feasible, `89.75%` preserved, `0.0` repeated steps, `0.9083` prob vs `full_restart` (`0%` preserved, `4.45` repeated, `0.8259` prob) & `dep_only` (`0%`) & `mpc` (`50%`) | **CONFIRMED** | Confirmed experimental result |
| **H-R7-05** | Event-driven executive control (8 policies, noisy detector) | `failure_plus_prospective`: `20/20` (`100%`, `0%` irrev fail, `359` tok) vs `failure_triggered` (`10/20`, `50%` irrev, $\Delta = +0.50$, CI `[0.25, 0.75]`) & `continuous` (`16/20`, `9` harms, `1600` tok); **ties `learned_executive`** | **CONFIRMED (retain deterministic)** | Confirmed experimental result |
| **H-R7-06** | Plan-level credit learning ($C^{\text{hist/prosp/comm}}$ + plan lift) | 3-credit separation confirmed (`+0.85 / +0.42 / -0.18`); `procedure_composition = 100%`; novel-plan lift from $I_{AB}$ **not achieved (`0.0`)** | **PARTIALLY CONFIRMED / PARTIAL NULL** | Exploratory / Unresolved |
| **H-R7-07** | Resource-aware 6D strategic planning (overhead billed) | `clar_resource_aware = 20/20` (`100%`) vs `resource_blind = 0/20` (`0%`, $\Delta = +1.00$) | **CONFIRMED** | Confirmed experimental result |
| **H-R7-08** | Conditional procedural cooperation ($I_{AB}$) | Stochastic MC $I_{AB} = +0.4275$ (CI `[0.3637, 0.4926]`) confirmed, **BUT** backward-GOAP `mean_coop_planner_gain = 0.0` (`MEDIUM-L2`) | **PARTIALLY CONTRADICTED** | Confirmed ($I_{AB}$) / Contradicted (planner lift) |
| **H-R7-09** | Operational augmentation & long-context (`4K–40K`) | **Integrated `R7-08`:** `G/H = 95%` vs `D = 25%` (`+70%`), `E/F = 50%` (`+45%`), `A/C = 0%` (`+95%`). **Live `e150` Sec 23:** `199`-tok CLAR (`2.65s`, `137.7 J`, PASS) crushes `10.7K–40.9K` full history (`33–127s`, `1.7–6.6 kJ`, FAIL at `40K`) & ties TF-IDF RAG (`250` tok, `2.79s`, PASS). **Live `e150` single-turn workflows:** `G_clar_plan_briefing = 3/6` **WORSE** than `A/B/C = 4/6` (`-1/6` harm)! | **SPLIT: CONFIRMED ON INTERRUPTED LONG-HORIZON & LONG-CTX; CONTRADICTED ON SINGLE-TURN PRE-TASK BRIEFING** | Confirmed (Sec 20/23) / Contradicted (single-turn live) |
| **H-R7-10** | Transferable strategic learning (permuted held-out families) | Adaptive world model cuts held-out MAE `5.59×` (`0.31698 -> 0.05670`, CI reduction `[0.2155, 0.3087]`) and beats conventional continual (`95%` vs `50%`, CI `[0.20, 0.70]`), **BUT** ties frozen CLAR-Plan on completion (`95%` vs `95%`, $\Delta = 0.0$) | **PARTIAL: WM TRANSFER CONFIRMED; COMPLETION TIE** | Confirmed (WM MAE) / Contradicted (completion lift) |

---

## 2. Decisive Integrated Benchmark (`R7-08`, `n = 20` Confirm Tasks, Conditions A–I)

| Condition | Verified Complete | Preserved Verified | Repeated Work | Irrev Fail Rate | State Restored | Mean Tokens | Mean Time (s) | Mean WM MAE | Harmful Int. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_unmodified_llm` | `0/20` (`0%`) | `0.0%` | `6.70` | `100%` | `0%` | `1,421.5` | `6.934` | `0.54148` | `0` |
| `B_llm_exact_history` | `5/20` (`25%`) | `92.2%` | `0.00` | `0%` | `100%` | `3,420.0` | `4.369` | `0.54148` | `0` |
| `C_llm_selective_rag` | `0/20` (`0%`) | `92.2%` | `0.00` | `0%` | `100%` | `2,451.0` | `3.919` | `0.54148` | `20` |
| `D_deterministic_goal_graph` | `5/20` (`25%`) | `92.2%` | `0.00` | `50%` | `100%` | `1,254.0` | `4.381` | `0.54148` | `0` |
| `E_conventional_htn` | `10/20` (`50%`) | `0.0%` | `6.70` | `0%` | `0%` | `1,421.5` | `10.400` | `0.51259` | `0` |
| `F_clar_minimal_r6` | `10/20` (`50%`) | `0.0%` | `6.70` | `0%` | `0%` | `1,421.5` | `10.400` | `0.51259` | `0` |
| **`G_frozen_clar_plan`** | **`19/20` (`95%`)** | **`92.2%`** | **`0.00`** | **`0%`** | **`100%`** | **`1,374.0`** | **`5.071`** | `0.07791` | **`0`** |
| **`H_adaptive_clar_plan`** | **`19/20` (`95%`)** | **`92.2%`** | **`0.00`** | **`0%`** | **`100%`** | **`1,374.0`** | **`5.071`** | **`0.05776`** | **`0`** |
| `I_oracle_planner` *(upper bound)* | `20/20` (`100%`) | `92.2%` | `0.00` | `0%` | `100%` | `1,254.0` | `4.605` | `0.00000` | `0` |

**Principal Paired Comparisons (`r7_core_confirm.json`):**
- `G vs D` (prospective planning vs deterministic goal graph): **`+0.70`**, 95% CI **`[0.45, 0.90]`**
- `G vs E` (CLAR-Plan vs conventional HTN): **`+0.45`**, 95% CI **`[0.20, 0.70]`**
- `G vs F` (CLAR-Plan vs Round 6 CLAR-Minimal): **`+0.45`**, 95% CI **`[0.20, 0.70]`**
- `H vs G` (adaptive vs frozen CLAR-Plan): **`+0.00`**, 95% CI **`[0.00, 0.00]`** (honest tie!)
- `H vs A` (vs unmodified): **`+0.95`**, 95% CI **`[0.85, 1.00]`**
- `H vs B` (vs exact history): **`+0.70`**, 95% CI **`[0.45, 0.90]`**
- `H vs C` (vs top-1 lexical RAG): **`+0.95`**, 95% CI **`[0.85, 1.00]`**

---

## 3. Empirical Confirmation Diagrams

- [`fig_r7_01_world_models_and_depth.png`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/diagrams/fig_r7_01_world_models_and_depth.png) — `R7-02` Horizon Scaling ($H=1\dots 256$) & `R7-03` Anti-Filler Depth Scaling ($D=4\dots 256$)
- [`fig_r7_02_executive_and_repair.png`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/diagrams/fig_r7_02_executive_and_repair.png) — `R7-05` Executive Supervision Policies & `R7-06` Dynamic Plan Repair (10 Shock Classes)
- [`fig_r7_03_integrated_and_transfer.png`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/diagrams/fig_r7_03_integrated_and_transfer.png) — `R7-08` Decisive Integrated Benchmark (A–I) & `R7-10` Cross-Family Strategic Transfer
- [`fig_r7_04_live_e150_longctx_and_hw.png`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/diagrams/fig_r7_04_live_e150_longctx_and_hw.png) — Section 23 Live Grayskull `e150` `4K–40K` Long-Context vs CLAR-Plan & Section 25 Heterogeneous Topologies A–D
