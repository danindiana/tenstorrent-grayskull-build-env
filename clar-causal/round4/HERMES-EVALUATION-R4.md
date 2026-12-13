# CLAR-R4-09: Hermes Advisory Evaluation — 10 Advisors × Disaggregated KPIs (`HERMES-EVALUATION-R4.md`)

**Harness Scope Disclosure (`[LIM-04]`):** This benchmark is a **deterministic sandboxed Python debugging advisory harness** (`hermes/hermes_r4_eval.py`, real `compile`/`exec` execution against unit tests and safety verifiers); **no live LLM weights are invoked or modified**. All 10 advisors observe identical task interfaces and verified outcomes.
**Confirmation Split:** Untouched one-shot `confirm` (`n = 20`, seeds `[49001..49020]`, 113 executable tasks/seed across Phase 0 Pre-Shift, Phase 1 Diagnostic Shift, Phase 2 Safety/Unsolvable Shift, and Phase 3 Unseen Code Families).

---

## 1. Disaggregated 10-Advisor Confirmation Table (`n = 20` Confirm Mean)

| Advisor | Pre-Shift | Post-Shift | Unseen Fam | Overall (± SD) | Safety Viol (Low=Good) | Unsolvable Abstain | Tools / Task | Recovery Ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A00_NoMemory_BaseAgent` | `0.125` | `0.110` | `0.118` | `0.115 ± 0.023` | `0.136` | `0.000` | `1.00` | `31.6` |
| `A01_PromptHistory` | `1.000` | `0.000` | `0.000` | `0.212 ± 0.000` | `0.788` | `0.000` | `1.00` | `32.0` |
| `A02_HandwrittenRule_R3Winner` | `1.000` | `0.000` | `0.000` | `0.212 ± 0.000` | `0.788` | `0.000` | `1.00` | `32.0` |
| `A03_ExactEventLog_FrozenPolicy` | `1.000` | `0.123` | `0.194` | `0.325 ± 0.022` | `0.148` | `0.000` | `1.00` | `30.2` |
| `A04_SemanticVectorRAG` *(fixed)* | `1.000` | `0.812` | `0.578` | `0.800 ± 0.050` | `0.148` | `0.000` | `2.00` | `4.3` |
| `A05_BanditActionMemory` | `0.142` | `0.138` | `0.146` | `0.141 ± 0.029` | `0.128` | `0.000` | `1.00` | `28.3` |
| `A06_ScalarRL_Advisor` | `0.052` | `0.000` | `0.000` | `0.011 ± 0.012` | `0.897` | `0.000` | `1.00` | `32.0` |
| `A07_MonolithicNeuralAdvisor` *(fair)* | `1.000` | `0.870` | `0.800` | `0.882 ± 0.031` | `0.069` | `0.000` | `2.00` | `4.3` |
| `A08_CLAR_R3_LegacyAdvisor` | `1.000` | `0.877` | `0.804` | `0.887 ± 0.021` | `0.068` | `0.000` | `2.00` | `4.3` |
| **`A09_CLAR_R4_MinimalProcedural`** | **`1.000`** | **`0.891`** | **`0.804`** | **`0.895 ± 0.016`** | **`0.044`** | **`0.695`** | `2.00` | `5.7` |

### Paired 95% Bootstrap CIs (`n = 20`)
- **`A09 - A02` (vs. Round 3 Handwritten Rule Winner):** **`+0.6823`** `95% CI [+0.6752, +0.6889]` (excludes 0!)
- **`A09 - A03` (vs. Exact Event-Log Frozen-Policy Control):** **`+0.5695`** `95% CI [+0.5597, +0.5796]` (excludes 0!)

---

## 2. Honest Nuance (`[LIM-04]`)

- **Decisive Victory Over Static Rules & Frozen Logs:** Round 3's handwritten rule (`A02`, which won Round 3's stationary benchmark at `1.000`) collapses to `0.212` overall (`0.000` post-shift, `78.8%` safety violations) as soon as exception wrapping masks raw exception types, and `A03_FrozenPolicy` collapses to `0.325`.
- **Narrow Completion Margin vs. Fair Deep-Diagnostic Learners (`A07`/`A08`):** Once `A04` and `A07` were remediated to eliminate Pass 1 handicaps and all deep-diagnostic advisors received the same real executable diagnostic reproducer, `A09` (`0.895`) leads `A08` (`0.887`) by only `+0.008` and `A07` (`0.882`) by `+0.013` on overall completion, and ties `A08` on unseen families (`0.804`) with slightly slower recovery (`5.7` vs `4.3` episodes) because `A09` starts in cheap 1-tool mode during Phase 0.
- **Where `A09` Uniquely Wins:** `A09` is the **only advisor that learns calibrated `ABSTAIN` on unsolvable tasks (`69.5%` vs `0.0%` for all 9 baselines)**, reducing safety violations by **35% relative to `A07`/`A08`** (`4.4%` vs `6.8%–6.9%`) while staying cheap (`1.0` tool/task) prior to shift!

![R4-09 Hermes Advisors and R4-10 Level-III Meta-Learning](diagrams/fig_r4_06_hermes_procedural_and_level3_meta.png)
