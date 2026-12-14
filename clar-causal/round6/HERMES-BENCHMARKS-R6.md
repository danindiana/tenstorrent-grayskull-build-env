# CLAR-R6-09: Expanded 100-Task Operational Benchmark Across 5 Task Families

**Source artifact:** [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`R6-08_09_operational_benchmark`, $N=100$ independently generated untouched confirmation tasks — 20 per family, `100/100` unique subtypes and prompts, frozen recipient `qwen3:4b-q4_K_M`, executable verification via [`evaluators/immutable_verifier_r6.py`](evaluators/immutable_verifier_r6.py)).

---

## 1. Benchmark Composition (5 Independent Task Families, 100 Unique Subtypes)

Unlike Round 5's 18-task live suite, Round 6 evaluates `100` distinct confirmation tasks (`dev=25`, `val=25`, `confirm=100`, strictly disjoint seed partitions enforced by [`protocols/seed_guard_r6.py`](protocols/seed_guard_r6.py)):

| Task Family | Confirmation Tasks | Unmodified `qwen3:4b` Baseline | Representative Failure Modes |
|---|---:|---:|---|
| **A. Software Engineering** | `20` | `9/20 (45.0%)` | Wrong-axis ops, broadcasting bugs, parameter sharing, missing causal masks, numerical precision errors |
| **B. Mathematical Reasoning** | `20` | `13/20 (65.0%)` | Sign/boundary derivations, counterexamples, approximation error, omitted assumptions |
| **C. Scientific Research** | `20` | `16/20 (80.0%)` | Evidence vs speculation, contradictory studies, falsified protocols, confounding |
| **D. Systems Troubleshooting** | `20` | `16/20 (80.0%)` | Reproducible Linux/config/resource failures, diagnostic regime shifts (`v1` $\to$ `v2`) |
| **E. Sequential Research Workflows** | `20` | `11/20 (55.0%)` | Multi-step reuse, obsolete `v1` procedure avoidance, mechanism switches |
| **Total** | **`100`** | **`65/100 (65.0%)`** | `100/100` unique subtypes & prompts; zero solution templates exposed to CLAR |

---

## 2. Full Comparator Leaderboard (`R6-08/09`, $N=100$)

| Comparator | Pass (`/100`) | $\Delta p$ | 95% CI (Task) | 95% CI (Cluster) | Help / Harm | McNemar $p$ | Advised | Abstain | Total Tok ($\Delta$ Tok) | Verdict |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|
| **`failure_triggered`** *(simple rule)* | **`82/100 (82.0%)`** | **`+0.170`** | **`[+0.100, +0.250]`** | **`[+0.150, +0.190]`** | **`+17 / -0`** | **`<0.0001`** | `35` | `65.0%` | `26,142 (+9,638)` | **`SUPERIOR_SIGNIFICANT`** |
| **`clar_selective_post_fail`** | **`81/100 (81.0%)`** | **`+0.160`** | **`[+0.090, +0.230]`** | **`[+0.130, +0.190]`** | **`+16 / -0`** | **`<0.0001`** | `33` | `67.0%` | `25,558 (+9,054)` | **`SUPERIOR_SIGNIFICANT`** |
| `handwritten_advisor` | `73/100 (73.0%)` | `+0.080` | `[+0.010, +0.150]` | `[+0.030, +0.120]` | `+10 / -2` | `0.0386` | `100` | `0.0%` | `25,789 (+9,285)` | `SUPERIOR_SIGNIFICANT` |
| *`oracle_gate_deployable_bound` (pre-task)* | `69/100 (69.0%)` | `+0.040` | `[+0.010, +0.080]` | `[+0.010, +0.070]` | `+4 / -0` | `0.1250` | `4` | `96.0%` | `16,796 (+292)` | `INCONCLUSIVE_NONINFERIOR_DIRECTIONAL` |
| `cate_gate` (pre-task) | `67/100 (67.0%)` | `+0.020` | `[-0.020, +0.060]` | `[+0.000, +0.060]` | `+3 / -1` | `0.6250` | `18` | `82.0%` | `17,698 (+1,194)` | `INCONCLUSIVE_NONINFERIOR_DIRECTIONAL` |
| `unmodified_recipient` | `65/100 (65.0%)` | `+0.000` | `[+0.000, +0.000]` | `[+0.000, +0.000]` | `+0 / -0` | `1.0000` | `0` | `100.0%` | `16,504 (+0)` | `EQUIVALENT_WITHIN_MARGIN` |
| `semantic_rag` | `65/100 (65.0%)` | `+0.000` | `[-0.080, +0.070]` | `[-0.080, +0.050]` | `+7 / -7` | `1.0000` | `100` | `0.0%` | `22,729 (+6,225)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `contextual_bandit` | `65/100 (65.0%)` | `+0.000` | `[-0.030, +0.030]` | `[-0.030, +0.030]` | `+1 / -1` | `1.0000` | `3` | `97.0%` | `16,692 (+188)` | `EQUIVALENT_WITHIN_MARGIN` |
| `frozen_r5_clar` | `64/100 (64.0%)` | `-0.010` | `[-0.030, +0.000]` | `[-0.030, +0.000]` | `+0 / -1` | `1.0000` | `11` | `89.0%` | `16,844 (+340)` | `EQUIVALENT_WITHIN_MARGIN` |
| `clar_selective_pretask` | `64/100 (64.0%)` | `-0.010` | `[-0.030, +0.000]` | `[-0.030, +0.000]` | `+0 / -1` | `1.0000` | `5` | `95.0%` | `16,862 (+358)` | `EQUIVALENT_WITHIN_MARGIN` |
| `exact_ledger` | `63/100 (63.0%)` | `-0.020` | `[-0.090, +0.050]` | `[-0.090, +0.030]` | `+5 / -7` | `0.7744` | `100` | `0.0%` | `22,908 (+6,404)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |

### Per-Family Breakdown (Key Operational Comparators, `/20` Each)

| Comparator | Math | Scientific | Sequential | Software Eng | Systems | Total (`/100`) |
|---|---:|---:|---:|---:|---:|---:|
| `unmodified_recipient` | `13` | `16` | `11` | `9` | `16` | `65` |
| `semantic_rag` | `14 (+1/-0)` | `13 (+0/-3)` | `11 (+3/-3)` | `10 (+2/-1)` | `17 (+1/-0)` | `65 (+7/-7)` |
| `handwritten_advisor` | `16 (+3/-0)` | `16 (+1/-1)` | `13 (+2/-0)` | `10 (+2/-1)` | `18 (+2/-0)` | `73 (+10/-2)` |
| **`failure_triggered`** | **`17 (+4/-0)`** | **`19 (+3/-0)`** | **`15 (+4/-0)`** | **`12 (+3/-0)`** | **`19 (+3/-0)`** | **`82 (+17/-0)`** |
| **`clar_selective_post_fail`** | **`17 (+4/-0)`** | **`19 (+3/-0)`** | **`15 (+4/-0)`** | `11 (+2/-0)` | **`19 (+3/-0)`** | **`81 (+16/-0)`** |
| `clar_selective_pretask` | `13 (+0/-0)` | `16 (+0/-0)` | `11 (+0/-0)` | `8 (+0/-1)` | `16 (+0/-0)` | `64 (+0/-1)` |

---

## 3. Operational Takeaways

1. **Conventional RAG (`semantic_rag`: `65/100`, `+7/-7`) and Raw Ledger (`exact_ledger`: `63/100`, `+5/-7`) Fail Under Realistic Novelty:** They burn `+6,200` extra tokens while breaking as many tasks as they fix (notably harming `scientific_research` by `-3` and `sequential_workflows` by `-3` under `semantic_rag`).
2. **Post-Failure Verification + Structured Advice Is Uniformly Beneficial Across ALL 5 Families:** `failure_triggered` (`82/100`, `+17/-0`) and `clar_selective_post_fail` (`81/100`, `+16/-0`) improve **every single family** (`+3` to `+4` tasks each) with **zero harms across 100 tasks** and beat even `handwritten_advisor` (`73/100`, `+10/-2`) at comparable total token spend (`25.6k–26.1k` vs `25.8k`).
3. **Why Pre-Task CLAR Still Underperforms Post-Failure Rules:** Without an execution failure signal, `clar_selective_pretask` (`64/100`) cannot surpass even its `oracle_gate_deployable_bound` (`69/100`). Thus the winning operational architecture is **verify-first, advise-on-failure**.
