# CLAR-Causal Round 6 Master Empirical Results

**Confirmation Artifacts:**
- Live LLM & algorithmic suite (`N=100` untouched tasks, `2,306` live calls, `679` exact dedup hits, `13,639.0s`): [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json)
- Live Grayskull `e150`/`e75` hardware confirmation (fresh seeds `69021..69025`, idle CPU): [`results/r6_07_behavioral_fidelity_confirm.json`](results/r6_07_behavioral_fidelity_confirm.json)
- Round 5 forensic reproduction (`18/18` bit-exact): [`results/r6_00_reproduction.json`](results/r6_00_reproduction.json)
- Validation screening (`N=25` tasks, used to freeze out-of-sample `R6-05` policies): [`results/r6_suite_val.json`](results/r6_suite_val.json)
- Verification suite: `35/35` passing (`pytest -q tests/ mutation-tests/ regression-corpus/`), `100%` SHA-256 manifest integrity verified prior to confirmation, separate-context Audit Pass 2 verdict `PASS_WITH_LIMITATIONS` ([`AUDIT-R6.md`](AUDIT-R6.md)).

---

## 1. Master Hypothesis Scorecard (H-R6-01 through H-R6-10)

| ID | Hypothesis | Primary Confirmation Metric | Outcome |
|---|---|---|---|
| **H-R6-01** | Conditional advisory utility | `H_correct_novel` `86/100 (+21/-0, p<1e-4)` vs `I_misleading_v1` `53/100 (+3/-15, p=0.0075)` vs `F_placebo` `66/100 (p=1.0)` | **CONFIRMED** |
| **H-R6-02** | Selective silence / communication | Simple `failure_triggered` `82/100 (+17/-0, p<1e-4)` beats `clar_selective_post_fail` `81/100 (+16/-0)` and all pre-task learned gates (`64–67/100`); `clar_selective` reduces pre-task harm (`1` vs `6` for `always_advise`) | **PARTIALLY CONFIRMED / STOP CONDITION TRIGGERED** (retain simple failure-triggered rule) |
| **H-R6-03** | Semantic encoding & timing efficiency | `minimal_procedure` matches `full_prose` (`21/25 = 84%`) at **-48.4% overhead tokens**; sharp Pareto knee at **64 tokens** (`3.74` passes/1k tok); `POST_FIRST_FAIL` & `ADAPTIVE_LEARNED` hit **`24/25 (96%, p=0.0005)`** vs `RECIPIENT_REQUESTED` `12/25 (0 requests)` | **CONFIRMED** |
| **H-R6-04** | Historical credit vs communicative value | Dissociation proven: `corr(C_hist, V_comm) = -0.868`; `learned_advisory_utility` reduces harm vs `recency`/`semantic` (`6` vs `10–11`), **but all 7 ungated retrievers lose to silence (`57–63/100` vs `65/100`)** | **DISSOCIATION CONFIRMED; UNGATED RETRIEVAL CONTRADICTED** |
| **H-R6-05** | Recipient-dependent communication | `evidence_only` helps `qwen3:4b` (`+33.3 pp`), neutral on `0.6b`, harms `8b` (`-13.3 pp`); `post_fail_minimal` is zero-harm across all Qwen3 scales (`66.7%`, `80.0%`, `93.3%`); `val`-selected `silent_default` saves `deepseek-r1:7b` (`0/15`, `<think>` budget truncated) from negative transfer (`-0.010`) | **EXPLORATORY / DIRECTIONAL** (underpowered at $N=15$/model) |
| **H-R6-06** | Compute-matched bounded meta-learning | Strictly matched `54,400 == 54,400` ops (`20` seeds): `bounded_advisory_meta` (`0.5039`, lowest harm `0.0050`) beats online bandits (`+0.020..+0.062`) **but loses to `strong_tuned_frozen` (`0.5052`, diff `-0.0013`)** | **CONTRADICTED** |
| **H-R6-07** | Higher-order cooperation beyond FastICA | Non-FastICA Mechanism A synergy `+0.3722 [+0.349, +0.395]` (`-0.318 → +0.054`), Mechanism B synergy `+1.4194 [+1.365, +1.481]` (`-0.180 → +1.240`), both sign flips confirmed across 20 seeds | **CONFIRMED** (synthetic-numerical) |
| **H-R6-08** | Behavioral numerical fidelity on Grayskull | `e150` $D=2048/3072$ achieves `2.15×–3.82×` vs CPU FP32 (`e75` $D=2048$: `2.32×`, `32W`, `104.1 mJ/op`) with external regret `0.0120–0.0141 ≤ 0.015` and `99.8–100%` top-5 recall despite `13.3–17.5%` argmax flips; Class A `0/131` disagreements; Class B mixed rerank (`0.21×–0.42×`) and $D \le 1024$ stay on CPU | **CONFIRMED** (Class C $D \ge 2048$; negative for $D \le 1024$ & Class B) |
| **H-R6-09** | Operational Hermes augmentation | Detachable `HERMES_COMPATIBLE_LIVE_LLM_HARNESS` reaches `82/100` (`failure_triggered`) and `81/100` (`clar_selective_post_fail`, `+16/-0`, $p<10^{-4}$) vs `65/100` baseline & `semantic_rag` (`+7/-7`). **External Hermes CLI not installed on host.** | **CONFIRMED ON COMPATIBLE HARNESS; EXTERNAL HERMES CLI UNRESOLVED** |
| **H-R6-10** | Persistent advisory learning on novel tasks | Over `100` chronological unique tasks (`8` matched controls): frozen `A`/`B` (`68/100, +4/-1`) beat adaptive `C`/`D`/`E` (`64/100, +0/-1`, `95%` abstention); growing history (`A==B`) and fresh transfer (`F==A_fresh==65/100`) add `0` lift | **CONTRADICTED** |

---

## 2. Empirical Confirmation Figures (`diagrams/fig_r6_01..06.png`)

All six empirical figures were generated directly from `r6_suite_confirm.json` and `r6_07_behavioral_fidelity_confirm.json` via [`diagrams/generate_r6_diagrams.py`](diagrams/generate_r6_diagrams.py):
- [`diagrams/fig_r6_01_paired_help_harm_matrix.png`](diagrams/fig_r6_01_paired_help_harm_matrix.png) — `R6-01` paired help-vs-harm matrix across all 10 conditions (`N=100`).
- [`diagrams/fig_r6_02_selective_silence_pareto.png`](diagrams/fig_r6_02_selective_silence_pareto.png) — `R6-02` & `R6-08/09` selective silence vs completion & token expenditure (`N=100`).
- [`diagrams/fig_r6_03_encoding_budgets_and_timing.png`](diagrams/fig_r6_03_encoding_budgets_and_timing.png) — `R6-03` 10 semantic formats, `0..256` token-budget Pareto knee, and 8 timing points (`N=25`).
- [`diagrams/fig_r6_04_recipient_transfer_and_retrieval.png`](diagrams/fig_r6_04_recipient_transfer_and_retrieval.png) — `R6-04` 7 matched retrievers + `R6-05` 4-model cross-recipient transfer matrix.
- [`diagrams/fig_r6_05_cooperation_meta_persistent.png`](diagrams/fig_r6_05_cooperation_meta_persistent.png) — `R6-06` non-FastICA cooperation & compute-matched meta-learning + `R6-10` 8 persistent controls.
- [`diagrams/fig_r6_06_behavioral_numerical_fidelity.png`](diagrams/fig_r6_06_behavioral_numerical_fidelity.png) — `R6-07` live Grayskull `e150`/`e75` speedup, argmax flip rate, external decision regret, and power/energy vs CPU FP32/FP64.
