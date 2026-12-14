# CLAR-Causal Round 6 Counterevidence, Contradicted Hypotheses, & Limitations Registry

This document aggregates **every negative result, contradicted hypothesis, underpowered comparison, Section 26 stop condition triggered, and unresolved Audit Pass-2 limitation** from Round 6. No negative finding is suppressed or reframed.

---

## 1. Contradicted & Falsified Hypotheses (Confirmation Split)

| Hypothesis / Claim | Observed Confirmation Outcome | Verdict |
|---|---|---|
| **H-R6-02 (Pre-task learned selective communication beats simple rules)** | Pre-task `clar_selective` scored `64/100 (+0/-1, 95% abst)`, `contextual_bandit` `65/100 (+1/-1)`, `cate_gate` `67/100 (+3/-1, p=0.625)`, and even privileged pre-task `oracle_gate` only `69/100 (+4/-0, p=0.125)`. Simple **`failure_triggered` (`82/100, +17/-0, p<1e-4`)** beat learned `clar_selective_post_fail` (`81/100, +16/-0`) by 1 task and dominated all pre-task gates. | **PARTIALLY CONTRADICTED — Section 26 stop condition triggered (retain simple failure-triggered rule)** |
| **H-R6-04 (Ungated advisory-utility retrieval improves over silence)** | Under strictly matched `always_advise` gating (`N=100`), **all 7 retrievers were net-negative** vs `A_no_advice` (`65/100`): `learned_advisory_utility` `63/100 (+4/-6)`, `failure_conditioned` `63/100 (+8/-10)`, `historical_causal_credit` `60/100 (+3/-8)`, `top_k_semantic` `58/100 (+3/-10)`, `recency` `57/100 (+3/-11)`. | **CONTRADICTED for ungated retrieval** (dissociation $r=-0.868$ confirmed, but retrieval alone never beats silence) |
| **H-R6-06 (Bounded meta-learning beats conventional alternatives under matched compute)** | Strictly matched at `54,400 == 54,400` total lifecycle ops (`20` confirm seeds): `bounded_advisory_meta` (`0.5039`) lost to `strong_tuned_frozen` (`0.5052`, diff `-0.0013`, 95% CI `[-0.0121, +0.0106]`) and barely matched zero-tuning `frozen_default` (`0.5036` at `16,000` ops, `3.4×` cheaper). | **CONTRADICTED** (repeats Round 5 compute-matched negative result) |
| **H-R6-09 (Actual installed Hermes CLI augmentation)** | `actual_hermes_cli_installed = false`; no external Hermes binary exists on host. Only the detachable `HERMES_COMPATIBLE_LIVE_LLM_HARNESS` was exercised. | **BLOCKED / UNRESOLVED FOR EXTERNAL HERMES CLI** (confirmed only on Hermes-compatible live-LLM harness) |
| **H-R6-10 (Persistent advisory learning improves across genuinely novel tasks)** | Over `100` chronological unique tasks (`R6-10`): frozen `A`/`B` (`68/100, +4/-1`) outperformed all adaptive controls `C`/`D`/`E` (`64/100, +0/-1`) and `G_contextual_bandit` (`65/100, +1/-1`). Growing history added `0` gain (`A==B`, `D==E`), and history-free transfer `F` (`65/100`) equaled `A_fresh` (`65/100`). | **CONTRADICTED** (online bandit-only adaptation collapses to `95%–99%` silence) |
| **Recipient self-requested advice (`RECIPIENT_REQUESTED`, `R6-03B`)** | `qwen3:4b-q4_K_M` requested advice on **`0/25` tasks** even while failing `13/25` tasks, spending `+4,016` extra tokens for `0` rescues (`-0.0321` utility). | **CONTRADICTED** (severe metacognitive overconfidence in 4B model) |
| **Positive Value of Information ($\mathrm{VOI} \ge 0$) for bounded LLMs** | `I_misleading_v1` caused `-12.0 pp` (`+3/-15, p=0.0075`), `evidence_only` harmed `qwen3:8b` by `-13.3 pp` (`+1/-3`), and `POST_FIRST_OBS` broke `3/25` tasks (`+10/-3`). | **CONTRADICTED** (LLMs are non-Bayesian and vulnerable to semantic anchoring) |
| **Reasoning-model advice under tight token budget (`deepseek-r1:7b`, `R6-05`)** | `deepseek-r1:7b` scored **`0/15` across all 5 policies** because all `160` output tokens were consumed inside `<think>` (`2,400/2,400` reasoning tokens). Advising it wasted `+748` to `+5,471` tokens (`-0.010` transfer utility). | **NEGATIVE / OPERATIONAL BOUNDARY** |
| **Validation-to-Confirmation Reversal on `mathematical_notation` (`R6-03A`)** | On `val` ($N=10$), `mathematical_notation` led at `10/10 (100%)`. On `confirm` ($N=25$), it dropped to the **lowest** accuracy of all 10 formats (`18/25 = 72.0%` vs `21/25 = 84.0%` for `minimal_procedure`). | **EXPLORATORY OVERFIT REVERSAL** (demonstrates necessity of untouched confirmation) |

---

## 2. Underpowered & Inconclusive Comparisons (Explicitly Refusing False Equivalence)

Per `MUT-R6-19` and Section 18, statistical nonsignificance is **never** interpreted as equivalence unless the full 95% CI lies inside the preregistered equivalence margin $\pm 0.05$:
- **`R6-05` per-model contrasts ($N=15$ per model):** Individual McNemar $p$-values range from `0.0625` to `1.0000` (`qwen3:4b` `concise_procedural` `+5/-0, p=0.0625`; `qwen3:8b` `post_fail_minimal` `+3/-0, p=0.250`; `qwen3:8b` `evidence_only` `+1/-3, p=0.625`). All per-model contrasts are classified as **exploratory / underpowered**, not individually confirmed at $\alpha=0.05$.
- **Pre-task `R6-01`/`R6-02` noisy contrasts:** `C_conv_selective_retrieval` (`+3/-3, CI [-0.05, +0.05]`), `E_random_advice` (`+4/-6, CI [-0.08, +0.04]`), `always_advise` (`+4/-6, CI [-0.08, +0.04]`), `handwritten_selective` (`+3/-3`), and `semantic_rag` (`+7/-7, CI [-0.08, +0.07]`) remain `INCONCLUSIVE_UNDERPOWERED_OR_NOISY`.
- **`R6-10` frozen `A`/`B` (`68/100`, `+4/-1`, $p=0.375$, CI `[-0.01, +0.07]`):** Directionally positive over baseline (`65/100`) but statistically inconclusive.

---

## 3. Unresolved Pass-2 Adversarial Audit Limitations (Disclosed Verbatim from `AUDIT-R6.md`)

The separate-context adversarial auditor issued **`PASS_WITH_LIMITATIONS`** on Pass 2 with 8 disclosed limitations, all preserved here without softening:

1. **Same-Model-Family Auditor Limitation:** The independent adversarial auditor ran in a separate read-only context (`819145e8`) but used the same underlying LLM family as the principal investigator (disclosed per Section 23).
2. **External Hermes CLI Unavailable:** No production `hermes` CLI is installed on the host; all live benchmarks ran on the detachable `HERMES_COMPATIBLE_LIVE_LLM_HARNESS`.
3. **Diagnostic Upper-Bound Content in `R6-01(H)` and `R6-03`:** Condition `H_correct_novel` and the `R6-03` format/budget/timing ablations intentionally use matched, audited high-quality principle objects $K_t$ to isolate semantic encoding, compression, and timing independently of retrieval quality. Operational claims rely strictly on `R6-02`/`R6-08/09`/`R6-10` deployable retrieval.
4. **Multi-Turn Retry Component in `POST_FIRST_FAIL` / `repetition_triggered`:** Post-failure modes execute an additional LLM call after seeing public execution error diagnostics; gains combine error-conditioned retry with advisory guidance (explicitly noted and fully billed in `mean_llm_calls` and `total_tokens`).
5. **`R6-05` Sample Size ($N=15$ per Model) & `deepseek-r1:7b` `num_predict=160`:** Cross-recipient comparisons are underpowered at $N=15$, and `deepseek-r1:7b`'s `0/15` score reflects its fixed `160`-token generation cap rather than intrinsic inability at unbounded token budgets.
6. **Synthetic-Numerical Scope of `R6-06`:** Generalized cooperation (`R6-06A`) and bounded meta-learning (`R6-06B`) are evaluated on synthetic-numerical benchmarks (`20` confirmation seeds), not live LLM weights.
7. **Deterministic `temperature=0.0` Single-Seed Decoding:** Live LLM runs used deterministic `seed=42, temperature=0.0` (`3/3` exact repeat determinism verified across all 4 models); stochastic multi-temperature sampling variance was not swept.
8. **No NVIDIA GPU Comparator in `R6-07`:** Host has Ryzen 7 7700 CPU + Tenstorrent Grayskull `e150` + `e75`, with no NVIDIA GPU (`nvidia-smi` unavailable).
