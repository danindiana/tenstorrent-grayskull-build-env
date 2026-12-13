# CLAR-Causal Round 5 — Counterevidence, Contradicted Hypotheses & Negative Findings

In strict adherence to the Round 5 scientific mandate and Section 25 stop conditions, this document records every negative, contradicted, and partial finding from Round 5 **without softening, reframing, or hiding counterevidence**.

---

## 1. Directly Contradicted Hypotheses (`2 / 10`)

### 1.1 `H-R5-05` — Compute-Matched Meta-Learning (`CONTRADICTED`)
- **Finding (`R5-05`, `n=20`):** Once portfolio double-predict FLOPs were fixed and `strong_tuned_frozen` received a matched 12-candidate tuning budget (`2.78×` FLOPs), **`strong_tuned_frozen` (`0.6098 ± 0.0260`) matched/edged `clar_level_iii_meta` (`0.6108 ± 0.0257` at `3.08×` FLOPs; paired diff `-0.0010`, CI `[-0.0044, +0.0025]`)**.
- Furthermore, an online **`contextual_bandit` (`0.6166` at `0.94×` FLOPs, `C_meta = 0`)** achieved nearly identical accuracy at **`3.3×` less total compute** (`breakeven_vs_bandit_strict = None` within $N \le 40$), and a 4-expert Hedge portfolio beat CLAR-L3 at the `4.0×` budget tier (`0.6090` vs `0.6141`).
- **Implication:** Round 4's apparent Level-III meta-learning superiority was largely an artifact of unbilled/unmatched `2.86×` compute; under strict lifecycle FLOP conservation, simple matched tuning or zero-`C_meta` online bandits remain equally strong or superior.

### 1.2 `H-R5-10` — Persistent Live-LLM Agent Learning Efficiency (`CONTRADICTED`)
- **Finding (`R5-10`, 18 live Ollama `qwen3:4b-q4_K_M` confirmation tasks):** Starting from an empty ledger without synthetic poison or evaluator-oracle hints, `frozen_history` (`10/18`, `2,505` tok) matched `task_adapt` (`10/18`, `2,580` tok) and `transplanted_meta` (`10/18`, `2,619` tok) and beat `meta_adapt` (`9/18`, `2,619` tok) and `growing_history` (`9/18`, `3,807` tok).
- **Implication:** On a frozen 4B LLM, self-generated episodic logs did **not** yield persistent learning-to-learn gains above the unmodified base model; CLAR's primary real-world value here was **defensive abstention** (preventing the `-11%` completion drop and `+62%` token bloat of naive RAG/ledger injection).

---

## 2. Partially Supported Hypotheses & Concrete Failure Modes (`5 / 10`)

1. **`H-R5-02` (Retrospective Reliability, `n=60`):** Although catastrophic MAE failures were eliminated (`worst equal_norm MAE = 0.1958 < 0.35`, mean `0.1332 < 0.15`, `nonlinear_obs = 0/60`), `2/60` `equal_norm` seeds (`CP 95% UB = 0.1012`), `1/60` `low_norm`, `2/60` `rotated`, and `3/60` `ill_conditioned` dipped slightly below `0.90` recall — failing the strict `0/60` (`CP 95% UB < 0.05`) primary reliability bar.
2. **`H-R5-04` (Separable Meta-Learning, `n=20`):** Pure meta-policy transfer `C` (`0.6091`) beat task-weight transfer `B` (`0.6545`, CI strictly `> 0`) and mismatched `F` (`0.9554`), but its paired gain over default `A` (`+0.0201`, CI `[-0.0120, +0.0531]`) crossed zero, and a conventional 3-expert Hedge ensemble `H` (`0.6043`) achieved the lowest MAE overall.
3. **`H-R5-07` (Typed Operator Composition, `n=20`):** While `learned_composer_b2` (`0.1539`) crushed `fixed_default` (`0.4452`), `random_valid_b2` (`0.2572`), and `bandit_online` (`0.4475`), structured `beam_b2` (`0.1592`, `67.4` evals) matched overall accuracy at lower lifecycle cost (`67.4` vs `80.0` evals) and **generalized better on the unseen combination family (`0.2993` vs `0.3660`)**.
4. **`H-R5-08` (Resident Grayskull Hardware):** Raw `e150` HiFi4+RMSNorm achieved **`4.80×` speedup over optimized CPU FP32 at `D=3072`** (`3.30 ms` vs `15.84 ms`), **BUT** enforcing `0.0%` full-pipeline FP64 argmax equivalence required `tau_strict = 1.47`, triggering `88.3%` CPU FP64 reranking and collapsing net speedup to **`0.35×` vs CPU FP32**. Single-process dual-card overlap was only **`1.03×`**, and small dims ($D \le 1024$) lost to CPU FP32 (`0.28×`–`0.86×`).
5. **`H-R5-09` (Live-LLM Advisory Augmentation):** `clar_frozen` achieved the best score (`11/18`, `61.1%`, `4.01` pass/1k tok) — only `+1` task above `unmodified_llm` (`10/18`, `3.99` pass/1k tok) and tied with `handwritten_rule_advisor` (`11/18`, `3.25` pass/1k tok), while adaptive `clar_minimal_adaptive` dropped back to `10/18` (`55.6%`).

---

## 3. Additional Negative Architectural Findings Preserved
- **Fixed random neural reservoirs (`reservoir_hybrid`, `r3_proxy_reservoir_96`) failed badly (`R5-03`):** `1.398`–`1.553` MAE at `7.2M`–`15.2M` FLOPs vs `CLAR-Minimal`'s `0.5895` MAE at `252k` FLOPs.
- **Asymmetric negative meta-transfer (`R5-06`):** Policies trained on rapid-shift/noisy regimes transferred mildly negatively (`-0.008` to `-0.010`) into `D1_moderate_shift_d8`, proving meta-policy transfer is regime-selective rather than universally beneficial.
- **Naive RAG / Exact Ledger Prompt Harm (`R5-09`, `R5-10`):** Unfiltered historical injection caused `-5.6%` to `-11.1%` completion drops and `+52%` to `+62%` token inflation on live `qwen3:4b-q4_K_M`.
