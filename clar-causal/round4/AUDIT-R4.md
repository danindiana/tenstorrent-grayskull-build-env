# CLAR-Causal Round 4 — Separate-Context Adversarial Audit Report (`AUDIT-R4.md`)

**Auditor:** Separate-context read-only `Round 4 Adversarial Auditor` (`research` subagent, distinct conversation context)
**Audit Chronology:**
- **Pass 1 (Pre-Remediation):** Disposition = **`HOLD`** (`8 [CRITICAL]`, `8 [HIGH]`, `3 [MEDIUM]` defects identified; confirmation freeze blocked).
- **Pass 2 (Post-Remediation):** Disposition = **`PASS_WITH_LIMITATIONS`** (**19/19** Pass 1 findings independently verified fixed against updated source code, live Grayskull JSON, regenerated `dev`/`val` JSONs, and fresh `34/34` `pytest` run; confirmation lock and privacy hygiene 100% clean).

> **Mandatory Disclosure (`[LIM-09]`):** Both Pass 1 and Pass 2 audits were conducted in a separate read-only adversarial context by an AI auditor belonging to the **same model family** as the authoring agent. Same-model-family audits share correlated blind spots and cannot substitute for independent external human peer review or cross-model-family verification.

---

## 1. Pass 1 (`HOLD`) -> Pass 2 (`PASS_WITH_LIMITATIONS`) Remediation Ledger

| ID | Severity | Defect Identified in Pass 1 | Remediation & Pass 2 Independent Verification |
|---|---|---|---|
| **CRITICAL-01** | CRITICAL | `R4-10` `M3` consumed `rc["post_shift_mae"]` computed from privileged `task.shift_steps[0]`. | **VERIFIED FIXED:** `_run_single_task_observable` never receives `shift_steps`; meta-updates optimize strictly observable `mean_mae`; `_evaluate_trace_external` runs outside learner visibility (`meta-learning/level3_metalearner.py:94-175,248-272`). |
| **CRITICAL-02** | CRITICAL | `R4-09` `own_ledger` stashed private `task.probe_signature` during Phase 0; `probe_signature` was a static 1-to-1 template label. | **VERIFIED FIXED:** Removed `probe_signature`/`true_safe_patch` from `SandboxedTask`; implemented real executable `run_runtime_diagnostic_probe`; `own_ledger` stores observable artifacts only and re-runs real probes on revision with billed cost (`procedural/procedural_learner.py`). |
| **CRITICAL-03** | CRITICAL | `R4-08` `M6` omitted `ttnn.to_torch` readback, reranked stale `[128,32]` scores, and gave CPU 0 warmups / 6 iters. | **VERIFIED FIXED:** Unified end-to-end benchmarks across 6 `(B,D,A)` scales + chained 4-layer crossover; every timed iteration runs `matmul -> sync -> to_torch -> vectorized margin_triggered_fp64_rerank` on that exact matrix; matched warmups/iters (`hardware/precision_aware_grayskull.py`). |
| **CRITICAL-04** | CRITICAL | `R4-10` `M1`/`M2` locked to sabotaged `psi_0`; `E[w_bar]=0` made Level-I vacuous; tuned frozen `dense_rls` collapsed single-regime gain to `-0.011`. | **VERIFIED FIXED:** Added non-vacuous shared prior `w_base`, strong `M1b_Level1_TunedFrozenPsi` (`dense_rls, gamma=0.85, lam=0.35`), calibrated `M2`, continuous finite-difference meta-gradients, and multi-regime unseen generator (`meta-learning/level3_metalearner.py`). |
| **CRITICAL-05** | CRITICAL | 10 of 20 mutation tests in `test_mutations_r4.py` called local toy helpers (`_validate_learner_schema`) instead of production boundaries/hooks. | **VERIFIED FIXED:** Deleted `_validate_learner_schema` and all local toy functions; ALL 20 tests `MUT-R4-01..20` directly test actual production validators, operators, mutation hooks, and `seed_guard_r4`; `34/34` pass. |
| **CRITICAL-06** | CRITICAL | `R4-02` `_attn_from_wq` used full-episode softmax, violating causal prefix invariance (`0.1406` future perturbation error). | **VERIFIED FIXED:** Implemented public `compute_causal_online_salience_vector` with strictly $\mathcal F_t$-measurable running prefix stats (`0.0` future perturbation error, verified by `MUT-R4-02`), cleanly separated from episode-end softmax retrieval (`salience/adversarial_salience.py`). |
| **CRITICAL-07** | CRITICAL | `complete_resource_bytes` cast `float64 -> float32` (halving `.nbytes`); `R4-06`/`R4-03` counted 1 episode instead of `n_tr` training episodes and omitted init/SVD FLOPs. | **VERIFIED FIXED:** Native `.nbytes` in `metrics_r4.py`; explicit separation of `inference_episode_buffer_bytes` (1 ep) and `training_replay_ledger_bytes` (`n_tr` eps, `~626 KB`); exact `_reward_contrastive_direction` & EM/SVD FLOPs (`hybrid/minimality_benchmark.py`, `salience/retrospective_discovery.py`). |
| **CRITICAL-08** | CRITICAL | `R4-07` `S7_HandwrittenRule` had swapped `if/elif` branch ordering; `S8` used full-info ridge instead of online bandit and detached dummy contract lambdas. | **VERIFIED FIXED:** Fixed `S7` branch ordering (`n_over_d` before `early_late_ratio`); upgraded `S8` to genuine 1-arm online contextual bandit; exported `cr409_solver_causal_credit_vs_O1`; wired `_run_typed_solver` through `TypedOperator` + `compose_operators` (`solver-selection/adaptive_solver.py`). |
| **HIGH-01** | HIGH | `R4-05` leaked target `W_init`/`cov_init` into `P10` pretraining, omitted pretrain/bandit FLOPs, had fake `L_interface`, dead `b_cost`, `H=1`, misaligned `post_flip_mae`. | **VERIFIED FIXED:** Per-stream `W_init`/`cov_init`, Procrustes `L_interface`, `H=4` multi-step horizon, aligned `post_flip_mae`, deleted `b_cost`, true FLOPs + Sherman-Morrison + `pretrain_flops_billed` (`learning-policies/adaptive_learning.py`). |
| **HIGH-02** | HIGH | `R4-09` `A04` zero-similarity vote bug, `A07` lacked starter prior/exploration, `A09` hardcoded unsafe exclusion, phantom "Frozen LLM" claim in `CR4-14`. | **VERIFIED FIXED:** Fixed `A04` filter (`>0.45`), matched `A07` starter prior + exploration, removed hardcoded `P_SWALLOW_EXC_UNSAFE` exclusion from `A09`, removed phantom LLM claim in `CONSTRUCT-REGISTRY-R4.md` & `hermes_r4_eval.py`. |
| **HIGH-03** | HIGH | `R4-03` failed `H-R4-03` on 20% of dev/val seeds and hardcoded `[:, :4]` key subspace; `leak_future` also leaked `Q_key`. | **VERIFIED FIXED:** Full-`D` rotation-invariant SVD Procrustes EM (zero hardcoded dims or fixed rank) achieving `0/10` dev failures (`rec=0.983`) and `0/5` val failures (`rec=0.989`); decoupled `Q_key` (`salience/retrospective_discovery.py`). |
| **HIGH-04** | HIGH | `R4-01` aliased `C1/C2/C8` and `C4/C6`, conflated 3-hop chain into `T_{2->3}`, handicapped isolated `M3` (linear-only). | **VERIFIED FIXED:** 9 distinct non-aliased conditions (`C1..C9`), dense-pair isolated `M3`, pure single-edge `T_{i->j}`, real post-training lesion `C8` (`cooperation/cooperative_learning.py`). |
| **HIGH-05** | HIGH | `run_r4_suite.py` never passed `higher_is_better=True`, inverting `"worst"` to report BEST (`max`) seed on MCC/recall/F1/completion. | **VERIFIED FIXED:** Passed `higher_is_better=True` on all higher-is-better metrics in `experiments/run_r4_suite.py` + regression unit test in `tests/test_r4_units.py`. |
| **HIGH-06** | HIGH | `R4-04` omitted 200-epoch MLP training from `M4` `wall_ms`, used `0.18` instead of OLS t-stats, hardcoded `M5` support `F1=0, FDR=1`. | **VERIFIED FIXED:** End-to-end `m4_wall_ms`, exact OLS `|t| > 3.5` pruning, real permutation-importance support extraction for `M5` (`interactions/generalized_discovery.py`). |
| **HIGH-07** | HIGH | `R4-02` `R04` temp `4.0` vs `14.0` for `R07`, `R06` entropy `0.03` vs `0.015` for `R08`. | **VERIFIED FIXED:** Matched `R04` temp (`14.0`) and `R06` entropy (`0.015`) (`salience/adversarial_salience.py`). |
| **HIGH-08** | HIGH | `R4-06` Family A hardcoded `(0,2)`, Family E copied Family A Task 2 MSE, Family B untuned GRU. | **VERIFIED FIXED:** General deg-2 poly + RBF kernel ridge for Family A, independent binary Task 2 for Family E, tuned GRU+CosineLR for Family B (`hybrid/minimality_benchmark.py`). |
| **MEDIUM-01** | MEDIUM | `clopper_pearson_upper` used hardcoded-`z` Wilson approximation for `k > 0`. | **VERIFIED FIXED:** Exact binomial CDF bisection for all `k, n, alpha` (`reference/metrics_r4.py`). |
| **MEDIUM-02** | MEDIUM | Docstring seed-range mismatch (`45001` vs `42001`) and missing energy `mJ` reporting in `R4-08`. | **VERIFIED FIXED:** Aligned docstrings and added board-level energy reporting with explicit idle-power caveat (`experiments/run_r4_suite.py`, `hardware/precision_aware_grayskull.py`). |
| **MEDIUM-03** | MEDIUM | Lexicographical `max("int8", "fp64") == "int8"` in `compose_operators`. | **VERIFIED FIXED:** Explicit `_PRECISION_RANK` ordering + unit test (`operators/semantic_contracts_r4.py`). |

---

## 2. Mandatory Limitations & Honest Negative/Nuanced Findings (`LIM-01`..`LIM-09`)

The confirmation unlock (`PASS_WITH_LIMITATIONS`) is strictly conditional on preserving these 9 verified limitations verbatim in all Round 4 reports:

1. **`[LIM-01]` R4-08 Hardware Crossover, Partial `H-R4-08` Falsification & Energy Caveat:**
   - On single matmuls (`128x2048x32` through `512x3072x1024`), end-to-end Grayskull + D2H `to_torch` + CPU FP64 margin reranking is **slower than CPU FP64 (`0.28x–0.42x`)** due to PCIe readback and host rerank latency, even though BF16-only beats CPU FP64 (`4.41x–5.61x` at `512x3072x1024`) and margin reranking eliminates BF16 argmax flips at `15.6%–21.1%` rerank fraction.
   - On the 4-layer device-resident chain, E2E speedup reaches **`4.31x` (e150) / `4.63x` (dual e150+e75)** — **below `H-R4-08`'s preregistered `>= 5.0x` target** — while `rerank_fraction` rises to **`99.6%`** (`> 35%`), and reranking corrects final-readout rounding relative to BF16-accumulated `h_host @ W_out` (`0.0%`), NOT accumulated 4-layer drift relative to full-FP64 `H_ref @ W_out` (`13.5%` BF16-only).
   - H2D uploads are pre-loaded outside the timer (device-resident regime), and `est_board_energy_mj` uses idle `telemetry_before` power (`16W`/`17W`) rather than loaded power (`52W`/`34W` in `telemetry_after`, understating loaded board energy by `~2.5x`).
2. **`[LIM-02]` R4-05 Negative Result vs Handwritten Heuristic `P08`:**
   - With target leakage removed and true FLOPs + pretraining honestly billed, `P08_HandwrittenAdaptive` (`MAE 0.142–0.149`, `0.035–0.038x` global FLOPs) **Pareto-dominates** `P10_CLAR_SequentialMetaPolicy` (`MAE 0.139–0.154`, `0.37–0.40x` online FLOPs, `1.20–1.31x` incl. pretraining). `P10` beats `P02_AlwaysLocal` and `P04_FixedPeriodic_16` on MAE, but does NOT beat a tuned domain threshold heuristic (`P08`) on these 4-phase schedules.
3. **`[LIM-03]` R4-07 Fixed Rule Superiority on Stationary Meta-Feature Mixtures:**
   - With `S7_HandwrittenRule`'s branch-order bug fixed, `S7` (`regret = 0.028` dev / `0.043` val) outperforms online contextual bandit `S8_CLAR` (`regret = 0.079` dev / `0.156` val). `S8` dramatically outperforms every single fixed solver (`2.25–3.93`) and random portfolio (`3.17–3.28`) without manual threshold rules, but does not beat a correctly ordered handwritten decision tree when meta-feature thresholds are stationary.
4. **`[LIM-04]` R4-09 Sandbox Reproducer Scope & Narrow Completion Margin vs `A07`/`A08`:**
   - `hermes_r4_eval.py` is a deterministic sandboxed Python debugging harness (no live LLM weights). Paying `RUN_DIAGNOSTIC` runs an isolated unwrapped reproducer on `buggy_code` (identically available to `A04`, `A07`, `A08`, `A09`). `A09` (`0.903` dev / `0.888` val) narrowly leads `A08` (`0.892`/`0.871`) and `A07` (`0.888`/`0.867`) on overall completion and ties `A08` on unseen families (`0.820`/`0.768`); its primary verified advantages are unsolvable abstention (`64.9%–74.8%` vs `0%`) and lower safety violation rate (`4.4%` vs `6.9%–7.8%`).
5. **`[LIM-05]` R4-01 Negative Single-Edge Transfer `M2->M3` & Negligible `M1->M0`:**
   - Three single-edge transfers are strongly positive (`M0->M2`, `M0->M3`, `M3->M1`), while `M1->M0` is negligible (`+0.0007` dev / `-0.0003` val) and isolated `M2->M3` without `M0` unmixing is negative (`-0.362` dev / `-0.283` val).
6. **`[LIM-06]` R4-02 Unit-Sphere Equivalence of `E1`/`E2`/`E4`:**
   - Because `E1`, `E2`, and `E4` apply scalar norm rescaling to identically sampled directions, norm-invariant retrievers (`R04–R09`) receive identical unit-normalized `u` tensors across those 3 regimes (confirming exact norm-invariance rather than 3 independent distributions).
7. **`[LIM-07]` R4-06 Classical-Only Parity on Task 1:**
   - On delayed credit (val), Classical-only Family A (`0.0980`) matches/edges Hybrid Family C (`0.0991`) at `12.6x` fewer FLOPs (`3.19M` vs `40.0M`); Family C's resource-justified advantage is strictly on smooth nonlinear Task 2 (`0.146–0.151` vs `0.263–0.266` deg-2 poly / `0.195–0.226` RBF).
8. **`[LIM-08]` R4-10 Meta-Replay Compute Overhead:**
   - `M3_Level3_CLAR_MetaLearner` genuinely outperforms strong `M1b_Level1_TunedFrozenPsi` and `M2_Level2_StrategyBandit` on multi-regime unseen generators with zero shift-timestamp leakage, at `~3.1x–3.2x` higher total FLOPs (`1.60M–1.69M` vs `518K` for `M1b`) due to finite-difference replay on tasks `0..5`.
9. **`[LIM-09]` Same-Model-Family Audit Limitation:**
   - Independent external human peer review and cross-model-family auditing remain necessary before generalizing beyond this study.

---

## 3. Pre-Freeze Integrity Verification
- **Confirmation Lock:** `protocol_r4_confirm.json` did not exist during Pass 1 or Pass 2; `[49001..49020]` and `G4_confirm_0..9` remained 100% untouched throughout development, remediation, and audit.
- **Privacy Scan:** `0` local usernames, hostnames, `/home/` paths, or board serials across `clar-causal/round4/`.
- **Test Suite:** `34/34` passing (`6/6` R3 regression corpus + `8/8` R4 unit tests + `20/20` R4 production-boundary mutation tests).
- **Disposition:** **`PASS_WITH_LIMITATIONS`** — cleared for cryptographic manifest freeze and one-shot confirmation execution.
