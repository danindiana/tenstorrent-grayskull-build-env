# CLAR-Causal Round 5 — Separate-Context Adversarial Audit Report

**Final Audit Verdict: PASS_WITH_LIMITATIONS**

> **Auditor Independence Disclosure:** Both Pass 1 and Pass 2 of this audit were executed by a separate-context adversarial `research` subagent (`Role: Round 5 Adversarial Auditor`) operating within the **same model family** as the implementation agent, with strictly read-only workspace access. This is **NOT** independent human or cross-model-family verification.

---

## 1. Chronology & Confirmation Lock Integrity

1. **Pass 1 (`HOLD`):** Executed AFTER all Round 5 implementations, 35 tests, `dev` suite, `val` suite, and initial live `R5-08` hardware benchmark completed — while `[59001..59060]`, `G5_confirm_0..9`, and `LLM_confirm_tasks` were 100% locked and untouched. Pass 1 uncovered **2 `CRITICAL`**, **6 `HIGH`**, **4 `MEDIUM`**, and **3 `LOW`** defects and issued **`HOLD`**.
2. **Remediation:** Every `CRITICAL`, `HIGH`, `MEDIUM`, and `LOW` defect was fixed in actual production code, all 35 tests were re-verified (`35/35` passing), live Grayskull `R5-08` was re-executed with real concurrent `tt-smi` loaded power polling, and `dev`/`val` suites (including live Ollama `qwen3:4b-q4_K_M`) were re-executed.
3. **Pass 2 (`PASS_WITH_LIMITATIONS`):** Separate-context auditor re-inspected all remediated files, tests, and `dev`/`val`/`hardware` artifacts on disk, verified all Pass-1 defects fixed, confirmed confirmation lock remained 100% intact, and approved confirmation unlock subject to the mandatory limitations below.

---

## 2. Complete Pass-1 -> Pass-2 Defect Resolution Ledger

| ID | Severity | Defect Identified in Pass 1 | Remediation Verified in Pass 2 |
|---|---|---|---|
| `CRITICAL-01` | CRITICAL | `execute_python_sandbox_verifier` omitted `__import__`, causing `KeyError: '__import__'` on valid NumPy `ndarray` methods (`.sum(axis=1)`, `.mean()`, `.max()`) and false failures on `dev_bug_02` | Added allow-listed `_safe_numpy_import` permitting only internal `numpy.*` while blocking `os`/`sys`/`subprocess`/`shutil`; verified 0 `KeyError`s across all live runs & tested in `MUT-R5-16` |
| `CRITICAL-02` | CRITICAL | Live-LLM `R5-09`/`R5-10` had trivial unmodified saturation, synthetic poison sabotaging RAG/ledger, online oracle `verified_hint`, hardcoded `src_meta`, degenerate `R5-10`, and 12 vs 18 confirm tasks | Replaced with 6 `dev`, 6 `val`, **18 `confirm`** non-trivial tasks (`3/6` unmodified on `dev` & `val`); removed all synthetic poison & oracle hints; derived experience solely from live outputs + verifier diags; meta-trained `src_meta` via LOO on live `dev` traces; updated both `credit_weight` and `similarity_weight` |
| `HIGH-01` | HIGH | `R5-05` portfolio double-billed `predict()` (`4.28x` vs `3.0x`), disabled replay (`record_ledger=False`), even-`n` indexing bug `(i*2)%2`, unmatched `strong_tuned_frozen`/Cond E tuning, broken `mult=0.5` & `max_meta_flops` caps | Added single-predict `precomputed_pred` (`multistart_portfolio_matched` now `3.03x` vs CLAR `3.10x`); enabled `record_ledger=True`; fixed `base_z[i % len(base_z)]`; matched tuning for `strong_tuned_frozen` & Cond E; strict `max_meta_flops` pre-check; true sub-`1.0x` updates for `mult=0.5`; added `clar_l3_vs_contextual_bandit`; renamed `online_evo_meta` |
| `HIGH-02` | HIGH | `R5-01` passed ground-truth `A_inv_est_quality` (1.0/0.0) & `Q_true` into `M0`, masking Gaussian in-sample kurtosis overfitting | Deleted `A_inv_est_quality` & `Q_true`; blind `_m0_unmix_blind_ica` runs identically on both regimes with 70/30 held-out kurtosis calibration; removed dead `use_sparse_l1` block |
| `HIGH-03` | HIGH | `R5-03` hardcoded `0..3` quadratic lift matching `x[0]*x[1]` exclusively for `clar_minimal`; unlabeled R3/R4 proxies | Randomized true interaction pair `(i*, j*)` uniformly over all 28 pairs; added online causal batch-ridge screening across all 28 pairs with all FLOPs billed (`1.0` discovery rate on `dev`/`val`); explicitly labeled `r3_proxy_reservoir_96` / `r4_proxy_modular_48` |
| `HIGH-04` | HIGH | `R5-07` omitted offline training CV from budget, omitted `enumerative`/`beam`/`bandit` comparators & `ValidatedProcedureLibrary`, lacked unseen family, stub `_op_backdoor_adjust` | Added all 7 preregistered comparators with complete lifecycle eval counts; added held-out `unseen_ill_cond_norm_quad` family; integrated `ValidatedProcedureLibrary` + `ImmutableEvaluator`; implemented real confounder marginalization in `_op_backdoor_adjust` |
| `HIGH-05` | HIGH | `R5-08` hardcoded `48.0 W` instead of measuring loaded `tt-smi` board power | Added concurrent `tt-smi -s` polling during sustained compute (`power_measured_under_load: true`; `44–59 W` e150, `35 W` e75) |
| `HIGH-06` | HIGH | `R5-08` left `0.78%–3.91%` full-FP64 flips, cold NumPy rerank stall, unfair Mode A readback without `rms_norm`, dead `_worker_dual_card` code | Warmed `torch.float64` BLAS rerank + `HiFi4_exact`; reports BOTH fast & strict `0.0%`-disagreement audits honestly; added `rms_norm` + `HiFi4` to Mode A; removed dead `_worker_dual_card`/`mp`/`re` |
| `MEDIUM-01..03` | MEDIUM | Weak `MUT-R5-02, 06, 07, 12`; `Y` passed to `predict_posterior`; `kappa` docstring mismatch; `export_state` dropped freeze flags/seq IDs/`disposition_log` | Added production validators (`verify_state_isolation`, `verify_lifecycle_budget_conservation`, `verify_complete_seed_report`) tested with failing mutations; `predict_posterior` rejects `"Y"`; aligned `kappa=10`; `export_state`/`restore_state` preserves all fields |
| `LOW-01..03` | LOW | `seed_guard_r5.py` didn't verify confirm seed membership; `min`/`max` token clamp; `RESET_TASK_STATE` left `hypotheses` unreset | Enforced strict confirm-seed membership in `seed_guard_r5.py`; strict `prompt_tokens >= base_p` check; `RESET_TASK_STATE` resets `hypotheses` |

---

## 3. Mandatory Limitations Disclosed Verbatim

1. **Same-model-family audit:** Separate-context auditor is within the same model family as the implementer (not independent human verification).
2. **Pre-confirm empirical limits on meta-learning (`R5-04`/`R5-05`/`R5-06`):** Under matched compute on `val`, `strong_tuned_frozen` (`0.6053` at `2.81x` FLOPs) and `Condition E` (`0.6024`) beat `clar_level_iii_meta` (`0.6121` at `3.10x`), `contextual_bandit` achieves `0.6182` at `0.93x` (`breakeven_vs_bandit_strict = None`), and `R5-06` off-diagonal / cross-dim CIs cross 0. Stop-condition discipline will be upheld strictly on confirmation.
3. **Operator composition (`R5-07`):** `beam_b2` (`0.1371`, `67.6` evals) outperforms `learned_composer_b2` (`0.1539`, `80.0` total lifecycle evals including 56 offline training evals) at `N=12`; only 5 of 10 NOVA Tier-0 ops (`COMPOSE`, `SUBSTITUTE`, `GUARD`, `VERIFY`, `REJECT`) are actively implemented.
4. **Hardware precision-vs-latency trade-off (`R5-08`):** Raw device-resident HiFi4 beats optimized CPU FP32 by `2.65x` (`D=2048`) to `4.80x` (`D=3072`), but strict `0.0%` full-FP64 argmax equivalence requires `tau_strict = 1.09–1.47` (`80%–88%` CPU FP64 rerank -> `0.35x` vs CPU FP32), and single-process dual-card overlap is `1.03x`.
5. **Live-LLM operational limits (`R5-09`/`R5-10`):** On `val`, `clar_minimal_adaptive` (`2/6`, `+43` advisor tok) prevents severe degradation of naive RAG/ledger (`1/6`, `+647` tok) yet trails `unmodified_llm` (`3/6`). Results on the 18-task untouched confirmation split will be reported verbatim without post-hoc tuning.
6. **Protocol clarifications:** `R5-02` `< 0.15` mean MAE applies to primary `equal_norm` (while all 5 regimes are reported and `ill_conditioned` is `kappa = 10`, `0.177–0.193` MAE); historical seed `49012` cure uses `norm_invariant=False` (Euclidean Gaussian-key mode); `R5-03` uses disclosed capacity proxies (`r3_proxy_reservoir_96`, `r4_proxy_modular_48`); `R5-05` `mult=0.5` achieves `~0.69x–0.75x` actual FLOPs (explicitly logged); unused local `psi_tuned` in `factorial_isolation.py` has no functional effect.
7. **Unavailable external services:** External `hermes` CLI binary, `Papergraph Intelligence Service`, and NVIDIA GPU driver are unavailable in this environment (all live LLM benchmarks run on local CPU-hosted Ollama `qwen3:4b-q4_K_M`).
