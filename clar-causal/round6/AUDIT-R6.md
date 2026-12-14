# CLAR-Causal Round 6 — Independent Separate-Context Adversarial Audit Report (`AUDIT-R6.md`)

**Final Audit Verdict:** **`PASS_WITH_LIMITATIONS`** *(2-pass separate-context read-only audit)*

> **Auditor Independence Disclosure:** Both Pass 1 (`HOLD`) and Pass 2 (`PASS_WITH_LIMITATIONS`) were conducted by a separate-context read-only `research` subagent (`Role: Round 6 Adversarial Auditor`) using the **same underlying model family** as the primary implementation agent. While separate-context execution prevents shared conversational bias, it does not eliminate shared model-family blind spots. Every finding and remediation below was grounded in direct line-by-line code inspection and read-only deterministic execution.

---

## 1. Chronology & Confirmation Lock Integrity

1. **Pass 1 (`HOLD`):** Executed while `CONFIRM_UNLOCKED == False` and zero `r6_suite_confirm.json` existed. Pass 1 uncovered **4 `CRITICAL`**, **6 `HIGH`**, **7 `MEDIUM`**, and **6 `LOW`** findings — including a real hidden-solution leak in `ImmutableVerifierR6.verify_exact_token()` (`expected={target}`), hand-authored `novel_principle` seeding & duplicate workflow/math templates, confounded gating/history controls in `R6-04`/`R6-10`, and a premature `R6-07` hardware smoke run on seed `69001` that bypassed `seed_guard_r6`. Pass 1 issued **`HOLD`**.
2. **Remediation:** Every `CRITICAL`, `HIGH`, `MEDIUM`, and `LOW` defect was fixed directly in production code; the premature seed-`69001` hardware artifact was quarantined out of `results/`; fresh untouched confirmation seeds (`69021..69025`) were assigned for `R6-07`; all `35/35` unit, differential, regression, and semantic mutation tests (`MUT-R6-01..24`) passed (`0.63s`); and `R6-07 --split dev` succeeded cleanly.
3. **Pass 2 (`PASS_WITH_LIMITATIONS`):** Separate-context auditor re-inspected all remediated files on disk, verified all 23 findings fixed via direct code inspection and read-only Python checks, verified `CONFIRM_UNLOCKED == False` and zero confirmation files in `results/`, and cleared Round 6 to complete `val`, freeze SHA-256 protocol/implementation manifests, and execute one-shot untouched confirmation.

---

## 2. Complete Pass-1 -> Pass-2 Defect Resolution Ledger

| ID | Severity | Pass-1 Finding | Pass-2 Verified Remediation |
|---|---|---|---|
| `CRITICAL-01` | CRITICAL | `ImmutableVerifierR6.verify_exact_token()` embedded `expected={target}` into `VerificationResult.diagnostic`, leaking ground truth on `POST_FIRST_FAIL` | Removed `expected={target}` from public diagnostics (`immutable_verifier_r6.py:156,174,182`); added `"expected="` / `"gold_solution"` guard in `sanitize_and_validate_context()` (`clar_advisor_r6.py:88-92`); enforced in `MUT-R6-03` |
| `CRITICAL-02` | CRITICAL | `dev`–`confirm` gold-solution `novel_principle` seeding + only 10 workflow templates wrapped twice + 1 duplicated math subtype | Added 10 distinct workflow templates & mapped math/systems by `kind` dict (`100/100` unique subtypes & prompts verified); replaced gold seeding with `_seed_advisor_from_real_dev_traces()` strictly from live `dev` outputs + public diagnostics; added `seen_subtype_in_dev` vs `unseen_subtype_novel` stratification |
| `CRITICAL-03` | CRITICAL | `R6-04` gave `clar_selective` only to `learned_advisory_utility`; `R6-10` gave mismatched seeds (`r5_raw` vs `r6_principled`); missing `exact_ledger`/`semantic_rag` in `R6-09` | `R6-04` runs all 7 retrievers under identical `always_advise` gating (reporting combined separately); `R6-10` uses identical real `dev`-trace seeds across Controls `A..G` + matched `A_fresh` vs `F`; added explicit `R6-08_09_operational_benchmark` with all preregistered comparators |
| `CRITICAL-04` | CRITICAL | `hardware/behavioral_fidelity_r6.py` bypassed `seed_guard_r6` and executed seed `69001` before audit | Quarantined premature file out of `results/`; enforced `guard_r6_split(split, seeds=use_seeds)` at entry; assigned fresh confirmation seeds `69021..69025`; verified lock in `MUT-R6-24` |
| `HIGH-01` | HIGH | `R6-07` eval-batch `X` subspace leakage, clamped-only regret, top-5 metric ambiguity, incomplete `MUT-R6-20`, non-empirical Class A | Independent `P_lat` drawn once; multi-seed (`n=5` confirm) signed + clipped regret + `fp64_external_utility_ratio`; all 5 tolerances checked in `validate_tolerance_immutable`; live Class A check executed (`0/131` disagreements) |
| `HIGH-02` | HIGH | `R6-06` bounded meta had unmatched offline ops, optimized counterfactual `y0`, omitted `bayesian_thompson` from verdict, weak linear bandit | Strictly matched `c_tune_ops == c_meta_ops` (`42,400 == 42,400`) optimizing observable `mean_obs_reward`; added quadratic features to `contextual_bandit`; included `meta_vs_bayesian_thompson` in paired CIs & verdict |
| `HIGH-03` | HIGH | `R6-05` selected `best_policy_for_model` in-sample on eval split | Loads frozen out-of-sample `val` policy selection when running `confirm` |
| `HIGH-04` | HIGH | `R6-03`/`R6-05` confirm sample sizes differed from preregistration | Aligned verbatim across `EXPERIMENTS-R6.md`, `STATISTICAL-DESIGN.md`, `freeze_r6_protocol.py`, and `run_r6_suite.py` (`N=100` principal; `N=25` `R6-03`; `N=20` `R6-05`) |
| `HIGH-05` | HIGH | `audit_semantic_equivalence` ignored `m.factual_invariant_digest` & `required_invariant_tokens`; budgets unaudited | Cross-checks `m.factual_invariant_digest == k.canonical_fact_digest()` & `required_invariant_tokens`; audits precondition preservation at every budget (`0..256`) using `minimal_procedure` |
| `HIGH-06` | HIGH | `ADAPTIVE_LEARNED` read non-observable `tk.verifier_kind` | Uses strictly observable `obs_code_cue` from `tk.to_advisor_context()` |
| `MEDIUM-01..07` | MEDIUM | `task_id` alignment, family-clustered CIs, deterministic IPW blowup, mismatched `oracle_gate`, latent `w_v1` in Coop A, weak `MUT-R6-15`, `RECIPIENT_REQUESTED` Turn-1 & token checks, manifest loader | All 7 remediated and verified in Pass 2 |
| `LOW-01..06` | LOW | `POST_REPEAT_FAIL` tag, `RecipientConfig` freeze fields + `thinking`, `OBSERVATION`/`CAUSAL_EFFECT_ESTIMATE` contracts, 16-tok truncation, binary channel note, secondary determinism | All 6 remediated and verified in Pass 2 |

---

## 3. Mandatory Limitations Disclosed Verbatim

1. **Pre-Confirm Sequencing Gate:** `results/r6_suite_val.json` is executed prior to freezing/running `--split confirm` so `R6-05` confirms `out_of_sample_selection_used == True`, and `diagrams/generate_r6_diagrams.py` reads `r6_07_behavioral_fidelity_{split}.json`.
2. **Hermes Runtime Scope (`MUT-R6-23`):** No external `hermes` CLI binary is installed on this host (`which hermes` empty; `~/.hermes` absent). `CLAR-R6-08`/`R6-09` evaluate a detachable **Hermes-compatible live-LLM advisory harness** (`HERMES_COMPATIBLE_LIVE_LLM_HARNESS`), NOT an external `hermes` CLI deployment.
3. **Secondary-Slice Statistical Power (`R6-03`, `R6-05`):** Primary comparisons (`R6-01`, `R6-02`, `R6-04`, `R6-08/09`, `R6-10`) use `N=100` untouched tasks, whereas `R6-03` (`N=25`) and `R6-05` (`N=20` across 4 frozen models) are smaller stratified slices with wider CIs; nonsignificant contrasts are reported honestly (`MUT-R6-19`).
4. **Subtype Overlap Transparency (`25` Seen vs `75` Unseen):** Deployable advisors receive zero hand-authored `novel_principle` (strictly live `dev` traces), yet `25/100` confirmation tasks belong to subtypes also present in `dev` (`75/100` strictly unseen). Both aggregate and `seen_subtype_in_dev` / `unseen_subtype_novel` stratifications are reported verbatim.
5. **Controlled-Content Scope (`R6-03`, `R6-05`):** `R6-03` and `R6-05` hold canonical `SemanticContentObject`s $K_t$ constant across formats/recipients to isolate encoding and recipient effects, cleanly distinguished from deployable `dev`-trace retrieval (`R6-01`, `R6-02`, `R6-04`, `R6-09`, `R6-10`).
6. **`R6-07` Hardware External Utility & Top-5 Definition:** The 4-layer ridge candidate-ranking FP64 reference achieves `fp64_external_utility_ratio ~ 0.58–0.68` on normalized `[0,1]` external utility; both signed and clipped regret are reported, and `H-R6-08` evaluates `class_c_min_top1_in_top5_recall >= 0.95` alongside `top5_set_recall`.
7. **Binary Task Channel Collapse & `R6-10` Control `F` Prior:** On single-step binary pass/fail tasks, `correctness`, `completion`, and `verification` coincide with the binary verifier outcome; Control `F` uses the preregistered conservative transferred prior (`harm_penalty=2.2, lcb_z=1.1, min_precond_match=0.22, min_v_comm=0.14`).
8. **Same-Model-Family Audit Disclosure:** Both audit passes used a separate read-only agent within the same model family as the implementer, not independent human or cross-model-family review.
