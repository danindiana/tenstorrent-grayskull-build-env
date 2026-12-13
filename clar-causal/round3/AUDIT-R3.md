# CLAR-Causal Round 3 — Independent Separate-Context Adversarial Audit (`AUDIT-R3`)

**Audit Architecture:** Three-pass separate-context adversarial code, specification, and artifact audit conducted by an independent read-only `research` subagent (`Round 3 Adversarial Auditor`) prior to freezing `protocols/protocol_r3_confirm.json`.
**Final Pre-Confirmation Disposition:** **`PASS_WITH_LIMITATIONS`**
**Open `CRITICAL` Defects:** `0` (`3/3` resolved)
**Open `HIGH` Defects:** `0` (`10/10` resolved, including 1 regression caught in Pass 2 and resolved in Pass 3)
**Open `MEDIUM` Defects:** `0` (`6/6` resolved or explicitly declared as validity boundaries)
**Confirmation Lock Status at Signoff:** **INTACT & UNTOUCHED** — `protocols/protocol_r3_confirm.json` did not exist during any audit pass; `[39001..39005]`, `G_confirm_0..4`, and held-out Hermes families `F09..F12` were strictly excluded from all pre-freeze `dev`/`val` runs; zero edits to Round 1 or Round 2 files; zero privacy leaks.

---

## 1. Chronological Audit Trail

1. **Pass 1 (Initial Pre-Freeze Audit):** Auditor inspected all 14 mandatory dimensions across code, specs, tests, hardware JSONs, and `dev`/`val` outputs. Issued **`HOLD`** citing **3 `CRITICAL`** (`CRIT-01..03`), **9 `HIGH`** (`HIGH-01..09`), **6 `MEDIUM`** (`MED-01..06`), and **3 `LOW`** defects.
2. **Remediation Wave 1:** Fixed all 3 `CRITICAL`, 9 `HIGH`, and 6 `MEDIUM` defects across 13 files; re-ran live Grayskull `R3-08`, `32/32` Round 3 pytest tests (including 8/8 Round 2 regression corpus + 18 behavioral mutations), and `--split dev` / `--split val`.
3. **Pass 2 (Re-Audit Verification):** Auditor verified **3/3 `CRITICAL`** and **9/9 original `HIGH`** defects resolved, and caught **1 newly introduced `HIGH` ablation regression (`HIGH-NEW-01`)** in `baselines/strong_competitors.py` (`use_ledger=False` was a no-op inside `PersistentCLAR.learn_delayed` and `-HighOrderTerms` filtered outer dict keys instead of `["terms"]`). Maintained **`HOLD`** strictly pending `HIGH-NEW-01`.
4. **Remediation Wave 2:** Implemented genuine bounded exponential eligibility trace decay (`exp(-ages / 8.0)`) for `use_ledger=False` inside `PersistentCLAR.learn_delayed` & `eval_delayed`, fixed `-HighOrderTerms` to preserve `"intercept"` and order-1 terms, aligned remaining `MUT-R3-*` table references, and re-ran `32/32` pytest + `dev` (`minus_exact_ledger_delayed_mae = 3.2179` vs `0.0406`) + `val` (`2.9180` vs `0.0373`).
5. **Pass 3 (Final Gate Clearance):** Auditor verified `HIGH-NEW-01` resolved in source and freshly timestamped `dev`/`val` JSONs, confirmed `0` open `CRITICAL`/`HIGH` defects, and cleared **`PASS_WITH_LIMITATIONS`** for `protocol_r3_confirm.json` freeze.

---

## 2. Complete Defect Resolution Ledger (19 Audited Findings)

| ID | Severity | Location | Finding Summary | Resolution & Verified Outcome |
|---|---|---|---|---|
| **CRIT-01** | CRITICAL | `hermes/persistent_hermes_r3.py` | Hand-coded `causal_signature` leaked one-hot `true_causal_action` into `feat[:4]` and was hard-sliced by CLAR/ConvCausal. | **RESOLVED:** Deleted `causal_signature` entirely; built genuine `ast.parse` + live sandboxed failing-reproducer exception extractor; identical 11-dim `feat` fed to all 9 advisors with zero hard-slicing. |
| **CRIT-02** | CRITICAL | `hybrid-learning/two_timescale.py` | 8× replay batch (`192` vs `24`) undercounted FLOPs by 8×; `Hybrid_Distillation` lacked a separate teacher; `Hybrid_Every256` fired at `% 240`. | **RESOLVED:** Strict sample-weighted FLOP accounting (`B*1.0` local, `B*2.5` full BPTT, `B*(1+1.5*K/T)` trunc BPTT) with matched `B=24` replay; genuine separate `Ws_teacher` distillation; `260`-step stream so `Every256` genuinely fires. |
| **CRIT-03** | CRITICAL | `integrated/persistent_clar.py` | Artificial `perturb_shared=0.15` noise drove `J_clar`; `kappa_disc_rev` mislabeled as `kappa_disc_del`; `eval_spurious_robust` branched on `if self.mode != "monolithic_obs"`. | **RESOLVED:** Removed `perturb_shared` (real `Q0 -> Q1` `discovery_obs_shift` drives `J[4,0]`); honestly separated `kappa_disc_rev` and `kappa_disc_del`; removed all `if self.mode` branching in `eval_spurious_robust`. |
| **HIGH-01** | HIGH | `hermes/persistent_hermes_r3.py` | `action 5` abstention granted free `completed=True`; constant `spurious_flag` collinear with bias broke `A07`; `A07` lacked windowing; telemetry unused. | **RESOLVED:** `action 5` marks `completed=False, verified_correct=False, abstained=True`; noisy `spurious_flag` breaks collinearity; `A07` uses discounted windowed covariance (`gamma=0.90`); real `r3_08` latency ratio parameterizes `empirical_verify_cost_mult`. |
| **HIGH-02** | HIGH | `interfaces/semantic_contracts.py` | `I09` peeked at oracle `drift_type == "nonlinear_warp"`; 4 literal duplicate strategies (`I01==I02`, `I03==I04`, `I06==I07`, `I09==I10`); `I06/I07` bypassed frozen `W_G`. | **RESOLVED:** Removed `drift_type` peek (blind 36/12 calibration split selector); implemented 10 genuinely distinct strategies; routed `I06/I07` through frozen `W_G`; genuine version state machine in `I10`. |
| **HIGH-03** | HIGH | `integrated/persistent_trajectory.py` | Pre-hardcoded `A0*A2` column; vacuous Regime 2 identical to R1; flat-scalar EWC; did not instantiate `PersistentCLAR`. | **RESOLVED:** Exposed all 4 unknown Walsh candidates `[A0A1, A0A2, A1A2, A0A1A2]`; injected genuine Regime-2 confounder `U_r2`; empirical diagonal Fisher in EWC; backed by `PersistentCLAR` + `apply_dormancy` in R9. |
| **HIGH-04** | HIGH | `environments/unified_env.py` | Generated mediation/DAG edges & `Q1` were unused; i.i.d. latents & hardcoded spurious/revision weights across `graph_id`. | **RESOLVED:** Procedural sparse DAG `B_dag` + random topological order simulated via `_simulate_dag_samples` (severing incoming edges under `do`); `Q1` used in `discovery_obs_shift`; procedural `W_main`, `w_sp_act/conf`, `w_ctx_rev`. |
| **HIGH-05** | HIGH | `hardware/grayskull_r3_scheduler.py` | `DUAL_ASYNC` omitted PCIe transfers; `W1_TinyExact_FP64` ran FP32; single-spike `p95` distortion. | **RESOLVED:** True `torch.float64` on `W1`; real amortized PCIe snapshot transfer every 4 iters in `DUAL_ASYNC`; separate `bf16_eligible_stream_totals` and `mixed_stream_totals`. |
| **HIGH-06** | HIGH | `baselines/strong_competitors.py` | Missing 3 promised competitors; `StandardGRU` input handicap (missing `obs_d`); dead `q_proj` in `TransformerHistorical`. | **RESOLVED:** Added `BayesianModularCausal`, `MonolithicNeuralCausal`, `ModularGlobalBPTT`; gave `StandardGRU` 16-dim `[obs_d, phi_d]` parity; removed dead `q_proj`. |
| **HIGH-07** | HIGH | `mutation-tests/test_mutations_r3.py` | Tautological `MUT-R3-13`; `MUT-R3-12` touched `F09..F12` & ignored scalarization; `MUT-R3-14` tested unused helper. | **RESOLVED:** Real online prefix-invariance vs leaky future-normalizing scorer in `MUT-R3-13`; `MUT-R3-12` uses `dev` only + `premature_scalarization_mutation`; `MUT-R3-14` exercises `PersistentCLAR.apply_dormancy`. |
| **HIGH-08** | HIGH | `protocols/seed_guard_r3.py` | Only checked `len(audit_h) == 64`, not hex format or actual `AUDIT-R3.md` SHA-256. | **RESOLVED:** Enforces `^[0-9a-f]{64}$`, `AUDIT-R3.md` existence, and exact byte-for-byte SHA-256 match, verified in `MUT-R3-18`. |
| **HIGH-09** | HIGH | `integrated/persistent_clar.py` | Partial blocklist only on 2 of 5 `learn_*` methods. | **RESOLVED:** Strict per-stage `_STAGE_ALLOWED_KEYS` allowlists on all 5 `learn_*` methods, verified in `MUT-R3-03`. |
| **HIGH-NEW-01** | HIGH | `baselines/strong_competitors.py`, `integrated/persistent_clar.py` | Pass-2 regression: `use_ledger=False` was a no-op (`0.0406 == 0.0406`); `-HighOrderTerms` wiped outer dict instead of `["terms"]`. | **RESOLVED (Pass 3 verified):** Genuine bounded exponential trace (`exp(-ages/8.0)`) for `use_ledger=False` (`3.218` dev / `2.918` val vs `0.041`/`0.037`); `["terms"]` filter preserves `"intercept"` and order-1 main effects. |
| **MED-01** | MEDIUM | `memory/delayed_credit_diag.py` | L2-norm-max initialization assumes elevated consequential-event norm. | **DECLARED VALIDITY BOUNDARY:** Leakage-free; explicitly documented in `IDENTIFIABILITY-R3.md` and `FINAL-REPORT-R3.md`. |
| **MED-02** | MEDIUM | Markdown specs & dirs | `MUT-R3-*` ID drift, `T_confirm` vs `G_confirm`, empty `discovery/` & `eligibility/`. | **RESOLVED:** Synchronized all IDs, graph prefixes (`G_confirm_0..4`), and added explicit pointer READMEs. |
| **MED-03** | MEDIUM | `interactions/sparse_discovery.py` | `B04_NeuralInteraction_MLP` under-tuned; binary Walsh scope wording. | **RESOLVED:** Tuned `64->32` GELU MLP (300 epochs mini-batch Adam); binary Walsh orthogonality scope stated explicitly in ledger. |
| **MED-04** | MEDIUM | `regression-corpus/test_r2_regression_corpus.py` | Missing `REG-06` and `REG-08` (`6/8` tests). | **RESOLVED:** Added `test_reg07_identical_comparator_duplication_caught` and `test_reg08_flag_only_mutation_rejected` (`8/8` passing). |
| **MED-05** | MEDIUM | `integrated/persistent_clar.py` | Single-episode ledger vs training replay buffer accounting. | **RESOLVED:** Explicitly reports both `online_episode_ledger_bytes` (`1960`) and `replay_buffer_bytes` (`346528`). |
| **MED-06** | MEDIUM | `hardware/grayskull_r3_scheduler.py` | `n_iters=4..8` gave noisy `p95` tail latency. | **RESOLVED:** `20–32` timed warm iterations + `4–8` untimed warmups produce clean, stable `p50`/`p95`. |

---

## 3. Declared Limitations Justifying `PASS_WITH_LIMITATIONS`

1. **Modular Subspace Isolation in `R3-02`:** Capabilities 1–4 inside `PersistentCLAR` operate on modular parameter blocks (`Delta_k = 0.0`, `kappa_disc_del = 0.0`), with genuine cross-capability coupling on `discovery -> revision` (`kappa_disc_rev > 0`, `J[4, 0] < 0` under `Q0 -> Q1`). Reported transparently as modular subspace isolation rather than fully entangled shared weights.
2. **Binary Walsh-Hadamard Validity Boundary (`R3-03`):** Exact marginal-free 3-way XOR discovery up to `K=64` relies on uniform binary interventional inputs `A in {0,1}^K`; correlated or continuous inputs are outside this estimator's guarantee.
3. **High-Norm Consequential Event Assumption (`R3-04`):** Unsupervised spectral-contrastive init (`0/20` failures) uses zero step-0 labels but assumes the consequential event carries elevated observational norm above background distractors.
4. **Honest Empirical Tensions Observed on `dev`/`val` (`R3-05`, `R3-07`, `R3-08`, `R3-09`):** `Pure_GlobalBPTT` still achieves lowest final MAE in `R3-05` (`0.075–0.091` vs `Hybrid_Every16` `0.123–0.149` at `0.65×` compute); `R3-07` recurrence recovery is `6.6–7.0` steps in the harder 12-dim space (vs `<= 5` pre-registered target, though `~10×` faster than `ContinualSGD`); `ModularGlobalBPTT` ties `IntegratedCLAR` on `R3-09` delayed credit and zero-NN `StrongLedgerCausal_ClassicalSpectral` / `BayesianModularCausal` remain strong classical competitors. All will be adjudicated strictly and honestly on confirmation.

---

## 4. Honest Blind-Spot Disclosure (Same-Model-Family & Sandbox Limitations)

1. **Same-Model-Family Correlated Blind Spots:** Although the Round 3 Adversarial Auditor ran in a strictly separate conversation context with zero shared scratchpad, both the implementing agent and auditing subagent belong to the same underlying LLM family. Consequently, correlated architectural or statistical blind spots cannot be ruled out with the same independence as an external human peer review or a cross-family formal verifier.
2. **Read-Only Auditor Sandbox:** Within the auditor's read-only sandbox, `pytest`, `run_r3_suite.py`, and live `ttnn` Grayskull kernels could not be re-executed directly; the auditor verified all source files, git diffs, cryptographic hashes, and generated JSON/NPZ artifacts statically and numerically, while `32/32` pytest executions and live Grayskull runs were executed in the workspace environment and inspected via logs and output artifacts.
