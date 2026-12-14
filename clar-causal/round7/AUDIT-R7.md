# Independent Adversarial Audit Report — CLAR-Causal Round 7 (`AUDIT-R7`)

**Auditor Subagent:** Isolated read-only context (`63b75786-3013-4a04-b436-903d76c85da9`, `research` agent)
**Pass-1 Verdict:** `HOLD` (`4 CRITICAL`, `4 HIGH`, `2 MEDIUM`, `3 LOW`)
**Pass-2 Verdict:** **`PASS_WITH_LIMITATIONS`** (all 13 Pass-1 findings verified fixed on disk; `CONFIRM_UNLOCKED = False` verified prior to protocol freeze)

---

## 1. Pass-1 Findings & Verified Disk Remediations

| ID | Severity | Finding Summary | Verified Remediation (Pass 2) |
|---|---|---|---|
| `CRITICAL-1` | CRITICAL | Verbatim answer expressions/tokens leaked in `clar_strategic_briefing`; hardcoded poisoned `rag_bad` | All briefings generated via live SQLite `CLARPlanExecutive.get_strategic_briefing()` with zero answer spoilers; real TF-IDF cosine retriever (`retrieve_top_k_from_transcript`) implemented for both Section 22 & Section 23 |
| `CRITICAL-2` | CRITICAL | `build_live_workflow_tasks("dev")` reused `confirm[:3]`; hardcoded confirm seeds `79001`/`79016` in `heterogeneous_r7.py` | Completely disjoint `dev`, `val`, and `confirm` task suites guarded by `guard_r7_split`; split-specific scenario tokens and `guard_r7_seed`-validated seeds |
| `CRITICAL-3` | CRITICAL | Hardcoded `var_i`-specific DAG adjacency & `tanh(s_{i-1}*a_{i-1})` in `LearnedSCMModel` / `AnalyticalNeuralResidualModel` | Replaced with domain-agnostic BIC-penalized forward stepwise selection over full `[all S, all A, all S_j*A_k, all tanh(S_j*A_k)]` pool; upgraded `RecurrentMLPModel` to backprop-trained MLP |
| `CRITICAL-4` | CRITICAL | Unequal training data (`confounded_observational=True` for `A/B/C`), stylized coin flips, hardcoded ms, duplicate `R7-10` controls | Identical training dataset across `A..H` (`MUT-R7-21`); removed coin-flip penalties & fake sensor accuracy boost; measured wall-clock overhead; all 7 `R7-10` controls distinct over `permuted_dynamics=True` |
| `HIGH-1` | HIGH | Hardcoded LLM latencies & board power in `hardware/heterogeneous_r7.py` | Measured live CPU executive latency, ingested verified `e150`/`e75`/`CPU` benchmark JSON timings, used live `read_tt_smi_power()`, and labeled analytical overlap projections explicitly |
| `HIGH-2` | HIGH | `CLAR-Plan` selected `goal_prob=0.0` at `D >= 128`; HTN alphabetical tie-break; missing MCTS | Depth-invariant `log_p` utility fixes `D=128/256` viability (`0.3577`/`0.1279`); HTN selects highest-reliability valid proc; added `plan_mcts_procedures` |
| `HIGH-3` | HIGH | Identical 8-proc graph across `R7-06` classes; zero-width `I_AB` CI in `R7-07` | Structurally distinct `R7-06` shocks (incl. stale postcondition invalidations verified against `true_post_shock_flags`); `R7-07` runs independent Monte Carlo Bernoulli rollouts (`M=40`/policy) |
| `HIGH-4` | HIGH | Weak / flag-only mutation tests (`MUT-R7-03, 04, 08, 20, 21, 25`) | Strengthened all 6 mutations to test permuted SCM discovery, zero answer leakage, live rollout vs SQLite digest, leave-one-out reachability, identical `training_data_digest`, and disjoint splits (`34/34` pass) |
| `MEDIUM-1/2` | MEDIUM | Incomplete `update_goal_status` auth & one-way `MUTEX`; noiseless hazard detector in `R7-05` | Enforced auth, `CONDITIONAL` check, symmetric `MUTEX`, `BEGIN IMMEDIATE` in `begin_action`; added realistic `6%` FP / `5%` miss noisy detector in `R7-05` |
| `LOW-1/2/3` | LOW | Confirm seed count mismatch; manifest scope; `seal()` `_predicates`; clean `close()` before `os._exit(0)`; registry symbol drift | Aligned 20 confirm seeds (`79001..79020`); expanded `FROZEN_MODULES` to 20 files; cleared `_predicates` & hashed state snapshot; true ungraceful `os._exit(0)` mid-WAL crash in demo; synced `CONSTRUCT-REGISTRY-R7.md` |

---

## 2. Disclosed Non-Blocking Limitations (Preserved Verbatim from Pass 2)

1. **`MEDIUM-L1` (Parametric Basis Family in `LearnedSCMModel`):** While `LearnedSCMModel` genuinely discovers sparse parents and interactions via BIC without hardcoded environment indices, its domain-agnostic candidate dictionary includes `tanh(S_j * A_k)` across all `(j, k)` pairs, matching the true environment's activation family. Classified as sparse dictionary identification rather than nonparametric function discovery.
2. **`MEDIUM-L2` (`R7-07` Backward-GOAP Cooperation Blind Spot):** `plan_goap_backward` scores `proc_B_verif` before its prerequisite `proc_A_diag` enters `chosen_set`, so pairwise `cooperation_bonuses` do not activate during backward regression (`mean_coop_planner_gain = 0.0`). Reported honestly as a planner limitation rather than claiming regression-planner cooperation lift.
3. **`MEDIUM-L3` (Integrated Benchmark Scope in `R7-08`/`R7-10`):**
   - `verified_complete` in `baselines/planning_baselines.py` depends on discrete repair, proactive hazard gating, and VoI regime selection rather than continuous `wm_mae`, so `H` ties `G` on completion while cutting `wm_mae` substantially on permuted held-out dynamics (`R7-10`).
   - `C_llm_selective_rag` uses top-1 lexical TF-IDF retrieval on a query containing `"B_1_v1"`, characterizing top-1 lexical RAG under obsolete-term overlap rather than semantic or larger-$k$ RAG.
   - Token totals in `R7-08`/`R7-10` are analytical accounting formulas, whereas live `R7-09` runs on `e150` measure exact tokenizer token counts.
4. **`LOW-L1` (Analytical Overlap Projections in `R7-HW`):** Single-card/dual-card kernels, CPU executive latency, and `tt-smi` power are measured live, while Topologies A/B/C end-to-end turn times combine those live measurements with verified `e150`/`e75`/`CPU` benchmark JSON LLM timings (explicitly labeled via `projection_type`).
5. **`LOW-L2` (Docstring / MCTS Naming):** `plan_mcts_procedures` performs stochastic rollout sampling rather than full tree-stored UCB1 expansion.
6. **Correlated Same-Model-Family Auditor Limitation:** Both Pass 1 and Pass 2 audits were conducted in an independent read-only context inspecting files directly on disk, but share the same underlying LLM model family as the authoring agent.
7. **External Hermes CLI Unavailable:** `actual_hermes_cli_installed = false`; all live integrations exercise `HERMES_COMPATIBLE_LIVE_LLM_HARNESS` natively on Grayskull `e150`.

---

## 3. Execution Chronology & Non-Scientific Post-Freeze Runtime Bugfixes

1. **Pre-confirmation freeze (post-Pass-2):** All 20 modules frozen in `protocols/implementation_manifest_r7.json`, `34/34` tests passing, `CONFIRM_UNLOCKED = False` on disk.
2. **Core confirmation (`--mode core`):** Executed once cleanly (`11.484 s`) -> `results/r7_core_confirm.json` (never modified or re-run).
3. **Live `e150` confirmation (`--mode live_e150`):** Initial launch failed before generating any outputs with `AttributeError: 'KVStrategy' object has no attribute 'mode'` in `hermes/hermes_bridge_r7.py:133` (`active_mode` attribute typo). Fixed 1 attribute name, re-froze manifest, verified `34/34` tests, and executed `--mode live_e150` once cleanly (`12m12s`) -> `results/r7_live_e150_confirm.json` (never modified or re-run).
4. **Hardware confirmation (`--mode hardware`):** Initial launch failed before opening Grayskull devices with `KeyError: 'models'` in `hardware/heterogeneous_r7.py:378` (benchmark JSON schema uses `throughput_and_power` / `e75_and_cpu_comparison`). Fixed JSON key lookup without changing any scientific logic, re-froze manifest (`manifest_sha256 = e8f547204e2abed9...`), verified `34/34` tests, and executed `--mode hardware` once cleanly -> `results/r7_hardware_topologies_confirm.json`.
