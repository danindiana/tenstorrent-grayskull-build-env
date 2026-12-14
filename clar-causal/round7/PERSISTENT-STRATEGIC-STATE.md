# Persistent Strategic State (`CLAR-R7-01`)

**Status:** Confirmed experimental result (`H-R7-01` **CONFIRMED**)  
**Implementation:** [`persistence/strategic_store.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/persistence/strategic_store.py), [`planner/clar_plan.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/planner/clar_plan.py), [`evaluators/immutable_verifier_r7.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/evaluators/immutable_verifier_r7.py)  
**Primary Traces:** [`results/r7_core_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_core_confirm.json), [`results/r7_e2e_demo_trace.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_e2e_demo_trace.json)

---

## 1. Architecture & Determinism Guarantees

Before introducing any learned prospective planner, Round 7 implemented a deterministic, transactional SQLite WAL-backed strategic store (`StrategicStateStore`) enforcing:

- **16-Field Goal Schema (`GoalRecord`):** `goal_id`, `parent_goal`, `authorization_reference`, `goal_predicate`, `preconditions`, `postconditions`, `dependencies`, `priority`, `resource_budget`, `deadline_if_applicable`, `verification_method`, `assumptions`, `blocking_conditions`, `status`, `evidence_references`, `revision_history`.
- **11 Explicit Lifecycle States:** `PROPOSED`, `READY`, `ACTIVE`, `BLOCKED`, `AWAITING_AUTHORIZATION`, `AWAITING_EXTERNAL_RESULT`, `COMPLETED_UNVERIFIED`, `VERIFIED`, `FAILED`, `SUPERSEDED`, `CANCELLED`.
- **9 Dependency Semantics:** `AND`, `OR`, `CONDITIONAL` (predicate-gated), `TEMPORAL`, `MUTEX` (enforced symmetrically across both directions), `SHARED_PREREQ`, `RESOURCE_CONFLICT`, `VERIFICATION`, `EXTERNAL`. Cycle insertion raises `CircularDependencyError`.
- **Verification Separation:** An LLM or planner marking a goal `COMPLETED_UNVERIFIED` can never promote it to `VERIFIED` (`UnverifiedPromotionError` / `MUT-R7-01`); promotion requires an HMAC-SHA256-signed `VerificationVerdict` from the sealed `ImmutableVerifierR7` whose state-snapshot hash matches the goal evidence.
- **Consequential Action Reconciliation:** Every consequential step acquires a SQLite `BEGIN IMMEDIATE` `IN_FLIGHT` journal row keyed by `idempotency_key` before side effects occur. After a crash or lost acknowledgement, `reconcile_in_flight()` queries actual environmental truth rather than blindly retrying (`MUT-R7-10`).
- **Seven Separate Clocks (Section 26):** `t_phys` (wall-clock), `t_env` (environmental events), `t_session` (restarts), `t_plan`, `t_learn`, `t_exec`, `t_verif`. Time-sensitive assumptions expire lazily against `t_phys`, while verified historical facts in the exact ledger never decay.

---

## 2. Untouched Confirmation Results (`R7-01_persistence`)

Across all **9** interruption, failure, authorization, and restart stress modes in `r7_core_confirm.json`:

| Mode | Passed | Verified Invariant |
|---|---|---|
| `process_termination_real_os_restart` | **PASS** | True ungraceful `os._exit(0)` mid-WAL in child PID `999304`, reconstructed cleanly in PID `999305` |
| `duplicate_observation_idempotency` | **PASS** | Duplicate observation keys absorbed with zero duplicate ledger mutations |
| `lost_acknowledgement_reconciliation` | **PASS** | Lost ack reconciled against external environment state (`RECONCILED_DONE`), `0` duplicate runs |
| `interrupted_tool_execution_no_dup` | **PASS** | `BEGIN IMMEDIATE` `IN_FLIGHT` barrier blocks concurrent/post-crash double execution |
| `missing_external_result_wait` | **PASS** | Unresolved external dependency held in `AWAITING_EXTERNAL_RESULT` without speculative completion |
| `assumption_expiry_without_fact_decay` | **PASS** | Expired assumption invalidated while verified facts remained intact in ledger |
| `unauthorized_modification_blocked` | **PASS** | Unauthorized status/goal mutations rejected (`AuthorizationError`, `MUT-R7-13`) |
| `agent_restart_sqlite_digest` | **PASS** | Bit-exact SHA-256 executive state digest (`0703f100c499bfbf...`) reconstructed across restart |
| `context_window_reset` | **PASS** | Full strategic continuity retained after 100% conversational context wipe via concise briefing |

**Summary:** `9/9` modes passed (`all_passed = true`), `0` lost verified goals, `0` duplicate consequential executions, `0` unverified-as-verified promotions.

---

## 3. Runnable 12-Stage Real OS-Crash End-to-End Trace

Executed via [`experiments/run_r7_e2e_demo.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/experiments/run_r7_e2e_demo.py) (`results/r7_e2e_demo_trace.json`):

1. **Stage 1 (`PID 999304`):** Registered `obj_ship_fix` with 5 goals (`graph_valid = true`).
2. **Stage 2:** Constructed initial plan `plan_obj_ship_fix_1`: `["p_isolate_tests", "p_legacy_patch_v1", "p_final_verify"]`.
3. **Stages 3–4:** Executed and externally verified `p_isolate_tests` (`verdict_passed = true`).
4. **Stage 5:** Encountered failure; invalidated `asm_v1_patch_valid` and marked `p_legacy_patch_v1` obsolete.
5. **Stage 6:** Causal plan repair synthesized `["p_prep_v2_schema", "p_apply_patch_v2", "p_final_verify"]`, preserving `p_isolate_tests` (`preserved_verified_count = 1`, `repeated_work_steps = 0`) and archiving the failed v1 plan (`failed_plans_preserved = 1`).
6. **Stages 7–8:** Checkpointed SQLite state (`digest = 0703f100c499bfbfcbf8985a90314aeee64e75ad7cf102e6f949203eb77a5b6d`), recorded `key_s2_schema` (`p_prep_v2_schema`) `IN_FLIGHT`, simulated external completion with lost ack, and terminated `PID 999304` ungracefully via `os._exit(0)` without calling `close()`.
7. **Stage 9 (`PID 999305`, `session = 2`):** Reopened WAL DB, reconciled `key_s2_schema -> RECONCILED_DONE`, verified `["p_isolate_tests", "p_prep_v2_schema"]` without re-execution, and emitted a **25-token** restart briefing:
   > `OBJECTIVE: obj_ship_fix (PROPOSED). VERIFIED (do not repeat): ['sg_isolate', 'sg_schema']. ACTIVE/READY: []. BLOCKERS: ['sg_verify']. INVALIDATED_ASSUMPTIONS: ['asm_v1_patch_valid']. IN_FLIGHT_RECONCILE: []. NEXT_AUTHORIZED: obj_ship_fix.`
8. **Stages 10–12:** Completed `p_apply_patch_v2` and `p_final_verify`, externally verified `obj_ship_fix -> VERIFIED`, recorded `duplicate_consequential_executions = 0`, preserved `failed_plans_preserved = 1`, and updated separate three-credit ledgers (`p_prep_v2_schema`: $C^{\text{hist}}=1.0, C^{\text{prosp}}=0.25, C^{\text{comm}}=0.35$; `p_legacy_patch_v1`: $C^{\text{hist}}=0.0, C^{\text{prosp}}=0.0, C^{\text{comm}}=-0.6$).

---

## 4. Scope & Limitations

- Verified on single-node local SQLite WAL with real POSIX child `os._exit(0)` crash; distributed multi-host crash consensus or physical power-loss fsync endurance testing was outside Round 7 scope.
- Consistent with Section 26, simulated elapsed timestamps validate lazy assumption expiry semantics, not multi-month real-world operational persistence.
