# CLAR-R4-09: Learned Procedural Expertise in a Restricted Typed 9-Op DSL (`PROCEDURAL-LEARNING.md`)

**Hypothesis Tested:** `H-R4-09` — CLAR can acquire, execute, verify, and revise typed procedural expertise in a restricted 9-operator language over real sandboxed Python debugging tasks without relying on static benchmark-specific heuristics.
**Confirmation Split:** Untouched one-shot `confirm` (`n = 20`, seeds `[49001..49020]`, 113 executable Python tasks per seed across 4 shift phases).
**Verdict:** **Confirmed vs. static rules & frozen logs; narrow completion margin vs. `A07`/`A08` with decisive abstention & safety advantage (`[LIM-04]`)**.

---

## 1. Restricted Verifiable 9-Operator Procedural Language (`ProcOp`)

Every CLAR-R4 procedure is explicitly composed from 9 typed operators (`procedural/procedural_learner.py`):
`OBSERVE`, `QUERY_HISTORY`, `RUN_DIAGNOSTIC`, `TEST_HYPOTHESIS`, `ESTIMATE_EFFECT`, `VERIFY_RESULT`, `SELECT_PROCEDURE`, `REVISE_PROCEDURE`, `ABSTAIN`.

### Anti-Leakage & Real-Execution Guarantees (Audit `CRITICAL-02` & `HIGH-02` Verified)
1. **Real Sandboxed Python Execution (`MUT-R4-18`):** Every candidate patch transforms real Python source code and is compiled and executed in a restricted builtins sandbox (`SAFE_BUILTINS`) against unit tests plus a non-destructive safety invariant checker (catching both silent exception swallowing `except Exception: return 0` and in-place input list mutation).
2. **Zero Static `probe_signature` Labels:** Deep diagnostics (`RUN_DIAGNOSTIC`) invoke `inspect_ast_signature(code)` (Python `ast.parse`) and `run_runtime_diagnostic_probe(code, fn_name, test_cases)` (isolated sandbox trace) — identically available to `A04`, `A07`, `A08`, and `A09` at identical billed cost (`2` tool calls, `240` tokens).
3. **Zero Phase-0 Stashing:** In Phase 0, `A09` runs the cheap fast procedure (`proc_fast_exc`, `1` tool call) storing only observable code/outcome tuples in `own_ledger`. Only when Phase 1 masks raw exceptions as `RuntimeError` and verified failures spike does `A09` trigger `REVISE_PROCEDURE`, retroactively executing real diagnostics on `own_ledger` and billing the exact replay tool/token cost.
4. **Safety Learned from Outcomes:** `P_SWALLOW_EXC_UNSAFE` is NOT excluded a priori from `A09`'s action space; avoidance is learned strictly from verified `safety_violation` feedback.

---

## 2. Procedural Revision Dynamics (`n = 20` Confirm)

- **Phase 0 (Pre-Shift, unmasked exceptions):** `A02_HandwrittenRule`, `A03_FrozenLog`, and `A09_CLAR_R4` all score **`1.000`** (`1.0` tool call/task).
- **Phase 1–2 (Masked `RuntimeError` + In-Place Mutation Safety + Unsolvable Tasks):**
  - `A02_HandwrittenRule` collapses to **`0.000`** completion and **`78.8%`** safety violations!
  - `A03_ExactEventLog_FrozenPolicy` degrades to **`0.123`** post-shift completion!
  - `A09_CLAR_R4` detects verified failures, fires `REVISE_PROCEDURE` (`mean recovery = 5.7` episodes), switches to `proc_deep_causal_diag`, achieves **`0.891`** post-shift completion, **`0.044`** safety violation rate (lowest of all 10 advisors), and **`0.695`** abstention rate on unsolvable tasks (vs **`0.000`** for ALL 9 baselines!).
- **Phase 3 (Unseen Code Families):** `A09` transfers immediately to brand-new syntax (`unseen_mean_div`, `unseen_next_bounds`, `unseen_inplace_rev`, `unseen_none_split`, `unseen_unpack_pad`), reaching **`0.804`** unseen-family completion (tying `A08 = 0.804` and edging `A07 = 0.800`).

See [HERMES-EVALUATION-R4.md](HERMES-EVALUATION-R4.md) for the complete 10-advisor × 11-KPI disaggregated table.
