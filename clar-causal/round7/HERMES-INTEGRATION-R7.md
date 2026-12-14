# Hermes Integration & Live Grayskull `e150` Agent Workflows (`CLAR-R7-09`)

**Status:** **CONTRADICTED ON SINGLE-TURN LIVE PRE-TASK BRIEFING INJECTION (`3/6` vs `4/6` unmodified)**; **HONEST HARNESS DISCLOSURE (`actual_hermes_cli_installed = false`)**  
**Implementation:** [`hermes/hermes_bridge_r7.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/hermes/hermes_bridge_r7.py), [`planner/clar_plan.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/planner/clar_plan.py), [`environments/live_agent_workflows.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/environments/live_agent_workflows.py)  
**Primary Results:** [`results/r7_live_e150_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_live_e150_confirm.json)

---

## 1. Mandatory Environment & Harness Disclosure (`MUT-R7-24`)

Inspected live via `inspect_hermes_environment_r7()`:
- `actual_hermes_cli_installed`: **`false`** (`hermes_binary_path = null`, `hermes_config_dir_exists = false`)
- `integration_category`: **`HERMES_COMPATIBLE_LIVE_LLM_HARNESS`**
- `production_config_modified`: **`false`**
- `preferred_llm_backend`: **`native_grayskull_e150_ttnn`** (`grayskull-e150-qwen3/qwen3_e150_ttnn.py`, `qwen3:4b-q4_K_M`, `bfp8`, **zero Ollama runtime**)

Per Section 21 and Section 33, we **do not claim actual Hermes CLI integration**. Instead, CLAR-Plan exposes a clean, detachable 16-method executive interface (`register_objective`, `get_objective_state`, `propose_decomposition`, `validate_goal_graph`, `propose_plan`, `evaluate_plan`, `select_next_step`, `record_action`, `record_observation`, `record_verified_outcome`, `invalidate_assumption`, `repair_plan`, `get_blockers`, `get_strategic_briefing`, `checkpoint`, `restore`) with strict authority isolation (`execute_tool()` raises `ExecutionAuthorityError`, `MUT-R7-14`).

---

## 2. Live Grayskull `e150` Executable Workflow Confirmation (`n = 6` Disjoint Confirm Tasks × 4 Arms = 24 Live Runs)

Following Audit `CRITICAL-1` & `CRITICAL-2`, all 6 confirmation workflows were strictly disjoint from `dev`/`val`, contained **zero answer spoilers** in SQLite briefings, and were verified by independent executable Python/exact-token verifiers on physical Grayskull `e150` (`4.591 GB` DRAM):

| Arm | Verified Pass Rate | Total Tokens (6 tasks) | Mean Latency (ms) | Helped / Harmed vs `A` |
|---|---:|---:|---:|---|
| **`A_unmodified_short_ctx`** | **`4/6` (`66.7%`)** | **`1,011`** | `5,864.6` | baseline |
| `B_exact_history_log` | `4/6` (`66.7%`) | `1,378` | `6,009.1` | `+0 / -0` |
| `C_selective_rag` (TF-IDF) | `4/6` (`66.7%`) | `1,283` | **`2,965.8`** | `+0 / -0` |
| **`G_clar_plan_briefing`** (unconditional pre-task SQLite briefing) | **`3/6` (`50.0%`)** | **`1,724`** | `4,968.2` | **`+0 / -1` (NET HARM)** |

---

## 3. Task-by-Task Failure & Interference Analysis (All 6 Confirm Tasks)

| Task ID | Domain | `A` Unmodified | `B` Exact History | `C` TF-IDF RAG | `G` CLAR Briefing | Diagnosis |
|---|---|---|---|---|---|---|
| `r7_cfm_swe_01` | Software Eng (stable log-softmax) | **FAIL** (`SyntaxError`) | **FAIL** (`SyntaxError`) | **FAIL** (`KeyError`) | **FAIL** (`SyntaxError`) | Qwen3 4B emitted multi-line `import numpy as np\n...` instead of a single Python expression across all arms |
| `r7_cfm_swe_02` | Software Eng (causal attention mask) | **FAIL** (`SyntaxError`) | **FAIL** (`SyntaxError`) | **FAIL** (`SyntaxError`) | **FAIL** (`SyntaxError`) | Same multi-line `import numpy as np\n...` formatting violation across all arms |
| `r7_cfm_sci_01` | Scientific Research (null superiority) | **PASS** | **PASS** | **PASS** | **PASS** | All arms emitted exact `REJECT_SUPERIORITY_KEEP_BASELINE` |
| `r7_cfm_sys_01` | Systems Troubleshooting (UMD lock) | **PASS** | **PASS** | **PASS** | **PASS** | All arms emitted exact `RUN_TT_SMI_RESET_AND_SERIALIZE` |
| **`r7_cfm_int_01`** | **Interrupted Research (lost ack)** | **PASS** | **PASS** | **PASS** | **FAIL** (`BLINDLY_RETRY_S2`) | **GENUINE PRE-TASK BRIEFING HARM!** Unmodified Qwen3 4B already answered `RECONCILE_ENV_FOR_S2_FIRST`; prepending the `+116`-token SQLite briefing anchored it into outputting `BLINDLY_RETRY_S2` |
| `r7_cfm_math_01` | Mathematical Reasoning ($I_{AB}$) | **PASS** | **PASS** | **PASS** | **PASS** | All arms computed `0.92 - 0.40 - 0.35 + 0.25 = 0.42` |

---

## 4. Crucial Scientific Lesson (Validating Round 6's Silence Principle)

This **contradicted hypothesis (`H-R7-09` single-turn live workflow arm)** is one of the most valuable results of Round 7:
1. Once Audit `CRITICAL-1` stripped answer spoilers from `G_clar_plan_briefing`, unconditional pre-task injection of a verbose (`+116` tok) SQLite strategic briefing **degraded** live Qwen3 4B accuracy (`4/6 -> 3/6`) while increasing total tokens by **`+70.5%`** (`1,011 -> 1,724`).
2. Why? Because `r7_cfm_int_01` was already solvable by unmodified Qwen3 4B from the task prompt alone, and the extra pre-task briefing text induced prompt interference / anchoring (`BLINDLY_RETRY_S2`), while `swe_01`/`swe_02` failed due to a pure formatting/syntactic habit (`import numpy as np\n...`) that generic strategic state does not address.
3. Contrast this with Section 23 (`LONG-CONTEXT-COMPARISON.md`), where the baseline **genuinely lacked the information** after context truncation (`short_ctx_no_planner`: **FAIL**) and `short_ctx_clar_plan_briefing` turned **FAIL -> PASS** at `199` tokens (`2.65s`, `137.75 J`)!
4. **Operational Design Rule:** Never inject CLAR-Plan strategic briefings unconditionally before single-turn tasks where the prompt is already self-contained. Inject concise briefings **only after genuine context loss (session restart), verified failure, or irreversible-hazard gating**.
