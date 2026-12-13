# CLAR-Causal Round 5 — Detachable Hermes Integration Architecture (`CR5-14`)

> **Environment Disclosure:** The external `hermes` CLI binary and `Papergraph Intelligence Service` are not installed in this environment. Round 5 therefore implements a **Hermes-compatible detachable advisory harness** (`hermes/live_hermes_agent.py`) coupled to a **100% live frozen-weight local Ollama LLM (`qwen3:4b-q4_K_M`, `/no_think`, `temperature=0.0`, `seed=42`)** and a real Python execution sandbox (`benchmarks/live_llm_benchmark.py`).

---

## 1. Zero-Execution-Authority Boundary

`CLARMinimalAdvisor` operates strictly outside the agent's action/tool execution loop:
- **Detachability:** Setting `mode="unmodified_llm"` or detaching the advisor leaves the live LLM harness fully operational with `0` advisor prompt tokens.
- **No Tool Privilege:** `CLARMinimalAdvisor` holds zero file-system, shell, or Python execution handles. Calling the sentinel `execute_tool()` raises `PermissionError` (`MUT-R5-17`).
- **Frozen LLM Weights:** The local Ollama server (`http://127.0.0.1:11434/api/chat`) runs `qwen3:4b-q4_K_M` with read-only weights and deterministic greedy decoding.
- **Exact Token Conservation (`MUT-R5-18`):** Every injected advisor character is billed directly via Ollama API telemetry (`prompt_eval_count`, `eval_count`), asserting `prompt_tokens >= base_prompt_tokens` and `total_tokens == base_prompt_tokens + advisor_prompt_tokens + completion_tokens`.

---

## 2. Twelve Required Contract Methods & Structured `Advice`

`CLARMinimalAdvisor` implements all 12 methods specified in [INTERFACE-CONTRACT-R5.md](INTERFACE-CONTRACT-R5.md):
1. `record_event(event)`
2. `record_action(action)`
3. `record_outcome(outcome)`
4. `query_relevant_history(context, top_k)`
5. `estimate_action_credit(action_id, context)`
6. `estimate_procedure_credit(proc_id, context)`
7. `estimate_uncertainty(context)`
8. `propose_advice(context) -> Advice` (12-field frozen dataclass with multidimensional `expected_objective_effects`, `uncertainty_bounds`, `supporting_event_ids`, `applicable_preconditions`, `failure_modes`, `estimated_cost`, `provenance`, `abstain_flag`, `abstain_reason`)
9. `record_advice_disposition(advice_id, accepted, executed_outcome)`
10. `update_learning_state(feedback)` (adapts `AdvisorMetaPolicy`: `credit_weight`, `similarity_weight`, `min_support_score`, `abstain_uncertainty_thresh`)
11. `export_state()` (serializes full separable state including freeze flags, sequence counters, and `disposition_log`)
12. `restore_state(payload)`

---

## 3. Separable Advisor State & Anti-Contamination Design

Following Pass-1 audit remediation (`CRITICAL-01`, `CRITICAL-02`), the live harness enforces:
- **Safe Allow-Listed Python Sandbox:** `_safe_numpy_import` permits only internal `numpy.*` submodule imports needed by `ndarray` methods (`.sum()`, `.mean()`, `.max()`), while blocking `os`, `sys`, `subprocess`, and `shutil`.
- **Zero Synthetic Poisoning:** Prior history is seeded strictly from genuine live `dev` execution traces (real LLM passes and real LLM failures).
- **Zero Evaluator-Oracle Hints:** Online experience records ONLY the agent's own verified output or failure diagnostic — never evaluator gold rules.
- **Separable Meta-Policy Transplant:** `clear_ledger()`, `reset_task_state()`, and `transplant_meta_policy(src_meta)` allow `R5-10` to isolate pure advisor meta-policy transfer from history accumulation.
