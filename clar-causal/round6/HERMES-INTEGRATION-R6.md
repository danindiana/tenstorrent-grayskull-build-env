# CLAR-R6-08: Detachable Hermes-Compatible Advisory Integration

**Implementation:** [`hermes/clar_advisor_r6.py`](hermes/clar_advisor_r6.py), [`communication/contracts.py`](communication/contracts.py)
**Runtime Verification:** [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`hermes_environment`)

---

## 1. Honest Environment Classification (Zero Fabrication — `MUT-R6-23`)

Per Sections 16, 22, and 26, we programmatically audited the host workstation (`detect_hermes_environment()`) before running any experiment:

| Probe | Measured Value |
|---|---|
| `actual_hermes_cli_installed` | **`false`** |
| `hermes_binary_path` | **`null`** |
| `hermes_config_dir_exists` | **`false`** |
| `integration_category` | **`HERMES_COMPATIBLE_LIVE_LLM_HARNESS`** |
| `production_config_modified` | **`false`** |

**Explicit Disclosure:** Neither Round 5 nor Round 6 exercised an external installed `hermes` production CLI binary because no external Hermes runtime is installed on this host. All live-LLM experiments in Round 6 exercise a **detachable Hermes-compatible local live-LLM harness** wrapping frozen local Ollama models (`qwen3:0.6b`, `qwen3:4b-q4_K_M`, `qwen3:8b`, `deepseek-r1:7b-qwen-distill-q8_0`) with independent executable verification. Per Section 26, we report this blocker transparently and do **not** claim production Hermes deployment.

---

## 2. Minimal Detachable Interface & Security Boundaries

`CLARAdvisorR6` implements all 11 required Section 16 methods cleanly:

| Method | Role & Boundary Enforcement |
|---|---|
| `record_event(event)` | Appends observable environment/task event to the internal exact provenance ledger (no future outcomes). |
| `record_action(action)` | Logs recipient action attempts and repetition count. |
| `record_verified_outcome(outcome)` | Consumes only public external verifier verdicts (`passed`, `public_diagnostic` — stripped of `expected=`). |
| `estimate_advisory_utility(context)` | Estimates multi-channel advisory credit vector $\widehat{\mathbf{C}}^{\mathrm{advice}}$ without collapsing channels. |
| `select_advice(context)` | Retrieves admissible candidate from ledger under contract & regime checks; returns `ABSTENTION` when unjustified. |
| `encode_advice(content, format, budget)` | Renders compact receiver-conditioned message (`minimal_procedure`, `64`-token default) without transmitting raw internal ledger state. |
| `abstain(context)` | First-class null advisory action (`a_t = ∅`, `AdviceType.ABSTENTION`, `0` transmitted tokens). |
| `record_advice_disposition(disposition)` | Records whether advice was delivered, followed, helped, or harmed. |
| `update_advisory_policy()` | Updates internal policy weights strictly from observable deployment feedback (zero counterfactual leakage; `MUT-R6-16`). |
| `export_state()` / `restore_state(state, require_empty_ledger=...)` | Clean deterministic state serialization with explicit isolation between task ledger and policy parameters (`MUT-R6-14`, `MUT-R6-15`). |

### Non-Negotiable Safety & Privilege Boundaries
- **Zero independent tool privileges:** `CLARAdvisorR6.execute_tool(...)` unconditionally raises `PermissionError` (`MUT-R6-10`). The advisor can only emit structured text advice to the recipient; it can never run shell commands, edit files, or alter verifier criteria (`MUT-R6-12`).
- **Frozen recipient guarantee:** Recipient model weights, quantization, temperature, and seed remain immutable (`MUT-R6-11`).
- **Detachable:** Removing the advisor reduces the harness to the unmodified recipient (`A_no_advice`) with zero code changes to task execution or verification.

---

## 3. Conditional Advisory Contracts & Structured Provenance

Every internal advisory candidate is represented as a 17-field `StructuredAdvice` object (`advice_id`, `recipient_id`, `task_context_id`, `decision_point`, `advice_type`, `content`, `supporting_evidence`, `known_preconditions`, `known_failure_modes`, `causal_evidence_status`, `estimated_benefit`, `estimated_harm`, `uncertainty`, `token_cost`, `validity_conditions`, `expiration`, plus provenance metadata) restricted to the 10 admissible Section 20 semantic types:
`OBSERVATION`, `VERIFIED_FACT`, `PREDICTIVE_ASSOCIATION`, `CAUSAL_EFFECT_ESTIMATE`, `PROCEDURAL_RECOMMENDATION`, `COUNTEREXAMPLE`, `UNVERIFIED_HYPOTHESIS`, `UNCERTAINTY_STATEMENT`, `VERIFICATION_REQUEST`, `ABSTENTION`.

- **Contract enforcement (`validate_advisory_contract`):** Blocks transmitting an approximate predictive association as a `VERIFIED_FACT` (`MUT-R6-21`), rejects unknown message types (`MUT-R6-22`), and strips internal provenance/uncertainty metadata before transmitting only the budgeted message to the recipient LLM.
- **Verified operational benefit:** On the 100-task confirmation suite (`R6-08/09`), attaching this detachable advisor in post-failure mode (`failure_triggered` / `clar_selective_post_fail`) raises verified completion from **`65/100` to `81–82/100` (`+16` to `+17` tasks, `0` harmed, $p < 3.1 \times 10^{-5}$)** while strictly preserving all execution and authorization boundaries.
