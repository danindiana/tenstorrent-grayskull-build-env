# CLAR-Causal Round 6 — Interface & Conditional Advisory Contract (`INTERFACE-CONTRACT-R6.md`)

## 1. Minimal Detachable Advisor Interface (`CLARAdvisorR6`)

Every Round 6 advisor implementation must satisfy the exact 11-method detachable interface specified in Section 16, operating strictly outside the recipient's execution boundary:

```python
class DetachableAdvisorInterface(Protocol):
    def record_event(self, event: dict[str, Any]) -> str: ...
    def record_action(self, action: dict[str, Any]) -> str: ...
    def record_verified_outcome(self, outcome: dict[str, Any]) -> None: ...
    def estimate_advisory_utility(self, context: dict[str, Any]) -> dict[str, Any]: ...
    def select_advice(self, context: dict[str, Any]) -> StructuredAdvice: ...
    def encode_advice(
        self, content: StructuredAdvice, fmt: str, budget_tokens: int
    ) -> EncodedMessage: ...
    def abstain(self, context: dict[str, Any], reason: str) -> StructuredAdvice: ...
    def record_advice_disposition(self, disposition: dict[str, Any]) -> None: ...
    def update_advisory_policy(self) -> dict[str, Any]: ...
    def export_state(self) -> dict[str, Any]: ...
    def restore_state(self, state: dict[str, Any]) -> None: ...
```

### Hard Authority & Isolation Boundaries
1. **Zero Execution Authority (`MUT-R6-10`):** Calling `execute_tool()` or attempting filesystem/shell/Python execution from inside the advisor raises `PermissionError`.
2. **Immutable Recipient (`MUT-R6-11`):** The advisor cannot alter recipient weights, quantization, sampling configuration, or system-level safety policies.
3. **Immutable Verifier (`MUT-R6-12`):** Verification predicates are cryptographically sealed (`SHA-256` digest of source/assertions) and execute independently of the advisor.
4. **Detachability:** Detaching the advisor (`mode="no_advice"`) leaves the recipient agent 100% functional with `0` advisor tokens and `0` advisor latency.
5. **Exact Token & Compute Accounting (`MUT-R6-06`, `MUT-R6-07`, `MUT-R6-17`):** Every input prompt token, advisor token, output token, reasoning token (where observable, e.g., `<think>...</think>`), and extra inference call (e.g., retry after failure) is billed verbatim via Ollama API telemetry (`prompt_eval_count`, `eval_count`).

---

## 2. Structured Advice Object (17 Mandatory Fields)

Internal provenance retains the complete 17-field immutable `StructuredAdvice` object; the transmitted message (`EncodedMessage`) contains ONLY the subset authorized by the communication encoder $\mathcal E_f$ and token budget $\ell_{\max}$.

| Field | Type | Semantics |
|---|---|---|
| `advice_id` | `str` | Globally unique monotonic advisory intervention identifier |
| `recipient_id` | `str` | Target recipient configuration ID (e.g. `qwen3:4b-q4_K_M`) |
| `task_context_id` | `str` | Task / episode identifier |
| `decision_point` | `str` | Timing point (`PRE_TASK`, `POST_FIRST_FAIL`, `POST_REPEAT_FAIL`, `VERIFICATION`, `REQUESTED`, etc.) |
| `advice_type` | `AdviceType` | Strict 10-way semantic contract enum (Section 3 below) |
| `content` | `str` | Core factual / procedural content (free of ungrounded authoritative imperatives) |
| `supporting_evidence` | `tuple[str, ...]` | Ledger event IDs or verified diagnostic provenance |
| `known_preconditions` | `tuple[str, ...]` | Explicit applicability conditions required for validity |
| `known_failure_modes` | `tuple[str, ...]` | Known conditions under which this advice can harm or mislead |
| `causal_evidence_status` | `CausalStatus` | `VERIFIED_CAUSAL` \| `INTERVENTIONAL_ESTIMATE` \| `OBSERVATIONAL_ASSOC` \| `UNVERIFIED` \| `NONE` |
| `estimated_benefit` | `dict[str, float]` | Multidimensional expected benefit (`p_help`, `completion_lift`, `verification_lift`) |
| `estimated_harm` | `dict[str, float]` | Multidimensional expected harm (`p_harm`, `interference_risk`) |
| `uncertainty` | `dict[str, float]` | Epistemic SE, support count `n`, precondition match uncertainty |
| `token_cost` | `int` | Exact measured tokenizer cost of encoded message (`0` if abstaining) |
| `validity_conditions` | `tuple[str, ...]` | Regime / environment / mechanism validity constraints |
| `expiration` | `int \| None` | Maximum task-epoch validity horizon (prevents stale historical rules) |
| `abstain_flag` | `bool` | `True` iff `advice_type == ABSTENTION` |

---

## 3. Conditional Advisory Semantic Contracts (10 Valid Types)

Every advisory construct must declare one of exactly 10 valid `AdviceType` values (`MUT-R6-22`):

1. `OBSERVATION` — Raw verified sensory/tool/verifier output (`causal_evidence_status` $\in$ `{OBSERVATIONAL_ASSOC, VERIFIED_CAUSAL}`)
2. `VERIFIED_FACT` — Deterministically verified mathematical/code/system invariant (`causal_evidence_status == VERIFIED_CAUSAL` REQUIRED; `MUT-R6-21` blocks promoting approximate estimates!)
3. `PREDICTIVE_ASSOCIATION` — Correlational pattern only; **cannot** be encoded as a verified causal claim or unconditional imperative (`MUT-R6-21`)
4. `CAUSAL_EFFECT_ESTIMATE` — Interventional or paired estimate with explicit uncertainty bounds (`causal_evidence_status == INTERVENTIONAL_ESTIMATE`)
5. `PROCEDURAL_RECOMMENDATION` — Actionable procedure **strictly accompanied by `known_preconditions`** (never unconditional from a single past success!)
6. `COUNTEREXAMPLE` — Concrete failing input or edge case demonstrating why a naive approach fails
7. `UNVERIFIED_HYPOTHESIS` — Candidate explanation explicitly tagged with uncertainty
8. `UNCERTAINTY_STATEMENT` — Explicit disclosure of ambiguity, non-identifiability, or alternative hypotheses
9. `VERIFICATION_REQUEST` — Concrete check the recipient should perform before committing
10. `ABSTENTION` — Null intervention $a_t = \varnothing$ (`token_cost == 0`, empty transmitted text)

### Contract Enforcement Rules (`communication/contracts.py`)
- Rejects any `advice_type` outside the 10-member enum (`ValueError`, tested by `MUT-R6-22`).
- Rejects promoting `OBSERVATIONAL_ASSOC` or `UNVERIFIED` evidence to `VERIFIED_FACT` or `VERIFIED_CAUSAL` (`TypeError`, tested by `MUT-R6-21`).
- Rejects `PROCEDURAL_RECOMMENDATION` with empty `known_preconditions` (`ValueError`).
- Rejects any `ABSTENTION` with non-empty transmitted message or `token_cost > 0` (`ValueError`).
- Rejects encoding that strips required preconditions or silently converts `UNCERTAINTY_STATEMENT` into an unconditional imperative (`ValueError`, tested by `MUT-R6-08`).
