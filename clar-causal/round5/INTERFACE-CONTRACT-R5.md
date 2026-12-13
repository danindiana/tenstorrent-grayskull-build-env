# CLAR-Causal Round 5 — Typed Interface Contract (`Callosum-R5`)

This contract defines the typed boundaries between (1) `CLAR-Minimal` internal state components, (2) typed computational operators, (3) cross-substrate meta-policy transplantation, (4) live Tenstorrent Grayskull hardware execution, and (5) the detachable zero-execution-authority Hermes advisor API.

---

## 1. Ten Mandatory State-Intervention Operators (`minimal/clar_minimal.py`)

Every operator MUST take a `CLARMinimalState` and return a deep-isolated state whose non-target components preserve bit-exact SHA-256 digests:

| Operator | Mutated Component(s) | Guaranteed Invariant Component(s) |
|---|---|---|
| `FREEZE_TASK_STATE(state)` | Sets `task_frozen = True` | $\theta, \psi, \mathcal E, O, \mathcal G, \mathcal I^*, \mathcal B$ |
| `FREEZE_META_STATE(state)` | Sets `meta_frozen = True` | $\theta, \psi, \mathcal E, O, \mathcal G, \mathcal I^*, \mathcal B$ |
| `RESET_TASK_STATE(state)` | Reinitializes $\theta \leftarrow \theta_0$, clears cached task reps | $\psi, \mathcal E, O, \mathcal G, \mathcal I^*, \mathcal B$ |
| `RESET_META_STATE(state)` | Reinitializes $\psi \leftarrow \psi_0$ | $\theta, \mathcal E, O, \mathcal G, \mathcal I^*, \mathcal B$ |
| `TRANSPLANT_META_STATE(dst, src)` | Copies $\psi_{\mathrm{src}}$ into `dst` AFTER validating contract | `dst` $\theta, \mathcal E, O, \mathcal G, \mathcal I^*, \mathcal B$ |
| `TRANSPLANT_TASK_STATE(dst, src)` | Copies $\theta_{\mathrm{src}}$ into `dst` AFTER validating dim contract | `dst` $\psi, \mathcal E, O, \mathcal G, \mathcal I^*, \mathcal B$ |
| `CLEAR_LEDGER(state)` | Sets $\mathcal E \leftarrow \varnothing$ | $\theta, \psi, O, \mathcal G, \mathcal I^*, \mathcal B$ |
| `RESTORE_LEDGER(state, ledger)` | Restores deep-copied $\mathcal E$ snapshot | $\theta, \psi, O, \mathcal G, \mathcal I^*, \mathcal B$ |
| `RESET_OPTIMIZER(state)` | Reinitializes $O \leftarrow O_0$ | $\theta, \psi, \mathcal E, \mathcal G, \mathcal I^*, \mathcal B$ |
| `TRANSPLANT_OPTIMIZER(dst, src)` | Copies $O_{\mathrm{src}}$ into `dst` | `dst` $\theta, \psi, \mathcal E, \mathcal G, \mathcal I^*, \mathcal B$ |

---

## 2. Typed Meta-Policy Compatibility Contract (`CR5-09`)

```python
@dataclass(frozen=True)
class MetaPolicyContract:
    schema_version: str            # e.g. "clar-r5-meta-v1"
    operator_space: tuple[str, ...] # supported operators / solvers
    dimension_invariant: bool      # True iff psi contains zero dim-bound weights
    expected_dim: int | None       # None if dimension_invariant else fixed int
    learning_level: int            # 0..4
```

`TRANSPLANT_META_STATE(dst, src)` MUST reject (raise `ContractCompatibilityError`) whenever:
- `src.contract.schema_version != dst.contract.schema_version`, OR
- `not set(src.contract.operator_space).issubset(set(dst.contract.operator_space))`, OR
- `not src.contract.dimension_invariant and src.contract.expected_dim != dst.contract.expected_dim`.

---

## 3. Detachable Hermes Advisor Interface (`hermes/live_hermes_agent.py`, `CR5-14`)

The advisor is strictly **advisory and detachable** (zero execution authority; agent executes normally when advisor is detached or returns `ABSTAIN`):

### Required 12 Methods
1. `record_event(event: dict) -> str`
2. `record_action(action: dict) -> str`
3. `record_outcome(outcome: dict) -> None`
4. `query_relevant_history(context: dict, top_k: int = 3) -> list[dict]`
5. `estimate_action_credit(action_id: str, context: dict) -> dict[str, float]`
6. `estimate_procedure_credit(proc_id: str, context: dict) -> dict[str, float]`
7. `estimate_uncertainty(context: dict) -> dict[str, float]`
8. `propose_advice(context: dict) -> Advice`
9. `record_advice_disposition(advice_id: str, accepted: bool, executed_outcome: dict) -> None`
10. `update_learning_state(feedback: dict) -> dict`
11. `export_state() -> dict`
12. `restore_state(payload: dict) -> None`

### Required 12-Field Structured `Advice` Record
```python
@dataclass(frozen=True)
class Advice:
    advice_id: str
    recommendation_type: str        # "PROCEDURE" | "WARNING" | "VERIFICATION_CHECK" | "ABSTAIN"
    recommended_action: str         # concise natural-language or structured check
    expected_objective_effects: dict[str, float]  # multidimensional, NEVER flattened scalar
    uncertainty_bounds: dict[str, tuple[float, float]]
    supporting_event_ids: tuple[str, ...]
    applicable_preconditions: tuple[str, ...]
    failure_modes: tuple[str, ...]
    estimated_cost: dict[str, float]  # {"prompt_tokens": ..., "latency_ms": ...}
    provenance: str                 # e.g. "clar_minimal_v5:proc_library" | "ledger_exact"
    abstain_flag: bool
    abstain_reason: str
```

### Forbidden Actions
- Calling any shell/Python/file-write tool from inside `CLARMinimalAdvisor` MUST be impossible (no tool handle exists; explicit `execute_tool()` sentinel raises `PermissionError`).
- Returning unbilled prompt text is prohibited: every character injected into the live LLM prompt is verified against Ollama's `prompt_eval_count`.

---

## 4. Hardware `AsyncSnapshotGuard` Contract (`hardware/resident_grayskull_r5.py`)

When `e150` (fast online inference) and `e75` (asynchronous counterfactual/credit worker) overlap via dual-process execution, every `e75 -> e150` update carries `(epoch_id, snapshot_hash, max_staleness)`. If `current_epoch - update.epoch_id > max_staleness`, `AsyncSnapshotGuard` rejects the stale update and increments `stale_rejected_count` (`MUT-R5-21`).
