# Callosum Interface Contract v2.0 (`INTERFACE-CONTRACT-R2`)

Extends Round 1 Callosum `v1.0.0` (`clar-causal/INTERFACE-CONTRACT.md`) with four mandatory Round 2 additions:

1. **Seven-Clock Provenance (`CR2-01`):** Every envelope carries `ClockBundleR2(t_hw_us, t_int_s, t_env_s, t_comm_s, n_mem, n_plast, n_out)` with `math.isfinite()` and monotonicity enforcement.
2. **Asynchronous Snapshot & Staleness Semantics (`CR2-11`):** For `e150` (online) $\leftrightarrow$ `e75` (async counterfactual worker), envelopes add `ASYNC_SNAPSHOT` and `ASYNC_PROPOSAL` carrying:
   - `snapshot_id: int` (monotonic version counter)
   - `source_t_env_s: float`
   - `staleness_steps: int` (`current_step - snapshot_step >= 0`)
   - `queue_depth: int` (bounded ring buffer, never unbounded backlog)
   - Non-blocking guarantee: `e150` online path NEVER blocks waiting on `e75`!
3. **Full Memory Accounting Metadata (`CR2-05`):** Every `ASSOCIATIVE_RESULT` or `LEDGER_QUERY_RESULT` must declare `neural_state_bytes`, `external_ledger_bytes`, and `total_persistent_bytes == neural_state_bytes + external_ledger_bytes` (mutation-tested by `MUT-R2-09`).
4. **Expanded Exclusion Attestation (`MUT-R2-01..03`, `MUT-R2-08`):** Online envelopes MUST attest exclusion of `("future_outcomes", "hidden_confounders_U", "oracle_dag", "hidden_mech_ids", "true_changepoint", "privileged_int_targets")`, and any payload key matching forbidden substrings raises `PermissionError` immediately!
