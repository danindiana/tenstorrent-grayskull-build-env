# Callosum Typed Inter-Module Communication Contract

**Contract Version:** `1.0.0`  
**Document Status:** Stage A — Mathematical & Semantic Interface Specification (Section 10)

---

## 1. Envelope Schema (Mandatory for Every Cross-Substrate Message)

Every tensor or structured payload transmitted across the **Callosum** (between Upstream Representation/Memory substrate `S1`/`e150`, Downstream Causal Credit/Valuation substrate `S2`/`e75`, and Host Orchestrator/Hermes) MUST be wrapped in an immutable `CallosumEnvelope` enforcing all 14 mandatory metadata fields:

| Field | Type | Contract Rule |
|---|---|---|
| `msg_type` | `Enum` (11 types below) | Strict allow-list |
| `payload` | `dict[str, ndarray/Tensor]` | Named arrays; zero NaN/Inf permitted |
| `named_dims` | `dict[str, tuple[str, ...]]` | Exact semantic axis names (e.g. `("batch", "mechanism", "objective")`) |
| `units` | `dict[str, str]` | Explicit physical or statistical units (`"seconds"`, `"reward_unit"`, `"probability"`, `"dimensionless"`) |
| `dtype` | `dict[str, str]` | `"float32"`, `"float64"`, `"bfloat16"`, `"int64"` |
| `valid_ranges` | `dict[str, tuple[float, float]]` | Runtime bounds check on every send & receive |
| `temporal_meaning` | `str` | `"instantaneous_t"`, `"cumulative_0_to_t"`, `"post_episode_retrospective"`, `"counterfactual_query"` |
| `clocks` | `ClockBundle` | All 5 clocks `(t_hw_us, t_sim_s, t_env_s, n_mem, n_learn)` |
| `episode_id` | `str` + `event_id: int` | Unique provenance identifiers preventing cross-episode bleed |
| `mechanism_id` | `list[str] \| None` | Declared mechanism alignment (or `None` if unestablished) |
| `objective_id` | `list[str] \| None` | Explicit objective channel names (never silently dropped/flattened) |
| `uncertainty` | `dict[str, ndarray] \| None` | Separate `"epistemic_var"` and `"aleatoric_var"` when stochastic/estimated |
| `provenance` | `str` | Emitting module ID, git/protocol hash, device ID (`"cpu"`, `"e150"`, `"e75"`) |
| `exclusions` | `tuple[str, ...]` | **Explicit forbidden-information attestation** (e.g., `("future_outcomes", "hidden_confounders_U", "oracle_dag")`) audited by automated leakage checks |
| `intervention_semantics` | `Enum` | `"OBSERVATIONAL"`, `"INTERVENTIONAL_DO"`, `"COUNTERFACTUAL_QUERY"`, `"RETROSPECTIVE_VERIFIED"` |
| `compatibility` & `version` | `str` (`"1.0.0"`) | Strict schema version & alignment-seed compatibility check |

---

## 2. Specification of All 11 Callosum Message Constructs

| # | Message Type | Direction | Payload Shapes & Named Dims | Valid Ranges & Units | Temporal & Intervention Semantics | Mandatory Exclusions |
|---|---|---|---|---|---|---|
| 1 | `EVENT_OBSERVATION` | Env $\to$ `S1` | `obs: [B, D_obs]`, `action: [B, M]`, `dt_env: [B]` | `dt_env >= 0` (s); `obs` finite | `instantaneous_t`; `OBSERVATIONAL` or `INTERVENTIONAL_DO` | `future_outcomes`, `hidden_U`, `oracle_dag` |
| 2 | `ELIGIBILITY_STATE` | `S1` $\to$ `S2` | `elig: [B, L, M, D_e]`, `taus: [L]` | `taus > 0` (s); `elig` bounded `[-1e3, 1e3]` | `cumulative_0_to_t`; preserves mechanism axis `M` | `future_outcomes`, `hidden_U`, `oracle_dag` |
| 3 | `ASSOCIATIVE_QUERY` | `S2`/$\pi$ $\to$ `S1` | `query_key: [B, D_k]`, `context_mask: [B, M]` | `mask in [0, 1]` | `instantaneous_t`; `OBSERVATIONAL` or `COUNTERFACTUAL_QUERY` | `future_outcomes`, `hidden_U` |
| 4 | `ASSOCIATIVE_RESULT` | `S1` $\to$ `S2`/$\pi$ | `retrieved_val: [B, D_v]`, `occupancy: [B, S]`, `attn_entropy: [B]` | `occupancy in [0, 1]`, `entropy >= 0` (nats) | `instantaneous_t`; read-only (does NOT mutate `M_t`) | `future_outcomes`, `hidden_U` |
| 5 | `MECHANISM_HYPOTHESIS` | `S2` $\leftrightarrow$ Callosum | `graph_probs: [N_H]`, `adj_masks: [N_H, V, V]` | `probs in [0,1]`, `sum=1`; `adj in {0,1}` | `cumulative_0_to_t`; Bayesian posterior | `oracle_dag` |
| 6 | `COUNTERFACTUAL_QUERY` | $\pi$/Eval $\to$ `S2` | `state_repr: [B, D]`, `action_a: [B, M]`, `action_a_ref: [B, M]`, `horizon_s: [B]` | `horizon_s >= 0` (s) | `counterfactual_query`; `COUNTERFACTUAL_QUERY` | `future_outcomes`, `hidden_U`, `oracle_dag` |
| 7 | `COUNTERFACTUAL_ESTIMATE` | `S2` $\to$ $\pi$/Eval | `mean_R_a: [B, K]`, `mean_R_ref: [B, K]`, `epi_var: [B, K]`, `alea_var: [B, K]`, `ident_code: [B, K]` | `var >= 0`; `K >= 1` vector preserved | `counterfactual_query`; explicit `(a, a')` | `oracle_dag` |
| 8 | `INTERACTION_ESTIMATE` | `S2` $\to$ Callosum | `I_AB: [B, M, M, K]`, `epi_var: [B, M, M, K]`, `class_code: [B, M, M, K]` | finite; `var >= 0` | `post_episode_retrospective` or `counterfactual_query` | `oracle_dag` |
| 9 | `STRUCTURED_CREDIT` | `S2` $\to$ Callosum | `main_C1: [B, E, M, K]`, `inter_C2: [B, M, M, K]`, `epi_var: [B, E, M, K]`, `ident_code: [B, E, M, K]` | finite; `var >= 0` | `post_episode_retrospective`; `RETROSPECTIVE_VERIFIED` | `oracle_dag`; **BLOCKED from online $\pi$ of same episode** |
| 10 | `LEARNING_SIGNAL` | `S2` $\to$ `S1` | `L_signal: [B, M, K, D_e]`, `mech_mask: [B, M]` | bounded `[-1e2, 1e2]`; `mask in [0,1]` | `post_episode_retrospective`; strictly local (no autograd tape) | `oracle_dag`, `global_bptt_grad` |
| 11 | `VERIFIED_OUTCOME` | Env/Verifier $\to$ `S2` | `R_vec: [B, K]`, `verified_flag: [B]`, `intervention_flag: [B]` | `R_vec` finite; `flag in {0,1}` | `post_episode_retrospective`; `RETROSPECTIVE_VERIFIED` | **BLOCKED from online `S1`/$\pi$ before episode end** |

---

## 3. Interface Stability & Semantic Correspondence Protocol (CC-09)

A tensor crossing the Callosum does **not** automatically possess stable causal semantics across random seeds, data splits, or independent module updates. CC-09 subjects Callosum representations (`ELIGIBILITY_STATE`, `ASSOCIATIVE_RESULT`) to five distinct probes:

1. **Linear CKA** (Kornblith et al., 2019): Orthogonal-invariant pairwise Gram similarity across seeds/splits.
2. **SVCCA** (Raghu et al., 2017): Denoised subspace canonical correlation across seeds.
3. **Forbidden-Information Leakage Probe:** Trained ridge/MLP probe attempting to predict excluded variables (`hidden_confounder_U`, `future_outcome_R`) from online Callosum messages. Must stay near chance ($R^2 < 0.05$).
4. **Cross-Seed Model Stitching** (Bansal et al., 2021): Freeze `S1` (seed A) and `S2` (seed B), fit a constrained linear adapter $W_{\mathrm{stitch}}$ on training split, evaluate causal credit error on held-out split.
5. **Cross-Callosum Causal Interchange Intervention (Decisive Criterion):** Swap mechanism-$m$ slice of `ELIGIBILITY_STATE` / `ASSOCIATIVE_RESULT` from source episode $s$ into base episode $b$ at the Callosum boundary and verify whether `S2`'s counterfactual prediction commutes with $do(Z_m = Z_m(s))$! High CKA alone without passing test #5 is classified as **representational similarity only, NOT causal correspondence**.
