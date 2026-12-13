# CLAR-Causal Round 4 — Typed Semantic Operator Contracts (`OPERATOR-CONTRACTS`)

## 1. Why Tensor Shapes Alone Are Insufficient
Standard deep-learning interfaces check only tensor shapes and dtypes (`float32 [N, D]`). In causal learning, five catastrophic silent failures pass every shape check:
1. Passing an **`OBSERVATIONAL_CORR`** slope where an **`INTERVENTIONAL_EFFECT`** is required (silently attributing confounded correlation to causal action).
2. Dropping uncertainty when passing a **`POSTERIOR_DIST`** into a **`POINT_ESTIMATE`** consumer (`MUT-R4-08`).
3. Treating a unit-normalized **`UNIT_DIRECTION`** vector (`||x'|| = 1`) as a **`PHYSICAL_MAGNITUDE`**.
4. Interpreting an unaligned **`RAW_LATENT`** coordinate as an **`IDENTIFIED_MECHANISM`**.
5. Consuming a raw **`ELIGIBILITY_TRACE`** as **`VERIFIED_CAUSAL_CREDIT`**.

## 2. Formal Contract Specification (`operators/semantic_contracts_r4.py`)
Every computational operator declares $\mathcal C_i = (D_i, R_i, P_i, Q_i, I_i)$ (`OperatorContract`) and exchanges `SemanticTensor` objects carrying `(data, kind: SemanticKind, dims, units, precision, uncertainty, provenance, t_env_s)`. Composition `compose_operators(O_1, O_2)` enforces statically at composition time that $R_1 \in D_2$ and dynamically at runtime that postconditions hold — raising `SemanticContractError` before invalid numbers can ever propagate (`MUT-R4-14`).

## 3. Declared Core Operator Library ($\mathbb O$)
| Operator ID | Domain $D_i$ | Range $R_i$ | Precision | Complexity |
|---|---|---|---|---|
| `OP_UNIT_NORM` | `RAW_OBSERVATION` | `UNIT_DIRECTION` | `fp64` | $O(ND)$ |
| `OP_OBS_CORR` | `RAW_OBSERVATION` | `OBSERVATIONAL_CORR` | `fp64` | $O(ND^2)$ |
| `OP_DO_ESTIMATOR` | `RAW_OBSERVATION` | `INTERVENTIONAL_EFFECT` | `fp64` | $O(ND^2)$ |
| `OP_BAYES_RIDGE` | `RAW_OBSERVATION` | `POSTERIOR_DIST` *(uncertainty required!)* | `fp64` | $O(ND^2 + D^3)$ |
| `OP_POSTERIOR_MEAN` | `POSTERIOR_DIST` | `POINT_ESTIMATE` *(explicit declared collapse)* | `fp64` | $O(D)$ |
| `OP_HERMITE_SPARSE` | `RAW_OBSERVATION` | `INTERACTION_SUPPORT` | `fp64` | $O(N\binom{K}{2} + N\binom{K}{3})$ |
| `OP_RETRO_LEDGER_QUERY` | `RAW_OBSERVATION` | `RETROSPECTIVE_SALIENCE` | `fp64` | $O(NTD)$ |
| `OP_VERIFIED_CREDIT` | `INTERVENTIONAL_EFFECT` | `VERIFIED_CAUSAL_CREDIT` | `fp64` | $O(ND)$ |
