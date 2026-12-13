# CLAR-R4-07: Adaptive Mathematical Solver Selection & Typed Contracts (`SOLVER-SELECTION.md`)

**Hypothesis Tested:** `H-R4-06` — CLAR can select among 5 independently specified mathematical and neural solvers (`O1_LinearRidge`, `O2_BayesianConjugate`, `O3_SparseHermitePoly`, `O4_MLP_Residual`, `O5_ChangePointAdaptive`) using strictly observable task meta-features and enforced typed operator contracts (`CR4-07`, `CR4-08`, `CR4-09`).
**Confirmation Split:** Untouched one-shot `confirm` (`n = 20`, seeds `[49001..49020]`).
**Verdict:** **Partially confirmed experimental result (with Limitation `[LIM-03]`)**.

---

## 1. Confirmation Results (`n = 20`, 25 Unseen Tasks per Seed)

`S8_CLAR_LearnedSolverSelector` is a genuine **1-arm online contextual bandit** (`CR4-08`) trained on 75 tasks receiving ONLY the single chosen solver's observed error (zero hidden solver/family IDs, verified by `MUT-R4-03`/`MUT-R4-10`), exporting multidimensional `CR4-09` solver causal credit (`acc_credit`, `cost_credit`), and routing actual `_run_typed_solver` outputs through `TypedOperator` + `compose_operators`.

| Selector | Mean MSE | Regret vs Oracle (Mean ± SD) | Median Regret | Oracle Match Acc | Mean FLOP Cost |
|---|---:|---:|---:|---:|---:|
| `Fixed_O1_LinearRidge` | `3.4315` | `3.2110 ± 0.7037` | `3.2114` | `28.2%` | `1.00` |
| `Fixed_O2_BayesianConjugate` | `3.3548` | `3.1343 ± 0.7048` | `3.1542` | `12.0%` | `1.50` |
| `Fixed_O3_SparseHermitePoly` | `2.6798` | `2.4593 ± 0.7554` | `2.1884` | `20.0%` | `3.00` |
| `Fixed_O4_MLP_Residual` | `3.3811` | `3.1605 ± 1.2713` | `3.3041` | `22.4%` | `8.00` |
| `Fixed_O5_ChangePointAdaptive` | `3.8172` | `3.5967 ± 1.4433` | `3.3653` | `17.4%` | `2.50` |
| `S6_RandomPortfolio` | `3.3126` | `3.0921 ± 1.0090` | `2.7918` | `19.6%` | `3.20` |
| **`S7_HandwrittenRule`** *(fixed ordering)* | **`0.2504`** | **`0.0299 ± 0.0254`** | **`0.0350`** | **`90.0%`** | `3.15` |
| **`S8_CLAR_LearnedSolverSelector`** *(1-arm bandit)* | **`0.3484`** | **`0.1279 ± 0.1918`** | **`0.0427`** | `73.8%` | `3.42` |
| `S9_OracleSolver` *(Privileged)* | `0.2205` | `0.0000 ± 0.0000` | `0.0000` | `100.0%` | `3.10` |

- **Typed Semantic Operator Contracts (`MUT-R4-14`):** `20/20` seeds passed `valid_do_to_credit_passed == True` AND `invalid_obs_to_credit_blocked == True`.

---

## 2. Honest Assessment (`[LIM-03]`)

1. **What Is Confirmed:** Without any handwritten routing rules or hidden task labels, the online 1-arm contextual bandit `S8` meets the preregistered `<= 0.15` regret threshold (`mean = 0.1279`, `median = 0.0427`), reducing MSE by **`7.7×–11.0×`** relative to every fixed single solver and `S6_RandomPortfolio`.
2. **Honest Limitation (`[LIM-03]`):** Once Pass 1's audit (`CRITICAL-08`) caught the swapped `if/elif` branch ordering in `S7_HandwrittenRule`, the fixed domain decision tree (`regret = 0.0299`, `90.0%` accuracy) **still outperforms the online bandit (`0.1279`)** on this stationary 5-family mixture (and `S8` exhibits higher variance with 2 tail seeds `49007 = 0.471` and `49016 = 0.751`). A learned solver selector is therefore justified primarily when task distributions or solver performance profiles are unknown or nonstationary, not when clean stationary decision boundaries are known a priori.
