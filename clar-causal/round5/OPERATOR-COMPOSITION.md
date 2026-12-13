# CLAR-Causal Round 5 — Typed Operator Composition (`R5-07`)

> **Classification:** Confirmed Experimental Result (`n = 20`, untouched seeds `[59001..59020]`, `H-R5-07: PARTIALLY_SUPPORTED`).

---

## 1. Typed Semantic Algebra & NOVA Tier-0 Primitives

`operators/operator_composition.py` enforces a strict semantic type algebra $\mathcal K = \{\texttt{RAW\_OBS}, \texttt{UNIT\_SPHERE}, \texttt{UNMIXED\_LATENT}, \texttt{RESIDUAL\_SIGNAL}, \texttt{OBSERVATIONAL\_CORR}, \texttt{INTERVENTIONAL\_EFFECT}, \texttt{CREDIT\_VECTOR}, \texttt{VERIFIED\_ADVICE}\}$ across 5 implemented NOVA Tier-0 structural operators (`COMPOSE`, `SUBSTITUTE`, `GUARD`, `VERIFY`, `REJECT`):
- **Semantic type barrier verified (`MUT-R5-14`):** `compose_operators([obs_corr, causal_credit])` raises `SemanticTypeError` despite identical tensor shapes, requiring explicit `backdoor_id` confounder marginalization in between.
- **Multidimensional Pareto preservation (`MUT-R5-13`):** Mean non-dominated 2D Pareto front size `(accuracy, -FLOP_cost)` = **`3.95`** pipelines, preserving non-convex solutions destroyed by linear scalarization.
- **Zero privileged solver labels (`MUT-R5-15`):** Task diagnostics use strictly observable `(norm_cv, log_cond, linear_unexplained_ratio)`.

---

## 2. One-Shot Confirmation Results (`R5-07`, `n = 20`)

Evaluates all 7 preregistered comparators across 12 test tasks including a **held-out unseen combination family (`unseen_ill_cond_norm_quad`)** never encountered during training, billing ALL offline training CV evaluations (`56`) into `learned_composer_b2`'s lifecycle total:

| Method | Overall Test MAE | Unseen Combo Family MAE | Mean Total Lifecycle Evals |
|---|---:|---:|---:|
| `oracle_best` | `0.1192` | `0.2700` | `84.0` |
| `enumerative_all` | `0.1252` | `0.2864` | `84.0` |
| **`learned_composer_b2`** | **`0.1539`** | `0.3660` | `80.0` *(56 train + 24 online)* |
| `beam_b2` | `0.1592` | **`0.2993`** | `67.4` |
| `random_valid_b2` | `0.2572` | `0.3330` | `24.0` |
| `fixed_default` | `0.4452` | `0.4196` | `12.0` |
| `bandit_online` | `0.4475` | `0.3363` | `12.0` |

### Paired MAE Reductions of `learned_composer_b2`
- vs `fixed_default`: **`+0.2913`** (95% CI **`[+0.2817, +0.3028]`**, strictly positive)
- vs `random_valid_b2`: **`+0.1033`** (95% CI **`[+0.0788, +0.1290]`**, strictly positive)
- vs `bandit_online`: **`+0.2936`** (95% CI **`[+0.2700, +0.3131]`**, strictly positive)
- vs `beam_b2`: `+0.0053` (95% CI `[-0.0101, +0.0220]`, statistically tied overall; **`beam_b2` wins on the unseen combination family `0.2993` vs `0.3660`**!)
- vs `enumerative_all`: `-0.0287` (95% CI `[-0.0337, -0.0236]`)

### Verdict on `H-R5-07`: `PARTIALLY_SUPPORTED`
Typed semantic enforcement (`100%`), `ValidatedProcedureLibrary` integration (`8.0` admitted, `12/12` reuse hits, `0` evaluator violations), and gains over `fixed_default`, `random_valid_b2`, and `bandit_online` are confirmed. However, at horizon `N = 12` (including `56` offline training evals), structured `beam_b2` (`67.4` evals) matches overall accuracy and generalizes **better** (`0.2993` vs `0.3660`) to the unseen compositional combination family; `learned_composer_b2` amortizes its offline cost only at longer deployment horizons (`N > 14`).
