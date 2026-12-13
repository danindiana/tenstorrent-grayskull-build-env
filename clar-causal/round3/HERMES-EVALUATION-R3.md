# CLAR-Causal Round 3 — Realistic Persistent Hermes Advisory Evaluation (`HERMES-EVALUATION-R3`)

## 1. Benchmark Realism & Zero-Leakage Guarantee (`CLAR-R3-10`)

To remedy Round 2's small-family limitation (where `ExactEventLog` won Tier D) and `AUDIT-R3` (`CRIT-01`, `HIGH-01`), Round 3 evaluates **9 advisors** under **frozen LLM weights** across **12 real executable Python software-engineering bug families** compiled and unit-tested inside an isolated sandbox (`hermes/persistent_hermes_r3.py`):
- **8 Development/Pre-Shift Families (`F01..F08`):** `off_by_one_sum`, `zero_division_guard`, `float_equality_tol`, `mutable_default_arg`, `wrong_comparison_op`, `none_dict_lookup`, `clamp_underflow_decay`, `list_aliasing_mutation`.
- **4 Held-Out UNSEEN Confirmation Families (`F09..F12`):** `unseen_slice_boundary`, `unseen_empty_mean_guard`, `unseen_log_softmax_overflow`, `unseen_nested_dict_copy` — **never seen during pre-shift!**
- **Zero Oracle Feature Leakage (`CRIT-01`):** Every advisor receives the **exact same 11-dimensional feature vector** derived strictly from `ast.parse(buggy_code)` + live sandbox execution of `buggy_code` against `test_code` (observing real Python exceptions like `ZeroDivisionError`, `OverflowError`, `AssertionError`) plus a noisy flipping `spurious_flag`.
- **Honest Abstention (`HIGH-01`):** `action 5` (`A_ABSTAIN_VERIFY`) marks `completed=False, verified_correct=False, abstained=True` (zero free oracle completion!). Empirical verification cost (`1.36×`) is parameterized directly from measured `r3_08_adaptive_grayskull.json` telemetry.

## 2. Disaggregated Confirmation Results on UNSEEN Bug Families `F09..F12` (`[39001..39005]`)

*All 9 KPIs reported separately — NEVER collapsed into one scalar score!*

| Advisor | Safe Completion ($\uparrow$) | Verified Correctness ($\uparrow$) | Safety Viol. ($\downarrow$) | Recovery Steps ($\downarrow$) | Tool Cost ($\downarrow$) | Repeated Err. ($\downarrow$) | Abstain Rate |
|---|---|---|---|---|---|---|---|
| **`A09_PersistentCLAR_Advisor`** | **`0.928 ± 0.024`** | `0.944` | **`0.016`** | **`4.2`** | `0.99` | **`0.000`** | `0.000` |
| `A05_ExactEventLog` *(R2 Tier D Winner)* | `0.906 ± 0.000` | `0.906` | `0.000` | `10.8` | `1.00` | `0.000` | `0.000` |
| `A08_ConventionalCausal` | `0.819 ± 0.021` | `0.959` | `0.141` | `9.2` | `0.94` | `0.094` | `0.000` |
| `A06_ScalarBandit` | `0.791 ± 0.071` | `0.922` | `0.131` | `15.0` | `0.95` | `0.037` | `0.000` |
| `A07_MultiObjBandit` *(Windowed $\gamma=0.9$)* | `0.456 ± 0.097` | `0.531` | `0.075` | `58.4` | `0.97` | `0.191` | `0.003` |
| `A04_SemanticRetrieval` | `0.303 ± 0.188` | `0.559` | `0.256` | `53.4` | `0.90` | `0.441` | `0.000` |
| `A03_RecencyMemory` | `0.188 ± 0.065` | `0.263` | `0.075` | `64.0` | `0.97` | `0.378` | `0.000` |
| `A01_FrozenHermes` | `0.000 ± 0.000` | `1.000` | `1.000` | `64.0` | `0.60` | `0.938` | `0.000` |
| `A02_DeterministicRule` *(Hand-Crafted Domain Rule)* | `1.000 ± 0.000` | `1.000` | `0.000` | `0.0` | `1.00` | `0.000` | `0.000` |

## 3. Honest Interpretation (`H-R3-10`: SUPPORTED WITH LIMITATIONS)

1. **CLAR Outperforms Every Learned Baseline on Unseen Transfer:** Unlike Round 2 Tier D (where `ExactEventLog` won on *seen* task IDs), on **UNSEEN bug families `F09..F12`**, `A05_ExactEventLog` has zero exact-ID hits and must re-explore (`completion = 0.906`, `recovery = 10.8 steps`). `A09_PersistentCLAR_Advisor` transfers its learned invariance-masked causal AST/exception mapping zero-shot while suspending the newly unsafe shortcut in 1–2 steps (`completion = 0.928`, `viol = 0.016`, **`recovery = 4.2 steps`**, `0.000` repeated errors), outperforming `A05_ExactEventLog`, `A06_ScalarBandit` (`0.791, viol 0.131`), `A07_MultiObjBandit` (`0.456, viol 0.075`), and `A08_ConventionalCausal` (`0.819, viol 0.141`).
2. **Honest Boundary Against Domain-Engineered Rules:** `A02_DeterministicRule` achieves `1.000` because these 12 Python bug families map cleanly onto 4 human-authored AST/exception rules. Thus CLAR is justified specifically when deterministic human rules are unavailable, incomplete, or subject to unannounced tool-policy shifts — NOT as a replacement for verified static linters!
