# Dynamic Causal Plan Repair (`CLAR-R7-06`)

**Status:** Confirmed experimental result (`H-R7-04` **CONFIRMED**)  
**Implementation:** [`repair/plan_repair.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/repair/plan_repair.py), [`environments/planning_benchmarks.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/environments/planning_benchmarks.py)  
**Primary Results:** [`results/r7_core_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_core_confirm.json), [`diagrams/fig_r7_02_executive_and_repair.png`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/diagrams/fig_r7_02_executive_and_repair.png)

---

## 1. Benchmark Structure (10 Structurally Distinct Disruption Classes)

Following Audit `HIGH-3`, `R7-06` evaluates **20** confirmation instances spanning **10** structurally distinct disruption classes (each verified against `true_post_shock_flags`, including **stale postcondition invalidations** where an earlier verified artifact is retroactively corrupted by an unannounced environmental shock):

1. Tool failure (`tool_failure`)
2. Unavailable dependency (`unavailable_dependency`)
3. Incorrect transition prediction (`incorrect_transition`)
4. Changed environmental mechanism (`mechanism_change` — invalidates stale verified postcondition)
5. Expired procedure (`expired_procedure`)
6. Contradictory evidence (`contradictory_evidence` — invalidates stale verified postcondition)
7. Delayed outcome (`delayed_outcome`)
8. Resource reduction (`resource_reduction`)
9. Partial completion (`partial_completion`)
10. Recurring prior regime (`recurring_regime`)

---

## 2. Untouched Confirmation Results (`n = 20` Cases, 6 Repair Strategies)

Verbatim confirmation metrics from `r7_core_confirm.json` (`R7-06_plan_repair`):

| Repair Strategy | Feasible Rate | Verified Progress Preserved | Repeated Work Steps | Unaffected Branches Modified | Recovery Latency (ms) | Mean Final Goal Prob |
|---|---:|---:|---:|---:|---:|---:|
| `continue_no_revision` | `0.0%` | `89.75%` | `0.00` | `0.00` | `0.002` | `0.0000` |
| `dependency_only_repair` | `0.0%` | `89.75%` | `0.00` | `0.00` | `0.005` | `0.0000` |
| `mpc_replan` | `50.0%` | `89.75%` | `0.00` | `0.00` | `0.013` | `0.4610` |
| `full_restart` | `100.0%` | **`0.00%`** | **`4.45`** | **`4.45`** | `0.018` | `0.8259` |
| **`clar_causal_repair`** | **`100.0%`** | **`89.75%`** | **`0.00`** | **`0.00`** | `0.032` | **`0.9083`** |
| `oracle_repair` *(upper bound)* | `100.0%` | `89.75%` | `0.00` | `0.00` | `0.033` | `0.9083` |

---

## 3. Analysis

- **Why `clar_causal_repair` beats `full_restart`:** Both achieve `100%` post-shock feasibility, but `full_restart` discards **100%** of already-verified work (`0.00%` preserved, `4.45` repeated steps per task), lowering final compounded plan reliability from **`0.9083`** to **`0.8259`** because re-executing already-completed stochastic steps re-exposes the agent to failure risk. `clar_causal_repair` preserves **`89.75%`** of valid verified progress (correctly discarding only the `10.25%` of previously verified artifacts invalidated by stale-postcondition shocks) with **`0.00`** unnecessary repeated steps and **`0.00`** unaffected branches modified.
- **Why `dependency_only_repair` (`0%`) and `mpc_replan` (`50%`) fail:** Pure static dependency repair fails to splice in replacement procedures or re-establish invalidated assumptions; `mpc_replan` recovers single-step local faults (`50%`) but fails when stale verified postconditions require backtracking to a targeted upstream repair branch without trusting invalidated cached state.
- **Computational overhead:** `clar_causal_repair` completes in **`0.032 ms`** (`32 µs`), matching `oracle_repair` (`0.033 ms`) while respecting all resource and validity constraints (`MUT-R7-11`).
