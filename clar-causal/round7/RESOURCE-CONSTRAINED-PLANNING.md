# Resource-Constrained Strategic Planning (`CLAR-R7-04`)

**Status:** Confirmed experimental result (`H-R7-07` **CONFIRMED**)  
**Implementation:** [`search/planners.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/search/planners.py), [`procedures/procedure_library.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/procedures/procedure_library.py), [`environments/planning_benchmarks.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/environments/planning_benchmarks.py)  
**Primary Results:** [`results/r7_core_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_core_confirm.json)

---

## 1. Six-Dimensional Resource Accounting (Including Planning Overhead)

CLAR-Plan maintains an explicit 6D resource vector (`ResourceVector`):

$$B_t = (B_{\mathrm{time}},\; B_{\mathrm{tokens}},\; B_{\mathrm{tools}},\; B_{\mathrm{compute}},\; B_{\mathrm{memory}},\; B_{\mathrm{energy}}).$$

Per Section 18 and `MUT-R7-12`, **planning overhead itself is billed against the remaining budget** before verifying feasibility. A candidate plan whose execution cost fits $B_t$ individually, but whose `execution_cost + planning_overhead` exceeds any component of $B_t$, is rejected as infeasible.

---

## 2. Untouched Confirmation Results (`R7-04_resource_constrained`, `n = 20`)

Verbatim results from `r7_core_confirm.json`:

| Planner | Within-Budget Verified Completion | Over-Budget Failures | Paired Gain |
|---|---:|---:|---:|
| `resource_blind` (ignores 6D budget, picks highest-probability fast/expensive path) | `0/20` (`0.0%`) | `20/20` | — |
| **`clar_resource_aware`** (enforces 6D budget incl. planning overhead) | **`20/20` (`100.0%`)** | **`0/20`** | **`+1.00`** |

**Cross-check in Decisive Integrated Suite (`R7-08`):**
- `G_frozen_clar_plan` and `H_adaptive_clar_plan` achieved **`95.0%`** verified completion using **`1,374.0`** total tokens and **`5.071 s`** mean time (including planning overhead), versus **`3,420.0`** tokens for `B_llm_exact_history` (`25.0%` completion) and **`10.400 s`** for `E_conventional_htn` (`50.0%` completion, forced into full restarts upon interruption).

---

## 3. Scope & Limitations

- The `R7-04` unit benchmark demonstrates deterministic 6D feasibility gating where a resource-blind planner always chooses an over-budget high-reliability branch while a feasible lower-cost branch exists. This is best interpreted as verifying **resource-constraint enforcement and overhead billing** rather than claiming superiority over specialized integer-linear-programming (ILP) schedulers on NP-hard job-shop problems (per Section 12, mathematical optimization remains preferred for pure scheduling problems).
