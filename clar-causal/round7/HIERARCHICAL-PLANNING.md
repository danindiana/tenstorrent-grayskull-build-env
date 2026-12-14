# Hierarchical Planning & Dependency-Depth Scaling (`CLAR-R7-03`)

**Status:** Confirmed experimental result (`H-R7-03` **CONFIRMED vs flat search**; **CONVENTIONAL `goap_backward` & `htn` WIN ON PURELY DETERMINISTIC CHAINS**)  
**Implementation:** [`search/planners.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/search/planners.py), [`environments/planning_benchmarks.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/environments/planning_benchmarks.py)  
**Primary Results:** [`results/r7_core_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_core_confirm.json), [`diagrams/fig_r7_01_world_models_and_depth.png`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/diagrams/fig_r7_01_world_models_and_depth.png)

---

## 1. Anti-Filler Benchmark Design

To enforce Section 19's anti-filler requirement (`MUT-R7-20`), every depth tier $D \in \{4, 8, 16, 32, 64, 128, 256\}$ has **`meaningful_decisions == D`** and **`filler_events == 0`**: leave-one-out deletion of *any* required step along the chain makes the goal strictly unreachable. Decoy/obsolete branches are present at every tier alongside reusable macro procedures.

Planners compared:
- `flat_astar` (forward primitive A* capped at `15,000` expansions)
- `mcts` (stochastic rollout planner `plan_mcts_procedures`; see `LOW-L2`)
- `goap_backward` (conventional goal-oriented backward regression)
- `htn_hierarchical` (conventional hierarchical task network decomposition)
- `clar_hierarchical` (CLAR hierarchical contingent planner with depth-invariant `log_p` utility scoring, `HIGH-2` fix)

---

## 2. Untouched Confirmation Results ($D = 4 \dots 256$)

Verbatim metrics from `r7_core_confirm.json` (`R7-03_hierarchical_depth`):

| Depth $D$ (Filler=0) | `flat_astar` (Feas / Exp / ms) | `mcts` (Feas / Exp / ms) | `goap_backward` (Feas / Exp / ms) | `htn_hierarchical` (Feas / Exp / ms / $P$) | `clar_hierarchical` (Feas / Exp / ms / $P$) |
|---:|---|---|---|---|---|
| **4** | Yes / `8` / `0.041` | Yes / `380` / `4.935` | Yes / **`4`** / **`0.012`** | Yes / `6` / `0.018` / `0.96838` | Yes / `14` / `0.054` / `0.96838` |
| **8** | Yes / `22` / `0.153` | Yes / `779` / `11.571` | Yes / **`8`** / **`0.013`** | Yes / `11` / `0.035` / `0.93776` | Yes / `27` / `0.084` / `0.93776` |
| **16** | Yes / `96` / `1.230` | Yes / `1583` / `30.223` | Yes / **`16`** / **`0.022`** | Yes / `21` / `0.105` / `0.87940` | Yes / `53` / `0.223` / `0.87940` |
| **32** | Yes / `1525` / `50.038` | **No** / `2880` / `84.732` | Yes / **`32`** / **`0.045`** | Yes / `41` / `0.366` / `0.77335` | Yes / `105` / `0.524` / `0.77335` |
| **64** | **No** / `15000` / `957.414` | **No** / `3840` / `178.186` | Yes / **`64`** / **`0.152`** | Yes / `81` / `1.373` / `0.59806` | Yes / `209` / `1.674` / `0.59806` |
| **128** | **No** / `15000` / `1325.934` | **No** / `3840` / `296.478` | Yes / **`128`** / **`0.244`** | Yes / `161` / `5.199` / `0.35768` | Yes / `417` / `5.850` / `0.35768` |
| **256** | **No** / `15000` / `2082.998` | **No** / `3840` / `514.282` | Yes / **`256`** / **`0.481`** | Yes / `321` / `20.085` / `0.12793` | Yes / `833` / `40.156` / `0.12793` |

---

## 3. Critical Scientific Takeaways (Honoring Section 33 Stop Conditions)

1. **Temporal abstraction & goal-directed search decisively defeat flat search:**
   - `mcts` fails at $D \ge 32$ and `flat_astar` exhausts its `15,000`-expansion cap at $D \ge 64$ (`2083.0 ms` wasted at $D=256$).
   - At $D=64$, `htn_hierarchical` achieves a **`185.19×`** expansion reduction over capped `flat_astar` (`81` vs `15,000`) and `clar_hierarchical` achieves a **`71.77×`** reduction (`209` vs `15,000`) while remaining `100%` feasible through $D=256$ (`40.16 ms`).
2. **Honest negative contrast — conventional `goap_backward` and `htn_hierarchical` are faster than `clar_hierarchical` on purely deterministic chains:**
   - At $D=256$, `goap_backward` requires only **`256` expansions (`0.481 ms`)** and `htn_hierarchical` requires **`321` expansions (`20.085 ms`)**, whereas `clar_hierarchical` requires **`833` expansions (`40.156 ms`)** because it evaluates alternative reliability/cost branches via contingent `log_p` scoring.
   - **Section 33 disposition:** On deterministic, stationary, fully observed dependency graphs, **conventional GOAP backward regression or HTN is strictly preferred** over `clar_hierarchical`. CLAR's advantage emerges only when combined with persistent state, causal repair, partial observability, and resource/hazard supervision (confirmed in `R7-08`, where `E_conventional_htn` drops to `50%` vs `G/H_clar_plan` at `95%`).
3. **Numerical stability lesson (`HIGH-2`):** Early additive utility $P(\text{goal}) - \lambda \cdot \text{cost}$ collapsed at $D \ge 128$ because compounded success probability $0.992^{256} \approx 0.128$ became smaller than linear step-cost differences, causing the planner to prefer `0`-probability shortcuts. Replacing linear probability with depth-invariant $\log P(\text{goal}) - \lambda_{\text{cost}}\cdot \text{cost}$ restored exact feasibility and optimal reliability (`0.35768` at $D=128$, `0.12793` at $D=256$).
