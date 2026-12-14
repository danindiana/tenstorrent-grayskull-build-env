# Plan-Level Causal Credit & Procedural Cooperation (`CLAR-R7-07`)

**Status:** **MIXED / PARTIALLY CONTRADICTED** (`H-R7-08` **PARTIALLY CONFIRMED** — nonadditive $I_{AB} > 0$ confirmed, **BUT** regression planner exploitation `mean_coop_planner_gain = 0.0` contradicts full exploitation claim, `MEDIUM-L2`; `H-R7-06` **PARTIALLY SUPPORTED** — 3-credit separation confirmed, scalar-vs-structured novel-plan lift unresolved)  
**Implementation:** [`credit/three_credit.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/credit/three_credit.py), [`search/planners.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/search/planners.py)  
**Primary Results:** [`results/r7_core_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_core_confirm.json)

---

## 1. Strict Three-Credit Separation ($C^{\mathrm{historical}} \neq C^{\mathrm{prospective}} \neq C^{\mathrm{communication}}$)

Round 6 revealed an inverse correlation ($r = -0.868$) between historical causal relevance and communicative value to an LLM. Round 7 enforces three strictly separate credit constructs in `ThreeCreditStore` (`MUT-R7-17`):

- **$C_i^{\mathrm{historical}}$:** Retrospective contribution of event/procedure $i$ to a past outcome.
- **$C_i^{\mathrm{prospective}}(P, H_t)$:** Internal utility of knowledge item $i$ for pruning infeasible branches, updating transition models, or selecting verification steps inside CLAR-Plan.
- **$C_i^{\mathrm{communication}}(H_t, m)$:** Downstream externally verified effect of transmitting item $i$ into recipient $m$'s prompt.

**Confirmed Three-Credit Divergence Example (`r7_core_confirm.json`):**
| Quantity | Value | Executive Action |
|---|---:|---|
| $C^{\mathrm{historical}}$ | `+0.85` | Retain in exact verified ledger |
| $C^{\mathrm{prospective}}$ | `+0.42` | **`use_internally = true`** (prune infeasible branches & guide planner) |
| $C^{\mathrm{communication}}$ | `-0.18` | **`transmit_to_llm = false`** (withhold from recipient prompt!) |

This formalizes how CLAR-Plan can maintain substantially richer internal strategic state than an LLM context window can profitably consume.

---

## 2. Factorial Nonadditive Procedural Cooperation ($I_{AB}$)

Evaluated across `20` confirmation seeds using **independent Monte Carlo Bernoulli rollouts (`M = 40` trials per valid comparison policy `P11`, `P10`, `P01`, `P00`)** (`HIGH-3` fix), where every policy is an explicitly valid executable sequence:

$$I_{AB} = V(P_{11}) - V(P_{10}) - V(P_{01}) + V(P_{00}).$$

| Metric | Confirmation Value | 95% Bootstrap CI | Interpretation |
|---|---:|---|---|
| **Mean $I_{AB}$ (diagnostic + verification synergy)** | **`+0.4275`** | **`[+0.3637, +0.4926]`** | **Confirmed nonadditive procedural cooperation ($I_{AB} > 0$)** |
| **Mean Cooperative Planner Gain (`coop_gain`)** | **`0.0000`** | **`[0.0000, 0.0000]`** | **CONTRADICTED / NULL (`MEDIUM-L2`):** backward-GOAP failed to exploit $I_{AB}$ |
| Procedure Composition Success Rate (`R7-08`) | `100.0%` (`1.0`) | — | Valid restricted composition |

---

## 3. Honest Negative Finding (`AUDIT-R7` `MEDIUM-L2`)

Why was `mean_coop_planner_gain = 0.0` despite a large, statistically decisive interaction $I_{AB} = +0.4275$?

1. `plan_goap_backward` regresses from the goal backward: it scores `proc_B_verif` *before* its upstream prerequisite `proc_A_diag` enters `chosen_set`.
2. Because pairwise `cooperation_bonuses` in `plan_goap_backward` only activate when the partner procedure is already in `chosen_set`, the cooperation bonus never fired during backward regression — both additive and cooperative backward-GOAP returned identical plans (`gain = 0.0`).
3. **Section 33 Stop Condition Honored:** Rather than fabricating a fix after confirmation or concealing the null gain, we report `H-R7-08` as **partially confirmed / partially contradicted**: nonadditive procedural cooperation $I_{AB} > 0$ is real and statistically confirmed, but **exploiting $I_{AB}$ during planning requires joint/forward or dynamic-programming pair-aware search, not naive backward regression**. Exploiting $I_{AB}$ for superior novel-task planning remains an **unresolved question** for Round 8.
