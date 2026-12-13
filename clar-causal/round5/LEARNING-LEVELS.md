# CLAR-Causal Round 5 — Operational Taxonomy of Learning Levels (`L0`–`L4`)

This document formalizes the five operational learning levels used to classify `CLAR-Minimal` capabilities and prevent conflation of parameter fitting, historical caching, and genuine meta-learning.

| Level | Name | What Adapts | State Equation | What Remains Fixed | Empirical Falsification Test |
|---|---|---|---|---|---|
| **Level 0** | **Static Execution** | Nothing | $\theta_{t+1}=\theta_t,\; \psi_{t+1}=\psi_t,\; \mathcal E_{t+1}=\mathcal E_t$ | Everything (frozen weights, rules, history) | Baseline unmodified frozen LLM / fixed solver |
| **Level I** | **Task Parameter & Memory Accumulation** | Task weights $\theta_t$ and/or exact ledger $\mathcal E_t$ | $\theta_{t+1} = L_{\psi_0}(\theta_t, O_t, \mathcal E_t, \mathcal D_t)$ | Learning rule $\psi_0$, operator set, solver routing | `R5-04` Condition `B: (theta_tr, psi_0)`; `R5-10` `Growing-history` control |
| **Level II** | **Rule-Triggered / Adaptive Mechanism Selection** | Active solver, learning mode (local vs global), or communication gate $g_{ij,t}$ using fixed rule $\psi_0$ | $a_t^{\mathrm{learn}} = \pi_{\psi_0}(S_t)$ | Thresholds & rule parameters $\psi_0$ | Round 4 `P06` drift trigger; `S7` stationary solver rule; `R5-01` static vs learned $\pi_{\mathrm{comm}}$ |
| **Level III** | **Transferable Meta-Learning (Learning-to-Learn)** | Learning-policy parameters $\psi_t$ (hyperparameters, priors, drift sensitivity, composition preferences) across tasks | $\psi_{t+1} = M(\psi_t, \mathcal H_t)$ | Operator primitive catalog & immutable external evaluator $V^*$ | **`R5-04` Condition `C: (theta_0, psi_tr)`** with `RESET_TASK_STATE + CLEAR_LEDGER + RESET_OPTIMIZER` strictly beating `A` and compute-matched `E` (`R5-05`) on unseen generators (`R5-06`) |
| **Level IV** | **Typed Structural / Procedural Self-Organization** | Composed operator pipelines $P = O_{i_k}\circ\dots\circ O_{i_1}$ and verified reusable procedures in $\mathcal I_t^*$ | $\mathcal I_{t+1}^* = \operatorname{Admit}_{V^*}(\mathcal I_t^*, P_t)$ | Typed semantic algebra $\mathcal K$ and **immutable external verifier $V^*$** | `R5-07` unseen compositional generalization + `MUT-R5-25` evaluator immutability |

## Boundary Disambiguation Rules
1. **History accumulation is Level I, NOT Level III:** Improving on task $N$ solely because $\mathcal E_t$ holds exact past examples from the same task family is Level I memory retrieval. Level III requires improvement even after `CLEAR_LEDGER` + `RESET_TASK_STATE` + `RESET_OPTIMIZER` on genuinely novel task families (`R5-04`, `R5-10`).
2. **Hardcoded heuristics are Level II, NOT Level III:** Round 4's `P06` drift trigger and `S7` solver rule are strong Level II baselines; Level III must earn its extra compute $C_{\mathrm{meta}}$ against them under matched total budgets (`R5-05`).
3. **Evaluator modification is strictly forbidden at ALL levels:** Even at Level IV, CLAR may NEVER alter the external verifier $V^*$, reward definitions, or acceptance tests (`MUT-R5-25`).
