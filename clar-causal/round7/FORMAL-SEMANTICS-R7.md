# CLAR-Causal Round 7: Formal Semantics & Construct Registry Summary

*(Full per-construct tabular registry also written to [`CONSTRUCT-REGISTRY-R7.md`](CONSTRUCT-REGISTRY-R7.md).)*

## 1. Prospective Interventional Semantics

Let $\mathcal{M} = (\mathcal{U}, \mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{F}, P(\mathcal{U}))$ be a partially observable factored structural causal model (PO-FSCM):
$$S_{i,t+1} = f_i\!\left(S_{\mathrm{Pa}(i),t},\; A_t,\; U_{i,t}\right), \qquad O_t = h(S_t, V_t).$$
- **Belief state:** $b_t(s) = P(S_t = s \mid H_t)$ updated via exact Bayes filtering on observations $O_t$ (never modified by simulated actions).
- **Prospective rollout distribution:** Given a plan/policy $\pi$ over horizon $H$:
  $$P(S_{t+H} \mid H_t,\; do(a_{t:t+H-1})) = \sum_{s_t} b_t(s_t) \prod_{\tau=0}^{H-1} P_{\widehat{\mathcal{M}}_t}(S_{t+\tau+1} \mid S_{t+\tau}, do(a_{t+\tau})).$$
- **Bayesian model averaging over competing structural hypotheses $\{\mathcal{M}_1, \dots, \mathcal{M}_K\}$:**
  $$P(R \mid P, H_t) = \sum_{k=1}^{K} P(R \mid P, \mathcal{M}_k, H_t)\, P(\mathcal{M}_k \mid H_t).$$
- **Value of Information (VoI) for diagnostic action $a_{\mathrm{diag}}$:**
  $$\mathrm{VoI}(a_{\mathrm{diag}} \mid b_t) = \mathbb{E}_{o \sim P(\cdot \mid b_t, do(a_{\mathrm{diag}}))}\!\left[\max_{P} U(P \mid b_{t+1}(o))\right] - \max_{P} U(P \mid b_t) - c(a_{\mathrm{diag}}).$$
  Diagnostic actions are selected strictly when $\mathrm{VoI}(a_{\mathrm{diag}} \mid b_t) > 0$.

## 2. Temporal Abstraction (Options / Procedures)

A validated procedure $o \in \mathcal{I}_t^*$ is a typed tuple $o = (I_o, \pi_o, \beta_o, \mathrm{Post}_o, \mathrm{Verif}_o, \mathrm{Cost}_o, \mathrm{Fail}_o)$ where $I_o$ is an executable precondition predicate over $b_t$, $\pi_o$ is a bounded internal policy, $\beta_o$ is a termination predicate, and $\mathrm{Verif}_o$ specifies the external verifier check required before marking postconditions verified. Executing $o$ when $I_o(b_t) = \mathrm{False}$ is strictly forbidden (`MUT-R7-07`).

## 3. Three Independent Credit Constructs

For any ledger item or procedure $i$, CLAR-Plan maintains three non-collapsed quantities:
1. **Historical credit** $C_i^{\mathrm{historical}}$: retrospective contribution of event $i$ to a completed past trajectory $H_T$ ($T > t$).
2. **Prospective credit** $C_i^{\mathrm{prospective}}(P, H_t)$: expected change in vector plan value $\mathbf{V}(P \mid b_t, \widehat{\mathcal{M}}_t \cup \{i\}) - \mathbf{V}(P \mid b_t, \widehat{\mathcal{M}}_t \setminus \{i\})$ when used internally by the planner.
3. **Communicative credit** $C_i^{\mathrm{communication}}(H_t, m)$: expected externally verified outcome lift when explicitly transmitted to recipient LLM $\mathcal{L}_m$ minus token/interference cost.

## 4. Plan-Level Causal Credit & Valid-Policy Cooperation

For procedures $A, B$ in a hierarchical plan, let $P_{11}, P_{10}, P_{01}, P_{00}$ denote **four explicitly valid, precondition-respecting policies** (where omitting $A$ substitutes a valid fallback or skips dependent branches rather than executing an illegal plan):
$$C^{\mathrm{procedure}}(A) = V(P_{A}) - V(P_{\neg A}^{\mathrm{valid}}), \qquad I_{AB} = V(P_{11}) - V(P_{10}) - V(P_{01}) + V(P_{00}).$$

## 5. Seven Distinct Clocks (Event-Driven Persistence)

CLAR-Plan separates $(t_{\mathrm{phys}}, t_{\mathrm{env}}, t_{\mathrm{session}}, t_{\mathrm{plan}}, t_{\mathrm{learn}}, t_{\mathrm{exec}}, t_{\mathrm{verif}})$. Between events, the executive remains completely dormant (`0` compute); assumptions carry explicit validity/expiration timestamps, while verified historical facts in $\mathcal{E}_t$ never decay merely because wall-clock time elapses.
