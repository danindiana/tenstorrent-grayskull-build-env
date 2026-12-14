# CLAR-Causal Round 6 — Mathematical Formalization of Advisory Credit (`ADVISORY-CREDIT.md`)

## 1. Structural Causal Model of External Advisory Intervention

Consider an independently trained recipient computational system $\mathcal L_m$ (e.g., a frozen-weight LLM with fixed model identifier, quantization, context window, system prompt, tool interface, and sampling configuration $m$) interacting with an environment $\mathcal E_{\mathrm{task}}$ over decision points $t \in \{0, 1, \dots, T-1\}$.

We partition the joint action space into five distinct channels:
$$\mathcal A_t = \left(A_t^{\mathrm{env}},\ A_t^{\mathrm{solver}},\ A_t^{\mathrm{learn}},\ A_t^{\mathrm{comm}},\ A_t^{\mathrm{advice}}\right)$$
where the advisor controls **only** $(A_t^{\mathrm{solver}}, A_t^{\mathrm{learn}}, A_t^{\mathrm{comm}}, A_t^{\mathrm{advice}})$ and has strictly zero execution authority over $A_t^{\mathrm{env}}$.

### 1.1 Explicit System Specification at Decision Point $t$
Every advisory intervention is defined with respect to the complete 10-tuple specification:
1. **Recipient model ($m$):** Frozen weights $\Theta_m$, architecture family, quantization, sampling parameters (temperature, seed, `num_predict`), system prompt, and tool schema.
2. **Initial task state ($s_0$):** Immutable task specification, code/environment snapshot, and independent verification harness.
3. **Advisory decision point ($\tau_t$):** Explicit intervention timing (pre-task $t=0$, post-first-observation, post-first-failure, post-repeated-failure, pre-decision, verification, or recipient-requested).
4. **Advisor observable information ($\mathcal I_t^{\mathrm{adv}}$):** Observable task history $H_t$, past verified episodes in exact ledger $\mathcal E_t$, observable error diagnostics, and remaining resource budgets $B_t$. Excludes future outcomes, hidden evaluator solutions, oracle labels, and internal LLM hidden states.
5. **Recipient observable information ($\mathcal I_t^{\mathrm{rec}}$):** Base prompt, prior tool observations, prior failed attempts, and any previously delivered advisory messages.
6. **Downstream agent policy ($\pi_m$):** Recipient's conditional response distribution $P_{\mathcal L_m}(y_t \mid \mathcal I_t^{\mathrm{rec}}, a_t)$.
7. **Evaluation horizon ($H$):** Single-turn verified task or multi-turn diagnostic/repair horizon $H \le H_{\max}$.
8. **Model randomness ($U_m$):** Inference stochasticity (even at `temperature=0.0`, floating-point kernel nondeterminism or token-branching divergence can occur; paired runs are randomized/paired comparisons, not exact counterfactual replays).
9. **Environmental randomness ($U_{\mathrm{env}}$):** Task generator seed and any stochastic environment transitions.
10. **Resource constraints ($B_t$):** Maximum advisor token budget $\ell_{\max}$, total token cap, latency cap, and safety invariants.

---

## 2. Vector-Valued Advisory Causal Credit

Let $a_t \in \{\varnothing\} \cup \mathcal M_{\mathrm{admissible}}$ be the advisory intervention at decision point $t$, where $a_t = \varnothing$ denotes **abstention (silence)**. For each outcome channel $k$:
$$k \in \mathcal K = \{\mathrm{correctness},\ \mathrm{completion},\ \mathrm{tokens},\ \mathrm{latency},\ \mathrm{verification},\ \mathrm{safety}\}$$
the **conditional advisory causal credit** is:
$$C_k^{\mathrm{advice}}(a_t, H_t, m) = \mathbb{E}\!\left[R_k \mid do(A_t^{\mathrm{advice}} = a_t),\ H_t,\ m\right] - \mathbb{E}\!\left[R_k \mid do(A_t^{\mathrm{advice}} = \varnothing),\ H_t,\ m\right]$$

We preserve the full vector:
$$\mathbf{C}^{\mathrm{advice}}(a_t, H_t, m) = \Big(C_{\mathrm{correctness}},\ C_{\mathrm{completion}},\ C_{\mathrm{tokens}},\ C_{\mathrm{latency}},\ C_{\mathrm{verification}},\ C_{\mathrm{safety}}\Big) \in \mathbb{R}^6$$

### 2.1 Non-Scalarization Invariant
During estimation and storage, $\mathbf{C}^{\mathrm{advice}}$ is **never collapsed into a single scalar**. Only at executive decision time does a declared, inspectable decision policy $\pi_{\mathrm{advice}}$ apply explicit constraints (e.g., safety constraint $C_{\mathrm{safety}} \ge 0$, conservative harm bound, and token budget $\ell(a_t) \le B_t^{\mathrm{tok}}$) to select $g_t \in \{0, 1\}$ and $a_t$.

---

## 3. Paired Binary Decomposition: Help, Harm, and Cognitive Interference

For a binary externally verified completion outcome $Y \in \{0, 1\}$, let $Y_0$ denote the outcome under $do(A_t^{\mathrm{advice}} = \varnothing)$ and $Y_a$ denote the outcome under $do(A_t^{\mathrm{advice}} = a_t)$ from an identical frozen initial state $(s_0, H_t, m)$.

Define the four joint outcome probabilities over the task distribution:
- **Help rate:** $p_{\mathrm{help}}(a) = P(Y_a = 1,\ Y_0 = 0)$
- **Harm rate:** $p_{\mathrm{harm}}(a) = P(Y_a = 0,\ Y_0 = 1)$
- **Redundant pass rate:** $p_{11}(a) = P(Y_a = 1,\ Y_0 = 1)$ (already solved; advice spent tokens without improving completion)
- **Ineffective failure rate:** $p_{00}(a) = P(Y_a = 0,\ Y_0 = 0)$

The average treatment effect (net completion lift) decomposes identically as:
$$\Delta p(a) = \mathbb{E}[Y_a - Y_0] = p_{\mathrm{help}}(a) - p_{\mathrm{harm}}(a)$$

### 3.1 Harm-Averse Advisory Utility & Selective Gating Criterion
Let $\lambda_{\mathrm{harm}} \ge 1$ be a declared harm-aversion penalty (reflecting that breaking a task the recipient would have solved is worse than failing to rescue an already-failing task) and $\lambda_{\mathrm{tok}} > 0$ be the per-token cost. Then the executive decision score for advising ($g_t = 1$) vs remaining silent ($g_t = 0$) is:
$$U_{\mathrm{exec}}(a_t \mid H_t, m) = \hat{p}_{\mathrm{help}}(a_t \mid H_t, m) - \lambda_{\mathrm{harm}}\,\hat{p}_{\mathrm{harm}}(a_t \mid H_t, m) - \lambda_{\mathrm{tok}}\,\ell(a_t)$$
Under a conservative uncertainty-aware gate with lower confidence bound $\mathrm{LCB}_{1-\alpha}(U_{\mathrm{exec}})$:
$$g_t = \mathbb{I}\!\left[\mathrm{LCB}_{1-\alpha}\!\big(U_{\mathrm{exec}}(a_t \mid H_t, m)\big) > 0\ \wedge\ \hat{C}_{\mathrm{safety}}(a_t, H_t, m) \ge 0\right]$$

### 3.2 Cognitive Interference Metric
To separate *semantic interference* from mere *prompt-length dilution*, compare three matched arms from the same frozen state:
- $Y_0$: unmodified baseline ($a_t = \varnothing$)
- $Y_{\mathrm{placebo}}$: length-matched neutral text ($\ell(a_{\mathrm{placebo}}) \approx \ell(a_t)$, zero task information)
- $Y_a$: candidate actionable advice $a_t$

Define:
- **Length-dilution harm:** $I_{\mathrm{len}} = P(Y_{\mathrm{placebo}} = 0,\ Y_0 = 1)$
- **Semantic interference harm:** $I_{\mathrm{sem}}(a) = P(Y_a = 0,\ Y_0 = 1) - P(Y_{\mathrm{placebo}} = 0,\ Y_0 = 1)$
- **Factually-correct harmful advice:** Any case where $a_t$ is verified factually true yet $Y_0 = 1 \wedge Y_a = 0$ receives **strictly negative advisory credit** ($C_{\mathrm{completion}} = -1$).

---

## 4. Identifiability Boundaries

| Quantity | Identifiable under Online Deployment? | Identifiable under Paired Randomized Evaluation? | Assumptions Required |
|---|---|---|---|
| Average treatment effect $\Delta p = \mathbb{E}[Y_a - Y_0]$ | **Only with randomized exploration** ($\pi(a \mid H_t) \in (0, 1)$, logged propensity $e(a \mid H_t)$ via IPW/DR) | **Yes** (paired tasks from identical frozen state) | Positivity / overlap, SUTVA across independent tasks, independent verifier |
| Individual counterfactual $(Y_a(i), Y_0(i))$ for single run | **No** (Fundamental Problem of Causal Inference) | **Approximated by paired state-reset branching** (exact only if $\mathcal L_m$ is deterministic; otherwise estimates marginal conditional probabilities) | State reset invariance; disclosed stochasticity check |
| Marginal help $p_{\mathrm{help}}$ and harm $p_{\mathrm{harm}}$ | **Not point-identifiable from observational single-arm data** (only Fréchet-Hoeffding bounds) | **Identifiable under paired frozen-state branching** (with stochasticity variance correction) | Verified repeat-determinism or multi-seed replication |
| Historical causal credit $C_i^{\mathrm{historical}}$ vs present communicative value $V_i^{\mathrm{communication}}$ | **Separately estimable** only if communication interventions are logged distinctly from historical outcomes | **Yes** | Distinct treatment logging for $A_t^{\mathrm{advice}}$ |
| Latent recipient knowledge state ("what $\mathcal L_m$ already knows") | **Not directly observable** (hidden weights/activations forbidden) | **Indirectly estimable** via observable proxies (prior pass rates on feature clusters, first-attempt verification failure, repeated tool calls) | Explicit observability boundary |
