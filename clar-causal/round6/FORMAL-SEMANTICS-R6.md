# CLAR-Causal Round 6 — Formal Semantics & Information-Theoretic Foundations (`FORMAL-SEMANTICS-R6.md`)

## 1. Operational Semantics of Advisory Intervention

Let $\mathcal M = (\mathcal S, \mathcal O, \mathcal A^{\mathrm{env}}, T_{\mathrm{env}}, V)$ be a task environment with independent deterministic or stochastic verifier $V: \mathcal Y \to \{0,1\} \times \mathcal D$, and let $\mathcal L_m$ be a fixed independently trained recipient system.

At decision point $\tau_t$, the advisor observes $H_t \in \mathcal H_t$ (strictly $\mathcal F_t$-measurable: containing only past events, current prompt, and prior verifier diagnostics, excluding future outcomes $Y_t$, hidden evaluator solutions $y^*$, and counterfactual outcomes $Y_t(\varnothing)$).

The advisor's decision decomposes into four typed stages:
1. **Retrieval & Value Estimation:** Compute $V_i^{\mathrm{comm}}(H_t, m)$ for candidate ledger entries $i \in \mathcal E_{<t}$, distinct from their historical causal credit $C_i^{\mathrm{historical}}$.
2. **Gating (Silence vs Delivery):** Sample or select $g_t \in \{0, 1\}$ from $\pi_{\mathrm{advice}}(g \mid H_t, Q_t, B_t, m)$, where $g_t = 0 \implies a_t = \varnothing$ (`ABSTENTION`, zero tokens, zero prompt modification).
3. **Semantic Contract Validation:** Construct $K_t$ (`StructuredAdvice`) satisfying all type, provenance, precondition, and causal-status invariants (`communication/contracts.py`).
4. **Receiver-Conditioned Encoding:** Project $K_t$ via $\mathcal E_f(K_t, \ell_{\max})$ into a transmitted message $a_t$ satisfying $\ell(a_t) \le \ell_{\max}$ and preserving factual invariance (semantic equivalence audit).

### 1.1 State Transition & Online Identifiability Boundary
Under ordinary online deployment:
- The recipient executes ONLY the realized branch $a_t \in \{\varnothing, m_t\}$ and produces $y_t \sim P_{\mathcal L_m}(\cdot \mid \mathcal I_t^{\mathrm{rec}}, a_t)$.
- The independent verifier returns $(r_t, d_t) = V(y_t)$.
- The advisor receives ONLY $(a_t, p(a_t \mid H_t), r_t, d_t, \ell(a_t), \text{tokens}_t, \text{latency}_t)$. It **NEVER** receives the counterfactual outcome $Y_t(a')$ for $a' \neq a_t$ (`MUT-R6-16`).

Under paired evaluation (evaluation harness only):
- From an identical frozen initial state $(s_0, H_t, m)$, the harness executes both $do(A_t^{\mathrm{advice}} = \varnothing)$ and $do(A_t^{\mathrm{advice}} = a_t)$ independently, logging $(Y_0, Y_a, \text{tokens}_0, \text{tokens}_a)$.
- Paired results estimate marginal paired discordance $(p_{\mathrm{help}}, p_{\mathrm{harm}})$ and $\Delta p = p_{\mathrm{help}} - p_{\mathrm{harm}}$, accounting for any measured inference stochasticity.

---

## 2. Information-Theoretic & Decision-Theoretic Literature Synthesis

Per Section 11, we distinguish **established mathematical theorems** from **proposed applicability and empirical caveats** for CLAR advisory communication:

| Research Tradition | Established Mathematical / Theoretical Result | Applicability & Critical Caveat for CLAR Round 6 |
|---|---|---|
| **Rate-Distortion Theory** (Shannon 1959; Berger 1971) | $R(D) = \min_{p(\hat z|z): \mathbb{E}[d(z,\hat z)]\le D} I(Z; \hat Z)$ gives the minimal bitrate to reconstruct $Z$ within distortion $D$. | Applicable ONLY if distortion $d$ is replaced by **downstream recipient decision regret** $D_{\mathrm{regret}}(\mathcal L_m(a_t), y^*)$, not syntactic reconstruction error. |
| **Information Bottleneck** (Tishby et al. 1999) | $\min_{p(a|k)} I(K; A) - \beta I(A; Z)$ trades representation complexity against task-relevant mutual information. | **Critical caveat:** $I(A; Z \mid H_t, m)$ is **neither necessary nor sufficient** for positive causal utility $C_{\mathrm{completion}}^{\mathrm{advice}}(a_t, H_t, m) > 0$. An encoded equation can have high $I(A; Z)$ yet cause a 4B LLM to hallucinate or anchor on wrong syntax. |
| **Rational Inattention** (Sims 2003; Matějka & McKay 2015) | Optimal attention under channel capacity $\kappa$ yields logit-choice policies trading information cost against expected payoff. | Directly motivates CLAR's **silence-first gating**: a bounded-capacity LLM recipient suffers attention dilution when irrelevant tokens enter its context window. |
| **Value of Information (VoI)** (Howard 1966; Raiffa & Schlaifer 1961) | $\mathrm{EVSI}(a) = \mathbb{E}_a[\max_u \mathbb{E}[U\mid a,u]] - \max_u \mathbb{E}[U\mid u] \ge 0$ for a **Bayes-optimal** rational agent. | **Breaks down for bounded/frozen LLMs!** Because a frozen LLM is NOT a Bayes-optimal updater, $\mathrm{EVSI}$ can be **strictly negative** even for factually true information (e.g. Round 5 `cfm_math_04` answer-token anchoring!). Thus CLAR MUST estimate $p_{\mathrm{harm}}$ directly rather than assuming $\mathrm{VoI} \ge 0$. |
| **Bayesian Experimental Design** (Lindley 1956; Chaloner & Verdinelli 1995) | Maximizes expected information gain $\mathbb{E}[\mathrm{KL}(p(\theta|y,d) \| p(\theta))]$. | Useful for choosing **safe sandbox exploration** propensities $e(a\mid H_t)$ when estimating $C^{\mathrm{advice}}$, not for blindly injecting uncertain advice into production tasks. |
| **Selective Prediction & Learning to Defer** (El-Yaniv & Wiener 2010; Madras et al. 2018; Mozannar & Sontag 2020) | Risk-coverage curves and Bayes-consistent surrogate losses for abstaining or deferring when expert error < model error. | Directly formalizes CLAR's `g_t in {0,1}` gate: **advise iff $\hat P(Y_a=1 \mid H_t, m) - \lambda_{\mathrm{harm}}\hat P(Y_a=0, Y_0=1 \mid H_t, m) > \hat P(Y_0=1 \mid H_t, m) + \lambda_{\mathrm{tok}}\ell(a_t)$**. |
| **Contextual Bandits with Abstention / Safe Bandits** (Auer et al. 2002; Dudík et al. 2014; Wu et al. 2016) | Doubly-robust (DR) off-policy evaluation and conservative UCB/LCB baselines guarantee no-worse-than-baseline safety with high probability. | Forms CLAR's **strongest zero-$C_{\mathrm{meta}}$ conventional competitor** and provides the mathematical basis for conservative lower-confidence-bound gating (`g_t = 1` only when LCB > 0). |
| **Human & Machine Advice Taking** (Bonaccio & Dalal 2006; Yaniv 2004; Bansal et al. 2021) | Advice discounting vs automation bias; complementary team performance fails when advisor errors correlate with or override correct recipient judgments. | Explains Round 5's `cfm_sys_03` & `cfm_math_04` failures: small LLMs exhibit **over-compliance / anchoring** on injected authoritative tokens (`VERIFIED_RULE`), making unconditional imperative framing dangerous. |
| **Multi-Agent & Emergent Communication / Referential Games** (Lewis 1969; Foerster et al. 2016; Lazaridou & Baroni 2020) | Signaling games require receiver-calibrated conventions; without shared grounding, channel capacity does not yield task alignment. | Unlike joint end-to-end MARL, CLAR communicates with a **frozen, independently trained** receiver $\mathcal L_m$ — so the sender alone must adapt its encoding $\mathcal E_f$ to the fixed receiver's decoding geometry! |
| **RAG, In-Context Learning & Context Interference** (Lewis et al. 2020; Shi et al. 2023; Liu et al. 2024 "Lost in the Middle") | Irrelevant or distractingly similar context degrades LLM reasoning ("distractor sensitivity", "premature anchoring"). | Confirmed empirically in Round 5 (`exact_ledger` and `semantic_rag` dropped `qwen3:4b` from `10/18` to `8/18` at `+62%` tokens). Motivates Round 6's `I_sem` interference metric and failure-triggered timing. |
| **Causal CATE / Uplift Modeling** (Rubin 1974; Athey & Imbens 2016; Künzel et al. 2019; Radcliffe & Surry 2011) | Uplift / CATE distinguishes "Persuadables" ($Y_1=1, Y_0=0$), "Sure Things" ($Y_1=1, Y_0=1$), "Lost Causes" ($Y_1=0, Y_0=0$), and **"Do-Not-Disturbs / Sleeping Dogs"** ($Y_1=0, Y_0=1$). | **Exact mathematical isomorphism to CLAR Round 6!** Advice should target *Persuadables* while abstaining on *Sure Things* (token waste) and strictly avoiding *Do-Not-Disturbs* ($p_{\mathrm{harm}}$). |
| **Algorithm Portfolios & Meta-Selection** (Rice 1976; Xu et al. 2008) | Selecting among solvers using cheap instance features often matches or beats complex meta-learners under fixed compute. | Explains Round 5 `H-R5-05` contradiction and anchors Round 6's bounded meta-learning stop condition (`H-R6-06`). |

---

## 3. Receiver-Conditioned Decision-Oriented Compression Objective

Combining Uplift/CATE with Rate-Distortion, CLAR Round 6 defines the **Receiver-Conditioned Advisory Compression Objective** for a fixed recipient $\mathcal L_m$ and semantic content $K_t$:
$$\max_{g_t \in \{0,1\},\ f \in \mathcal F,\ \ell \le \ell_{\max}} \ \mathbb{E}\!\left[g_t\Big(C_{\mathrm{completion}}^{\mathrm{advice}}(\mathcal E_f(K_t), H_t, m) - (\lambda_{\mathrm{harm}} - 1)\,\mathbb{I}[Y_0=1, Y_a=0] - \lambda_{\mathrm{tok}}\,\ell(\mathcal E_f(K_t))\Big)\right]$$
subject to:
1. **Factual Invariance:** $\mathrm{Facts}(\mathcal E_f(K_t)) \equiv \mathrm{Facts}(K_t)$ (no precondition stripping, no causal-status inflation).
2. **Safety Invariance:** $C_{\mathrm{safety}}^{\mathrm{advice}} \ge 0$.
3. **Observability Invariance:** Decision $(g_t, f)$ depends strictly on observable $(H_t, Q_t, B_t, m)$ and never on unobservable $Y_0$.

This formulation explicitly acknowledges that mutual information $I(A; Z \mid H_t, m)$ is only a heuristic proxy: the optimization target is strictly **externally verified recipient behavior**.
