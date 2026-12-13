# CLAR-Causal Formal Mathematical Semantics

**Document Status:** Stage A — Pre-Implementation Specification

---

## 1. Environment Structural Causal Model (SCM)

An environment is specified by a recursive Structural Causal Model:
$$\mathcal{M} = (U, X, F, P(U))$$
where:
- $U = \{U_1, \dots, U_n\}$ are exogenous noise/confounder variables with joint distribution $P(U)$ (allowing shared latent confounders $U_c$ across subsets of endogenous variables).
- $X = \{X_1, \dots, X_n\}$ are endogenous variables partitioned into observations $O_t$, actions $A_t = (A_{t,1}, \dots, A_{t,M})$, intermediate mediators $Z_t$, distractors/spurious cues $S_t$, and vector outcomes $\mathbf{R} = (R_1, \dots, R_K) \in \mathbb{R}^K$.
- $F = \{f_1, \dots, f_n\}$ are deterministic structural assignments $X_i = f_i(\mathrm{Pa}(X_i), U_i)$ defining a directed acyclic graph (DAG) $\mathcal{G}(\mathcal{M})$ over endogenous variables (plus bidirected edges where two variables share an unobserved $U_c$).

An **atomic intervention** $do(A_{t,m} = a)$ constructs the mutilated SCM $\mathcal{M}_{do(A_{t,m}=a)}$ by replacing the structural equation $f_{A_{t,m}}$ with the constant assignment $A_{t,m} := a$, while holding all other structural equations $f_j$ ($j \neq A_{t,m}$) and $P(U)$ unchanged.

---

## 2. Exact Definition of Behavioral Causal Credit

Let $H_t = (O_0, A_0, \dots, O_t)$ denote the **causal history strictly available at decision time $t$** (excluding future variables, future outcomes, and unobserved $U$), let $\pi_{\mathrm{down}}$ denote the declared downstream policy for steps $\tau > t$, and let $H_{\mathrm{eval}} \ge t$ denote the evaluation horizon.

The **Conditional Behavioral Causal Credit** of taking action $a$ versus explicit reference/comparison action $a'$ at time $t$ (optionally on channel $m$) with respect to objective $k \in \{1,\dots,K\}$ is:
$$C_{t,k}(a, a' \mid H_t; \pi_{\mathrm{down}}, H_{\mathrm{eval}})
\;=\;
\mathbb{E}_{\mathcal{M}, \pi_{\mathrm{down}}}\!\left[R_k^{(H_{\mathrm{eval}})} \,\middle|\, do(A_t = a), H_t\right]
\;-\;
\mathbb{E}_{\mathcal{M}, \pi_{\mathrm{down}}}\!\left[R_k^{(H_{\mathrm{eval}})} \,\middle|\, do(A_t = a'), H_t\right].$$

When comparing against a policy-baseline distribution $q(a' \mid H_t)$ (interventional baseline, e.g., uniform or behavior marginal under randomized probe), the **Baseline-Marginalized Interventional Credit** is:
$$\bar{C}_{t,k}(a \mid H_t; q) = \mathbb{E}_{a' \sim q(\cdot\mid H_t)}\!\left[C_{t,k}(a, a' \mid H_t)\right].$$

**Critical Non-Equivalence Rule:** The observational difference $\Delta^{\mathrm{obs}}_{t,k}(a, a' \mid H_t) = \mathbb{E}[R_k \mid A_t=a, H_t] - \mathbb{E}[R_k \mid A_t=a', H_t]$ equals $C_{t,k}(a,a'\mid H_t)$ **if and only if** the back-door criterion holds given $H_t$ (e.g., $A_t$ was randomized or all confounders of $(A_t, R_k)$ are observed in $H_t$ and properly adjusted). Whenever unobserved confounding exists (CC-03), $\Delta^{\mathrm{obs}} \neq C$ in general, and observational estimators MUST NOT be labeled causal effects.

---

## 3. Structured Credit Representation & Taxonomy of Causal Quantities

CLAR rejects collapsing credit into an additive scalar table. Instead, for an event set $\mathcal{E}$, mechanism set $\mathcal{V}$, objective set $\mathcal{K}$, and horizon $H$, CLAR represents structured credit as a **typed factorized tuple** (a sparse factor graph / functional-ANOVA interaction expansion plus structural posterior):
$$\mathcal{C} = \Big(\underbrace{\mathbf{C}^{(1)}}_{\text{main effects}},\; \underbrace{\mathbf{C}^{(2)}}_{\text{pairwise interactions}},\; \underbrace{\mathbf{C}^{\mathrm{med}}}_{\text{controlled/mediated}},\; \underbrace{\boldsymbol{\Sigma}^{\mathrm{epi}}, \boldsymbol{\Sigma}^{\mathrm{alea}}}_{\text{decomposed uncertainty}},\; \underbrace{\boldsymbol{\iota}}_{\text{identifiability status}}\Big)$$
where:
- $\mathbf{C}^{(1)}[e, m, k, h]$ estimates single-action interventional credit of event/mechanism $(e,m)$ on objective $k$ at horizon $h$.
- $\mathbf{C}^{(2)}[(e_1,m_1),(e_2,m_2), k, h]$ explicitly stores non-additive pairwise interaction indices (generalizing to higher-order sparse factors when warranted).
- $\boldsymbol{\iota}[e,m,k] \in \{\texttt{IDENTIFIABLE\_INTERVENTIONAL}, \texttt{IDENTIFIABLE\_BACKDOOR}, \texttt{PARTIALLY\_IDENTIFIED\_BOUNDS}, \texttt{NON\_IDENTIFIABLE}\}$ explicitly flags identifiability.

### Explicit Formal Distinction of the 11 Required Quantities

Let $R_{ab} = \mathbb{E}[R_k \mid do(A=a, B=b), H_t]$ for binary actions $a, b \in \{0,1\}$ (generalizing directly to discrete/continuous comparisons $(a,a'), (b,b')$):

| # | Quantity | Formal Definition | Identifiability / Notes |
|---|---|---|---|
| 1 | **Total Causal Effect (TE)** | $\mathrm{TE}_A(a,a') = \mathbb{E}[R_k\mid do(A=a)] - \mathbb{E}[R_k\mid do(A=a')]$ | Identifiable via randomized $do(A)$ or valid back-door adjustment. |
| 2 | **Controlled Direct Effect (CDE)** | $\mathrm{CDE}_A(a,a'; z) = \mathbb{E}[R_k\mid do(A=a, Z=z)] - \mathbb{E}[R_k\mid do(A=a', Z=z)]$ | Identifiable under joint intervention $do(A, Z)$ (or sequential back-door). |
| 3 | **Mediated / Indirect Effect (NIE / TIE)** | $\mathrm{NIE}_A = \mathbb{E}[R_k(a', Z(a))] - \mathbb{E}[R_k(a', Z(a'))]$; in linear no-interaction SCMs, $\mathrm{NIE} = \mathrm{TE} - \mathrm{CDE}$ | Layer-3 cross-world counterfactual; identifiable in linear/additive or sequential-ignorability regimes, otherwise non-identifiable even with randomized $A$ alone! |
| 4 | **Conditional Effect (CATE)** | $C_{t,k}(a,a'\mid H_t=h) = \mathbb{E}[R_k\mid do(A_t=a), H_t=h] - \mathbb{E}[R_k\mid do(A_t=a'), H_t=h]$ | Context-specific causal effect; heterogeneity vanishes if averaged into ATE. |
| 5 | **Synergistic Interaction ($I_{AB}$)** | $I_{AB} = R_{11} - R_{10} - R_{01} + R_{00}$ (super-additive when $I_{AB} > 0$, e.g., AND: $1-0-0+0 = +1$; XOR: $0-1-1+0 = -2$ vs parity sign flip) | Requires joint interventions $do(A,B)$ covering all 4 factorial cells; additive models force $I_{AB} \equiv 0$! |
| 6 | **Redundant Causes** | $R_{10} > R_{00},\; R_{01} > R_{00},\; R_{11} \approx \max(R_{10}, R_{01})$ so $I_{AB} < 0$ (e.g., OR: $1 - 1 - 1 + 0 = -1$) | Each cause is sufficient alone; joint effect is sub-additive. |
| 7 | **Inhibitory Contribution** | $C_{t,k}(a,a'\mid H_t) < 0$ (or $I_{AB} < 0$ where $B=1$ actively suppresses $A$'s positive effect, $R_{11} < R_{10}$) | Strictly distinguished from redundancy ($R_{11} < R_{10}$ vs $R_{11} = R_{10}$). |
| 8 | **Predictive but Non-Causal Association** | $\mathrm{Cov}(S_t, R_k) \neq 0$ while $\mathbb{E}[R_k\mid do(S_t=s)] - \mathbb{E}[R_k\mid do(S_t=s')] = 0$ | Occurs when $S_t$ is a descendant of a confounder or an effect of an earlier cause (CC-06). Zero causal credit despite high predictive $R^2$. |
| 9 | **Epistemic Uncertainty** | $\sigma_{\mathrm{epi}}^2 = \mathrm{Var}_{(\mathcal{G},\theta)\sim P(\cdot\mid\mathcal{D})}\!\big[C_{t,k}(a,a'; \mathcal{G}, \theta)\big]$ | Reducible via targeted interventions/data; stays strictly $> 0$ for non-identifiable parameters even as $N_{\mathrm{obs}} \to \infty$. |
| 10 | **Aleatoric Uncertainty** | $\sigma_{\mathrm{alea}}^2 = \mathbb{E}_{(\mathcal{G},\theta)\sim P(\cdot\mid\mathcal{D})}\!\big[\mathrm{Var}(R_k \mid do(A_t=a), H_t, \mathcal{G}, \theta)\big]$ | Irreducible exogenous noise variance $\mathrm{Var}(U_R)$; does not vanish with more interventions. |
| 11 | **Non-Identifiable Causal Quantity** | $\exists \mathcal{M}_1, \mathcal{M}_2 \in \mathcal{H}_{\mathrm{compat}}$ with $P_{\mathcal{M}_1}(\mathcal{D}) = P_{\mathcal{M}_2}(\mathcal{D})$ but $C^{\mathcal{M}_1} \neq C^{\mathcal{M}_2}$ | Formal obstruction (Bareinboim et al. 2022 CHT); CLAR must output posterior interval / abstain rather than point-fabricate. |

---

## 4. Causal Geometry & Representation Abstraction

Let a reservoir produce entangled state $h = \phi(Z_1, \dots, Z_n) \in \mathbb{R}^D$, and let $T: \mathbb{R}^D \to \mathbb{R}^m$ be a candidate geometry transformation mapping $h \mapsto (z'_1, \dots, z'_m)$.

We formalize the **Approximate Causal Abstraction Diagram** (Geiger et al. 2021, 2023):
$$T \circ F^{I_i(h_{\mathrm{src}})}(h_{\mathrm{base}}) \;\approx\; G^{do(Z_i = z_i^{\mathrm{src}})} \circ T(h_{\mathrm{base}})$$

Explicit specification of all 7 required objects:
1. **Concrete intervention family $\mathcal{I}_{\mathrm{conc}}$:** Subspace interchange interventions on reservoir coordinates: given transform $T$ with inverse/pseudoinverse $T^\dagger$ (e.g., orthogonal rotation $R \in O(D)$, sparse projection, or factorized slice $S_i$), replace coordinates in mechanism slot $i$ of base state $h_{\mathrm{base}}$ with those from source state $h_{\mathrm{src}}$:
   $$I_i(h_{\mathrm{base}}, h_{\mathrm{src}}) = h_{\mathrm{base}} + T_i^\dagger \big(T_i(h_{\mathrm{src}}) - T_i(h_{\mathrm{base}})\big).$$
2. **Abstract intervention family $\mathcal{I}_{\mathrm{abs}}$:** Atomic SCM interventions $do(Z_i = z_i^{\mathrm{src}})$ on latent environmental causal mechanism $Z_i$.
3. **Intervention map $\omega: \mathcal{I}_{\mathrm{conc}} \to \mathcal{I}_{\mathrm{abs}}$:** Bijection (up to mechanism permutation $\sigma \in S_M$) mapping slot-interchange $I_i$ to $do(Z_{\sigma(i)} = z_{\sigma(i)}^{\mathrm{src}})$.
4. **Abstraction map $T$:** Compared across 8 concrete families at matched parameter/compute budgets:
   - (G1) Fixed identity geometry ($T = I$, axis-aligned slices).
   - (G2) Learned static orthogonal/linear transform ($T(h) = R h$, DAS-style).
   - (G3) Context-dependent metric transform ($T(h; c) = W(c) h$, FiLM/bilinear gating).
   - (G4) Sparse mechanism-specific projections ($L_1$-regularized disjoint/sparse row supports $P_m h$).
   - (G5) Low-rank dynamic metric adaptation ($T(h; c) = (R_0 + U(c) V(c)^\top) h$, rank $r \ll D$).
   - (G6) Factorized latent state (block-diagonal reservoir with isolated mechanism blocks $h = [h^{(1)}; \dots; h^{(M)}]$).
   - (G7) Interchange Intervention Training (IIT, explicitly flagged as *privileged causal supervision* control!).
   - (G8) Unconstrained MLP representation + matched-capacity readout (control testing whether geometry beats mere readout expressiveness).
5. **Context distribution $\mathcal{P}_{\mathrm{ctx}}$:** Paired $(b, s) \sim \mathcal{P}_{\mathrm{env}} \times \mathcal{P}_{\mathrm{env}}$ drawn from both in-distribution and held-out OOD mechanism-shift contexts.
6. **Discrepancy metric $\delta_{\mathrm{abs}}$:**
   $$\delta_{\mathrm{abs}}(T) = \mathbb{E}_{(b,s) \sim \mathcal{P}_{\mathrm{ctx}},\, i}\!\left[\big\| \hat{\mathbf{R}}\big(F^{I_i(h_s)}(h_b)\big) - \mathbf{R}^*\big(do(Z_{\omega(i)} = Z_{\omega(i)}(s)), b\big) \big\|_2\right]$$
   paired with **Off-Target Leakage Discrepancy** $\delta_{\mathrm{leak}}(T)$ measuring unintended perturbation to non-intervened mechanisms $j \neq \omega(i)$!
7. **Commutativity conditions:** The diagram commutes exactly ($\delta_{\mathrm{abs}} = 0, \delta_{\mathrm{leak}} = 0$) iff $T(h)$ is surjective onto $(Z_1, \dots, Z_M)$, $T_i(h)$ depends functionally only on $Z_{\omega(i)}$, and downstream dynamics $F$ and readout $V$ respect the induced equivalence classes under $\mathcal{I}_{\mathrm{conc}}$.

---

## 5. Five Distinct Notions of Time & Numerical Decay Precision

CLAR strictly forbids conflating logical ticks with physical time. Every event and state transition tracks five distinct clocks:

| Clock | Symbol | Units | Meaning |
|---|---|---|---|
| **Hardware execution time** | $t_{\mathrm{hw}}$ | microseconds ($\mu$s) | Wall-clock time spent executing kernels / PCIe transfers on CPU, e150, e75 |
| **Neuronal simulation time** | $t_{\mathrm{sim}}$ | seconds (s) or ticks | Continuous/discrete integration step of reservoir dynamics $F$ |
| **Environmental event time** | $t_{\mathrm{env}}$ | seconds (s) | Physical timestamp of external environment observations/actions; inter-event gap $\Delta t_{\mathrm{env}} = t_{\mathrm{env}}^{(k)} - t_{\mathrm{env}}^{(k-1)}$ |
| **Persistent memory update time** | $n_{\mathrm{mem}}$ | count (integer writes) | Number of selective writes where $g_t > \epsilon_g$ (decoupled from idle ticks & distractors!) |
| **Synaptic learning time** | $n_{\mathrm{learn}}$ | count (updates) | Number of retrospective weight/posterior updates triggered by verified outcomes |

### Explicit Physical-Time Decay & BF16 / Q12 Quantization Limit

For timescale bank $\tau_1 < \tau_2 < \dots < \tau_L$ (units: seconds), physical decay across interval $\Delta t = \Delta t_{\mathrm{env}}$ is:
$$\alpha_\ell(\Delta t) = \exp(-\Delta t / \tau_\ell).$$

**Exact Quantization Hazard (Derived & Verified Empirically in CC-02 & CC-11):**
- In **IEEE BF16** (1 sign bit, 8 exponent bits, **7 explicit mantissa bits**), the machine epsilon below $1.0$ is $2^{-8} \approx 3.90625 \times 10^{-3}$, so round-to-nearest-even satisfies:
  $$\mathrm{bf16}\big(\exp(-\Delta t/\tau_\ell)\big) = 1.0 \quad \Longleftrightarrow \quad \frac{\Delta t}{\tau_\ell} < 2^{-9} \approx 1.953 \times 10^{-3}$$
  (strictly, $1 - \exp(-x) < 2^{-9}$ rounds to `1.0`, causing **zero decay / infinite retention stall** whenever $\tau_\ell > 512\,\Delta t$!).
- In **Q12 fixed-point** (12 fractional bits, step $2^{-12} \approx 2.44 \times 10^{-4}$), rounding to `1.0` occurs when $\Delta t/\tau_\ell < 2^{-13} \approx 1.22 \times 10^{-4}$ ($\tau_\ell > 8192\,\Delta t$) for RNE, or $< 2^{-12}$ for truncation.
- **Mitigation evaluated in CLAR:** **Lazy exact physical-time updates** — store last-updated timestamp $t_{\mathrm{last}}$ in FP32/FP64 on Callosum and apply $\exp(-(t_{\mathrm{now}} - t_{\mathrm{last}})/\tau_\ell)$ only on active events (when $\Delta t$ is large enough to avoid rounding-to-unity), or accumulate sub-ULP log-decay in FP32!

---

## 6. Vector-Valued Multi-Objective Valuation & Decision Boundary

Outcome vector $\mathbf{R}_t \in \mathbb{R}^K$ preserves independent channels:
$$\mathbf{R}_t = \big(R_{\mathrm{accuracy}},\, R_{\mathrm{completion}},\, R_{\mathrm{efficiency}},\, R_{\mathrm{learning}},\, R_{\mathrm{robustness}}\big)$$
(or $K \ge 2$ explicit independent objective channels in synthetic environments).

- **Valuation $V$ and Credit $C$ are strictly vector-valued:** No scalar dot-product $\mathbf{w}^\top \mathbf{R}$ is permitted inside $F, E, P, V,$ or $C$.
- **Declared Decision Boundary ($\pi$ only):** Action selection at $\pi$ receives an explicit `DecisionSpec` supporting four modes:
  1. `pareto_dominance`: filters to non-dominated actions $\mathcal{A}_{\mathrm{ND}} = \{a : \nexists a' \text{ s.t. } \hat{\mathbf{R}}(a') \succ \hat{\mathbf{R}}(a)\}$ (incorporating uncertainty bounds).
  2. `constrained`: maximizes primary objective $k^*$ subject to $\hat{R}_j(a) - \beta \hat{\sigma}_j(a) \ge c_j$ for constraint channels $j \in \mathcal{K}_{\mathrm{con}}$.
  3. `lexicographic`: orders actions sequentially by priority channels $(k_1, k_2, \dots)$ with tolerance bands $\epsilon_j$.
  4. `context_nonlinear_or_linear_scalarization`: explicit utility $u(\hat{\mathbf{R}}(a); c)$ (e.g., Chebyshev / Nash / linear baseline) applied *only* inside $\pi$.

As proved by Roijers et al. (2013) and Hayes et al. (2022), linear scalarization $\mathbf{w}^\top \mathbf{R}$ cannot select deterministic Pareto-optimal actions in non-convex regions of the Pareto front. CLAR verifies this experimentally and tests whether preserving vector credit channels also accelerates adaptation when one objective's mechanism changes (CC-07).
