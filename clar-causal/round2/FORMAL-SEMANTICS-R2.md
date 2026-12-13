# CLAR-Causal Round 2 Formal Semantics (`FORMAL-SEMANTICS-R2`)

---

## 1. Hidden-Mechanism Discovery & Equivalence Classes (`R2-02`)

Let latent causal mechanisms evolve according to an SCM $\mathcal{M}_Z = (U, Z, F_Z, P(U))$ with $K$ independent or sparsely coupled latent causal variables $Z_t = (Z_{t,1}, \dots, Z_{t,K})$, observed only through a mixing map:
$$X_t = \phi(Z_t, C_t) + \epsilon_t, \qquad X_t \in \mathbb{R}^{D_x}.$$

An encoder $E: \mathbb{R}^{D_x} \to \mathbb{R}^K$ recovers the hidden causal decomposition **up to signed permutation and scaling** $(\Pi, \Lambda)$ iff there exists a permutation matrix $\Pi \in \mathcal{P}_K$ and invertible diagonal $\Lambda$ such that $\hat{Z} \approx \Lambda \Pi Z$.

We quantify recovery using **Mean Correlation Coefficient (MCC)** optimized over all $K!$ permutations via Hungarian linear-sum assignment:
$$\mathrm{MCC}(Z, \hat{Z}) = \max_{\pi \in S_K} \frac{1}{K} \sum_{i=1}^K \left|\mathrm{Corr}(Z_i, \hat{Z}_{\pi(i)})\right|$$
paired with **Interventional Disentanglement Score (IDS)**: under single-mechanism intervention $do(Z_j = z')$, the ratio of target shift $|\Delta \hat{Z}_{\pi(j)}|$ to off-target shift $\max_{k \neq j} |\Delta \hat{Z}_{\pi(k)}|$!

### Identifiability Across the 6 Information Regimes
1. **Obs-only (i.i.d. Gaussian):** Provably **non-identifiable** up to arbitrary orthogonal rotation $O(K)$ (Locatello et al., 2019; Darmois-Skitovich). High MCC is impossible without non-Gaussianity/interventions.
2. **Obs + Randomized Actions:** Identifiable for action-driven mechanisms if actions map injectively to latent mechanisms (even when observation mixing $\phi$ is unknown!).
3. **Known Intervention Targets (`do(Z_j)` tagged):** Identifies exact column/subspace of each intervened mechanism via interventional covariance difference $\Delta \Sigma_j = \mathrm{Cov}(X \mid do(Z_j)) - \mathrm{Cov}(X \mid \text{obs})$ (rank-1 update along column $A_{\cdot j}$ for linear $\phi(Z) = A Z$!).
4. **Unknown Intervention Targets (sparse single-node shifts per regime):** Identifiable **up to permutation** (Ke et al. 2020; Lachapelle et al. 2022) via sparse low-rank shift clustering across interventional regimes!
5. **Paired Intervention Trajectories ($X, X^{do(Z_j)}$):** Identifies Jacobian column $\frac{\partial \phi}{\partial Z_j}$ even for sparse nonlinear mixing!
6. **Multi-Environment Mechanism Shifts:** Identifies invariant vs. shifted causal mechanisms via variance-shift / ICA across environments; fails cleanly when $\phi$ is **non-invertible** ($D_x < K$ or rank-deficient projection, where exact information loss bounds recovery).

---

## 2. Matched-Supervision Causal Geometry Abstraction (`R2-03`)

Given concrete reservoir representation $h \in \mathbb{R}^D$, abstraction map $T: \mathbb{R}^D \to \mathbb{R}^K$, concrete intervention family $I_i(h_{\mathrm{base}}, h_{\mathrm{src}})$, and abstract intervention family $J_i(z_{\mathrm{base}}, z_{\mathrm{src}})$ (swapping coordinate $i$ of $z$), we evaluate **four non-trivial metrics**:
1. **Latent Abstraction Discrepancy:**
   $$\mathcal{E}_{\mathrm{abs}} = \mathbb{E}_{(b,s),\, i}\!\left[\big\| T(I_i(h_b, h_s)) - J_i(T(h_b), T(h_s)) \big\|_2\right].$$
2. **Downstream Outcome Consistency (Unmasked Shared Readout $V$):**
   $$\mathcal{E}_{\mathrm{out}} = \mathbb{E}_{(b,s),\, i}\!\left[\big\| V(I_i(h_b, h_s)) - \mathbf{R}^*(do(Z_i = Z_i(s)), b) \big\|_2\right].$$
3. **Unmasked Off-Target Perturbation:** $\mathcal{E}_{\mathrm{off}} = \mathbb{E}_{(b,s),\, i, j \neq i}\!\big[|V_j(I_i(h_b, h_s)) - V_j(h_b)|\big]$ evaluated through a **dense unmasked** predictor $V$ (explicitly forbidding disjoint-head zero-leakage tricks!).
4. **Novel Intervention Composition Generalization:** Train **only** on single-mechanism interventions $\{do(Z_1), do(Z_2)\}$; evaluate on **unseen simultaneous composite interventions** $do(Z_1 = z_1', Z_2 = z_2')$!

---

## 3. Unannounced Mechanism Replacement (`R2-04`)

A continuous online stream generates $(X_t, A_t, \mathbf{R}_t)$ from $\mathcal{M} = (f_1, \dots, f_M)$. At an **unknown time $t^* \in [T_1, T_2]$**, an **unknown subset** $S_{\mathrm{shift}} \subseteq \{1,\dots,M\}$ changes: $f_j \to f'_j$. The learner receives **zero** notification of $t^*$, **zero** mechanism ID, and **zero** reset flag.

Bayesian Online Mechanism Change-Point Detection (BOCPD-style over mechanism residual log-likelihoods + interventional sensitivity attribution):
- Maintain per-mechanism online run-length / CUSUM log-likelihood ratio:
  $$S_{t, m} = \max\!\left(0,\; S_{t-1, m} + \ell_{\mathrm{alt}}(e_{t,m}) - \ell_{\mathrm{null}}(e_{t,m}) - \kappa\right)$$
  where $e_{t,m}$ is the attribution-weighted residual on mechanism $m$ (for multi-output or **coupled single-output** sums $R = \sum_m f_m(A_m, X)$, the learner attributes sudden prediction error to specific actions $A_m$ via rolling interventional residual correlation $\mathrm{Cov}(r_t - \hat{r}_t, 2A_{t,m}-1)$!).
- Only when $S_{t,m} > \theta_{\mathrm{detect}}$ does CLAR selectively unlock/increase plasticity for mechanism $m$ while preserving unaffected mechanisms $m' \neq m$!

---

## 4. Higher-Order Möbius Causal Interaction Expansion (`R2-06`)

For $M$ binary action/event channels $A = (A_1, \dots, A_M) \in \{0,1\}^M$, let $R(S) = \mathbb{E}[R \mid do(A_S = 1, A_{[M]\setminus S} = 0)]$. The **exact Möbius inverse** (unique non-additive causal interaction decomposition) is:
$$I_S = \sum_{T \subseteq S} (-1)^{|S| - |T|} R(T), \qquad \text{recovering exactly}\quad R(A) = \sum_{S \subseteq \{i: A_i=1\}} I_S.$$
- Order 1 ($|S|=1$): baseline main effects $I_{\{i\}} = R(\{i\}) - R(\emptyset)$.
- Order 2 ($|S|=2$): pairwise interaction $I_{\{i,j\}} = R_{11} - R_{10} - R_{01} + R_{00}$.
- Order 3 ($|S|=3$): **pure 3-way synergy**
  $$I_{\{1,2,3\}} = R_{111} - R_{110} - R_{101} - R_{011} + R_{100} + R_{010} + R_{001} - R_{000}.$$
  For 3-way parity (`A1 XOR A2 XOR A3`), **all** order-1 and order-2 marginal effects under uniform interventions are identically $0$, while $|I_{\{1,2,3\}}| = 4$!
- **Contrast with Shapley:** Shapley value $\phi_i$ forces an additive partition $\sum_i \phi_i = R([M]) - R(\emptyset)$ that **erases** the distinction between synergy ($I_{12}=+1$), redundancy ($I_{12}=-1$), and 3-way parity!
- **Sparse Scaling:** For larger $M$, CLAR uses $L_1$/orthogonal-matching-pursuit sparse hypergraph screening over candidate subsets up to order $k_{\max} \le 3$, with $O(M^2)$–$O(M^3)$ complexity rather than $O(2^M)$.

---

## 5. Deep Modular Local Learning: Three Distinct Credit Quantities (`R2-07`)

For a deep causal chain $O \xrightarrow{W_1} H_1 \xrightarrow{W_2} H_2 \xrightarrow{W_3} \dots \xrightarrow{W_L} \hat{R}$:
1. **Behavioral Credit** $C_{t,k}(a,a')$: Counterfactual effect of external action $a$ vs. $a'$ on outcome $R_k$.
2. **Synaptic Credit** $\Delta W_\ell$: Local update applied to module $\ell$'s weights using local pre/post eligibility traces $e_\ell$ and structured Callosum learning signals $L_\ell$.
3. **Parameter-Gradient Accuracy** $\cos(\Delta W_\ell, -\nabla_{W_\ell}\mathcal{L}_{\mathrm{BPTT}})$: Alignment with exact end-to-end BPTT gradient (verified via central finite differences $(\mathcal{L}(W+\epsilon E)-\mathcal{L}(W-\epsilon E))/(2\epsilon)$ to $<10^{-6}$!).

As depth $L$ increases, random feedback alignment (DFA) / local e-prop may maintain low behavioral credit error *only* if downstream layers align to feedback directions (feedback alignment) or if causal structure is shallow; under deep nonlinear composition + entanglement + delay, local rules can degrade sharply—which `R2-07` explicitly maps rather than hides!

---

## 6. Misspecification-Aware Bayesian Posterior & Effective Dimensionality (`R2-08`, `R2-09`)

1. **Misspecified Hypothesis Classes (`R2-08`):** Standard Bayesian posteriors over a closed finite library $\mathcal{H} = \{H_1, \dots, H_K\}$ force $\sum_{k=1}^K P(H_k \mid \mathcal{D}) = 1$, causing **catastrophic overconfidence** when the true data-generating SCM $\mathcal{M}^* \notin \mathcal{H}$! CLAR augments $\mathcal{H}$ with an explicit **open-world / nonparametric GP-or-saturated fallback hypothesis $H_{\mathrm{misspec}}$** plus a posterior predictive $p$-value / log-likelihood ratio check: when every parametric hypothesis fails goodness-of-fit ($p_{\mathrm{gof}} < \alpha$), probability mass shifts to $H_{\mathrm{misspec}}$, inflating epistemic uncertainty and triggering abstention rather than confident error!
2. **Effective Dimensionality (`R2-09`):** Given centered activation matrix $Z \in \mathbb{R}^{N \times D}$ with covariance $C = \frac{1}{N} Z^\top Z$,
   $$D_{\mathrm{eff}}(Z) = \frac{(\operatorname{Tr} C)^2}{\operatorname{Tr}(C^2)} = \frac{(\sum_i \lambda_i)^2}{\sum_i \lambda_i^2} \in [1, D],$$
   computed separately at the representation ($H$), retrieval ($M$), and credit ($C$) boundaries!
