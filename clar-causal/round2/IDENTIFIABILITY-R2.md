# CLAR-Causal Round 2 Identifiability Analysis (`IDENTIFIABILITY-R2`)

---

## 1. Identifiability Boundaries Across Round 2 Environments

| Experiment | Regime / Condition | Identifiability Status | Formal Justification |
|---|---|---|---|
| **R2-02 (Hidden Mechanisms)** | Obs-only, i.i.d. Gaussian $Z$, orthogonal mixing $X = Q Z$ | **NON-IDENTIFIABLE** (up to $O(K)$) | Rotational invariance of isotropic Gaussian $\mathcal{N}(0, I_K)$ (Locatello et al., 2019). Any orthogonal $R Q Z$ has identical $P(X)$. |
| **R2-02** | Known single-node intervention targets $do(Z_j)$ + invertible linear mixing $X = A Z$ | **IDENTIFIABLE** (exact columns up to sign/scale) | Interventional shift $\Delta \Sigma_j = \mathrm{Cov}(X\mid do(Z_j)) - \mathrm{Cov}(X\mid\text{obs})$ has rank-1 dominant eigenvector parallel to $A_{\cdot j}$. |
| **R2-02** | Unknown single-node intervention targets across $K$ distinct regimes + invertible linear mixing | **IDENTIFIABLE up to permutation** | Clustering rank-1 shift directions across regimes recovers $\{A_{\cdot 1}, \dots, A_{\cdot K}\}$ up to permutation $\Pi \in S_K$. |
| **R2-02** | Paired trajectories $(X, X^{do(Z_j)})$ + sparse nonlinear mixing | **IDENTIFIABLE up to smooth elementwise map & permutation** | Paired difference $X^{do(Z_j)} - X$ directly exposes the support and direction of $\partial \phi / \partial Z_j$. |
| **R2-02** | Non-invertible mixing ($D_x < K$ or rank-deficient projection) | **NON-IDENTIFIABLE (Information-Theoretically Bounded)** | Nullspace $\ker(\phi) \neq \{0\}$ destroys at least $K - \mathrm{rank}(\phi)$ latent dimensions; no algorithm can recover lost degrees of freedom. |
| **R2-04 (Unannounced Shift)** | Single-mechanism shift $f_j \to f'_j$ with persistent exploration over $A$ | **IDENTIFIABLE** | Interventional residual covariance $\mathrm{Cov}(r_t - \hat{r}_t, A_{t,j})$ spikes selectively for $j$ and remains 0 for $j' \neq j$. |
| **R2-04** | Unidentifiable shift (pure exogenous shift $\Delta U$ when $A$ is held constant / confounded) | **NON-IDENTIFIABLE** | Cannot distinguish shift in $f_j(A_j)$ from shift in unobserved baseline $U$ without interventional variation in $A_j$; CLAR must flag ambiguity! |
| **R2-06 (Higher-Order)** | Order-$k$ Möbius interaction $I_S$ when all $2^{|S|}$ factorial cells are visited | **IDENTIFIABLE** | Exact linear bijection between $2^{|S|}$ interventional cell means and Möbius coefficients. |
| **R2-06** | 3-way XOR when only single-action interventions (marginalizing others) are observed | **NON-IDENTIFIABLE** | All 1-way and 2-way marginals are identically 0.5; joint 3-action interventions are required. |
| **R2-08 (Uncertainty)** | Observationally equivalent pair $(\mathcal{M}_1, \mathcal{M}_2)$ on $\mathcal{D}_{\mathrm{obs}}$ only | **NON-IDENTIFIABLE** (Manski bounds $[-0.15, +0.85]$) | Exact $\mathrm{KL}(P_{\mathcal{M}_1}(X) \,\|\, P_{\mathcal{M}_2}(X)) = 0$. |
| **R2-08 (Misspecified Class)** | True SCM is nonlinear/XOR $\mathcal{M}^* \notin \mathcal{H}_{\mathrm{linear}}$ | **MISSPECIFIED** | Closed parametric posteriors over $\mathcal{H}_{\mathrm{linear}}$ yield false certainty ($\text{ECE} \gg 0$); open-world misspecification detector $H_{\mathrm{misspec}}$ MUST flag structural mismatch and abstain! |

---

## 2. Separating Loss of Identifiability from Failure of Optimization

Throughout Round 2, every experiment explicitly pairs each environment with an **analytical identifiability flag** AND an **exact/oracle positive control**:
- When an environment is **non-identifiable** (e.g., R2-02 obs-only Gaussian or non-invertible mixing, R2-04 unidentifiable shift, R2-08 obs-equiv without `do`), even the oracle fails point recovery and **success is defined as high epistemic uncertainty / abstention**.
- When an environment IS **identifiable** (e.g., R2-02 known/unknown linear interventions, R2-05 delayed credit with exact ledger), any shortfall below the positive control is diagnosed cleanly via inference-only interventions as **optimization failure, retrieval failure, or capacity bottleneck**—never hand-waved as "noise".
