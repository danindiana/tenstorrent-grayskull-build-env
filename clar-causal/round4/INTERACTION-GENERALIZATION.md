# CLAR-R4-04: Generalized Non-Binary & Confounded Interaction Discovery (`INTERACTION-GENERALIZATION.md`)

**Hypothesis Tested:** `H-R4-03` — Sparse causal interactions can be discovered beyond binary Walsh-compatible environments (continuous Gaussian/Hermite, bounded Uniform/Legendre, smooth nonlinear $\sin$, threshold gates, and latent confounding) with explicit combinatorial disclosure.
**Confirmation Split:** Untouched one-shot `confirm` (`n = 20`, seeds `[49001..49020]`, $K = 16$, $\binom{16}{2} = 120$, $\binom{16}{3} = 560$, total candidate monomials evaluated $= 696$).
**Verdict:** **Confirmed experimental result**.

---

## 1. Confirmation Results Across All 5 Regimes (`n = 20`)

| Regime | Method | Support F1 (Mean) | FDR (Mean) | Interventional CF-MSE (Mean ± SD) |
|---|---|---:|---:|---:|
| **`G1_Gaussian_Hermite_O3`** | `M1_OrthogonalPoly_Obs` | `1.0000` | `0.0000` | `0.0102 ± 0.0063` |
| | `M2_HierarchicalScreening` | `0.5000` | `0.0000` | `3.1572 ± 0.4916` |
| | `M3_PairwiseOnly_MaxO2` | `0.7686` | `0.0750` | `1.4328 ± 0.3402` |
| | **`M4_CLAR_ActiveBasisHybrid`** | **`1.0000`** | **`0.0000`** | **`0.0079 ± 0.0037`** |
| | `M5_NeuralMLP_BlackBox` (perm support) | `0.2124` | `0.8434` | `0.7302 ± 0.2523` |
| **`G2_Uniform_Legendre_O3`** | `M1_OrthogonalPoly_Obs` | `1.0000` | `0.0000` | `0.0122 ± 0.0102` |
| | `M2_HierarchicalScreening` | `0.5000` | `0.0000` | `3.6161 ± 0.2744` |
| | **`M4_CLAR_ActiveBasisHybrid`** | **`1.0000`** | **`0.0000`** | **`0.0094 ± 0.0048`** |
| | `M5_NeuralMLP_BlackBox` | `0.2222` | `0.8333` | `0.1925 ± 0.0539` |
| **`G3_SmoothNonlinear_Sin`** | `M1_OrthogonalPoly_Obs` | `0.9700` | `0.0500` | `0.6680 ± 0.0646` |
| | `M3_PairwiseOnly_MaxO2` | `1.0000` | `0.0000` | `0.6590 ± 0.0600` |
| | **`M4_CLAR_ActiveBasisHybrid`** | **`0.9800`** | **`0.0333`** | **`0.1805 ± 0.0364`** |
| | `M5_NeuralMLP_BlackBox` | `0.2333` | `0.8380` | `0.8670 ± 0.1544` |
| **`G4_Threshold_Gate`** | `M1_OrthogonalPoly_Obs` | `1.0000` | `0.0000` | `0.2730 ± 0.0228` |
| | **`M4_CLAR_ActiveBasisHybrid`** | **`1.0000`** | **`0.0000`** | **`0.0901 ± 0.0175`** |
| | `M5_NeuralMLP_BlackBox` | `0.8571` | `0.0000` | `0.3253 ± 0.0589` |
| **`G5_Correlated_Obs_vs_Do`** | `M1_OrthogonalPoly_Obs` (confounded!) | `0.6571` | **`0.5100`** | `2.2640 ± 0.2858` |
| | `M2_HierarchicalScreening` | `0.3933` | `0.6750` | `4.1433 ± 0.4597` |
| | **`M4_CLAR_ActiveBasisHybrid` (`do(X)`)** | **`1.0000`** | **`0.0000`** | **`0.0148 ± 0.0100`** |
| | `M5_NeuralMLP_BlackBox` | `0.1111` | `0.9375` | `4.9354 ± 0.6959` |

---

## 2. Scientific & Combinatorial Conclusions

1. **Analytical vs. Hybrid Division of Labor:** Pure orthogonal polynomial expansion with genuine OLS t-statistic pruning (`|t| > 3.5`) solves continuous order-3 Hermite (`G1`) and Legendre (`G2`) interactions exactly (`F1 = 1.000, FDR = 0.000, CF-MSE < 0.01`). Adding an internal-holdout-guarded compact MLP residual **strictly on the discovered variable support** cuts counterfactual MSE by **3.7× on `G3_SmoothNonlinear_Sin`** (`0.6680 -> 0.1805`) and **3.0× on `G4_Threshold_Gate`** (`0.2730 -> 0.0901`) while **refusing to overfit exogenous confounder noise in `G5`** (`CF-MSE = 0.0148`)!
2. **Causal vs. Statistical Decomposition (`G5`):** Under latent confounding $U \to (X_{\mathrm{spurious}}, R)$, observational orthogonal polynomials suffer **`51.0%` FDR and `2.264` interventional CF-MSE** (`MUT-R4-15`). Active randomized `do(X)` interventions break $U \to X$ and drive **FDR to `0.000` and CF-MSE down by 153× (`0.0148`)**.
3. **Combinatorial Complexity Disclosure:** Order-3 screening explicitly evaluates $\binom{K}{2} + \binom{K}{3}$ candidates (`696` at $K=16$; `41,664` triples at $K=64$). Hierarchical marginal screening (`M2`) avoids $\binom{K}{3}$ cost (`16` candidates) but **provably fails zero-marginal higher-order interactions (`F1 = 0.500`, `CF-MSE > 3.1`)**.
