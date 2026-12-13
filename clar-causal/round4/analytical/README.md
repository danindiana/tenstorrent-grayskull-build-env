# Analytical Mechanisms Pointer

Analytical causal estimators, orthogonal polynomial basis expansions (Hermite/Legendre/ANOVA), and exact historical provenance operators for Round 4 are implemented in:
- `../interactions/generalized_discovery.py` (`R4-04`)
- `../salience/adversarial_salience.py` (`R4-02`, norm-free directional SVD)
- `../salience/retrospective_discovery.py` (`R4-03`, exact ledger Procrustes EM)
- `../hybrid/minimality_benchmark.py` (`R4-06`, Family A Classical-Only & Family C Minimal Hybrid)
- `../solver-selection/adaptive_solver.py` (`R4-07`, `O1_LinearRidge`, `O2_BayesianConjugate`, `O3_SparseHermitePoly`, `O5_ChangePointAdaptive`)
