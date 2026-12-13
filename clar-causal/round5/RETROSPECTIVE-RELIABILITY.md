# CLAR-Causal Round 5 — Reliable Retrospective Inference (`R5-02`)

> **Classification:** Confirmed Experimental Result (`n = 60` independent confirmation seeds `[59001..59060]`, `H-R5-02: PARTIALLY_SUPPORTED`).

---

## 1. Forensic Root Cause of Round 4 Seed `49012` & Round 5 Architecture

In `CLAR-R5-00`, forensic analysis proved Round 4's failed seed `49012` (`MAE = 1.9317`, `recall = 0.6111`) occurred because in-sample training MSE overfit `learned_key_rank = 5` when the 4th true singular value (`0.8014`) approached noise mode 5 (`0.6893`), and unweighted Procrustes assigned unit weight `1.0` to the pure-noise mode.

`ReliableRetrospectiveInferer` ([reliable_retrospective.py](retrospective/reliable_retrospective.py)) resolves this via:
1. Signal-safe candidate whitening (inverting ill-conditioned mixing $\kappa=10$ without whitening `X_cue`'s noise nullspace) followed by per-event unit-sphere normalization (eliminating norm shortcuts).
2. Projected-subspace cosine matching ($\hat k_t = U_r^\top x_t$ vs $\hat q = V_r^\top c$) decoupling key retrieval from orthogonal payload norms.
3. Internal 80/20 cross-validation over `(rank r, shrinkage alpha)` with bulk noise-floor singular-value shrinkage $w_k = \max(0, 1 - (\alpha \sigma_{\text{noise}} / \sigma_k)^2)$ and deterministic temperature annealing across $H = 5$ diverse hypotheses aggregated into posterior $P(C_t \mid H_T)$.
4. **Historical Seed `49012` Dev-Only Cure Verification** (`norm_invariant=False` Euclidean Gaussian-key mode, `em_iters=22`, explicitly disclosed): `MAE` dropped **`1.9317 -> 0.1995` (`9.7×` reduction)**, `recall` rose **`61.11% -> 97.92%`**, and CV recovered exact **`rank = 4`**.

---

## 2. One-Shot Confirmation Reliability Results (`n = 60` Independent Seeds)

Every seed `[59001..59060]` is reported with zero exclusions (`verify_complete_seed_report`, `MUT-R5-12`). Failure rule preregistered in `protocol_r5_confirm.json`: `MAE >= 0.35 or recall < 0.90`.

| Adversarial Regime | Seeds | Failures | Exact CP 95% UB | Mean MAE | Median MAE | **Worst MAE** | Mean Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`equal_norm` (Primary)** | 60 | **2 / 60** | `0.1012` | **`0.1332`** | `0.1351` | **`0.1958`** | `0.9777` |
| `low_norm_signal` (`0.35×` signal) | 60 | **1 / 60** | `0.0766` | **`0.1422`** | `0.1397` | **`0.2095`** | `0.9688` |
| `rotated_reflected` ($\det = \pm 1$) | 60 | **2 / 60** | `0.1012` | **`0.1332`** | `0.1351` | **`0.1963`** | `0.9777` |
| `ill_conditioned` ($\kappa = 10$) | 60 | **3 / 60** | `0.1242` | `0.1995` | `0.1973` | **`0.3029`** | `0.9622` |
| `nonlinear_obs` ($\tanh$ warp) | 60 | **0 / 60** | **`0.0487`** | **`0.1452`** | `0.1446` | **`0.1889`** | `0.9817` |

- **Ambiguous / Non-Identifiable Regime (`n = 20`):** Posterior Shannon entropy = **`0.8473`** (**`2.99×`** higher than identifiable regimes, exceeding `>= 2×` target!), calibrated abstention rate = **`98.8%`**, outcome MAE = **`0.0878`**.

### Honest Verdict on `H-R5-02`: `PARTIALLY_SUPPORTED`
- **Major Progress:** Catastrophic MAE tail failures (like Round 4's `MAE = 1.932`) were **100% eliminated across all 300 confirmation runs** — the single worst MAE across all 60 `equal_norm` seeds was **`0.1958`** (well below `0.35`!), primary mean MAE was **`0.1332 < 0.15`**, and `nonlinear_obs` achieved **`0/60` (`CP 95% UB = 0.0487 < 0.05`)**.
- **Why NOT `CONFIRMED`:** On `equal_norm`, `2/60` seeds dipped slightly below the `0.90` recall threshold (despite `MAE <= 0.1958`), yielding exact Clopper-Pearson 95% UB `0.1012 >= 0.05` (and `1/60`, `2/60`, `3/60` on `low_norm`, `rotated`, `ill_conditioned`). Per strict preregistered criteria, `H-R5-02` is classified **`PARTIALLY_SUPPORTED`**.

![R5-02 n=60 Retrospective Reliability](diagrams/fig_r5_02_retrospective_n60_reliability.png)
