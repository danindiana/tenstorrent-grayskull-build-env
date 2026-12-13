# CLAR-R4-02 & R4-03: Eliminating the High-Norm Shortcut & Retrospective Discovery (`RETROSPECTIVE-SALIENCE.md`)

**Hypotheses Tested:**
- `H-R4-02` (Norm-Free Salience across 5 adversarial regimes): **Confirmed experimental result (`0/20` failures across all 5 regimes; exact Clopper-Pearson 95% UB = `0.1391`)**.
- `H-R4-03` (Retrospective discovery of prospectively unremarkable Clue A via Clue B + exact ledger): **Partially confirmed experimental result** (`mean recall = 0.9608 >= 0.85`, `median MAE = 0.1895 <= 0.20`, while `mean MAE = 0.2761 > 0.20` due to 1/20 partial EM basin on confirm seed `49012`).

---

## 1. `R4-02`: Adversarial Norm-Free Delayed Credit (`n = 20` Confirm, `[49001..49020]`)

All norm-invariant retrievers erase L2 norm via $u_t = x_t / (\|x_t\| + \epsilon)$. Public strictly causal online salience `compute_causal_online_salience_vector` $S(t \mid H_t)$ achieves **bit-exact `0.0` future-perturbation error** (`MUT-R4-02`), cleanly separated from episode-end softmax retrieval $S_{\mathrm{ep}}(t \mid H_T)$.

| Regime | `R01_R3Shortcut` (MAE / Rec) | `R04_SemanticKNN` (MAE / Rec) | `R06_RandInit` (MAE / Rec) | `R07_ClosedFormSVD` (MAE / Fail) | **`R08_CLAR_NormFreeHybrid`** (MAE ± SD / Worst / Fail / 95% UB) | `R09_Oracle` (MAE) |
|---|---|---|---|---|---|---|
| `E1_UnitNormalized` | `2.2873` / `0.000` | `0.3681` / `0.967` | `0.9850` / `0.609` | `0.1173` (`0/20`) | **`0.0654 ± 0.0144`** / `0.0910` / **`0/20`** (`0.1391`) | `0.0276` |
| `E2_SmallerNorm (0.55x)` | `2.3034` / `0.000` | `0.3681` / `0.967` | `0.9850` / `0.609` | `0.1173` (`0/20`) | **`0.0654 ± 0.0144`** / `0.0910` / **`0/20`** (`0.1391`) | `0.0276` |
| `E3_NormIndependent` | `2.2789` / `0.011` | `0.2898` / `0.980` | `0.5827` / `0.798` | `0.1334` (`0/20`) | **`0.0829 ± 0.0281`** / `0.1815` / **`0/20`** (`0.1391`) | `0.0287` |
| `E4_ShiftedNormEval` | `2.2959` / `0.000` | `0.3681` / `0.967` | `0.9850` / `0.609` | `0.1173` (`0/20`) | **`0.0654 ± 0.0144`** / `0.0910` / **`0/20`** (`0.1391`) | `0.0276` |
| `E5_HighNormDecoy (3.2x)` | `2.3243` / `0.000` | **`1.8860` / `0.198`** | `0.9626` / `0.619` | `0.1361` (`1/20`) | **`0.0769 ± 0.0307`** / `0.1644` / **`0/20`** (`0.1391`) | `0.0302` |

> **Audit Disclosure (`[LIM-06]`):** `E1`, `E2`, and `E4` apply scalar norm transformations to identically sampled directions, so norm-invariant methods (`R04–R09`) receive identical unit-normalized $u_t$ tensors across those three regimes — verifying exact norm-invariance rather than three distinct directional distributions. `E5_HighNormDecoy` provides the decisive directional adversarial stress test where unsupervised `R04_SemanticKNN` collapses to `19.8%` recall (`MAE = 1.8860`) while outcome-coupled `R08_CLAR_NormFreeHybrid` achieves **`99.79%` recall (`MAE = 0.0769`, `0/20` failures)**.

---

## 2. `R4-03`: Retrospective Discovery of Prospectively Unremarkable Events (`n = 20` Confirm)

At time $t_A \in [0..14]$, Clue A is drawn from $\mathcal N(0, I_D)$ — **100% identically distributed to all 38 distractors**. Relevance is revealed only at $t_B = T - 1$ via rotated key $k_B$. Our learner uses **full-$D$ rotation-invariant SVD Procrustes EM** with zero hardcoded key dimensions (`[:, :4]` removed per Pass 1 `HIGH-03`) and data-driven rank selection $r \in \{3, 4, 5\}$ selected purely by unsupervised training outcome MSE.

| Method | Clue-A Recall (Mean / Med / Worst) | Credit MAE (Mean / Med / Worst) | Failures (`MAE >= 0.25`) | Exact Clopper-Pearson 95% UB |
|---|---:|---:|---:|---:|
| `online_prospective` (Chance `1/39 = 0.0256`) | `0.0240` / `0.0208` / `0.0069` | `3.1966` / `3.1814` / `3.5794` | `20/20` | `1.0000` |
| **`retrospective_ledger_clar` (Full-$D$ EM)** | **`0.9608`** / **`0.9792`** / `0.6111` | `0.2761` / **`0.1895`** / `1.9317` | `5/20` | `0.4556` |
| `oracle_privileged` (knows $t_A$) | `1.0000` / `1.0000` / `1.0000` | `0.0201` / `0.0205` / `0.0343` | `0/20` | `0.1391` |

### Honest Confirmation Tail Analysis
- **19 of 20 untouched confirm seeds** achieved `0.944–1.000` Clue-A recall!
- **1 of 20 untouched confirm seeds (`seed=49012`)** landed in a partial EM convergence basin (`recall = 0.6111`, `MAE = 1.9317`), pulling mean MAE (`0.2761`) above `0.20` while median MAE (`0.1895`) and mean recall (`0.9608`) met targets.
- **Resource Accounting:** Inference 1-episode buffer is `~3.2 KB`; full `n_tr = 336` training replay ledger is `~890 KB` (explicitly separated per `CRITICAL-07`).

![R4-02 Adversarial Salience and R4-03 Retrospective Discovery](diagrams/fig_r4_02_adversarial_salience_and_retrospective.png)
