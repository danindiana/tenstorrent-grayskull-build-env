# CLAR-Causal Round 5 — Compute-Matched Meta-Learning & Lifecycle Cost (`R5-05`)

> **Classification:** Confirmed Experimental Result / **Contradicted Hypothesis** (`n = 20`, untouched seeds `[59001..59020]`, **`H-R5-05: CONTRADICTED`**).

---

## 1. Strict Lifecycle Cost Conservation (`CR5-08`)

Every comparator is evaluated under complete lifecycle FLOP accounting $C_{\mathrm{total}}(N) = C_{\mathrm{meta}} + \sum_{i=1}^N C_{\mathrm{adapt},i}$, enforced at runtime by `verify_lifecycle_budget_conservation` (`MUT-R5-06, 07, 08`). Following Pass-1 audit remediation (`HIGH-01`), portfolio ensembles bill `predict()` ONCE via `precomputed_pred`, run with `record_ledger=True`, and `strong_tuned_frozen` receives a matched 12-candidate tuning budget on all 3 source tasks (all tuning FLOPs billed).

---

## 2. One-Shot Confirmation Results at $N = 20$ Tasks (`n = 20`)

| Method | Mean MAE ± Std ($N=20$) | Total FLOP Ratio vs Default | Paired MAE Gain of CLAR-L3 (95% CI) |
|---|---:|---:|---|
| `strong_tuned_frozen` (12 cand. billed) | **`0.6098 ± 0.0260`** | **`2.78×`** | `-0.0010` (`[-0.0044, +0.0025]`) — **ties/edges CLAR at lower compute!** |
| `clar_level_iii_meta` (14 cand. billed) | `0.6108 ± 0.0257` | `3.08×` | *(reference)* |
| **`contextual_bandit`** (`C_meta = 0`) | `0.6166 ± 0.0217` | **`0.94×`** | `+0.0058` (`[+0.0006, +0.0116]`) — **3.3× cheaper than CLAR!** |
| `multistart_portfolio_matched` (`3` exp.) | `0.6209 ± 0.0260` | `3.04×` | `+0.0101` (`[+0.0057, +0.0140]`) — CLAR breaks even at **`N* = 40`** |
| `default_frozen` (`C_meta = 0`) | `0.6312 ± 0.0298` | `1.00×` | `+0.0204` (`[+0.0119, +0.0282]`) |
| `online_evo_meta` (`C_meta = 0`) | `0.6419 ± 0.0337` | `1.04×` | — |
| `drift_triggered_p06` (`C_meta = 0`) | `0.6606 ± 0.0253` | `0.99×` | `+0.0498` (`[+0.0446, +0.0549]`) |

### Strict Budget-Multiplier Sweep at $N = 10$
| Target Mult | CLAR-L3 MAE (Actual Mult) | Portfolio / P06 MAE (Actual Mult) | Winner |
|---|---:|---:|---|
| `0.5×` | `1.0633` (`0.74×`) | **`1.0033`** (`0.69×`) | P06 sub-budget |
| `1.0×` | **`0.6274`** (`1.00×`) | `0.6607` (`1.00×`) | Default RLS |
| `2.0×` | **`0.6334`** (`1.89×`) | `0.6433` (`2.03×`) | CLAR-L3 |
| `2.86×` | **`0.6171`** (`2.77×`) | `0.6433` (`2.03×`) | CLAR-L3 |
| `4.0×` | `0.6141` (`3.84×`) | **`0.6090`** (`4.04×`) | **4-expert Portfolio** |

---

## 3. Honest Verdict on `H-R5-05`: `CONTRADICTED` (Section 25 Stop Condition)

Once double-billing was eliminated and `strong_tuned_frozen` was given a matched tuning budget:
1. **`strong_tuned_frozen` (`0.6098` at `2.78×` FLOPs) matched/edged `clar_level_iii_meta` (`0.6108` at `3.08×` FLOPs)** (`CI [-0.0044, +0.0025]`).
2. **`contextual_bandit` (`0.6166` at `0.94×` FLOPs)** achieved within `0.0058` MAE at **`3.3×` less compute** (`breakeven_vs_bandit_strict = None` within $N \le 40$).
3. At `4.0×` total budget ($N=10$), a 4-expert Hedge portfolio (`0.6090`) beat CLAR-L3 (`0.6141`), and CLAR only broke even against the 3-expert portfolio at **`N* = 40`**.

**Conclusion:** Round 4's dramatic Level-III meta-learning advantage does **NOT** survive strict compute matching against equally-tuned frozen baselines or lightweight online bandits on this task family. `H-R5-05` is **`CONTRADICTED`**.
