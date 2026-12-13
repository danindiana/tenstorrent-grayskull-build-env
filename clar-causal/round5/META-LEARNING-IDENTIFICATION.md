# CLAR-Causal Round 5 — Factorial Isolation of Knowledge vs Learning Policy (`R5-04`)

> **Classification:** Confirmed Experimental Result (`n = 20`, untouched seeds `[59001..59020]` & `G5_confirm_*`, `H-R5-04: PARTIALLY_SUPPORTED`).

---

## 1. Experimental Separation of $\theta_t$, $\psi_t$, $\mathcal E_t$, and $O_t$

`meta-learning/factorial_isolation.py` evaluates 8 conditions (`A..H`) on unseen rotated nonstationary tasks using ONLY the bit-exact state-intervention operators in `minimal/clar_minimal.py`, verified at runtime by `verify_state_isolation`:
- **Bit-exact isolation checks passed:** **`20 / 20`** (`theta == theta_0`, `ledger == []`, `optimizer.step_count == 0` in Condition `C`).
- **`RESET_META_STATE` verification (`G` vs `A`):** `max_abs_diff(G, A) = 0.000000` across all 20 seeds.

---

## 2. One-Shot Confirmation Results (`R5-04`, `n = 20`)

| Condition | State Specification | Mean MAE ± Std | Interpretation |
|---|---|---:|---|
| **A** | $(\theta_0, \psi_0)$ — Fresh default | `0.6292 ± 0.0857` | Conservative stationary RLS baseline |
| **B** | $(\theta_{\mathrm{tr}}, \psi_0)$ — Task weights ONLY | `0.6545 ± 0.1156` | **Negative task transfer** on unseen rotated tasks (`+0.025` worse than A!) |
| **C** | $(\theta_0, \psi_{\mathrm{tr}})$ — **Pure meta-policy transfer** | **`0.6091 ± 0.0467`** | Cleared ledger, reset $\theta_0$, reset $O_0$; **lowest variance of all CLAR conditions** |
| **D** | $(\theta_{\mathrm{tr}}, \psi_{\mathrm{tr}})$ — Joint transfer | `0.6156 ± 0.0511` | Slightly worse than pure `C` due to stale rotated $\theta_{\mathrm{tr}}$ |
| **E** | $(\theta_0, \psi_{\mathrm{tuned}})$ — Matched-budget frozen tuned | `0.6182 ± 0.0612` | Matched 16-candidate tuning budget on `src_tasks` |
| **F** | $(\theta_0, \psi_{\mathrm{mismatch}})$ — Mismatched meta-policy | `0.9554 ± 0.0786` | Severe negative-control degradation (`+0.346` worse than C) |
| **G** | `RESET_META_STATE(C)` | `0.6292 ± 0.0857` | Exact `0.0` diff from `A` (proves zero residual leakage) |
| **H** | Conventional 3-expert Hedge ensemble | **`0.6043 ± 0.0432`** | **Lowest overall MAE** (no meta-training, `~3×` online FLOPs) |

### Paired MAE Reductions (Positive = `C` Better)
- **`C` vs `B` (pure meta vs task-weight transfer):** **`+0.0454`** (95% CI **`[+0.0015, +0.0909]`**, strictly positive!)
- **`C` vs `F` (vs mismatched negative control):** **`+0.3463`** (95% CI **`[+0.3201, +0.3736]`**, strictly positive!)
- **`C` vs `A` (pure meta vs default):** `+0.0201` (95% CI `[-0.0120, +0.0531]`, **crosses zero!**)
- **`C` vs `E` (vs matched tuned frozen):** `+0.0091` (95% CI `[-0.0035, +0.0281]`, **crosses zero!**)

### Honest Verdict on `H-R5-04`: `PARTIALLY_SUPPORTED`
The factorial architecture **provably separates** $\psi_t$ from $\theta_t$, $\mathcal E_t$, and $O_t$ (`20/20` bit-exact isolation, `G == A` to `0.0`), and pure meta-policy transfer `C` **statistically outperforms task-weight transfer `B` (`+0.0454`)** and mismatched `F` (`+0.3463`) while halving variance (`std 0.0467` vs `0.0857`). However, because `C_vs_A`'s 95% CI `[-0.0120, +0.0531]` crosses zero and conventional Hedge ensemble `H` (`0.6043`) edges `C` (`0.6091`), `H-R5-04` is honestly classified **`PARTIALLY_SUPPORTED`**.
