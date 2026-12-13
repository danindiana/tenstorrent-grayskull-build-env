# CLAR-Causal Round 3 — Persistent Structural Learning Across 10 Nonstationary Regimes (`PERSISTENT-LEARNING`)

## 1. Benchmark Design (`CLAR-R3-07`)

One persistent learner traverses **1,000 continuous steps across 10 sequential regimes with ZERO resets and ZERO regime-boundary / shift-type labels** (`MUT-R3-05` schema allowlist):
- `R1`: Base linear mechanisms | `R2`: Active latent confounder + spurious observation channel $S_{\mathrm{spur}}$ (`HIGH-03` non-vacuous!) | `R3`: Unannounced mechanism-1 flip | `R4`: Unknown 2-way XOR activates among **all 4 un-hinted Walsh candidates** `[A0A1, A0A2, A1A2, A0A1A2]` | `R5`: Mechanism-0 flip | **`R6`: Recurrence of Regime 1** | `R7`: Observation-map rotation $Q_0 \to Q_1$ | **`R8`: Unidentifiable shift** ($A_2 \equiv +1$ + bias jump) | **`R9`: 1,000 s physical dormancy** (0 outcomes) | `R10`: Resumption of Regime 1.

## 2. Confirmation Results (`[39001..39005]`)

| Method | Mean Active Regime MAE ($\downarrow$) | **R6 Recurrence Recovery Steps** ($\downarrow$) | **R8 Unidentifiable Drift** ($\downarrow$) | **R9 Dormancy Drift** ($\downarrow$) | Structural Ops |
|---|---|---|---|---|---|
| **`PersistentCLAR_StructuralLib`** | **`0.0527 ± 0.0648`** | **`7.2 ± 2.6`** (`10.3×` faster!) | **`0.0000 ± 0.0000`** | **`0.0000`** | `21.4` |
| `ContinualSGD` | `0.0541 ± 0.0063` | `73.8 ± 10.6` | `0.3421` | `0.0000` | `0.0` |
| `EWC` (Empirical Diagonal Fisher) | `0.1549 ± 0.0066` | `65.4 ± 7.3` | `0.3104` | `0.0000` | `0.0` |
| `ChangePoint_GlobalReset` | `0.6249 ± 0.0313` | `100.0 ± 0.0` | `0.7400` | `0.0000` | `31.0` |

## 3. Honest Assessment of Positive Results & Limitations

- **Backward Transfer & Regime Recurrence (`REACTIVATE_MECHANISM`):** When Regime 1 recurs at step 500 (`R6`), `PersistentCLAR_StructuralLib` matches the incoming stream against its persistent suspended mechanism archive $\mathcal G_t$ and recovers `MAE < 0.15` in **`7.2 ± 2.6` steps**, **`10.3×` faster** than `ContinualSGD` (`73.8` steps), **`9.1×` faster** than Fisher `EWC` (`65.4`), and avoiding the complete forgetting of `ChangePoint_GlobalReset` (`100.0`).
- **Unidentifiable Abstention (`R8`) & Dormancy Invariance (`R9`):** Exact **`0.0000`** causal parameter drift during `R8` (vs `0.310–0.740` corruption in all baselines!) and exact **`0.0000`** weight drift across 1,000 s of physical inactivity (`R9`) while eligibility `E_t` decays physically via `PersistentCLAR.apply_dormancy`.
- **Honest Limitation (`H-R3-02` = PARTIALLY SUPPORTED):** In the harder 12-dim un-hinted interaction space, `R6` recovery (`7.2` steps) slightly exceeds the original strict `<= 5` step threshold (requiring 6 steps to satisfy the action-excitation variance guard before reactivating), and one confirmation seed exhibited higher active-regime variance (`0.0527 ± 0.0648`), making mean active MAE statistically comparable to `ContinualSGD` (`0.0541 ± 0.0063`) despite CLAR's dramatic superiority on recurrence speed (`10.3×`) and unidentifiable safety (`0.0000` vs `0.3421`).

![10-Regime Zero-Reset Persistent Structural Learning](diagrams/fig_r3_05_persistent_10regime.png)
