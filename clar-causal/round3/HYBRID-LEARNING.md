# CLAR-Causal Round 3 — Hybrid Two-Timescale Local + Global Learning (`HYBRID-LEARNING`)

## 1. Motivation & Audit-Corrected Compute Accounting (`CLAR-R3-05`)

Round 2 proved that purely local eligibility (`MAE = 0.341`) could not match global BPTT (`0.082`). Round 3 investigates whether **fast online local plasticity** paired with **periodic or drift-triggered global replay correction** achieves a superior accuracy–latency–compute Pareto frontier on a nonstationary 3-module temporal chain ($T=5$, mid-stream downstream mechanism flip at episode `130` of `260`).

Following `AUDIT-R3` (`CRIT-02`), all regimes use **strict sample-weighted FLOP accounting** (`1.0` per sample-step local, `2.5` per sample-step full BPTT, `1.0 + 1.5*K/T` for truncated-$K$ BPTT) with matched `B = 24` mini-batch replay and a genuine separate slow-teacher network for `Hybrid_Distillation`.

## 2. Confirmation Results (`[39001..39005]`)

| Regime | Pre-Shift MAE | **Immediate Post-Shift MAE** (ep+12) | **Final Post-Shift MAE** (Mean ± SD) | Local Grad Cosine | Sample-Weighted Compute Ratio vs. BPTT |
|---|---|---|---|---|---|
| `Pure_GlobalBPTT` | `0.0810` | `0.3783` | **`0.0732 ± 0.0255`** | `1.000` | `1.00×` |
| `Truncated_BPTT_K2` | `0.0904` | `0.4037` | `0.0841 ± 0.0327` | `1.000` | `0.64×` |
| `Pure_LocalElig` | `0.1002` | `0.2906` | `0.1379 ± 0.1001` | `0.381` | `0.40×` |
| **`Hybrid_Every16`** | **`0.0747`** | `0.3047` | **`0.0806 ± 0.0396`** | `0.342` | **`0.65×`** |
| `Hybrid_Every64` | `0.0903` | `0.2918` | `0.1152 ± 0.0694` | `0.379` | `0.49×` |
| `Hybrid_Every256` | `0.1002` | `0.2906` | `0.1069 ± 0.0695` | `0.381` | `0.43×` |
| **`Hybrid_DriftTriggered`** | `0.0962` | **`0.2314`** | `0.1650 ± 0.0978` | `0.330` | **`0.45×`** |
| `Hybrid_Distillation` | `0.1287` | `0.2694` | `0.1802 ± 0.1006` | `0.389` | `0.66×` |
| `Offline_PeriodicOnly_64` | `0.3415` | `0.5659` | `0.3873 ± 0.0557` | `1.000` | `0.06×` |
| `Frozen_Control` | `0.4729` | `0.4673` | `0.4673 ± 0.0448` | `1.000` | `0.00×` |

## 3. Scientific Findings

1. **`Hybrid_Every16` Closes 90% of the BPTT Gap at `0.65×` Compute:** Achieves `final MAE = 0.0806` (within `0.0074` of `Pure_GlobalBPTT`'s `0.0732`, `42%` lower than `Pure_LocalElig`'s `0.1379`, and `4.8×` lower than `Offline_PeriodicOnly_64`'s `0.3873`), while also adapting faster immediately after shift (`0.3047` vs `0.3783`).
2. **`Hybrid_DriftTriggered` Wins Immediate Post-Shift Adaptation:** Drops immediate post-shift MAE to **`0.2314`** (`39%` faster than `Pure_GlobalBPTT`'s `0.3783`) at `0.45×` compute, though its asymptotic final MAE (`0.1650`) trails `Hybrid_Every16` once the drift trigger quiets down.
3. **Genuine Tradeoff Preserved:** Pure Global BPTT remains the asymptotic accuracy ceiling (`0.0732`); hybrid learning earns its cost specifically when **low immediate adaptation latency + reduced global compute budget (`0.45–0.65×`)** are jointly required.

![Hybrid Two-Timescale Learning & Semantic Interfaces](diagrams/fig_r3_04_hybrid_and_interfaces.png)
