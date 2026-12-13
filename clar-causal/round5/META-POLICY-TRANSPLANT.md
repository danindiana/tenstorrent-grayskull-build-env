# CLAR-Causal Round 5 — Cross-Domain Meta-Policy Transplantation (`R5-06`)

> **Classification:** Confirmed Experimental Result (`n = 20`, untouched seeds `[59001..59020]`, `H-R5-06: CONFIRMED`).

---

## 1. Protocol & Contract Enforcement

`transplantation/policy_transplant.py` trains four source meta-policies $\psi_i$ (`D0_rapid_shift_d8`, `D1_moderate_shift_d8`, `D2_high_noise_drift_d8`, `D3_rotated_crossdim_d12`) and transplants ONLY $\psi_i$ into a fresh destination learner on domain $j$ after enforcing `RESET_TASK_STATE + CLEAR_LEDGER + RESET_OPTIMIZER` + `verify_state_isolation`:
- **Zero-leakage transplants verified:** **`320 / 320`** (`100%`).
- **Typed `MetaPolicyContract` enforcement (`CR5-09`):** **`100%`** rejection of schema-version mismatch, missing-operator mismatch, and dimension-bound mismatch; `100%` clean acceptance of dimension-invariant `dim=8 -> dim=12` transplants.

---

## 2. One-Shot Confirmation 4×4 Transplant Matrix $T_{ij}$ (`n = 20`)

Entries report mean MAE reduction $T_{ij} = \text{MAE}(\mathcal B_j, \psi_0) - \text{MAE}(\mathcal B_j, \psi_i)$ (positive = transplanted $\psi_i$ beats default $\psi_0$):

| Source $\psi_i$ \ Dest $\mathcal B_j$ | `D0_rapid_d8` | `D1_modNL_d8` | `D2_noisy_d8` | `D3_rot_d12` |
|---|---:|---:|---:|---:|
| **`D0_rapid_shift_d8`** | `+0.0400` | `-0.0098` | `+0.0025` | **`+0.0379`** |
| **`D1_moderate_shift_d8`** | `+0.0020` | `-0.0031` | `+0.0088` | `+0.0064` |
| **`D2_high_noise_drift_d8`** | `+0.0358` | `-0.0093` | `+0.0017` | `+0.0180` |
| **`D3_rotated_crossdim_d12`** | `+0.0358` | `-0.0079` | `+0.0058` | `+0.0397` |

### Statistical Aggregates (`n = 20`)
- **Off-diagonal novel-domain transfer:** **`+0.0105`** MAE reduction, 95% CI **`[+0.0020, +0.0205]`** (**strictly positive!**)
- **Cross-dimension (`dim=8 -> rotated dim=12`) transfer:** **`+0.0208`** MAE reduction, 95% CI **`[+0.0024, +0.0410]`** (**strictly positive!**)
- **Honest Asymmetric Nuance:** Transfer into `D1_moderate_shift_d8` is mildly negative (`-0.0079` to `-0.0098`) because fast-forgetting policies trained on rapid shifts slightly under-smooth moderate-shift nonlinear streams — showing that meta-policy transfer is **regime-selective**, not universally positive.

### Verdict on `H-R5-06`: `CONFIRMED`
All three preregistered confirmation criteria passed on untouched confirmation (`n=20`): strictly positive off-diagonal 95% CI (`[+0.0020, +0.0205]`), strictly positive cross-dimension rotated 95% CI (`[+0.0024, +0.0410]`), `320/320` zero-leakage isolation, and `100%` incompatible contract rejection.

![Compute-Matched Lifecycle & Transplant Matrix](diagrams/fig_r5_04_compute_matched_lifecycle_and_transplant.png)
