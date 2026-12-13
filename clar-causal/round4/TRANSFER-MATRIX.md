# CLAR-R4-01: Directed Transfer ($\mathbf T$) & Interference ($\mathbf J$) Matrices (`TRANSFER-MATRIX.md`)

**Source Artifact:** `results/r4_confirm_all.json` (`n = 20`, untouched confirmation seeds `[49001..49020]`).
**Sign Convention:** Positive $T_{i\to j} > 0$ means adding single-edge typed message $i \to j$ improves capability $j$ relative to isolated $j$ (higher MCC or lower MSE/MAE). Negative $J_{ij} < 0$ measures capability degradation on module $i$ when upstream module $j$ undergoes uncalibrated drift or false-trigger corruption.

---

## 1. Pure Single-Edge Directed Transfer Matrix $\mathbf T = [T_{i\to j}]$ (`n = 20` Confirm Mean)

| Sender $i$ \ Receiver $j$ | `M0_Discovery` | `M1_SelectiveMemory` | `M2_Interaction` | `M3_Revision` |
|---|---:|---:|---:|---:|
| **`M0_Discovery`** | `0.0000` | `0.0000` | **`+1.3778`** | **`+0.5569`** |
| **`M1_SelectiveMemory`** | `+0.0010` | `0.0000` | `0.0000` | `0.0000` |
| **`M2_Interaction`** | `0.0000` | `0.0000` | `0.0000` | **`-0.2619`** |
| **`M3_Revision`** | `0.0000` | **`+0.5605`** | `0.0000` | `0.0000` |

### Key Structural Observations
1. **3 Strong Positive Single-Edge Transfers:** `M0 -> M2` (`+1.3778` MSE reduction), `M3 -> M1` (`+0.5605` post-shift MAE reduction), and `M0 -> M3` (`+0.5569` post-shift MAE reduction).
2. **Order-Dependent Composition (`M2 -> M3`):** Passing sparse pairs discovered in *entangled* raw space without `M0` unmixing degrades `M3` by **`-0.2619`**. Only after `M0` unmixes the coordinates does `M2 -> M3` compose constructively (`C6` `M3_rev_mae = 0.1976`).
3. **Negligible `M1 -> M0` (`+0.0010`):** Under isotropic outlier bursts, covariance-contrast discovery is already near ceiling (`0.9925`), so burst filtering yields minimal gain (`[LIM-05]`).

---

## 2. Interference Matrix $\mathbf J = [J_{ij}]$ (`n = 20` Confirm Mean)

| Affected Module $i$ \ Perturbed Source $j$ | `M0_Discovery` | `M1_SelectiveMemory` | `M2_Interaction` | `M3_Revision` |
|---|---:|---:|---:|---:|
| **`M0_Discovery`** | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| **`M1_SelectiveMemory`** | `0.0000` | `0.0000` | `0.0000` | **`-0.7594`** |
| **`M2_Interaction`** | **`-1.1576`** | `0.0000` | `0.0000` | `0.0000` |
| **`M3_Revision`** | **`-0.8254`** | `0.0000` | `0.0000` | `0.0000` |

**Interpretation:** Strong cooperation creates real **semantic coupling risk**: an uncalibrated orthogonal rotation of `M0` destroys `M2` (`-1.1576`) and `M3` (`-0.8254`), and a false shift trigger from `M3` degrades `M1` (`-0.7594`). Typed operator contracts and semantic interface realignment are therefore mandatory whenever modules cooperate (`MUT-R4-19`).

![R4-01 Transfer Matrix and Controls](diagrams/fig_r4_01_cooperation_transfer_matrix.png)
