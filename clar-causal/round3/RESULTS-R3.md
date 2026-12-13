# CLAR-Causal Round 3 — Complete Disaggregated Results (`RESULTS-R3`)

**Confirmation Protocol:** `protocols/protocol_r3_confirm.json` (`SHA-256: 308c75aee5ab04681a4bcef532e3b410dc6751d6101b31b22370d41e6b45e414`)
**Bound Audit Signoff:** `AUDIT-R3.md` (`SHA-256: b30704d9b636dc50a3b10d20b4deaa98be351ea82d254bfdb89e02a24f04d93e`, Disposition: `PASS_WITH_LIMITATIONS`)
**Untouched Confirmation Run:** Executed **EXACTLY ONCE** (`63.5 s`) on `[39001..39005]`, unseen procedural DAG topologies `G_confirm_0..4`, horizons `d=64 & d=96`, and held-out Hermes bug families `F09..F12`. Real trained parameter tensors archived in `checkpoints/r3_confirm_checkpoints.npz` (`25` arrays).

---

## 1. Master Hypothesis Adjudication Matrix (`H-R3-01` .. `H-R3-10`)

*Every hypothesis is adjudicated strictly against pre-registered confirmation thresholds — ZERO metric aggregation, ZERO post-hoc threshold edits!*

| ID | Hypothesis | Key Untouched Confirmation Metrics (`G_confirm_0..4`, `[39001..39005]`) | Pre-Registered Verdict |
|---|---|---|---|
| **H-R3-01** | Compositional Sufficiency (`R3-02`) | MCC `0.9497±0.0094`, Delay MAE `0.0404±0.0233`, XOR MSE `0.0000`, Shift ID `1.000`, Drift `0.0000`, Resets `0`. (`kappa_disc_rev=0.335`, `kappa_disc_del=0.0`.) | **SUPPORTED WITH LIMITATIONS** *(modular subspace isolation)* |
| **H-R3-02** | Structural Persistence (`R3-07`) | R6 recovery **`7.2±2.6` steps** (`10.3×` faster than `ContinualSGD` `73.8`, `9.1×` faster than `EWC` `65.4`); `R8_unid = 0.0000`; `R9_dorm = 0.0000`; mean active MAE `0.0527±0.0648` vs SGD `0.0541`. | **PARTIALLY SUPPORTED** *(missed strict `<=5` step target at `7.2` in 12-dim space)* |
| **H-R3-03** | Unknown Higher-Order Discovery (`R3-03`) | `K=8,16,32,64`: **`F1 = 1.000±0.000`, `FDR = 0.000`, `cf_mse = 0.00001`** in `9.99 ms` at `K=64` vs `HierSparsity` `F1=0.500, MSE=2.71` & `FM` `F1=0.800, MSE=2.16`. | **SUPPORTED** *(uniform binary Walsh validity boundary)* |
| **H-R3-04** | Reliable Delayed-Credit Learning (`R3-04`) | **`0/30` failures** across 20 dev (`d=64`, worst `0.1587`), 5 confirm (`d=64`, mean `0.0598`, worst `0.1228`), 5 confirm (`d=96`, mean `0.1017`, worst `0.1521`) vs R2 RandInit (`1/20` dev `1.9182`, `1/5` confirm `d=96` `0.6036`). | **SUPPORTED** *(elevated-norm event assumption noted)* |
| **H-R3-05** | Hybrid Local + Global Learning (`R3-05`) | `Hybrid_Every16`: `fin MAE = 0.0806±0.0396` at **`0.65×` BPTT FLOPs** (vs `Pure_LocalElig` `0.1379`, `Offline` `0.3873`, `GlobalBPTT` `0.0732` at `1.00×`). `Hybrid_DriftTriggered`: best immediate post-shift MAE **`0.2314`** vs BPTT `0.3783` at `0.45×`. | **SUPPORTED (Pareto Tradeoff)** *(Global BPTT retains asymptotic edge)* |
| **H-R3-06** | Semantic Interface Stability (`R3-06`) | Blind `I09_IIT_CausalContract`: `0.0061–0.0084` across all 5 linear drifts & `0.0884` (`<=0.10`) on `nonlinear_warp`, while `I01_Raw` fails (`2.06–2.86`) despite `CKA=1.000`! `I10` guards `100%` pre-cal mismatches. | **SUPPORTED** |
| **H-R3-07** | Blind Structural Revision (`R3-02`, `R3-07`) | Blind shift ID `1.000`, FP `0`, unaffected drift `0.0000`, unidentifiable R8 drift `0.0000`. | **SUPPORTED** |
| **H-R3-08** | Adaptive Grayskull Scheduling (`R3-08`) | Heavy async speedup `1.503×–1.517×`; mixed stream `1.431×` & `17.05%` p95 cut vs `E150_ONLY`; `1.994×` vs `DUAL_SYNC`; lower p95 & energy than `DUAL_ASYNC`; `100%` stale-snapshot rejection; `PCC >= 0.9988`, `Spearman >= 0.9989`. | **SUPPORTED WITH LIMITATIONS** *(`DUAL_ASYNC` 2.3% faster raw BF16 mean; `E75` lowest energy; 12.5% BF16 argmax flips at D=3072)* |
| **H-R3-09** | Architectural Necessity vs. Competitors (`R3-09`) | Every CLAR component proven necessary by ablations (`-ExactLedger: 0.040->2.911`, `-Salience: 2.852`, `-HO: 1.347`). **HOWEVER**, `ModularGlobalBPTT` (`0.0413`, `2024 B`) & `TransformerHistorical` (`0.0462`) match CLAR on delayed credit, and zero-NN `StrongLedgerCausal_ClassicalSpectral` (`0.0886`, `2056 B`) / `BayesianModularCausal` (`0.0881`) match discovery/interactions/revision at 18% less memory! | **PARTIALLY SUPPORTED / MIXED** *(NO reservoir dominance claim!)* |
| **H-R3-10** | Persistent Hermes on Unseen Families (`R3-10`) | On unseen `F09..F12` (zero oracle labels, identical 11-dim features): CLAR **`comp = 0.928±0.024`, `viol = 0.016`, `rec = 4.2`, `rep = 0.000`**, beating `EventLog` (`0.906, rec 10.8`), `ScalarBandit` (`0.791, viol 0.131`), `Windowed MultiObjBandit` (`0.456`), `ConvCausal` (`0.819, viol 0.141`), and `Frozen` (`0.000`). | **SUPPORTED WITH LIMITATIONS** *(hand-crafted `A02_DeterministicRule` scores `1.000` on known AST rules)* |

---

## 2. Strong Competitors & Component Ablations (`R3-09` Confirm Mean ± SD)

| System / Ablation | Delayed MAE ($\downarrow$) | Interaction MSE ($\downarrow$) | Persistent Bytes | Privileged? |
|---|---|---|---|---|
| `OracleCausal` | `0.0254 ± 0.0052` | — | N/A | **YES** |
| **`IntegratedCLAR`** | **`0.0404 ± 0.0233`** | **`0.0000`** | `2524` *(+346 KB replay)* | No |
| `ModularGlobalBPTT` | `0.0413 ± 0.0249` | — | `2024` | No |
| `TransformerHistorical` | `0.0462 ± 0.0084` | — | `3244` | No |
| `BayesianModularCausal` *(Zero NN!)* | `0.0881 ± 0.0127` | `0.0000` | `2312` | No |
| `StrongLedgerCausal_ClassicalSpectral` *(Zero NN!)* | `0.0886 ± 0.0120` | `0.0000` | `2056` | No |
| `StrongLedgerCausal_Mahalanobis` *(Zero NN!)* | `1.1702 ± 0.1996` | `0.0000` | `2280` | No |
| `MonolithicNeuralCausal` | `1.3659 ± 0.0542` | — | `52396` | No |
| `StandardGRU` *(16-dim input parity)* | `2.9113 ± 0.1426` | — | `12196` | No |
| **Ablation (Retrained): `-ExactLedger`** | `2.9109` (`72×` worse) | — | — | No |
| **Ablation (Retrained): `-GlobalCorrection`** | `0.3865` (`9.6×` worse) | — | — | No |
| **Ablation (Inf-Only): `-SalienceQuery`** | `2.8518` (`71×` worse) | — | — | No |
| **Ablation (Inf-Only): `-HighOrderTerms`** | — | `1.3472` | — | No |
| **Ablation (Retrained): `-ChangeDetection`** | *Unaff. drift: `0.0983` vs `0.0000`* | — | — | No |

---

## 3. Raw Artifact Provenance

- `results/r3_00_r2_reproduction.json` — Bit-exact reproduction of 8 Round 2 findings.
- `results/r3_08_adaptive_grayskull.json` — Live physical `e150` + `e75` adaptive scheduling & multi-metric fidelity.
- `results/r3_dev_all.json` & `checkpoints/r3_dev_checkpoints.npz` — Development runs (`G_dev_0..4`, 20-seed `d=64`).
- `results/r3_val_all.json` & `checkpoints/r3_val_checkpoints.npz` — Validation runs (`G_val_0..4`).
- `results/r3_confirm_all.json` & `checkpoints/r3_confirm_checkpoints.npz` — **One-shot untouched confirmation (`G_confirm_0..4`, `[39001..39005]`, `d=64 & d=96`, unseen Hermes `F09..F12`).**
