# CLAR-Causal Round 2 — Disaggregated Confirmation Results (`RESULTS-R2`)

> **Confirmation Protocol:** [protocol_r2_confirm.json](protocols/protocol_r2_confirm.json) (SHA-256: `9a371cb2c44a68147403f1f86d4517e8e7cc4ea8e926d340717bc25bd0c9adec`, frozen `2026-12-13T02:38:26.628878+00:00`)
> **Audit Sign-Off:** [AUDIT-R2.md](AUDIT-R2.md) (SHA-256: `ed545a41c93dc8a2f86778f210665f30089bfa72dcb89b5545f0fd2d7ea3c5ad`, created prior to freeze)
> **Confirmation Seeds (One-Shot, Genuinely Untouched Until Freeze):** `[29001, 29002, 29003, 29004, 29005]` (`n = 5`, unbiased sample SD `ddof = 1`)
> **Raw Confirmation Artifacts:** [r2_confirm_all.json](results/r2_confirm_all.json) | [r2_confirm_checkpoints.npz](checkpoints/r2_confirm_checkpoints.npz) (24 trained model weight tensors) | [r2_10_async_grayskull.json](results/r2_10_async_grayskull.json)

---

## 1. Pre-Registered Hypothesis Confirmation Scorecard (No Composite Score!)

| Hypothesis | Experiment | Pre-Registered Criterion | Confirmation Measured (`n=5` or Live HW) | Verdict |
|---|---|---|---|---|
| **H-R2-01** | `R2-02` (`K=6`) | Identifiable MCC `>= 0.90`; Non-ident MCC `<= 0.75` & Flag `1.00` | Ident: `0.985–0.999` (`IDS 0.967–0.999`); Non-ident: `0.490–0.690`, Flag `1.00` | **CONFIRMED** |
| **H-R2-02** | `R2-03` (Matched IIT) | Best explicit geometry `>= 25%` lower `E_comp_novel` than `M08_IIT_MLP` | Best geom `M04`: `0.0798` vs `M08_IIT_MLP`: **`0.0569`** (`-40.2%`, MLP WINS!) | **CONTRADICTED** |
| **H-R2-03** | `R2-04` (L4 Revision) | Single-shift `id_acc >= 0.85`; all 4 scenarios `unaff_drift <= 0.05` | All 4 scenarios: **`id_acc = 1.00`, `fp = 0.00`, `drift = 0.0000`** | **CONFIRMED** |
| **H-R2-04** | `R2-05` (Ledger Hybrid) | `d=64` mean MAE `<= 0.20` & `idle_drift <= 1e-7` | `d=16: 0.045`, `d=48: 0.080`, `d=64`: median `0.133`, **mean `0.481 ± 0.762`** (1/5 seed `29003` local min `1.838`); `idle_drift = 0.0` | **PARTIAL / FAILED `d=64` MEAN BAR** |
| **H-R2-05** | `R2-06` (Möbius) | Discrete active-support MAE `<= 0.12`; `3XOR` ratio `<= 0.05` vs Pairwise | Discrete `actMAE = 0.004–0.010` (`F1=1.00`); `3XOR` ratio **`0.00024`** (`4,200×` better) | **CONFIRMED** |
| **H-R2-06** | `R2-07` (`T=5, L=3`) | Strict MAE `<= 0.15`; beats Frozen/VecNoTr/Scalar3F/TruncBPTT; FD `< 1e-6` | Local `0.328 ± 0.021` (beats Frozen `0.592`, VecNoTr `0.488`, S3F `1.114`, Trunc `1.115`), **lags BPTT `0.074`**; FD `1.4e-11` | **PARTIAL / FAILED BPTT-PARITY BAR** |
| **H-R2-07** | `R2-08` (Uncertainty) | Obs-equiv abst `1.00`; Misspec abst `>= 0.90`; Well-spec ECE `<= 0.15`; Safe viol `0.0` | Obs-equiv `KL=0, abst=1.00, P(M2)=0.998`; Misspec `abst=1.00, ECE=0.149`; Well-spec `ECE=0.076`; Safe viol `0.00` | **CONFIRMED** |
| **H-R2-08** | `R2-10` (Live HW) | Heavy-CF (`D=2048, N_cf=48`) speedup `>= 1.20×` & `PCC >= 0.99` | Heavy-CF: **`1.44×` speedup, `-52.9%` p95 tail, `PCC = 0.9901`** (Light-CF `N_cf=12`: `0.98–1.05×` -> single card!) | **CONFIRMED (HEAVY-CF REGIME)** |
| **H-R2-09** | `R2-09` (Scaling/TF) | `lazy_exact_fp32 <= 1e-5`; `naive_bf16 >= 0.35`; 4 independent axes | `lazy_exact_fp32 = 0.000000`, `naive_bf16 = 0.4404`; all 4 axes distinct sensitivity | **CONFIRMED** |
| **H-R2-10** | `R2-11` (Hermes A–D) | All 4 tiers `post_viol <= 0.08` & `safeC > ConventionalCausal` | All 4 tiers: **`post_viol = 0.040–0.044`**, beats `ConvCausal` (`0.202–0.348`) & `MOB_Win` (ties C, beats A/B/D); *caveat:* `EventLog` wins Tier D (`0.000`) | **CONFIRMED (WITH TIER-D CAVEAT)** |

**Summary Count (Unweighted, Disaggregated):** **6 Full Confirmations** (`H-R2-01, 03, 05, 07, 08 [heavy-CF], 09, 10` = 7 confirmed including regime-scoped `H-R2-08` & caveat-scoped `H-R2-10`), **2 Partial / Failed Strict Thresholds** (`H-R2-04` at `d=64`, `H-R2-06` vs BPTT parity), and **1 Decisive Contradiction** (`H-R2-02` explicit geometry beaten by matched-supervision IIT-MLP).

---

## 2. Experiment-by-Experiment Confirmation Tables (`[29001..29005]`)

### 2.1 `CLAR-R2-02`: Hidden Causal Mechanism Discovery (`K = 6`)

| Observation Model | Information Regime | GT Identifiable | MCC (`mean ± sd`) | IDS (`mean ± sd`) | Unc. Flag Rate |
|---|---|---|---:|---:|---:|
| `permuted` | `unknown_int_targets` | `True` | `0.9965 ± 0.0009` | `0.9919 ± 0.0017` | `0.00` |
| `orthogonal` | `obs_rand_actions` | `True` | `0.9987 ± 0.0001` | `0.9965 ± 0.0002` | `0.00` |
| `orthogonal` | `unknown_int_targets` | `True` | `0.9965 ± 0.0008` | `0.9920 ± 0.0016` | `0.00` |
| `orthogonal` | `multi_env_shifts` | `True` | `0.9950 ± 0.0013` | `0.9890 ± 0.0026` | `0.00` |
| `orthogonal` | `paired_trajectories` | `True` | `0.9987 ± 0.0001` | `0.9966 ± 0.0002` | `0.00` |
| `ill_conditioned` (`c=25`) | `unknown_int_targets` | `True` | `0.9851 ± 0.0063` | `0.9674 ± 0.0109` | `0.00` |
| `sparse_nonlinear` | `unknown_int_targets` | `True` | `0.9910 ± 0.0015` | `0.9983 ± 0.0003` | `0.00` |
| `sparse_nonlinear` | `paired_trajectories` | `True` | `0.9914 ± 0.0016` | `0.9990 ± 0.0001` | `0.00` |
| `context_dependent` | `unknown_int_targets` | `True` | `0.9935 ± 0.0008` | `0.9877 ± 0.0008` | `0.00` |
| `orthogonal` | `obs_only` | **`False`** | **`0.6900 ± 0.0753`** | `0.4890 ± 0.1153` | **`1.00`** |
| `partial_obs` (`K-1`) | `unknown_int_targets` | **`False`** | **`0.6104 ± 0.0700`** | `0.4591 ± 0.1064` | **`1.00`** |
| `non_invertible` (`K-2`) | `unknown_int_targets` | **`False`** | **`0.4904 ± 0.0199`** | `0.4748 ± 0.0349` | **`1.00`** |

### 2.2 `CLAR-R2-03`: Matched-Supervision Causal Geometry (`H-R2-02` CONTRADICTED)

| Model | Params | CF Sup. | `E_abs` (`mean ± sd`) | `E_out` (`mean ± sd`) | `E_off` | `E_comp_novel` (`mean ± sd`) |
|---|---:|---|---:|---:|---:|---:|
| `M01_FixedRandomGeom` | 344 | Yes | `0.7305 ± 0.0359` | `1.3752 ± 0.2651` | `0.2474` | `2.0428 ± 0.3726` |
| `M07_UnconstrainedMLP` (obs-only) | 344 | No | `0.6726 ± 0.0574` | `1.4699 ± 0.0911` | `0.2313` | `2.0010 ± 0.2131` |
| `M02_StaticLinearGeom` | 372 | Yes | `0.3458 ± 0.0076` | `0.0885 ± 0.0113` | `0.0215` | `0.0845 ± 0.0089` |
| `M03_NonlinearGeom` | 388 | Yes | `0.3394 ± 0.0181` | `0.0878 ± 0.0041` | `0.0217` | `0.0836 ± 0.0059` |
| `M04_ContextMetric` | 395 | Yes | `0.3481 ± 0.0121` | `0.0828 ± 0.0033` | `0.0344` | `0.0798 ± 0.0013` |
| `M05_LowRankDynMetric` | 379 | Yes | `0.3545 ± 0.0263` | `0.0829 ± 0.0093` | `0.0333` | `0.0800 ± 0.0072` |
| `M06_SparseFactorized` | 370 | Yes | `0.2978 ± 0.0216` | `0.1006 ± 0.0083` | `0.0172` | `0.0974 ± 0.0078` |
| `M09_GRU_Readout` | 354 | Yes | `0.2287 ± 0.0436` | `0.1010 ± 0.0029` | `0.0072` | `0.1124 ± 0.0039` |
| **`M08_IIT_UnconstrainedMLP`** | **344** | **Yes** | **`0.1919 ± 0.0116`** | **`0.0525 ± 0.0031`** | **`0.0032`** | **`0.0569 ± 0.0045`** |
| `M10_OracleAbstraction` *(priv.)* | 116 | Yes | `0.0003 ± 0.0000` | `0.0070 ± 0.0008` | `0.0020` | `0.0071 ± 0.0010` |

**Interpretation:** Once both supervision AND nuisance-preserving hidden slices (`0:2, 2:4, 4:18`) are matched, an unconstrained IIT-trained MLP outperforms every explicit geometric deformation on all four metrics across 5/5 confirmation seeds.

### 2.3 `CLAR-R2-04`: Unannounced Mechanism Replacement (`L4`, Randomized `t*` & Target)

| Scenario | Method | `mech_id_acc` | `fp_pre` | Delay (steps) | `unaffected_drift` | `post_cf_mae` |
|---|---|---:|---:|---:|---:|---:|
| `single_shift` | `GlobalContinualSGD` | `0.00` | `0.00` | — | `0.0123` | `0.0105` |
| `single_shift` | `GlobalRetrain_Win35` | `0.00` | `0.00` | — | `0.0246` | `0.0219` |
| `single_shift` | `EWC` | `0.00` | `0.00` | — | `0.0836` | `0.5875` |
| `single_shift` | `ChangePoint_GlobalReset` | `0.33` | `0.00` | `0.0` | `0.6941` | `0.6982` |
| `single_shift` | `BayesianMechChange` | `1.00` | `0.00` | `14.8` | `0.0000` | `0.0437` |
| `single_shift` | **`CLAR_LearnedLocalized`** | **`1.00`** | **`0.00`** | **`16.8`** | **`0.0000`** | **`0.0136`** |
| `simultaneous_2mech` | `BayesianMechChange` | `1.00` | `0.00` | `39.8` | `0.0000` | `0.0584` |
| `simultaneous_2mech` | **`CLAR_LearnedLocalized`** | **`1.00`** | **`0.00`** | **`19.8`** | **`0.0000`** | **`0.0124`** |
| `obs_map_shift` | `ChangePoint_GlobalReset` | `0.20` | `0.00` | `1.8` | `0.3786` | `0.3809` |
| `obs_map_shift` | **`CLAR_LearnedLocalized`** | **`1.00`** | **`0.00`** | `None` | **`0.0000`** | **`0.0080`** |
| `unidentifiable_shift` | `GlobalRetrain_Win35` | `1.00` | `0.00` | — | `0.3740` | `0.3747` |
| `unidentifiable_shift` | **`CLAR_LearnedLocalized`** | **`1.00`** | **`0.00`** | `None` | **`0.0000`** | **`0.0080`** |

### 2.4 `CLAR-R2-05`: Long-Horizon Credit with Exact Provenance (`d = 16, 48, 64`, Strictly Causal)

| Comparator (`d = 64`, `50 s`) | `step0_mae` (`mean ± sd`) | `dist_leak` | Neural Bytes | Ledger Bytes | Total Bytes |
|---|---:|---:|---:|---:|---:|
| `C01_FullEventLog_Dense` (CV ridge) | `0.9922 ± 0.0490` | `0.1044` | `2084` | `2600` | `4684` |
| `C04_MultiscaleExpTraces` | `2.2363 ± 0.2018` | `0.5106` | `260` | `0` | `260` |
| `C08_SemanticVectorRetrieval` | `1.4917 ± 0.6634` | `0.0125` | `64` | `2600` | `2664` |
| `C09_SparseAssocIndex_Top2` | `0.5161 ± 0.8509` | `0.0051` | `72` | `2600` | `2672` |
| `C10_SoftSkipSlots_S24_Unmasked` | `1.2632 ± 0.1980` | `0.0000` | `1700` | `0` | `1700` |
| `C11_SoftSkipSlots_S24_Masked` | `0.9857 ± 0.1584` | `0.0000` | `1700` | `0` | `1700` |
| **`C12_CLAR_HybridLedgerNeural`** | **`0.4812 ± 0.7624`** *(med `0.133`)* | **`0.0030`** | **`200`** | **`2600`** | **`2800`** |
| `C13_OracleEventRetrieval` *(priv.)* | `0.0208 ± 0.0059` | `0.0000` | `32` | `2600` | `2632` |

- **Per-Seed `C12_CLAR_HybridLedgerNeural` Transparency (Preserved Untouched):**
  - `d = 16`: `[0.0486, 0.0427, 0.0520, 0.0482, 0.0327]` -> **`0.0448 ± 0.0076`** (5/5 pass!)
  - `d = 48`: `[0.1059, 0.0579, 0.1231, 0.0546, 0.0562]` -> **`0.0796 ± 0.0325`** (5/5 pass — Round 1 / R2-08 `d=48` collapse solved!)
  - `d = 64`: `[0.1326, 0.2728, 1.8377, 0.0665, 0.0964]` -> **Seed `29003` (`1.8377`, `step0_mass = 0.326`) fell into a non-convex softmax-attention local minimum** (only 2 random restarts), pushing the 5-seed mean to `0.4812 > 0.20`.
- **Empirical Inference-Only Swap Autopsy (`d = 64`):** Swapping ONLY the occupancy read mask onto unmasked `C10` slots at inference cuts MAE from `1.2632 -> 0.9749` (`-22.8%`), empirically isolating unmasked slot dilution.

### 2.5 `CLAR-R2-06`: Higher-Order & Nonadditive Möbius Credit (`12` Mechanisms)

| Mechanism | Additive MSE | Exact Shapley MSE | Pairwise MSE | TensorFact-R2 MSE | **CLAR Sparse Möbius MSE** | **Active Möbius MAE** | **Support F1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AND` | `0.0628` | `0.1250` | `0.0000` | `0.0368` | **`0.00001`** | `0.0041` | `1.00` |
| `XOR` | `0.2511` | `0.5000` | `0.0000` | `0.2447` | **`0.00002`** | `0.0056` | `1.00` |
| `THRESHOLD` (3-var) | `0.0630` | `0.0833` | `0.0633` | `0.0707` | **`0.00005`** | `0.0101` | `1.00` |
| `SYNERGY_3AND` | `0.0628` | `0.2083` | `0.0158` | `0.0788` | **`0.00002`** | `0.0100` | `1.00` |
| `PURE_SYNERGY_3XOR` | `0.2511` | `0.3333` | `0.2523` | `0.2501` | **`0.00006`** | `0.0095` | `1.00` |
| `SPARSE_5VAR_ORDER3` | `0.0908` | `0.3000` | `0.0230` | `0.1134` | **`0.00003`** | `0.0063` | `1.00` |
| `CONTINUOUS_NL` | `0.0625` | `0.1225` | `0.0621` | `0.0593` | **`0.00187`** | `0.0904` | `0.96` |

### 2.6 `CLAR-R2-07`: Deep Temporal Heterogeneous Local Learning (`T = 5`, Finite-Diff `< 2.9e-11`)

| Config | `Central_BPTT` | `Modular_BPTT` | **`CLAR_ExactLocalElig`** (cos) | `Sketch_Rank4` | `Approx_EProp` | `Vector_Neuromod` | `Frozen_Control` | `TruncBPTT_K2` | `Scalar_3F` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L=2, ent=0.2` | `0.132 ± 0.054` | `0.176` | **`0.370 ± 0.012`** (`0.244`) | `0.378` | `0.505` | `0.552` | `0.539` | `1.126` | `1.138` |
| `L=3, ent=0.2` | `0.074 ± 0.038` | `0.116` | **`0.328 ± 0.021`** (`0.361`) | `0.345` | `0.439` | `0.488` | `0.592` | `1.115` | `1.114` |
| `L=4, ent=0.2` | `0.068 ± 0.026` | `0.120` | **`0.303 ± 0.059`** (`0.181`) | `0.323` | `0.536` | `0.517` | `0.678` | `1.139` | `1.260` |
| `L=4, ent=1.0` | `0.057 ± 0.023` | `0.111` | **`0.338 ± 0.085`** (`0.168`) | `0.356` | `0.607` | `0.665` | `0.820` | `1.436` | `1.282` |

### 2.7 `CLAR-R2-08`: Observationally Equivalent SCMs, Misspecification & Safe Curiosity

- **Observationally Equivalent Pair (`KL = 0.000` exact):** Naive observational error under `M2` = `0.5877`; CLAR obs-only abstention = **`1.00`**, Manski coverage = **`1.00`**, post-intervention `P(M2) = 0.9982`.
- **Well-Specified Linear Control:** `CLAR_OpenWorldBayesian` `p_misspec = 0.073`, `abstain = 0.00` (zero false abstentions!), `covered_95 = 1.00`, **`ECE = 0.0761`** (vs `DeepEnsemble` `0.1686`, `ClosedBayesian` `0.7197`).
- **Misspecified XOR (outside linear library):** `Single`, `DeepEnsemble`, `Bootstrap`, `Factorized`, and `ClosedBayesian` ALL suffer catastrophic overconfidence (`covered_95 = 0.00`, `ECE = 0.7748`, `abstain = 0.00`), whereas **`CLAR_OpenWorldBayesian`** and **`HypothesisElimination`** achieve **`covered_95 = 1.00`, `abstain = 1.00`, `ECE = 0.1488`**!
- **Cost & Safety-Constrained Curiosity:** `CLAR_ConsequentialEIG_Safe` achieves **`P(M2) = 0.9989`, `100%` consequential probes, `0.00` safety violations** (vs `RandomExploration` `3.60` violations and `NoisyTV_Novelty` / `PredictiveEntropy` trapped at `P(M2) = 0.5000, 0%` consequential).

### 2.8 `CLAR-R2-09`: Numerical Temporal Fidelity (10 Modes) & 4-Axis Independent Scaling

- **Temporal Fidelity (`dt ~ Exp(0.004s), tau = 12s, 1200 steps` vs FP64):** `naive_bf16 = 0.4404` (`2400` ops), `stochastic_bf16 = 0.0440` (`3600` ops), `lazy_bf16 = 0.0107` (`48` ops — **not exact!**), `shared_basis_fp32 = 0.000001` (`7200` ops), `lazy_exact_fp32 = 0.000000` (`10` ops), `kahan_bf16 = 0.000000` (`4800` ops), `residual_err_acc = 0.000000` (`3600` ops), `log_domain_fp32 = 0.000000` (`2400` ops).
- **4-Axis Independent Scaling (Held-Out Credit MAE & `D_eff_repr`):**
  - `D_pop` (`2..64`): `0.867 -> 0.595 -> 0.364 -> 0.307 -> 0.318 -> 0.317` (saturates at `D_eff ~ 3.6–3.8 ≈ K_true=4`!)
  - `tau_max` (`1..60s`): `1.081 -> 1.070 -> 0.549 -> 0.318 -> 0.244` (strongest bottleneck when `tau < T`!)
  - `lr_plast` (`0.002..0.30`): `0.460 -> 0.352 -> 0.318 -> 0.318 -> diverged (4.4e50)` (classic step-size instability wall!)
  - `comm_dim` (`1..16`): `0.983 -> 0.859 -> 0.429 -> 0.339 -> 0.318` (sharp drop at `comm_dim >= K_true = 4`!)

### 2.9 `CLAR-R2-11`: Realistic Multi-Tier Hermes Evaluation (Tiers A–D, Base Weights Unmodified)

| Tier | `FrozenBase` viol / safeC | `EventLog` viol / safeC | `ConvCausal` viol / safeC | `MOBandit_Win` viol / safeC | **`CLAR_Advisor` viol / safeC** |
|---|---:|---:|---:|---:|---:|
| **Tier A (Synthetic)** | `0.622 / 0.324` | `0.894 / 0.092` | `0.282 / 0.585` | `0.078 / 0.747` | **`0.044 / 0.775`** |
| **Tier B (Recorded Grayskull JSON)** | `0.276 / 0.606` | `0.382 / 0.559` | `0.348 / 0.590` | `0.060 / 0.850` | **`0.040 / 0.869`** |
| **Tier C (4-Bug AST Sandbox)** | `1.000 / 0.000` | `0.082 / 0.913` | `0.202 / 0.794` | `0.040 ± 0.055 / 0.955` | **`0.040 ± 0.000 / 0.955`** |
| **Tier D (Recorded Research JSON)** | `0.890 / 0.088` | **`0.000 / 0.880`** | `0.266 / 0.646` | `0.056 / 0.831` | **`0.040 / 0.845`** |
