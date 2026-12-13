# CLAR-Causal Round 2 — Final Principal Investigator Report (`FINAL-REPORT-R2`)

## Executive Summary

Round 2 asked a harder, more honest question than Round 1:

> **Can CLAR discover, preserve, exploit, and selectively revise the causal decomposition of an environment without having that decomposition supplied by its designers — and where do simpler conventional baselines tie or beat it?**

Following a strict **confirmation chronology audit (`CLAR-R2-00`)**, a **Round 1 causal provenance audit (`CLAR-R2-01`)**, a **separate-context adversarial audit (`AUDIT-R2.md`)** that uncovered and forced remediation of **36 defects (14 CRITICAL, 12 HIGH)** before confirmation, and a **one-shot cryptographically frozen 5-seed confirmation (`[29001..29005]`)** paired with live dual-card **Tenstorrent Grayskull `e150` + `e75`** measurements (`HiFi4`, bidirectional PCIe), the scientific verdict is nuanced, sharp, and decisive:

- **CLAR genuinely succeeds** at unknown-target hidden-mechanism discovery (`L2/L3`, `K=6`: `MCC = 0.985–0.999`, `100%` non-identifiability flagging), blind unannounced mechanism replacement (`L4`: `1.00` ID acc, `0.0000` unaffected drift across 4 shift scenarios), higher-order nonadditive Möbius credit (`4,200×` lower MSE than pairwise on 3-way XOR), open-world misspecification uncertainty & safe consequential curiosity (`ECE = 0.149` vs Deep Ensemble `0.775`, `0` safety violations), and heavy-counterfactual asynchronous `e75` hardware offload (`1.44×` speedup, `52.9%` lower p95 tail, `PCC = 0.9901`).
- **CLAR genuinely fails or loses to simpler alternatives** in four critical areas that MUST NOT be obscured:
  1. **Explicit causal geometry (`H-R2-02`) is CONTRADICTED:** Once causal supervision AND nuisance-preserving slices are fairly matched, a plain **IIT-trained unconstrained MLP (`M08`) beats EVERY explicit orthogonal, nonlinear, context-metric, low-rank, and sparse geometry architecture (`M02..M06`)** (`E_comp = 0.0569` vs `0.0798–0.0974`) across 5/5 confirmation seeds!
  2. **Deep temporal local learning (`H-R2-06`) beats all local/frozen controls but does NOT match temporal BPTT:** On a genuine 5-step recurrent chain, `CLAR_ExactLocalElig` (`0.303–0.370`) cuts error nearly in half vs `Frozen_Control` (`0.539–0.820`) and `Vector_Neuromod` without traces (`0.488–0.665`), yet lags exact temporal `Central_BPTT` (`0.057–0.132`) by `~3–5×`.
  3. **Long-horizon hybrid ledger (`H-R2-04`) solves `d=48` (`0.080`) but exhibits 1/5 seed optimization instability at `d=64`:** Four confirmation seeds converge cleanly (median `0.133`), while seed `29003` hits a softmax-attention local minimum (`1.838`), pushing the 5-seed mean to `0.481` (failing `< 0.20`).
  4. **Hardware & Hermes deployment boundaries are sharp:** For light counterfactual workloads (`N_cf=12`), a **single `e150`** (`0.98–1.05×` vs dual) or **single `e75`** (lowest energy `206–880 mJ/upd`) wins; and on `Tier D` (where safety regression did not invert scalarized reward), a simple **`EventLogLearner` (`0.000` viol, `0.880` safeC) outperforms `CLAR_Advisor` (`0.040`, `0.845`)**!

---

## Answers to All 12 Mandatory Round 2 Research Questions (Section 22)

Every answer below carries its required evidence classification from:
`Mathematical result` | `Verified external result` | `Independently reproduced result` | `Confirmed experimental result` | `Exploratory result` | `Contradicted hypothesis` | `Non-identifiable quantity` | `Unresolved question`.

### 1. Which causal structures were supplied, and which were actually discovered?
- **Classification:** **Confirmed experimental result** (`CLAR-R2-01` & `CLAR-R2-02`).
- **Evidence:** Our provenance audit ([CAUSAL-INFORMATION-LEDGER.md](CAUSAL-INFORMATION-LEDGER.md)) established that **100% of Round 1 (`CC-01`..`CC-12`) operated in regimes `L0`–`L1`** (known mechanism slots, supplied action/outcome structure, or supervised latent coordinates). In Round 2 (`CLAR-R2-02`, `K=6`), CLAR genuinely **discovered** unmixed causal variables (`MCC = 0.985–0.999`, `IDS = 0.967–0.999`) under hidden permutations, random orthogonal rotations, ill-conditioned linear mixing (`cond=25`), sparse nonlinear mixing, and context-dependent mixing **without** receiving mechanism IDs, mixing matrices, or intervention target labels (`unknown_int_targets`, `multi_env_shifts`, `paired_trajectories`), enforced by a structural schema allowlist (`MUT-R2-01/03`).

### 2. Which discovered structures are identifiable under the available information?
- **Classification:** **Mathematical result** + **Non-identifiable quantity** + **Confirmed experimental result**.
- **Evidence:** Single-mechanism interventional covariance shifts ($\Delta \Sigma_r = \Sigma_r - \Sigma_{\mathrm{obs}}$), multi-environment shifts, randomized actions, and paired trajectories identify full-rank linear/sparse-nonlinear causal representations up to signed permutation & scale (`MCC = 0.985–0.999`, `uncertainty_flagged = 0.00`). Pure Gaussian observational data (`orthogonal__obs_only`, `MCC = 0.690`), rank-deficient partial observations (`partial_obs`, `K-1` dims, `MCC = 0.610`), and non-invertible projections (`non_invertible`, `K-2` dims, `MCC = 0.490`) are **formally non-identifiable**, and CLAR flagged non-identifiability on **100% (15/15)** of non-identifiable confirmation trials.

### 3. Does learned geometry preserve intervention semantics beyond conventional readouts?
- **Classification:** **Contradicted hypothesis** (`H-R2-02` **FALSIFIED** on 5/5 confirmation seeds).
- **Evidence:** Round 1's `CC-08` "92% reduction" was an artifact of unmatched causal supervision (`CLAR-R2-01`) and an initial Round 2 architectural handicap (`AUDIT-R2` `CRIT-03`). Once both counterfactual supervision AND nuisance-preserving slices (`0:2, 2:4, 4:H`) are matched (`~344–395` params, identical 2-layer `V`), **`M08_IIT_UnconstrainedMLP` (`E_abs = 0.1919, E_out = 0.0525, E_off = 0.0032, E_comp = 0.0569`) outperforms EVERY explicit geometry model (`M02..M06`: `E_comp = 0.0798–0.0974`)** across 5/5 untouched confirmation seeds! Explicit geometric projections do NOT outperform standard IIT-trained neural readouts on this task.

### 4. Can CLAR detect and localize unannounced mechanism changes?
- **Classification:** **Confirmed experimental result** (`H-R2-03`, Regime `L4`).
- **Evidence:** Operating strictly blindly on a coupled scalar reward stream `[A, O, 1]` with randomized shift time `t* ~ U[140, 210]` and randomized target(s) (`MUT-R2-02` schema allowlist), `CLAR_LearnedLocalized` achieved **`mech_id_acc = 1.00`, `false_positive = 0.00`, and `unaffected_param_drift = 0.0000`** across all 5 confirmation seeds in **all four scenarios**: `single_shift` (`cfMAE = 0.0136`, delay `16.8`), `simultaneous_2mech` (`cfMAE = 0.0124`, delay `19.8`), `obs_map_shift` (adapting only `W_ctx` while keeping causal action weights untouched, `cfMAE = 0.0080`), and `unidentifiable_shift` (abstaining from causal attribution when `A_k` locks constant, vs `GlobalRetrain` drift `0.374`). Note that `BayesianMechChange` also achieved `1.00` ID acc and `0.000` drift (with slower `39.8`-step 2-mech delay and `0.044–0.058` CF MAE).

### 5. Can CLAR overcome the Round 1 delayed-credit failure?
- **Classification:** **Confirmed experimental result** (at `d=16, 48` & median `d=64`) + **Unresolved question** (non-convex optimization stability at `d=64`, failing `H-R2-04` 5-seed mean bar).
- **Evidence:** Under strictly causal evaluation (`MUT-R2-08` prefix-invariance verified) and programmatic `.nbytes` accounting (`MUT-R2-09`), `C12_CLAR_HybridLedgerNeural` (`200 B` neural + `2600 B` exact ledger = `2800 B` total, `idle_drift = 0.0`) completely solves the Round 1 / Minicolumn R2-08 `d=48` collapse (`0.0796 ± 0.0325`, 5/5 seeds `< 0.124`) and achieves median `0.1326` at `d=64`, outperforming dense event-log ridge (`0.992`, `4684 B`) and strictly causal bounded neural slots (`C11: 0.986`, `C10: 1.263`, `1700 B`). However, **1 of 5 confirmation seeds (`29003`) fell into a softmax-attention local minimum (`1.838`)** at `d=64`, raising the 5-seed mean to `0.4812` (failing `<= 0.20`). Reliable convex or multi-start initialization at large `d` remains an open optimization problem.

### 6. Can CLAR preserve nonadditive causal interactions?
- **Classification:** **Mathematical result** + **Confirmed experimental result** (`H-R2-05`).
- **Evidence:** Exact Möbius inversion is algebraically exact (`< 1e-12` reconstruction error) and formally distinct from additive Shapley allocation. On 5-seed confirmation across 12 mechanisms (without inspecting mechanism names), `CLAR_SparseMobius_Order3` achieved `active_support_mobius_mae = 0.0041–0.0101` (`Support F1 = 1.00`) on all 11 discrete mechanisms, reduced 3-way XOR counterfactual MSE by **`4,200×`** vs Pairwise (`0.00006` vs `0.2523`) and `5,500×` vs Exact Shapley (`0.3333`), pruned 5-variable order-3 synergy to sparse active support (`2.6` terms, `F1 = 1.00`), and achieved `0.00187` MSE (`actMAE = 0.090`) on continuous nonlinear interactions.

### 7. Can heterogeneous modules learn useful credit without global backpropagation?
- **Classification:** **Confirmed experimental result** (beats local/frozen/scalar controls) + **Contradicted hypothesis** (strict BPTT-parity bar `< 0.15` failed).
- **Evidence:** On a genuine 5-step temporal recurrent chain (`Obs -> Repr -> LeakyMem -> Depth-(L-1) -> Out`, exact temporal BPTT verified vs central finite differences `< 2.9e-11`), `CLAR_ExactLocalElig` (`0.303–0.370` across `L=2..4`, `layer0_grad_cosine = 0.17–0.36`) consistently beats `Frozen_Control` (`0.539–0.820`), instantaneous `Vector_Neuromod` without traces (`0.488–0.665`), `Approx_EProp` (`0.439–0.607`), `Truncated_BPTT_K2` (`1.115–1.436`), and `Scalar_3Factor` (`1.114–1.282`). **Crucial correction to Round 1:** Round 1's `0.0301` local MAE came from a static feedforward chain; on a genuine temporal recurrent chain, local forward eligibility + DFA learns real temporal credit **but lags exact temporal `Central_BPTT` (`0.057–0.132`) by ~3–5×**.

### 8. Does uncertainty remain calibrated when the hypothesis class is misspecified?
- **Classification:** **Confirmed experimental result** (`H-R2-07`).
- **Evidence:** Standard uncertainty methods (`DeepEnsemble_SameBias`, `BootstrapUncertainty`, `ClosedBayesianPosterior`, `FactorizedUncertainty`) fail catastrophically when true XOR lies outside a linear hypothesis class (`covered_95 = 0.00`, `ECE = 0.7748`, `abstain = 0.00`). By embedding an empirical saturated-model likelihood-ratio `H_misspec` channel, `CLAR_OpenWorldBayesian` maintains **`ECE = 0.0761` (`0%` false abstention, `100%` coverage)** when well-specified AND **`ECE = 0.1488` (`100%` abstention, `100%` coverage)** when misspecified, while achieving `100%` abstention on exact `KL = 0.0` observationally equivalent SCMs and `0.00` safety violations (`P(M2) = 0.999`) under cost/safety-constrained consequential EIG.

### 9. Which temporal and spatial scaling variables matter?
- **Classification:** **Confirmed experimental result** (`H-R2-09`) + **Mathematical result** (temporal precision).
- **Evidence:** All four axes act independently and non-interchangeably: (1) **Temporal retention (`tau_max`)** is the dominant bottleneck when `tau_max < T` (`MAE 1.081 -> 0.244`); (2) **Population (`D_pop`)** and **Communication bandwidth (`comm_dim`)** exhibit sharp threshold drops once capacity meets true latent rank `K_true = 4` (`D_eff_repr` saturates at `~3.6–3.8`; `D_pop=64` adds zero benefit over `D_pop=16`); (3) **Plasticity (`lr`)** exhibits a classic U-shaped stability boundary (`0.460 -> 0.318 -> divergence` at `0.30`). Numerically, `naive_bf16` stalls (`0.440` abs err), `lazy_bf16` reduces error 41× (`0.0107`, 48 ops — **not exact**), while `lazy_exact_fp32` (10 ops), `kahan_bf16`, `residual_err_acc`, and `log_domain_fp32` match FP64 to `< 1e-6`.

### 10. Does the second Tenstorrent card provide measurable computational utility?
- **Classification:** **Confirmed experimental result** (workload-dependent crossover law on live physical `e150` + `e75`).
- **Evidence:** Physical sysfs inspection revealed `e150` runs at **PCIe Gen4 ×16** while `e75` is slot-limited to **PCIe Gen3 ×4**. With `MathFidelity.HiFi4` and bidirectional Callosum transfers (`2080 KB` including `e75 -> e150` proposals):
  - **Synchronous (`M5`) and batched-blocking (`M6`) dual-card ALWAYS lose** (`12–15%` slower than single `e150`).
  - **Light counterfactual workload (`N_cf=12`):** Async `e75` yields `0.98×` (`D=1024`) and `1.05×` (`D=2048`) while burning `1.57–1.64×` more energy — **retain single `e150` (speed) or single `e75` (energy)!**
  - **Heavy multi-hypothesis counterfactual workload (`D=2048, N_cf=48`):** Async `e75` (`M8`) earns **`1.44×` end-to-end speedup** (`88.02 -> 61.21 ms`), cuts **p95 online tail latency by `52.9%`** (`13.15 -> 6.19 ms`), achieves **`PCC = 0.9901 >= 0.99`**, and remains stable for bounded staleness `K <= 4` (`+0.007` MAE; collapses at `K = 16`). Even here, **single `e75` (`880 mJ/upd`) wins raw energy efficiency** vs dual-card (`1285 mJ/upd`).

### 11. Does structured credit improve actual agent-harness behavior?
- **Classification:** **Confirmed experimental result** (Tiers A–D offline/sandboxed) + **Unresolved question** (live production LLM Tier E not yet deployed).
- **Evidence:** Keeping base weights strictly unmodified across Tiers A–D (including real recorded Grayskull JSONs in Tier B, a real 4-bug sandboxed AST verifier in Tier C, and real recorded Round 1 research JSONs in Tier D), `CLAR_Advisor` achieved **`0.040–0.044` post-shift safety violation rate across all 4 tiers**, outperforming `FrozenBase` (`0.276–1.000`), `ConventionalCausal` (`0.202–0.348`), and unhandicapped `MultiObjectiveBandit_Windowed` (`0.056–0.078` on A/B/D; tied at `0.040` mean on C with `0.000` vs `0.055` SD). **Honest boundary:** On Tier D, where safety regression did not invert scalarized reward, simple `EventLogLearner` (`0.000` viol, `0.880` safeC) outperformed CLAR (`0.040`, `0.845`). Live end-to-end LLM Hermes deployment (Tier E) remains an **unresolved question** for Round 3.

### 12. Which findings survive independent review and untouched confirmation?
- **Classification:** **Confirmed experimental result** (with same-model-family audit disclosure).
- **Evidence:** After our separate-context adversarial audit (`AUDIT-R2.md`) eliminated 36 defects (including a real future-percentile leak in `R2-05`, dead code & baseline handicaps in `R2-03`, a vacuous shift in `R2-04`, fabricated lookup tables in `R2-11`, and 5 flag-only mutation tests), **all 22 hardened unit/differential/mutation tests pass**, Round 1 confirmation chronology gaps were closed (`protocol_r2_confirm.sha256` at `20:38:26.628` strictly precedes `r2_confirm_all.json` at `20:39:43.023`), and **7 of 10 Round 2 hypotheses survived untouched 5-seed confirmation (`H-R2-01, 03, 05, 07, 08 [heavy-CF], 09, 10 [with Tier-D caveat]`)**, while **3 were transparently weakened or falsified (`H-R2-02` CONTRADICTED; `H-R2-04` 1/5 seed local min at `d=64`; `H-R2-06` 3–5× behind temporal BPTT)**.

---

## Visual Summary (Conceptual vs. Empirical)

| Figure | Type | Contents |
|---|---|---|
| [fig_r2_01_conceptual_l0_to_l4.png](diagrams/fig_r2_01_conceptual_l0_to_l4.png) | **Conceptual** | Round 2 `L2–L4` Architecture & Async `e150`/`e75`/Callosum Partition |
| [fig_r2_02_discovery_and_geometry.png](diagrams/fig_r2_02_discovery_and_geometry.png) | **Empirical (5 seeds)** | `R2-02` `K=6` Discovery & `R2-03` Honest Falsification of `H-R2-02` |
| [fig_r2_03_revision_ledger_mobius.png](diagrams/fig_r2_03_revision_ledger_mobius.png) | **Empirical (5 seeds)** | `R2-04` Unannounced Shift, `R2-05` Hybrid Ledger (incl. Seed `29003` Outlier), `R2-06` Möbius |
| [fig_r2_04_local_uncertainty_scaling.png](diagrams/fig_r2_04_local_uncertainty_scaling.png) | **Empirical (5 seeds)** | `R2-07` Temporal Chain, `R2-08` Misspecification ECE, `R2-09` 4-Axis Scaling |
| [fig_r2_05_async_grayskull_and_hermes.png](diagrams/fig_r2_05_async_grayskull_and_hermes.png) | **Empirical (HW + 5 seeds)** | `R2-10` Live Dual-Card Grayskull (`HiFi4`) & `R2-11` Multi-Tier Hermes A–D |

---

## Honest Bottom Line for Round 3

CLAR Round 2 proves that a modular causal learning substrate **can** genuinely discover hidden causal structure (`L2/L3`), blindly localize unannounced mechanism shifts (`L4`), represent nonadditive higher-order interactions, remain calibrated under structural misspecification, and utilize a secondary Grayskull `e75` card asynchronously for heavy counterfactual sweeps (`1.44×` speedup, `52.9%` lower tail latency). Equally importantly, Round 2 **prunes dead branches**: drop explicit geometric metric warps in favor of standard IIT-trained representations, fix non-convex attention restarts in the hybrid ledger for `d >= 64`, accept that purely local DFA trails temporal BPTT on deep recurrent chains (combining bounded local eligibility with selective replay/event-ledger provenance instead), and reserve dual-card `e75` offload strictly for heavy multi-hypothesis counterfactual regimes (`N_cf >= 48, D >= 2048`).
