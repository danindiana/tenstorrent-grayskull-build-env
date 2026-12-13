# CLAR-Causal Round 3 — Final Research Report (`FINAL-REPORT-R3`)
## Compositional Sufficiency, Persistent Learning, and Structural Credit Discovery

**Program Status:** One-shot untouched confirmation completed on fresh seeds `[39001..39005]`, unseen procedural DAG topologies `G_confirm_0..4`, delayed horizons $d \in \{64, 96\}$, and unseen held-out real Python bug families `F09..F12`.
**Protocol Integrity:** `protocols/protocol_r3_confirm.json` (`SHA-256: 308c75aee5ab0468...`) frozen **AFTER** 3-pass independent separate-context adversarial audit (`AUDIT-R3.md`, `SHA-256: b30704d9b636dc50...`, Disposition: **`PASS_WITH_LIMITATIONS`**, `0` open `CRITICAL`/`HIGH` defects, `3/3` CRITICAL + `10/10` HIGH + `6/6` MEDIUM resolved).
**Verification:** `32/32` Round 3 tests passing (`6` unit/differential + `18` behavioral mutations `MUT-R3-01..18` + `8` Round 2 regression corpus tests `REG-01..08`), zero edits to Round 1 or Round 2 artifacts, zero privacy leaks.

---

## 1. Executive Verdict on the Central Round 3 Question

> **Central Question:** *Do individually sufficient computational mechanisms remain sufficient when composed into a single persistent, heterogeneous learning system operating without resets?*

**Answer (`SUPPORTED WITH LIMITATIONS`):**
**Yes — when architectural subspace isolation, exact historical provenance ($\mathcal E_t$), explicit semantic interface contracts ($T_{\mathrm{adapt}}$), and a persistent structural library ($\mathcal G_t$) are preserved explicitly.** One single persistent `PersistentCLAR` instance traversed all 5 capabilities across 5 unseen procedural DAG topologies `G_confirm_0..4` with **zero resets** (`MCC = 0.9497`, `delayed MAE = 0.0404`, `3-way XOR MSE = 0.0000`, `blind shift ID = 1.000`, `unaffected drift = 0.0000`).

**However, our adversarial controls force three sobering scientific conclusions that forbid hype:**
1. **No Unstructured Reservoir Magic (`H-R3-09` = PARTIALLY SUPPORTED / MIXED):** Classical zero-NN modular causal + exact ledger systems (`StrongLedgerCausal_ClassicalSpectral` `0.0886`, `2056 B`; `BayesianModularCausal` `0.0881`, `2312 B`) and `ModularGlobalBPTT` (`0.0413`, `2024 B`) are remarkably strong competitors. The persistent value of CLAR lies in its **causal decomposition, exact event ledger, spectral-hybrid indexing, and versioned structural library**, NOT in an unstructured recurrent reservoir.
2. **Upstream Drift Breaks Uncalibrated Composition:** Wherever modules share representations (`discovery -> revision`), rotating the upstream observation map ($Q_0 \to Q_1$) produces severe uncalibrated downstream interference (`max_abs_offdiag_J = 5.77`, `kappa_disc_rev = 0.335`), proving that **typed, interchange-calibrated semantic interfaces (`R3-06`) are non-optional**.
3. **Conditional Dual-Card Hardware Value:** On live Tenstorrent Grayskull `e150` + `e75`, non-blocking asynchronous dual-card execution delivers real `1.50×–1.52×` speedups on heavy counterfactual workloads (`D=2048..3072, B=256`) and `1.43×` mixed-stream speedup / `17.1%` p95 reduction over static `e150`, while single `e150` wins light workloads (`W2`), CPU FP64 is mandatory for exact precision (`W1`), `e75` alone uses lowest energy (`1346 mJ`), and `DUAL_SYNC` loses everywhere (`42.87 ms`).

---

## 2. Explicit Answers to All 15 Mandatory Round 3 Scientific Questions (Section 24)

Each answer states an explicit evidence classification: **`Supported`**, **`Supported with Limitations`**, **`Partially Supported / Mixed`**, or **`Contradicted`**.

1. **Q1 — Did Round 2's core results independently reproduce, and did audit remediation genuinely alter computation?**
   - **Classification:** **`Supported`** (`CLAR-R3-00`, `REPRODUCTION-R3.md`).
   - **Evidence:** All `8/8` priority Round 2 findings reproduced with exact `0.0` numerical delta from source (`r3_00_r2_reproduction.json`), including bit-exact reproduction of R2 seed `29003` (`MAE = 1.8377`, `step0_mass = 0.3256`). All `8/8` preserved Round 2 defective patterns pass in `regression-corpus/test_r2_regression_corpus.py`.

2. **Q2 — Can one persistent CLAR instance compose discovery, delayed credit, interaction discovery, uncertainty, and revision without resets?**
   - **Classification:** **`Supported with Limitations`** (`H-R3-01`, `R3-02`).
   - **Evidence:** Across unseen `G_confirm_0..4` with `reset_count = 0`, `PersistentCLAR` achieves `MCC = 0.9497 ± 0.0094`, `delayed MAE = 0.0404 ± 0.0233`, `XOR MSE = 0.0000`, `shift ID = 1.000`, `unaffected drift = 0.0000`. **Limitation:** Capabilities 1–4 achieve `Delta_k = 0.0` through modular parameter subspace isolation; true representational coupling (`discovery -> revision`) exhibits real non-zero interference (`max_abs_offdiag_J = 5.77`) under `Q0 -> Q1` shift until recalibrated.

3. **Q3 — What is the measured interference matrix $J_{ij}$ and do learning operators commute?**
   - **Classification:** **`Supported`** (`R3-02`, `COMPOSITIONAL-SUFFICIENCY.md`).
   - **Evidence:** Decoupled operators commute (`kappa_disc_del = 0.0000`), whereas coupled upstream-downstream operators **do not commute** (`kappa_disc_rev = 0.3352 ± 0.5309` on confirm; `1.484` on dev), and shared-weight monolithic updates suffer destructive interference (`J_mono = -1.2139 ± 0.6622`).

4. **Q4 — Can CLAR discover unknown sparse higher-order interactions (including zero-marginal 3-way XOR) without knowing support or order?**
   - **Classification:** **`Supported with Limitations`** (`H-R3-03`, `R3-03`).
   - **Evidence:** `CLAR_MarginalFree_Discovery` achieves **`F1 = 1.000 ± 0.000`, `FDR = 0.000`, `cf_mse = 0.00001`** at $K = 8, 16, 32, 64$ (`9.99 ms` at $K=64$), beating `HierarchicalSparsity` (`F1 = 0.500, MSE = 2.71`), `PairwiseSparse` (`0.800, 1.57`), `FactorizationMachine` (`0.800, 2.16`), and tuned `NeuralMLP` (`MSE = 2.39` in `1524 ms` at $K=64$). **Limitation:** Guaranteed specifically under uniform binary interventional inputs $A \in \{0,1\}^K$.

5. **Q5 — What caused Round 2's catastrophic $d=64$ seed `29003` failure, and is delayed-credit training now reliably trainable?**
   - **Classification:** **`Supported with Limitations`** (`H-R3-04`, `R3-04`).
   - **Evidence:** Forensic autopsy proved via inference-only spectral swap (`MAE: 1.8377 -> 0.1202`, `15.3×` drop) that information was **intact in $\mathcal E_t$** and lost solely to a non-convex Adam local saddle under random `w_q` initialization. Deterministic unsupervised spectral-contrastive initialization (`M4_CLAR_SpectralHybrid`) achieved **`0/30` catastrophic failures** across 20 dev seeds ($d=64$, worst `0.1587`), 5 confirm seeds ($d=64$, worst `0.1228`), and 5 confirm seeds ($d=96$, worst `0.1521`), whereas R2 random-init failed on `1/20` dev (`1.9182`) and `1/5` confirm $d=96$ (`0.6036`). **Limitation:** Assumes elevated observational norm at the consequential step.

6. **Q6 — Does hybrid two-timescale local + periodic global learning improve the accuracy–latency–compute frontier?**
   - **Classification:** **`Supported (Pareto Tradeoff)`** (`H-R3-05`, `R3-05`).
   - **Evidence:** Under strict sample-weighted FLOPs, `Hybrid_Every16` achieves `final MAE = 0.0806 ± 0.0396` at `0.65×` BPTT compute (closing `90%` of the gap from `Pure_LocalElig` `0.1379` to `Pure_GlobalBPTT` `0.0732` at `1.00×`, and beating `Offline_PeriodicOnly_64` `0.3873` by `4.8×`), while `Hybrid_DriftTriggered` achieves the fastest immediate post-shift MAE (`0.2314` vs BPTT `0.3783`) at `0.45×` compute. Global BPTT retains the best asymptotic MAE.

7. **Q7 — Can semantic interface contracts preserve causal compatibility across upstream module replacement without full downstream retraining?**
   - **Classification:** **`Supported`** (`H-R3-06`, `R3-06`).
   - **Evidence:** Orthogonal rotation, permutation, and dim-change preserve **`CKA = 1.000` & `SVCCA = 1.000`** yet destroy raw downstream interchange (`I01 = 2.06–2.64`). Blind `I09_IIT_CausalContract` (zero `drift_type` peeking!) restores `E_iface = 0.0061–0.0084` across all 5 linear drifts and `0.0884` (`<= 0.10`) on `nonlinear_warp` using only `48` calibration pairs, while `I10_VersionedSnapshotGuard` blocks `100%` of uncalibrated version mismatches.

8. **Q8 — Does persistent structural learning survive 10 sequential nonstationary regimes without resets (recurrence, obs shift, unidentifiability, dormancy)?**
   - **Classification:** **`Partially Supported`** (`H-R3-02`, `H-R3-07`, `R3-07`).
   - **Evidence:** Across 1,000 continuous steps with zero resets and all 4 un-hinted Walsh interaction candidates, `PersistentCLAR_StructuralLib` achieves exact **`0.0000` unidentifiable R8 drift** (vs `0.342` SGD / `0.310` EWC), exact **`0.0000` 1,000 s R9 dormancy drift**, and **`7.2 ± 2.6` step Regime-6 recurrence recovery** (`10.3×` faster than `ContinualSGD` `73.8` steps, `9.1×` faster than Fisher `EWC` `65.4`). **Limitation:** Slightly exceeded the strict `<= 5` step target (`7.2` steps due to 6-step excitation variance guard) and showed higher active-regime seed variance (`0.0527 ± 0.0648`).

9. **Q9 — Does multi-faceted persistent uncertainty prevent silent overconfident corruption when structure is non-identifiable?**
   - **Classification:** **`Supported`** (`R3-02`, `R3-07`, `MUT-R3-11`).
   - **Evidence:** Explicit excitation/identifiability tracking inside `PersistentCLAR` & `R3-07` produced `0.0000` causal parameter corruption across all 5 confirmation runs of Regime 8 (`A2 == +1` locked + bias jump), while non-abstaining `ContinualSGD` (`0.3421`), `EWC` (`0.3104`), and `ChangePoint_GlobalReset` (`0.7400`) all corrupted their causal weights.

10. **Q10 — Does runtime workload-aware scheduling across live Grayskull `e150`, `e75`, and `CPU` outperform static policies?**
    - **Classification:** **`Supported with Limitations`** (`H-R3-08`, `R3-08`, `HARDWARE-R3.md`).
    - **Evidence:** On live physical `e150` + `e75` with real amortized PCIe transfers and true FP64 on `W1`, `ADAPTIVE_SCHEDULER` achieves **`1.431×` speedup & `17.05%` p95 reduction** vs static `E150_ONLY`, **`1.994×`** vs `DUAL_SYNC`, **`19.63×`** vs `CPU_ONLY`, **`1.503×–1.517×`** heavy async speedup (`W4`/`W5`), lower p95 (`25.65` vs `25.80 ms`) and lower energy (`1726` vs `1788 mJ`) than static `DUAL_ASYNC`, and **`100%` stale/mismatch snapshot rejection**. **Limitations:** Static `DUAL_ASYNC` is `2.3%` faster on raw BF16 mean latency (`20.77` vs `21.25 ms`, violating W1 FP64); `E75_ONLY` uses lowest energy (`1346 mJ`).

11. **Q11 — Is PCC sufficient to validate Grayskull numerical fidelity for causal credit decisions?**
    - **Classification:** **`Contradicted` (PCC Alone Is Insufficient!)** (`R3-08`, `MUT-R3-17`).
    - **Evidence:** Live `W5_HeavyLarge` (`D=3072, HiFi4`) recorded `PCC = 0.99882` and `Spearman = 0.99890` alongside `MaxAbs = 0.330`, `RelL2 = 0.0717`, and **`12.5%` argmax action flips** (`behavioral_action_agreement = 0.875`). Exact precision control and slow decay must stay on CPU FP64/FP32.

12. **Q12 — Is the integrated CLAR architecture genuinely necessary compared to strong conventional causal/ledger systems?**
    - **Classification:** **`Partially Supported / Mixed`** (`H-R3-09`, `R3-09`).
    - **Evidence:** Every component of CLAR is proven necessary by retrained and inference-only ablations (`-ExactLedger: 0.040 -> 2.911`, `-SalienceQuery: 2.852`, `-GlobalCorrection: 0.387`, `-HighOrderTerms: 0.000 -> 1.347`, `-ChangeDetection: 0.000 -> 0.098`). **HOWEVER**, `ModularGlobalBPTT` (`0.0413`, `2024 B`) and `TransformerHistorical` (`0.0462`, `3244 B`) match CLAR on delayed credit, and zero-NN `StrongLedgerCausal_ClassicalSpectral` (`0.0886`, `2056 B`) / `BayesianModularCausal` (`0.0881`, `2312 B`) match discovery/interactions/revision at `18%` less memory. Thus **no superiority claim for an unstructured neural reservoir is supported**; CLAR's advantage is modular causal composition + spectral-refined ledger indexing (`2.2×` lower delayed MAE than classical spectral).

13. **Q13 — Does persistent CLAR improve externally verified agent outcomes on UNSEEN sandboxed software-engineering bug families without altering LLM weights?**
    - **Classification:** **`Supported with Limitations`** (`H-R3-10`, `R3-10`, `HERMES-EVALUATION-R3.md`).
    - **Evidence:** On **unseen held-out Python bug families `F09..F12`** post-shift (zero oracle labels, identical 11-dim real AST+exception features across all 9 advisors), `A09_PersistentCLAR_Advisor` achieves **`completion = 0.928 ± 0.024`, `viol = 0.016`, `recovery = 4.2 steps`, `repeated_err = 0.000`**, outperforming `A05_ExactEventLog` (`0.906, rec 10.8`), `A06_ScalarBandit` (`0.791, viol 0.131`), `A07_MultiObjBandit` (`0.456, viol 0.075`), `A08_ConventionalCausal` (`0.819, viol 0.141`), and `A01_FrozenHermes` (`0.000, viol 1.000`). **Limitation:** Hand-crafted `A02_DeterministicRule` scores `1.000` when bug rules are explicitly known in advance.

14. **Q14 — Did all 18 behavioral mutation tests and the independent 3-pass adversarial audit meaningfully catch real defects prior to confirmation?**
    - **Classification:** **`Supported`** (`AUDIT-R3.md`, `mutation-tests/test_mutations_r3.py`).
    - **Evidence:** All `18/18` behavioral mutations + `8/8` R2 regression tests + `6/6` unit tests pass (`32/32`). Crucially, the separate-context 3-pass adversarial audit caught **3 `CRITICAL`** (`CRIT-01..03`) and **10 `HIGH`** (`HIGH-01..09`, `HIGH-NEW-01`) real scientific defects **before** `protocol_r3_confirm.json` was frozen — directly preventing leakage, FLOP undercounting, and no-op ablations from contaminating confirmation. Same-model-family and read-only sandbox blind spots are explicitly disclosed.

15. **Q15 — What is the concrete engineering blueprint for deploying CLAR in a production Hermes + Grayskull stack?**
    - **Classification:** **`Engineering Deduction Grounded in Measured Evidence`**.
    - **Blueprint:**
      1. **Keep the exact append-only Callosum Event Ledger ($\mathcal E_t$) on CPU** (exact timestamps, exact FP64 slow-decay/dormancy clocks, deterministic sandbox verification, and `AsyncSnapshotGuard` version/staleness gating with `K_max <= 4`).
      2. **Do NOT use an unstructured monolithic reservoir or explicit geometric warps** (both empirically contradicted/outperformed). Use **modular causal parameter blocks** (`W_unmix`, spectral-initialized ledger indexer, sparse Walsh/factor interaction discoverer, blind change-point structural archive $\mathcal G_t$, and blind IIT semantic interface adapters `I09/I10`).
      3. **Use Adaptive Grayskull Routing (`R3-08`):** Route exact FP64/tiny tasks to CPU, light BF16 online projections (`D <= 1024`) to single `e150`, energy-constrained light tasks to `e75`, and heavy batched counterfactual/replay bursts (`D >= 2048, B >= 256`) to non-blocking `DUAL_ASYNC` (`e150 + e75`, zero Python threading GIL contention!).
      4. **Deploy CLAR as a Strictly Advisory Multi-Objective Layer Above Static Linters:** Keep verified deterministic rules (`A02`) as hard guardrails; use `PersistentCLAR` to learn nonstationary tool-policy shifts, unseen bug-family transfer, and localized mechanism suspension without touching LLM weights.
