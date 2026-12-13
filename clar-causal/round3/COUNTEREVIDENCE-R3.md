# CLAR-Causal Round 3 — Counterevidence, Contradictions & Negative Results (`COUNTEREVIDENCE-R3`)

This document preserves **every negative, contradicted, partial, and boundary-limited finding** across Rounds 1, 2, and 3 without spin or suppression.

## 1. Preserved Round 1 & Round 2 Contradictions (Still Standing)
1. **Explicit Causal Geometry Warps Contradicted (`H-R2-02`):** Under matched interventional supervision, an unconstrained IIT-trained MLP (`E_comp = 0.0537`) beat explicit geometric warps (`0.0735`). Round 3 permanently pruned explicit geometric warps.
2. **Purely Local Learning Failed Global BPTT Parity (`R2-07`):** Pure local DFA (`MAE = 0.341`) could not match global BPTT (`0.082`). Round 3 replaced pure-local claims with explicit two-timescale hybrid learning (`R3-05`).
3. **Synchronous Dual-Card Grayskull Always Loses (`R1` & `R2` & `R3`):** Across all three rounds, lockstep synchronous dual-card execution is `28%–41%` slower than logical modularity on a single `e150` (`42.87 ms` vs `30.76 ms` in `R3-08`).
4. **BF16 Naive Slow Decay Stalls at Unity (`R1` & `R2`):** Confirmed in `REG-06` (`abs_err > 0.30` when `dt/tau < 2^-9`).

## 2. New Round 3 Counterevidence & Partial / Mixed Confirmation Findings
1. **No Reservoir Dominance Over Modular Classical + Ledger Systems (`H-R3-09` = PARTIALLY SUPPORTED / MIXED):**
   - On untouched confirmation (`G_confirm_0..4`), `ModularGlobalBPTT` (`0.0413`, `2024 B`) and `TransformerHistorical` (`0.0462`, `3244 B`) essentially match `IntegratedCLAR` (`0.0404`, `2524 B`) on delayed credit.
   - **Zero-neural-network classical competitors** (`StrongLedgerCausal_ClassicalSpectral`: `0.0886`, `2056 B`; `BayesianModularCausal`: `0.0881`, `2312 B`) match `IntegratedCLAR` identically on latent discovery (`0.9497`), unknown 3-way XOR (`0.0000`), and blind revision (`1.000`, `0.0000` drift) while using **18% fewer persistent bytes**.
   - **Conclusion:** CLAR's genuine scientific value comes from **explicit causal decomposition + exact historical ledger + modular structural library**, NOT from an unstructured neural reservoir!
2. **Modular Subspace Isolation vs. Entangled Coupling (`R3-02`):**
   - Capabilities 1–4 show `Delta_k = 0.0` and `kappa_disc_del = 0.0` because `PersistentCLAR` isolates their parameter blocks. Conversely, where genuine upstream-downstream coupling exists (`discovery -> revision`), rotating the upstream observation map ($Q_0 \to Q_1$) causes massive uncalibrated downstream interference (`max_abs_offdiag_J = 5.77`, `kappa_disc_rev = 0.335`), proving neural interfaces **require** explicit semantic contracts (`R3-06`).
3. **Regime-6 Recurrence Target Slightly Missed in 12-Dim Unknown-Interaction Space (`H-R3-02` = PARTIAL):**
   - In the harder 12-dim stream (`R3-07`), `PersistentCLAR_StructuralLib` recovered Regime 6 in `7.2 ± 2.6` steps — `10.3×` faster than `ContinualSGD` (`73.8`) and `9.1×` faster than `EWC` (`65.4`), yet slightly slower than the original `<= 5` step target because safe unidentifiability checking requires `>= 6` steps of post-shift action excitation. Mean active MAE (`0.0527 ± 0.0648`) also had higher seed variance than `ContinualSGD` (`0.0541 ± 0.0063`).
4. **Global BPTT Retains Asymptotic Accuracy Ceiling (`R3-05`):**
   - Under honest sample-weighted FLOPs, `Pure_GlobalBPTT` (`0.0732`) still edges out `Hybrid_Every16` (`0.0806` at `0.65×` compute) and `Hybrid_DriftTriggered` (`0.1650` at `0.45×` compute, despite winning immediate post-shift adaptation `0.2314`). `Hybrid_Distillation` (`0.1802` at `0.66×`) underperformed direct periodic replay.
5. **BF16 Hardware Behavioral Flips Despite `PCC = 0.9988` (`R3-08`):**
   - On live Grayskull `W5_HeavyLarge` (`D=3072, HiFi4`), `PCC = 0.99882` and `Spearman = 0.99890` still produced `MaxAbs = 0.330` and **`12.5%` argmax action flips** vs FP64 reference. Furthermore, `E75_ONLY` remained the lowest-energy static mode (`1346 mJ` vs Adaptive `1726 mJ`), and static `DUAL_ASYNC` was `2.3%` faster in raw BF16 mean latency (`20.77` vs `21.25 ms`, at the cost of violating W1's FP64 precision constraint and slightly higher p95/energy).
6. **Domain-Engineered Deterministic Rules Beat Learned Advisors on Known Bug Rules (`R3-10`):**
   - On the 12 structured Python AST bug families, a hand-written 4-branch `A02_DeterministicRule` scored `1.000` with `0.000` violations vs `A09_PersistentCLAR_Advisor`'s `0.928` (`0.016` viol). Learned causal advisors are strictly inferior to exact verified static rules when rules are completely known; they earn their keep only under unannounced policy shifts and unknown bug/tool mappings.
7. **Validity Boundaries Exposed by Audit (`MED-01`, `MED-03`):**
   - `R3-03` Walsh-Hadamard orthogonality is restricted to uniform binary interventional inputs $A \in \{0, 1\}^K$.
   - `R3-04` unsupervised L2-norm-contrastive initialization assumes the consequential step has elevated observational norm relative to background distractors.
