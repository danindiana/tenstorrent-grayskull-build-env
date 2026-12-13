# CLAR-Causal: Final Research Report

**Project:** Structured Causal Credit Learning and Assignment Reservoir (CLAR-Causal)  
**Date:** December 12–13, 2026  
**Protocol Hash:** `CLAR-CAUSAL-PROTO-v2.0-FROZEN` (`3dc83429c4e3d0e30a046f7b1b31def5e890f2f9ef5005dc6aff04d8bb0501d2`)  
**Scope:** End-to-end execution of Stages A–H across 12 experimental environments (`CC-01`–`CC-12`), 33 verified literature references, 29 unit/differential/mutation tests (`15/15` mutations caught), a separate-context adversarial specification audit, 5-seed reserved confirmation (`[9001..9005]`), and live dual-card Tenstorrent Grayskull (`e150` + `e75`) hardware benchmarks.

---

## 1. Executive Answer to the Central Research Question

**Question:** Can a persistent, heterogeneous, locally learning neuromorphic reservoir learn structured causal credit assignments that preserve causal decomposition—and does it outperform conventional methods and benefit from a dual-Grayskull `e150 + e75` hardware split?

**Skeptical Verdict (Evidence-Backed, Separating Wins from Falsifications):**

1. **Where the CLAR Causal Decomposition Principle Succeeded Decisively:**
   - **Causal vs. Predictive Separation (CC-03, CC-05, CC-06):** Maintaining explicit observational vs. interventional likelihoods, structural posteriors $P(\mathcal{G},\theta\mid \mathcal{D})$, and explicit identifiability status cleanly defeated purely predictive RL/RNN methods (`RUDDER`, `GRU`, pooled regression) under Simpson-reversal confounding (CC-03: `-0.969` vs. true `-1.00`, while `RUDDER` emitted `+0.737` with wrong sign), spurious OOD reversal (CC-06: excess OOD MSE `0.009` vs. `RUDDER` `+4.34`), and confounded mediation (CC-05: exact `100%` abstention on unidentifiable `CDE/NIE` while identifying `TE=0.086`, and `100%` abstention with exact `epi_std=0.425` on the observationally equivalent pair $(\mathcal{M}_1, \mathcal{M}_2)$).
   - **Causal Geometry Beats Expressive Readouts (CC-08):** At matched parameter counts (`256–370` params), an unconstrained MLP (`G8`) achieved near-optimal observational prediction (`MSE = 0.0074`) yet failed reservoir-space interchange interventions catastrophically (`delta_abs = 1.789`, `delta_leak = 1.113`). Learned causal geometry transforms (`G2_StaticOrth`, `G4_SparseProj`, `G5_LowRankDyn`, `G6_Factorized`) cut `delta_abs` by **92%** (`0.131–0.143`) and off-target leakage by **95–99%** (`0.0068–0.059`), approaching privileged Interchange Intervention Training (`G7_IIT`: `0.123`).
   - **Vector Objectives & Localized Replacement (CC-07, CC-12):** Preserving vector objective channels $\mathbf{R}_t \in \mathbb{R}^K$ and deferring scalarization to a constrained Pareto decision boundary reached non-convex Pareto-optimal solutions unreachable by any positive linear weight vector, achieved **`0.0000` frozen-mechanism interference** under localized mechanism replacement on orthogonally rotated contexts (vs. monolithic global-BP `0.066` and catastrophic scalarized collapse `2.057`), and cut post-shift safety violations in the Hermes replayable advisory harness (`CC-12`) from **`53.8%`** (scalar bandit) down to **`4.8%`** with zero base-LLM weight modifications.
   - **Heterogeneous Callosum & Strict Local Multi-Step Learning (CC-09, CC-10):** Separating upstream eligibility (`S1`) and downstream causal valuation (`S2`) across a typed, exclusion-audited `CallosumBus` matched or beat centralized joint regression (`het MAE 0.034` vs. `cent 0.074`), exhibited near-zero forbidden-variable leakage (`R^2 = 0.0003` across Ridge + MLP), preserved cross-seed stitching (`MAE = 0.066`) and zero off-target Callosum interchange bleed (`0.0000`). Strictly local three-factor learning with mechanism/objective-indexed `LEARNING_SIGNAL`s (`CLAR_LocalExact`, zero global BPTT across 5 physical-time steps) achieved **`0.0301` behavioral credit MAE** (vs. `0.0216` Global BPTT and `0.960` scalar 3-factor) despite `0.100` parameter-gradient cosine similarity—proving behavioral causal attribution does not require exact BPTT weight transport.

2. **Where Simpler Baselines Matched or Beat CLAR (Null Hypothesis Retained in Part):**
   - **Static Tabular Causal Settings (CC-01, CC-04, CC-06):** Under matched intervention access, a conventional Interventional Bayesian Causal Graphical Model (`B14_IntCGM`) matched CLAR on CC-04 (`iab_mae = 0.0109`) and CC-06 (`ood_mse = 0.262` vs. `0.261`), and `B10_NeuralMLP_BP` / `B12_EventLog` achieved slightly lower main MAE on CC-01 (`0.014–0.017` vs. `0.027`, though CLAR's Bayesian shrinkage achieved `5×` lower off-diagonal leakage `0.0038` vs. `0.0195`). The neuromorphic reservoir adds **no inherent advantage** on static non-temporal tabular causal problems.
   - **Delayed Credit Optimization Bottleneck (`H2` Partially Falsified on CC-02):** While CLAR's fixed-size occupancy-masked soft selective memory (`S=8` slots) beat every fixed-state recurrent/decaying/RUDDER/GRU baseline (`0.71` vs. `1.88–2.00`), maintained exact `0.0` idle memory drift, and reduced large-slot (`S=24`) dilution (`0.318` vs. `0.425`), it **failed** the pre-registered `< 0.15` confirmation threshold (`d=32: 0.717`, `d=64: 0.708`) due to seed-to-seed gate optimization instability under long-horizon BPTT and **lost** to an explicit $O(T\cdot D)$ event log (`B12_EventLog_FullHistory`: `0.178`).
   - **Compressed Eligibility Sketches Off-Ceiling (CC-10):** Unlike Minicolumn R2-05's ceiling-saturated task (`0.99`), compressing eligibility traces to rank-1 (`0.371` MAE) or rank-4 (`0.293` MAE) degraded multi-step behavioral credit substantially relative to exact local traces (`0.0301`).

3. **Hardware Verdict (Naive Dual-Card `e150 + e75` Split Falsified):**
   - Live physical measurements on this workstation (`e150` Gen4×16 + `e75` Gen3×4 chipset-limited) proved:
     - **BF16 Slow-Decay Hazard Confirmed on Silicon:** Naive per-step BF16 decay on `e150` ($\Delta t/\tau = 10^{-3} < 2^{-9}$) stalled 100% at `1.000` (`0.393` abs error vs. exact `0.6065`). Accumulating exact physical $\Delta t$ in FP64 on the Callosum with lazy updates reduced error `13×` (`0.030`) with `20×` fewer hardware ops.
     - **CPU Wins Below $D \approx 270$:** Due to the `~1.0 ms` Python `ttnn` dispatch floor (and `32–40 ms` if `enable_program_cache()` is forgotten!), the Ryzen 7 7700 CPU beats `e150` for $D \in \{64, 128, 256\}$.
     - **Single-Card `e150` Wins Above $D \ge 512$:** Program-cached `e150` achieves **`1.65×` (`D=512`)** up to **`7.96×` (`D=4096`)** speedup over CPU with `PCC = 0.9957–0.9971`.
     - **Physical `e150 + e75` Splitting Is Suboptimal:** Synchronous single-episode splitting across `e150 → PCIe Callosum → e75` is **`1.13×–1.41×` SLOWER** than logical modularity on a single `e150` across all scales `D=64..4096` while drawing `+34 W` extra board power. Pipelined dual-card overlap under heavy 16-query counterfactual sweeps yields at most **`1.07×–1.15×`** at `D=2048` (`0.97×` at `D=1024`), bottlenecked by `e75`'s Gen3×4 link. **Logical modularity on a single `e150` is the superior architecture on this host.**

---

## 2. Specification Fidelity & Audit Summary

Following Section 11, a separate-context automated AI auditor (`Specification Fidelity Auditor`, explicitly disclosed as non-human) audited `CR-01`..`CR-11` prior to Stage F confirmation and caught **6 CRITICAL** and **9 HIGH** defects—including oracle feature/flag leaks in CC-04 and CC-05, oracle column slicing in CC-07, 140× parameter mismatch and trivial `delta_leak=0` in CC-08, and an impossible raw MSE threshold in H6 (`< 0.15` vs. `0.26` Bayes floor). All critical and high findings were remediated, locked into `CLAR-CAUSAL-PROTO-v2.0-FROZEN`, and verified with **29/29 passing tests** including **15/15 deliberate specification mutations (`MUT-01`..`MUT-15`) caught**.

---

## 3. Open Research Problems & Next Steps

1. **Local, Seed-Stable Selective Write Gating (Resolving H2):** Replacing BPTT-trained soft write gates in CC-02 with a locally learned salience/surprise write controller (or neuromodulated consolidation gate) that eliminates zero-gate local minima across arbitrary distractor horizons without needing $O(T\cdot D)$ event logs.
2. **Scalable Variational Structural Posteriors:** Extending `CR-07`'s exact small-$M$ Bayesian posterior $P(\mathcal{G},\theta\mid \mathcal{D})$ to medium/large mechanism graphs ($M \ge 10$) via amortized active causal discovery (ABCI/DiBS) while preserving calibrated abstention.
3. **Fused C++/SFPI Persistent Tensix Kernels:** Eliminating the `~1.0 ms` Python `ttnn` dispatch floor on Grayskull to lower the CPU-to-`e150` crossover from $D \approx 270$ down toward small online agent-loop dimensions ($D \le 128$).
4. **Live Hermes Tool-Use Deployment:** Connecting the validated single-card `e150` / CPU Callosum advisory core to live external Hermes workflows with real verifier feedback, deterministic authorization gates, and logged causal intervention budgets.
