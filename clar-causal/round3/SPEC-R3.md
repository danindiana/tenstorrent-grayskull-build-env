# CLAR-Causal Round 3 — Formal Specification (`SPEC-R3`)

## 1. Central Mandate: Compositional Sufficiency Without Resets or Experiment-Specific Switching

Round 1 established controlled causal credit primitives in `L0–L1`. Round 2 pushed individual mechanisms into `L2–L4` and transparently pruned unsupported claims (contradicting explicit geometric advantage `H-R2-02`, exposing `d=64` non-convex attention instability in `H-R2-04`, and showing local eligibility trails global temporal BPTT in `H-R2-06`).

**Round 3 tests composition itself as a falsifiable scientific hypothesis:**

> Can **one single persistent CLAR instance** $\mathcal S_t = (H_t, E_t, M_t, \mathcal E_t, Q_t, \mathcal G_t, \Theta_t)$—with zero resets across regimes and zero hidden evaluator-driven algorithm switching—simultaneously discover hidden mechanisms, discover unknown sparse higher-order interactions, retain delayed credit reliably, maintain calibrated open-world uncertainty, detect and localize unannounced environmental shifts, preserve semantic interface compatibility across module updates, exploit adaptive dual-card Grayskull scheduling when justified, and improve persistent agent-harness outcomes against strong conventional causal competitors?

---

## 2. Architecture Decisions Directly Grounded in Round 2 Evidence

In accordance with Round 3 Section 23 (*"The architecture is an empirical hypothesis, not an ideological commitment"*):
1. **Explicit geometric metric warps (`M02..M05`) are DROPPED from the default architecture** because Round 2 (`H-R2-02` contradicted) proved standard IIT-trained representations outperform them under matched supervision.
2. **Purely local DFA is replaced in the integrated architecture by two-timescale Hybrid Local+Global Learning (`R3-05`)**: online forward eligibility updates $\theta_{t+1} = \theta_t + \eta_{\mathrm{local}} L_t E_t$ paired with periodic or drift/uncertainty-triggered replay correction $\theta_{t^+} = \theta_{t^-} - \eta_{\mathrm{global}} \nabla_\theta \mathcal L_{\mathrm{replay}}$.
3. **Exact historical event ledger $\mathcal E_t$ is RETAINED as a first-class persistent construct** paired with a reliably initialized neural salience/retrieval index $M_t$, with **100% honest programmatic `.nbytes` accounting** (`neural_bytes + ledger_bytes`).
4. **Dual-card Grayskull `e150`+`e75` is governed by a Runtime Workload-Aware Scheduler (`R3-08`)** rather than static permanent dual-card execution: light workloads run on `E150_ONLY` (or `E75_ONLY` for minimum energy); heavy counterfactual/discovery workloads offload asynchronously to `e75` (`DUAL_ASYNCHRONOUS`) with hard snapshot version checking and staleness ceiling `K_max = 4`.

---

## 3. Core Round 3 Investigations (`CLAR-R3-00` through `CLAR-R3-10`)

- **`CLAR-R3-00`**: Reproduction of all 8 priority Round 2 results + semantic regression corpus.
- **`CLAR-R3-01`**: Unified procedurally generated nonstationary causal environment (Tiers 0–5, distinct graph topologies/functions/obs maps/change schedules across splits).
- **`CLAR-R3-02`**: One persistent CLAR architecture $\mathcal S_t$ + 8 integration controls + compositional performance gap $\Delta_k$ + interference matrix $J_{ij}$ + commutativity tests $\mathcal L_i \circ \mathcal L_j$ vs $\mathcal L_j \circ \mathcal L_i$.
- **`CLAR-R3-03`**: Unknown sparse higher-order interaction discovery (including zero-marginal-correlation 2-way/3-way XOR!) across $K \in \{8, 16, 32, 64\}$.
- **`CLAR-R3-04`**: Forensic diagnosis of Round 2 `d=64` seed `29003` failure + 20-seed development reliability engineering (mean, median, quantiles, worst seed, failure rate).
- **`CLAR-R3-05`**: Two-timescale hybrid local + global learning across 8 correction frequencies & matched compute accounting.
- **`CLAR-R3-06`**: Semantic learning interfaces across 10 strategies under upstream representation swap, permutation, orthogonal drift, rescaling, nonlinear drift, and mechanism split.
- **`CLAR-R3-07`**: 10-regime persistent structural learning trajectory without resets (forward/backward transfer, regime recurrence, formal structural ops `CREATE/REVISE/REACTIVATE/SUSPEND_MECHANISM`, `CREATE/REMOVE_INTERACTION`).
- **`CLAR-R3-08`**: Live Tenstorrent Grayskull (`e150` + `e75`) adaptive workload-aware scheduler across 6 modes with PCC, MaxAbs, RelL2, Spearman rank stability, behavioral action agreement, and snapshot-version rejection.
- **`CLAR-R3-09`**: Strong matched-budget conventional competitors (`StrongLedgerCausal`, `BayesianModularCausal`, `GRU`, `TransformerHistory`, `MonolithicNeuralCausal`, `ModularGlobalBPTT`, `OracleCausal`) + mandatory retrained & inference-only component necessity ablations.
- **`CLAR-R3-10`**: Persistent Hermes advisory evaluation across chronologically split & **held-out real sandboxed software-engineering task families** (12 distinct real Python bug families + real recorded Grayskull/R1–R2 telemetry; ZERO fabricated lookup tables!).
