# CLAR-Causal Counterevidence, Null Hypotheses, and Falsification Conditions

**Document Status:** Stage A — Skeptical Counterevidence Register

This document records theoretical, empirical, and hardware counterevidence against the central CLAR hypothesis **before** running CLAR experiments, ensuring our research actively tests where CLAR should fail or lose to simpler baselines.

---

## 1. Theoretical Counterevidence & Impossibility Boundaries

1. **Causal Hierarchy Theorem (Bareinboim et al., 2022):** No neural reservoir, regardless of size, timescales, or local plasticity, can identify $\mathcal{L}_2$ interventional effects from purely $\mathcal{L}_1$ observational data without structural assumptions or interventions. *Implication:* If CLAR claims to solve CC-03 from observational data alone, the implementation has a bug or data leak.
2. **Unsupervised Disentanglement Impossibility (Locatello et al., 2019):** A geometry transform $T(h)$ trained purely on observational reconstruction cannot guarantee disentanglement of independent causal mechanisms up to permutation. *Implication:* Geometry adaptation in CC-08 requires interventional or multi-environment contrast; without it, fixed or unconstrained readouts may match $T(h)$.
3. **Failure of Penalty-Based Invariance (Rosenfeld et al., 2021):** Passive regularization penalties (like IRMv1) fail in nonlinear regimes and when environment diversity is small. *Implication:* CC-06 requires genuine interventional identification or invariant mechanism testing, not merely gradient penalties.
4. **Matrix Superposition Cannot Emulate Softmax Attention (Minicolumn `R2-02 P7`):** Formally proved via 2-item counterexample (`{(k,v),(-k,-v)}` vs `{(k,2v)}`). *Implication:* Delta-rule matrix memory alone cannot solve arbitrary conjunctive/selective slot retrieval without read-side or slot-based mechanisms.
5. **Online Local Gradient Truncation Bias (Marschall et al., 2020; Bellec et al., 2020):** Strictly local eligibility traces (e-prop, RFLO) discard cross-unit recurrent Jacobian paths, causing systematic bias whenever credit must flow through multi-hop nonlinear recurrent interactions. *Implication:* In CC-10, local learning is expected to exhibit lower parameter-gradient cosine similarity than BPTT; the empirical question is whether structured mechanism-indexed signals still preserve behavioral attribution accuracy.
6. **Attention & Correlation Are Not Causal Explanations (Jain & Wallace, 2019; Pearl, 2009):** High decoding accuracy, CKA similarity, or attention weights on predictive features do not validate causal credit.

---

## 2. Empirical Counterevidence from Prior Artifacts

1. **Unbounded Attention Beat Fixed Minicolumn (`R2-01 C4`, `R2-04`):** `GRU+attention` achieved `0.9999` vs `mc_delta` `0.856` on MC-03 (at the cost of $O(T)$ growing state). Simple explicit event-log + estimator baselines may similarly dominate CLAR whenever memory capacity is unconstrained.
2. **Hard / Straight-Through Selective Writes Failed (`R2-02 B-02`, `R2-08 H2-13`):** Both hard thresholding (`g > 0.5`) and straight-through (`skip_st`) collapsed (`0.21–0.33`).
3. **Unresolved `skip_soft` OOD Collapse at $d=48$ (`R2-08 B-25`):** Increasing slot count from 16 ($d=32$) to 24 ($d=48$) *degraded* OOD delay-48 accuracy from `0.979` to `~0.17–0.21`! More persistent capacity can hurt if unused slots accumulate filler leakage.
4. **Distributed Optimization Slowdown (`R2-06`):** Splitting a single column into 8 communicating modules required 3× more training steps (9,000 vs 3,000) even with oracle routing, and learned routing stayed unconverged (`0.30–0.41`). Heterogeneous modularization carries a real optimization tax.
5. **BF16 Update Dead-Zone (`Tilebrane v0.2.0 ADV-11`, `Minicolumn P6`):** Native BF16 dropped `−15.2 pp` (79% stalled updates) at $\eta = 5\times 10^{-3}$ due to 7-bit mantissa truncation.

---

## 3. Hardware Counterevidence Against the Dual-Grayskull Split

From `stress_tests/audit2.md` and `R2-07`:
1. **Dispatch Floor Dominates Small Models:** Python `ttnn` op dispatch adds `~1.0–1.7 ms/tick` flat for $D \le 256$–$512$, making an 8-core Ryzen 7 7700 CPU **10–100× faster** than Grayskull for tiny toy SCMs ($D \le 128$)!
2. **Severe PCIe Asymmetry & Transfer Tax:** `e75` is chipset-limited to PCIe Gen3×4 (`0.98 GB/s` ROW_MAJOR H2D vs `e150` `2.78 GB/s`). Routing Callosum tensors `e150 -> Host CPU -> e75 -> Host CPU -> e150` every step incurs two PCIe round-trips plus host synchronization.
3. **Null Hardware Hypothesis $\mathcal{H}_{0,\mathrm{hw}}$:** For small-to-medium CLAR workloads ($D \le 512$, single-episode step-by-step execution), **CPU execution beats single-card Grayskull, and logical modularity on a single `e150` beats physical splitting across `e150 + e75`**. Physical dual-card splitting can only win when batched workload compute exceeds both PCIe transfer latency and `e75`'s 56 W power-capped compute rate, or when persistent state exceeds single-card L1/DRAM budgets.

---

## 4. Explicit Falsification Conditions

The CLAR-Causal hypothesis will be recorded as **FALSIFIED** (in whole or for the specific mechanism) if any of the following hold on reserved confirmation seeds:
- **F1:** Under matched information & intervention access, an explicit event-log + conventional causal graphical model or GRU matches or beats CLAR across CC-01..CC-07 at equal or lower state/compute cost.
- **F2:** Learned geometry deformation $T(h)$ in CC-08 fails to reduce causal abstraction discrepancy $\delta_{\mathrm{abs}}$ relative to an equal-parameter unconstrained MLP readout or fixed geometry.
- **F3:** Local learning in CC-10 fails to maintain behavioral credit localization above threshold (or collapses whenever gradient cosine drops below 0.5).
- **F4:** Preserving vector objectives shows no advantage over linear scalarization on non-convex Pareto selection or CC-07 mechanism-replacement transfer.
- **F5:** On CC-11 hardware benchmarks, dual-card `e150+e75` execution is strictly slower or less energy-efficient than single-card `e150` across all tested scales $D \in [64, 2048]$.
- **F6:** On CC-12 Hermes advisory transfer, CLAR-Causal provides no statistically consistent improvement over a frozen base policy or a simple scalar bandit advisor.
