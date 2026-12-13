# CLAR-Causal: Master System & Research Specification

**Version:** `0.1.0-spec`  
**Stage:** Stage A — Formalization Prior to Implementation  
**Central Design Principle:** *Preserve causal structure before optimizing behavior. Preserve independent constructs before learning their interactions. Preserve mathematical meaning across every computational boundary.*

---

## 1. Research Objective & Skeptical Framing

CLAR-Causal investigates whether a persistent, heterogeneous, locally learning reservoir can learn **structured causal credit assignments** that preserve the independently intervenable mechanisms, temporal dependencies, interaction structure, multi-objective decomposition, and identifiability uncertainty of a task environment—operating independently of an LLM's weights.

We treat both the neuromorphic architecture and the proposed `e150` / `e75` / Callosum hardware split as **falsifiable hypotheses**, not foregone conclusions. Under matched information, intervention access, state capacity, and compute budgets, our null hypothesis $\mathcal{H}_0$ states that conventional recurrent networks, tabular/graphical causal models, or standard RL credit-assignment methods achieve equivalent or superior performance.

---

## 2. Synthesis of Prior Research Artifacts (Hilbertbrane, Tilebrane, Minicolumn)

Direct inspection of `hilbertbrane_research/`, `tilebrane` (tags `v0.1.0`, `v0.2.0`, commits `b5ab18d`, `7e3872f`, `36d4d07`, `75b0990`), and workstation hardware stress tests (`stress_tests/audit2.md`) yields the following evidence audit:

### 2.1 Confirmed vs. Exploratory Status of Prior Findings

| Source | Finding | Verified Value | Confirmation Status |
|---|---|---|---|
| **Hilbertbrane (`D-H01`, `D-H02`)** | Internal decoding >> motor decoding (Double Lock: scalar 3-factor + low fan-in) | Interior 65–78% vs motor ~25–30%; scalar 3-factor 28.5% vs DFA vector 87.5% | Exploratory diagnostic (`[201..203]`); confirmed under Dale constraints in `v0.2.0 ADV-08` |
| **Tilebrane `v0.2.0`** | Rotated 7-task suite without channel shortcuts (`Q_train`) | `Tilebrane_v020` passes 7/7 aggregate (`T2b_dist` 86.2%, `T3_stream` 92.9%, `T6_overlap` 100%) | **Pre-registered Confirmatory** (`[701..705]`, 5 untouched seeds) |
| **Minicolumn R2-01** | Diagonal retention `(1-a)⊙h` essential; dense cross-unit $A$ dispensable (`C6a/b/c`) | Zeroing `h`: −0.432; zeroing `A`: −0.025 (trained `A=0`: −0.004) | **Pre-registered Confirmatory** (`3000–3004`, $n=5$) |
| **Minicolumn R2-03** | Delta memory write intact vs read loss | Oracle write recoverability 0.999 vs behavioral retrieval 0.86 (read loss 0.14); `slots_cand` clue-order invariant (`B-before-A`: 1.00 vs $\le 0.40$) | Exploratory (`dev2`, $n=2$) |
| **Minicolumn R2-05** | Compressed gate eligibility traces (`sketch r=1`, `meanx`) | 0.988 acc at 7× smaller state (2 tiles) despite gate cosine 0.13–0.16 | Exploratory (`dev2`, $n=2$; ceiling caveat `B-10`) |
| **Minicolumn R2-06** | 8-column distributed ring under oracle routing | Oracle delta matched centralized (0.836 vs 0.835) at 9,000 steps (not 3,000); learned routing unconverged | Exploratory (`dev2`, $n=2$) |
| **Minicolumn R2-07** | Physical `e150` L1 pilot (`W=32` block-parallel) | Flat 1.0–1.7 ms/tick dispatch floor ($d=64..256$); usable interleaved L1 = ~522 KB/bank (~55% of nominal) | Descriptive hardware measurement (`hw2`, single card) |
| **Minicolumn R2-08** | Soft selective writes (`skip_soft`) vs straight-through (`skip_st`) | `skip_soft` fixed delay collapse (0.998 at $d=32, \text{delay }16$; 0.979 at delay 48); `skip_st` failed (0.331); **`skip_soft` collapsed at $d=48$ OOD delay 32/48 (~0.17–0.21)** | Exploratory (`dev2`, $n=2$; `skip_soft` win is post-hoc, `confirm2` untouched) |

### 2.2 Reusable Primitives Adopted (With Modifications)

1. **Diagonal Multi-Timescale Leaky Retention (from `D-H04` & `R2-01 C6`):** Physical-time parameterized exponential decay $\alpha_i(\Delta t) = \exp(-\Delta t/\tau_i)$ avoids unnecessary dense recurrent matrices while preserving multi-horizon state.
2. **Soft Selective Memory Write `M_{t+1} = (1-g_t)M_t + g_t \widehat{M}_t` (from `R2-08`):** Adopted as a gated persistence operator, **with an explicit guard against the R2-08 $d=48$ empty-slot filler-blend bug**: unused slots maintain an explicit occupancy mask $m_j \in [0,1]$ (or key-norm threshold) and write gate $g_t$ is penalized/thresholded strictly on filler magnitude during read normalization so unused slots cannot dilute read attention mass.
3. **Structured Vector Learning Signals (from `D-H01`, `v0.2.0`):** Replaces scalar 3-factor reward with mechanism- and objective-indexed credit signals $\mathbf{C}_t$ to avoid the $O(1/E_{\text{el}})$ scalar SNR collapse.
4. **Compressed Eligibility Sketches (from `R2-05`):** Evaluated explicitly in CC-10, always separating behavioral attribution accuracy from parameter-gradient cosine similarity (to avoid R2-05's ceiling caveat).

### 2.3 Prior Assumptions Explicitly Rejected

- **No hardcoded input-channel slicing or amplitude thresholds (`v0.1.0 ADV-01`).** All representation tests include rotated/mixed observation controls.
- **No disjoint context masks (`v0.1.0 ADV-02`) or unmatched optimizer/information budgets (`ADV-04`).**
- **No hard-threshold / straight-through skip-write gates (`R2-02 B-02`, `R2-08 H2-13`).**
- **No assumption that matrix superposition can emulate softmax slot attention (`R2-02 P7`).**
- **No assumption that dual-card `e150+e75` beats single-card or CPU at small state sizes**, nor that multi-process `ttnn` works on `v0.55.0` (verified broken on `e75` in `stress_tests/Exp 14`; single-process `ttnn.CreateDevices([0,1])` is mandatory).

---

## 3. Architectural Decomposition (Operators & Information Boundaries)

CLAR decomposes computation into six explicitly typed operators with enforced parent sets and strict causal/online boundaries:

```text
  [Environment / Observation x_t, action a_t, physical dt]
                         │
        ┌────────────────┼─────────────────────────────┐
        ▼                ▼                             │ (online boundary:
  F: Reservoir     E: Eligibility                      │  NO future R, NO
  h_{t+1}=F(h_t,x_t)  e_{t+1}=E(e_t,h_t,a_t,dt)        │  hidden U, NO
        │                │                             │  privileged labels)
        ▼                │                             │
  P: Selective Memory    │                             │
  M_{t+1}=P(M_t,h_t,g_t) │                             │
        │                │                             │
        ├────────────────┴──────────────┐              │
        ▼ (Callosum: typed contract)    ▼              │
  V: Vector Outcome Predictor     C: Structured Credit │ (retrospective phase
  R_hat_t = V(h_t, M_t, do(a))    C_t = C(e_t, M_t,    │  receives verified
        │                            I_t, R_t, H_post) │  outcomes R_t &
        └──────────────┬────────────────┘              │  intervention flag I_t)
                       ▼                               │
  pi: Executive Policy (declared scalarization/Pareto boundary)
  a_{t+1} = pi(h_t, C_hat_online, o_t, preference_spec)
```

### Operator Separation Rules

1. **Online Decision Boundary:** At decision time $t$, policy $\pi$ receives only current state $h_t$, persistent memory readout $M_t$, online counterfactual outcome predictions $\hat{\mathbf{R}}_t(a)$ (with epistemic uncertainty $\hat{\boldsymbol{\Sigma}}_t(a)$), online observation $o_t$, and an explicit decision preference/constraint spec. It **never** receives future outcomes $\mathbf{R}_{>t}$, unobserved confounders $U$, ground-truth DAGs $\mathcal{G}^*$, or retrospective attribution tensors from the current episode.
2. **Retrospective Attribution Boundary:** After verified outcome $\mathbf{R}_T$ arrives, operator $C$ computes structured credit $\mathcal{C}$ combining stored eligibility $e_t$, selective memory $M_t$, intervention indicator $\mathcal{I}_t \in \{\text{obs}, \text{do}(A_t=a)\}$, and verified vector outcome $\mathbf{R}_T$, updating posterior structural hypotheses $P(\mathcal{G}, \theta \mid \mathcal{D})$ and emitting mechanism-specific learning signals across Callosum.
3. **Analytically Tractable Core First:** Where closed-form, conjugate, linear, sparse, or separable operators suffice (e.g., exact discrete structural posteriors for small mechanism counts, conjugate Bayesian linear/Beta-Binomial interventional estimators, exact physical-time exponential decay, bilinear interaction decomposition), CLAR uses them directly rather than burying them in an opaque MLP. Neural parameterization is restricted to unresolved representational maps ($F$, geometry transform $T$, soft write gate $g_t$, nonlinear encoders).

---

## 4. Hardware Hypothesis (To Be Tested, Not Assumed)

| Subsystem | Proposed Hardware Role | Key Empirical Constraint (Verified on This Host) |
|---|---|---|
| **Grayskull e150 (Dev 0)** | Persistent reservoir ($F$), multiscale eligibility ($E$), selective memory ($P$) | 108 worker cores (12×9), 1202 MHz, 170 W TDP, PCIe Gen4×16 (2.78 GB/s ROW_MAJOR H2D), ~522 KB/bank usable interleaved L1 |
| **Grayskull e75 (Dev 1)** | Counterfactual rollout valuation ($V$), structured credit ($C$), posterior update | 88 worker cores (11×8), 1000 MHz (56 W TDP throttles ~625 MHz), PCIe Gen3×4 (0.98 GB/s H2D), runs hotter (57–69 °C) |
| **Host CPU / PCIe (Callosum)** | Typed schema validation, exact physical timestamps, deterministic verification, env & Hermes harness | Ryzen 7 7700 (8C/16T), 64 GB RAM; Python `ttnn` dispatch floor ~1.0 ms/step makes CPU faster below $D \approx 512$ |

CC-11 explicitly tests **CPU vs. single-card e150 vs. single-card e75 vs. dual-card e150+e75 (single-process `CreateDevices([0,1])`)** across state sizes $D \in \{64, 128, 256, 512, 1024, 2048\}$ to identify the exact crossover where accelerator offload or physical splitting becomes beneficial—or to falsify the dual-card split if PCIe + dispatch overhead dominates.
