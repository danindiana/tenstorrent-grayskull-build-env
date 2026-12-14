# CLAR-R6-06A: Generalized Higher-Order Cooperation Beyond FastICA

**Source artifact:** [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`R6-06_generalized_cooperation`, `split=confirm`, $20$ untouched confirmation seeds per mechanism, **`uses_fastica = false`**).

---

## 1. Motivation & Experimental Design

Round 5 demonstrated that $M_2 \rightarrow M_3$ communication switched from harmful (`-0.5058`) to beneficial (`+1.0430`) when conditioned on $M_0$, yielding a nonadditive cooperative interaction of `+1.5488` (`95% CI [1.278, 1.834]`). However, that Round 5 result depended on a single FastICA-based demixing mechanism.

Round 6 tests Hypothesis **H-R6-07** by constructing **two completely independent, non-FastICA computational cooperation mechanisms** in [`cooperation/generalized_cooperation_r6.py`](cooperation/generalized_cooperation_r6.py), using strict factorial pathway interventions to measure:
$$T_{i \rightarrow j \mid S} = \mathbb{E}[U \mid \text{pathway } i \to j \text{ active}, S] - \mathbb{E}[U \mid \text{pathway } i \to j \text{ severed}, S]$$
and the nonadditive synergy:
$$I_{\mathrm{synergy}} = T_{i \rightarrow j \mid S = \{E\}} - T_{i \rightarrow j \mid S = \varnothing}$$
together with a shuffled-enabler control to verify that gains reflect **semantic/representation alignment** rather than extra parameter capacity or noise injection.

---

## 2. Untouched Confirmation Results ($20$ Seeds, Zero FastICA)

| Mechanism | Pathway & Enabling Capability $E$ | $T_{i \to j \mid \varnothing}$ (No Enabler) | $T_{i \to j \mid \{E\}}$ (With Enabler) | Nonadditive Synergy $I_{\mathrm{synergy}}$ | Sign Flip? | Shuffled-Enabler Control |
|---|---|---:|---:|---:|:---:|---:|
| **Mechanism A:** Historical Retrieval + Regime Alignment | Historical ledger retrieval $\to$ action selector, enabled by regime/compatibility gate $E$ | **`-0.3178`** `[-0.3350, -0.3003]` | **`+0.0544`** `[+0.0294, +0.0769]` | **`+0.3722`** **`[+0.3491, +0.3950]`** | **YES** (`-` $\to$ `+`) | **`+0.2790`** `[+0.2517, +0.3078]` |
| **Mechanism B:** Preconditioned Nonlinear Residual | Nonlinear residual predictor $\to$ target estimator, enabled by analytical preconditioner $E$ | **`-0.1796`** `[-0.2199, -0.1415]` | **`+1.2398`** `[+1.1935, +1.2894]` | **`+1.4194`** **`[+1.3646, +1.4810]`** | **YES** (`-` $\to$ `+`) | N/A (exact analytical preconditioner) |

---

## 3. Distinguishing True Conditional Cooperation from Confounders

1. **Both Non-FastICA Mechanisms Exhibit True Sign-Flipping Cooperation (`both_non_fastica_mechanisms_confirmed = true`):**
   - In **Mechanism A**, raw historical retrieval without regime alignment is actively harmful (`-0.3178`, mirroring the real LLM result in `R6-04` where ungated historical retrieval harms performance by `-2` to `-8 pp`). Adding the regime-alignment enabler flips the exact same retrieval pathway to net-beneficial (`+0.0544`), with strictly positive synergy **`+0.3722`** (`95% CI [+0.3491, +0.3950]`). Crucially, the gated pathway beats a capacity-matched shuffled enabler by **`+0.2790`** (`95% CI [+0.2517, +0.3078]`), proving the effect is true conditional alignment, not mere regularization.
   - In **Mechanism B**, injecting a nonlinear residual predictor directly onto an unaligned raw signal hurts performance (`-0.1796`), whereas pairing it with an analytical linear preconditioner flips its marginal contribution to **`+1.2398`** (`I_synergy = +1.4194`, `95% CI [+1.3646, +1.4810]`).
2. **Conceptual Unification with Live LLM Communication (`R6-01`–`R6-04`):**
   - Higher-order conditional cooperation is **not** a quirk of FastICA. It is a general property of heterogeneous computational interfaces: **a message pathway whose unconditional marginal effect is negative ($T_{i \to j \mid \varnothing} < 0$) becomes strictly positive ($T_{i \to j \mid \{E\}} > 0$) once an enabling precondition (regime compatibility, analytical preconditioning, or external failure verification) filters out misaligned transmissions.**
   - **Scope boundary:** Both `R6-06A` mechanisms are controlled synthetic-numerical benchmarks (`20` confirmation seeds); their live-LLM operational analog is the synergy between historical/procedural advice and external failure verification observed in `R6-02`/`R6-03B`.
