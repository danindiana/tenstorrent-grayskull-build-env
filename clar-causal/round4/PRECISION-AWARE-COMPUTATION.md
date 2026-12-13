# CLAR-R4-08: Precision-Aware Computation & Margin-Verified Reranking (`PRECISION-AWARE-COMPUTATION.md`)

**Hypothesis Tested:** `H-R4-08` — Margin-triggered CPU FP64 reranking eliminates BF16 argmax decision flips while retaining `>= 5×` end-to-end Grayskull speedup at `<= 35%` rerank fraction.
**Execution Substrate:** Live physical Tenstorrent Grayskull **e150 (`dev0`, 1202 MHz)** + **e75 (`dev1`, 1000 MHz)**, `tt-metal v0.55.0`, `MathFidelity.HiFi4`, program cache enabled, unified end-to-end timing (`matmul -> synchronize -> to_torch D2H -> vectorized margin-triggered CPU FP64 reranking` on the **exact same matrix**; matched `n_warmup=8, n_iters=32`).
**Verdict:** **Partially confirmed / Precision confirmed, Speedup crossover mapped honestly (`[LIM-01]`)**.

---

## 1. Empirical Error-Bound Contract (NOT a Worst-Case IEEE Proof)

Before evaluation on each workload, we calibrate an **empirical 99.5% quantile error bound** $\hat\epsilon_{0.995} = 1.15 \cdot Q_{0.995}(|\hat S_{\mathrm{BF16}} - S_{\mathrm{FP64}}|)$ on a disjoint calibration matrix. Every row whose top-2 BF16 margin satisfies $\hat s_{(1)} - \hat s_{(2)} \le 2\hat\epsilon_{0.995}$ triggers vectorized CPU FP64 exact dot-product reranking on its top-4 candidates.
- **Explicit Bound Qualification:** Because $\hat\epsilon_{0.995}$ is calibrated empirically on a finite batch, it provides a **probabilistic high-confidence decision preservation guarantee**, NOT a deterministic worst-case IEEE interval bound (`bound_type: "empirical_probabilistic_quantile_not_worst_case"`).

---

## 2. Live Physical Grayskull End-to-End Results (`r4_08_precision_grayskull.json`)

### A. Single-Matmul + Full D2H Readback + Margin FP64 Reranking (`6` Scales)

| Workload `[B x D x A]` | CPU FP64 (ms) | e150 BF16-Only E2E (ms / Flip%) | e150 Margin-FP64 E2E (ms / Flip% / Rerank%) | Single E2E Speedup vs CPU64 | Dual `e150+e75` 2-Batch E2E Speedup |
|---|---:|---:|---:|---:|---:|
| `small [128x2048x32]` | `0.111` | `0.268` / `0.0%` | `0.371` / **`0.0%`** / `15.6%` | `0.30x` *(slower)* | `0.31x` |
| `small [128x3072x32]` | `0.145` | `0.292` / `0.8%` | `0.453` / **`0.0%`** / `18.0%` | `0.32x` *(slower)* | `0.32x` |
| `medium [256x2048x256]` | `0.562` | `1.124` / `1.2%` | `2.008` / **`0.0%`** / `17.2%` | `0.28x` *(slower)* | `0.29x` |
| `medium [256x3072x256]` | `0.810` | `1.210` / `2.7%` | `2.532` / **`0.0%`** / `21.1%` | `0.32x` *(slower)* | `0.31x` |
| `large [512x2048x1024]` | `4.120` | `0.935` / `1.6%` | `11.77` / **`0.0%`** / `19.3%` | `0.35x` *(slower)* | `0.36x` |
| `large [512x3072x1024]` | `6.480` | `1.155` / `2.7%` | `15.80` / **`0.0%`** / `21.1%` | `0.41x` *(slower)* | `0.42x` |

### B. Compute-Heavy Chained 4-Layer Device-Resident Pipeline (`4x [512,3072]@[3072,3072] -> [512,32]`)

| Configuration | Latency (ms) | E2E Speedup vs CPU FP64 | Argmax Disagreement | Rerank Fraction |
|---|---:|---:|---:|---:|
| CPU FP64 (1 stream / 2 streams) | `84.57` / `169.15` | `1.00x` | `0.00%` (ref) | — |
| e150 BF16-Only E2E | `2.76` | **`30.61x`** | **`13.48%`** *(unacceptable!)* | `0.0%` |
| e150 + Full D2H + Margin FP64 Rerank | `19.64` | **`4.31x`** | `0.00%` *(vs local `h_host@W_out`)* | `99.6%` |
| Dual `e150+e75` 2-Stream + Margin FP64 | `36.53` | **`4.63x`** (`1.08x` vs 2× e150) | `0.00%` *(vs local `h_host@W_out`)* | `99.6%` |

---

## 3. Decisive Engineering Takeaways (`[LIM-01]`)

1. **Precision Preservation Works Cleanly on Single Readouts:** Margin-triggered FP64 reranking reduces BF16 argmax flips to **`0.00%`** across all 6 single-matmul scales while reranking only **`15.6%–21.1%`** of rows (`MUT-R4-16`).
2. **Do NOT Offload Single Isolated Matmuls to Grayskull:** Once full D2H `to_torch` readback and host FP64 reranking are honestly timed, single matmuls run at **`0.28×–0.42×`** of CPU FP64 (PCIe-readback-bound).
3. **Crossover Only Appears in Multi-Layer Device-Resident Compute — and Remains Below `5×`:** On the 4-layer device-resident chain, E2E speedup reaches **`4.31×` (e150) / `4.63×` (dual card)** — **below `H-R4-08`'s preregistered `>= 5.0×` target** — and 4-layer BF16 accumulation causes `rerank_fraction = 99.6%` (`> 35%`), while local-readout reranking does NOT undo upstream 4-layer hidden-state BF16 drift.
4. **Async Staleness Safety:** `AsyncSnapshotGuard` (`MUT-R4-17`) cleanly rejects stale worker commits (`fresh_epoch_committed: true`, `stale_epoch_rejected: true`).

![R4-08 Live Grayskull Precision and Crossover](diagrams/fig_r4_05_grayskull_precision_crossover.png)
