# CLAR-Causal Round 5 — Resident Tenstorrent Grayskull Hardware Analysis (`R5-08`)

> **Classification:** Confirmed Physical Hardware Measurement (Live Grayskull `e150` `dev0` + `e75` `dev1`, `tt-metal v0.55.0`, artifact: [r5_08_resident_grayskull.json](results/r5_08_resident_grayskull.json)).

---

## 1. Engineering Questions Investigated

Round 4 revealed three major hardware gaps: (1) a `99.6%` rerank rate on 4-layer unnormalized BF16 pipelines, (2) benchmarking primarily against CPU FP64 rather than optimized CPU FP32 BLAS, and (3) reporting idle rather than measured loaded board power. Round 5 (`hardware/resident_grayskull_r5.py`) directly resolves all three on physical `e150` + `e75`:
1. Device-resident 4-layer `HiFi4` exact matmul + `ttnn.rms_norm` variance stabilization (`B=128`, `L=4`, `K_out=16`, `D in {512, 1024, 2048, 3072}`).
2. Direct comparison against **optimized CPU FP32 (`torch.float32` BLAS)**, **exact CPU FP64 (`torch.float64`)**, and **non-resident per-layer PCIe readback** (apples-to-apples with matching `HiFi4` + `rms_norm`).
3. Concurrent live `tt-smi -s` polling during sustained compute (`power_measured_under_load = True`) — zero hardcoded wattage.
4. Full-pipeline FP64 argmax verification (`H_ref @ W_out`) comparing raw BF16, fast heuristic rerank (`tau_margin = 0.14`), and **strict `0.0%`-disagreement** rerank (`tau_strict = 2 * max_abs_err + 0.02`).

---

## 2. Live Physical Measurements (`e150` Resident vs CPU FP32/FP64)

| Dim $D$ | CPU FP32 (ms) | CPU FP64 (ms) | Non-Res Readback (ms) | **e150 Raw E2E (ms)** | **Speedup vs FP32 (Raw)** | Speedup vs Readback | **Loaded Power (W)** | Raw Energy (mJ/op) | Raw BF16 Flip % | Strict 0% Rerank % | **Strict 0% E2E (ms)** | **Speedup vs FP32 (Strict 0%)** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **512** | 0.459 | 0.850 | 2.946 | 1.630 | **0.28×** | 1.81× | 44.0 W | 71.7 | 10.9% | 75.0% | 2.665 | **0.17×** |
| **1024** | 1.540 | 4.557 | 3.743 | 1.786 | **0.86×** | 2.10× | 45.0 W | 80.4 | 7.8% | 76.6% | 12.164 | **0.13×** |
| **2048** | 7.211 | 14.142 | 7.224 | **2.724** | **2.65×** | 2.65× | 50.0 W | 136.2 | 12.5% | 80.5% | 23.090 | **0.31×** |
| **3072** | 15.838 | 30.155 | 9.407 | **3.299** | **4.80×** | 2.85× | 59.0 W | 194.6 | 10.9% | 88.3% | 45.088 | **0.35×** |

- **Idle baseline wattage (`tt-smi -s`):** `e150 = 16.0 W`, `e75 = 17.0 W`.
- **Cold-start compilation penalty:** `268–285 ms` on first execution vs `1.63–3.30 ms` warm (`>85×` cold penalty, requiring persistent resident loops to amortize).
- **Dual-card overlap (`e150` + `e75` at `D=2048`, `12` iters via `CreateDevices([0, 1])`):**
  - Sequential compute: `27.51 ms` (`e150: 13.83 ms`, `e75: 13.68 ms`).
  - Interleaved single-process dispatch: `26.71 ms` (**`1.03×`** speedup; host Python dispatch serializes kernel enqueues).
  - Measured loaded `e75` power: **`35.0 W`** (`[35, 35, 34] W`).
  - `AsyncSnapshotGuard`: fresh packet applied (`True`), stale packet rejected (`True`, `MUT-R5-21`).

---

## 3. Honest Architectural Conclusion for `H-R5-08`

**`H-R5-08` Verdict: `PARTIALLY_SUPPORTED` (Raw Resident Speedup Confirmed; Strict Full-Pipeline 0%-Disagreement E2E Contradicted).**

1. **Where Grayskull `e150` genuinely wins:** For **deep device-resident workloads at $D \ge 2048$** that tolerate `~8–12%` BF16 argmax drift (or use shallow/non-argmax continuous readouts), `e150` achieves **`2.65×`–`4.80×` real E2E speedup over optimized CPU FP32** (`5.19×`–`9.14×` over CPU FP64) and **`2.10×`–`2.85×` speedup over per-layer PCIe readback**, keeping PCIe H2D+D2H overhead down to `1.12 ms` (`34%` of E2E at `D=3072`).
2. **Where Grayskull loses:**
   - Small dimensions ($D \le 1024$): CPU FP32 BLAS wins (`0.28×`–`0.86×`).
   - **Strict `0.0%` full-pipeline FP64 decision equivalence across 4 chained BF16 layers:** Even with `HiFi4` exact config + `rms_norm`, accumulated 4-layer BF16 logit error reaches `0.48–0.72` vs median top-2 margin `0.55–0.65`. Guaranteeing zero argmax flips requires `tau_strict = 1.09–1.47`, forcing `75%–88%` of rows onto host CPU FP64 reranking (`41.8 ms` at `D=3072`), reducing net speedup to **`0.35×` vs CPU FP32**!
   - **Single-process dual-card dispatch:** Yields only `1.03×` overlap; genuine `e75` offloading requires coarse-grained multi-process asynchronous streams (as shown in Round 3/4 heavy workloads) rather than fine-grained interleaved single-process matmuls.
3. **Implication for `CLAR-Minimal`:** `CLAR-Minimal`'s default operational layers (`d <= 64` RLS, sparse screening, exact ledger) belong on **CPU FP64** (`~0.01 ms`, zero BF16 drift!). Offload to Grayskull `e150` ONLY when persistent dense representation workloads exceed $D \ge 2048$ and do not require strict 4-layer FP64 argmax parity.
