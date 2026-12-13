# CLAR-Causal Round 4 — Live Tenstorrent Grayskull Hardware Characterization (`HARDWARE-R4.md`)

**Hardware Platform:** Dual physical Tenstorrent Grayskull PCIe cards — **e150 (`dev0`, 1202 MHz AICLK)** and **e75 (`dev1`, 1000 MHz AICLK)** running `tt-metal v0.55.0`, `KMD 1.33.0`, `MathFidelity.HiFi4`, single-process `ttnn.CreateDevices([0, 1])` with program cache enabled and main-thread non-blocking dual-queue enqueue (zero Python threading on TTNN).
**Privacy Notice:** All board serial numbers, hostnames, and local filesystem paths are strictly excluded from telemetry capture (`_read_tt_smi_sanitized`).

---

## 1. Live `tt-smi` Telemetry & Honest Energy Caveat (`[LIM-01]`)

| Device | Board Type | Idle Telemetry (`before`) | Loaded Telemetry (`after`) |
|---|---|---|---|
| `dev0` | `e150` | `16.0 W`, `30.9 °C`, `250 MHz` | `52.0 W` loaded AICLK `1202 MHz` |
| `dev1` | `e75` | `17.0 W`, `39.5 °C`, `250 MHz` | `34.0 W` loaded AICLK `1000 MHz` |

> **Energy Accounting Caveat (`[LIM-01]`):** `precision_aware_grayskull.py` recorded `est_board_energy_mj` using pre-run `telemetry_before` power (`16W`/`17W`), yielding `314.3 mJ` (single e150) and `1205.4 mJ` (dual card) on the 4-layer chain. Using loaded post-run board power (`52W` / `52W+34W=86W`) gives **`~1,021 mJ` (single e150)** and **`~3,141 mJ` (dual card)** — `~2.6×–3.2×` higher than idle-power estimates. Neither represents isolated kernel rail joules.

---

## 2. Regime-Dependent Hardware Allocation Map (Rounds 1–4 Synthesis)

| Workload Class | Recommended Target | Measured Live Result (R4-08) | Rationale |
|---|---|---|---|
| Small decision readouts (`[128, D] @ [D, 32]`) | **Host CPU FP64 / FP32** | Grayskull E2E `0.30×–0.32×` CPU FP64 | PCIe dispatch + `to_torch` D2H dominates |
| Single large scoring matmul (`[512, 3072] @ [3072, 1024]`) with host rerank | **Host CPU FP64** (or keep downstream on-device!) | BF16-only `5.61×`, E2E w/ D2H + rerank `0.41×` | 2 MB D2H readback + host rerank erases matmul gain |
| Multi-layer device-resident pipeline (`4x [512, 3072]`) + compact readout | **Grayskull e150** (or **Dual e150+e75** for 2-stream batching) | `4.31×` (e150) / `4.63×` (dual) E2E vs CPU FP64; `30.6×` BF16-only | Compute amortizes PCIe; dual card adds `+7.6%` over 2× e150 |
| Exact causal credit, OLS/SVD, small-`D` (`D <= 64`) solvers, slow decay | **Host CPU FP64** | Exact `< 1e-12` error; sub-millisecond | Zero BF16 rounding or `exp(-dt/tau) -> 1.0` stall |

---

## 3. Practical Conclusion on the Proposed e150 + e75 Partition

The original Round 1 hardware partition hypothesis (*"e150 reservoir + e75 counterfactual credit"*) is **NOT universally optimal**:
- For Round 4's minimal analytical-neural hybrid (`D <= 64`, `5 KB` inference state), **CPU FP64 is faster, cheaper, and exact**.
- **Grayskull e150** earns its latency/power cost ONLY when executing **chained, device-resident, wide-dimension (`D >= 2048`, `B >= 256`) matrix pipelines** where intermediate states stay in Tensix SRAM/DRAM without per-step host readbacks.
- **Dual-card e150 + e75** yields a modest `1.08×` end-to-end gain over 2× sequential e150 on 2-stream chained workloads (and `1.43×–1.52×` on Round 3's pure device-resident heavy async workloads) when protected by `AsyncSnapshotGuard` (`MUT-R4-17`).
