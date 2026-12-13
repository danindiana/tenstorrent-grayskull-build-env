# CLAR-Causal Round 2 — Tenstorrent Hardware Architecture & Async Dual-Card Characterization (`CLAR-R2-10`)

> **Hardware Environment:** Dual physical Tenstorrent Grayskull cards (`e150` + `e75`), `tt-metal v0.55.0` (unmodified Grayskull-compatible SDK), single-process `ttnn.CreateDevices([0, 1])`, **`MathFidelity.HiFi4`** (upgraded from `HiFi2` following `AUDIT-R2` `CRIT-10`), program cache explicitly disclosed (cold-start vs. warmed). All board serial numbers, local usernames, and hostnames are redacted.
> **Raw Measurement Artifact:** [r2_10_async_grayskull.json](results/r2_10_async_grayskull.json) | **Benchmark Script:** [async_grayskull.py](hardware/async_grayskull.py)

---

## 1. Verified Physical PCIe Topology & Telemetry

Read directly from `/sys/bus/pci/devices/` and `tt-smi -s` (redacted):

| Device ID | Board | PCI BDF | Subsystem ID | Negotiated Link | Max Silicon Link | AICLK | Temp (Load) | Power (Load) |
|---|---|---|---|---|---|---|---|---|
| `0` | Grayskull `e150` | `0000:01:00.0` | `0x0003` | **16.0 GT/s × 16** (PCIe Gen4 ×16) | 16.0 GT/s × 16 | 1202 MHz | ~32 °C | 49–51 W |
| `1` | Grayskull `e75` | `0000:10:00.0` | `0x0007` | **8.0 GT/s × 4** (PCIe Gen3 ×4) | 16.0 GT/s × 16 | 1000 MHz | ~40 °C | 31–33 W |

**Physical Link Finding:** Although the `e75` silicon supports Gen4 ×16, its motherboard slot negotiates **PCIe Gen3 ×4** (~8× narrower than `e150`'s Gen4 ×16). Dual-card execution **must** use single-process `ttnn.CreateDevices([0, 1])` (two OS processes hang `e75` in 3/3 trials). Cold-start (program cache OFF) latency on `e150` at `D=1024` is **`799.03 ms`** vs. **`1.04 ms`** warmed (**768× dispatch/compile wall**).

---

## 2. Audit-Remediated Bidirectional Partition (`CR2-11` `AsyncCallosumQueue`)

- **`e150` (Online Learning Substrate):** Persistent reservoir dynamics (`B=64, T=16, D in {1024, 2048}`) and bounded-latency online state.
- **`e75` (Asynchronous Counterfactual Worker):** Receives versioned BF16 state snapshots (`snap_bytes = 256 KB` at `D=2048`) every 4 episodes via CPU/PCIe Callosum, evaluates **`N_cf` parallel multi-hypothesis counterfactual rollouts** (not a chaotic deep chain), and **returns** the counterfactual valuation proposal (`prop_bytes = 4 KB`) back to `e150` (`e75 -> host -> e150`). Total bidirectional PCIe volume = **`2080 KB`** across 4 bursts at `D=2048` (`1056 KB` at `D=1024`).
- **`AsyncCallosumQueue` (`CR2-11`):** Enforces bounded ring depth `max_depth = 4` and hard staleness drop ceiling `K_max = 4` episodes.

---

## 3. Complete 8-Mode Live Grayskull Benchmark (`MathFidelity.HiFi4`, Bidirectional PCIe)

### 3.1 Light Counterfactual Workload (`D=1024, N_cf=12` & `D=2048, N_cf=12`)

| Mode | CF Work | `D=1024, N_cf=12` Total (ms) | `D=1024` p95 (ms) | `D=1024` mJ/upd | `D=2048, N_cf=12` Total (ms) | `D=2048` p95 (ms) | `D=2048` ep/s | `D=2048` mJ/upd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1_CPU_Only` (FP32) | 1.0× | 63.87 | 6.03 | 718.6* | 229.74 | 21.73 | 69.6 | 2584.5* |
| `M2_Single_e75` | 1.0× | 26.61 | 2.61 | **206.3** | 69.96 | 6.64 | 228.7 | **577.2** |
| `M3_Single_e150_OnlineOnly` | 0.0× | 16.69 | 1.05 | N/A (0 CF) | 47.03 | 2.95 | 340.2 | N/A (0 CF) |
| `M4_LogicalModular_e150` | 1.0× | **20.79** | **2.07** | 265.0 | 57.12 | 5.49 | 280.1 | 728.2 |
| `M5_SyncDual_e150_e75` | 1.0× | 24.52 | 3.00 | 502.7 | 64.82 | 7.48 | 246.8 | 1361.2 |
| `M6_BatchedDual_e150_e75` | 1.0× | 24.53 | 3.00 | 502.9 | 65.33 | 7.30 | 244.9 | 1371.9 |
| `M7_Async_e75_Replay` | 0.5× | 19.95 | 1.85 | 408.9 | 53.71 | 4.47 | 297.9 | 1127.9 |
| `M8_Async_e75_Counterfactual` | 1.0× | 21.20 | 2.25 | 434.6 | **54.57** | **4.77** | **293.2** | 1146.1 |

*\*CPU power uses a fixed 45 W TDP proxy (estimate); Grayskull card powers are measured live via `tt-smi -s`.*
- **Numerical Fidelity (`HiFi4` PCC vs CPU FP32):** `0.9912` (`D=1024, N_cf=12`), `0.9898` (`D=2048, N_cf=12`) — identical across `e150` and `e75`.
- **Light-CF Verdict (Retain Single-Card):** At `N_cf = 12`, `M8` delivers **`0.98×` (slower!) at `D=1024`** and only **`1.05×` at `D=2048`** while spending `1.57–1.64×` more energy per update. **For light CF workloads, single `e150` (speed) or single `e75` (energy) strictly wins.**

### 3.2 Heavy Multi-Hypothesis Counterfactual Workload (`D=2048, N_cf=48`, 100% Work-Matched!)

| Mode | CF Work | Total (ms) | Online p50 (ms) | Online p95 (ms) | Throughput (ep/s) | Bidir PCIe | Est. Power (W) | Energy (mJ/upd) | Speedup vs `M4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1_CPU_Only` (FP32) | 1.0× | 343.06 | 12.41 | 48.91 | 46.6 | 0 KB | 45.0* | 3859.4* | 0.26× |
| `M2_Single_e75` | 1.0× | 106.67 | 3.65 | 15.65 | 150.0 | 0 KB | 33.0 | **880.0** | 0.83× |
| `M3_Single_e150_OnlineOnly` | 0.0× | 47.26 | 2.95 | 2.98 | 338.5 | 0 KB | 51.0 | N/A (0 CF) | — |
| `M4_LogicalModular_e150` | 1.0× | 88.02 | 2.96 | 13.15 | 181.8 | 0 KB | 51.0 | 1122.3 | 1.00× (ref) |
| `M5_SyncDual_e150_e75` | 1.0× | 101.54 | 2.96 | 16.54 | 157.6 | 2080 KB | 84.0 | 2132.3 | 0.87× (**slower**) |
| `M6_BatchedDual_e150_e75` | 1.0× | 100.56 | 2.95 | 16.32 | 159.1 | 2080 KB | 84.0 | 2111.8 | 0.88× (**slower**) |
| `M7_Async_e75_Replay` | **0.5×** | 56.57 | 2.95 | 5.34 | 282.8 | 2080 KB | 84.0 | 1188.0 | *(half CF work)* |
| `M8_Async_e75_Counterfactual` | **1.0×** | **61.21** | **2.94** | **6.19** | **261.4** | **2080 KB** | 84.0 | 1285.3 | **1.44×** |

- **Numerical Fidelity (`HiFi4` PCC vs CPU FP32 at `D=2048, N_cf=48`):** **`0.9901`** (both `e150` and `e75`, **PASSING `PCC >= 0.99`**!).
- **Heavy-CF Verdict (`H-R2-08` Crossover Established):**
  - Synchronous (`M5`) and batched-blocking (`M6`) dual-card execution remain **12–15% SLOWER** than single-card `M4_LogicalModular_e150`.
  - **100% work-matched `M8_Async_e75_Counterfactual`** (including bidirectional `e150 -> e75` snapshots AND `e75 -> e150` proposals!) delivers **`1.44×` end-to-end throughput speedup** (`88.02 ms -> 61.21 ms`), cuts **p95 online tail latency by `52.9%`** (`13.15 ms -> 6.19 ms`), runs **`5.60×` faster than CPU-only**, and narrows energy overhead to `1.14×` (`1285.3` vs `1122.3 mJ/upd`).
  - **Honest Trade-Offs:** (1) Online p95 on `M8` (`6.19 ms`) still exceeds pure online-only `M3` (`2.98 ms`) because host-side PCIe marshaling happens inline every 4th episode; (2) **Single `e75` (`880.0 mJ/upd`)** remains the lowest-energy-per-update configuration overall.

---

## 4. `AsyncCallosumQueue` Periodic-Burst Staleness Curve (3 HW Seeds `[28001..28003]`)

| Staleness `K` (episodes) | Final Credit MAE (Mean) | Post-Shift Pred MAE (Mean) | Seed `28001` | Seed `28002` | Seed `28003` | Regime |
|---:|---:|---:|---:|---:|---:|---|
| `0` (sync ref) | 0.0093 | 0.2346 | 0.0098 | 0.0114 | 0.0068 | Baseline |
| `2` | 0.0093 | 0.2620 | 0.0098 | 0.0114 | 0.0068 | Benign |
| **`4` (`M8` operating point)** | **0.0160** | **0.2840** | **0.0118** | **0.0196** | **0.0164** | **Safe (`+0.0066` MAE)** |
| `8` | 0.0214 | 0.5114 | 0.0270 | 0.0091 | 0.0280 | Transient lag doubles |
| `16` | **1.1320** | **1.5709** | **0.9070** | **1.4387** | **1.0503** | **Divergent instability** |

**Engineering Law:** Bounded async counterfactual updates remain stable for `K <= 4` (`+0.007` final MAE) and collapse at `K = 16` (`1.132` MAE). `AsyncCallosumQueue` therefore enforces `K_max = 4` by dropping stale proposals.
