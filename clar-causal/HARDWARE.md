# CLAR-Causal Hardware Investigation & Physical Grayskull Benchmarks (CC-11)

**Document Status:** Stage G — Measured Live Silicon Evidence (Not Speculative)  
**Hardware Platform:** AMD Ryzen 7 7700 (8C/16T, 64 GB RAM) + Dual Tenstorrent Grayskull (`e150` + `e75`), `tt-metal / ttnn v0.55.0`, `TT-KMD 1.33`, `TT-Firmware 80.17.0.0`, `MathFidelity.HiFi2`.  
**Privacy Rule:** Hardware board serial numbers are redacted.

---

## 1. Verified Physical Hardware Inventory & Constraints

| Property | Device 0 (`e150`) | Device 1 (`e75`) |
|---|---|---|
| **PCI Bus / Device ID** | `0000:01:00.0` (`1e52:faca` / `0003`) | `0000:10:00.0` (`1e52:faca` / `0007`) |
| **PCIe Negotiated Link** | **Gen4 ×16** (`2.78 GB/s` ROW_MAJOR H2D) | **Gen3 ×4** chipset-limited (`0.98 GB/s` H2D) |
| **Usable Worker Grid (`ttnn`)** | `12×9` (**108** worker cores) | `11×8` (**88** worker cores) |
| **AICLK (Idle / Active)** | `250 MHz` / `1202 MHz` | `250 MHz` / `1000 MHz` (56 W TDP throttles ~625 MHz sustained) |
| **Interleaved L1 Usable (`R2-07`)** | ~522 KB/bank (~55% of nominal 948 KB; 66.8 MB aggregate for $\ge 128$-tile buffers) | Same architectural bank limit |
| **Live Verification (`verify_hardware.py`)** | `128×128` BF16 matmul PCC = `0.999889` (`PASSED`) | `128×128` BF16 matmul PCC = `0.999891` (`PASSED`) |

### Verified Runtime Engineering Constraints (From Prior Stress Tests & Live CC-11)
1. **Single-Process Dual-Device Mandatory:** Two separate OS processes sharing `e150` and `e75` hang on `e75` (`3/3` timeouts in `stress_tests/Exp 14`). All dual-card runs use single-process `ttnn.CreateDevices([0, 1])`.
2. **Program Cache Mandatory (`enable_program_cache()`):** Without `enable_program_cache()`, `e150` incurred a **32.4–40.8 ms** flat dispatch wall for `T=16` episodes (`30×` slower than cached!). Enabling `enable_program_cache()` dropped `D=256` episode latency from `35.81 ms` to **`1.03 ms`**.
3. **Math Fidelity:** `fp32_dest_acc_en` is silently ignored on Grayskull; `MathFidelity.HiFi2` yields the highest BF16 matmul accuracy.

---

## 2. Live Silicon Proof: BF16 Slow-Decay Rounding-to-Unity Hazard (`G1`)

Executed directly on physical Grayskull `e150` (`n_steps = 500`, physical step $\Delta t = 0.01\text{ s}$, slow timescale $\tau = 10.0\text{ s}$, so $\Delta t/\tau = 10^{-3} < 2^{-9} \approx 1.95\times 10^{-3}$):

| Execution Mode | Hardware Ops | Final Value | Exact FP64 Reference | Absolute Error | Verdict |
|---|---:|---:|---:|---:|---|
| **Exact FP64 (CPU Reference)** | 500 | `0.606531` | `0.606531` | `0.000000` | Ground truth |
| **Naive Per-Step BF16 (`e150` live)** | 500 | **`1.000000`** | `0.606531` | **`0.393469`** | **100% STALLED** (`exp(-1e-3)` rounds to `1.0` in 7-bit BF16 mantissa!) |
| **Callosum Lazy Exact-Time Guard (`e150` live)** | **25** (20× fewer!) | **`0.636719`** | `0.606531` | **`0.030188`** | **13× lower error**, eliminates stall completely |

**Hardware Lesson:** Naive physical-time slow eligibility decay ($\tau > 512\,\Delta t$) is **silently broken** in native BF16 on Grayskull! Accumulating exact physical $\Delta t$ in FP64 on the Callosum and firing lazy batched updates when $\Delta t/\tau \ge 0.02$ simultaneously eliminates rounding-to-unity stall and cuts device op dispatch by `20×`.

---

## 3. Validated CLAR Core Scaling Matrix: CPU vs. Single-Card vs. Dual-Card (`G2`)

Workload: Batched CLAR core (`T = 16` steps) executing device-resident multiscale diagonal leaky reservoir ($F$) + soft selective memory write ($P$: $M_{t+1}=(1-g_t)M_t+g_t h_{t+1}$) + vectorized 5-objective counterfactual valuation ($V$, tile-padded to `K=32`). Program cache enabled on both cards; numerical fidelity verified against CPU FP32 reference (`results/stage_g_grayskull_cc11.json`).

| Scale $(D, B)$ | CPU FP32 (ms) | Single `e150` (ms) | `e150` vs CPU | Single `e75` (ms) | Single `e150` + 4 CF (ms) | Dual `e150→e75` Sync (ms) | Dual PCIe Callosum (ms) | Dual / Single `e150` Ratio | Callosum Bytes/Ep | `e150` PCC vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D=64, B=64` | **0.56** | 1.06 | `0.53×` | 1.71 | 1.19 | 1.35 | 0.19 | `1.13×` (slower) | 8 KB | `0.996895` |
| `D=128, B=64` | **0.67** | 1.06 | `0.63×` | 1.79 | 1.08 | 1.27 | 0.17 | `1.18×` (slower) | 16 KB | `0.996602` |
| `D=256, B=64` | **0.97** | 1.03 | `0.94×` | 1.84 | 1.11 | 1.36 | 0.21 | `1.23×` (slower) | 32 KB | `0.997148` |
| `D=512, B=64` | 1.98 | **1.20** | **`1.65×`** | 1.79 | 1.12 | 1.51 | 0.25 | `1.35×` (slower) | 64 KB | `0.996886` |
| `D=1024, B=64` | 3.87 | **1.49** | **`2.59×`** | 2.06 | 1.60 | 2.25 | 0.37 | `1.41×` (slower) | 128 KB | `0.996976` |
| `D=2048, B=64` | 13.05 | **3.82** | **`3.42×`** | 4.74 | 4.08 | 5.21 | 0.69 | `1.28×` (slower) | 256 KB | `0.996180` |
| `D=4096, B=64` | 87.84 | **11.04** | **`7.96×`** | 13.50 | 11.49 | 13.54 | 1.23 | `1.18×` (slower) | 512 KB | `0.995694` |
| `D=2048, B=256` | 51.50 | **10.48** | **`4.91×`** | 13.37 | 10.71 | 14.14 | 2.18 | `1.32×` (slower) | 1024 KB | `0.996821` |

*(Uncached baseline preserved in `results/stage_g_grayskull_cc11_uncached.json`: `e150` ran 32.40–40.77 ms flat across `D=64..2048`.)*

---

## 4. Pipelined Overlapped Dual-Card Throughput (`N_cf = 16` Heavy Counterfactual Sweep)

Testing whether overlapping Episode $k+1$ reservoir rollout on `e150` with Episode $k$'s heavy 16-query counterfactual rollout sweep on `e75` overcomes the PCIe Callosum transfer tax (`results/stage_g_grayskull_pipelined.json`):

| Scale $(D, B, N_{\mathrm{cf}})$ | Single `e150` (ms/ep) | Pipelined Dual `e150+e75` (ms/ep) | Dual Pipelined Speedup |
|---|---:|---:|---:|
| `D=1024, B=64, N_cf=16` | **1.91** | 1.98 | `0.97×` (single card wins) |
| `D=2048, B=64, N_cf=16` | 5.55 | **4.83** | **`1.15×`** (modest dual win) |
| `D=2048, B=256, N_cf=16` | 9.66 | **9.03** | **`1.07×`** (Gen3×4 PCIe caps gain) |

---

## 5. Telemetry & Power Snapshot (Redacted Serials)

| Device | State | ASIC Temp (°C) | Power (W) | Voltage (V) | Current (A) | AICLK (MHz) |
|---|---|---:|---:|---:|---:|---:|
| `e150` (Dev 0) | Before benchmark | `30.1` | `16.0` | `0.74` | `20.0` | `250` |
| `e150` (Dev 0) | After benchmark | `33.9` | `51.0` | `0.86` | `59.0` | `1202` |
| `e75` (Dev 1) | Before benchmark | `39.1` | `17.0` | `0.74` | `21.0` | `250` |
| `e75` (Dev 1) | After benchmark | `42.2` | `34.0` | `0.76` | `43.0` | `1000` |

Both cards remained well below the `72 °C` soft thermal limit throughout execution with zero throttling or errors.

---

## 6. Skeptical Hardware Verdict (Falsifying the Naive Dual-Card Hypothesis)

1. **Small Models ($D \le 256$): CPU Wins.** Python `ttnn` dispatch overhead imposes a ~1.0 ms/episode floor; an 8-core Ryzen 7 7700 CPU is `1.06×–1.89×` faster than `e150` at `D=64..256` with zero accelerator idle power (`~51 W` post-open on `e150`).
2. **Medium-to-Large Batched Models ($D \ge 512$): Single-Card `e150` Wins Decisively.** Crossover occurs at $D \approx 270$ (`B=64`); `e150` reaches **`7.96×` speedup** over CPU at `D=4096` (`PCC = 0.9957–0.9971`).
3. **Physical Dual-Card `e150 + e75` Partition Is NOT Optimal for CLAR's Target Regime:**
   - For **synchronous single-episode execution**, physical splitting across `e150 + e75` is strictly **slower (`1.13×–1.41×`)** than logical modularity on a single `e150` across every tested scale (`D=64..4096`) while consuming `+34 W` extra board power.
   - For **asynchronous pipelined batch throughput** with heavy counterfactual sweeps ($N_{\mathrm{cf}} = 16$), dual-card crosses over only at $D \ge 2048$ with a modest **`1.07×–1.15×`** gain—heavily capped by `e75`'s motherboard chipset Gen3×4 PCIe slot (`0.98 GB/s`) and 56 W TDP.
   - **Recommended Architecture on This Host:** Run **logical modularity** (`S1` + `S2`) persistently on a **single Grayskull `e150`** (for $D \ge 512$) with the Callosum contract enforced on host CPU, reserving `e75` only for asynchronous offline batch structural-posterior sweeps or ensemble replay where latency is decoupled from the online agent loop.
