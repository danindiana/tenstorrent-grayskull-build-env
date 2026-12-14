# Exp 01: Simultaneous 196-Core Dual-Card Saturation, Chassis Thermal Cross-Coupling & Directional Host-Routed P2P

**Host:** `spinoza` (AMD Ryzen 7 7700 | Gigabyte X670 GAMING X AX V2 | 64 GB DDR5)  
**Topology:** `e150` (`0000:01:00.0`, CPU-direct PCIe 4.0 ×16, `108` cores) + `e75` (`0000:10:00.0`, Dual-Prom21 Chipset PCIe 3.0 ×4, `88` cores)  
**API:** Single-process `tt::tt_metal::detail::CreateDevices({0, 1})` driving **all 196 Tensix cores concurrently** with 10 Hz dual-card lock-free sysfs/hwmon telemetry.

---

## 1. Motivation & Experimental Architecture

Earlier single-card sweeps characterized `e150` and `e75` in isolation. Real multi-card deployments, however, run **both accelerators simultaneously** inside the same chassis, sharing host power rails, chassis airflow, and the CPU↔Chipset PCIe fabric. This experiment answers three questions directly on live silicon:

1. **Aggregate Multi-Card Compute:** Do both cards maintain full throughput (`~210 TFLOPS` combined `LoFi`, `~95 TFLOPS` combined `HiFi4`) when all `108 + 88 = 196` Tensix cores are dispatched concurrently from two host threads inside a single UMD process?
2. **Chassis Thermal Cross-Coupling:** Does the `~93 W` heat exhaust of the primary `e150` measurably warm the adjacent single-slot `e75`, pushing `e75` harder into its `56 W` TDP governor?
3. **Directional Inter-Card P2P Asymmetry:** Because `e150` sits on CPU-direct PCIe 4.0 ×16 (`10.88 GB/s` D2H, `2.84 GB/s` H2D) while `e75` sits two chipset hops away on PCIe 3.0 ×4 (`3.56 GB/s` D2H, `0.99 GB/s` H2D), host-routed card-to-card transfers should exhibit a **strong directional asymmetry** favoring **`e75 → Host → e150`** over **`e150 → Host → e75`**.

```mermaid
flowchart LR
    subgraph Host["Host Process (CreateDevices({0, 1}))"]
        T0["Worker Thread 0\nCQ0 -> e150 (108c)"]
        T1["Worker Thread 1\nCQ1 -> e75 (88c)"]
        STAGE["Host DDR5 Staging\nP2P Relay Buffer"]
        MON["10 Hz Dual-Card\nLock-Free Telemetry"]
    end

    E150["Grayskull e150\n01:00.0 | Gen4 x16\nD2H 10.88 GB/s | H2D 2.84 GB/s"]
    CHP["X670 Dual Prom21\n2 Switch Hops\nGen4 x4 Shared Uplink"]
    E75["Grayskull e75\n10:00.0 | Gen3 x4\nD2H 3.56 GB/s | H2D 0.99 GB/s"]

    T0 <-->|"1 Hop"| E150
    T1 <-->|"3 Hops"| CHP
    CHP <--> E75
    E150 -.->|"e150->e75: ~0.91 GB/s\n(Bottlenecked by e75 H2D!)"| STAGE
    STAGE -.->|"e75->e150: ~1.55 GB/s\n(1.77x FASTER!)"| E75
```

---

## 2. Simultaneous 196-Core Saturation & Thermal Cross-Coupling Results

![Simultaneous 196-Core Thermal & Power Timeline](plots/01_simultaneous_196core_thermal_power.png)

| Phase | Duration | `e150` Mean TFLOPS | `e75` Mean TFLOPS | **Combined Peak TFLOPS** | `e150` Temp / Power | `e75` Temp / Power / `AICLK` | Combined Peak Power |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **A. Solo `e150` (`LoFi`)** | 15 s | `123.79 TF` | `0.00 TF` | `125.98 TF` | `29.9 → 35.1 °C` (`91.1 W`) | **`33.2 → 35.6 °C` (IDLE!)** (`24 W`, `1000 MHz`) | `116 W` |
| **B. Solo `e75` (`LoFi`)** | 15 s | `0.00 TF` | `83.48 TF` | `84.89 TF` | `31.6 → 32.5 °C` (`51 W`) | `38.6 → 43.1 °C` (`53.0 W`, `976–998 MHz`) | `104 W` |
| **C1. Dual 196c (`LoFi`)** | 30 s | **`125.77 TF`** | **`83.89 TF`** | **`210.39 TF`** | `34.4 → 39.0 °C` (`92.2 W`) | `43.4 → 50.4 °C` (`53.9 W`, `967–1000 MHz`) | `148 W` |
| **C2. Dual 196c (`HiFi4`)** | 20 s | **`56.56 TF`** | **`37.40 TF`** | **`94.99 TF`** | `39.0 → 40.3 °C` (`93.0 W`) | `50.7 → 53.9 °C` (`55.1 W`, `961–1000 MHz`) | **`149 W`** |

### Key Findings (Compute & Thermals)
1. **Zero Multi-Card Compute Contention:** Running both cards simultaneously in two host threads inside `CreateDevices({0, 1})` achieves **`210.39 TFLOPS` peak `LoFi`** (`125.77 + 83.89` mean) and **`94.99 TFLOPS` peak `HiFi4`** — matching **100.0%** of solo single-card performance with zero UMD lock contention and zero PCIe AER errors (`0` on both cards).
2. **Measurable Chassis Thermal Cross-Coupling (`+2.4 °C` Passive Exhaust Heating):** During Phase A (solo `e150` burn while `e75` was 100% idle at `24 W`), the idle `e75` ASIC temperature climbed from **`33.2 °C → 35.6 °C` (`+2.4 °C` in just 15 seconds)** solely from ambient/exhaust heat dumped by the `e150`. Under sustained dual-card burn (50 s combined `LoFi` + `HiFi4`), `e75` rose to **`53.9 °C`** while `e150` stayed cool at **`40.3 °C`**.
3. **ARC Power Governor Stability Under Dual Load:** `e150` remained rock-steady at **`1202 MHz`** across all phases; `e75` rode its `56 W` TDP limit smoothly (`961–1000 MHz`), showing no thermal throttling (`>21 °C` below the `75 °C` thermal limit).

---

## 3. Directional Host-Routed P2P Asymmetry (`e150 ↔ Host ↔ e75`)

![Directional P2P Asymmetry](plots/02_directional_p2p_asymmetry.png)

| Payload | `e150 → e75` p50 (µs) | `e150 → e75` BW (GB/s) | `e75 → e150` p50 (µs) | `e75 → e150` BW (GB/s) | Full Ping-Pong RTT (µs) | **Speedup (`e75→e150` / `e150→e75`)** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2 KiB** | `42.0 µs` | `0.049 GB/s` | `25.3 µs` | `0.081 GB/s` | `67.0 µs` | **`1.66×`** |
| **8 KiB** | `48.3 µs` | `0.170 GB/s` | `40.0 µs` | `0.205 GB/s` | `88.3 µs` | `1.21×` |
| **32 KiB** | `74.7 µs` | `0.439 GB/s` | `56.8 µs` | `0.577 GB/s` | `131.6 µs` | `1.31×` |
| **128 KiB** | `198.0 µs` | `0.662 GB/s` | `124.6 µs` | `1.052 GB/s` | `322.8 µs` | `1.59×` |
| **512 KiB** | `630.5 µs` | `0.832 GB/s` | `382.4 µs` | `1.371 GB/s` | `1,012.7 µs` | `1.65×` |
| **2 MiB** | `2,338.9 µs` | `0.897 GB/s` | `1,384.2 µs` | `1.515 GB/s` | `3,719.7 µs` | `1.69×` |
| **8 MiB** | `9,238.0 µs` | **`0.908 GB/s`** | `5,437.8 µs` | `1.543 GB/s` | `14,700.0 µs` | `1.70×` |
| **32 MiB** | `38,222.4 µs` | `0.878 GB/s` | `21,587.1 µs` | **`1.554 GB/s`** | `59,896.3 µs` | **`1.77×`** |

### Engineering Insight: Why Direction Matters by `+77%`!
Because Grayskull's `EnqueueReadBuffer` (D2H) is ~`3.5×` faster than `EnqueueWriteBuffer` (H2D) on both cards, the harmonic mean of the two legs depends dramatically on **which card receives the H2D write**:
- **`e150 → Host → e75`:** Pairs fast `e150` D2H (`~10.9 GB/s`) with **slow `e75` Gen3×4 H2D (`0.99 GB/s`)** → harmonic ceiling = **`~0.91 GB/s`** (measured: **`0.908 GB/s`**!).
- **`e75 → Host → e150`:** Pairs `e75` Gen3×4 D2H (`3.56 GB/s`) with **faster `e150` Gen4×16 H2D (`2.84 GB/s`)** → harmonic ceiling = **`~1.58 GB/s`** (measured: **`1.554 GB/s`**!).

**Practical Pipeline Rule:** When splitting a 2-stage model or data pipeline across both cards, **place Stage 1 on `e75` and Stage 2 on `e150`** whenever Stage 1→2 activation traffic dominates — you gain **`+77%` higher inter-chip transfer bandwidth (`1.55 GB/s` vs `0.88 GB/s`)** and **`-43%` lower transfer latency** for free!

---

## 4. Reproduce

```bash
source ../../env.sh
cd stress_tests/exp01_dual_card_simultaneous
make && TT_METAL_LOGGER_LEVEL=WARNING ./exp01_dual_card --out data
python3 generate_plots.py
```
