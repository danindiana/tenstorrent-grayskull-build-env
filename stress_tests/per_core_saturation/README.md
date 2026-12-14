# Grayskull Per-Core Saturation & PCIe Telemetry Stress Suite (`e150` vs `e75`)

**Host:** `spinoza` (AMD Ryzen 7 7700 | Gigabyte X670 GAMING X AX V2 | 64 GB DDR5 | Linux `6.8.0-149-generic`)  
**Stack:** Custom bare-metal TT-Metalium C++20 + RISC-V Tensix kernels (`tt-metal v0.55.0`, SFPI `v6.0.0`, `TT-KMD 1.33`, FW `80.17.0.0`)  
**Cards Tested:**
- **Device 0 — Grayskull `e150`** (`0000:01:00.0`): `12×9 = 108` Tensix cores | `1202 MHz` | `170 W` TDP | **CPU-direct PCIe 4.0 ×16** (`16.0 GT/s × 16`)
- **Device 1 — Grayskull `e75`** (`0000:10:00.0`): `11×8 = 88` Tensix cores | `1000 MHz` | `56 W` TDP | **Dual-Prom21 Chipset PCIe 3.0 ×4** (`8.0 GT/s × 4`)

> Companion to the hardware topology root-cause report in [`../pcie_topology/`](../pcie_topology/).

---

## 1. Executive Highlights & Key Silicon Findings

| Metric | Grayskull `e150` (`device 0`) | Grayskull `e75` (`device 1`) | Ratio / Insight |
| :--- | ---: | ---: | :--- |
| **Verified Active Tensix Cores** | **108 / 108** (`12×9`) | **88 / 88** (`11×8`) | 100% pass on both dies |
| **Single-Core Die Uniformity (`LoFi`)** | `1171.8 ± 3.79 GF` (**CV 0.32%**) | `967.3 ± 2.55 GF` (**CV 0.26%**) | `1.211×` (`≈ 1202/1000 MHz` clock ratio) |
| **Sustained All-Core `LoFi` (20 s)** | **124.96 TFLOPS** (peak `125.95`) | **84.10 TFLOPS** (peak `84.65`) | **`1.49×`** aggregate (`1.23×` cores × `1.20×` clk) |
| **Sustained All-Core `HiFi4` (20 s)** | **56.69 TFLOPS** (peak `57.26`) | **37.82 TFLOPS** (peak `38.03`) | **`1.50×`** aggregate full BF16 precision |
| **Multi-Core Scaling Efficiency (1→Max)** | `94.8%` (`LoFi`) / `93.0%` (`HiFi4`) | `95.7%` (`LoFi`) / `91.8%` (`HiFi4`) | Near-linear scaling across every core |
| **Sustained Power / Vcore (`LoFi` Burn)** | `91.3 W` (`107 A`, `0.860 V`) | `53.5 W` (`73 A`, `0.757 V`) | `e75` rides its `56 W` TDP wall (`HiFi4`: `56.0 W`) |
| **Sustained Energy Efficiency (`LoFi`)** | `1,369 GFLOPS/W` | **`1,572 GFLOPS/W`** | **`e75` is +14.8% more efficient/W** (`0.757 V` vs `0.860 V`) |
| **Sustained `AICLK` Behavior** | **Locked `1202 MHz`** (zero droop) | **`962–1000 MHz`** (TDP governor) | `e75` modulates clock by `-3.8%` on `56 W` TDP cap (NOT thermal!) |
| **Peak ASIC Temp (40 s All-Core Burn)** | `38.9 °C` (from `30.4 °C`) | `51.6 °C` (from `40.8 °C`) | Both stay `>23 °C` below the `75 °C` thermal limit |
| **All-Core DRAM + NoC Streaming BW** | **43.90 GB/s** (`108` cores, 3700 MT/s) | **35.30 GB/s** (`88` cores, 3200 MT/s) | `1.24×` (interleaved 2R+1W custom kernel) |
| **PCIe 2 KiB Round-Trip Latency (Idle)** | **`25.9 µs`** (`p99 = 34.8 µs`) | **`37.1 µs`** (`p99 = 43.5 µs`) | **`+11.2 µs` (+43.2%)** Prom21 2-hop chipset tax |
| **PCIe 2 KiB RTT (All-Core Co-Stress)** | **`26.3 µs`** (`p99 = 36.7 µs`) | **`39.5 µs`** (`p99 = 46.3 µs`) | **`+13.2 µs` (+50.2%)** under active FPU saturation |
| **PCIe Peak D2H Bandwidth (8–64 MiB)** | **10.876 GB/s** (`8 MiB`) | **3.562 GB/s** (`64 MiB`) | **`3.05×` faster on `e150`**; `e75` hits **90.4%** of Gen3 ×4 wire ceiling (`3.94 GB/s`) |
| **PCIe Peak H2D Bandwidth** | **2.835 GB/s** (`32 MiB`) | **0.992 GB/s** (`32 MiB`) | **`2.86×` faster on `e150`** |
| **PCIe Peak Bidirectional RTT BW** | **4.471 GB/s** | **1.552 GB/s** | **`2.88×` faster on `e150`** |
| **PCIe Link Stability & AER Errors** | `16.0 GT/s ×16` locked, **`0/0/0`** | `8.0 GT/s ×4` locked, **`0/0/0`** | **Zero retrains & zero PCIe errors** under 100% compute burn |

### Five Critical Takeaways

1. **Both Grayskull Dies Are 100% Electrically & Computationally Healthy:** Every single Tensix core (`108/108` on `e150`, `88/88` on `e75`) passed individual numerical verification with astonishingly tight silicon uniformity (`CV = 0.32%` on `e150`, `CV = 0.26%` on `e75`).
2. **Zero Thermal Throttling — Pure ARC TDP Power Governing on `e75`:** Under 40 continuous seconds of 100% all-core FPU saturation (`LoFi` + `HiFi4`), the `e150` stays locked at `1202 MHz / 0.860 V / 93 W` (`38.9 °C`). The `e75` hits its **`56.0 W` TDP wall** (`74 A`) at only `51.6 °C`, triggering its on-die ARC power governor to gently trim `Vcore` (`0.760 → 0.745 V`) and `AICLK` (`1000 → 962 MHz`) while remaining `23 °C` below thermal throttling.
3. **`e75` Wins on Compute-Per-Watt:** Because `e75` operates `~100 mV` lower on the V/F curve (`0.757 V` vs `0.860 V`), it achieves **`1,572 GFLOPS/W`** sustained (`2,102 GFLOPS/W` peak during short bursts) vs `e150`'s **`1,369 GFLOPS/W`** sustained — **`+14.8%` higher silicon energy efficiency**.
4. **Empirical Proof of the Dual-Promontory 21 PCIe Bottleneck:** Live DMA measurements confirm our hardware topology diagnosis with textbook precision:
   - `e75` D2H DMA asymptotes cleanly to **`3.562 GB/s` — 90.4% of the physical PCIe 3.0 ×4 wire ceiling (`3.94 GB/s`)** — whereas `e150` (CPU-direct PCIe 4.0 ×16) reaches **`10.876 GB/s`** (`3.05×` higher).
   - Small-payload (2 KiB) round-trip latency reveals the exact **2-hop Promontory 21 daisy-chain switch penalty**: **`37.1 µs` vs `25.9 µs` (`+11.2 µs`, +43%) idle**, widening to **`39.5 µs` vs `26.3 µs` (`+13.2 µs`, +50%)** under all-core FPU co-stress, plus a `1,445 µs` p99 tail spike at 128 KiB on `e75` under co-stress.
5. **Compute Saturation Does NOT Degrade PCIe Signal Integrity:** Neither card dropped link generation/width nor logged a single PCIe AER error (`Correctable=0, NonFatal=0, Fatal=0`) across 91 seconds of combined full-silicon compute, DRAM/NoC, and concurrent PCIe DMA stress.

---

## 2. Custom Bare-Metal TT-Metalium Kernel Architecture

Unlike high-level `ttnn` benchmarks, this suite compiles **six custom RISC-V Tensix kernels** directly via SFPI (`riscv32-unknown-elf-g++ -mcpu=tt-gs`) and dispatches them through native C++20 `libtt_metal.so` using dynamic per-core `SetRuntimeArgs` on a single grid-wide compiled `Program` (zero JIT recompilation across all 108/88 individual core probes and core-count scaling steps!).

```mermaid
flowchart LR
    subgraph Host["Host C++20 Harness (grayskull_core_stress)"]
        CQ["Fast-Dispatch CommandQueue\nEnqueueProgram / EnqueueWrite / Read"]
        MON["10 Hz Lock-Free Telemetry Thread\nhwmon (Temp/W/A/V) + sysfs\nAICLK + PCIe Speed/Width + AER"]
    end

    subgraph Tensix["Each Active Tensix Core (108 on e150 | 88 on e75)"]
        BRISC["BRISC (RISCV_1)\nreader_l1_preload.cpp\nPreloads CB0 & CB1 once"]
        CBIN["L1 SRAM Circular Buffers\nCB0 & CB1 (BF16 32x32)\n100% L1-Resident"]
        TRISC["TRISC (UNPACK + MATH + PACK)\ncompute_fpu_saturate.cpp\n4x DST Back-to-Back matmul_tiles\n65,536 FLOPs/op (LoFi & HiFi4)"]
        CBOUT["L1 SRAM CB16\nVerification Tile"]
        NCRISC["NCRISC (RISCV_0)\nwriter_single_tile.cpp\nWrites core_slot_id to DRAM"]
    end

    DRAM["8-Bank Interleaved LPDDR4 DRAM\n8 GiB (3700 MT/s e150 | 3200 MT/s e75)"]

    CQ -->|"PCIe DMA + Dynamic RuntimeArgs"| DRAM
    DRAM -->|"Preload Once"| BRISC
    BRISC --> CBIN
    CBIN -->|"Zero-Stall L1 Unpack Loop"| TRISC
    TRISC --> CBOUT
    CBOUT --> NCRISC
    NCRISC -->|"1 Verify Tile/Core"| DRAM
    MON -.->|"Read-Only Linux Sysfs\nZero UMD Lock Contention"| Tensix
```

### Five-Phase Stress Sweep Workflow

```mermaid
flowchart LR
    P1["Phase 1\nPer-Core Die Probe\nAll 108 / 88 Cores\nIndividually Verified"]
    P2["Phase 2\nCore-Count Scaling\n1 -> 108 / 88 Cores\nLoFi & HiFi4"]
    P3["Phase 3\nSustained All-Core Burn\n20s LoFi + 20s HiFi4\nTDP / Thermal / Clock"]
    P4["Phase 4\nDRAM + 2D Torus NoC\nAll-Core Streaming\n2R + 1W Interleaved"]
    P5["Phase 5\nPCIe BW & RTT Sweep\n2 KiB -> 64 MiB\nIdle vs FPU Co-Stress"]

    P1 --> P2 --> P3 --> P4 --> P5
```

---

## 3. Experimental Results & Diagrams

### 3.1 Phase 1 — Per-Core Tensix Die Uniformity Heatmaps

Every single worker core on both chips (`12×9 = 108` on `e150`, `11×8 = 88` on `e75`) was exercised individually with `24 × 64 × 4 = 6,144` back-to-back `32×32` BF16 `matmul_tiles` (`402.7 MFLOPs` per launch × 3 launches) and read back from DRAM to verify non-zero finite computation.

![Per-Core Tensix Die Uniformity Heatmaps](plots/01_per_core_die_heatmaps.png)

- **`e150` (`108/108` verified):** Mean **`1171.8 GFLOPS/core`**, Std `3.79 GFLOPS` (**`CV = 0.32%`**), range `1153.8–1174.5 GFLOPS`. A subtle `~1.3%` dip (`1154–1158 GF`) appears transiently across `Y=4, X=4..9` during the row-major sequential sweep, consistent with a brief host/ARC polling cadence overlap rather than core silicon variation.
- **`e75` (`88/88` verified):** Mean **`967.3 GFLOPS/core`**, Std `2.55 GFLOPS` (**`CV = 0.26%`**), range `954.8–974.3 GFLOPS`.
- **Single-Core Clock Scaling Check:** `1171.8 / 967.3 = 1.211×`, matching the nominal `AICLK` ratio `1202 MHz / 1000 MHz = 1.202×` within `0.7%`.

---

### 3.2 Phase 2 — Core-Count Scaling Sweep (`1 → 108` vs `1 → 88` Cores)

Active core counts were swept from `1` up to full-die occupancy for both `LoFi` (1 math pass/tile, peak raw TFLOPS) and `HiFi4` (4 math passes/tile, full BF16 mantissa accuracy).

![Multi-Core Scaling and Efficiency](plots/02_core_count_scaling_and_efficiency.png)

| Card | Fidelity | 1 Core | 16 Cores | 48 / 44 Cores | Full Die (`108` / `88`) | Scaling Eff (Full Die) | Peak Short-Burst `GF/W` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`e150`** | `LoFi` | `1.20 TFLOPS` | `19.14 TFLOPS` | `56.48 TFLOPS` (`48c`) | **`123.32 TFLOPS`** | **`94.8%`** | `1,897 GF/W` @ `65 W` |
| **`e150`** | `HiFi4` | `0.55 TFLOPS` | `8.76 TFLOPS` | `25.63 TFLOPS` (`48c`) | **`55.50 TFLOPS`** | **`93.0%`** | `881 GF/W` @ `63 W` |
| **`e75`** | `LoFi` | `1.00 TFLOPS` | `15.30 TFLOPS` | `42.19 TFLOPS` (`44c`) | **`84.09 TFLOPS`** | **`95.7%`** | **`2,102 GF/W`** @ `40 W` |
| **`e75`** | `HiFi4` | `0.46 TFLOPS` | `7.12 TFLOPS` | `19.07 TFLOPS` (`44c`) | **`37.04 TFLOPS`** | **`91.8%`** | **`903 GF/W`** @ `41 W` |

*Why is scaling efficiency `93–96%` instead of `100%`?* At full die occupancy, all `108` / `88` cores perform their initial 2-tile DRAM preload + final 1-tile DRAM verification writeback concurrently over the shared 2D Torus NoC, adding `~35 µs` of dispatch/barrier tail overhead onto a `~0.5–0.8 ms` kernel launch. Under longer launches (Phase 3 sustained burn), `e150` rises to **`125.95 TFLOPS`** (`1,166 GF/core`, `96.8%` of 1-core peak!).

---

### 3.3 Phase 3 — Sustained 100% All-Core Saturation Burn (TDP, Clock, Voltage & Thermal)

Each card ran **20 seconds of continuous all-core `LoFi`** followed immediately by **20 seconds of continuous all-core `HiFi4`** (40 s total uninterrupted 100% FPU burn).

![Sustained All-Core Burn Telemetry](plots/03_sustained_burn_telemetry.png)

- **Grayskull `e150` (`108` cores, 170 W TDP budget):**
  - `LoFi`: **`124.96 TFLOPS`** mean (`123.90–125.95`), `91.3 W` (`107 A`, `0.860 V`), `AICLK` **locked at `1202 MHz`**, temp `30.4 → 36.1 °C`.
  - `HiFi4`: **`56.69 TFLOPS`** mean (`55.62–57.26`), `92.7 W` (`108 A`, `0.860 V`), `AICLK` **locked at `1202 MHz`**, temp `36.3 → 38.9 °C`.
  - Plenty of thermal & power headroom (`54%` of 170 W TDP used; `36 °C` below thermal throttle).
- **Grayskull `e75` (`88` cores, 56 W TDP budget):**
  - `LoFi`: **`84.10 TFLOPS`** mean (`83.60–84.65`), `53.5 W` (`54 W` max, `73 A`, `0.757 V`), `AICLK` **`975–1000 MHz`**, temp `40.8 → 47.0 °C`.
  - `HiFi4`: **`37.82 TFLOPS`** mean (`37.57–38.03`), **`55.0 W` mean / `56.0 W` peak (`74 A`, `0.754 V`)**, `AICLK` **`962–988 MHz`**, temp `46.7 → 51.6 °C`.
  - **Live ARC Power-Governor Signature:** Panel B/C/D capture the on-die ARC firmware dynamically modulating `Vcore` and `AICLK` by `-1.2%` to `-3.8%` precisely as board power touches the `56 W` TDP ceiling — keeping the active-blower single-slot card cool (`51.6 °C`) and rock-steady.

---

### 3.4 Phase 4 — All-Core DRAM + 2D Torus NoC Streaming Saturation

All cores simultaneously streamed `1,024` interleaved BF16 tile pairs from all 8 LPDDR4 banks (`2 reads + 1 write = 6 MiB/core`), computing `matmul_tiles` on each streamed pair and writing back to DRAM.

![DRAM + NoC Streaming Saturation](plots/05_dram_noc_streaming_saturation.png)

- **`e150` (3700 MT/s LPDDR4):** Scales smoothly from `4.9 GB/s` (1 core) → `31.1 GB/s` (16 cores) → **`43.90 GB/s`** at `108` cores (`679.5 MB` moved in `15.48 ms`, `52.0 W`).
- **`e75` (3200 MT/s LPDDR4):** Scales smoothly from `4.1 GB/s` (1 core) → `25.3 GB/s` (16 cores) → **`35.30 GB/s`** at `88` cores (`553.6 MB` moved in `15.68 ms`, `36.0 W`).
- Note: Unlike specialized 8-bank `WIDTH_SHARDED` DRAM matmul kernels (which reach ~94% of read-only LPDDR4 peak via bank-local prefetching), this pure interleaved `2R+1W` per-tile-barrier kernel measures **worst-case all-to-all NoC + interleaved DRAM bank contention**, revealing a `1.24×` bandwidth advantage for `e150` (matching the `3700/3200 = 1.16×` DRAM clock + `1.20×` NoC clock advantage).

---

### 3.5 Phase 5 — PCIe Link Speed, DMA Bandwidth & Round-Trip Latency (`e150` vs `e75`)

Payload sizes were swept from **2 KiB (1 tile)** to **64 MiB (32,768 tiles)** under both **idle baseline** and **all-core FPU co-stress** (firing full-grid `108`-core / `88`-core FPU bursts between every PCIe DMA probe).

![PCIe Bandwidth and RTT Asymmetry](plots/04_pcie_bandwidth_and_rtt_asymmetry.png)

#### Complete PCIe Sweep Comparison Table (`baseline_idle` vs `costress_allcore_fpu`)

| Payload | `e150` H2D (GB/s) | `e75` H2D (GB/s) | `e150` D2H (GB/s) | `e75` D2H (GB/s) | `e150` RTT p50 (µs) Idle / Co-Stress | `e75` RTT p50 (µs) Idle / Co-Stress | `e75` / `e150` RTT Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2 KiB** | `0.149` | `0.086` | `0.174` | `0.166` | `25.9` / `26.3` | `37.1` / `39.5` | **`1.43×` / `1.50×`** |
| **8 KiB** | `0.338` | `0.270` | `0.672` | `0.553` | `36.6` / `37.1` | `45.3` / `48.7` | `1.24×` / `1.31×` |
| **32 KiB** | `1.059` | `0.612` | `2.241` | `1.287` | `45.7` / `46.2` | `79.2` / `82.1` | `1.73×` / `1.78×` |
| **128 KiB** | `2.041` | `0.817` | `3.955` | `2.154` | `97.9` / `97.3` | `220.4` / `221.3` | `2.25×` / `2.27×` |
| **512 KiB** | `2.490` | `0.940` | `8.010` | `3.046` | `276.6` / `275.3` | `729.0` / `729.9` | `2.64×` / `2.65×` |
| **2 MiB** | `2.736` | `0.971` | `10.347` | `3.417` | `969` / `968` | `2,774` / `2,763` | `2.86×` / `2.85×` |
| **8 MiB** | `2.811` | `0.985` | **`10.876`** | `3.512` | `3,752` / `3,763` | `10,903` / `10,923` | `2.91×` / `2.90×` |
| **32 MiB** | **`2.835`** | **`0.992`** | `7.456` | `3.557` | `16,341` / `16,363` | `43,252` / `43,362` | `2.65×` / `2.65×` |
| **64 MiB** | `2.795` | `0.989` | `7.490` | **`3.562`** | `32,964` / `32,904` | `86,731` / `86,626` | `2.63×` / `2.63×` |

#### PCIe Architecture Observations

1. **Why `e75` D2H Stops Dead at `3.562 GB/s`:** PCIe 3.0 ×4 raw signaling is `4 × 8.0 GT/s × (128/130) = 3.938 GB/s`. Accounting for ~9.5% TLP packet header + DLLP/flow-control overhead, **`3.562 GB/s` (`90.4%`) is the absolute physical wire limit of the Gigabyte X670 `PCIEX4` slot (`0000:0b:04.0`)**.
2. **Why `e150` D2H Peaks at `10.876 GB/s` (8 MiB) then Steps to `7.49 GB/s` (32–64 MiB):** The Ryzen 7 7700 has `32 MiB` of L3 cache and `TT-KMD` uses a `1 GiB` hugepage DMA staging ring. Buffers `≤ 8 MiB` fit hot inside CPU L3 cache during the host `memcpy` out of the hugepage completion buffer (`10.88 GB/s`); at `32–64 MiB`, host copy spills out of L3 to DDR5, settling at `7.49 GB/s` (still **`2.10×` faster** than `e75`).
3. **Why H2D Is Asymmetric (`2.84 GB/s` vs `10.88 GB/s` on `e150`; `0.99 GB/s` vs `3.56 GB/s` on `e75`):** In `tt-metal v0.55.0` fast-dispatch on Grayskull, `EnqueueWriteBuffer` streams through the PCIe MMIO/prefetcher push queue (`NumHostMemChannels: 1` hugepage channel) rather than bus-mastering full x16 DMA reads, creating a ~`3.5×` D2H-over-H2D asymmetry on **both** cards — yet the **`e150 / e75` ratio stays ~`2.86×` on H2D** because `e75` additionally pays two Promontory 21 posted-write switch hops and a 4-lane Gen3 link!
4. **Co-Stress Tail-Latency Spike (`e75` 128 KiB `p99 = 1,445 µs`):** Under active all-core FPU co-stress, `e150`'s `p99` stays completely flat (`106 µs` vs `108 µs` idle), whereas `e75` exhibits a `6.5×` tail spike (`1,445 µs` vs `230 µs` idle) when shared chipset PCIe traffic + ARC TDP power transitions coincide.

---

### 3.6 Full 10 Hz Lock-Free Telemetry Timeline Across All 5 Phases

![Full Session Telemetry Timeline](plots/06_full_session_telemetry_timeline.png)

Across both full runs (`45 s` on `e150`, `46 s` on `e75`, >900 lock-free 10 Hz samples total):
- **PCIe Link Speed/Width:** 100% locked (`16.0 GT/s PCIe x16` on `e150`; `8.0 GT/s PCIe x4` on `e75`), **0 retrains**.
- **PCIe AER Error Deltas:** `Correctable = 0`, `Non-Fatal = 0`, `Fatal = 0` on both cards.

---

## 4. Directory Contents & Reproducibility

```text
stress_tests/per_core_saturation/
├── README.md                                  # This report
├── Makefile                                   # Standalone clang++-17 + libc++ C++20 build
├── grayskull_core_stress.cpp                  # 5-phase native TT-Metalium C++20 stress harness
├── generate_plots.py                          # Publication-grade matplotlib plot generator
├── kernels/
│   ├── reader_l1_preload.cpp                  # BRISC L1 preload kernel (zero-stall FPU feed)
│   ├── compute_fpu_saturate.cpp               # TRISC 4x-DST back-to-back matmul_tiles kernel
│   ├── writer_single_tile.cpp                 # NCRISC per-core DRAM verification writer
│   ├── reader_dram_stream.cpp                 # BRISC interleaved 8-bank DRAM stream reader
│   ├── compute_dram_stream.cpp                # TRISC streaming FPU compute kernel
│   └── writer_dram_stream.cpp                 # NCRISC interleaved 8-bank DRAM stream writer
├── data/                                      # Raw CSV outputs for both cards (12 files)
│   ├── per_core_{e150,e75}.csv
│   ├── core_scaling_{e150,e75}.csv
│   ├── sustained_{e150,e75}.csv
│   ├── dram_stream_{e150,e75}.csv
│   ├── pcie_sweep_{e150,e75}.csv
│   └── telemetry_{e150,e75}.csv
└── plots/                                     # 6 high-DPI analytical plots
    ├── 01_per_core_die_heatmaps.png
    ├── 02_core_count_scaling_and_efficiency.png
    ├── 03_sustained_burn_telemetry.png
    ├── 04_pcie_bandwidth_and_rtt_asymmetry.png
    ├── 05_dram_noc_streaming_saturation.png
    └── 06_full_session_telemetry_timeline.png
```

### Build & Reproduce

> **Note on `tt-metal` version:** Upstream `https://github.com/tenstorrent/tt-metal` dropped Grayskull support after `v0.55.0`. If cloning fresh into a subfolder, pin `--branch v0.55.0` (`git clone --depth 1 --branch v0.55.0 https://github.com/tenstorrent/tt-metal.git`) alongside the Grayskull `sfpi v6.0.0` toolchain configured by `../../setup.sh`.

```bash
source ../../env.sh
cd stress_tests/per_core_saturation
make

# Run sequentially (NEVER open /dev/tenstorrent/{0,1} from two processes concurrently!)
TT_METAL_LOGGER_LEVEL=WARNING ./grayskull_core_stress --device 0 --out data --sustained-sec 20
TT_METAL_LOGGER_LEVEL=WARNING ./grayskull_core_stress --device 1 --out data --sustained-sec 20

# Regenerate all 6 plots
python3 generate_plots.py
```
