# Exp 04: Full Empirical Roofline & Data-Format Sweep (`BFP4` / `BFP8` / `BF16` × `LoFi`–`HiFi4`, Interleaved vs 8-Bank DRAM `WIDTH_SHARDED`)

**Host:** `spinoza` | **Cards:** Grayskull `e150` (`108` cores, `102.4 GB/s` LPDDR4) & `e75` (`88` cores, `~85 GB/s` LPDDR4)  
**Harness:** Native C++20 `ttnn::matmul` sweeping **Operational Intensity (`31 → 2,913 FLOPs/Byte`)** across `BFP4`, `BFP8`, and `BF16`, all 4 math fidelities (`LoFi`, `HiFi2`, `HiFi3`, `HiFi4`), and comparing **Interleaved DRAM** vs **8-Bank DRAM `WIDTH_SHARDED`** (`MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig`).

---

## 1. The Grayskull Roofline Physics

A hardware roofline is defined by two ceilings and their intersection (the **Ridge Point**):
1. **Memory-Bandwidth Slope ($B_{\text{DRAM}}$):**
   - `e150` (`3700 MT/s` 8-bank LPDDR4): **`102.4 GB/s`** theoretical peak (`94.8 GB/s` empirically achieved via `WIDTH_SHARDED`!).
   - `e75` (`3200 MT/s` 8-bank LPDDR4): **`~85 GB/s`** theoretical peak (`82.2 GB/s` empirically achieved via `WIDTH_SHARDED`!).
2. **Compute Ceilings ($P_{\text{compute}}$):**
   - Bare-metal L1-resident FPU peak (from `per_core_saturation`): `125.0 TFLOPS` (`LoFi`) / `56.7 TFLOPS` (`HiFi4`) on `e150`; `84.1 TFLOPS` (`LoFi`) / `37.8 TFLOPS` (`HiFi4`) on `e75`.
   - **Ridge Points (`LoFi`):** **`1,221 FLOPs/Byte`** on `e150`, **`989 FLOPs/Byte`** on `e75`! Any workload below ~`1,000 FLOPs/Byte` (including ALL single-batch LLM decode and short-sequence prefill) is strictly **DRAM-bandwidth bound**!

```mermaid
flowchart LR
    OI["Operational Intensity\nOI = 2MNK / Bytes"]
    LOW["Low OI (< 150 F/B)\nLLM Decode (M=32)\nSTRICTLY DRAM-BOUND\nUse 8-Bank WIDTH_SHARDED\n+ BFP4/BFP8!"]
    MID["Mid OI (150 - 1000 F/B)\nPrefill / Medium Batch\nTransition Regime\nInterleaved DRAM + NoC Multicast"]
    HIGH["High OI (> 1000 F/B)\nLarge GEMM (M=4096)\nCOMPUTE-BOUND\nBFP4/BFP8 + Math Fidelity\nControls TFLOPS"]

    OI --> LOW
    OI --> MID
    OI --> HIGH
```

---

## 2. Empirical Roofline Charts (`e150` vs `e75`)

![Empirical Hardware Roofline e150 vs e75](plots/01_empirical_roofline_e150_vs_e75.png)

![8-Bank DRAM Sharded vs Interleaved and Fidelity Scaling](plots/02_sharded_dram_and_fidelity.png)

---

## 3. 8-Bank DRAM `WIDTH_SHARDED` Decode Bandwidth (`M=32, K=4096, N=4096`)

| Card | Data Format | Operational Intensity | Wall Time | Achieved TFLOPS | **Effective DRAM BW** | % of LPDDR4 Spec |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`e150`** | `BFP4` (`0.5625 B/e`) | `113.8 F/B` | `0.115 ms` | **`9.31 TFLOPS`** | `81.84 GB/s` | `79.9%` |
| **`e150`** | `BFP8` (`1.0625 B/e`) | `60.2 F/B` | `0.199 ms` | `5.41 TFLOPS` | `89.73 GB/s` | `87.6%` |
| **`e150`** | `BF16` (`2.0000 B/e`) | `32.0 F/B` | `0.354 ms` | `3.03 TFLOPS` | **`94.77 GB/s`** | **`92.5%`** |
| **`e75`** | `BFP4` (`0.5625 B/e`) | `113.8 F/B` | `0.139 ms` | **`7.70 TFLOPS`** | `67.69 GB/s` | `79.6%` |
| **`e75`** | `BFP8` (`1.0625 B/e`) | `60.2 F/B` | `0.236 ms` | `4.55 TFLOPS` | `75.51 GB/s` | `88.8%` |
| **`e75`** | `BF16` (`2.0000 B/e`) | `32.0 F/B` | `0.408 ms` | `2.63 TFLOPS` | **`82.19 GB/s`** | **`96.7%`** |

**Key Engineering Takeaway:** On `M=32` decode matmuls, switching from `BF16` to `BFP4` inside 8-bank `WIDTH_SHARDED` DRAM multiplies real silicon throughput by **`3.07×` on `e150` (`3.03 → 9.31 TFLOPS`)** and **`2.93×` on `e75` (`2.63 → 7.70 TFLOPS`)** because weight bytes cut by `3.56×` directly translate into latency reduction! And on `BF16`, `WIDTH_SHARDED` unlocks **`94.77 GB/s` (`92.5%`)** on `e150` and **`82.19 GB/s` (`96.7%`)** on `e75` — sitting right on top of the physical LPDDR4 roofline slope (gold stars in Chart 1).

---

## 4. Large-GEMM Compute-Bound Scaling (`M=4096, K=2048, N=2048`)

| Data Format | Math Fidelity | OI (`F/B`) | `e150` Wall (ms) | `e150` TFLOPS | `e75` Wall (ms) | `e75` TFLOPS | `e150 / e75` Ratio |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`BFP4`** | `LoFi` | `2,912.7` | `0.788 ms` | **`43.59 TF`** | `0.976 ms` | **`35.20 TF`** | `1.24×` |
| **`BFP4`** | `HiFi2` | `2,912.7` | `0.856 ms` | `40.13 TF` | `1.043 ms` | `32.93 TF` | `1.22×` |
| **`BFP4`** | `HiFi3` | `2,912.7` | `0.924 ms` | `37.18 TF` | `1.132 ms` | `30.34 TF` | `1.23×` |
| **`BFP4`** | `HiFi4` | `2,912.7` | `0.994 ms` | `34.57 TF` | `1.258 ms` | `27.31 TF` | `1.27×` |
| **`BFP8`** | `LoFi` | `1,542.0` | `0.941 ms` | **`36.53 TF`** | `1.122 ms` | **`30.63 TF`** | `1.19×` |
| **`BFP8`** | `HiFi4` | `1,542.0` | `1.117 ms` | `30.76 TF` | `1.386 ms` | `24.78 TF` | `1.24×` |
| **`BF16`** | `LoFi` | `819.2` | `1.369 ms` | **`25.10 TF`** | `1.616 ms` | **`21.26 TF`** | `1.18×` |
| **`BF16`** | `HiFi4` | `819.2` | `1.506 ms` | `22.82 TF` | `1.831 ms` | `18.77 TF` | `1.22×` |

**Why `ttnn::matmul` peaks at `43.6 TF` (`e150`) vs `125 TF` bare-metal L1 FPU (`per_core_saturation`):** Default `ttnn::matmul` streams matrices from interleaved DRAM over the 2D NoC and writes back to DRAM (`~35%` of bare-metal L1 peak), whereas pure L1-resident kernels eliminate DRAM/unpack stalls. Notice also that `BF16` at `M=4096` (`OI = 819 F/B`) is still **below the `1,221 F/B` ridge point**, which is why `LoFi → HiFi4` only costs `-9%` on `BF16` (`25.1 → 22.8 TF`) vs `-21%` on `BFP4` (`43.6 → 34.6 TF`, which sits well into the compute-bound plateau!).

---

## 5. Reproduce

```bash
source ../../env.sh
cd stress_tests/exp04_empirical_roofline
make
TT_METAL_LOGGER_LEVEL=WARNING ./exp04_roofline --device 0 --out data
TT_METAL_LOGGER_LEVEL=WARNING ./exp04_roofline --device 1 --out data
python3 generate_plots.py
```
