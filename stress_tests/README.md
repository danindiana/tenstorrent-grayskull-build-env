# Tenstorrent Grayskull (e150 + e75) Stress Tests & Novel Hardware Experiments

Empirical characterization of two end-of-life Tenstorrent **Grayskull** accelerators running side-by-side in the same Ubuntu 22.04 host (`tt-metal v0.55.0`, `TT-KMD 1.33`, `TT-Firmware 80.17.0.0`):

- **Device 0 — Grayskull e150 (`1e52:0003`):** `12×9` (108 worker cores), `1202 MHz` fmax, `170 W` TDP limit, `3700 MHz` DRAM, **PCIe Gen4 ×16**
- **Device 1 — Grayskull e75 (`1e52:0007`):** `11×8` (88 worker cores), `1000 MHz` fmax, `56 W` TDP limit, `3200 MHz` DRAM, **PCIe Gen3 ×4**

All telemetry is sampled lock-free at **4 Hz** directly from the Linux kernel's `tenstorrent` `hwmon` and sysfs interfaces (`temp1_input`, `power1_input`, `curr1_input`, `in0_input`, `tt_aiclk`) via [`telemetry.py`](telemetry.py), protected by a software thermal guard at **72.0 °C** (hardware throttle is `75 °C`, trip is `83 °C`).

---

## Experiment 01 — Sustained Thermal, Power & Dual-Card Compute Stress

**Script:** [`01_sustained_thermal_stress.py`](01_sustained_thermal_stress.py)  
**Workload:** Back-to-back `2048×2048` `bfloat16` `HiFi4` GEMMs with program caching across 7 phases: 10s idle baseline → 60s `e150` solo → 20s cooldown → 60s `e75` solo → 20s cooldown → 60s **dual-card simultaneous** → 25s cooldown.

![Sustained Thermal, Power & Compute Stress Timeline](plots/01_thermal_power_throughput_timeline.png)

### Key Findings

| Phase | Card | GEMMs Executed | Sustained TFLOP/s | Avg / Peak Power | Efficiency | Peak Temp | AICLK Behavior |
|---|---|---:|---:|---:|---:|---:|---|
| `e150_solo_stress` (60s) | **e150** | 72,572 | **20.78 TF/s** | `109.5 W` / `112.0 W` | `0.190 TF/W` | `45.4 °C` | Locked at `1202 MHz` |
| `e75_solo_stress` (60s) | **e75** | 48,040 | **13.75 TF/s** | `56.4 W` / `60.0 W` | **`0.244 TF/W`** | `60.7 °C` | TDP-throttled (`~700–891 MHz`) |
| `dual_simultaneous` (60s) | **e150 + e75** | 69,702 + 46,468 | **33.26 TF/s** (`19.96 + 13.31`) | `107.4 W` + `55.9 W` | `0.204 TF/W` | `45.7 °C` / `66.6 °C` | `e150` @ `1202 MHz`, `e75` @ `~650–830 MHz` |

1. **96.3% Dual-Card Scaling:** Running both cards simultaneously delivered **33.26 TFLOP/s** vs `20.78 + 13.75 = 34.53 TFLOP/s` ideal sum (`96.3%` scaling efficiency) with zero thermal guard trips.
2. **Sharp Thermal & Power-Delivery Asymmetry:** The `e150` ran at `109.5 W` (`129 A` peak) and held `1202 MHz` rock-solid while staying remarkably cool (`45.7 °C` peak). The `e75` immediately saturated its `56 W` TDP firmware cap (`56.4 W` avg / `60 W` peak), causing ARC dynamic PPM to modulate AICLK down to `650–891 MHz` as ASIC temperature climbed to `66.6 °C`.
3. **e75 Wins on Energy Efficiency:** Despite TDP throttling, the `e75` delivered **+28.4% higher compute per Watt** than the `e150` (`0.244` vs `0.190 TFLOP/s/W` at `bf16/HiFi4`) because it operates lower on the voltage/frequency curve.
4. **Chassis Thermal Coupling:** During `e150_solo_stress`, the idle `e75` warmed from `38.7 °C` to `46.9 °C` due to active-clock idle draw (`25–26 W` at `1000 MHz`) combined with warm chassis exhaust from the `e150`.

---

## Novel Experiment 02 — Asymmetric PCIe Roofline (`Gen4 ×16` vs `Gen3 ×4`)

**Script:** [`02_pcie_roofline_asymmetry.py`](02_pcie_roofline_asymmetry.py)  
**Hypothesis:** Because the `e150` sits on a direct CPU `PCIe Gen4 ×16` slot (~32 GB/s theoretical) while the `e75` sits on a chipset-routed `PCIe Gen3 ×4` slot (~4 GB/s theoretical), host transfers should differ dramatically.

![Asymmetric PCIe Roofline](plots/02_pcie_roofline_asymmetry.png)

### Key Findings
- **Surprising Bottleneck Discovery — Host CPU Tilization Dominates PCIe:** Across `128×128` (32 KB) to `4096×4096` (32 MB), `ttnn.from_torch` H2D peaks at only **`0.73 GB/s` (e150)** and **`0.50 GB/s` (e75)**, while `ttnn.to_torch` D2H peaks at **`1.57 GB/s` (e150)** and **`1.29 GB/s` (e75)**.
- The `e150`'s 8× wider/faster PCIe link only yields a `~1.2–1.5×` transfer speedup because CPU-side `ROW_MAJOR ↔ TILE_LAYOUT` swizzling and single host memory channel allocation bottleneck transfers well before either PCIe link saturates.
- **Keep Tensors Resident On-Device:** At `4096×4096`, on-device compute reaches **`19.13 TFLOP/s` (e150)** and **`8.08 TFLOP/s` (e75)**, whereas single-shot end-to-end (`2× H2D + GEMM + D2H`) drops to `0.81` and `0.69 TFLOP/s` (`~4.2%` compute time fraction). Persistent weights and multi-layer on-device graphs are essential on Grayskull.

---

## Novel Experiment 03 — Precision × Math-Fidelity Pareto Frontier

**Script:** [`03_precision_fidelity_pareto.py`](03_precision_fidelity_pareto.py)  
**Workload:** Sweeps Grayskull's native block-floating-point formats (`bfloat16`, `bfloat8_b`, `bfloat4_b`) across Tensix math fidelities (`HiFi4`, `HiFi2`, `LoFi`) on `2048×2048` GEMMs for 8 seconds per configuration, measuring sustained TFLOP/s, accuracy vs FP32 reference, and Watts.

![Precision x Fidelity Pareto Frontier](plots/03_precision_fidelity_pareto.png)

### Key Findings

| Format / Fidelity | e150 TFLOP/s | e150 Power / Eff | e75 TFLOP/s | e75 Power / Eff | PCC vs FP32 | Rel L2 Error |
|---|---:|---|---:|---|---:|---:|
| `bfloat16 / HiFi4` | `19.30` | `103.6 W` (`0.19 TF/W`) | `13.45` | `56.0 W` (`0.24 TF/W`) | `0.999321` | `0.0542` |
| `bfloat16 / HiFi2` | `20.63` | `87.6 W` (`0.24 TF/W`) | `16.49` | `52.4 W` (`0.31 TF/W`) | `0.999542` | `0.0333` |
| `bfloat16 / LoFi` | `21.48` | `77.6 W` (`0.28 TF/W`) | `17.43` | `53.4 W` (`0.33 TF/W`) | **`0.999630`** | **`0.0318`** |
| `bfloat8_b / HiFi4` | `26.12` | `108.4 W` (`0.24 TF/W`) | `16.97` | `54.5 W` (`0.31 TF/W`) | `0.984389` | `0.2297` |
| `bfloat8_b / HiFi2` | `28.43` | `90.1 W` (`0.32 TF/W`) | `22.71` | `55.8 W` (`0.41 TF/W`) | `0.983030` | `0.2439` |
| **`bfloat8_b / LoFi`** | **`30.80`** | **`79.7 W` (`0.39 TF/W`)** | **`25.23`** | **`54.0 W` (`0.47 TF/W`)** | `0.981704` | `0.2583` |
| `bfloat4_b / HiFi2` | `33.36` | `84.5 W` (`0.39 TF/W`) | `26.71` | `55.9 W` (`0.48 TF/W`) | `0.407295` | `0.9338` |
| `bfloat4_b / LoFi` | **`35.91`** | **`73.7 W` (`0.49 TF/W`)** | **`29.13`** | **`53.1 W` (`0.55 TF/W`)** | `0.407295` | `0.9338` |

- **Sweet Spots:**
  - High accuracy: **`bfloat16 / LoFi`** delivers higher speed, ~25% lower wattage on `e150`, and `PCC = 0.99963` vs FP32!
  - Best speed-accuracy-power trade-off: **`bfloat8_b / LoFi`** jumps to **`30.80 TFLOP/s` (`e150`)** and **`25.23 TFLOP/s` (`e75`)** (`0.47 TF/W` on `e75`) while retaining `PCC > 0.981`.
  - Raw peak: **`bfloat4_b / LoFi`** hits **`35.91 TFLOP/s`** on `e150` and **`0.55 TFLOP/s/W`** on `e75`, though 4-bit block quantization loses accuracy on uncalibrated Gaussian inputs (`PCC = 0.407`).
- **e75 Leads in Efficiency Across Every Single Format:** The `e75` beats the `e150` in `TFLOP/s per Watt` on all 8 configurations (`+13%` to `+31%`).

---

## Novel Experiment 04 — Silent Data Corruption (SDC) & Thermal Determinism Torture

**Script:** [`04_thermal_sdc_determinism.py`](04_thermal_sdc_determinism.py)  
**Workload:** Interleaves intense `2048×2048` heater GEMMs with a full FPU + SFPU transcendental MLP chain (`matmul → gelu → matmul → sin(y) + 0.1*exp(y)`) for 45 seconds per card, computing **SHA-256 over the raw `bfloat16` output bytes** at every checkpoint and comparing against the cold-start golden hash and FP32 reference.

![Thermal SDC & Determinism Torture](plots/04_thermal_sdc_determinism.png)

### Key Findings
- **Zero Silent Data Corruptions Across 5,945 Checkpoints & 47,560 Heater GEMMs:**
  - **e150:** `3,263` SHA-256 checkpoints + `26,104` heater GEMMs (`35.1 °C → 41.3 °C`) — **0 bit mismatches, 0 NaN/Inf** (`SHA-256 = 832c77c71a5144e9...`, `PCC = 0.999351`).
  - **e75:** `2,682` SHA-256 checkpoints + `21,456` heater GEMMs (`59.9 °C → 65.8 °C`) — **0 bit mismatches, 0 NaN/Inf** (`SHA-256 = 832c77c71a5144e9...`, `PCC = 0.999351`).
- **Cross-SKU Bit-Exact Determinism:** Both cards produced the **exact same SHA-256 hash (`832c77c71a5144e9...`)** bit-for-bit despite differing core grids (`12×9` vs `11×8`), clocks (`1202` vs `1000 MHz`), and a ~25 °C temperature spread — confirming rock-solid silicon health on both aging Grayskull boards.

---

## Novel Experiment 05 — Heterogeneous Dual-Card Pipeline & Asymmetric Load Balancing

**Script:** [`05_dual_card_heterogeneous_pipeline.py`](05_dual_card_heterogeneous_pipeline.py)  
**Workload:** Uses `ttnn.CreateDevices([0, 1])` to drive both cards simultaneously in two modes:
1. A **10-layer MLP pipeline** split `6 layers → 4 layers` across `e150 → e75` (matched) vs `e75 → e150` (inverted).
2. **Heterogeneous data-parallel scheduling** across 120 `2048×2048` `HiFi2` GEMMs comparing solo cards, naive `5:5` splitting, compute-matched `6:4` splitting (matching `(108×1202)/(88×1000) ≈ 1.48`), and over-skewed `7:3`.

![Heterogeneous Dual-Card Pipeline & Load Balancing](plots/05_dual_card_pipeline_coupling.png)

### Key Findings
- **Pipeline Handoff Overhead:** Because Grayskull e75/e150 cards have no chip-to-chip Ethernet links, inter-card tensor handoff crosses host RAM (`6.5–8.0 ms` per `1024×1536` activation handoff — ~34–42% of step time). Placing the heavier 6-layer stage on `e150` balances stage compute (`6.22 ms` vs `4.82 ms`) much better than inverted placement (`9.27 ms` vs `3.52 ms`).
- **Asymmetric Data-Parallel Scaling Peak at `6:4`:**
  - `e150` only (`10:0`): `22.35 TFLOP/s`
  - `e75` only (`0:10`): `17.76 TFLOP/s`
  - Naive `5:5` split: `33.38 TFLOP/s` (straggler-limited by `e75`)
  - **Proportional `6:4` split:** **`36.61 TFLOP/s`** (**+9.7% faster than naive `5:5`**, **1.64× faster than `e150` alone**, and **91.3% of the theoretical sum** of both heterogeneous cards!)
  - Over-skewed `7:3` split: `31.15 TFLOP/s` (straggler-limited by `e150`)

---

## Re-Running the Suite & Regenerating Plots

```bash
source ../env.sh

# Run individual experiments (or all sequentially)
python3 01_sustained_thermal_stress.py
python3 02_pcie_roofline_asymmetry.py
python3 03_precision_fidelity_pareto.py
python3 04_thermal_sdc_determinism.py
python3 05_dual_card_heterogeneous_pipeline.py

# Regenerate all 5 high-DPI PNG charts from data/
python3 plot_results.py
```
