# Tenstorrent Grayskull (e150 + e75) Stress Tests & Hardware Experiments

Empirical characterization of two end-of-life Tenstorrent **Grayskull** accelerators running side-by-side in the same Ubuntu 22.04 host (`tt-metal v0.55.0`, `TT-KMD 1.33`, `TT-Firmware 80.17.0.0`):

- **Device 0 — Grayskull e150 (`1e52:0003`):** `12×9` (108 worker cores), `1202 MHz` fmax, `170 W` TDP limit, `3700 MHz` DRAM, **PCIe Gen4 ×16** (`16.0 GT/s ×16` verified via sysfs)
- **Device 1 — Grayskull e75 (`1e52:0007`):** `11×8` (88 worker cores), `1000 MHz` fmax, `56 W` TDP limit, `3200 MHz` DRAM, **PCIe Gen3 ×4** (`8.0 GT/s ×4` negotiated on a `16.0 GT/s ×16`-capable card — slot-limited)

All telemetry is sampled lock-free from the Linux kernel's `tenstorrent` `hwmon` and sysfs interfaces (`temp1_input`, `power1_input`, `curr1_input`, `in0_input`, `tt_aiclk`) via [`telemetry.py`](telemetry.py), protected by a fail-closed thermal guard at **72.0 °C** (hardware throttle `75 °C`, trip `83 °C`). Every script verifies live `sysfs ↔ ttnn` core-grid mapping before running.

> **Audit Trail:** All results below reflect the **Audit-1 hardened re-run** of Experiments `01`–`05` plus the five Audit-1 follow-up experiments `06`–`10` (see [`audit.md`](audit.md)). A second peer-review pass ([`audit2.md`](audit2.md)) is also tracked in this folder and its targeted validation experiments (`11`–`15`) follow immediately.

---

## Experiment 01 — Sustained Thermal, Power & Lockstep Dual-Card Stress

**Script:** [`01_sustained_thermal_stress.py`](01_sustained_thermal_stress.py)  
**Workload:** `2048×2048` `bfloat16` `HiFi4` GEMMs (common seed, program cache enabled) across cleanly separated pre-open idle (250 MHz), `device_init`, post-open idle (1202/1000 MHz), 60s `e150` solo, 20s cooldown, 60s `e75` solo, 20s cooldown, 60s **3:2 lockstep dual-card**, and 25s cooldown.

![Sustained Thermal, Power & Compute Stress Timeline](plots/01_thermal_power_throughput_timeline.png)

| Phase | Card | GEMMs | Sustained TFLOP/s | Avg / Peak Power | Peak Temp | AICLK (min–max, avg) |
|---|---|---:|---:|---:|---:|---|
| `baseline_idle_pre_open` (10s) | e150 / e75 | — | — | `15.0 W` / `16.0 W` | `29.6 °C` / `38.9 °C` | `250 MHz` / `250 MHz` |
| `idle_post_open` (10s) | e150 / e75 | — | — | `43.0 W` / `25.0 W` | `33.0 °C` / `40.6 °C` | `1202 MHz` / `1000 MHz` |
| `e150_solo_stress` (60s) | **e150** | 72,948 | **20.89 TF/s** | `109.5 W` / `112.0 W` | `46.0 °C` | `1202 MHz` (locked) |
| `e75_solo_stress` (60s) | **e75** | 48,000 | **13.74 TF/s** | `56.1 W` / `60.0 W` | `60.8 °C` | `582–1000 MHz` (avg `668 MHz`) |
| `dual_simultaneous` (60s, lockstep 3:2) | **e150 + e75** | 69,483 + 46,322 | **33.16 TF/s** (`19.90 + 13.26`) | `106.7 W` + `56.0 W` | `45.4 °C` / `67.0 °C` | `1202 MHz` / `568–1000 MHz` (avg `664 MHz`) |
| `final_cooldown` (25s) | e150 / e75 | — | — | `53.6 W` / `40.8 W` | `43.1 °C` / `66.1 °C` | `1202 MHz` / `1000 MHz` |

- **95.8% Lockstep Scaling:** `33.16 / (20.89 + 13.74) = 95.8%` under single-thread `3:2` lockstep dispatch (see Experiment 08 for threaded vs lockstep comparison).
- **Power-Capped e75 vs Unthrottled e150:** The `e150` stays locked at `1202 MHz` (`~110 W`, `46 °C` peak), while every sustained `e75` number is power-capped at `~56 W` (`~665 MHz` average AICLK, `67.0 °C` peak).
- **Post-Stress Idle Elevation:** Both cards idle notably higher after stress (`53.6 W` vs `43.0 W` on `e150`; `40.8 W` vs `25.0 W` on `e75`) — investigated directly in Experiment 10 and Audit-2 Experiment 13.

---

## Experiment 02 & Experiment 06 — Asymmetric PCIe Roofline & Layout Isolation

**Scripts:** [`02_pcie_roofline_asymmetry.py`](02_pcie_roofline_asymmetry.py) · [`06_pcie_layout_isolation.py`](06_pcie_layout_isolation.py)

![Asymmetric PCIe Roofline](plots/02_pcie_roofline_asymmetry.png)
![PCIe Layout Isolation](plots/06_pcie_layout_isolation.png)

- **Host Tilization Bottleneck Confirmed (Exp 06):** Stripping away `TILE_LAYOUT` host swizzling (`ROW_MAJOR` vs `TILE`, 7 repeats) boosts `e150` H2D **5.0×** (`2.79` vs `0.56 GB/s` at `N=2048`) and D2H **9.3×** (`7.64` vs `0.82 GB/s` at `N=1024`).
- **True PCIe Slot Asymmetry Exposed:** With `ROW_MAJOR`, the `e150` (`Gen4 ×16`) reaches `2.79 GB/s` H2D vs `0.98 GB/s` on the slot-limited `e75` (`Gen3 ×4`) — a **2.8×** gap matching the narrower PCIe slot.
- **No Single-GEMM Crossover up to `N=4096`:** Even using best-layout transfers and batched compute (`16 GEMMs/sync`), transfer time remains **`9.5–15.1×`** compute time on `e150` and **`13.2–23.1×`** on `e75`. *(Note: Batched `e150` readings above `30 TF/s` at `N >= 3072` in `02`/`06` are flagged by `audit2.md` #1 for direct validation in Experiment 11 before being cited as sustained compute.)*

---

## Experiment 03 & Experiment 07 — Precision × Fidelity Pareto & Accuracy Confound Isolation

**Scripts:** [`03_precision_fidelity_pareto.py`](03_precision_fidelity_pareto.py) · [`07_accuracy_confound_isolation.py`](07_accuracy_confound_isolation.py)

![Precision x Fidelity Pareto](plots/03_precision_fidelity_pareto.png)
![Accuracy Confound Isolation](plots/07_accuracy_confound_isolation.png)

- **Output Dtype Dominates `bfloat4_b` Error (Exp 07):** Decoupling input vs output dtypes at `N=1024` showed that `bf4_b` **inputs** with `bf16` **output** incur only `16.6%` relative L2 error (`3.2%` vs quantized inputs), whereas `bf4_b` **output** alone causes `86%` error (`PCC ~ 0.41`). Use `bf16`/`bf8_b` outputs when using `bf4_b` weights!
- **Non-Monotonic Fidelity & No-Op `math_approx_mode` (Exp 07):** With `bf16` in/out at `N=1024` (identical on both cards), rel-L2 is `HiFi4 = 3.36%`, `HiFi2 = 2.25%`, `LoFi = 3.56%`, and `math_approx_mode` (`True` vs `False`) produces zero change. `fp32_dest_acc_en` is also a no-op on Grayskull hardware.

---

## Experiment 04 — Thermal Self-Consistency & Bit-Exact SHA-256 Torture

**Script:** [`04_thermal_sdc_determinism.py`](04_thermal_sdc_determinism.py)

![Thermal SDC & Determinism Torture](plots/04_thermal_sdc_determinism.png)

- Both cards ran 45 seconds of continuous `2048×2048` heater GEMMs interleaved with an FPU+SFPU transcendental MLP chain (`matmul → gelu → matmul → sin + 0.1*exp`) with an exact unclamped FP32 reference: **0 bit mismatches and 0 NaN/Inf** across thousands of SHA-256 checkpoints, with **bit-identical SHA-256 hashes across both SKUs**.
- *(Caveat from `audit2.md`: this is a thermal self-consistency check on warm-started silicon, and the `e75` begins near its ~58–60 °C post-open equilibrium rather than ambient cold.)*

---

## Experiment 05, 08 & 09 — Dual-Card Scaling, GIL Serialization & Overlapped Pipelining

**Scripts:** [`05_dual_card_heterogeneous_pipeline.py`](05_dual_card_heterogeneous_pipeline.py) · [`08_free_running_dual_scaling.py`](08_free_running_dual_scaling.py) · [`09_overlapped_pipeline.py`](09_overlapped_pipeline.py)

![Serial Pipeline & DP Splits](plots/05_dual_card_pipeline_coupling.png)
![Free-Running Threaded vs Lockstep Dual Scaling](plots/08_free_running_dual_scaling.png)
![Overlapped Micro-Batch Pipeline](plots/09_overlapped_pipeline.png)

- **Multi-Repeat Asymmetric DP Optimum Confirmed (Exp 05, 3 × 4s windows):** Solo medians are `22.47 TF/s` (`e150`, stdev `0.07`) and `17.21 TF/s` (`e75`, stdev `0.11`, empirical ratio `1.31×`). Proportional `6:4` dispatch reaches **`36.67 TF/s`** (min `36.41`, max `36.76`) vs **`33.66 TF/s`** naive `5:5` (**+8.9%**, well outside variance) and `31.54 TF/s` skewed `7:3`.
- **Single-Interpreter Python Threading Serializes Both Cards (Exp 08 & 09):**
  - In Exp 08, single-thread `3:2` async lockstep achieved **`33.77 TF/s` (`97.9%` scaling vs `34.48 TF/s` solo sum)**, whereas two free-running Python threads dropped to **`18.28 TF/s` (`53.0%`)** due to Python GIL contention inside `ttnn` C++ calls!
  - In Exp 09, clean resident compute (`e150 6L = 2.38 ms`, `e75 4L = 2.34 ms`) was dwarfed by host I/O (`H2D = 4.65–5.90 ms`, `D2H = 2.27–2.41 ms`), and 3-thread "overlapped" execution gave **1.00× (zero speedup)** over serial (`52.8` vs `52.7 micro-batches/s`) for the same GIL reason. True process-level dual scaling is tested next in Experiment 14.

---

## Experiment 10 — 3-State Idle Floor, Marginal Power & Clock-Normalized Efficiency

**Script:** [`10_idle_floor_and_marginal_efficiency.py`](10_idle_floor_and_marginal_efficiency.py)

![Idle Floor & Marginal Efficiency](plots/10_idle_floor_and_marginal_efficiency.png)

- **3-State Idle Floors:**
  - `e150`: `16.0 W` (pre-open @ 250 MHz) → `44.0 W` (post-open @ 1202 MHz, `36.2 °C`) → `52.0 W` (post-stress @ 1202 MHz, `36.4 °C`) — a **+8.0 W** offset at essentially identical temperature!
  - `e75`: `20.1 W` (pre-open @ 250 MHz) → `29.0 W` (post-open @ 1000 MHz, `56.6 °C`) → `38.5 W` (post-stress @ 1000 MHz, `60.1 °C`).
- **Clock-Normalized & Marginal Efficiency (3 × 10s windows, `math_approx_mode=False`):**
  - At `bfloat4_b / LoFi`, `e150` hits **`39.57 TF/s`** (`1202 MHz`, `32.9 TF/GHz`, `0.514` board TF/W, `1.199` marginal TF/W) and `e75` hits **`32.90 TF/s`** (`987 MHz`, `33.3 TF/GHz`, `0.605` board TF/W, `1.296` marginal TF/W).
  - At `bfloat16 / HiFi4`, `e75` throttles to `646 MHz` (`13.55 TF/s`) while achieving `21.0 TF/GHz` vs `e150`'s `17.5 TF/GHz` at `1202 MHz` (`21.05 TF/s`) — consistent with higher DRAM-to-AICLK ratio when `e75` clocks down.

---

## Running the Suite

```bash
source ../env.sh
./run_all.sh
```
