# Tenstorrent Grayskull (e150 + e75) Stress Tests & Hardware Experiments

Empirical characterization of two end-of-life Tenstorrent **Grayskull** accelerators running side-by-side in the same Ubuntu 22.04 host (`tt-metal v0.55.0`, `TT-KMD 1.33`, `TT-Firmware 80.17.0.0`):

- **Device 0 — Grayskull e150 (`1e52:0003`):** `12×9` (108 worker cores), `1202 MHz` fmax, `170 W` TDP limit, `3700 MHz` DRAM, **PCIe Gen4 ×16** (`16.0 GT/s ×16` verified via sysfs)
- **Device 1 — Grayskull e75 (`1e52:0007`):** `11×8` (88 worker cores), `1000 MHz` fmax, `56 W` TDP limit, `3200 MHz` DRAM, **PCIe Gen3 ×4** (`8.0 GT/s ×4` negotiated on a `16.0 GT/s ×16`-capable card — slot-limited)

All telemetry is sampled lock-free from the Linux kernel's `tenstorrent` `hwmon` and sysfs interfaces (`temp1_input`, `power1_input`, `curr1_input`, `in0_input`, `tt_aiclk`) via [`telemetry.py`](telemetry.py), protected by a fail-closed thermal guard at **72.0 °C** (always-on **75.0 °C** hard cutoff on unwatched cards; hardware throttle `75 °C`, trip `83 °C`). Every script verifies live `sysfs ↔ ttnn` core-grid mapping before running.

> **Audit & Freshness Trail:** This suite went through two rigorous peer-review passes ([`audit.md`](audit.md) and [`audit2.md`](audit2.md)) plus a follow-up data-freshness and claim-accuracy review. Every experiment (`01`–`14`) has been re-run on live hardware after its latest code commit, and all invariants — including per-script data freshness and non-degenerate Experiment 04 pattern hashes — are enforced by a 63-test hardware-free `pytest` regression suite ([`15_test_harness_units.py`](15_test_harness_units.py) — **63/63 passing**).

---

## Experiment 01 — Sustained Thermal, Power & Lockstep Dual-Card Stress

**Script:** [`01_sustained_thermal_stress.py`](01_sustained_thermal_stress.py)  
**Workload:** `2048×2048` `bfloat16` `HiFi4` GEMMs (common seed, program cache enabled) across cleanly separated pre-open idle (250 MHz), `device_init`, post-open idle (1202/1000 MHz), 60s `e150` solo, 20s cooldown, 60s `e75` solo, 20s cooldown, 60s **3:2 lockstep dual-card**, and 25s cooldown.

![Sustained Thermal, Power & Compute Stress Timeline](plots/01_thermal_power_throughput_timeline.png)

| Phase | Card | GEMMs | Sustained TFLOP/s | Avg / Peak Power | Peak Temp | AICLK (min–max, avg) |
|---|---|---:|---:|---:|---:|---|
| `baseline_idle_pre_open` (10s) | e150 / e75 | — | — | `16.0 W` / `19.4 W` | `32.6 °C` / `54.1 °C` | `250 MHz` / `250 MHz` |
| `idle_post_open` (10s) | e150 / e75 | — | — | `44.0 W` / `29.0 W` | `34.8 °C` / `54.0 °C` | `1202 MHz` / `1000 MHz` |
| `e150_solo_stress` (60s) | **e150** | 72,688 | **20.81 TF/s** | `110.1 W` / `113.0 W` | `46.9 °C` | `1202 MHz` (locked) |
| `e75_solo_stress` (60s) | **e75** | 46,640 | **13.35 TF/s** | `56.2 W` / `60.0 W` | `66.1 °C` | `546–753 MHz` (avg `635 MHz`) |
| `dual_simultaneous` (60s, lockstep 3:2) | **e150 + e75** | 66,465 + 44,310 | **31.72 TF/s** (`19.03 + 12.69`) | `104.9 W` + `55.8 W` | `46.1 °C` / `69.4 °C` | `1202 MHz` / `523–1000 MHz` (avg `621 MHz`) |
| `final_cooldown` (25s) | e150 / e75 | — | — | `54.1 W` / `42.1 W` | `44.0 °C` / `68.8 °C` | `1202 MHz` / `1000 MHz` |

- **92.8% Lockstep Scaling (Sustained 60s):** `31.72 / (20.81 + 13.35) = 92.8%` under single-thread `3:2` lockstep dispatch (`96.4%` in Experiment 08's shorter 15s cooled-start windows). *(Run-to-run scaling varies by ~2–3 percentage points — e.g., `95.8%` vs. `92.8%` in Exp 01 and `97.9%` vs. `96.4%` in Exp 08 across separate sessions — reflecting normal `e75` starting-temperature and 56 W TDP-throttling variance.)*
- **Power-Capped e75 vs Unthrottled e150:** The `e150` stays locked at `1202 MHz` (`~110 W`, `46.9 °C` peak), while every sustained `e75` number is power-capped at `~56 W` (`621–635 MHz` average AICLK, `69.4 °C` peak).
- **Post-Stress Idle Elevation:** Both cards idle notably higher after stress (`54.1 W` vs `44.0 W` on `e150`; `42.1 W` vs `29.0 W` on `e75`) — investigated directly in Experiments 10 and 13.

---

## Experiment 02 & Experiment 06 — Asymmetric PCIe Roofline & Layout Isolation

**Scripts:** [`02_pcie_roofline_asymmetry.py`](02_pcie_roofline_asymmetry.py) · [`06_pcie_layout_isolation.py`](06_pcie_layout_isolation.py)

![Asymmetric PCIe Roofline](plots/02_pcie_roofline_asymmetry.png)
![PCIe Layout Isolation](plots/06_pcie_layout_isolation.png)

- **Host Tilization Bottleneck Confirmed (Exp 06):** Stripping away `TILE_LAYOUT` host swizzling (`ROW_MAJOR` vs `TILE`, 7 repeats) boosts `e150` H2D **`4.8×`–`5.2×`** (`2.78` vs `0.58 GB/s` at `N=2048`; `2.78` vs `0.53 GB/s` at `N=4096`) and D2H **`9.5×`** (`7.76` vs `0.82 GB/s` at `N=1024`).
- **True PCIe Slot Asymmetry Exposed:** With `ROW_MAJOR`, the `e150` (`Gen4 ×16`) reaches `2.78 GB/s` H2D vs `0.98 GB/s` on the slot-limited `e75` (`Gen3 ×4`) — a **`2.8×`** gap matching the narrower PCIe slot.
- **No Single-GEMM Crossover up to `N=4096`:** Even using best-layout transfers and batched compute (`16 GEMMs/sync`), transfer time remains **`8.7–16.1×`** compute time on `e150` and **`9.3–22.6×`** on `e75`. *(The `>30 TF/s` large-`N` `e150` readings are independently validated in Experiment 11 below.)*

---

## Experiment 03 & Experiment 07 — Precision × Fidelity Pareto & Accuracy Confound Isolation

**Scripts:** [`03_precision_fidelity_pareto.py`](03_precision_fidelity_pareto.py) · [`07_accuracy_confound_isolation.py`](07_accuracy_confound_isolation.py)

![Precision x Fidelity Pareto](plots/03_precision_fidelity_pareto.png)
![Accuracy Confound Isolation](plots/07_accuracy_confound_isolation.png)

- **Output Dtype Dominates `bfloat4_b` Error (Exp 07):** Decoupling input vs output dtypes across `N=1024` and `N=2048` with a true FP32 reference (`ref_orig`) confirmed that `bf4_b` **inputs** with `bf16` **output** incur only `10–17%` relative L2 error (`~3%` vs quantized inputs), whereas `bf4_b` **output** alone causes `86%` error (`PCC ~ 0.41`). Use `bf16`/`bf8_b` outputs when using `bf4_b` weights!
- **Non-Monotonic Fidelity & No-Op Flags (Exp 07):** With `bf16` in/out, `HiFi2` (`2.25%` at `N=1024`, `3.32%` at `N=2048`) consistently beats `HiFi4` (`3.36%` / `5.41%`) and `LoFi` (`3.56%`) even against device-quantized inputs (indicating accumulation/packing differences in `tt-metal v0.55.0`), while `math_approx_mode` has zero effect and `fp32_dest_acc_en` is unsupported on Grayskull.

---

## Experiment 04 — Thermal Self-Consistency & Bit-Exact SHA-256 Torture

**Script:** [`04_thermal_sdc_determinism.py`](04_thermal_sdc_determinism.py)

![Thermal SDC & Determinism Torture](plots/04_thermal_sdc_determinism.png)

- **Non-Degenerate High-Variety Patterns Verified Across Full 2-Stage MLP:** Re-run with three spatially rich, non-cancelling patterns whose final outputs (`sin(gelu(x @ w1) @ w2) + 0.1 * exp(...)`) each produce hundreds of distinct `bfloat16` values and pairwise-distinct SHA-256 digests matching **bit-for-bit across both SKUs** (`0` NaN/Inf):
  - `gaussian`: `832c77c71a5144e9` (`746` unique bf16 values, `max_abs = 2.016`, `std = 0.550`)
  - `checkerboard` (2D `(-1)^(i+j)` + aperiodic ramps + non-cancelling `w2`; intended for bit-exact determinism/SDC checking, not accuracy, as constructive sign matching in `x` and `w1` gives `max_abs_diff_vs_fp32 = 0.163` vs. `max_abs = 0.465`): `cc3d3903f3778084` (`324` unique bf16 values, `max_abs = 0.465`, `std = 0.207`)
  - `walking_exponents` (2D coprime `2^-6..2^0` exponent-band check — intended for determinism across exponent ranges, not as an accuracy benchmark): `d4c48d295456c945` (`225` unique bf16 values, `max_abs = 0.373`, `std = 0.038`)
- **Sustained Heater Checkpoints:** Across **3,175 checkpoints** on `e150` (`31.0 → 40.4 °C`, `25,400` heater GEMMs) and **2,904 checkpoints** on `e75` (`44.5 → 56.6 °C`, `23,232` heater GEMMs): **0 bit mismatches and 0 NaN/Inf events**.
- *(Caveat from `audit2.md`: this is a thermal self-consistency check on warm-started silicon, rather than an ambient cold-boot-to-max-temp sweep.)*

---

## Experiment 05, 08 & 09 — Dual-Card Scaling, GIL Serialization & Overlapped Pipelining

**Scripts:** [`05_dual_card_heterogeneous_pipeline.py`](05_dual_card_heterogeneous_pipeline.py) · [`08_free_running_dual_scaling.py`](08_free_running_dual_scaling.py) · [`09_overlapped_pipeline.py`](09_overlapped_pipeline.py)

![Serial Pipeline & DP Splits](plots/05_dual_card_pipeline_coupling.png)
![Free-Running Threaded vs Lockstep Dual Scaling](plots/08_free_running_dual_scaling.png)
![Overlapped Micro-Batch Pipeline](plots/09_overlapped_pipeline.png)

- **Multi-Repeat Asymmetric DP Optimum Confirmed (Exp 05, 3 × 4s windows, single-RNG permutation):** Solo medians are `22.40 TF/s` (`e150`, stdev `0.038`) and `17.20 TF/s` (`e75`, stdev `0.178`, empirical ratio `1.30×`). Proportional `6:4` dispatch reaches **`36.96 TF/s`** (min `36.62`, max `37.29`, stdev `0.276`) vs **`34.35 TF/s`** naive `5:5` (**+7.6%**, well outside variance) and `31.34 TF/s` skewed `7:3`.
- **Single-Interpreter Python Threading Serializes Both Cards (Exp 08 & 09, re-run post-`audit2.md`):**
  - In Exp 08, single-thread `3:2` async lockstep achieved **`32.88 TF/s` (`96.4%` scaling vs `34.12 TF/s` solo sum)**, whereas two free-running Python threads dropped to **`18.09 TF/s` (`53.0%`)** due to Python GIL contention inside `ttnn` C++ calls.
  - In Exp 09 (with thread-safe 1-thread-per-device host handoff), clean resident compute (`e150 6L = 2.37 ms`, `e75 4L = 2.35 ms`) was dwarfed by host I/O (`H2D = 4.57–5.90 ms`, `D2H = 2.41–2.60 ms`), and 2-thread "overlapped" execution was **slower than serial (`0.90–0.92×`)** across all 6 splits (e.g., `e150_6L→e75_4L`: `50.05` overlapped vs `54.13` serial micro-batches/s, **`0.92×`**) due to GIL contention and thread handoff overhead. Process-level dual scaling is tested next in Experiment 14.

---

## Experiment 10 — 3-State Idle Floor, Marginal Power & Clock-Normalized Efficiency

**Script:** [`10_idle_floor_and_marginal_efficiency.py`](10_idle_floor_and_marginal_efficiency.py)

![Idle Floor & Marginal Efficiency](plots/10_idle_floor_and_marginal_efficiency.png)

- **3-State Idle Floors (re-run post-`audit2.md`):**
  - `e150`: `16.0 W` (pre-open @ 250 MHz, `32.6 °C`) → `44.0 W` (post-open @ 1202 MHz, `35.3 °C`) → `52.0 W` (post-stress @ 1202 MHz, `36.1 °C`) — a **+8.0 W** step at nearly identical temperature.
  - `e75`: `20.0 W` (pre-open @ 250 MHz, `56.2 °C`) → `29.0 W` (post-open @ 1000 MHz, `56.5 °C`) → `39.5 W` (post-stress @ 1000 MHz, `62.9 °C`).
- **Clock-Normalized & Marginal Efficiency (3 × 10s windows, single-RNG permutation, `math_approx_mode=False`):**
  - At `bfloat4_b / LoFi`, `e150` hits **`39.38 TF/s`** (`1202 MHz`, `32.8 TF/GHz`, `0.513` board TF/W, `1.200` marginal TF/W) and `e75` hits **`32.84 TF/s`** (`980 MHz`, `33.5 TF/GHz`, `0.596` board TF/W, `1.259` marginal TF/W).
  - At `bfloat16 / HiFi4`, `e75` throttles to `623 MHz` (`13.26 TF/s`) while achieving `21.3 TF/GHz` vs `e150`'s `17.5 TF/GHz` at `1202 MHz` (`21.04 TF/s`) — consistent with higher DRAM-to-AICLK ratio when `e75` clocks down.

---

## Audit-2 Validation Experiments (11–15)

### Experiment 11 — Large-N GEMM Timing Validation (`>30–41 TFLOP/s` Verified Real)

**Script:** [`11_gemm_timing_validation.py`](11_gemm_timing_validation.py)  
**Question (`audit2.md` #1):** Were the `>30 TFLOP/s` `e150` readings at `N >= 3072` timing artifacts, async elision, or genuine silicon compute?

![Large-N GEMM Timing Validation](plots/11_gemm_timing_validation.png)

| Card | Fidelity | N | Output PCC vs FP32 | Linear Fit `R²` | Slope TF/s | Batch-16 TF/s | Dependent Chain TF/s |
|---|---|---:|---:|---:|---:|---:|---:|
| **e150** | `HiFi4` | 2048 | `0.9993` | `1.00000` | `21.28` | `21.24` | `20.74` |
| **e150** | `HiFi4` | 3072 | `0.9988` | `0.99999` | **`33.65`** | **`33.45`** | **`33.44`** |
| **e150** | `HiFi4` | 4096 | `0.9983` | `1.00000` | **`30.49`** | **`30.45`** | **`30.43`** |
| **e150** | `LoFi` | 4096 | `0.9993` | `1.00000` | **`41.61`** | **`41.57`** | **`41.43`** |
| **e75** | `HiFi4` | 4096 | `0.9983` | `0.99985` | `15.20` | `15.61` | `14.72` |
| **e75** | `LoFi` | 4096 | `0.9993` | `0.99999` | **`27.13`** | **`27.19`** | **`27.39`** |

- **Verdict — 100% Real Silicon Compute:** Across `k = 4, 8, 16, 32` GEMMs, wall time scales linearly with **`R² = 0.99999–1.00000`**, outputs match FP32 (`PCC >= 0.9983`), and even a strict data-dependent chain (`c_{i+1} = c_i @ b`, impossible to elide or overlap) reproduces `33.44 TF/s` (`HiFi4`, `N=3072`) and `41.43 TF/s` (`LoFi`, `N=4096`) to within **0.5%** of slope and batch-16 timings. The `readback` fence sits above `sync` by a constant D2H+untilize offset (`+12–48 ms` for 8–32 MB), confirming `synchronize_device` is genuinely waiting for completion.

---

### Experiment 12 — Python-Thread Telemetry GIL Starvation & Guard Latency

**Script:** [`12_telemetry_gil_starvation.py`](12_telemetry_gil_starvation.py)

![Telemetry GIL Starvation & Guard Latency](plots/12_telemetry_gil_starvation.png)

- **GIL Starvation Quantified:** While `idle_sleep_5s` samples cleanly at **`4.00 Hz`** (`max_gap = 0.251 s`), `create_devices` (`1.40 s`), `first_call_compile`, `h2d_8192`, `d2h_8192`, and `one_long_sync` all starve the Python telemetry thread to **`0.0 Hz`** for their entire duration, and `matmul_burst_4s` drops to **`0.50 Hz`** (`max_gap = 1.564 s`).
- **Guard Blindness:** Lowering the soft limit in-flight confirmed `0.20 s` total latency at idle vs **`3.15 s`** during `h2d_8192` and **`3.80 s`** during `long_sync` — 100% attributable to sampler-side GIL blindness (`detection = 3.804 s`, `reaction = 0.000 s`).
- **Fix Implemented:** Added [`ProcessTelemetryRecorder`](telemetry.py) (`use_process=True` in `make_recorder()`), running hwmon polling and an escalating `SIGINT → SIGKILL` watchdog in an independent OS process immune to parent GIL starvation.

---

### Experiment 13 — Idle Power Floor: Thermal Leakage vs State Hysteresis

**Script:** [`13_idle_floor_hysteresis.py`](13_idle_floor_hysteresis.py)

![Idle Power Floor Hysteresis](plots/13_idle_floor_hysteresis.png)

- **`e150` Settled (`state_change_offset`):** Across four overlapping 1 °C bins (`35, 36, 37, 38 °C`) on the `e150` — with identical `Vcore = 0.86 V` and `AICLK = 1202 MHz` — pre-stress idle draws **`45.0 W`** while post-stress idle draws **`52.0 W`** (`equal_T_delta = +7.00 W` in every bin, linear thermal-leakage fit `R² = 0.0076`). This confirms a persistent post-stress active-idle state offset on `e150` across the cooldown window while the device stays open. *(Note: Exp 13 does not close and reopen the device, so whether `CloseDevices()` resets the offset was not directly tested here.)*
- **`e75` Unresolved (`no_temperature_overlap_cannot_separate`):** On the `e75`, pre-stress idle (`28.0 W` at `54.3–56.1 °C`) and post-stress cooldown (`38.6 W` at `57.5–65.4 °C`, both at `0.76 V`, `1000 MHz`) did **not** overlap in temperature, and a linear temperature fit accounts for **`R² = 0.70` at `1.29 W/°C`**. Thermal leakage may therefore explain much of the `e75` rise; separating temperature from state offset on `e75` would require a longer cooldown back below `56 °C`.

---

### Experiment 14 — Multi-Process Dual-Card Scaling vs Threads & Lockstep

**Script:** [`14_multiprocess_dual_scaling.py`](14_multiprocess_dual_scaling.py)

![Multi-Process vs Lockstep vs Threads Dual Scaling](plots/14_multiprocess_dual_scaling.png)

- **Solo Child Processes:** Clean & reproducible (`solo_e150 = 21.12 TF/s`, `n=3`, stdev `0.05`; `solo_e75 = 14.13 TF/s`, `n=3`, stdev `0.17`).
- **Concurrent Multi-Process Failure Observed:** Across 3 concurrent dual-process trials (each child opening its own device via `ttnn.open_device(dev_id)`), **`e75` timed out (`no_result_timeout`, hung child PID) in all 3 trials (`dual_e75 n=0`)**. On the `e150` side, **`e150` completed in 2 of the 3 trials (`dual_e150 n=2`, median `21.10 TF/s`)** and failed with `BrokenBarrierError` in trial 2 when `e75` failed to reach the start barrier. *(The experiment records only `no_result_timeout` and hung child PIDs; process-level device-discovery/locking contention in `tt-metal v0.55.0`'s UMD/driver layer is a plausible hypothesis, not directly traced here.)*
- **Observed Dual-Card Scaling Comparison on `tt-metal v0.55.0`:**
  - **2 separate OS processes (`Exp 14`):** `e75` timed out in 3/3 dual trials (`dual_e75 n=0`, `dual_e150 n=2`).
  - **2 Python threads in 1 process (`Exp 08`):** Safe, but GIL-serialized to **`53.0%` scaling (`18.09 TF/s`)**.
  - **Single process + `CreateDevices([0, 1])` + async lockstep dispatch (`Exp 01`, `05`, `08`):** **`92.8%–96.4%` dual-card scaling (`31.72–32.88 TF/s` HiFi4, `36.96 TF/s` HiFi2 at 6:4 split)**.

---

### Experiment 15 — Hardware-Free Unit & Regression Test Suite (`pytest`)

**Script:** [`15_test_harness_units.py`](15_test_harness_units.py)

- **63/63 passing** (`0` failures, `0` xfails) covering fail-closed telemetry startup & runtime streak trips, always-on hard thermal limits on unwatched cards, numerical device sorting, strict sysfs↔core-grid mapping validation, honest provenance & dirty-tree hashing, `wait_until_below` reached flags, single-RNG repeat permutation lints, non-degenerate Experiment 04 pattern hash distinctness, per-script data freshness across all 14 hardware experiments (`01`–`14`), schema integrity, and end-to-end plot rendering.

---

## Running the Suite

```bash
source ../env.sh

# Fast CPU-only harness verification (63 tests, ~4 s)
python3 -m pytest 15_test_harness_units.py -v

# Full hardware suite (01-14) + all 14 plots + timestamped log
./run_all.sh
```
