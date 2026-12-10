# Changelog

All notable changes to **tenstorrent-grayskull-build-env** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] — 2026-12-10

First stable release promoting the audited `v1.0.0-rc.3` build environment and 15-experiment dual-card Grayskull characterization suite, with two final Experiment 04 polish items.

### Changed
- **Experiment 04 (`04_thermal_sdc_determinism.py`):**
  - Updated `walking_exponents` row multiplier from `7` (which reduced mod `7` to column-only exponent variation on `x_walk`) to `3` (`(i_int * 3 + j_int * 13) % 7`, true 2D coprime exponent sweep across both rows and columns).
  - Re-ran Experiment 04 live on both cards and regenerated `plots/04_thermal_sdc_determinism.png`: `gaussian` (`832c77c71a5144e9`, `746` unique bf16 values), `checkerboard` (`cc3d3903f3778084`, `324` unique bf16 values), `walking_exponents` (`d4c48d295456c945`, `225` unique bf16 values) — bit-identical across `e150` and `e75`, with `0` bit mismatches and `0` NaN/Inf across `6,079` sustained checkpoints (`3,175` + `2,904`).
- **Documentation (`stress_tests/README.md`, `README.md`):**
  - Clarified that both `checkerboard` (constructive sign accumulation) and `walking_exponents` are bit-exact determinism/SDC checks rather than accuracy benchmarks.
  - Promoted `VERSION` and GitHub Release badge to stable **`v1.0.0`** (`63/63` `pytest` passing on clean tree).

---

## [1.0.0-rc.3] — 2026-12-10

Fix Experiment 04 second-stage `checkerboard` cancellation, upgrade full-MLP pattern diversity tests, and re-run Experiment 04 on live hardware.

### Fixed
- **Experiment 04 (`04_thermal_sdc_determinism.py`):**
  - Replaced the previous `checkerboard` pattern (whose identical rows cancelled to `0` across `w2`, collapsing the final output to constant `sin(0) + 0.1*exp(0) = 0.1` and matching the old degenerate `8d18c6fc33e3c1e0` hash) and low-variety `walking_exponents` pattern with 2D aperiodic, non-cancelling patterns verified through the full 2-stage MLP (`mlp_reference()`).
  - Recorded `output_unique_bf16` and `output_std` per pattern in `04_sdc_determinism_results.json`.
  - Re-ran Experiment 04 live on both cards: `gaussian` (`832c77c71a5144e9`, `746` unique bf16 values, `std = 0.550`), `checkerboard` (`cc3d3903f3778084`, `324` unique bf16 values, `std = 0.207`), `walking_exponents` (`19613d91774b7abd`, `199` unique bf16 values, `std = 0.037`) — all bit-identical across `e150` and `e75`, with `0` bit mismatches and `0` NaN/Inf across `5,824` sustained checkpoints (`3,237` + `2,587`).
- **Full-MLP Non-Degeneracy Assertions (`15_test_harness_units.py` — 63/63 passing):**
  - `test_sdc_alternating_pattern_is_nondegenerate` now runs the full 2-stage MLP at `n=64` and `n=256`, requiring non-zero `y` after `w2`, `>= 100` unique `bfloat16` outputs, `std > 1e-2`, pairwise-distinct hashes, and non-equality with the all-zeros pipeline hash.
  - `test_committed_04_patterns_are_nondegenerate` additionally rejects the known degenerate constant-`0.1` hash (`8d18c6fc33e3c1e0`) and requires `output_unique_bf16 >= 100` and `output_std > 1e-2` in committed JSON data.
- **Documentation Notes (`stress_tests/README.md`, `README.md`):**
  - Noted that `walking_exponents` is a determinism/exponent-range check rather than an accuracy benchmark, and noted normal ~2–3% run-to-run dual-card scaling variation across sessions (`95.8% → 92.8%` in Exp 01, `97.9% → 96.4%` in Exp 08) due to `e75` starting thermal state and TDP throttling.

---

## [1.0.0-rc.2] — 2026-12-10

Data-freshness, hardware re-validation, and claim-accuracy pass addressing all post-`v1.0.0-rc.1` review findings.

### Changed
- **Full Hardware Re-Run of All 9 Post-`audit2.md` Modified Scripts (`01`–`06`, `08`–`10`):**
  - Every committed dataset (`01`–`14`) is now strictly newer than or generated with its script's latest code commit.
  - **Experiment 04:** Re-run with non-degenerate `gaussian`, `checkerboard`, and `walking_exponents` patterns (`output_max_abs > 0`, pairwise-distinct SHA-256 digests identical across both SKUs; 5,570 checkpoints, 0 bit mismatches, 0 NaN/Inf).
  - **Experiments 05, 08, 09, 10:** Re-run with single-RNG repeat permutation and Experiment 09's single-thread-per-device host handoff (`6:4` DP split `36.96 TF/s` vs `5:5` `34.35 TF/s` `+7.6%`; `3:2` lockstep `32.88 TF/s` `96.4%` vs 2 threads `18.09 TF/s` `53.0%`; 2-thread overlapped pipeline `0.90–0.92×` serial).
  - **Experiments 01, 02, 03, 06:** Re-run on current code with regenerated plots `01`–`14`.
- **Stronger Harness Regression Tests (`15_test_harness_units.py` — 63/63 passing):**
  - Added `test_committed_data_not_older_than_script` parametrized over all 14 scripts (`01`–`14`) comparing each dataset's effective timestamp against its script's last commit.
  - Added `test_committed_04_patterns_are_nondegenerate` asserting non-zero outputs and pairwise-distinct, cross-card-matching SHA-256 hashes.
- **Calibrated Claims in `README.md`, `stress_tests/README.md`, and `plot_results.py`:**
  - **Experiment 13:** Clearly separated settled `e150` `+7.00 W` matched-temperature offset (`state_change_offset`) from unresolved `e75` (`no_temperature_overlap_cannot_separate`, `R² = 0.70` at `1.29 W/°C`), and removed the untested "until `CloseDevices()`" persistence claim.
  - **Experiment 14:** Reported exact trial counts (`dual_e75 n=0` `no_result_timeout` in 3/3 trials; `dual_e150 n=2` median `21.10 TF/s` + 1 `BrokenBarrierError`) and framed UMD/driver locking as an untested hypothesis rather than an observed fact.
  - Updated Plot 09 (`Overlapped (2-thread, 1/device)`) and Plot 14 (`Multi-Process (Exp 14: e75 timeout)`, `n=2/3`) labels to match exact code and data.

---

## [1.0.0-rc.1] — 2026-12-10

First release candidate providing a complete, reproducible legacy source-build environment and empirically audited 15-experiment characterization suite for end-of-life **Tenstorrent Grayskull (`e150` + `e75`)** PCIe accelerators on Ubuntu 22.04 LTS.

### Added

#### Build Environment & Legacy Stack Recovery
- **Pinned EOL Software Stack (`setup.sh`, `env.sh`):**
  - `tt-metal` / `ttnn` **`v0.55.0`** (`dc5def7e`, final release supporting Grayskull with `tt_llk_grayskull` and `tt-umd` submodules)
  - **SFPI `v6.0.0` Recovery Workaround:** Automated extraction of the authentic RISC-V GCC `12.2.0` (`-mcpu=tt-gs`, commit `0ede90d4`) toolchain from the archived `ttnn-0.55.0+any-cp38-cp38-linux_x86_64.whl` wheel after upstream purged pre-`7.15` SFPI GitHub release assets
  - **CMake Pre-Installed SFPI Guard (`patches/tt-metal-v0.55.0-sfpi-guard.patch`):** Allows offline incremental rebuilds without hitting the dead upstream `v6.0.0` URL
  - `tt-firmware` **`v80.17.0.0`**, `tt-kmd` **`ttkmd-1.33`**, `tt-smi` **`3.0.34`**, `tt-flash` **`3.4.3`**, `pyluwen` **`0.7.12`**
- **Hardware Verification (`verify_hardware.py`):** Live `ttnn` `128×128` `bfloat16` GEMM check across all detected Grayskull cards (`PCC >= 0.999889`) plus C++ `add_2_integers_in_compute` validation.
- **Session Documentation:** `01_session_summary.md`, `02_hardware_and_firmware_inventory.md`, `03_build_setup_and_versions.md`, and `04_verification_and_quickstart.md`.

#### Stress Test & Hardware Characterization Suite (`stress_tests/`)
- **Safety & Telemetry Harness (`telemetry.py`, `stress_common.py`, `run_all.sh`):**
  - Lock-free Linux kernel `hwmon` + `tt_aiclk` sampler with fail-closed 72.0 °C soft guard and always-on 75.0 °C hard cutoff on unwatched cards.
  - **GIL-Immune `ProcessTelemetryRecorder`:** Independent OS-process telemetry recorder and escalating `SIGINT → SIGKILL` thermal watchdog immune to Python GIL starvation during blocking `ttnn` C++ calls.
  - Strict live `sysfs ↔ ttnn` core-grid mapping validation, dirty-tree git provenance, and timestamped batch execution (`run_all.sh`).
- **14 Live Hardware Experiments + 14 Publication-Quality 180-DPI Plots (`stress_tests/plots/01`–`14`):**
  - `01` — Sustained thermal, power, AICLK, and 3:2 lockstep dual-card stress (`33.16 TF/s`, `95.8%` scaling)
  - `02` & `06` — Asymmetric PCIe roofline & `ROW_MAJOR` vs. `TILE_LAYOUT` isolation (`5.0×` H2D / `9.3×` D2H speedup exposing `2.8×` Gen4 ×16 vs. Gen3 ×4 asymmetry)
  - `03` & `07` — Precision × fidelity Pareto & output-dtype confound isolation (true FP32 reference; `bf4_b` output dtype drives `86%` error while `bf4_b` inputs + `bf16` output incur `10–17%`)
  - `04` — Thermal self-consistency & bit-exact SHA-256 FPU+SFPU torture (0 mismatches, 0 NaN/Inf, bit-identical across both SKUs)
  - `05`, `08`, `09` & `14` — Heterogeneous dual-card scaling verdict: `6:4` DP split (`36.67 TF/s`, `+8.9%` over `5:5`), Python GIL serialization (`53.0%` in 2 threads), multi-process UMD lock hang on Device 1, and `95.8%–97.9%` single-process `CreateDevices([0, 1])` async lockstep scaling
  - `10` & `13` — 3-state idle floor, clock-normalized/marginal efficiency, and definitive `+7.00 W` post-stress idle firmware state-change proof (`R² = 0.0076` against thermal leakage across matched 1 °C bins)
  - `11` — Large-N GEMM validation proving `33.44 TF/s` (`HiFi4`, `N=3072`) and `41.43 TF/s` (`LoFi`, `N=4096`) via strict data-dependent chains (`R² = 0.99999–1.00000`, `PCC >= 0.9983`)
  - `12` — Quantitative measurement of Python-thread telemetry GIL starvation (`0.0 Hz` during blocking C++ ops; up to `3.80 s` guard lag)
- **Peer-Review Audits & Unit Tests:**
  - Full resolution of all 26 items in `stress_tests/audit.md` and all 22 items in `stress_tests/audit2.md`.
  - `stress_tests/15_test_harness_units.py`: **48/48 passing** hardware-free `pytest` regression suite (`0` failures, `0` xfails).

#### Documentation, Branding & Release Readiness
- Custom hero logo (`assets/logo.png`).
- Comprehensive root `README.md` with GitHub repository badges, architecture diagram, full benchmark tables, embedded plots, troubleshooting guide, and release candidate metadata.
- Strict public-repository privacy audit (zero hostnames, usernames, board serial numbers, or credentials tracked in Git).
