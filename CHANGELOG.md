# Changelog

All notable changes to **tenstorrent-grayskull-build-env** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
