<div align="center">

<img src="assets/logo.png" alt="Tenstorrent Grayskull e150 · e75 Legacy Build & Benchmark Suite" width="900" />

# Tenstorrent Grayskull (`e150` + `e75`) Legacy Build & Benchmark Suite

**Reproducible source-build environment, upstream SFPI `v6.0.0` recovery workaround, dual-card verification tooling, and a peer-reviewed 15-experiment silicon characterization suite for end-of-life Tenstorrent Grayskull accelerators on Ubuntu 22.04 LTS.**

[![Release](https://img.shields.io/github/v/release/danindiana/tenstorrent-grayskull-build-env?style=for-the-badge&logo=github&label=Release&color=00E5FF)](https://github.com/danindiana/tenstorrent-grayskull-build-env/releases)
[![Last Commit](https://img.shields.io/github/last-commit/danindiana/tenstorrent-grayskull-build-env?style=for-the-badge&logo=git&color=FF7A18)](https://github.com/danindiana/tenstorrent-grayskull-build-env/commits/main)
[![Repo Size](https://img.shields.io/github/repo-size/danindiana/tenstorrent-grayskull-build-env?style=for-the-badge&logo=files&color=6E40C9)](https://github.com/danindiana/tenstorrent-grayskull-build-env)
[![Stars](https://img.shields.io/github/stars/danindiana/tenstorrent-grayskull-build-env?style=for-the-badge&logo=github&color=F59E0B)](https://github.com/danindiana/tenstorrent-grayskull-build-env/stargazers)
[![Issues](https://img.shields.io/github/issues/danindiana/tenstorrent-grayskull-build-env?style=for-the-badge&color=38BDF8)](https://github.com/danindiana/tenstorrent-grayskull-build-env/issues)

[![TT-Metal](https://img.shields.io/badge/TT--Metal-v0.55.0-00B4D8?style=flat-square&logo=cplusplus&logoColor=white)](03_build_setup_and_versions.md)
[![SFPI](https://img.shields.io/badge/SFPI-v6.0.0%20(Recovered)-F97316?style=flat-square&logo=riscv&logoColor=white)](patches/tt-metal-v0.55.0-sfpi-guard.patch)
[![TT-Firmware](https://img.shields.io/badge/TT--Firmware-80.17.0.0-10B981?style=flat-square)](02_hardware_and_firmware_inventory.md)
[![TT-KMD](https://img.shields.io/badge/TT--KMD-1.33%20DKMS-6366F1?style=flat-square&logo=linux&logoColor=white)](02_hardware_and_firmware_inventory.md)
[![OS](https://img.shields.io/badge/Ubuntu-22.04%20LTS%20%C2%B7%20Kernel%206.8-E95420?style=flat-square&logo=ubuntu&logoColor=white)](setup.sh)
[![Silicon](https://img.shields.io/badge/Verified%20Hardware-e150%20%2B%20e75-0EA5E9?style=flat-square)](verify_hardware.py)
[![Pytest](https://img.shields.io/badge/Harness%20Tests-63%2F63%20Passing-22C55E?style=flat-square&logo=pytest&logoColor=white)](stress_tests/15_test_harness_units.py)
[![Audits](https://img.shields.io/badge/Peer%20Audits-2%2F2%20Resolved%20(48%2F48)-A855F7?style=flat-square)](stress_tests/audit2.md)

---

[Overview](#why-this-repository-exists) •
[Architecture](#system--stack-architecture) •
[Pinned Stack](#pinned-legacy-software-stack) •
[Hardware Matrix](#verified-reference-hardware-e150--e75) •
[Quickstart](#quickstart--reproducible-build) •
[SFPI Recovery](#deep-dive-solving-the-sfpi-v600-404--python-310-linking-issues) •
[Stress Suite](#dual-card-stress-test--characterization-suite) •
[Hilbertbrane Research](hilbertbrane_research/README.md) •
[CLAR-Causal Research](clar-causal/README.md) •
[Key Discoveries](#six-core-empirical-findings) •
[Troubleshooting](#troubleshooting-safety--rollback) •
[Repo Map](#repository-map) •
[Changelog](CHANGELOG.md)

</div>

---

## Why This Repository Exists

Tenstorrent has formally reached End-of-Life (EOL) for the first-generation **Grayskull** PCIe accelerator family (`e75` and `e150`, PCI Vendor/Device `1e52:faca`). Bringing Grayskull cards up from source on modern Linux hosts fails out-of-the-box for four distinct upstream reasons:

1. **`tt-metal` dropped Grayskull:** `v0.55.0` was the final release documenting and supporting Grayskull. `v0.57.0` removed Grayskull CMake targets and `v0.58.0` deleted `hw/inc/grayskull`.
2. **Upstream SFPI `v6.0.0` returns HTTP 404:** `tt-metal v0.55.0` tries to download `sfpi/releases/download/v6.0.0/sfpi-release.tgz` during CMake configuration, but upstream purged all `sfpi` release assets older than `7.15.0` — and `sfpi >= 7.15.0` dropped `-mcpu=tt-gs`.
3. **Management tooling & KMD cutoff:** `tt-smi >= 3.0.35` dropped Grayskull detection, `tt-kmd >= 2.2.0` deprecated Grayskull kernel support, and newer firmware bundles (`v80.18.x` / `v19.x`) must **not** be flashed onto Grayskull boards.
4. **Undocumented dual-card runtime hazards:** Running heterogeneous `e150` + `e75` pairs on `tt-metal v0.55.0` hits subtle UMD multi-process locking hangs, Python GIL serialization in multi-threaded dispatch, host tilization bottlenecks, and `hwmon` telemetry starvation unless engineered carefully.

**This repository solves all four problems end-to-end:**
- A single reproducible [`setup.sh`](setup.sh) script that builds `tt-metal v0.55.0` + `ttnn` + C++ programming examples cleanly with `clang-17` / `libc++-17` / Ninja / `ccache`.
- Automated recovery of the **authentic `SFPI v6.0.0` RISC-V toolchain (`0ede90d4`, GCC `12.2.0`)** from the archived `ttnn-0.55.0` wheel, paired with a CMake guard patch ([`patches/tt-metal-v0.55.0-sfpi-guard.patch`](patches/tt-metal-v0.55.0-sfpi-guard.patch)) for offline incremental rebuilds.
- A portable environment loader ([`env.sh`](env.sh)) and dual-card smoke verifier ([`verify_hardware.py`](verify_hardware.py)).
- A **15-experiment empirical characterization & stress-test suite** ([`stress_tests/`](stress_tests/README.md)) complete with a GIL-immune OS-process thermal watchdog, 14 publication-grade 180-DPI plots, raw JSON/CSV datasets, two full audit passes (48 findings resolved), and a **63/63 passing** hardware-free `pytest` regression suite (including per-script data-freshness guards across all 14 hardware scripts).

---

## System & Stack Architecture

```mermaid
flowchart TD
    subgraph Host["Linux Host (Ubuntu 22.04.5 LTS · Kernel 6.8 · x86_64)"]
        KMD["TT-KMD 1.33 (Secure-Boot Signed DKMS)"]
        HP["Hugepages (/dev/hugepages-1G & 2M)"]
        HWMON["Kernel sysfs / hwmon (Lock-Free Temp, Power, Vcore, AICLK)"]
    end

    subgraph Build["Pinned Legacy Build Stack (setup.sh + env.sh)"]
        CLANG["Clang-17 · LLD-17 · libc++-17 · Ninja · ccache"]
        SFPI["Recovered SFPI v6.0.0 (RISC-V GCC 12.2.0 -mcpu=tt-gs)"]
        METAL["TT-Metalium / TT-NN v0.55.0 (libtt_metal.so · _ttnn.so)"]
        VENV["python_env (Python 3.10 · Torch 2.2.1 CPU · Pytest)"]
        TOOLS["tools-venv (tt-smi 3.0.34 · tt-flash 3.4.3 · pyluwen 0.7.12)"]
    end

    subgraph Harness["Audited Stress & Safety Harness (stress_tests/)"]
        EXP["14 Hardware Experiments + 48-Test Pytest Suite"]
        WD["ProcessTelemetryRecorder (Independent OS Process · 72°C Soft / 75°C Hard · SIGINT→SIGKILL)"]
    end

    subgraph Silicon["Dual Grayskull Silicon (TT-Firmware 80.17.0.0 · ARC 1.7.0.0)"]
        E150["Device 0 · Grayskull e150 (1e52:0003)\n12×9 = 108 Cores · 1202 MHz · 170 W TDP · PCIe Gen4 ×16"]
        E75["Device 1 · Grayskull e75 (1e52:0007)\n11×8 = 88 Cores · 1000 MHz · 56 W TDP · PCIe Gen3 ×4"]
    end

    CLANG --> METAL
    SFPI --> METAL
    METAL --> VENV
    VENV --> EXP
    EXP -->|"Single-Process CreateDevices([0, 1])\nAsync Lockstep Dispatch (92.8%–96.4% Scaling)"| KMD
    KMD --> E150
    KMD --> E75
    HP --> KMD
    TOOLS --> KMD
    E150 --> HWMON
    E75 --> HWMON
    HWMON -->|"GIL-Immune Polling"| WD
```

---

## Pinned Legacy Software Stack

Every dependency is pinned to its last known Grayskull-compatible version and verified end-to-end on live hardware (see [`03_build_setup_and_versions.md`](03_build_setup_and_versions.md) for full provenance):

| Component | Pinned Version / Tag | Exact Commit / Package | Local Path | Why Pinned |
|---|---|---|---|---|
| **TT-Metalium / TT-NN** | `v0.55.0` | `dc5def7e786c283d26ccdea9d14d4d793c751bca` | `repos/tt-metal` | Final release documenting & supporting Grayskull (`v0.57.0` removed GS build targets; `v0.58.0` deleted `hw/inc/grayskull`) |
| **TT-LLK Grayskull** | submodule | `0c04db64275a4bd36a7e14d3c533855cb33f6a20` | `repos/tt-metal/tt_metal/third_party/tt_llk_grayskull` | Checked out recursively with `tt-metal v0.55.0` |
| **TT-UMD** | submodule | `ddf64258c4b2f9bf8b01714d411953f69e1c24d8` | `repos/tt-metal/tt_metal/third_party/umd` | Checked out recursively with `tt-metal v0.55.0` |
| **SFPI RISC-V Toolchain** | `v6.0.0` | `0ede90d4` (GCC `12.2.0`, `-mcpu=tt-gs`) | `repos/tt-metal/runtime/sfpi` | Upstream purged pre-`7.15` SFPI GitHub releases; extracted from official archived `ttnn-0.55.0` wheel |
| **TT-Firmware** | `v80.17.0.0` | `1fff46a95e210770aa33b37af09fda9fed27062a` | `repos/tt-firmware` | Combined `gs`/`wh`/`bh` bundle (`ARC/CM FW 1.7.0.0`) verified on both `e150` and `e75` |
| **TT-KMD** | `ttkmd-1.33` | `6db5ca7ec7aacd00c6246ccae857c8eabb40d84f` | `repos/tt-kmd` | Matches active DKMS driver on Linux `6.8` (`>= 2.2.0` deprecated Grayskull) |
| **TT-SMI** | `3.0.34` | PyPI (`pyluwen==0.7.12`, `tt-tools-common==1.4.32`) | `tools-venv/` | Last `3.0.x` release before Grayskull was dropped in `3.0.35` |
| **TT-Flash** | `3.4.3` | PyPI (compatible with `pyluwen==0.7.12`) | `tools-venv/` | Co-installs cleanly alongside `tt-smi 3.0.34` without dependency conflict |
| **Host Toolchain** | `LLVM 17` | `clang-17`, `lld-17`, `libc++-17-dev`, `ninja`, `ccache` | System apt | Matches `cmake/x86_64-linux-clang-17-libcpp-toolchain.cmake` |

---

## Verified Reference Hardware (`e150` + `e75`)

Tested live on a single x86_64 Linux workstation (`Ubuntu 22.04.5 LTS`, kernel `6.8.0-149-generic`, 16 CPU cores, 64 GB RAM) housing both Grayskull SKUs simultaneously (see [`02_hardware_and_firmware_inventory.md`](02_hardware_and_firmware_inventory.md)):

| Property | Device 0 (`/dev/tenstorrent/0`) | Device 1 (`/dev/tenstorrent/1`) |
|---|---|---|
| **Board Model** | **Grayskull e150** | **Grayskull e75** |
| **PCI Bus / ID / Subsystem** | `0000:01:00.0` · `1e52:faca` / `1e52:0003` | `0000:10:00.0` · `1e52:faca` / `1e52:0007` |
| **PCIe Link Negotiated** | **Gen4 ×16** (`16.0 GT/s ×16`) | **Gen3 ×4** (`8.0 GT/s ×4`, chipset slot-limited) |
| **BAR0 MMIO Region** | 512 MB, 64-bit prefetchable | 512 MB, 64-bit prefetchable |
| **Tensix Worker Grid (`ttnn`)** | **`12×9` (108 worker cores**; 120 physical) | **`11×8` (88 worker cores**; 96 physical) |
| **DRAM Speed / Status** | `3700 MHz` (trained) | `3200 MHz` (trained) |
| **AICLK (Pre-Open Idle / Fmax)** | `250 MHz` / **`1202 MHz`** | `250 MHz` / **`1000 MHz`** |
| **ARCCLK / AXICLK** | `540 MHz` / `900 MHz` | `540 MHz` / `900 MHz` |
| **TDP / TDC / Thermal Limits** | **`170 W`** / `300 A` / `75 °C` throttle (`83 °C` trip) | **`56 W`** / `170 A` / `75 °C` throttle (`83 °C` trip) |
| **Firmware / ARC FW / Boot** | `80.17.0.0` / `1.7.0.0` (`2024-05-01`) / `0.3.2.0` | `80.17.0.0` / `1.7.0.0` (`2024-05-01`) / `0.3.2.0` |
| **Smoke Verification (`tt-verify-hw`)** | **PASS** — C++ `add_2_integers_in_compute` + `ttnn` `bf16` matmul (`PCC = 0.999889`) | **PASS** — `ttnn` `128×128` `bf16` matmul (`PCC = 0.999891`) |

---

## Quickstart & Reproducible Build

### Prerequisites

> [!IMPORTANT]
> Before running `./setup.sh`, ensure your Ubuntu 22.04 host satisfies these hardware/driver prerequisites:
> - **Kernel Driver:** `tt-kmd` `v1.31`–`v1.33` installed and loaded (`ls /dev/tenstorrent/*`). Do **not** upgrade to `tt-kmd >= 2.2.0`.
> - **Permissions:** Your user is in the `tenstorrent` group (`sudo usermod -aG tenstorrent "$USER"`, then re-login).
> - **Hugepages:** `tenstorrent-hugepages.service` active with `/dev/hugepages-1G` mounted (at least 1× 1G hugepage per card; 2× per card recommended for heavy multi-channel DMA).
> - **Firmware:** Cards running compatible Grayskull firmware (`80.14.0.0`–`80.17.0.0`). `setup.sh` **never** modifies kernel modules or flashes card firmware.

### 1. Clone & Build from Source

```bash
git clone https://github.com/danindiana/tenstorrent-grayskull-build-env.git
cd tenstorrent-grayskull-build-env

# Runs all 7 stages: LLVM-17 deps, tools-venv, pinned repo clones, SFPI v6.0.0 extraction,
# CMake guard patch, Release tt-metal + ttnn build (~8 min on 16 cores), and Python deps.
./setup.sh
```

<details>
<summary><strong>What <code>setup.sh</code> executes (7 automated stages)</strong></summary>

1. Installs LLVM 17 (`clang-17`, `lld-17`, `libc++-17-dev`, `libc++abi-17-dev`), `cmake`, `ninja-build`, `ccache`, `libhwloc-dev`, `libtbb-dev`, `libcapstone-dev`, `graphviz`, and Python 3.10 dev tools.
2. Creates `tools-venv/` with pinned `tt-smi==3.0.34`, `tt-flash==3.4.3`, and `pyluwen==0.7.12`.
3. Shallow-clones `tt-firmware` (`v80.17.0.0`), `tt-kmd` (`ttkmd-1.33`), and `tt-metal` (`v0.55.0` with all recursive submodules).
4. Downloads the archived `ttnn-0.55.0+any-cp38-cp38-linux_x86_64.whl` wheel and extracts authentic `runtime/sfpi/` (`v6.0.0`, commit `0ede90d4`) with executable file modes preserved.
5. Applies [`patches/tt-metal-v0.55.0-sfpi-guard.patch`](patches/tt-metal-v0.55.0-sfpi-guard.patch) to `tt_metal/hw/CMakeLists.txt`.
6. Creates `repos/tt-metal/python_env` explicitly using `/usr/bin/python3.10` and runs `./build_metal.sh --build-programming-examples --enable-ccache` (`ARCH_NAME=grayskull`). Typical wall time: **8m03s** on a 16-core host, producing `libtt_metal.so`, `libtt_fabric.so`, `_ttnn.so`, and 15+ C++ kernel examples.
7. Scopes PyTorch CPU index to `python_env/pip.conf`, installs pinned Python runtime/plotting/pytest packages (`torch==2.2.1+cpu`, `numpy<2`, `pytest==7.2.2`, `matplotlib`, etc.), and registers `tt_metal.pth`.

</details>

### 2. Activate Environment & Verify Live Silicon

```bash
source env.sh

tt-status          # Inspect card health, PCIe links, firmware, and telemetry (tt-smi -ls)
tt-verify-hw       # Run live 128x128 bfloat16 matmul PCC check across every detected Grayskull card
```

### 3. Daily Development Commands & Dual-Card Python Pattern

```bash
# Run built C++ programming examples
cd "${TT_METAL_HOME}"
./build/programming_examples/add_2_integers_in_compute
./build/programming_examples/matmul_multi_core

# Fast incremental rebuilds with ccache
tt-rebuild-metal                      # Release + programming examples
tt-rebuild-metal --build-metal-tests  # Include C++ unit tests

# Soft-reset cards if a custom kernel ever hangs
tt-smi -r
```

> [!TIP]
> **Targeting Multiple Grayskull Cards in Python (`tt-metal v0.55.0`):**
> `TT_VISIBLE_DEVICES` is ignored in `v0.55.0`, and calling `open_device(0)` followed by `open_device(1)` aborts with `std::out_of_range`. Always use **`ttnn.CreateDevices([0, 1])`** inside a single process and dispatch asynchronously to both cards (verified to deliver **92.8%–96.4%** dual-card scaling in Experiments `01` and `08`, and `36.96 TF/s` HiFi2 in Experiment `05`):
>
> ```python
> import ttnn
>
> devs = ttnn.CreateDevices([0, 1])
> try:
>     e150, e75 = devs[0], devs[1]
>     # Enqueue async ops on both cards without blocking between them...
>     ttnn.synchronize_device(e150)
>     ttnn.synchronize_device(e75)
> finally:
>     ttnn.CloseDevices(devs)
> ```

---

## Deep Dive: Solving the SFPI `v6.0.0` 404 & Python 3.10 Linking Issues

### 1. Recovering Authentic SFPI `v6.0.0`
During CMake configuration, `tt-metal v0.55.0` attempts to download `https://github.com/tenstorrent/sfpi/releases/download/v6.0.0/sfpi-release.tgz`, which now fails with **HTTP 404**. However, Tenstorrent's official archived release wheel for `v0.55.0` (`ttnn-0.55.0+any-cp38-cp38-linux_x86_64.whl`) still embeds the exact `runtime/sfpi/` directory (`riscv32-unknown-elf-g++ 12.2.0` built from SFPI `0ede90d4` with full `-mcpu=tt-gs` support).

`setup.sh` extracts `runtime/sfpi/` directly into `repos/tt-metal/runtime/sfpi/` and applies [`patches/tt-metal-v0.55.0-sfpi-guard.patch`](patches/tt-metal-v0.55.0-sfpi-guard.patch):

```cmake
if(EXISTS "${PROJECT_SOURCE_DIR}/runtime/sfpi/compiler/bin/riscv32-unknown-elf-g++")
    message(STATUS "Using pre-installed SFPI toolchain in ${PROJECT_SOURCE_DIR}/runtime/sfpi")
elseif(DEFINED SFPI_${CMAKE_HOST_SYSTEM_PROCESSOR}_${CMAKE_HOST_SYSTEM_NAME}_RELEASE)
```

Future `./build_metal.sh` runs work completely offline without touching the deleted upstream URL.

### 2. System Python 3.10 ABI Alignment
On hosts that carry both `/usr/local/bin/python3.10` and `/usr/bin/python3.10`, CMake/pybind11 can link `_ttnn.so` against a mismatched `libpython3.10.so`. `setup.sh` avoids this by explicitly creating and activating `repos/tt-metal/python_env` with `/usr/bin/python3.10` **before** invoking `./build_metal.sh`, and isolates PyTorch's CPU wheel index inside `python_env/pip.conf` rather than mutating `~/.config/pip/pip.conf`.

---

## Dual-Card Stress Test & Characterization Suite

The [`stress_tests/`](stress_tests/README.md) directory houses a comprehensive, double-audited empirical benchmark suite designed specifically for heterogeneous `e150` + `e75` Grayskull hosts.

### Safety, Telemetry & Audit Engineering
- **Lock-Free Kernel Telemetry ([`telemetry.py`](stress_tests/telemetry.py)):** Polls Linux `hwmon` (`temp1_input`, `power1_input`, `curr1_input`, `in0_input`) and `tt_aiclk` directly via sysfs without colliding with `tt-metal` device locks.
- **GIL-Immune OS-Process Watchdog (`ProcessTelemetryRecorder`):** Experiment 12 proved that in-process Python telemetry threads drop to **`0.0 Hz`** during blocking `ttnn` C++ calls (up to `3.80 s` guard blindness). `ProcessTelemetryRecorder` moves polling and an escalating **`SIGINT → SIGKILL`** watchdog into an independent OS process with a fail-closed **72.0 °C** soft limit and an always-on **75.0 °C** hard cutoff on unwatched cards.
- **Two Full Peer-Review Audits + Freshness Verification:** Every finding in [`stress_tests/audit.md`](stress_tests/audit.md) (26 items) and [`stress_tests/audit2.md`](stress_tests/audit2.md) (22 items) has been implemented, every modified script (`01`–`14`) has been re-run on live silicon, and all invariants — including per-script data freshness and non-degenerate Experiment 04 pattern hashes — are locked down by [`15_test_harness_units.py`](stress_tests/15_test_harness_units.py) (**63/63 passing**, 0 failures, 0 xfails).

### Complete 15-Experiment Catalog

| # | Experiment / Suite | Key Measured Result | Plot |
|---|---|---|---|
| **01** | [`01_sustained_thermal_stress.py`](stress_tests/01_sustained_thermal_stress.py) | `e150` `20.81 TF/s` (`110.1 W`, `1202 MHz`, `46.9 °C`); `e75` `13.35 TF/s` (TDP-capped `56.2 W`, `635 MHz`, `66.1 °C`); **3:2 lockstep dual `31.72 TF/s` (`92.8%` scaling)** | [`01_thermal_power_throughput_timeline.png`](stress_tests/plots/01_thermal_power_throughput_timeline.png) |
| **02** | [`02_pcie_roofline_asymmetry.py`](stress_tests/02_pcie_roofline_asymmetry.py) | Single-GEMM workloads remain transfer-bound (`8.7–22.6×`) up to `N=4096`; batching exposes peak silicon compute | [`02_pcie_roofline_asymmetry.png`](stress_tests/plots/02_pcie_roofline_asymmetry.png) |
| **03** | [`03_precision_fidelity_pareto.py`](stress_tests/03_precision_fidelity_pareto.py) | Precision × fidelity Pareto across `bf16` / `bf8_b` / `bf4_b` and `HiFi4` / `HiFi2` / `LoFi` | [`03_precision_fidelity_pareto.png`](stress_tests/plots/03_precision_fidelity_pareto.png) |
| **04** | [`04_thermal_sdc_determinism.py`](stress_tests/04_thermal_sdc_determinism.py) | 3 high-variety non-degenerate determinism patterns (`225–746` unique bf16 outputs) + 6,079 checkpoints (`e150` + `e75`): **0 bit mismatches, 0 NaN/Inf**, bit-identical SHA-256 across both SKUs | [`04_thermal_sdc_determinism.png`](stress_tests/plots/04_thermal_sdc_determinism.png) |
| **05** | [`05_dual_card_heterogeneous_pipeline.py`](stress_tests/05_dual_card_heterogeneous_pipeline.py) | Optimal asymmetric DP split `6:4` achieves **`36.96 TF/s`** (**+7.6%** over naive `5:5` `34.35 TF/s`, stdev `0.04–0.32`) | [`05_dual_card_pipeline_coupling.png`](stress_tests/plots/05_dual_card_pipeline_coupling.png) |
| **06** | [`06_pcie_layout_isolation.py`](stress_tests/06_pcie_layout_isolation.py) | `ROW_MAJOR` removes host CPU tilization, boosting `e150` H2D **4.8–5.2×** (`2.78 GB/s`) & D2H **9.5×** (`7.76 GB/s`), exposing **2.8×** Gen4 ×16 vs Gen3 ×4 gap | [`06_pcie_layout_isolation.png`](stress_tests/plots/06_pcie_layout_isolation.png) |
| **07** | [`07_accuracy_confound_isolation.py`](stress_tests/07_accuracy_confound_isolation.py) | True FP32 ref (`N=1024, 2048`): `bf4_b` **output** causes `86%` error (`PCC ~0.41`), while `bf4_b` inputs + `bf16` output incur `10–17%`; `HiFi2` beats `HiFi4` | [`07_accuracy_confound_isolation.png`](stress_tests/plots/07_accuracy_confound_isolation.png) |
| **08** | [`08_free_running_dual_scaling.py`](stress_tests/08_free_running_dual_scaling.py) | Single-thread `3:2` async lockstep hits **`32.88 TF/s` (`96.4%` scaling)** vs. 2 Python threads GIL-serialized to **`18.09 TF/s` (`53.0%`)** | [`08_free_running_dual_scaling.png`](stress_tests/plots/08_free_running_dual_scaling.png) |
| **09** | [`09_overlapped_pipeline.py`](stress_tests/09_overlapped_pipeline.py) | Clean resident compute (`2.35–2.37 ms`) dwarfed by host I/O; 2-thread (1/device) pipelining runs at **0.90–0.92×** serial under the GIL | [`09_overlapped_pipeline.png`](stress_tests/plots/09_overlapped_pipeline.png) |
| **10** | [`10_idle_floor_and_marginal_efficiency.py`](stress_tests/10_idle_floor_and_marginal_efficiency.py) | 3-state idle floor (`16→44→52 W` on `e150`; `20→29→39.5 W` on `e75`); `bf4_b/LoFi` hits `39.38 TF/s` (`1.200` marg. TF/W) & `32.84 TF/s` (`1.259` marg. TF/W) | [`10_idle_floor_and_marginal_efficiency.png`](stress_tests/plots/10_idle_floor_and_marginal_efficiency.png) |
| **11** | [`11_gemm_timing_validation.py`](stress_tests/11_gemm_timing_validation.py) | Validates `>30–41 TF/s` as **100% real silicon compute**: `R² = 0.99999–1.00000`, `PCC >= 0.9983`, strict dependent chains match within `0.5%` (`33.44` / `41.43 TF/s`) | [`11_gemm_timing_validation.png`](stress_tests/plots/11_gemm_timing_validation.png) |
| **12** | [`12_telemetry_gil_starvation.py`](stress_tests/12_telemetry_gil_starvation.py) | Quantifies Python-thread sampler starvation (`4.0 Hz` idle → `0.0 Hz` during blocking C++ ops; `3.80 s` guard blindness) | [`12_telemetry_gil_starvation.png`](stress_tests/plots/12_telemetry_gil_starvation.png) |
| **13** | [`13_idle_floor_hysteresis.py`](stress_tests/13_idle_floor_hysteresis.py) | **`e150` settled (`state_change_offset`):** `+7.00 W` (`45→52 W`) across 4 matched 1 °C bins (`35–38 °C`, `0.86 V`, `1202 MHz`, `R² = 0.0076`). **`e75` unresolved:** no temp overlap (`R² = 0.70`, `1.29 W/°C`) | [`13_idle_floor_hysteresis.png`](stress_tests/plots/13_idle_floor_hysteresis.png) |
| **14** | [`14_multiprocess_dual_scaling.py`](stress_tests/14_multiprocess_dual_scaling.py) | Solo child processes pass (`21.12` / `14.13 TF/s`); in 3 dual trials, **`e75` timed out in 3/3** (`no_result_timeout`) while **`e150` completed in 2/3** (`21.10 TF/s`, 1 `BrokenBarrierError`) | [`14_multiprocess_dual_scaling.png`](stress_tests/plots/14_multiprocess_dual_scaling.png) |
| **15** | [`15_test_harness_units.py`](stress_tests/15_test_harness_units.py) | Hardware-free `pytest` regression suite locking down telemetry safety, per-script data freshness, Exp-04 pattern distinctness, provenance, and plotting: **63/63 passing** | *(CPU unit suite)* |

### Selected Highlight Plots

> See [`stress_tests/README.md`](stress_tests/README.md) for all **14 full-resolution plots** and per-experiment tables.

| Sustained Thermal, Power & Lockstep Stress (`Exp 01`) | Large-N Compute Validation up to 41.4 TF/s (`Exp 11`) |
| :---: | :---: |
| ![Exp 01 Thermal Timeline](stress_tests/plots/01_thermal_power_throughput_timeline.png) | ![Exp 11 Large-N Validation](stress_tests/plots/11_gemm_timing_validation.png) |
| **Idle Floor Firmware Hysteresis Proof (`Exp 13`)** | **Multi-Process vs. Lockstep vs. Threads Verdict (`Exp 14`)** |
| ![Exp 13 Idle Hysteresis](stress_tests/plots/13_idle_floor_hysteresis.png) | ![Exp 14 Dual Scaling Verdict](stress_tests/plots/14_multiprocess_dual_scaling.png) |

### Running the Suite Yourself

```bash
source env.sh
cd stress_tests

# 1. Fast CPU-only harness regression check (63 tests, ~4 seconds, touches no silicon)
python3 -m pytest 15_test_harness_units.py -v

# 2. Full hardware suite (01–14) + regenerate all 14 plots + timestamped run log
./run_all.sh
```

---

## Six Core Empirical Findings

1. **Unthrottled `e150` vs. Power-Capped `e75`:** Under sustained `2048×2048` `bf16` `HiFi4` GEMMs, the `e150` holds `1202 MHz` effortlessly at `~110 W` (`46.9 °C` peak), whereas every sustained `e75` workload hits its `56 W` TDP wall (`621–635 MHz` avg AICLK, `69.4 °C` peak).
2. **`33.44–41.43 TF/s` Large-N `e150` Compute is 100% Real:** Linear scaling over `k = 4, 8, 16, 32` GEMMs (`R² = 0.99999–1.00000`), verified FP32 output accuracy (`PCC >= 0.9983`), and strict data-dependent chains (`c_{i+1} = c_i @ b`) eliminate any possibility of async elision or timing artifacts.
3. **Host Tilization Masks PCIe Bandwidth:** Default `TILE_LAYOUT` transfers are CPU-bound at `0.53–0.82 GB/s`. Switching to `ROW_MAJOR` boosts `e150` H2D **4.8–5.2×** (`2.78 GB/s`) and D2H **9.5×** (`7.76 GB/s`), revealing the true **2.8×** `Gen4 ×16` vs. `Gen3 ×4` hardware slot gap.
4. **Never Store GEMM Outputs in `bfloat4_b`:** `bfloat4_b` **inputs** paired with `bfloat16` **outputs** incur only `10–17%` relative L2 error (`~3%` vs. quantized inputs), while `bfloat4_b` **outputs** blow up error to `86%` (`PCC ~0.41`). On `v0.55.0`, `HiFi2` also consistently beats `HiFi4` on `bf16` in/out GEMMs.
5. **Post-Stress Idle Offset Proven on `e150` (Unresolved on `e75`):** Across four matched 1 °C bins (`35–38 °C`, identical `0.86 V` and `1202 MHz`), `e150` idle jumps from `45.0 W` pre-stress to `52.0 W` post-stress (`+7.00 W` flat offset, thermal leakage `R² = 0.0076`) while the device remains open (whether `CloseDevices()` resets it was not tested in Exp 13). On `e75`, pre- and post-stress temperatures did not overlap (`R² = 0.70`, `1.29 W/°C`), so thermal leakage cannot be ruled out there.
6. **Dual-Card Architecture Verdict on `tt-metal v0.55.0`:**
   - **2 OS processes (`Exp 14`):** `e75` timed out (`no_result_timeout`) in 3/3 dual trials (`dual_e150 n=2`, 1 `BrokenBarrierError`); UMD/driver contention is a plausible hypothesis, not directly traced.
   - **2 Python threads in 1 process (`Exp 08`, `09`):** Safe, but GIL-serialized to **`53.0%`** scaling (`18.09 TF/s`) and `0.90–0.92×` pipeline throughput.
   - **1 process + `CreateDevices([0, 1])` + async lockstep (`Exp 01`, `05`, `08`):** **`92.8%–96.4%`** dual-card scaling (`31.72–32.88 TF/s` `HiFi4`, `36.96 TF/s` `HiFi2` at optimal `6:4` split).

---

## Troubleshooting, Safety & Rollback

| Symptom / Question | Cause & Resolution |
|---|---|
| `std::out_of_range` when opening 2 cards | Calling `open_device(0)` + `open_device(1)` separately is unsupported in `v0.55.0`. Use `devs = ttnn.CreateDevices([0, 1])` and `ttnn.CloseDevices(devs)`. |
| `NumHostMemChannels: 1 ... less than target: 2` | Host has 2× 1G hugepages (1/card). Medium workloads run fine; for heavy dual-card DMA, run `echo 4 \| sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages`. |
| `TT_VISIBLE_DEVICES` ignored | Not honored in `tt-metal v0.55.0`; pass explicit `device_id=0` or `device_id=1` in Python. |
| Hung kernel / stuck device | Run `source env.sh && tt-smi -r` to soft-reset the cards without rebooting. |
| Firmware recovery needed | **Never flash `v80.18.x` or `v19.x` onto Grayskull.** Use pinned `tt-flash 3.4.3`: `source env.sh && tt-flash --fw-tar "${TT_FIRMWARE_DIR}/fw_pack-80.17.0.0.fwbundle" --force`. |
| Clean rollback of all build artifacts | Everything is self-contained inside this folder: `rm -rf repos tools-venv downloads logs`. Kernel drivers and card firmware are never touched by `setup.sh`. |

---

## Repository Map

```text
tenstorrent-grayskull-build-env/
├── README.md                                 # This guide
├── VERSION                                   # Current release version (1.0.0)
├── CHANGELOG.md                              # Full release notes & history
├── assets/
│   └── logo.png                              # Repository hero banner
├── setup.sh                                  # End-to-end reproducible build script (7 stages)
├── env.sh                                    # Portable environment & helper CLI loader
├── verify_hardware.py                        # Dual-card live ttnn bf16 matmul verification
├── patches/
│   └── tt-metal-v0.55.0-sfpi-guard.patch     # Offline pre-installed SFPI v6.0.0 CMake guard
├── 01_session_summary.md                     # Executive bring-up summary
├── 02_hardware_and_firmware_inventory.md     # Hardware, KMD, hugepages & firmware reference
├── 03_build_setup_and_versions.md            # Exact pinned SHAs, build fixes & rollback guide
├── 04_verification_and_quickstart.md         # Live verification metrics & daily workflow
└── stress_tests/
    ├── README.md                             # Full 15-experiment report & all 14 embedded plots
    ├── telemetry.py                          # Lock-free hwmon sampler + ProcessTelemetryRecorder
    ├── stress_common.py                      # Core-grid verification, provenance & statistics
    ├── run_all.sh                            # Automated full-suite runner with timestamped logs
    ├── plot_results.py                       # 180-DPI matplotlib generator for all 14 plots
    ├── audit.md                              # Peer-review Audit 1 (26/26 resolved)
    ├── audit2.md                             # Peer-review Audit 2 (22/22 resolved)
    ├── 01_*.py .. 14_*.py                    # 14 live hardware experiments
    ├── 15_test_harness_units.py              # 63-test hardware-free pytest suite (63/63 pass)
    ├── data/                                 # Raw JSON & CSV telemetry/benchmark datasets
    └── plots/                                # 14 rendered 180-DPI PNG plots (01–14)
├── hilbertbrane_research/                    # Independent neuromorphic morphogenesis research
│   ├── README.md                             # Research index & highlights
│   ├── FINAL-REPORT.md                       # Conclusions, 7-dimension analysis & roadmap
│   ├── RESULTS.md                            # Complete Stage A, D & E positive/negative findings
│   ├── HARDWARE-FINDINGS.md                  # Physical dual-Grayskull Tilebrane-CMS results
│   ├── HYPOTHESES.md / LITERATURE.md         # 12 ranked hypotheses & 15 verified citations
│   ├── FORMAL-MODELS.md / EXPERIMENTS.md     # Symbolic models & frozen protocols
│   ├── RESEARCH-LOG.md / MANIFEST.json       # Chronological log & SHA-256 manifest
│   ├── src/ · tests/ · results/ · plots/     # Executable code, tests, raw data & 180-DPI plots
│   └── granularity_study/                    # Companion mechanism & granularity sweep (Suites 1–4)
└── clar-causal/                              # Structured Causal Credit Learning & Assignment Reservoir
    ├── assets/logo.png                       # Custom CLAR-Causal dark header banner
    ├── README.md                             # Verbose overview, embedded diagrams & reproducibility guide
    ├── FINAL-REPORT.md / RESULTS.md          # PI synthesis & 5-seed confirmation tables (H1–H12)
    ├── HARDWARE.md / AUDIT.md                # Live Grayskull e150+e75 benchmarks & hostile fidelity audit
    ├── SPEC.md · FORMAL-SEMANTICS.md · ...   # Construct registry, SCMs, identifiability & 33 verified papers
    ├── reference/ · environments/ · clar/    # Exact SCM reference, 18 baselines & CLAR implementation
    ├── tests/ · mutation-tests/              # 29/29 passing tests (15/15 deliberate mutations caught)
    ├── protocols/ · results/ · diagrams/     # SHA-256 protocols, raw JSON logs & 7 rendered diagrams/plots
    ├── round2/ .. round5/                    # Iterative falsification rounds 2–5
    └── round6/                               # Round 6: Causal Communication, Advisory Credit & Live LLM Benchmarks
        ├── FINAL-REPORT-R6.md / RESULTS-R6.md# 100-task untouched confirmation + 20-question epistemic ledger
        ├── COUNTEREVIDENCE-R6.md / AUDIT-R6.md# Contradicted hypotheses + Pass-2 audit (PASS_WITH_LIMITATIONS)
        ├── BEHAVIORAL-NUMERICAL-FIDELITY.md  # R6-07 live e150/e75 regret vs CPU FP32/FP64
        ├── tests/ · mutation-tests/          # 35/35 passing (all 24 mandatory semantic mutations MUT-R6-01..24)
        └── results/ · diagrams/              # Machine-readable confirmation JSONs & 6 empirical confirmation plots
```

---

## Companion Native Grayskull LLM Inference Repositories & Future Testing Methodology

Building directly on this `tt-metal v0.55.0` Grayskull stack, we operationalized full native `ttnn` inference for **Qwen3 (`0.6B`, `4B`)** and **DeepSeek-R1-Distill-Qwen-7B (`7.6B`)**—complete with chunked FlashAttention-2 prefill (`4K–16K` native DRAM), tiered **Host-RAM ("system VRAM") paged KV offloading (`32K–40K` Qwen3 / `32K–64K` DeepSeek-R1)**, pure-Python HuggingFace `safetensors` + GGUF loaders, and standalone **OpenAI-compatible (`/v1/chat/completions`)** HTTP servers (no Ollama runtime required):

| Standalone Public Repo | Target Silicon | Latest Release | Headline Live Throughput (vs 8-Thread CPU) | Long Context & Live NIAH |
|---|---|---|---|---|
| **[`danindiana/grayskull-e75-qwen3`](https://github.com/danindiana/grayskull-e75-qwen3)** | Grayskull `e75` (`88` cores, `1000 MHz`, `56 W`, `Gen3 ×4`) | [`v0.3.0`](https://github.com/danindiana/grayskull-e75-qwen3/releases/tag/v0.3.0) | `qwen3:4b`: `826 tok/s` prefill (`27.4×`), `111.3 agg tok/s` `B=32` (`20.7×`, `37 W`); `deepseek-r1:7b`: `95.4 agg tok/s` `B=32` (`37.2×`, `37 W`) | `16/16` (`100%`) single-user `2K–40K` + `4/4` batched `B=4, 4K`; flat `4.61 GB` `e75` DRAM (`17/17` + `9/9` pytest) |
| **[`danindiana/grayskull-e150-qwen3`](https://github.com/danindiana/grayskull-e150-qwen3)** | Grayskull `e150` (`108` cores, `1202 MHz`, `170 W`, `Gen4 ×16`) | [`v0.1.0`](https://github.com/danindiana/grayskull-e150-qwen3/releases/tag/v0.1.0) | `qwen3:4b`: **`1,216 tok/s`** prefill (`40.4×`), **`151.3 agg tok/s`** `B=32` (`28.2×`, `52 W`); `deepseek-r1:7b`: **`132.4 agg tok/s`** `B=32` (**`51.7×`**, `52 W`) | `18/18` (`100%`) live NIAH (`2K–40K` Qwen3 + `4K` DeepSeek-R1); `32K/64K` DeepSeek decode `4.4–4.9×` faster than `e75` (`26/26` pytest) |

### Future Local LLM Testing Methodology (Round 7+ Policy)
- **Avoid CPU LLM inference wherever practical:** Default all supported local models (`qwen3:0.6b`, `qwen3:4b`, `deepseek-r1:7b`, and future `ttnn` ports) to a persistent single-process standalone OpenAI-compatible `ttnn` server on Grayskull `e150` or `e75` (preferring direct HuggingFace `BF16` `safetensors` to avoid double quantization, and batching prompts `B=8..32` for `20–52×` speedup).
- **Serialize Tenstorrent UMD access:** Run one persistent `ttnn` server process per benchmark session (never spawn concurrent `ttnn` OS processes, which deadlock UMD across PCI devices `[0, 1]`).
- **Reserve CPU strictly for:** Exact FP64/FP32 reference baselines (`R6-07` / parity audits), Class A exactness-critical verification & small dense ops ($D \le 1024$), and models not yet ported to `ttnn` (e.g., `qwen3:8b`).

*(Local machine artifacts — `repos/`, `tools-venv/`, `downloads/`, `logs/`, and standalone nested repos `grayskull-e75-qwen3/` & `grayskull-e150-qwen3/` — are excluded via [`.gitignore`](.gitignore). All tracked files are privacy-sanitized: zero local hostnames, usernames, board serial numbers, or credentials.)*

---

## Release Status

- **Current Version:** [`v1.0.0`](VERSION) — see [`CHANGELOG.md`](CHANGELOG.md) and [GitHub Releases](https://github.com/danindiana/tenstorrent-grayskull-build-env/releases) for full release notes.
