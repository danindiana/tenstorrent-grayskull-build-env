# Tenstorrent Grayskull (e75 / e150) Legacy Build Environment

Reproducible source-build environment, patches, verification scripts, and session documentation for running end-of-life **Tenstorrent Grayskull** accelerator cards (`e75` and `e150`, PCI ID `1e52:faca`) on **Ubuntu 22.04 LTS** using the last known working Tenstorrent software stack.

## Pinned Legacy Stack

Tenstorrent has discontinued Grayskull support across newer releases of `tt-metal`, `sfpi`, `tt-smi`, `tt-kmd`, and `tt-firmware`. This repository pins every component to a verified working version:

| Component | Version / Tag | Why Pinned |
|---|---|---|
| **TT-Metalium / TT-NN** | `v0.55.0` | Final release documenting/supporting Grayskull (`v0.57.0` removed GS targets; `v0.58.0` removed `hw/inc/grayskull`) |
| **SFPI RISC-V Toolchain** | `v6.0.0` (`0ede90d4`, GCC `12.2.0`) | Supports `-mcpu=tt-gs`; upstream removed pre-`7.15` SFPI GitHub release assets, so `setup.sh` extracts it from the archived `tt-metal v0.55.0` release wheel |
| **TT-Firmware** | `v80.17.0.0` (`fw_pack-80.17.0.0.fwbundle`) | Combined `gs`/`wh`/`bh` bundle (`ARC/CM FW 1.7.0.0`) verified working on both `e150` and `e75` |
| **TT-KMD** | `ttkmd-1.33` | Working DKMS kernel driver on Linux `6.8` (`>= 2.2.0` deprecated Grayskull) |
| **TT-SMI / TT-Flash** | `tt-smi 3.0.34`, `tt-flash 3.4.3`, `pyluwen 0.7.12` | `tt-smi >= 3.0.35` dropped Grayskull support |

## Verified Hardware Results (Ubuntu 22.04.5 LTS, Kernel 6.8)

Tested live on a dual-card host containing both an **e150** and an **e75**:

| Device | Board | PCIe Link | Worker Grid (`ttnn`) | AICLK | Test | Result |
|---|---|---|---|---|---|---|
| `device_id=0` | Grayskull **e150** (`1e52:0003`) | Gen4 x16 | `12x9` (108 cores) | `1202 MHz` | C++ `add_2_integers_in_compute` + Python `ttnn` 128×128 `bf16` matmul | **PASS** (`PCC = 0.999889`) |
| `device_id=1` | Grayskull **e75** (`1e52:0007`) | Gen3 x4 | `11x8` (88 cores) | `1000 MHz` | Python `ttnn` 128×128 `bf16` matmul | **PASS** (`PCC = 0.999891`) |

## Quickstart

> **Prerequisites:** Linux host with `tt-kmd` (`v1.31`–`v1.33`) installed, user in the `tenstorrent` group, hugepages configured (`/dev/hugepages-1G`), and Grayskull cards on compatible firmware (`80.14.0.0`–`80.17.0.0`).

```bash
git clone https://github.com/danindiana/tenstorrent-grayskull-build-env.git
cd tenstorrent-grayskull-build-env

# Install deps, clone pinned repos, extract SFPI v6.0.0, patch & build tt-metal
./setup.sh

# Activate the environment and verify live silicon
source env.sh
tt-status
tt-verify-hw
```

## Repository Contents

- [`setup.sh`](setup.sh) — End-to-end reproducible build and environment setup script
- [`env.sh`](env.sh) — Portable environment activation script and CLI helpers
- [`verify_hardware.py`](verify_hardware.py) — Live `ttnn` `bfloat16` matmul verification across all detected Grayskull devices
- [`patches/tt-metal-v0.55.0-sfpi-guard.patch`](patches/tt-metal-v0.55.0-sfpi-guard.patch) — Guards `tt_metal/hw/CMakeLists.txt` to use pre-extracted `runtime/sfpi` instead of the deleted upstream `v6.0.0` URL
- [`01_session_summary.md`](01_session_summary.md) — Executive summary of the setup session
- [`02_hardware_and_firmware_inventory.md`](02_hardware_and_firmware_inventory.md) — Hardware, KMD, hugepages, and firmware reference
- [`03_build_setup_and_versions.md`](03_build_setup_and_versions.md) — Pinned versions, build fixes, and rollback steps
- [`04_verification_and_quickstart.md`](04_verification_and_quickstart.md) — Live test results and daily usage guide
- [`stress_tests/`](stress_tests/README.md) — Dual-card thermal/power/throughput stress tests, 4 novel hardware experiments (PCIe roofline, precision/fidelity Pareto, SHA-256 thermal SDC torture, heterogeneous `e150+e75` pipelining), raw datasets, and rendered plots
