# Session Summary — Tenstorrent Grayskull Build Environment Setup

- **Session ID:** `1796921225_tenstorrent-grayskull-build-env_2026-12-10`
- **Unix Timestamp:** `1796921225`
- **Date:** `2026-12-10` (Ubuntu 22.04.5 LTS, Kernel `6.8.0-149-generic`, x86_64)
- **Status:** Complete & Hardware-Verified on Both Cards

---

## Executive Summary

1. **Hardware Discovered:** Two active Tenstorrent **Grayskull** PCIe accelerator cards (`1e52:faca`):
   - **Device 0 (`/dev/tenstorrent/0`, `0000:01:00.0`):** **Grayskull e150** (`1e52:0003`, PCIe Gen4 x16, 1202 MHz fmax, 12×9 = 108 worker cores).
   - **Device 1 (`/dev/tenstorrent/1`, `0000:10:00.0`):** **Grayskull e75** (`1e52:0007`, PCIe Gen3 x4, 1000 MHz fmax, 11×8 = 88 worker cores).
2. **Existing Kernel Driver & Firmware Preserved:**
   - Secure-Boot-signed **TT-KMD `1.33`** is installed via DKMS (`tenstorrent/1.33`) and drives both cards cleanly.
   - Both cards are flashed with **TT-Firmware `80.17.0.0`** (`ARC/CM FW 1.7.0.0`, `tt-flash 0.3.2.0`), which includes Grayskull support and passed live compute tests. No destructive re-flash was required.
3. **Last Known Working Legacy Stack Cloned & Built:**
   - **`tt-metal` `v0.55.0`** (final official release documenting and supporting Grayskull; `v0.57.0` removed Grayskull build targets and `v0.58.0` removed `hw/inc/grayskull`) cloned with all submodules (including `tt_llk_grayskull` and `tt-umd`).
   - **`tt-firmware` `v80.17.0.0`** cloned (`fw_pack-80.17.0.0.fwbundle`, matching the firmware on both cards).
   - **`tt-kmd` `ttkmd-1.33`** cloned as a source backup matching the active DKMS driver.
   - **`tt-smi` `3.0.34`** (last `3.0.x` release before Grayskull was dropped in `3.0.35`) and **`tt-flash` `3.4.3`** (`pyluwen 0.7.12`) installed in an isolated `tools-venv/`.
4. **Legacy SFPI `v6.0.0` 404 Workaround:**
   - Tenstorrent removed pre-`7.15` release assets from `tenstorrent/sfpi` (causing `v6.0.0/sfpi-release.tgz` to return HTTP 404), and `sfpi >= 7.15` dropped Grayskull.
   - Extracted the authentic official `sfpi v6.0.0` RISC-V GCC `12.2.0` (`-mcpu=tt-gs`, commit `0ede90d4`) directly from the archived `tt-metal v0.55.0` release wheel into `repos/tt-metal/runtime/sfpi`, and added an existence check (`patches/tt-metal-v0.55.0-sfpi-guard.patch`) to `tt_metal/hw/CMakeLists.txt` so future rebuilds work offline without hitting the dead URL.
5. **Live Hardware Verification:**
   - C++ programming example `add_2_integers_in_compute`: **PASSED** (`Result = 1102070192`, `Expected = 1102070192`).
   - Python `ttnn` 128×128 `bfloat16` matmul on **Device 0 (e150)**: **PASSED** (`PCC = 0.999889`, `12x9 = 108` worker cores, `1202 MHz`).
   - Python `ttnn` 128×128 `bfloat16` matmul on **Device 1 (e75)**: **PASSED** (`PCC = 0.999891`, `11x8 = 88` worker cores, `1000 MHz`).

---

## Directory Map

| Path | Purpose | Tracked in Git |
|---|---|---|
| `README.md` | Repository overview & quickstart | Yes |
| `01_session_summary.md` | This executive summary | Yes |
| `02_hardware_and_firmware_inventory.md` | PCIe, KMD, hugepages, and telemetry reference | Yes |
| `03_build_setup_and_versions.md` | Pinned repo tags/commits, system packages, SFPI workaround, rollback | Yes |
| `04_verification_and_quickstart.md` | Live test summary, activation commands, and daily development workflow | Yes |
| `setup.sh` | Reproducible end-to-end setup & build script | Yes |
| `env.sh` | Portable environment activation script (`source env.sh`) | Yes |
| `verify_hardware.py` | Reusable Python `ttnn` hardware sanity test for all detected cards | Yes |
| `patches/tt-metal-v0.55.0-sfpi-guard.patch` | CMake guard to use pre-extracted `runtime/sfpi` | Yes |
| `repos/` | Local clones (`tt-metal`, `tt-firmware`, `tt-kmd`), builds, and `python_env/` | Ignored |
| `tools-venv/` | Local venv with `tt-smi 3.0.34` and `tt-flash 3.4.3` | Ignored |
| `downloads/` | Archived `ttnn-0.55.0` wheel (offline backup of SFPI `v6.0.0`) | Ignored |
| `logs/` | Local machine build logs and raw `tt-smi` snapshots | Ignored |
