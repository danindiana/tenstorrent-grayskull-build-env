# Build Environment Setup, Pinned Versions, and Rollback Guide

---

## Pinned Legacy Grayskull Software Stack

Because Tenstorrent discontinued Grayskull support across `tt-metal`, `tt-smi`, `tt-kmd`, `sfpi`, and `tt-firmware`, every component in this workspace is pinned to its last known working Grayskull-compatible version:

| Component | Version / Tag | Commit / Package | Location | Notes |
|---|---|---|---|---|
| **TT-Metalium / TT-NN** | `v0.55.0` | `dc5def7e786c283d26ccdea9d14d4d793c751bca` | `repos/tt-metal` | Final release documenting/supporting Grayskull (`v0.57.0` removed GS build targets; `v0.58.0` removed `hw/inc/grayskull`) |
| **TT-LLK Grayskull** | submodule | `0c04db64275a4bd36a7e14d3c533855cb33f6a20` | `repos/tt-metal/tt_metal/third_party/tt_llk_grayskull` | Checked out recursively with `v0.55.0` |
| **TT-UMD** | submodule | `ddf64258c4b2f9bf8b01714d411953f69e1c24d8` | `repos/tt-metal/tt_metal/third_party/umd` | Checked out recursively with `v0.55.0` |
| **SFPI Toolchain** | `v6.0.0` | `0ede90d4` (GCC `12.2.0`, `-mcpu=tt-gs`) | `repos/tt-metal/runtime/sfpi` | Extracted from official `v0.55.0` release wheel (GitHub release asset deleted upstream) |
| **TT-Firmware** | `v80.17.0.0` | `1fff46a95e210770aa33b37af09fda9fed27062a` | `repos/tt-firmware` | Matches `80.17.0.0` flashed on both cards |
| **TT-KMD** | `ttkmd-1.33` | `6db5ca7ec7aacd00c6246ccae857c8eabb40d84f` | `repos/tt-kmd` | Matches active DKMS driver `tenstorrent/1.33` |
| **TT-SMI** | `3.0.34` | PyPI (`pyluwen 0.7.12`, `tt-tools-common 1.4.32`) | `tools-venv/` | Last `3.0.x` before Grayskull was dropped in `3.0.35` |
| **TT-Flash** | `3.4.3` | PyPI (compatible with `pyluwen 0.7.12`) | `tools-venv/` | Co-installed cleanly with `tt-smi 3.0.34` |

---

## System Packages Required (Ubuntu 22.04)

Required by `tt-metal/install_dependencies.sh` and `cmake/x86_64-linux-clang-17-libcpp-toolchain.cmake`:

- LLVM 17 toolchain: `clang-17`, `lld-17`, `libc++-17-dev`, `libc++abi-17-dev` (via `apt.llvm.org`)
- Build tools: `git`, `git-lfs`, `build-essential`, `cmake` (`>= 3.22`), `ninja-build`, `ccache`, `pkg-config`
- Libraries: `libhwloc-dev`, `libtbb-dev`, `libcapstone-dev`, `graphviz`
- Python: `python3-dev`, `python3-venv`, `python3-pip` (`Python 3.10`)

---

## Key Build Fixes Applied

### 1. SFPI `v6.0.0` Upstream 404 Workaround
- **Problem:** `tt_metal/hw/CMakeLists.txt` attempts to download `https://github.com/tenstorrent/sfpi/releases/download/v6.0.0/sfpi-release.tgz`. Tenstorrent purged `sfpi` GitHub Releases older than `7.15.0` (and `>= 7.15.0` dropped Grayskull support).
- **Fix:**
  1. Download the archived official `tt-metal v0.55.0` release wheel (`ttnn-0.55.0+any-cp38-cp38-linux_x86_64.whl`) and extract its bundled `runtime/sfpi/` (`sfpi v6.0.0`, commit `0ede90d4`, `riscv32-unknown-elf-g++ 12.2.0` supporting `-mcpu=tt-gs`) into `repos/tt-metal/runtime/sfpi/`.
  2. Apply `patches/tt-metal-v0.55.0-sfpi-guard.patch` to `repos/tt-metal/tt_metal/hw/CMakeLists.txt`:
     ```cmake
     if(EXISTS "${PROJECT_SOURCE_DIR}/runtime/sfpi/compiler/bin/riscv32-unknown-elf-g++")
         message(STATUS "Using pre-installed SFPI toolchain in ${PROJECT_SOURCE_DIR}/runtime/sfpi")
     elseif(DEFINED SFPI_${CMAKE_HOST_SYSTEM_PROCESSOR}_${CMAKE_HOST_SYSTEM_NAME}_RELEASE)
     ```
- **Verification:** `riscv32-unknown-elf-g++ -mcpu=tt-gs` compiles cleanly and future `./build_metal.sh` runs work without downloading SFPI.

### 2. System Python 3.10 Alignment
- **Problem:** Hosts with multiple Python builds (e.g., `/usr/local/bin/python3.10` alongside `/usr/bin/python3.10`) can cause CMake/pybind11 to link `_ttnn.so` against a different `libpython3.10.so` than the virtual environment.
- **Fix:** Create `repos/tt-metal/python_env` explicitly with `/usr/bin/python3.10 -m venv` and activate it **before** running `./build_metal.sh`, ensuring `_ttnn.so` links cleanly against system Python `3.10`.
- **Python Dependencies:** Install `torch==2.2.1+cpu`, `torchvision==0.17.1+cpu`, `numpy<2`, `loguru==0.6.0`, `toolz==0.12.0`, `pytest==7.2.2`, `matplotlib`, `pandas`, `plotly`, `seaborn`, `bokeh`, `dash`, `networkx`, `graphviz`, `einops`, `tqdm`, `tabulate`, `pyyaml`, and register `repos/tt-metal` and `repos/tt-metal/ttnn` via `python_env/lib/python3.10/site-packages/tt_metal.pth`.
- Scope `extra-index-url = https://download.pytorch.org/whl/cpu` to `repos/tt-metal/python_env/pip.conf` instead of modifying global `~/.config/pip/pip.conf`.

---

## Build Command & Artifacts

```bash
cd repos/tt-metal
source python_env/bin/activate
export ARCH_NAME=grayskull
export TT_METAL_HOME="$(pwd)"
export PYTHONPATH="$(pwd):$(pwd)/ttnn"
./build_metal.sh --build-programming-examples --enable-ccache
```

- **Build Duration (16-core host):** `8m03s` (Release, Ninja, Clang `17.0.6` + `libc++-17`, Unity builds + `ccache`)
- **Key Outputs:**
  - `repos/tt-metal/build_Release/lib/libtt_metal.so`
  - `repos/tt-metal/build_Release/lib/libtt_fabric.so`
  - `repos/tt-metal/build_Release/lib/_ttnn.so` and `repos/tt-metal/ttnn/ttnn/_ttnn.so`
  - `repos/tt-metal/build/programming_examples/*` (15+ C++ kernel examples including `add_2_integers_in_compute`, `eltwise_binary`, `eltwise_sfpu`, `matmul_single_core`, `matmul_multi_core`, `matmul_multicore_reuse`, `vecadd_sharding`, `loopback`)

---

## Rollback / Cleanup

All cloned repositories, virtual environments, downloads, and build outputs are self-contained inside this directory (no kernel modules or card firmware are modified by `setup.sh`).

1. To remove all local build artifacts and cloned repos:
   ```bash
   rm -rf repos tools-venv downloads logs
   ```
2. To revert the added apt packages (optional):
   ```bash
   sudo apt-get remove libc++-17-dev libc++abi-17-dev libcapstone-dev graphviz ccache
   sudo apt-get install libunwind-dev
   ```
