# Hardware Verification Results & Quickstart Guide

---

## Live Verification Results (`2026-12-10`)

| Test | Target Hardware | Result | Key Metrics |
|---|---|---|---|
| `tt-smi -ls` & `tt-smi -s` | Both cards | **PASS** | e150 (`01:00.0`, Gen4 x16, `27.7 °C`) & e75 (`10:00.0`, Gen3 x4, `35.6 °C`), FW `80.17.0.0`, KMD `1.33` |
| C++ `add_2_integers_in_compute` | Device 0 (`e150`) | **PASS** | `Result = 1102070192`, `Expected = 1102070192`, AICLK `1202 MHz` |
| Python `ttnn` 128×128 `bf16` matmul | Device 0 (`e150`) | **PASS** | `compute_with_storage_grid_size = 12x9` (108 cores), AICLK `1202 MHz`, **PCC = `0.999889`** |
| Python `ttnn` 128×128 `bf16` matmul | Device 1 (`e75`) | **PASS** | `compute_with_storage_grid_size = 11x8` (88 cores), AICLK `1000 MHz`, **PCC = `0.999891`** |

---

## Daily Quickstart

### 1. Activate the Build & Runtime Environment
```bash
source env.sh
```

This sets `ARCH_NAME=grayskull`, `TT_METAL_HOME`, `PYTHONPATH`, activates `repos/tt-metal/python_env`, and puts Grayskull-compatible `tt-smi` (`3.0.34`) and `tt-flash` (`3.4.3`) on `PATH`.

### 2. Inspect Card Health & Telemetry
```bash
tt-status          # Runs tt-smi -ls
tt-smi             # Interactive TUI dashboard for all cards
tt-smi -r          # Soft-reset cards if a kernel ever hangs
```

### 3. Run the Dual-Card Verification Script
```bash
tt-verify-hw
```

### 4. Target a Specific Card in Python (`ttnn`)
Note: `tt-metal v0.55.0` does **not** filter devices via `TT_VISIBLE_DEVICES`. Select the card explicitly via `device_id`:

```python
import ttnn

# Device 0 = Grayskull e150 (12x9 = 108 worker cores, 1202 MHz, PCIe Gen4 x16)
dev_e150 = ttnn.open_device(device_id=0)
# ... run ops ...
ttnn.close_device(dev_e150)

# Device 1 = Grayskull e75 (11x8 = 88 worker cores, 1000 MHz, PCIe Gen3 x4)
dev_e75 = ttnn.open_device(device_id=1)
# ... run ops ...
ttnn.close_device(dev_e75)
```

### 5. Run Built C++ Programming Examples
```bash
cd "${TT_METAL_HOME}"
./build/programming_examples/add_2_integers_in_compute
./build/programming_examples/eltwise_binary
./build/programming_examples/matmul_single_core
./build/programming_examples/matmul_multi_core
```

### 6. Incremental Rebuilds (Fast with `ccache`)
```bash
tt-rebuild-metal                      # Release + programming examples + ccache
tt-rebuild-metal --build-metal-tests  # Optionally add C++ unit tests
```
