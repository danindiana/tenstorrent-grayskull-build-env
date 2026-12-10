#!/usr/bin/env bash
# Sequential runner for all Tenstorrent Grayskull stress tests (01-15) + plot generation.
# Hardened per audit2 #16:
#   - Runs CPU unit tests (15) first as a gate
#   - Logs full run to ../logs/stress_run_<timestamp>.log
#   - Inter-experiment cooldown pause (15 s)
#   - Records thermal-abort exit code 2 without aborting plot generation

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/stress_run_${RUN_TS}.log"

if [ -z "${ARCH_NAME:-}" ] || [ -z "${TT_METAL_HOME:-}" ]; then
    echo "Environment not loaded; sourcing ${ROOT_DIR}/env.sh ..."
    # shellcheck disable=SC1091
    source "${ROOT_DIR}/env.sh"
fi

cd "${SCRIPT_DIR}"

{
    echo "=== Stress Test Suite Run (${RUN_TS}) ==="
    echo "=== 1. Hardware-Free Unit Tests (15_test_harness_units.py) ==="
    python3 -m pytest 15_test_harness_units.py -v || exit 1

    echo "=== 2. Hardware Preflight Checks ==="
    python3 - << 'EOF' || exit 1
import sys
sys.path.insert(0, ".")
import ttnn
from telemetry import discover_devices, sample_device

devs = discover_devices()
assert devs, "No Tenstorrent devices found in /sys/class/tenstorrent"
for d in devs:
    s = sample_device(d)
    assert s["temp_c"] is not None, f"Device {d.device_id} hwmon temperature unreadable"
    print(f"  OK device {d.device_id} ({d.card_type}): temp={s['temp_c']} C, power={s['power_w']} W, aiclk={s['aiclk_mhz']} MHz")
EOF

    SCRIPTS=(
        "01_sustained_thermal_stress.py"
        "02_pcie_roofline_asymmetry.py"
        "03_precision_fidelity_pareto.py"
        "04_thermal_sdc_determinism.py"
        "05_dual_card_heterogeneous_pipeline.py"
        "06_pcie_layout_isolation.py"
        "07_accuracy_confound_isolation.py"
        "08_free_running_dual_scaling.py"
        "09_overlapped_pipeline.py"
        "10_idle_floor_and_marginal_efficiency.py"
        "11_gemm_timing_validation.py"
        "12_telemetry_gil_starvation.py"
        "13_idle_floor_hysteresis.py"
        "14_multiprocess_dual_scaling.py"
    )

    FAILED=()
    THERMAL_ABORTED=()
    for s in "${SCRIPTS[@]}"; do
        echo ""
        echo "================================================================"
        echo "Running ${s} ..."
        echo "================================================================"
        python3 -u "${SCRIPT_DIR}/${s}"
        rc=$?
        if [ "${rc}" -eq 2 ]; then
            echo "WARNING: ${s} exited with thermal abort (rc=2); continuing suite."
            THERMAL_ABORTED+=("${s}")
        elif [ "${rc}" -ne 0 ]; then
            echo "ERROR: ${s} failed with rc=${rc}."
            FAILED+=("${s}")
        fi
        sleep 15
    done

    echo ""
    echo "=== 3. Generating All Plots ==="
    python3 -u "${SCRIPT_DIR}/plot_results.py"

    echo ""
    echo "=== Summary ==="
    echo "Log file:        ${LOG_FILE}"
    echo "Thermal aborts:  ${#THERMAL_ABORTED[@]} (${THERMAL_ABORTED[*]:-none})"
    echo "Hard failures:   ${#FAILED[@]} (${FAILED[*]:-none})"
    [ "${#FAILED[@]}" -eq 0 ]
} 2>&1 | tee "${LOG_FILE}"
