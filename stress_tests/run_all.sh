#!/usr/bin/env bash
# Sequential runner for all Tenstorrent Grayskull stress tests (01-10) + plot generation.
# Includes preflight environment & fail-closed hwmon temperature checks (audit #26).

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -z "${ARCH_NAME:-}" ] || [ -z "${TT_METAL_HOME:-}" ]; then
    echo "Environment not loaded; sourcing ${ROOT_DIR}/env.sh ..."
    # shellcheck disable=SC1091
    source "${ROOT_DIR}/env.sh"
fi

cd "${SCRIPT_DIR}"
echo "=== Preflight Checks ==="
python3 - << 'EOF'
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
)

cd "${SCRIPT_DIR}"
for s in "${SCRIPTS[@]}"; do
    echo ""
    echo "================================================================"
    echo "Running ${s} ..."
    echo "================================================================"
    python3 -u "${SCRIPT_DIR}/${s}"
done

echo ""
echo "=== Generating All Plots ==="
python3 -u "${SCRIPT_DIR}/plot_results.py"
echo "All 10 experiments and plots completed cleanly."
