#!/usr/bin/env bash
# End-to-end reproducibility runner for Hilbertbrane Computational Morphogenesis.
# Preserves the existing Tenstorrent build environment read-only.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TT_ENV="${SCRIPT_DIR}/../env.sh"

# shellcheck disable=SC1090
source "${TT_ENV}"
cd "${SCRIPT_DIR}"

echo "=== 1. Running unit & correctness test suite ==="
python3 -m pytest tests/test_suite.py -v

echo "=== 2. Running Stage E physical dual-Grayskull hardware experiments (E1-E4) ==="
python3 -u src/run_stage_e_grayskull.py

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== 3. Running Stage A discriminating experiments (D-H01..D-H10) ==="
python3 -u src/run_stage_a_discriminating.py

echo "=== 4. Running Stage D validation [201..203] and confirmation [301..303] ==="
python3 -u src/run_stage_d_benchmark.py --split both

echo "=== 5. Regenerating all 4 plots ==="
python3 src/plot_research_results.py

echo "=== Reproduction complete! Results in ${SCRIPT_DIR}/results and ${SCRIPT_DIR}/plots ==="
