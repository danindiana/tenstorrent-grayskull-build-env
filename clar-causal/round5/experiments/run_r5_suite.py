"""CLAR-Causal Round 5 — Master Experiment Suite Runner (`--split dev|val|confirm`).

Orchestrates R5-01 through R5-10 with strict `seed_guard_r5.py` confirmation lock
enforcement, saving full JSON results to `clar-causal/round5/results/`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from benchmarks.live_llm_benchmark import run_r5_09_and_r5_10_live_llm
from cooperation.higher_order_cooperation import run_r5_01_cooperation
from minimal.benchmark_minimal import run_r5_03_minimal_benchmark
from operators.operator_composition import run_r5_07_operator_composition
from protocols.seed_guard_r5 import get_split_seeds
from retrospective.reliable_retrospective import run_r5_02_experiment
from transplantation.policy_transplant import run_r5_06_transplantation


def _load_meta_module(filename: str, mod_name: str) -> Any:
    meta_dir = ROUND5_DIR / "meta-learning"
    if str(meta_dir) not in sys.path:
        sys.path.insert(0, str(meta_dir))
    spec = importlib.util.spec_from_file_location(mod_name, meta_dir / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_suite(
    split: str,
    *,
    skip_live_llm: bool = False,
    include_hardware: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds_std = get_split_seeds(split, n_r5_02=False)
    seeds_r502 = get_split_seeds(split, n_r5_02=True)
    gen_prefix = f"G5_{split}"

    fi = _load_meta_module("factorial_isolation.py", "r5_suite_fi")
    cm = _load_meta_module("compute_matched_meta.py", "r5_suite_cm")

    results: dict[str, Any] = {
        "round": 5,
        "split": split,
        "n_seeds_standard": len(seeds_std),
        "n_seeds_r5_02": len(seeds_r502),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    print(f"[R5 Suite:{split}] Running R5-01 Higher-Order Cooperation (n={len(seeds_std)})...", flush=True)
    results["R5-01"] = run_r5_01_cooperation(seeds_std, split)

    print(f"[R5 Suite:{split}] Running R5-02 Reliable Retrospective Inference (n={len(seeds_r502)})...", flush=True)
    results["R5-02"] = run_r5_02_experiment(
        seeds_r502, split, include_historical_49012_diag=(split == "dev")
    )

    print(f"[R5 Suite:{split}] Running R5-03 CLAR-Minimal 7-Arch Benchmark (n={len(seeds_std)})...", flush=True)
    results["R5-03"] = run_r5_03_minimal_benchmark(seeds_std, split)

    print(f"[R5 Suite:{split}] Running R5-04 Factorial Isolation A..H (n={len(seeds_std)})...", flush=True)
    results["R5-04"] = fi.run_r5_04_factorial_isolation(
        seeds_std, split, eval_generator_prefix=gen_prefix
    )

    print(f"[R5 Suite:{split}] Running R5-05 Compute-Matched Meta-Learning (n={len(seeds_std)})...", flush=True)
    results["R5-05"] = cm.run_r5_05_compute_matched(
        seeds_std, split, eval_generator_prefix=gen_prefix
    )

    print(f"[R5 Suite:{split}] Running R5-06 Meta-Policy Transplantation (n={len(seeds_std)})...", flush=True)
    results["R5-06"] = run_r5_06_transplantation(
        seeds_std, split, eval_generator_prefix=gen_prefix
    )

    print(f"[R5 Suite:{split}] Running R5-07 Typed Operator Composition (n={len(seeds_std)})...", flush=True)
    results["R5-07"] = run_r5_07_operator_composition(seeds_std, split)

    if not skip_live_llm:
        print(f"[R5 Suite:{split}] Running R5-09 & R5-10 Live Ollama qwen3:4b-q4_K_M Benchmarks...", flush=True)
        results["R5-09-10"] = run_r5_09_and_r5_10_live_llm(split=split)

    if include_hardware:
        hw_path = ROUND5_DIR / "results" / "r5_08_resident_grayskull.json"
        if hw_path.exists():
            results["R5-08"] = json.loads(hw_path.read_text(encoding="utf-8"))

    results["elapsed_seconds"] = float(time.perf_counter() - t0)
    out_file = ROUND5_DIR / "results" / f"r5_suite_{split}.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[R5 Suite:{split}] Saved {out_file.name} in {results['elapsed_seconds']:.1f}s", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="CLAR-Causal Round 5 Experiment Suite")
    parser.add_argument("--split", choices=["dev", "val", "confirm"], required=True)
    parser.add_argument("--skip-live-llm", action="store_true")
    parser.add_argument("--include-hardware", action="store_true")
    args = parser.parse_args()
    run_suite(
        args.split,
        skip_live_llm=args.skip_live_llm,
        include_hardware=args.include_hardware,
    )


if __name__ == "__main__":
    main()
