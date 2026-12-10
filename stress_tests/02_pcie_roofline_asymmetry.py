#!/usr/bin/env python3
"""Novel Experiment 02 (Audited): Asymmetric PCIe Roofline & Transfer Sweep.

Implements audit fixes (#8, #9, #15, #23):
  - Deallocates tensors immediately per repeat (avoids allocator buildup)
  - Reports BOTH single-shot (sync-latency-bound) AND batched amortized compute (16 GEMMs/sync)
  - Explicitly checks whether a PCIe-to-compute crossover occurs in the swept range
  - Logs real negotiated PCIe link speed/width from sysfs via stress_common.environment()
  - See Experiment 06 for ROW_MAJOR vs TILE layout isolation
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import (
    ThermalAbort,
    check_guard,
    make_recorder,
    save_json,
    summarize,
    verify_device_mapping,
)

BATCHED_GEMMS = 16


def benchmark_card(dev, device_id: int, label: str, recorder) -> Dict[str, object]:
    recorder.set_watch_devices([device_id])
    recorder.set_phase(f"pcie_roofline_{label}")
    dims = [128, 256, 512, 1024, 1536, 2048, 3072, 4096]
    compute_cfg = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    results: List[Dict[str, object]] = []

    try:
        for n in dims:
            check_guard(recorder)
            nbytes = n * n * 2
            repeats = 9 if n <= 1024 else (5 if n <= 2048 else 3)
            a_pt = torch.randn((n, n), dtype=torch.bfloat16)
            b_pt = torch.randn((n, n), dtype=torch.bfloat16)

            # Warmup
            a_w = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            b_w = ttnn.from_torch(b_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            c_w = ttnn.matmul(a_w, b_w, compute_kernel_config=compute_cfg)
            ttnn.synchronize_device(dev)
            _ = ttnn.to_torch(c_w)
            a_w.deallocate(True)
            b_w.deallocate(True)
            c_w.deallocate(True)

            # Clean per-iteration H2D & D2H (immediate deallocate between repeats)
            h2d_vals, d2h_vals = [], []
            for _ in range(repeats):
                t0 = time.perf_counter()
                t_dev = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                ttnn.synchronize_device(dev)
                h2d_vals.append(nbytes / (time.perf_counter() - t0) / 1e9)
                t0 = time.perf_counter()
                _ = ttnn.to_torch(t_dev)
                d2h_vals.append(nbytes / (time.perf_counter() - t0) / 1e9)
                t_dev.deallocate(True)

            # On-device compute: single-shot (sync-bound) AND batched amortized (16 GEMMs/sync)
            a_d = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            b_d = ttnn.from_torch(b_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            single_s_list, batch_s_list = [], []
            for _ in range(repeats):
                t0 = time.perf_counter()
                c_d = ttnn.matmul(a_d, b_d, compute_kernel_config=compute_cfg)
                ttnn.synchronize_device(dev)
                single_s_list.append(time.perf_counter() - t0)
                c_d.deallocate(True)

                t0 = time.perf_counter()
                outs = [ttnn.matmul(a_d, b_d, compute_kernel_config=compute_cfg) for _ in range(BATCHED_GEMMS)]
                ttnn.synchronize_device(dev)
                batch_s_list.append((time.perf_counter() - t0) / BATCHED_GEMMS)
                for o in outs:
                    o.deallocate(True)
            a_d.deallocate(True)
            b_d.deallocate(True)

            # End-to-end (2x H2D + GEMM + D2H)
            e2e_s_list = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                a_e = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                b_e = ttnn.from_torch(b_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                c_e = ttnn.matmul(a_e, b_e, compute_kernel_config=compute_cfg)
                _ = ttnn.to_torch(c_e)
                e2e_s_list.append(time.perf_counter() - t0)
                a_e.deallocate(True)
                b_e.deallocate(True)
                c_e.deallocate(True)

            h2d_stat = summarize(h2d_vals)
            d2h_stat = summarize(d2h_vals)
            single_s = statistics.median(single_s_list)
            batch_s = statistics.median(batch_s_list)
            e2e_s = statistics.median(e2e_s_list)

            flops = 2.0 * n * n * n
            single_tf = (flops / single_s) / 1e12
            batch_tf = (flops / batch_s) / 1e12
            e2e_tf = (flops / e2e_s) / 1e12
            arith_intensity = flops / (3.0 * nbytes)
            compute_frac = batch_s / max(e2e_s, 1e-9)

            row = {
                "matrix_n": n,
                "tensor_mb": round(nbytes / (1024 * 1024), 4),
                "arithmetic_intensity_flops_per_byte": round(arith_intensity, 1),
                "h2d_gbps": h2d_stat["median"],
                "h2d_stats": h2d_stat,
                "d2h_gbps": d2h_stat["median"],
                "d2h_stats": d2h_stat,
                "single_shot_compute_ms": round(single_s * 1000.0, 3),
                "batched_compute_ms": round(batch_s * 1000.0, 3),
                "e2e_ms": round(e2e_s * 1000.0, 3),
                "single_shot_tflops": round(single_tf, 3),
                "compute_tflops": round(batch_tf, 3),
                "e2e_tflops": round(e2e_tf, 3),
                "compute_time_fraction": round(compute_frac, 4),
            }
            results.append(row)
            print(
                f"  [{label}] N={n:4d} ({row['tensor_mb']:5.2f} MB) | "
                f"H2D={row['h2d_gbps']:4.2f} D2H={row['d2h_gbps']:4.2f} GB/s | "
                f"1-shot={single_tf:5.2f} Batched={batch_tf:5.2f} E2E={e2e_tf:4.2f} TF (comp_frac={compute_frac*100:4.1f}%)"
            )
    finally:
        recorder.set_watch_devices(None)

    crossover = any(r["compute_time_fraction"] >= 0.5 for r in results)
    return {
        "device_id": device_id,
        "card_type": label,
        "crossover_observed_up_to_4096": crossover,
        "points": results,
    }


def main() -> int:
    recorder = make_recorder("02_pcie_roofline")
    recorder.start()
    print("=== Experiment 02 (Audited): Asymmetric PCIe Roofline Sweep ===")
    cards: List[Dict[str, object]] = []
    aborted = None

    try:
        devs = ttnn.CreateDevices([0, 1])
        try:
            verify_device_mapping(devs)
            devs[0].enable_program_cache()
            devs[1].enable_program_cache()
            cards.append(benchmark_card(devs[0], 0, "e150", recorder))
            cards.append(benchmark_card(devs[1], 1, "e75", recorder))
        except (ThermalAbort, KeyboardInterrupt) as e:
            aborted = f"{type(e).__name__}: {e}"
            print("ABORT:", aborted)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        recorder.stop_and_save()
        save_json(
            "02_pcie_roofline_results.json",
            {"experiment": "02_pcie_roofline_asymmetry", "aborted": aborted, "cards": cards},
        )
    print("Saved Experiment 02 results.")
    return 0 if aborted is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
