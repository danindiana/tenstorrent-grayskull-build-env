#!/usr/bin/env python3
"""Novel Experiment 02: Asymmetric PCIe Gen4x16 (e150) vs Gen3x4 (e75) Roofline & DMA Sweep.

Exploits this host's asymmetric PCIe topology (e150 on direct CPU Gen4 x16 vs e75 on
chipset-routed Gen3 x4) to measure:
  1. H2D (host-to-device) and D2H (device-to-host) transfer bandwidth across tensor sizes
     from 64 KB to 64 MB.
  2. End-to-end GEMM roofline (including H2D + compute + D2H vs on-device compute only)
     to expose the exact matrix dimension where each card crosses from PCIe-bound to
     compute-bound.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telemetry import TelemetryRecorder

DATA_DIR = Path(__file__).resolve().parent / "data"


def benchmark_card(dev, device_id: int, label: str, recorder: TelemetryRecorder) -> Dict[str, object]:
    recorder.set_phase(f"pcie_roofline_{label}")
    # Square bfloat16 matrices (2 bytes/elem): 128 -> 32KB, 256 -> 128KB, ..., 4096 -> 32MB
    dims = [128, 256, 512, 1024, 1536, 2048, 3072, 4096]
    compute_cfg = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    results: List[Dict[str, object]] = []

    for n in dims:
        if recorder.thermal_tripped:
            break
        nbytes = n * n * 2
        repeats = 12 if n <= 1024 else (6 if n <= 2048 else 3)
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

        # Measure H2D (from_torch -> device)
        t0 = time.perf_counter()
        dev_tensors = []
        for _ in range(repeats):
            t_dev = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            ttnn.synchronize_device(dev)
            dev_tensors.append(t_dev)
        h2d_s = (time.perf_counter() - t0) / repeats
        h2d_gbps = (nbytes / h2d_s) / 1e9

        # Measure D2H (device -> torch)
        t0 = time.perf_counter()
        for t_dev in dev_tensors:
            _ = ttnn.to_torch(t_dev)
        d2h_s = (time.perf_counter() - t0) / repeats
        d2h_gbps = (nbytes / d2h_s) / 1e9
        for t_dev in dev_tensors:
            t_dev.deallocate(True)

        # Measure on-device compute only
        a_d = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b_d = ttnn.from_torch(b_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        t0 = time.perf_counter()
        for _ in range(repeats):
            c_d = ttnn.matmul(a_d, b_d, compute_kernel_config=compute_cfg)
            ttnn.synchronize_device(dev)
            c_d.deallocate(True)
        comp_s = (time.perf_counter() - t0) / repeats
        a_d.deallocate(True)
        b_d.deallocate(True)

        # Measure full end-to-end (2x H2D + GEMM + 1x D2H)
        t0 = time.perf_counter()
        for _ in range(repeats):
            a_e = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            b_e = ttnn.from_torch(b_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            c_e = ttnn.matmul(a_e, b_e, compute_kernel_config=compute_cfg)
            _ = ttnn.to_torch(c_e)
            a_e.deallocate(True)
            b_e.deallocate(True)
            c_e.deallocate(True)
        e2e_s = (time.perf_counter() - t0) / repeats

        flops = 2.0 * n * n * n
        comp_tflops = (flops / comp_s) / 1e12
        e2e_tflops = (flops / e2e_s) / 1e12
        arith_intensity = flops / (3.0 * nbytes)  # FLOPs per byte transferred over PCIe
        compute_frac = comp_s / max(e2e_s, 1e-9)

        row = {
            "matrix_n": n,
            "tensor_mb": round(nbytes / (1024 * 1024), 4),
            "arithmetic_intensity_flops_per_byte": round(arith_intensity, 1),
            "h2d_gbps": round(h2d_gbps, 3),
            "d2h_gbps": round(d2h_gbps, 3),
            "compute_ms": round(comp_s * 1000.0, 3),
            "e2e_ms": round(e2e_s * 1000.0, 3),
            "compute_tflops": round(comp_tflops, 3),
            "e2e_tflops": round(e2e_tflops, 3),
            "compute_time_fraction": round(compute_frac, 3),
        }
        results.append(row)
        print(
            f"  [{label}] N={n:4d} ({row['tensor_mb']:6.2f} MB) | "
            f"H2D={h2d_gbps:5.2f} GB/s | D2H={d2h_gbps:5.2f} GB/s | "
            f"Compute={comp_tflops:5.2f} TF | E2E={e2e_tflops:5.2f} TF (comp_frac={compute_frac*100:4.1f}%)"
        )

    return {"device_id": device_id, "card_type": label, "points": results}


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    recorder = TelemetryRecorder(DATA_DIR / "02_pcie_roofline_telemetry.csv", interval_s=0.25, thermal_limit_c=72.0)
    recorder.start()
    print("=== Experiment 02: Asymmetric PCIe Roofline Sweep (e150 Gen4x16 vs e75 Gen3x4) ===")

    try:
        devs = ttnn.CreateDevices([0, 1])
        devs[0].enable_program_cache()
        devs[1].enable_program_cache()
        try:
            r0 = benchmark_card(devs[0], 0, "e150", recorder)
            r1 = benchmark_card(devs[1], 1, "e75", recorder)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        recorder.stop_and_save()

    out = {
        "experiment": "02_pcie_roofline_asymmetry",
        "cards": [r0, r1],
    }
    (DATA_DIR / "02_pcie_roofline_results.json").write_text(json.dumps(out, indent=2))
    print("Saved Experiment 02 results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
