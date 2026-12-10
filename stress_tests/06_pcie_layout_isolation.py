#!/usr/bin/env python3
"""Test 06: PCIe transfer isolation - is host tilize/untilize the bottleneck? (audit #8, #9)

Experiment 02 attributed low H2D/D2H bandwidth to CPU-side TILE_LAYOUT swizzling, but never
varied layout and never read the negotiated PCIe link. This test:
  1. Records negotiated link speed/width per card (sysfs).
  2. Measures H2D/D2H for ROW_MAJOR vs TILE layout (bfloat16), with repeats.
     If ROW_MAJOR bandwidth >> TILE bandwidth, host swizzle is the bottleneck; if both are
     equal and far below link rate, the limit is elsewhere (driver / DMA / pinning).
  3. Measures on-device GEMM (HiFi4, matching Exp 02) with batched amortized timing (N GEMMs,
     one sync) so the compute figure is not launch-latency-bound, then recomputes crossover.

NOT RUN YET. Expected runtime ~3-5 min. Output: data/06_pcie_layout_results.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import ThermalAbort, check_guard, make_recorder, save_json, summarize, verify_device_mapping

REPEATS = 7
DIMS = [256, 512, 1024, 2048, 4096]
LAYOUTS = [("ROW_MAJOR", ttnn.ROW_MAJOR_LAYOUT), ("TILE", ttnn.TILE_LAYOUT)]
DTYPES = [("bfloat16", ttnn.bfloat16)]
BATCHED_GEMMS = 16


def xfer_once(dev, pt: torch.Tensor, layout, dtype) -> Dict[str, float]:
    nbytes = pt.numel() * 2
    t0 = time.perf_counter()
    t = ttnn.from_torch(pt, dtype=dtype, layout=layout, device=dev)
    ttnn.synchronize_device(dev)
    h2d = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = ttnn.to_torch(t)
    d2h = time.perf_counter() - t0
    t.deallocate(True)
    return {"h2d_gbps": nbytes / h2d / 1e9, "d2h_gbps": nbytes / d2h / 1e9}


def bench_card(dev, device_id: int, label: str, rec) -> Dict[str, object]:
    rec.set_phase(f"t06_{label}")
    cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False)
    pts: List[Dict[str, object]] = []
    for n in DIMS:
        check_guard(rec)
        pt = torch.randn((n, n), dtype=torch.bfloat16)
        row: Dict[str, object] = {"matrix_n": n, "tensor_mb": round(n * n * 2 / 2**20, 3)}
        for lname, layout in LAYOUTS:
            for dname, dtype in DTYPES:
                xfer_once(dev, pt, layout, dtype)  # warmup
                runs = [xfer_once(dev, pt, layout, dtype) for _ in range(REPEATS)]
                row[f"{lname}_{dname}_h2d_gbps"] = summarize([r["h2d_gbps"] for r in runs])
                row[f"{lname}_{dname}_d2h_gbps"] = summarize([r["d2h_gbps"] for r in runs])

        # Amortized on-device compute: BATCHED_GEMMS launches, one sync.
        a = ttnn.from_torch(pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.matmul(a, b, compute_kernel_config=cfg)
        ttnn.synchronize_device(dev)
        w.deallocate(True)
        comp_runs = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            outs = [ttnn.matmul(a, b, compute_kernel_config=cfg) for _ in range(BATCHED_GEMMS)]
            ttnn.synchronize_device(dev)
            comp_runs.append((time.perf_counter() - t0) / BATCHED_GEMMS)
            for o in outs:
                o.deallocate(True)
        a.deallocate(True)
        b.deallocate(True)
        flops = 2.0 * n**3
        comp_s = sorted(comp_runs)[len(comp_runs) // 2]
        row["batched_compute_ms"] = round(comp_s * 1e3, 4)
        row["batched_compute_tflops"] = round(flops / comp_s / 1e12, 3)

        # Crossover metric: transfer time (2 in + 1 out, best layout) vs batched compute time.
        best_h2d = max(row[f"{ln}_bfloat16_h2d_gbps"]["median"] for ln, _ in LAYOUTS)
        best_d2h = max(row[f"{ln}_bfloat16_d2h_gbps"]["median"] for ln, _ in LAYOUTS)
        xfer_s = 2 * (n * n * 2) / (best_h2d * 1e9) + (n * n * 2) / (best_d2h * 1e9)
        row["xfer_over_compute_ratio"] = round(xfer_s / comp_s, 2)  # >1 means PCIe/host-bound
        pts.append(row)
        print(f"  [{label}] N={n:4d} xfer/compute={row['xfer_over_compute_ratio']:7.1f}x "
              f"RM h2d={row['ROW_MAJOR_bfloat16_h2d_gbps']['median']:.2f} TILE h2d={row['TILE_bfloat16_h2d_gbps']['median']:.2f} GB/s")
    return {"device_id": device_id, "card_type": label, "points": pts}


def main() -> int:
    rec = make_recorder("06_pcie_layout")
    rec.start()
    print("=== Test 06: PCIe layout isolation ===")
    results: List[Dict[str, object]] = []
    aborted = None
    try:
        devs = ttnn.CreateDevices([0, 1])
        try:
            verify_device_mapping(devs)
            devs[0].enable_program_cache()
            devs[1].enable_program_cache()
            results.append(bench_card(devs[0], 0, "e150", rec))
            results.append(bench_card(devs[1], 1, "e75", rec))
        except (ThermalAbort, KeyboardInterrupt) as e:
            aborted = f"{type(e).__name__}: {e}"
            print("ABORT:", aborted)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        rec.stop_and_save()
        save_json("06_pcie_layout_results.json", {"experiment": "06_pcie_layout_isolation", "aborted": aborted, "cards": results})
    return 0 if aborted is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
