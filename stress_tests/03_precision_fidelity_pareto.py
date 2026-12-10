#!/usr/bin/env python3
"""Novel Experiment 03: Precision x Math-Fidelity Throughput / Accuracy / Power Pareto Frontier.

Sweeps Grayskull's native block-floating-point formats (bfloat16, bfloat8_b, bfloat4_b)
and Tensix math fidelities (HiFi4, HiFi2, LoFi) on both e150 and e75 at N=2048 GEMM,
measuring:
  - Sustained TFLOP/s
  - Numerical accuracy vs FP32 reference (PCC & mean relative error)
  - Steady-state board power (W), efficiency (TFLOP/s per Watt), and temperature (C)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telemetry import TelemetryRecorder, sample_device

DATA_DIR = Path(__file__).resolve().parent / "data"
MATRIX_N = 2048
FLOPS = 2.0 * MATRIX_N * MATRIX_N * MATRIX_N


def sweep_card(dev, device_id: int, label: str, recorder: TelemetryRecorder) -> Dict[str, object]:
    configs: List[Tuple[str, object, str, object]] = [
        ("bfloat16", ttnn.bfloat16, "HiFi4", ttnn.MathFidelity.HiFi4),
        ("bfloat16", ttnn.bfloat16, "HiFi2", ttnn.MathFidelity.HiFi2),
        ("bfloat16", ttnn.bfloat16, "LoFi", ttnn.MathFidelity.LoFi),
        ("bfloat8_b", ttnn.bfloat8_b, "HiFi4", ttnn.MathFidelity.HiFi4),
        ("bfloat8_b", ttnn.bfloat8_b, "HiFi2", ttnn.MathFidelity.HiFi2),
        ("bfloat8_b", ttnn.bfloat8_b, "LoFi", ttnn.MathFidelity.LoFi),
        ("bfloat4_b", ttnn.bfloat4_b, "HiFi2", ttnn.MathFidelity.HiFi2),
        ("bfloat4_b", ttnn.bfloat4_b, "LoFi", ttnn.MathFidelity.LoFi),
    ]

    torch.manual_seed(777)
    # Scaled normal inputs so outputs remain well-conditioned across bfp4/bfp8/bf16
    a_fp32 = torch.randn((MATRIX_N, MATRIX_N), dtype=torch.float32) * 0.05
    b_fp32 = torch.randn((MATRIX_N, MATRIX_N), dtype=torch.float32) * 0.05
    ref_fp32 = a_fp32 @ b_fp32
    ref_flat = ref_fp32.flatten()

    dev_path = [d for d in recorder.devices if d.device_id == device_id][0]
    entries: List[Dict[str, object]] = []

    for dt_name, dt_val, fid_name, fid_val in configs:
        if recorder.thermal_tripped:
            break
        phase = f"{label}_{dt_name}_{fid_name}"
        recorder.set_phase(phase)
        compute_cfg = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=fid_val, math_approx_mode=(fid_name == "LoFi")
        )
        a_tt = ttnn.from_torch(a_fp32, dtype=dt_val, layout=ttnn.TILE_LAYOUT, device=dev)
        b_tt = ttnn.from_torch(b_fp32, dtype=dt_val, layout=ttnn.TILE_LAYOUT, device=dev)

        # Warmup + accuracy measurement
        c_tt = ttnn.matmul(a_tt, b_tt, compute_kernel_config=compute_cfg, dtype=dt_val)
        ttnn.synchronize_device(dev)
        c_out = ttnn.to_torch(c_tt).float().flatten()
        c_tt.deallocate(True)

        pcc = torch.corrcoef(torch.stack([c_out, ref_flat]))[0, 1].item()
        rel_l2 = (torch.norm(c_out - ref_flat) / torch.norm(ref_flat)).item()

        # Sustained 8-second window for steady-state TFLOP/s & wattage
        iters = 0
        powers: List[float] = []
        temps: List[float] = []
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < 8.0 and not recorder.thermal_tripped:
            outs = [ttnn.matmul(a_tt, b_tt, compute_kernel_config=compute_cfg, dtype=dt_val) for _ in range(4)]
            ttnn.synchronize_device(dev)
            for o in outs:
                o.deallocate(True)
            iters += 4
            s = sample_device(dev_path)
            if s["power_w"] is not None:
                powers.append(float(s["power_w"]))
            if s["temp_c"] is not None:
                temps.append(float(s["temp_c"]))
        dt = time.perf_counter() - t0

        a_tt.deallocate(True)
        b_tt.deallocate(True)

        tflops = (iters * FLOPS) / max(dt, 1e-6) / 1e12
        avg_w = sum(powers) / len(powers) if powers else 0.0
        peak_temp = max(temps) if temps else 0.0
        tflops_per_w = tflops / avg_w if avg_w > 0 else 0.0

        row = {
            "dtype": dt_name,
            "fidelity": fid_name,
            "label": f"{dt_name}/{fid_name}",
            "tflops": round(tflops, 3),
            "pcc_vs_fp32": round(pcc, 6),
            "rel_l2_error": round(rel_l2, 6),
            "avg_power_w": round(avg_w, 2),
            "tflops_per_watt": round(tflops_per_w, 4),
            "peak_temp_c": round(peak_temp, 2),
            "gemms": iters,
        }
        entries.append(row)
        print(
            f"  [{label}] {row['label']:16s} | {tflops:6.2f} TF | PCC={pcc:.6f} | "
            f"L2err={rel_l2:.4f} | {avg_w:5.1f}W ({tflops_per_w:.3f} TF/W) | {peak_temp:.1f}C"
        )

    return {"device_id": device_id, "card_type": label, "matrix_n": MATRIX_N, "entries": entries}


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    recorder = TelemetryRecorder(DATA_DIR / "03_precision_pareto_telemetry.csv", interval_s=0.25, thermal_limit_c=72.0)
    recorder.start()
    print("=== Experiment 03: Precision x Fidelity Pareto Frontier ===")

    try:
        devs = ttnn.CreateDevices([0, 1])
        devs[0].enable_program_cache()
        devs[1].enable_program_cache()
        try:
            r0 = sweep_card(devs[0], 0, "e150", recorder)
            r1 = sweep_card(devs[1], 1, "e75", recorder)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        recorder.stop_and_save()

    out = {"experiment": "03_precision_fidelity_pareto", "cards": [r0, r1]}
    (DATA_DIR / "03_precision_pareto_results.json").write_text(json.dumps(out, indent=2))
    print("Saved Experiment 03 results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
