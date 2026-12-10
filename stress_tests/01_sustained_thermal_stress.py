#!/usr/bin/env python3
"""Experiment 01: Sustained Compute & Thermal Stress Test (e150 solo, e75 solo, dual simultaneous).

Runs back-to-back large GEMM (2048x2048 bfloat16, HiFi4) with program caching enabled to
drive high Tensix utilization and power draw, recording 4Hz temperature, power, current,
Vcore, AICLK, and rolling TFLOP/s across five phases:
  1. baseline_idle      (10s)
  2. e150_solo_stress   (60s)
  3. cooldown_1         (20s)
  4. e75_solo_stress    (60s)
  5. cooldown_2         (20s)
  6. dual_simultaneous  (60s)
  7. final_cooldown     (25s)
"""

from __future__ import annotations

import csv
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
MATRIX_N = 2048
FLOPS_PER_GEMM = 2.0 * MATRIX_N * MATRIX_N * MATRIX_N
BATCH_DISPATCH = 4


def run_solo_phase(
    dev,
    device_id: int,
    label: str,
    duration_s: float,
    recorder: TelemetryRecorder,
    phase_name: str,
    perf_rows: List[Dict[str, object]],
    t_global_start: float,
) -> Dict[str, object]:
    recorder.set_phase(phase_name)
    compute_cfg = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    torch.manual_seed(100 + device_id)
    a = ttnn.from_torch(
        torch.randn((MATRIX_N, MATRIX_N), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
    )
    b = ttnn.from_torch(
        torch.randn((MATRIX_N, MATRIX_N), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
    )
    # Warmup compile & cache program
    c = ttnn.matmul(a, b, compute_kernel_config=compute_cfg)
    ttnn.synchronize_device(dev)
    c.deallocate(True)

    total_iters = 0
    t_phase_start = time.perf_counter()
    window_start = t_phase_start
    window_iters = 0

    while (time.perf_counter() - t_phase_start) < duration_s:
        if recorder.thermal_tripped:
            print(f"  [THERMAL GUARD] Stopping {phase_name}: {recorder.trip_reason}")
            break
        outs = [ttnn.matmul(a, b, compute_kernel_config=compute_cfg) for _ in range(BATCH_DISPATCH)]
        ttnn.synchronize_device(dev)
        for o in outs:
            o.deallocate(True)
        total_iters += BATCH_DISPATCH
        window_iters += BATCH_DISPATCH

        now = time.perf_counter()
        if (now - window_start) >= 2.0:
            dt = now - window_start
            tflops = (window_iters * FLOPS_PER_GEMM) / dt / 1e12
            perf_rows.append(
                {
                    "elapsed_s": round(now - t_global_start, 3),
                    "phase": phase_name,
                    "device_id": device_id,
                    "card_type": label,
                    "window_tflops": round(tflops, 3),
                    "window_gemms_per_s": round(window_iters / dt, 2),
                }
            )
            window_start = now
            window_iters = 0

    total_dt = time.perf_counter() - t_phase_start
    avg_tflops = (total_iters * FLOPS_PER_GEMM) / max(total_dt, 1e-6) / 1e12
    a.deallocate(True)
    b.deallocate(True)
    print(f"  [{phase_name}] {label}: {total_iters} GEMMs in {total_dt:.1f}s -> {avg_tflops:.2f} TFLOP/s")
    return {
        "phase": phase_name,
        "device_id": device_id,
        "card_type": label,
        "matrix_n": MATRIX_N,
        "total_gemms": total_iters,
        "duration_s": round(total_dt, 2),
        "avg_tflops": round(avg_tflops, 3),
        "thermal_guard_triggered": recorder.thermal_tripped,
    }


def run_dual_phase(
    dev0,
    dev1,
    duration_s: float,
    recorder: TelemetryRecorder,
    phase_name: str,
    perf_rows: List[Dict[str, object]],
    t_global_start: float,
) -> Dict[str, object]:
    recorder.set_phase(phase_name)
    cfg0 = ttnn.init_device_compute_kernel_config(
        dev0.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    cfg1 = ttnn.init_device_compute_kernel_config(
        dev1.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    torch.manual_seed(2026)
    x_pt = torch.randn((MATRIX_N, MATRIX_N), dtype=torch.bfloat16)
    y_pt = torch.randn((MATRIX_N, MATRIX_N), dtype=torch.bfloat16)
    a0 = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0)
    b0 = ttnn.from_torch(y_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0)
    a1 = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)
    b1 = ttnn.from_torch(y_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)

    # Warmup
    c0 = ttnn.matmul(a0, b0, compute_kernel_config=cfg0)
    c1 = ttnn.matmul(a1, b1, compute_kernel_config=cfg1)
    ttnn.synchronize_device(dev0)
    ttnn.synchronize_device(dev1)
    c0.deallocate(True)
    c1.deallocate(True)

    # Dispatch 3 GEMMs to e150 for every 2 GEMMs to e75 (proportional to 108*1202 vs 88*1000 ~ 1.48x)
    e150_batch = 3
    e75_batch = 2
    iters0 = 0
    iters1 = 0
    t_phase_start = time.perf_counter()
    window_start = t_phase_start
    w0 = 0
    w1 = 0

    while (time.perf_counter() - t_phase_start) < duration_s:
        if recorder.thermal_tripped:
            print(f"  [THERMAL GUARD] Stopping {phase_name}: {recorder.trip_reason}")
            break
        outs0 = [ttnn.matmul(a0, b0, compute_kernel_config=cfg0) for _ in range(e150_batch)]
        outs1 = [ttnn.matmul(a1, b1, compute_kernel_config=cfg1) for _ in range(e75_batch)]
        ttnn.synchronize_device(dev0)
        ttnn.synchronize_device(dev1)
        for o in outs0:
            o.deallocate(True)
        for o in outs1:
            o.deallocate(True)
        iters0 += e150_batch
        iters1 += e75_batch
        w0 += e150_batch
        w1 += e75_batch

        now = time.perf_counter()
        if (now - window_start) >= 2.0:
            dt = now - window_start
            tf0 = (w0 * FLOPS_PER_GEMM) / dt / 1e12
            tf1 = (w1 * FLOPS_PER_GEMM) / dt / 1e12
            perf_rows.append(
                {
                    "elapsed_s": round(now - t_global_start, 3),
                    "phase": phase_name,
                    "device_id": 0,
                    "card_type": "e150",
                    "window_tflops": round(tf0, 3),
                    "window_gemms_per_s": round(w0 / dt, 2),
                }
            )
            perf_rows.append(
                {
                    "elapsed_s": round(now - t_global_start, 3),
                    "phase": phase_name,
                    "device_id": 1,
                    "card_type": "e75",
                    "window_tflops": round(tf1, 3),
                    "window_gemms_per_s": round(w1 / dt, 2),
                }
            )
            window_start = now
            w0 = 0
            w1 = 0

    total_dt = time.perf_counter() - t_phase_start
    tf0_avg = (iters0 * FLOPS_PER_GEMM) / max(total_dt, 1e-6) / 1e12
    tf1_avg = (iters1 * FLOPS_PER_GEMM) / max(total_dt, 1e-6) / 1e12
    a0.deallocate(True)
    b0.deallocate(True)
    a1.deallocate(True)
    b1.deallocate(True)
    print(
        f"  [{phase_name}] e150: {tf0_avg:.2f} TFLOP/s ({iters0} GEMMs) | "
        f"e75: {tf1_avg:.2f} TFLOP/s ({iters1} GEMMs) | Combined: {tf0_avg + tf1_avg:.2f} TFLOP/s"
    )
    return {
        "phase": phase_name,
        "duration_s": round(total_dt, 2),
        "e150_gemms": iters0,
        "e75_gemms": iters1,
        "e150_avg_tflops": round(tf0_avg, 3),
        "e75_avg_tflops": round(tf1_avg, 3),
        "combined_avg_tflops": round(tf0_avg + tf1_avg, 3),
        "thermal_guard_triggered": recorder.thermal_tripped,
    }


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    telemetry_csv = DATA_DIR / "01_thermal_stress_telemetry.csv"
    perf_csv = DATA_DIR / "01_thermal_stress_throughput.csv"
    summary_json = DATA_DIR / "01_thermal_stress_summary.json"

    recorder = TelemetryRecorder(telemetry_csv, interval_s=0.25, thermal_limit_c=72.0)
    perf_rows: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []

    print("=== Experiment 01: Sustained Thermal & Throughput Stress Test ===")
    print("Initial temperatures:", recorder.current_temps())

    t_global_start = time.perf_counter()
    recorder.start()

    try:
        recorder.set_phase("baseline_idle")
        print("Phase 1/7: Baseline idle (10s)...")
        time.sleep(10.0)

        devs = ttnn.CreateDevices([0, 1])
        dev0, dev1 = devs[0], devs[1]
        dev0.enable_program_cache()
        dev1.enable_program_cache()

        try:
            print("Phase 2/7: Grayskull e150 solo sustained stress (60s)...")
            summaries.append(
                run_solo_phase(dev0, 0, "e150", 60.0, recorder, "e150_solo_stress", perf_rows, t_global_start)
            )

            recorder.set_phase("cooldown_1")
            print("Phase 3/7: Cooldown 1 (20s)...")
            time.sleep(20.0)

            print("Phase 4/7: Grayskull e75 solo sustained stress (60s)...")
            summaries.append(
                run_solo_phase(dev1, 1, "e75", 60.0, recorder, "e75_solo_stress", perf_rows, t_global_start)
            )

            recorder.set_phase("cooldown_2")
            print("Phase 5/7: Cooldown 2 (20s)...")
            time.sleep(20.0)

            print("Phase 6/7: Dual-card simultaneous stress (60s)...")
            summaries.append(
                run_dual_phase(dev0, dev1, 60.0, recorder, "dual_simultaneous", perf_rows, t_global_start)
            )
        finally:
            ttnn.CloseDevices(devs)

        recorder.set_phase("final_cooldown")
        print("Phase 7/7: Final cooldown (25s)...")
        time.sleep(25.0)
    finally:
        rows = recorder.stop_and_save()

    with perf_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["elapsed_s", "phase", "device_id", "card_type", "window_tflops", "window_gemms_per_s"]
        )
        w.writeheader()
        w.writerows(perf_rows)

    # Aggregate peak & average telemetry per phase per card
    phase_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
    for r in rows:
        ph = str(r["phase"])
        ct = str(r["card_type"])
        phase_stats.setdefault(ph, {}).setdefault(ct, {"temps": [], "powers": [], "currents": [], "aiclks": []})
        if r["temp_c"] is not None:
            phase_stats[ph][ct]["temps"].append(float(r["temp_c"]))
        if r["power_w"] is not None:
            phase_stats[ph][ct]["powers"].append(float(r["power_w"]))
        if r["current_a"] is not None:
            phase_stats[ph][ct]["currents"].append(float(r["current_a"]))
        if r["aiclk_mhz"] is not None:
            phase_stats[ph][ct]["aiclks"].append(float(r["aiclk_mhz"]))

    compact_stats = {}
    for ph, cards in phase_stats.items():
        compact_stats[ph] = {}
        for ct, d in cards.items():
            compact_stats[ph][ct] = {
                "temp_min_c": round(min(d["temps"]), 2) if d["temps"] else None,
                "temp_max_c": round(max(d["temps"]), 2) if d["temps"] else None,
                "temp_avg_c": round(sum(d["temps"]) / len(d["temps"]), 2) if d["temps"] else None,
                "power_avg_w": round(sum(d["powers"]) / len(d["powers"]), 2) if d["powers"] else None,
                "power_max_w": round(max(d["powers"]), 2) if d["powers"] else None,
                "current_max_a": round(max(d["currents"]), 2) if d["currents"] else None,
                "aiclk_max_mhz": round(max(d["aiclks"]), 1) if d["aiclks"] else None,
            }

    out_summary = {
        "experiment": "01_sustained_thermal_stress",
        "thermal_limit_c": 72.0,
        "thermal_tripped": recorder.thermal_tripped,
        "trip_reason": recorder.trip_reason,
        "compute_phases": summaries,
        "telemetry_by_phase": compact_stats,
    }
    summary_json.write_text(json.dumps(out_summary, indent=2))
    print(f"Saved telemetry ({len(rows)} rows), throughput ({len(perf_rows)} windows), and summary JSON.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
