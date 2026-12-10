#!/usr/bin/env python3
"""Experiment 01: Sustained Compute & Thermal Stress Test (audit-hardened).

Implements audit fixes (#4, #5, #15, #17, #18, #19):
  - Clean separation of pre-open idle (250 MHz), device_init, and post-open idle phases
  - Shared single monotonic clock (recorder.now_elapsed()) across telemetry & throughput CSVs
  - Identical input seed across solo and dual phases
  - Device-aware fail-closed thermal guard that raises ThermalAbort immediately on trip
  - Explicit lockstep label for the 3:2 dual phase (see Experiment 08 for free-running dual scaling)
  - Verified sysfs-to-ttnn device mapping and full environment metadata in JSON
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import (
    DATA_DIR,
    ThermalAbort,
    check_guard,
    make_recorder,
    save_json,
    verify_device_mapping,
)

MATRIX_N = 2048
FLOPS_PER_GEMM = 2.0 * MATRIX_N * MATRIX_N * MATRIX_N
BATCH_DISPATCH = 4
COMMON_SEED = 2026


def run_solo_phase(
    dev,
    device_id: int,
    label: str,
    duration_s: float,
    recorder,
    phase_name: str,
    perf_rows: List[Dict[str, object]],
) -> Dict[str, object]:
    recorder.set_watch_devices([device_id])
    recorder.set_phase(phase_name)
    compute_cfg = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    torch.manual_seed(COMMON_SEED)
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
    c = ttnn.matmul(a, b, compute_kernel_config=compute_cfg)
    ttnn.synchronize_device(dev)
    c.deallocate(True)

    total_iters = 0
    t_phase_start = time.perf_counter()
    window_start = t_phase_start
    window_iters = 0

    try:
        while (time.perf_counter() - t_phase_start) < duration_s:
            check_guard(recorder)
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
                        "elapsed_s": recorder.now_elapsed(),
                        "phase": phase_name,
                        "device_id": device_id,
                        "card_type": label,
                        "window_tflops": round(tflops, 3),
                        "window_gemms_per_s": round(window_iters / dt, 2),
                    }
                )
                window_start = now
                window_iters = 0
    finally:
        a.deallocate(True)
        b.deallocate(True)
        recorder.set_watch_devices(None)

    total_dt = time.perf_counter() - t_phase_start
    avg_tflops = (total_iters * FLOPS_PER_GEMM) / max(total_dt, 1e-6) / 1e12
    print(f"  [{phase_name}] {label}: {total_iters} GEMMs in {total_dt:.1f}s -> {avg_tflops:.2f} TFLOP/s")
    return {
        "phase": phase_name,
        "device_id": device_id,
        "card_type": label,
        "matrix_n": MATRIX_N,
        "total_gemms": total_iters,
        "duration_s": round(total_dt, 2),
        "avg_tflops": round(avg_tflops, 3),
    }


def run_dual_lockstep_phase(
    dev0,
    dev1,
    duration_s: float,
    recorder,
    phase_name: str,
    perf_rows: List[Dict[str, object]],
) -> Dict[str, object]:
    recorder.set_watch_devices([0, 1])
    recorder.set_phase(phase_name)
    cfg0 = ttnn.init_device_compute_kernel_config(
        dev0.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    cfg1 = ttnn.init_device_compute_kernel_config(
        dev1.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )
    torch.manual_seed(COMMON_SEED)
    x_pt = torch.randn((MATRIX_N, MATRIX_N), dtype=torch.bfloat16)
    y_pt = torch.randn((MATRIX_N, MATRIX_N), dtype=torch.bfloat16)
    a0 = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0)
    b0 = ttnn.from_torch(y_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0)
    a1 = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)
    b1 = ttnn.from_torch(y_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)

    c0 = ttnn.matmul(a0, b0, compute_kernel_config=cfg0)
    c1 = ttnn.matmul(a1, b1, compute_kernel_config=cfg1)
    ttnn.synchronize_device(dev0)
    ttnn.synchronize_device(dev1)
    c0.deallocate(True)
    c1.deallocate(True)

    e150_batch, e75_batch = 3, 2
    iters0 = iters1 = w0 = w1 = 0
    t_phase_start = time.perf_counter()
    window_start = t_phase_start

    try:
        while (time.perf_counter() - t_phase_start) < duration_s:
            check_guard(recorder)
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
                el = recorder.now_elapsed()
                perf_rows.append(
                    {
                        "elapsed_s": el,
                        "phase": phase_name,
                        "device_id": 0,
                        "card_type": "e150",
                        "window_tflops": round((w0 * FLOPS_PER_GEMM) / dt / 1e12, 3),
                        "window_gemms_per_s": round(w0 / dt, 2),
                    }
                )
                perf_rows.append(
                    {
                        "elapsed_s": el,
                        "phase": phase_name,
                        "device_id": 1,
                        "card_type": "e75",
                        "window_tflops": round((w1 * FLOPS_PER_GEMM) / dt / 1e12, 3),
                        "window_gemms_per_s": round(w1 / dt, 2),
                    }
                )
                window_start = now
                w0 = w1 = 0
    finally:
        a0.deallocate(True)
        b0.deallocate(True)
        a1.deallocate(True)
        b1.deallocate(True)
        recorder.set_watch_devices(None)

    total_dt = time.perf_counter() - t_phase_start
    tf0_avg = (iters0 * FLOPS_PER_GEMM) / max(total_dt, 1e-6) / 1e12
    tf1_avg = (iters1 * FLOPS_PER_GEMM) / max(total_dt, 1e-6) / 1e12
    print(
        f"  [{phase_name}] e150: {tf0_avg:.2f} TF/s ({iters0} GEMMs) | "
        f"e75: {tf1_avg:.2f} TF/s ({iters1} GEMMs) | Combined: {tf0_avg + tf1_avg:.2f} TF/s (lockstep 3:2)"
    )
    return {
        "phase": phase_name,
        "dispatch_mode": "lockstep_3_2",
        "duration_s": round(total_dt, 2),
        "e150_gemms": iters0,
        "e75_gemms": iters1,
        "e150_avg_tflops": round(tf0_avg, 3),
        "e75_avg_tflops": round(tf1_avg, 3),
        "combined_avg_tflops": round(tf0_avg + tf1_avg, 3),
    }


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    perf_csv = DATA_DIR / "01_thermal_stress_throughput.csv"
    recorder = make_recorder("01_thermal_stress")
    perf_rows: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []
    aborted = None

    print("=== Experiment 01 (Audited): Sustained Thermal & Throughput Stress Test ===")
    print("Initial temperatures:", recorder.current_temps())
    recorder.start()

    try:
        recorder.set_phase("baseline_idle_pre_open")
        print("Phase 1/8: Pre-open baseline idle (10s)...")
        time.sleep(10.0)
        check_guard(recorder)

        recorder.set_phase("device_init")
        print("Phase 2/8: Initializing devices via CreateDevices([0, 1])...")
        devs = ttnn.CreateDevices([0, 1])
        try:
            verify_device_mapping(devs)
            dev0, dev1 = devs[0], devs[1]
            dev0.enable_program_cache()
            dev1.enable_program_cache()
            recorder.set_phase("idle_post_open")
            print("Phase 3/8: Post-open idle floor settling (10s)...")
            time.sleep(10.0)
            check_guard(recorder)

            print("Phase 4/8: Grayskull e150 solo sustained stress (60s)...")
            summaries.append(run_solo_phase(dev0, 0, "e150", 60.0, recorder, "e150_solo_stress", perf_rows))

            recorder.set_phase("cooldown_1")
            print("Phase 5/8: Cooldown 1 (20s)...")
            time.sleep(20.0)
            check_guard(recorder)

            print("Phase 6/8: Grayskull e75 solo sustained stress (60s)...")
            summaries.append(run_solo_phase(dev1, 1, "e75", 60.0, recorder, "e75_solo_stress", perf_rows))

            recorder.set_phase("cooldown_2")
            print("Phase 7/8: Cooldown 2 (20s)...")
            time.sleep(20.0)
            check_guard(recorder)

            print("Phase 8/8: Dual-card simultaneous lockstep stress (60s)...")
            summaries.append(run_dual_lockstep_phase(dev0, dev1, 60.0, recorder, "dual_simultaneous", perf_rows))
        finally:
            ttnn.CloseDevices(devs)

        recorder.set_phase("final_cooldown")
        print("Final cooldown (25s)...")
        time.sleep(25.0)
    except ThermalAbort as e:
        aborted = str(e)
        print("THERMAL ABORT:", e)
    finally:
        rows = recorder.stop_and_save()

        with perf_csv.open("w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["elapsed_s", "phase", "device_id", "card_type", "window_tflops", "window_gemms_per_s"]
            )
            w.writeheader()
            w.writerows(perf_rows)

        phase_stats: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
        for r in rows:
            ph, ct = str(r["phase"]), str(r["card_type"])
            d = phase_stats.setdefault(ph, {}).setdefault(ct, {"temps": [], "powers": [], "currents": [], "aiclks": []})
            if r["temp_c"] is not None:
                d["temps"].append(float(r["temp_c"]))
            if r["power_w"] is not None:
                d["powers"].append(float(r["power_w"]))
            if r["current_a"] is not None:
                d["currents"].append(float(r["current_a"]))
            if r["aiclk_mhz"] is not None:
                d["aiclks"].append(float(r["aiclk_mhz"]))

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
                    "aiclk_min_mhz": round(min(d["aiclks"]), 1) if d["aiclks"] else None,
                    "aiclk_max_mhz": round(max(d["aiclks"]), 1) if d["aiclks"] else None,
                    "aiclk_avg_mhz": round(sum(d["aiclks"]) / len(d["aiclks"]), 1) if d["aiclks"] else None,
                }

        save_json(
            "01_thermal_stress_summary.json",
            {
                "experiment": "01_sustained_thermal_stress",
                "thermal_limit_c": recorder.thermal_limit_c,
                "thermal_tripped": recorder.thermal_tripped,
                "trip_reason": recorder.trip_reason,
                "aborted": aborted,
                "compute_phases": summaries,
                "telemetry_by_phase": compact_stats,
            },
        )
        print(f"Saved telemetry ({len(rows)} rows), throughput ({len(perf_rows)} windows), and summary JSON.")
    return 0 if aborted is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
