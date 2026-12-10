#!/usr/bin/env python3
"""Novel Experiment 03 (Audited): Precision x Math-Fidelity Pareto Frontier.

Implements audit fixes (#6, #7, #15, #21, #22):
  - Fixes math_approx_mode=False across ALL fidelities (eliminates LoFi approx confound)
  - Samples power, AICLK, and temperature from the background 4Hz recorder rows (no hot-loop sysfs reads)
  - Measures post-open idle floor first and reports board power, marginal power, AICLK,
    TFLOP/s per GHz, TFLOP/s per board Watt, and TFLOP/s per marginal Watt
  - Randomizes config order and runs 3 repeats per config (reporting medians & spread)
  - See Experiment 07 for full single-factor accuracy confound isolation
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
    wait_until_below,
    window_mean,
)

MATRIX_N = 2048
FLOPS = 2.0 * MATRIX_N * MATRIX_N * MATRIX_N
REPEATS = 3
WINDOW_S = 6.0
START_TEMP_C = {0: 42.0, 1: 60.0}


def sweep_card(dev, device_id: int, label: str, idle_floor_w: float, recorder) -> Dict[str, object]:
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
    a_fp32 = torch.randn((MATRIX_N, MATRIX_N), dtype=torch.float32) * 0.05
    b_fp32 = torch.randn((MATRIX_N, MATRIX_N), dtype=torch.float32) * 0.05
    ref_flat = (a_fp32.double() @ b_fp32.double()).flatten()

    # Randomized schedule across repeats to prevent monotonic thermal drift bias
    rng = random.Random(300 + device_id)
    plan = [c for _ in range(REPEATS) for c in rng.sample(configs, len(configs))]
    runs_by_label: Dict[str, List[Dict[str, float]]] = {}
    acc_by_label: Dict[str, Tuple[float, float]] = {}

    recorder.set_watch_devices([device_id])
    try:
        for dt_name, dt_val, fid_name, fid_val in plan:
            check_guard(recorder)
            cfg_label = f"{dt_name}/{fid_name}"
            recorder.set_phase(f"cool_{label}")
            _, _reached = wait_until_below(recorder, START_TEMP_C[device_id], timeout_s=60.0, device_id=device_id)
            recorder.set_phase(f"{label}_{dt_name}_{fid_name}")

            compute_cfg = ttnn.init_device_compute_kernel_config(
                dev.arch(), math_fidelity=fid_val, math_approx_mode=False
            )
            a_tt = ttnn.from_torch(a_fp32, dtype=dt_val, layout=ttnn.TILE_LAYOUT, device=dev)
            b_tt = ttnn.from_torch(b_fp32, dtype=dt_val, layout=ttnn.TILE_LAYOUT, device=dev)

            c_tt = ttnn.matmul(a_tt, b_tt, compute_kernel_config=compute_cfg, dtype=dt_val)
            ttnn.synchronize_device(dev)
            if cfg_label not in acc_by_label:
                c_out = ttnn.to_torch(c_tt).double().flatten()
                pcc = torch.corrcoef(torch.stack([c_out, ref_flat]))[0, 1].item()
                rel_l2 = (torch.norm(c_out - ref_flat) / torch.norm(ref_flat)).item()
                acc_by_label[cfg_label] = (pcc, rel_l2)
            c_tt.deallocate(True)

            # 2s warmup to reach steady-state power/clock before measurement window
            t_w = time.perf_counter()
            while (time.perf_counter() - t_w) < 2.0:
                check_guard(recorder)
                outs = [ttnn.matmul(a_tt, b_tt, compute_kernel_config=compute_cfg, dtype=dt_val) for _ in range(8)]
                ttnn.synchronize_device(dev)
                for o in outs:
                    o.deallocate(True)

            t_lo = recorder.now_elapsed()
            t0 = time.perf_counter()
            iters = 0
            while (time.perf_counter() - t0) < WINDOW_S:
                check_guard(recorder)
                outs = [ttnn.matmul(a_tt, b_tt, compute_kernel_config=compute_cfg, dtype=dt_val) for _ in range(8)]
                ttnn.synchronize_device(dev)
                for o in outs:
                    o.deallocate(True)
                iters += 8
            dt = time.perf_counter() - t0
            t_hi = recorder.now_elapsed()

            a_tt.deallocate(True)
            b_tt.deallocate(True)

            rows = recorder.snapshot_rows()
            avg_w = window_mean(rows, device_id, "power_w", t_lo, t_hi) or 0.0
            avg_clk = window_mean(rows, device_id, "aiclk_mhz", t_lo, t_hi) or 0.0
            avg_temp = window_mean(rows, device_id, "temp_c", t_lo, t_hi) or 0.0
            tflops = (iters * FLOPS) / max(dt, 1e-6) / 1e12
            marg_w = max(avg_w - idle_floor_w, 0.0)
            runs_by_label.setdefault(cfg_label, []).append(
                {
                    "tflops": tflops,
                    "avg_power_w": avg_w,
                    "marginal_power_w": marg_w,
                    "avg_aiclk_mhz": avg_clk,
                    "tflops_per_ghz": tflops / (avg_clk / 1000.0) if avg_clk > 0 else 0.0,
                    "tflops_per_watt": tflops / avg_w if avg_w > 0 else None,
                    "tflops_per_marginal_watt": tflops / marg_w if marg_w > 1.0 else None,
                    "avg_temp_c": avg_temp,
                }
            )
    finally:
        recorder.set_watch_devices(None)

    entries: List[Dict[str, object]] = []
    for dt_name, _, fid_name, _ in configs:
        cfg_label = f"{dt_name}/{fid_name}"
        rlist = runs_by_label.get(cfg_label, [])
        if not rlist:
            continue
        pcc, rel_l2 = acc_by_label[cfg_label]
        tf_s = summarize([r["tflops"] for r in rlist])
        pw_s = summarize([r["avg_power_w"] for r in rlist])
        mpw_s = summarize([r["marginal_power_w"] for r in rlist])
        clk_s = summarize([r["avg_aiclk_mhz"] for r in rlist])
        tfg_s = summarize([r["tflops_per_ghz"] for r in rlist])
        tfw_s = summarize([r["tflops_per_watt"] for r in rlist])
        tfmw_s = summarize([r["tflops_per_marginal_watt"] for r in rlist])
        tmp_s = summarize([r["avg_temp_c"] for r in rlist])

        row = {
            "dtype": dt_name,
            "fidelity": fid_name,
            "label": cfg_label,
            "math_approx_mode": False,
            "tflops": round(tf_s["median"], 3),
            "tflops_stats": tf_s,
            "pcc_vs_fp64": round(pcc, 6),
            "rel_l2_error": round(rel_l2, 6),
            "avg_power_w": round(pw_s["median"], 2),
            "marginal_power_w": round(mpw_s["median"], 2),
            "avg_aiclk_mhz": round(clk_s["median"], 1),
            "tflops_per_ghz": round(tfg_s["median"], 3),
            "tflops_per_watt": round(tfw_s["median"], 4) if tfw_s.get("n") else None,
            "tflops_per_marginal_watt": round(tfmw_s["median"], 4) if tfmw_s.get("n") else None,
            "max_window_mean_temp_c": round(tmp_s["max"], 2) if tmp_s.get("n") else None,
            "peak_temp_c": round(tmp_s["max"], 2) if tmp_s.get("n") else None,
        }
        entries.append(row)
        print(
            f"  [{label}] {cfg_label:16s} | {row['tflops']:5.2f} TF | {row['avg_aiclk_mhz']:6.1f} MHz ({row['tflops_per_ghz']:5.2f} TF/GHz) | "
            f"{row['avg_power_w']:5.1f}W (marg {row['marginal_power_w']:4.1f}W -> {row['tflops_per_marginal_watt']:.3f} TF/W) | L2={rel_l2:.4f}"
        )

    return {
        "device_id": device_id,
        "card_type": label,
        "matrix_n": MATRIX_N,
        "post_open_idle_floor_w": round(idle_floor_w, 2),
        "entries": entries,
    }


def main() -> int:
    recorder = make_recorder("03_precision_pareto")
    recorder.start()
    print("=== Experiment 03 (Audited): Precision x Fidelity Pareto Frontier ===")
    cards: List[Dict[str, object]] = []
    aborted = None

    try:
        devs = ttnn.CreateDevices([0, 1])
        try:
            verify_device_mapping(devs)
            devs[0].enable_program_cache()
            devs[1].enable_program_cache()
            recorder.set_phase("idle_post_open")
            t_lo = recorder.now_elapsed()
            time.sleep(10.0)
            t_hi = recorder.now_elapsed()
            rows = recorder.snapshot_rows()
            floor0 = window_mean(rows, 0, "power_w", t_lo, t_hi) or 0.0
            floor1 = window_mean(rows, 1, "power_w", t_lo, t_hi) or 0.0
            print(f"  Measured post-open idle floors: e150={floor0:.1f}W, e75={floor1:.1f}W")

            cards.append(sweep_card(devs[0], 0, "e150", floor0, recorder))
            cards.append(sweep_card(devs[1], 1, "e75", floor1, recorder))
        except ThermalAbort as e:
            aborted = str(e)
            print("THERMAL ABORT:", e)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        recorder.stop_and_save()
        save_json(
            "03_precision_pareto_results.json",
            {"experiment": "03_precision_fidelity_pareto", "aborted": aborted, "cards": cards},
        )
    print("Saved Experiment 03 results.")
    return 0 if aborted is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
