#!/usr/bin/env python3
"""Test 11: Validate GEMM timing - are the >30 TFLOP/s e150 readings real? (audit2 #1)

Exp 02 (regenerated) reports e150 bf16/HiFi4 batched GEMM at 33.6 TF (N=3072) and 30.3 TF
(N=4096), versus 20.9 TF sustained in Exp 01 at the same dtype/fidelity. Single-shot N=4096
also moved 19.1 -> 29.8 TF between two runs of the same code. For each card, N and fidelity,
this test checks that the work is really being done and really being timed:

  1. Correctness: PCC of the device output vs an FP32 CPU reference (proves the op ran on this data).
  2. Count linearity: wall time for k in {4, 8, 16, 32} independent GEMMs + one sync.
     A real measurement gives time = t0 + k * t_gemm with R^2 ~ 1; async or elided work does not.
  3. Dependent chain: c_{i+1} = c_i @ b with b scaled by 1/sqrt(N); every GEMM needs the
     previous result, so nothing can overlap or be skipped.
  4. Readback fence: k GEMMs + to_torch(last) vs k GEMMs + synchronize_device (should agree).
  5. TF per GHz using recorder AICLK, flagging N whose TF/GHz exceeds N=2048's by >25%.

NOT RUN YET. ~4 min, short bursts only. Output: data/11_gemm_timing_validation_results.json
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import ThermalAbort, check_guard, make_recorder, save_json, verify_device_mapping, window_mean

DIMS = [2048, 3072, 4096]
FIDS = [("HiFi4", ttnn.MathFidelity.HiFi4), ("LoFi", ttnn.MathFidelity.LoFi)]
COUNTS = [4, 8, 16, 32]
REPEATS = 5
CHAIN_LEN = 16
TF_PER_GHZ_TOLERANCE = 1.25


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1].item()


def timed_batch(dev, a, b, cfg, k: int, fence: str) -> float:
    t0 = time.perf_counter()
    outs = [ttnn.matmul(a, b, compute_kernel_config=cfg) for _ in range(k)]
    if fence == "sync":
        ttnn.synchronize_device(dev)
    else:  # "readback": forces completion of the last output through the D2H path
        _ = ttnn.to_torch(outs[-1])
    dt = time.perf_counter() - t0
    for o in outs:
        o.deallocate(True)
    return dt


def timed_chain(dev, a, b, cfg, length: int) -> float:
    t0 = time.perf_counter()
    c = ttnn.matmul(a, b, compute_kernel_config=cfg)
    for _ in range(length - 1):
        nxt = ttnn.matmul(c, b, compute_kernel_config=cfg)
        c.deallocate(True)
        c = nxt
    ttnn.synchronize_device(dev)
    dt = time.perf_counter() - t0
    c.deallocate(True)
    return dt


def validate_card(dev, device_id: int, label: str, rec) -> Dict[str, object]:
    rec.set_watch_devices(None)  # keep every card under the guard
    points: List[Dict[str, object]] = []
    for fid_name, fid in FIDS:
        cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid, math_approx_mode=False)
        for n in DIMS:
            check_guard(rec)
            rec.set_phase(f"t11_{label}_{fid_name}_N{n}")
            flops = 2.0 * n**3
            torch.manual_seed(1100 + n)
            a_pt = torch.randn((n, n), dtype=torch.bfloat16)
            b_pt = (torch.randn((n, n), dtype=torch.float32) / n**0.5).to(torch.bfloat16)  # keeps chain magnitudes ~O(1)
            a = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            b = ttnn.from_torch(b_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            try:
                # 1. correctness (also warms up / compiles the program)
                c = ttnn.matmul(a, b, compute_kernel_config=cfg)
                out = ttnn.to_torch(c)
                c.deallocate(True)
                ref = a_pt.float() @ b_pt.float()
                out_pcc = pcc(out, ref)
                shape_ok = tuple(out.shape[-2:]) == (n, n)

                # 2 + 4. count linearity with both fences
                t_lo = rec.now_elapsed()
                lin: Dict[str, Dict[int, float]] = {"sync": {}, "readback": {}}
                for fence in ("sync", "readback"):
                    for k in COUNTS:
                        check_guard(rec)
                        lin[fence][k] = statistics.median(timed_batch(dev, a, b, cfg, k, fence) for _ in range(REPEATS))
                ks = np.array(COUNTS, dtype=float)
                ts = np.array([lin["sync"][k] for k in COUNTS])
                slope, intercept = np.polyfit(ks, ts, 1)
                pred = slope * ks + intercept
                r2 = 1.0 - float(((ts - pred) ** 2).sum() / max(((ts - ts.mean()) ** 2).sum(), 1e-30))

                # 3. dependent chain
                chain_s = statistics.median(timed_chain(dev, a, b, cfg, CHAIN_LEN) for _ in range(3))
                t_hi = rec.now_elapsed()
            finally:
                a.deallocate(True)
                b.deallocate(True)

            clk = window_mean(rec.snapshot_rows(), device_id, "aiclk_mhz", t_lo, t_hi)
            tf_slope = flops / slope / 1e12 if slope > 0 else float("nan")
            tf_chain = flops * CHAIN_LEN / chain_s / 1e12
            tf_batch16 = flops * 16 / lin["sync"][16] / 1e12
            row = {
                "fidelity": fid_name,
                "matrix_n": n,
                "output_pcc_vs_fp32": round(out_pcc, 6),
                "output_shape_ok": shape_ok,
                "sync_times_s": {str(k): round(v, 6) for k, v in lin["sync"].items()},
                "readback_times_s": {str(k): round(v, 6) for k, v in lin["readback"].items()},
                "linear_fit_slope_ms": round(slope * 1e3, 4),
                "linear_fit_intercept_ms": round(intercept * 1e3, 4),
                "linear_fit_r2": round(r2, 5),
                "tflops_from_slope": round(tf_slope, 3),
                "tflops_batch16_as_exp02": round(tf_batch16, 3),
                "tflops_dependent_chain": round(tf_chain, 3),
                "fence_disagreement_pct_k32": round(100 * (lin["readback"][32] - lin["sync"][32]) / lin["sync"][32], 2),
                "mean_aiclk_mhz": round(clk, 1) if clk else None,
                "tflops_per_ghz_chain": round(tf_chain / (clk / 1000.0), 3) if clk else None,
            }
            points.append(row)
            print(
                f"  [{label}] {fid_name:5s} N={n} PCC={out_pcc:.5f} R2={r2:.4f} | slope {tf_slope:5.2f} TF | "
                f"batch16 {tf_batch16:5.2f} TF | chain {tf_chain:5.2f} TF | AICLK {clk or 0:.0f} MHz"
            )

    # Consistency verdicts per fidelity, relative to N=2048
    verdicts = []
    for fid_name, _ in FIDS:
        rows = {r["matrix_n"]: r for r in points if r["fidelity"] == fid_name}
        base = rows.get(2048, {}).get("tflops_per_ghz_chain")
        for n, r in rows.items():
            issues = []
            if r["output_pcc_vs_fp32"] < 0.99 or not r["output_shape_ok"]:
                issues.append("output_incorrect")
            if r["linear_fit_r2"] < 0.99:
                issues.append("time_not_linear_in_count")
            if abs(r["fence_disagreement_pct_k32"]) > 10:
                issues.append("sync_vs_readback_disagree")
            if r["tflops_batch16_as_exp02"] > 1.15 * r["tflops_dependent_chain"]:
                issues.append("batched_exceeds_dependent_chain")
            if base and r["tflops_per_ghz_chain"] and r["tflops_per_ghz_chain"] > TF_PER_GHZ_TOLERANCE * base:
                issues.append("tf_per_ghz_exceeds_n2048")
            verdicts.append({"fidelity": fid_name, "matrix_n": n, "issues": issues, "trustworthy": not issues})
    return {"device_id": device_id, "card_type": label, "points": points, "verdicts": verdicts}


def main() -> int:
    rec = make_recorder("11_gemm_timing_validation")
    rec.start()
    print("=== Test 11: GEMM timing validation ===")
    out: Dict[str, object] = {"experiment": "11_gemm_timing_validation", "aborted": None, "cards": []}
    try:
        devs = ttnn.CreateDevices([0, 1])
        try:
            verify_device_mapping(devs)
            devs[0].enable_program_cache()
            devs[1].enable_program_cache()
            out["cards"].append(validate_card(devs[0], 0, "e150", rec))
            out["cards"].append(validate_card(devs[1], 1, "e75", rec))
        except (ThermalAbort, KeyboardInterrupt) as e:
            out["aborted"] = f"{type(e).__name__}: {e}"
            print("ABORT:", out["aborted"])
        finally:
            ttnn.CloseDevices(devs)
    finally:
        rec.stop_and_save()
        save_json("11_gemm_timing_validation_results.json", out)
    return 0 if out["aborted"] is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
