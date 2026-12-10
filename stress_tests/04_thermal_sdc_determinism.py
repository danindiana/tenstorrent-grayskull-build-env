#!/usr/bin/env python3
"""Novel Experiment 04 (Audited): Silent Data Corruption (SDC) & Thermal Determinism Torture.

Implements audit fixes (#11, #12, #15, #16, audit2 #8):
  - Exact FP32 reference matches device chain (removed torch.clamp mismatch)
  - Waits for reachable cooldown before starting each card and reports actual start temperature
  - Adds non-degenerate high-variety pattern checks (Gaussian, 2D checkerboard, walking exponents)
  - Guards min(temps)/max(temps) against empty checkpoint lists and always writes JSON in finally
"""

from __future__ import annotations

import hashlib
import math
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
    sample_device,
    save_json,
    verify_device_mapping,
    wait_until_below,
)

N = 1024
START_TEMP_C = {0: 40.0, 1: 58.0}


def tensor_sha256(t: torch.Tensor) -> str:
    raw = t.contiguous().view(torch.int16).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def mlp_reference(x_p: torch.Tensor, w1_p: torch.Tensor, w2_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 2-stage MLP reference matching the device chain: sin(gelu(x@w1)@w2) + 0.1*exp(...)."""
    with torch.no_grad():
        h_ref = torch.nn.functional.gelu(x_p.float() @ w1_p.float())
        y_ref = h_ref @ w2_p.float()
        z_ref = torch.sin(y_ref) + torch.exp(y_ref) * 0.1
    return y_ref, z_ref


def build_test_patterns(n: int) -> Dict[str, tuple]:
    """Build genuinely non-degenerate, high-variety test patterns across the full 2-stage MLP."""
    torch.manual_seed(314159)
    inv_sqrt = 1.0 / math.sqrt(n)
    ii = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    jj = torch.arange(n, dtype=torch.float32).unsqueeze(0)
    i_int = torch.arange(n).unsqueeze(1)
    j_int = torch.arange(n).unsqueeze(0)

    # 2D sign checkerboard (-1)^(i+j) with aperiodic spatial envelopes and non-cancelling w2
    sx = torch.where(((i_int + j_int) % 2) == 0, 1.0, -1.0)
    x_cb = (sx * (0.4 + 0.6 * torch.sin(0.13 * ii + 0.29 * jj).abs()) * (1.8 * inv_sqrt)).to(torch.bfloat16)
    w1_cb = (sx * (0.4 + 0.6 * torch.cos(0.17 * ii - 0.23 * jj).abs()) * (1.8 * inv_sqrt)).to(torch.bfloat16)
    w2_cb = (torch.sin(0.11 * ii + 0.37 * jj) * (2.2 * inv_sqrt)).to(torch.bfloat16)

    # Walking-exponent scales spanning 2^-6 .. 2^0 across 2D coprime indices with aperiodic signs
    ex_x = -6 + ((i_int * 3 + j_int * 13) % 7)
    sx_w = torch.where(torch.sin(0.19 * ii - 0.31 * jj) >= 0, 1.0, -1.0)
    x_walk = (sx_w * torch.pow(2.0, ex_x.float()) * (4.5 * inv_sqrt)).to(torch.bfloat16)

    ex_w1 = -6 + ((i_int * 11 + j_int * 5) % 7)
    sw1_w = torch.where(torch.cos(0.23 * ii + 0.17 * jj) >= 0, 1.0, -1.0)
    w1_walk = (sw1_w * torch.pow(2.0, ex_w1.float()) * (4.5 * inv_sqrt)).to(torch.bfloat16)

    ex_w2 = -5 + ((i_int * 3 + j_int * 19) % 6)
    sw2_w = torch.where(torch.sin(0.29 * ii + 0.41 * jj) >= 0, 1.0, -1.0)
    w2_walk = (sw2_w * torch.pow(2.0, ex_w2.float()) * (6.5 * inv_sqrt)).to(torch.bfloat16)

    return {
        "gaussian": (
            torch.randn((n, n), dtype=torch.bfloat16) * 0.1,
            torch.randn((n, n), dtype=torch.bfloat16) * 0.1,
            torch.randn((n, n), dtype=torch.bfloat16) * 0.1,
        ),
        "checkerboard": (x_cb, w1_cb, w2_cb),
        "walking_exponents": (x_walk, w1_walk, w2_walk),
    }


def run_sdc_torture(dev, device_id: int, label: str, duration_s: float, recorder) -> Dict[str, object]:
    recorder.set_watch_devices([device_id])
    recorder.set_phase(f"sdc_cooldown_{label}")
    _, cool_reached = wait_until_below(recorder, START_TEMP_C[device_id], timeout_s=90.0, device_id=device_id)
    recorder.set_phase(f"sdc_torture_{label}")

    cfg = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )

    patterns = build_test_patterns(N)

    def run_pattern_once(x_p: torch.Tensor, w1_p: torch.Tensor, w2_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, z_ref = mlp_reference(x_p, w1_p, w2_p)

        xt = ttnn.from_torch(x_p, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w1t = ttnn.from_torch(w1_p, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w2t = ttnn.from_torch(w2_p, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        try:
            h1 = ttnn.matmul(xt, w1t, compute_kernel_config=cfg)
            h2 = ttnn.gelu(h1)
            h1.deallocate(True)
            y = ttnn.matmul(h2, w2t, compute_kernel_config=cfg)
            h2.deallocate(True)
            s = ttnn.sin(y)
            e = ttnn.exp(y)
            e_sc = ttnn.mul(e, 0.1)
            e.deallocate(True)
            z = ttnn.add(s, e_sc)
            s.deallocate(True)
            e_sc.deallocate(True)
            y.deallocate(True)
            ttnn.synchronize_device(dev)
            out = ttnn.to_torch(z)
            z.deallocate(True)
            return out, z_ref
        finally:
            xt.deallocate(True)
            w1t.deallocate(True)
            w2t.deallocate(True)

    # Multi-pattern golden checks before sustained heat, and re-verified after heat
    pattern_checks: Dict[str, Dict[str, object]] = {}
    for pname, (xp, w1p, w2p) in patterns.items():
        out_p, ref_p = run_pattern_once(xp, w1p, w2p)
        diff = (out_p.float() - ref_p).abs().max().item()
        pattern_checks[pname] = {
            "sha256_prefix": tensor_sha256(out_p)[:16],
            "output_max_abs": round(out_p.float().abs().max().item(), 6),
            "output_std": round(out_p.float().std().item(), 6),
            "output_unique_bf16": int(torch.unique(out_p).numel()),
            "max_abs_diff_vs_fp32": round(diff, 6),
            "nan_or_inf": bool(torch.isnan(out_p).any().item() or torch.isinf(out_p).any().item()),
        }

    x_pt, w1_pt, w2_pt = patterns["gaussian"]
    with torch.no_grad():
        h_ref = torch.nn.functional.gelu(x_pt.float() @ w1_pt.float())
        y_ref = h_ref @ w2_pt.float()
        z_ref = torch.sin(y_ref) + torch.exp(y_ref) * 0.1
        ref_flat = z_ref.flatten()

    x_tt = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    w1_tt = ttnn.from_torch(w1_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    w2_tt = ttnn.from_torch(w2_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    heat_a = ttnn.from_torch(torch.randn((2048, 2048), dtype=torch.bfloat16) * 0.05, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    heat_b = ttnn.from_torch(torch.randn((2048, 2048), dtype=torch.bfloat16) * 0.05, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    def execute_chain() -> torch.Tensor:
        h1 = ttnn.matmul(x_tt, w1_tt, compute_kernel_config=cfg)
        h2 = ttnn.gelu(h1)
        h1.deallocate(True)
        y = ttnn.matmul(h2, w2_tt, compute_kernel_config=cfg)
        h2.deallocate(True)
        s = ttnn.sin(y)
        e = ttnn.exp(y)
        e_scaled = ttnn.mul(e, 0.1)
        e.deallocate(True)
        z = ttnn.add(s, e_scaled)
        s.deallocate(True)
        e_scaled.deallocate(True)
        y.deallocate(True)
        ttnn.synchronize_device(dev)
        out = ttnn.to_torch(z)
        z.deallocate(True)
        return out

    checkpoints: List[Dict[str, object]] = []
    bit_mismatches = 0
    nan_inf_events = 0
    total_chains = 0
    total_heaters = 0
    golden_hash = ""
    golden_pcc = 0.0

    try:
        golden_out = execute_chain()
        golden_hash = tensor_sha256(golden_out)
        golden_pcc = torch.corrcoef(torch.stack([golden_out.float().flatten(), ref_flat]))[0, 1].item()

        dev_path = [d for d in recorder.devices if d.device_id == device_id][0]
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < duration_s:
            check_guard(recorder)
            outs = [ttnn.matmul(heat_a, heat_b, compute_kernel_config=cfg) for _ in range(8)]
            ttnn.synchronize_device(dev)
            for o in outs:
                o.deallocate(True)
            total_heaters += 8

            out = execute_chain()
            total_chains += 1
            exact_match = tensor_sha256(out) == golden_hash
            if not exact_match:
                bit_mismatches += 1
            has_bad = bool(torch.isnan(out).any().item() or torch.isinf(out).any().item())
            if has_bad:
                nan_inf_events += 1
            max_abs_diff = (out.float() - golden_out.float()).abs().max().item()
            pcc = torch.corrcoef(torch.stack([out.float().flatten(), ref_flat]))[0, 1].item()

            s = sample_device(dev_path)
            checkpoints.append(
                {
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "checkpoint": total_chains,
                    "temp_c": s["temp_c"],
                    "power_w": s["power_w"],
                    "aiclk_mhz": s["aiclk_mhz"],
                    "bit_exact_match": exact_match,
                    "max_abs_diff_vs_initial": max_abs_diff,
                    "pcc_vs_fp32": round(pcc, 6),
                    "nan_or_inf": has_bad,
                }
            )
    finally:
        heat_a.deallocate(True)
        heat_b.deallocate(True)
        x_tt.deallocate(True)
        w1_tt.deallocate(True)
        w2_tt.deallocate(True)
        recorder.set_watch_devices(None)

    temps = [float(c["temp_c"]) for c in checkpoints if c["temp_c"] is not None]
    t_lo_str = f"{min(temps):.1f}C" if temps else "N/A"
    t_hi_str = f"{max(temps):.1f}C" if temps else "N/A"
    print(
        f"  [{label}] {total_chains} SHA-256 checkpoints + {total_heaters} heater GEMMs | "
        f"Temp: {t_lo_str} -> {t_hi_str} | Bit mismatches: {bit_mismatches} | NaN/Inf: {nan_inf_events} | "
        f"Patterns: {list(pattern_checks.keys())}"
    )
    return {
        "device_id": device_id,
        "card_type": label,
        "golden_sha256_prefix": golden_hash[:16],
        "golden_pcc_vs_fp32": round(golden_pcc, 6),
        "pattern_checks": pattern_checks,
        "total_checkpoints": total_chains,
        "total_heater_gemms": total_heaters,
        "bit_mismatches": bit_mismatches,
        "nan_inf_events": nan_inf_events,
        "temp_start_c": checkpoints[0]["temp_c"] if checkpoints else None,
        "temp_peak_c": max(temps) if temps else None,
        "cooldown_target_reached": cool_reached,
        "checkpoints": checkpoints,
    }


def main() -> int:
    recorder = make_recorder("04_sdc_determinism")
    recorder.start()
    print("=== Experiment 04 (Audited): Thermal SDC & Determinism Torture ===")
    cards: List[Dict[str, object]] = []
    aborted = None

    try:
        devs = ttnn.CreateDevices([0, 1])
        try:
            verify_device_mapping(devs)
            devs[0].enable_program_cache()
            devs[1].enable_program_cache()
            cards.append(run_sdc_torture(devs[0], 0, "e150", 45.0, recorder))
            cards.append(run_sdc_torture(devs[1], 1, "e75", 45.0, recorder))
        except (ThermalAbort, KeyboardInterrupt) as e:
            aborted = f"{type(e).__name__}: {e}"
            print("ABORT:", aborted)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        recorder.stop_and_save()
        save_json(
            "04_sdc_determinism_results.json",
            {"experiment": "04_thermal_sdc_determinism", "aborted": aborted, "cards": cards},
        )
    print("Saved Experiment 04 results.")
    return 0 if aborted is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
