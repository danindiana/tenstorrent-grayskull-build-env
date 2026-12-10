#!/usr/bin/env python3
"""Novel Experiment 04: Silent Data Corruption (SDC), Thermal Drift & Determinism Torture.

Runs a sustained high-intensity mixed FPU + SFPU transformer-MLP torture loop
(matmul -> gelu -> matmul -> exp/sin/sqrt blend) for 45 seconds on each card, while
comparing periodic checkpoints bit-for-bit (SHA-256 over raw bfloat16 bytes) against
the cold-start golden silicon output and verifying PCC against FP32 reference.

Detects any thermal-induced bit flips, NaN/Inf excursions, or non-determinism across
rising silicon temperature on EOL Grayskull hardware.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telemetry import TelemetryRecorder, sample_device

DATA_DIR = Path(__file__).resolve().parent / "data"
N = 1024


def tensor_sha256(t: torch.Tensor) -> str:
    # Raw bfloat16 bit representation via uint16 view
    raw = t.contiguous().view(torch.int16).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def run_sdc_torture(dev, device_id: int, label: str, duration_s: float, recorder: TelemetryRecorder) -> Dict[str, object]:
    recorder.set_phase(f"sdc_torture_{label}")
    cfg = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
    )

    torch.manual_seed(314159)
    x_pt = torch.randn((N, N), dtype=torch.bfloat16) * 0.1
    w1_pt = torch.randn((N, N), dtype=torch.bfloat16) * 0.1
    w2_pt = torch.randn((N, N), dtype=torch.bfloat16) * 0.1

    # FP32 golden reference
    with torch.no_grad():
        h_ref = torch.nn.functional.gelu(x_pt.float() @ w1_pt.float())
        y_ref = h_ref @ w2_pt.float()
        z_ref = torch.sin(y_ref) + torch.exp(torch.clamp(y_ref, -2.0, 2.0)) * 0.1
        ref_flat = z_ref.flatten()

    x_tt = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    w1_tt = ttnn.from_torch(w1_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    w2_tt = ttnn.from_torch(w2_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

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

    # Cold-start golden silicon capture
    golden_out = execute_chain()
    golden_hash = tensor_sha256(golden_out)
    golden_pcc = torch.corrcoef(torch.stack([golden_out.float().flatten(), ref_flat]))[0, 1].item()

    # Also keep a 2048x2048 heater matmul to rapidly raise silicon temperature between checks
    heat_a = ttnn.from_torch(torch.randn((2048, 2048), dtype=torch.bfloat16) * 0.05, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    heat_b = ttnn.from_torch(torch.randn((2048, 2048), dtype=torch.bfloat16) * 0.05, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    dev_path = [d for d in recorder.devices if d.device_id == device_id][0]
    checkpoints: List[Dict[str, object]] = []
    bit_mismatches = 0
    nan_inf_events = 0
    total_chains = 0
    total_heaters = 0

    t0 = time.perf_counter()
    while (time.perf_counter() - t0) < duration_s and not recorder.thermal_tripped:
        # Burst heat on FPU
        outs = [ttnn.matmul(heat_a, heat_b, compute_kernel_config=cfg) for _ in range(8)]
        ttnn.synchronize_device(dev)
        for o in outs:
            o.deallocate(True)
        total_heaters += 8

        # Run full FPU+SFPU deterministic chain and hash raw bf16 output
        out = execute_chain()
        total_chains += 1
        h = tensor_sha256(out)
        exact_match = h == golden_hash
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
                "max_abs_diff_vs_cold": max_abs_diff,
                "pcc_vs_fp32": round(pcc, 6),
                "nan_or_inf": has_bad,
            }
        )

    heat_a.deallocate(True)
    heat_b.deallocate(True)
    x_tt.deallocate(True)
    w1_tt.deallocate(True)
    w2_tt.deallocate(True)

    temps = [c["temp_c"] for c in checkpoints if c["temp_c"] is not None]
    print(
        f"  [{label}] {total_chains} SHA-256 checkpoints + {total_heaters} heater GEMMs | "
        f"Temp: {min(temps):.1f}C -> {max(temps):.1f}C | "
        f"Bit mismatches: {bit_mismatches} | NaN/Inf: {nan_inf_events} | Golden PCC: {golden_pcc:.6f}"
    )
    return {
        "device_id": device_id,
        "card_type": label,
        "golden_sha256_prefix": golden_hash[:16],
        "golden_pcc_vs_fp32": round(golden_pcc, 6),
        "total_checkpoints": total_chains,
        "total_heater_gemms": total_heaters,
        "bit_mismatches": bit_mismatches,
        "nan_inf_events": nan_inf_events,
        "temp_start_c": min(temps) if temps else None,
        "temp_peak_c": max(temps) if temps else None,
        "checkpoints": checkpoints,
    }


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    recorder = TelemetryRecorder(DATA_DIR / "04_sdc_determinism_telemetry.csv", interval_s=0.25, thermal_limit_c=72.0)
    recorder.start()
    print("=== Experiment 04: Silent Data Corruption (SDC) & Thermal Determinism Torture ===")

    try:
        devs = ttnn.CreateDevices([0, 1])
        devs[0].enable_program_cache()
        devs[1].enable_program_cache()
        try:
            r0 = run_sdc_torture(devs[0], 0, "e150", 45.0, recorder)
            r1 = run_sdc_torture(devs[1], 1, "e75", 45.0, recorder)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        recorder.stop_and_save()

    out = {"experiment": "04_thermal_sdc_determinism", "cards": [r0, r1]}
    (DATA_DIR / "04_sdc_determinism_results.json").write_text(json.dumps(out, indent=2))
    print("Saved Experiment 04 results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
