#!/usr/bin/env python3
"""Test 10: Idle floor, marginal power, and AICLK-aware efficiency (audit #5, #7).

Exp 01 labelled device-init as "idle" and Exp 03 divided throughput by total board power with a
fixed config order, no repeats, and no AICLK record, on an e75 that sits at its ~56 W cap.
This test:

  Part 1 - Idle characterization at three distinct states per card: (a) before CreateDevices,
           (b) immediately after open (settling 30 s), (c) after a stress burst + cooldown.
           Gives the true idle floor of each state.
  Part 2 - For each (dtype, fidelity) config: warm up 3 s, then measure a 10 s window using the
           recorder's 4 Hz rows (power, AICLK, temp) - no sysfs reads in the hot loop. Report
           board power, MARGINAL power (board - idle floor of state (b)), mean AICLK, and
           TFLOP/s normalised to clock (TFLOP/s per GHz) so throttling is separable from format.
  Order is randomized, each config repeated, and a cooldown to a common start temperature
  precedes each window. Cards are measured one at a time with the other idle.

NOT RUN YET. ~10-12 min. Output: data/10_marginal_efficiency_results.json
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import ThermalAbort, check_guard, make_recorder, save_json, summarize, verify_device_mapping, wait_until_below, window_mean

N = 2048
FLOPS = 2.0 * N**3
WARM_S, WINDOW_S, REPEATS = 3.0, 10.0, 3
START_TEMP_C = {0: 42.0, 1: 62.0}  # reachable post-stress equilibria per card (audit2 #10)
CONFIGS = [
    ("bfloat16", ttnn.bfloat16, "HiFi4", ttnn.MathFidelity.HiFi4),
    ("bfloat16", ttnn.bfloat16, "LoFi", ttnn.MathFidelity.LoFi),
    ("bfloat8_b", ttnn.bfloat8_b, "HiFi2", ttnn.MathFidelity.HiFi2),
    ("bfloat8_b", ttnn.bfloat8_b, "LoFi", ttnn.MathFidelity.LoFi),
    ("bfloat4_b", ttnn.bfloat4_b, "LoFi", ttnn.MathFidelity.LoFi),
]


def idle_window(rec, secs: float, label: str) -> Dict[str, Dict[str, float]]:
    rec.set_phase(label)
    t_lo = rec.now_elapsed()
    time.sleep(secs)
    t_hi = rec.now_elapsed()
    rows = rec.snapshot_rows()
    out = {}
    for d in rec.devices:
        out[str(d.device_id)] = {k: window_mean(rows, d.device_id, k, t_lo, t_hi) for k in ("power_w", "temp_c", "aiclk_mhz")}
    return out


def measure_config(dev, device_id: int, rec, dt_name, dt, fid_name, fid) -> Dict[str, object]:
    cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=fid, math_approx_mode=False)  # approx FIXED off: no confound
    torch.manual_seed(99)
    a = ttnn.from_torch(torch.randn((N, N)) * 0.05, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(torch.randn((N, N)) * 0.05, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

    def burst(secs: float) -> int:
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < secs:
            check_guard(rec)
            outs = [ttnn.matmul(a, b, compute_kernel_config=cfg, dtype=dt) for _ in range(8)]
            ttnn.synchronize_device(dev)
            for o in outs:
                o.deallocate(True)
            n += 8
        return n

    burst(WARM_S)
    t_lo = rec.now_elapsed()
    t0 = time.perf_counter()
    n = burst(WINDOW_S)
    dt_s = time.perf_counter() - t0
    t_hi = rec.now_elapsed()
    a.deallocate(True)
    b.deallocate(True)
    rows = rec.snapshot_rows()
    row = {k: window_mean(rows, device_id, k, t_lo, t_hi) for k in ("power_w", "temp_c", "aiclk_mhz")}
    tflops = n * FLOPS / dt_s / 1e12
    return {"tflops": tflops, **row}


def main() -> int:
    rec = make_recorder("10_marginal_efficiency")
    rec.start()
    print("=== Test 10: Idle floor & marginal efficiency ===")
    out: Dict[str, object] = {"experiment": "10_idle_floor_and_marginal_efficiency", "aborted": None}
    try:
        out["idle_a_before_open"] = idle_window(rec, 10.0, "t10_idle_before_open")
        devs = ttnn.CreateDevices([0, 1])
        try:
            verify_device_mapping(devs)
            devs[0].enable_program_cache()
            devs[1].enable_program_cache()
            out["idle_b_after_open"] = idle_window(rec, 30.0, "t10_idle_after_open")
            print("  idle floors (before open / after open):", out["idle_a_before_open"], out["idle_b_after_open"])

            results: Dict[str, Dict[str, Dict[str, List[Dict[str, Optional[float]]]]]] = {"0": {}, "1": {}}
            for dev_idx, label in ((0, "e150"), (1, "e75")):
                rec.set_watch_devices([dev_idx])
                rng = random.Random(7 + dev_idx)
                plan = [c for _ in range(REPEATS) for c in rng.sample(CONFIGS, len(CONFIGS))]
                floor = out["idle_b_after_open"][str(dev_idx)]["power_w"] or 0.0
                for dt_name, dt, fid_name, fid in plan:
                    check_guard(rec)
                    key = f"{dt_name}/{fid_name}"
                    rec.set_phase(f"t10_{label}_{dt_name}_{fid_name}")
                    _, reached = wait_until_below(rec, START_TEMP_C[dev_idx], timeout_s=90, device_id=dev_idx)
                    m = measure_config(devs[dev_idx], dev_idx, rec, dt_name, dt, fid_name, fid)
                    pw = m.get("power_w")
                    clk = m.get("aiclk_mhz")
                    tc = m.get("temp_c")
                    marg = (pw - floor) if pw is not None else None
                    m["marginal_power_w"] = marg
                    m["tflops_per_ghz"] = (m["tflops"] / (clk / 1000.0)) if clk else None
                    m["tflops_per_board_w"] = (m["tflops"] / pw) if pw else None
                    m["tflops_per_marginal_w"] = (m["tflops"] / marg) if (marg is not None and marg > 1.0) else None
                    m["cool_reached"] = reached
                    results[str(dev_idx)].setdefault(key, {"runs": []})["runs"].append(m)  # type: ignore[arg-type]
                    fmt = lambda v, spec=".1f": format(v, spec) if v is not None else "N/A"
                    print(f"  [{label}] {key:18s} {m['tflops']:6.2f} TF | {fmt(pw)} W | {fmt(clk, '.0f')} MHz | "
                          f"{fmt(m['tflops_per_ghz'])} TF/GHz | marg {fmt(marg)} W | {fmt(tc)} C")
            rec.set_watch_devices(None)
            summary: Dict[str, Dict[str, Dict[str, object]]] = {}
            for dk, cfgs in results.items():
                summary[dk] = {}
                for key, v in cfgs.items():
                    runs = v["runs"]
                    summary[dk][key] = {
                        m: summarize([r[m] for r in runs])
                        for m in ("tflops", "power_w", "marginal_power_w", "aiclk_mhz", "tflops_per_ghz", "tflops_per_board_w", "tflops_per_marginal_w", "temp_c")
                    }
            out["summary"] = summary
            out["idle_c_after_stress"] = idle_window(rec, 20.0, "t10_idle_after_stress")
        except ThermalAbort as e:
            out["aborted"] = str(e)
            print("THERMAL ABORT:", e)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        rec.stop_and_save()
        save_json("10_marginal_efficiency_results.json", out)
    return 0 if out["aborted"] is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
