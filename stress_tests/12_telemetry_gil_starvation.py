#!/usr/bin/env python3
"""Test 12: Telemetry sampling starvation & thermal-guard latency (audit2 #2, #15).

The recorder samples sysfs from a Python thread, so any ttnn call that holds the GIL freezes
sampling, the thermal guard, and the SIGINT watchdog. Committed data shows 1.75 Hz effective
sampling in Exp 02 (nominal 4 Hz) and gaps up to 1.9 s. This test measures, per main-thread
activity:

  - sample count, effective Hz, median / p95 / max inter-sample gap
for: idle sleep, CreateDevices, first-call program JIT compile, large H2D (from_torch),
large D2H (to_torch), a burst of matmuls, and one long synchronize_device.

Then guard latency: during a heavy activity the soft limit is lowered in flight to 0 C (no
real heating involved), and we record
  detection latency = trip_time - time the limit was lowered (sampler-side blindness)
  reaction latency  = time check_guard raised - trip_time      (workload-side cooperation)

No sustained load; peak heat is a few seconds of GEMMs. The SIGINT watchdog is disabled
(hard_exit_grace_s=0) on the probe recorder so the induced trip cannot kill the run.

NOT RUN YET. ~2 min. Output: data/12_telemetry_starvation_results.json
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import DATA_DIR, ThermalAbort, check_guard, make_recorder, save_json, verify_device_mapping
from telemetry import TelemetryRecorder

BIG_N = 8192  # 128 MB bf16 per tensor: long single host calls


def gap_stats(rows: List[Dict[str, object]], device_id: int, t_lo: float, t_hi: float) -> Dict[str, object]:
    ts = sorted(float(r["elapsed_s"]) for r in rows if r["device_id"] == device_id and t_lo <= float(r["elapsed_s"]) <= t_hi)
    # include the edges so a fully starved window shows its true blind time
    edges = [t_lo] + ts + [t_hi]
    gaps = [b - a for a, b in zip(edges, edges[1:])]
    span = max(t_hi - t_lo, 1e-9)
    gs = sorted(gaps)
    return {
        "window_s": round(span, 3),
        "samples": len(ts),
        "effective_hz": round(len(ts) / span, 2),
        "median_gap_s": round(statistics.median(gs), 3) if gs else None,
        "p95_gap_s": round(gs[int(0.95 * (len(gs) - 1))], 3) if gs else None,
        "max_gap_s": round(gs[-1], 3) if gs else None,
    }


def measure(rec: TelemetryRecorder, name: str, fn: Callable[[], object], results: Dict[str, object]) -> object:
    rec.set_phase(f"t12_{name}")
    t_lo = rec.now_elapsed()
    w0 = time.perf_counter()
    ret = fn()
    wall = time.perf_counter() - w0
    t_hi = rec.now_elapsed()
    st = gap_stats(rec.snapshot_rows(), rec.devices[0].device_id, t_lo, t_hi)
    st["activity_wall_s"] = round(wall, 3)
    results[name] = st
    print(f"  [{name:18s}] wall={wall:6.2f}s samples={st['samples']:3d} eff={st['effective_hz']:5.2f} Hz max_gap={st['max_gap_s']}s")
    return ret


def guard_latency(dev, activity: Callable[[], None], label: str) -> Dict[str, object]:
    """Lower a private probe recorder's limit in flight and time detection and reaction."""
    probe = TelemetryRecorder(DATA_DIR / f"12_probe_{label}_telemetry.csv", interval_s=0.25, thermal_limit_c=500.0, hard_exit_grace_s=0.0)
    probe.start()
    try:
        time.sleep(0.6)  # let it take a few normal samples
        t_set = time.monotonic()
        probe.thermal_limit_c = 0.0  # read by the sampler loop on its next iteration
        raised_at = None
        deadline = t_set + 20.0
        while time.monotonic() < deadline:
            activity()
            try:
                check_guard(probe)
            except ThermalAbort:
                raised_at = time.monotonic()
                break
        trip_t = probe._trip_time  # noqa: SLF001 - read-only
        return {
            "activity": label,
            "detection_latency_s": round(trip_t - t_set, 3) if trip_t else None,
            "reaction_latency_s": round(raised_at - trip_t, 3) if (raised_at and trip_t) else None,
            "total_latency_s": round(raised_at - t_set, 3) if raised_at else None,
        }
    finally:
        probe.stop_and_save()


def main() -> int:
    rec = make_recorder("12_telemetry_starvation")
    rec.start()
    print("=== Test 12: Telemetry GIL starvation & guard latency ===")
    out: Dict[str, object] = {"experiment": "12_telemetry_gil_starvation", "aborted": None, "nominal_hz": 4.0, "activities": {}, "guard_latency": []}
    acts: Dict[str, object] = out["activities"]  # type: ignore[assignment]
    devs = None
    try:
        measure(rec, "idle_sleep_5s", lambda: time.sleep(5.0), acts)
        devs = measure(rec, "create_devices", lambda: ttnn.CreateDevices([0, 1]), acts)
        try:
            verify_device_mapping(devs)
            dev = devs[0]
            dev.enable_program_cache()
            cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False)

            host = torch.randn((BIG_N, BIG_N), dtype=torch.bfloat16)
            small_a = ttnn.from_torch(torch.randn((2560, 2560), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

            def jit_compile():  # new shape + fidelity -> program not yet cached
                c = ttnn.matmul(small_a, small_a, compute_kernel_config=cfg)
                ttnn.synchronize_device(dev)
                c.deallocate(True)

            measure(rec, "first_call_compile", jit_compile, acts)
            check_guard(rec)
            big = measure(rec, "h2d_8192_tile", lambda: ttnn.from_torch(host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev), acts)
            measure(rec, "d2h_8192_tile", lambda: ttnn.to_torch(big), acts)
            big.deallocate(True)
            check_guard(rec)

            a = ttnn.from_torch(torch.randn((4096, 4096), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            jit = ttnn.matmul(a, a, compute_kernel_config=cfg)
            ttnn.synchronize_device(dev)
            jit.deallocate(True)

            def burst():
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 4.0:
                    outs = [ttnn.matmul(a, a, compute_kernel_config=cfg) for _ in range(8)]
                    ttnn.synchronize_device(dev)
                    for o in outs:
                        o.deallocate(True)

            measure(rec, "matmul_burst_4s", burst, acts)
            check_guard(rec)

            def long_sync():
                outs = [ttnn.matmul(a, a, compute_kernel_config=cfg) for _ in range(96)]
                ttnn.synchronize_device(dev)
                for o in outs:
                    o.deallocate(True)

            measure(rec, "one_long_sync", long_sync, acts)
            check_guard(rec)

            # Guard latency under representative activities (one iteration of each per check)
            def h2d_once():
                t = ttnn.from_torch(host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                t.deallocate(True)

            out["guard_latency"] = [
                guard_latency(dev, lambda: time.sleep(0.05), "idle"),
                guard_latency(dev, long_sync, "long_sync"),
                guard_latency(dev, h2d_once, "h2d_8192"),
            ]
            for g in out["guard_latency"]:
                print(f"  [guard {g['activity']:9s}] detect={g['detection_latency_s']}s react={g['reaction_latency_s']}s total={g['total_latency_s']}s")
            a.deallocate(True)
            small_a.deallocate(True)
        except (ThermalAbort, KeyboardInterrupt) as e:
            out["aborted"] = f"{type(e).__name__}: {e}"
            print("ABORT:", out["aborted"])
        finally:
            ttnn.CloseDevices(devs)
    finally:
        rec.stop_and_save()
        save_json("12_telemetry_starvation_results.json", out)
    return 0 if out["aborted"] is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
