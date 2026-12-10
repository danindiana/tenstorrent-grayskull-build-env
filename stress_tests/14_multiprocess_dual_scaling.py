#!/usr/bin/env python3
"""Test 14: Dual-card scaling with one OS process per card (no shared GIL).

Exp 01 measures dual-card scaling in lockstep, and Test 08 uses one *thread* per card. Both
share one Python interpreter, so host-side GIL contention and serialized dispatch can show up
as "hardware coupling". Here each card is driven by its own process
(multiprocessing 'spawn'; each child imports ttnn and opens only its own device with
ttnn.open_device), so the only shared resources are the host's PCIe/CPU/memory and the
chassis thermals.

Modes (randomized order, REPEATS each, RNG created once):
  solo_e150, solo_e75   - one child process
  dual                  - both children, released together by a Barrier
Reports per-card TFLOP/s, retention (dual / solo), and scaling = dual_total / (solo_e150 + solo_e75).
Compare with Test 08 (threads) and Exp 01 (lockstep): a gap between 08 and 14 means host
contention rather than hardware.

Safety: the parent runs the fail-closed telemetry recorder and guard, and sets a shared stop Event
that children check between bursts. Each child must report within RUN_S + 120 s or it is
terminated.
RISK: tt-metal v0.55 UMD may enumerate or lock all PCIe devices per process. If the second
process fails to open its device, the child reports the error and the run is recorded as such.

NOT RUN YET. ~5 min. Output: data/14_multiprocess_scaling_results.json
"""

from __future__ import annotations

import multiprocessing as mp
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import ThermalAbort, check_guard, make_recorder, save_json, summarize, wait_until_below

N = 2048
FLOPS = 2.0 * N**3
RUN_S = 15.0
REPEATS = 3
BATCH = 8
EXPECTED_CORES = {0: 108, 1: 88}
START_TEMP_C = {0: 45.0, 1: 62.0}  # reachable idle equilibria per card (see Exp 01 cooldowns)


def child(device_id: int, barrier, stop_evt, q) -> None:
    """Runs in its own interpreter: open one device, wait for the barrier, run RUN_S of GEMMs."""
    res: Dict[str, object] = {"device_id": device_id}
    dev = None
    try:
        import torch
        import ttnn

        dev = ttnn.open_device(device_id=device_id)
        grid = dev.compute_with_storage_grid_size()
        cores = int(grid.x) * int(grid.y)
        if cores != EXPECTED_CORES[device_id]:
            raise RuntimeError(f"device {device_id}: {cores} cores, expected {EXPECTED_CORES[device_id]}")
        dev.enable_program_cache()
        cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False)
        torch.manual_seed(2026)
        a = ttnn.from_torch(torch.randn((N, N), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(torch.randn((N, N), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.matmul(a, b, compute_kernel_config=cfg)
        ttnn.synchronize_device(dev)
        w.deallocate(True)

        barrier.wait(timeout=120)
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < RUN_S and not stop_evt.is_set():
            outs = [ttnn.matmul(a, b, compute_kernel_config=cfg) for _ in range(BATCH)]
            ttnn.synchronize_device(dev)
            for o in outs:
                o.deallocate(True)
            n += BATCH
        dt = time.perf_counter() - t0
        a.deallocate(True)
        b.deallocate(True)
        res.update({"tflops": n * FLOPS / dt / 1e12, "gemms": n, "duration_s": dt, "stopped_early": stop_evt.is_set()})
    except Exception as e:  # noqa: BLE001 - report every failure mode to the parent
        res["error"] = f"{type(e).__name__}: {e}"
        try:
            barrier.abort()
        except Exception:  # noqa: BLE001
            pass
    finally:
        if dev is not None:
            try:
                import ttnn

                ttnn.close_device(dev)
            except Exception as e:  # noqa: BLE001
                res["close_error"] = str(e)
        q.put(res)


def run_mode(ctx, device_ids: List[int], rec) -> Dict[str, object]:
    barrier = ctx.Barrier(len(device_ids))
    stop_evt = ctx.Event()
    q = ctx.Queue()
    procs = [ctx.Process(target=child, args=(d, barrier, stop_evt, q), daemon=True) for d in device_ids]
    for p in procs:
        p.start()
    results: Dict[int, Dict[str, object]] = {}
    deadline = time.monotonic() + RUN_S + 180.0  # open + compile + run + close
    aborted: Optional[str] = None
    while len(results) < len(device_ids) and time.monotonic() < deadline:
        if rec.thermal_tripped and not stop_evt.is_set():
            stop_evt.set()
            aborted = rec.trip_reason
        try:
            r = q.get(timeout=0.5)
            results[int(r["device_id"])] = r
        except Exception:  # queue.Empty
            pass
    hung = [p.pid for p in procs if p.is_alive() and len(results) < len(device_ids)]
    for p in procs:
        p.join(timeout=10)
        if p.is_alive():
            p.terminate()
    out: Dict[str, object] = {str(d): results.get(d, {"error": "no_result_timeout"}) for d in device_ids}
    out["hung_pids"] = hung
    if aborted:
        raise ThermalAbort(aborted)
    return out


def main() -> int:
    rec = make_recorder("14_multiprocess_scaling")
    rec.start()
    print("=== Test 14: Multiprocess dual-card scaling ===")
    ctx = mp.get_context("spawn")
    out: Dict[str, object] = {"experiment": "14_multiprocess_dual_scaling", "aborted": None, "runs": []}
    rng = random.Random(1414)  # created once: order genuinely differs between repeats
    modes = {"solo_e150": [0], "solo_e75": [1], "dual": [0, 1]}
    plan = [m for _ in range(REPEATS) for m in rng.sample(list(modes), len(modes))]
    try:
        for m in plan:
            check_guard(rec)
            rec.set_phase(f"t14_cool_{m}")
            start: Dict[str, object] = {}
            for d in modes[m]:
                temps, reached = wait_until_below(rec, START_TEMP_C[d], timeout_s=90, device_id=d)
                start[str(d)] = {"temp_c": temps.get(d), "target_reached": reached}
            rec.set_phase(f"t14_{m}")
            r = run_mode(ctx, modes[m], rec)
            r["mode"] = m
            r["start_state"] = start
            out["runs"].append(r)
            print(f"  [{m:9s}] " + " | ".join(f"dev{d}: {r[str(d)].get('tflops', r[str(d)].get('error'))}" for d in modes[m]))

        def vals(mode: str, dev: int) -> List[float]:
            return [r[str(dev)]["tflops"] for r in out["runs"] if r["mode"] == mode and isinstance(r[str(dev)].get("tflops"), float)]

        s0, s1 = summarize(vals("solo_e150", 0)), summarize(vals("solo_e75", 1))
        d0, d1 = summarize(vals("dual", 0)), summarize(vals("dual", 1))
        summary: Dict[str, object] = {"solo_e150": s0, "solo_e75": s1, "dual_e150": d0, "dual_e75": d1}
        if all(x.get("n") for x in (s0, s1, d0, d1)):
            summary["e150_retention"] = round(d0["median"] / s0["median"], 4)
            summary["e75_retention"] = round(d1["median"] / s1["median"], 4)
            summary["scaling_vs_solo_sum"] = round((d0["median"] + d1["median"]) / (s0["median"] + s1["median"]), 4)
        out["summary"] = summary
        print("  summary:", summary)
    except (ThermalAbort, KeyboardInterrupt) as e:
        out["aborted"] = f"{type(e).__name__}: {e}"
        print("ABORT:", out["aborted"])
    finally:
        rec.stop_and_save()
        save_json("14_multiprocess_scaling_results.json", out)
    return 0 if out["aborted"] is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
