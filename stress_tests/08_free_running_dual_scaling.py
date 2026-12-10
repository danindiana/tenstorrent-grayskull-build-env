#!/usr/bin/env python3
"""Test 08: Free-running dual-card scaling and dispatch amortization (audit #4, #3).

Exp 01 drove both cards in lockstep with a fixed 3:2 batch ratio and a sync on both cards each
iteration, so each card's throughput was coupled to the other by construction. This test:

  Part 1 - Dispatch amortization: single card, GEMMs per sync in {1,2,4,8,16,32,64}. Shows how much
           of the "sustained TFLOP/s" is host launch/sync overhead.
  Part 2 - Independent scaling: run each card in its own host thread, free-running for a fixed
           wall time with its own batch/sync loop, and compare with the same card solo. Scaling
           efficiency = dual_total / (solo_e150 + solo_e75), with per-card retention reported.
  Part 3 - Lockstep control: the Exp 01 style loop, so lockstep vs free-running is a direct comparison.
  Each configuration is repeated and randomized in order, with a cooldown to a common start temp.

RISK: ttnn in tt-metal v0.55 may not be thread-safe across devices. If Part 2 raises or hangs,
the thread results are recorded as errors and the script continues. Hang risk is bounded by a
join timeout.

NOT RUN YET. ~8-10 min. Output: data/08_free_running_scaling_results.json
"""

from __future__ import annotations

import random
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import ThermalAbort, check_guard, make_recorder, save_json, summarize, verify_device_mapping, wait_until_below

N = 2048
FLOPS = 2.0 * N**3
RUN_S = 15.0
REPEATS = 3
BATCHES = [1, 2, 4, 8, 16, 32, 64]
START_TEMP_C = {0: 45.0, 1: 62.0}  # reachable post-stress equilibria per card (audit2 #10)


class Card:
    def __init__(self, dev, label: str, seed: int = 11):
        self.dev, self.label = dev, label
        self.cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False)
        torch.manual_seed(seed)  # identical data on both cards
        self.a = ttnn.from_torch(torch.randn((N, N), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.b = ttnn.from_torch(torch.randn((N, N), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.matmul(self.a, self.b, compute_kernel_config=self.cfg)
        ttnn.synchronize_device(dev)
        w.deallocate(True)

    def burst(self, batch: int) -> None:
        outs = [ttnn.matmul(self.a, self.b, compute_kernel_config=self.cfg) for _ in range(batch)]
        ttnn.synchronize_device(self.dev)
        for o in outs:
            o.deallocate(True)

    def free(self) -> None:
        self.a.deallocate(True)
        self.b.deallocate(True)


def solo(card: Card, batch: int, secs: float, rec) -> float:
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < secs:
        check_guard(rec)
        card.burst(batch)
        n += batch
    return n * FLOPS / (time.perf_counter() - t0) / 1e12


def threaded(cards: List[Card], batch: int, secs: float, rec) -> Dict[str, object]:
    res: Dict[str, object] = {}
    stop_at = time.perf_counter() + secs

    def worker(c: Card):
        try:
            n, t0 = 0, time.perf_counter()
            while time.perf_counter() < stop_at and not rec.thermal_tripped:
                c.burst(batch)
                n += batch
            res[c.label] = n * FLOPS / (time.perf_counter() - t0) / 1e12
        except Exception as e:  # noqa: BLE001 - record any ttnn threading failure
            res[c.label] = f"ERROR {type(e).__name__}: {e}"

    ths = [threading.Thread(target=worker, args=(c,), daemon=True) for c in cards]
    [t.start() for t in ths]
    [t.join(timeout=secs + 60) for t in ths]
    if any(t.is_alive() for t in ths):
        res["hang"] = True
    return res


def lockstep(c0: Card, c1: Card, secs: float, rec, r0: int = 3, r1: int = 2) -> Dict[str, float]:
    n0 = n1 = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < secs:
        check_guard(rec)
        o0 = [ttnn.matmul(c0.a, c0.b, compute_kernel_config=c0.cfg) for _ in range(r0)]
        o1 = [ttnn.matmul(c1.a, c1.b, compute_kernel_config=c1.cfg) for _ in range(r1)]
        ttnn.synchronize_device(c0.dev)
        ttnn.synchronize_device(c1.dev)
        for o in o0 + o1:
            o.deallocate(True)
        n0 += r0
        n1 += r1
    dt = time.perf_counter() - t0
    return {"e150": n0 * FLOPS / dt / 1e12, "e75": n1 * FLOPS / dt / 1e12}


def main() -> int:
    rec = make_recorder("08_free_running_scaling")
    rec.start()
    print("=== Test 08: Free-running dual scaling ===")
    out: Dict[str, object] = {"experiment": "08_free_running_dual_scaling", "aborted": None}
    try:
        devs = ttnn.CreateDevices([0, 1])
        c0 = c1 = None
        try:
            verify_device_mapping(devs)
            devs[0].enable_program_cache()
            devs[1].enable_program_cache()
            c0, c1 = Card(devs[0], "e150"), Card(devs[1], "e75")
            # Part 1: dispatch amortization (short windows, both cards, randomized order)
            rec.set_phase("t08_amortization")
            amort: Dict[str, Dict[str, object]] = {c.label: {} for c in (c0, c1)}
            for c in (c0, c1):
                order = BATCHES[:]
                random.Random(1).shuffle(order)
                for b in order:
                    amort[c.label][str(b)] = summarize([solo(c, b, 4.0, rec) for _ in range(REPEATS)])
                    print(f"  [amort] {c.label} batch={b:2d} -> {amort[c.label][str(b)]['median']:.2f} TF")
            out["amortization"] = amort

            # Parts 2 + 3: genuinely randomized repeats (audit2 #9)
            modes = ["solo_e150", "solo_e75", "free_dual", "lockstep_dual"]
            acc: Dict[str, List[Dict[str, object]]] = {m: [] for m in modes}
            rng = random.Random(2)
            order = [m for _ in range(REPEATS) for m in rng.sample(modes, len(modes))]
            for m in order:
                rec.set_phase(f"t08_{m}")
                if m == "solo_e150":
                    _, _r = wait_until_below(rec, START_TEMP_C[0], timeout_s=90, device_id=0)
                    acc[m].append({"e150": solo(c0, 8, RUN_S, rec), "cool_reached": _r})
                elif m == "solo_e75":
                    _, _r = wait_until_below(rec, START_TEMP_C[1], timeout_s=90, device_id=1)
                    acc[m].append({"e75": solo(c1, 8, RUN_S, rec), "cool_reached": _r})
                elif m == "free_dual":
                    _, _r0 = wait_until_below(rec, START_TEMP_C[0], timeout_s=90, device_id=0)
                    _, _r1 = wait_until_below(rec, START_TEMP_C[1], timeout_s=90, device_id=1)
                    acc[m].append({**threaded([c0, c1], 8, RUN_S, rec), "cool_reached": (_r0 and _r1)})
                else:
                    _, _r0 = wait_until_below(rec, START_TEMP_C[0], timeout_s=90, device_id=0)
                    _, _r1 = wait_until_below(rec, START_TEMP_C[1], timeout_s=90, device_id=1)
                    acc[m].append({**lockstep(c0, c1, RUN_S, rec), "cool_reached": (_r0 and _r1)})
                print(f"  [{m}] {acc[m][-1]}")
            out["runs"] = acc

            def med(mode: str, key: str):
                v = [r[key] for r in acc[mode] if isinstance(r.get(key), float)]
                return summarize(v)

            s150, s75 = med("solo_e150", "e150")["median"], med("solo_e75", "e75")["median"]
            sumsolo = s150 + s75
            summary = {"solo_sum_tflops": round(sumsolo, 3)}
            for mode in ("free_dual", "lockstep_dual"):
                d0, d1 = med(mode, "e150"), med(mode, "e75")
                if d0.get("n") and d1.get("n"):
                    tot = d0["median"] + d1["median"]
                    summary[mode] = {
                        "e150_tflops": d0, "e75_tflops": d1, "total_median": round(tot, 3),
                        "scaling_vs_solo_sum": round(tot / sumsolo, 4),
                        "e150_retention": round(d0["median"] / s150, 4), "e75_retention": round(d1["median"] / s75, 4),
                    }
            out["summary"] = summary
            print("  summary:", summary)
        except (ThermalAbort, KeyboardInterrupt) as e:
            out["aborted"] = f"{type(e).__name__}: {e}"
            print("ABORT:", out["aborted"])
        finally:
            for c in (c0, c1):
                if c is not None:
                    c.free()
            ttnn.CloseDevices(devs)
    finally:
        rec.stop_and_save()
        save_json("08_free_running_scaling_results.json", out)
    return 0 if out["aborted"] is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
