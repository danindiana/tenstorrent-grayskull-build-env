#!/usr/bin/env python3
"""Test 09: Does placement matter once the pipeline actually overlaps? (audit #1, #2)

Exp 05's "pipeline" ran stage1 -> host handoff -> stage2 serially for one batch, so placement
changed only the sum of stage times (measured 1.2% difference). This test:

  Part 1 - Clean stage decomposition per card for 4 and 6 layers: pure on-device compute time
           (data already resident, one sync), separately from input H2D and output D2H.
  Part 2 - Serial baseline (as Exp 05) vs OVERLAPPED micro-batch pipeline: stage 1 on card A and
           stage 2 on card B run in separate host threads connected by a bounded queue, so card A
           computes micro-batch k+1 while the host hands off micro-batch k and card B computes k-1.
  Placement {e150->e75, e75->e150} x layer split {(6,4),(5,5),(4,6)}, repeated and order-randomized.
  Predicts: overlapped throughput ~ 1 / max(stage1, handoff, stage2); best split balances the max.

RISK: needs ttnn to tolerate one thread per device. A watchdog join-timeout records failures.

NOT RUN YET. ~4-6 min. Output: data/09_overlapped_pipeline_results.json
"""

from __future__ import annotations

import queue
import random
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import ThermalAbort, check_guard, make_recorder, save_json, summarize, verify_device_mapping

M, K = 1024, 1536
MICRO = 24
REPEATS = 3
SPLITS = [(6, 4), (5, 5), (4, 6)]


class Stage:
    def __init__(self, dev, layers: int, seed: int):
        self.dev = dev
        self.cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False)
        torch.manual_seed(seed)
        self.w = [ttnn.from_torch(torch.randn((K, K), dtype=torch.bfloat16) * 0.03, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(layers)]

    def forward_dev(self, h):
        for w in self.w:
            n = ttnn.matmul(h, w, compute_kernel_config=self.cfg)
            h.deallocate(True)
            h = ttnn.gelu(n)
            n.deallocate(True)
        return h

    def free(self):
        for w in self.w:
            w.deallocate(True)


def resident_compute_ms(st: Stage, reps: int = 8) -> float:
    x = ttnn.from_torch(torch.randn((M, K), dtype=torch.bfloat16) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=st.dev)
    ts = []
    for _ in range(reps + 1):
        h = ttnn.clone(x)
        t0 = time.perf_counter()
        h = st.forward_dev(h)
        ttnn.synchronize_device(st.dev)
        ts.append(time.perf_counter() - t0)
        h.deallocate(True)
    x.deallocate(True)
    return sorted(ts[1:])[len(ts[1:]) // 2] * 1e3


def io_ms(dev, reps: int = 8) -> Dict[str, float]:
    pt = torch.randn((M, K), dtype=torch.bfloat16)
    h2d, d2h = [], []
    for _ in range(reps + 1):
        t0 = time.perf_counter()
        t = ttnn.from_torch(pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        ttnn.synchronize_device(dev)
        h2d.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        _ = ttnn.to_torch(t)
        d2h.append(time.perf_counter() - t0)
        t.deallocate(True)
    med = lambda v: sorted(v[1:])[len(v[1:]) // 2] * 1e3  # noqa: E731
    return {"h2d_ms": med(h2d), "d2h_ms": med(d2h)}


def run_serial(s1: Stage, s2: Stage, n: int, rec) -> float:
    x = torch.randn((M, K), dtype=torch.bfloat16) * 0.1
    t0 = time.perf_counter()
    for _ in range(n):
        check_guard(rec)
        h = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=s1.dev)
        h = s1.forward_dev(h)
        mid = ttnn.to_torch(h)
        h.deallocate(True)
        h2 = ttnn.from_torch(mid, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=s2.dev)
        h2 = s2.forward_dev(h2)
        _ = ttnn.to_torch(h2)
        h2.deallocate(True)
    return n / (time.perf_counter() - t0)


def run_overlapped(s1: Stage, s2: Stage, n: int, rec) -> Dict[str, object]:
    """True one-thread-per-device pipeline: Stage A owns dev1, Stage B owns dev2 (audit2 #13)."""
    x = torch.randn((M, K), dtype=torch.bfloat16) * 0.1
    q_mid: "queue.Queue" = queue.Queue(maxsize=2)
    stop_evt = threading.Event()
    err: List[str] = []
    done = threading.Event()

    def stage_a():
        try:
            for _ in range(n):
                if stop_evt.is_set() or rec.thermal_tripped:
                    break
                h = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=s1.dev)
                h = s1.forward_dev(h)
                mid = ttnn.to_torch(h)
                h.deallocate(True)
                q_mid.put(mid, timeout=10.0)
        except Exception as e:  # noqa: BLE001
            err.append(f"A:{type(e).__name__}:{e}")
            stop_evt.set()
        finally:
            try:
                q_mid.put(None, timeout=5.0)
            except Exception:
                pass

    def stage_b():
        try:
            while not stop_evt.is_set():
                mid = q_mid.get(timeout=15.0)
                if mid is None or rec.thermal_tripped:
                    break
                h = ttnn.from_torch(mid, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=s2.dev)
                h = s2.forward_dev(h)
                _ = ttnn.to_torch(h)
                h.deallocate(True)
        except Exception as e:  # noqa: BLE001
            err.append(f"B:{type(e).__name__}:{e}")
            stop_evt.set()
        finally:
            done.set()

    t0 = time.perf_counter()
    ths = [threading.Thread(target=f, daemon=True) for f in (stage_a, stage_b)]
    [t.start() for t in ths]
    done.wait(timeout=120)
    stop_evt.set()
    [t.join(timeout=5.0) for t in ths]
    dt = time.perf_counter() - t0
    return {"micro_per_s": n / dt, "errors": err, "hang": not done.is_set()}


def main() -> int:
    rec = make_recorder("09_overlapped_pipeline")
    rec.start()
    print("=== Test 09: Overlapped pipeline ===")
    out: Dict[str, object] = {"experiment": "09_overlapped_pipeline", "aborted": None, "decomposition": {}, "runs": []}
    try:
        devs = ttnn.CreateDevices([0, 1])
        try:
            verify_device_mapping(devs)
            devs[0].enable_program_cache()
            devs[1].enable_program_cache()
            cards = {"e150": devs[0], "e75": devs[1]}
            # Part 1: decomposition
            rec.set_phase("t09_decomposition")
            for name, dev in cards.items():
                dec = {"io": io_ms(dev)}
                for L in (4, 5, 6):
                    st = Stage(dev, L, seed=L)
                    dec[f"compute_ms_{L}L"] = round(resident_compute_ms(st), 3)
                    st.free()
                out["decomposition"][name] = dec
                print(f"  [decomp] {name}: {dec}")

            # Part 2: serial vs overlapped, genuinely randomized (audit2 #9)
            configs = [(first, second, sp) for (first, second) in (("e150", "e75"), ("e75", "e150")) for sp in SPLITS]
            rng = random.Random(3)
            plan = [c for _ in range(REPEATS) for c in rng.sample(configs, len(configs))]
            res: Dict[str, Dict[str, List[float]]] = {}
            for first, second, (l1, l2) in plan:
                check_guard(rec)
                key = f"{first}_{l1}L->{second}_{l2}L"
                rec.set_phase(f"t09_{key}")
                s1, s2 = Stage(cards[first], l1, 1), Stage(cards[second], l2, 2)
                run_serial(s1, s2, 2, rec)  # warmup/compile
                ser = run_serial(s1, s2, MICRO, rec)
                ovl = run_overlapped(s1, s2, MICRO, rec)
                s1.free()
                s2.free()
                r = res.setdefault(key, {"serial": [], "overlapped": []})
                r["serial"].append(ser)
                if not ovl["errors"] and not ovl["hang"]:
                    r["overlapped"].append(ovl["micro_per_s"])
                else:
                    r.setdefault("errors", []).append(ovl["errors"] or "hang")  # type: ignore[arg-type]
                print(f"  [{key}] serial={ser:6.1f}/s overlapped={ovl['micro_per_s']:6.1f}/s err={ovl['errors']} hang={ovl['hang']}")
            out["runs"] = {k: {"serial": summarize(v["serial"]), "overlapped": summarize(v["overlapped"]), "errors": v.get("errors")} for k, v in res.items()}
        except ThermalAbort as e:
            out["aborted"] = str(e)
            print("THERMAL ABORT:", e)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        rec.stop_and_save()
        save_json("09_overlapped_pipeline_results.json", out)
    return 0 if out["aborted"] is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
