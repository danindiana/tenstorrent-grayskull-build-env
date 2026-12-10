#!/usr/bin/env python3
"""Test 13: Is the idle power floor a function of temperature? (audit2 #3)

Exp 01 data: post-open idle is 43 W (e150) / 25 W (e75), but after stress the same cards idle
at 51-54 W / 38-41 W. Exp 03 and Test 10 subtract the pre-stress floor, which overstates
marginal efficiency. For each card, in turn (the other stays open and idle):

  1. Pre-stress idle 30 s           -> (T, P, AICLK) samples
  2. Heat: 2048^2 bf16 HiFi4 GEMMs for 60 s (Exp 01 load) -> raises T
  3. Post-stress idle 180 s         -> (T, P, AICLK) samples while cooling

Analysis per card:
  - Least-squares fit P_idle = p0 + k * (T - 40 C) over pre+post idle samples (leakage model),
    with R^2 and residuals.
  - Hysteresis: in 1 C temperature bins covered by BOTH pre- and post-stress idle, compare mean
    power. Equal power at equal T -> the floor is temperature-driven and the fit can be used as
    floor(T). A persistent offset -> a state change (clock/voltage/firmware), so the floor must be
    measured immediately after each config instead.
  - AICLK and Vcore during idle are recorded to expose any DVFS state change.

NOT RUN YET. ~9 min (2 x [30 s + 60 s + 180 s] + open). Output: data/13_idle_floor_hysteresis_results.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import ThermalAbort, check_guard, make_recorder, save_json, verify_device_mapping

N = 2048
PRE_IDLE_S, HEAT_S, POST_IDLE_S = 30.0, 60.0, 180.0
T_REF_C = 40.0


def rows_in(rows: List[Dict[str, object]], device_id: int, t_lo: float, t_hi: float) -> List[Dict[str, float]]:
    out = []
    for r in rows:
        if r["device_id"] != device_id or not (t_lo <= float(r["elapsed_s"]) <= t_hi):
            continue
        if r["temp_c"] is None or r["power_w"] is None:
            continue
        out.append({k: (float(r[k]) if r[k] is not None else None) for k in ("elapsed_s", "temp_c", "power_w", "aiclk_mhz", "vcore_v")})
    return out


def idle(rec, secs: float, phase: str) -> tuple[float, float]:
    rec.set_phase(phase)
    t_lo = rec.now_elapsed()
    end = time.monotonic() + secs
    while time.monotonic() < end:
        check_guard(rec)
        time.sleep(0.5)
    return t_lo, rec.now_elapsed()


def heat(dev, rec, secs: float, phase: str) -> tuple[float, float]:
    rec.set_phase(phase)
    cfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False)
    torch.manual_seed(2026)
    a = ttnn.from_torch(torch.randn((N, N), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(torch.randn((N, N), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    t_lo = rec.now_elapsed()
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < secs:
            check_guard(rec)
            outs = [ttnn.matmul(a, b, compute_kernel_config=cfg) for _ in range(8)]
            ttnn.synchronize_device(dev)
            for o in outs:
                o.deallocate(True)
    finally:
        a.deallocate(True)
        b.deallocate(True)
    return t_lo, rec.now_elapsed()


def analyse(pre: List[Dict[str, float]], post: List[Dict[str, float]]) -> Dict[str, object]:
    allr = pre + post
    res: Dict[str, object] = {"n_pre": len(pre), "n_post": len(post)}
    if len(allr) >= 5:
        T = np.array([r["temp_c"] for r in allr])
        P = np.array([r["power_w"] for r in allr])
        k, p0 = np.polyfit(T - T_REF_C, P, 1)
        pred = p0 + k * (T - T_REF_C)
        ss_tot = float(((P - P.mean()) ** 2).sum())
        r2 = 1.0 - float(((P - pred) ** 2).sum()) / ss_tot if ss_tot > 0 else None
        res["leakage_fit"] = {
            "p_at_40c_w": round(float(p0), 3),
            "w_per_c": round(float(k), 4),
            "r2": round(r2, 4) if r2 is not None else None,
            "max_abs_residual_w": round(float(np.abs(P - pred).max()), 3),
            "temp_range_c": [round(float(T.min()), 2), round(float(T.max()), 2)],
        }

    def bins(rs):
        d: Dict[int, List[float]] = {}
        for r in rs:
            d.setdefault(int(np.floor(r["temp_c"])), []).append(r["power_w"])
        return {b: float(np.mean(v)) for b, v in d.items() if len(v) >= 2}

    bp, bq = bins(pre), bins(post)
    overlap = sorted(set(bp) & set(bq))
    res["hysteresis_bins"] = [{"temp_bin_c": b, "pre_w": round(bp[b], 2), "post_w": round(bq[b], 2), "delta_w": round(bq[b] - bp[b], 2)} for b in overlap]
    if overlap:
        deltas = [bq[b] - bp[b] for b in overlap]
        res["mean_post_minus_pre_at_equal_t_w"] = round(float(np.mean(deltas)), 2)
        res["verdict"] = "temperature_driven" if abs(np.mean(deltas)) < 2.0 else "state_change_offset"
    else:
        res["verdict"] = "no_temperature_overlap_cannot_separate"

    for name, rs in (("pre", pre), ("post", post)):
        clks = sorted({r["aiclk_mhz"] for r in rs if r["aiclk_mhz"] is not None})
        vs = [r["vcore_v"] for r in rs if r["vcore_v"] is not None]
        res[f"{name}_aiclk_values_mhz"] = clks
        res[f"{name}_vcore_mean_v"] = round(float(np.mean(vs)), 4) if vs else None
        if rs:
            res[f"{name}_power_mean_w"] = round(float(np.mean([r["power_w"] for r in rs])), 2)
            res[f"{name}_temp_range_c"] = [round(min(r["temp_c"] for r in rs), 2), round(max(r["temp_c"] for r in rs), 2)]
    return res


def main() -> int:
    rec = make_recorder("13_idle_floor_hysteresis")
    rec.start()
    print("=== Test 13: Idle floor vs temperature hysteresis ===")
    out: Dict[str, object] = {"experiment": "13_idle_floor_hysteresis", "aborted": None, "cards": []}
    try:
        devs = ttnn.CreateDevices([0, 1])
        try:
            verify_device_mapping(devs)
            for d in (0, 1):
                devs[d].enable_program_cache()
            for dev_id, label in ((0, "e150"), (1, "e75")):
                pre_lo, pre_hi = idle(rec, PRE_IDLE_S, f"t13_{label}_pre_idle")
                heat(devs[dev_id], rec, HEAT_S, f"t13_{label}_heat")
                post_lo, post_hi = idle(rec, POST_IDLE_S, f"t13_{label}_post_idle")
                rows = rec.snapshot_rows()
                pre = rows_in(rows, dev_id, pre_lo, pre_hi)
                post = rows_in(rows, dev_id, post_lo + 1.0, post_hi)  # skip the 1 s load-release transient
                res = {"device_id": dev_id, "card_type": label, **analyse(pre, post)}
                out["cards"].append(res)
                fit = res.get("leakage_fit", {})
                print(
                    f"  [{label}] pre {res.get('pre_power_mean_w')} W, post {res.get('post_power_mean_w')} W | "
                    f"fit {fit.get('p_at_40c_w')} W@40C + {fit.get('w_per_c')} W/C (R2={fit.get('r2')}) | "
                    f"equal-T delta {res.get('mean_post_minus_pre_at_equal_t_w')} W -> {res['verdict']}"
                )
        except (ThermalAbort, KeyboardInterrupt) as e:
            out["aborted"] = f"{type(e).__name__}: {e}"
            print("ABORT:", out["aborted"])
        finally:
            ttnn.CloseDevices(devs)
    finally:
        rec.stop_and_save()
        save_json("13_idle_floor_hysteresis_results.json", out)
    return 0 if out["aborted"] is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
