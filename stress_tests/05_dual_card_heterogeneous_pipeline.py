#!/usr/bin/env python3
"""Novel Experiment 05 (Audited): Serial Dual-Card Baseline & Multi-Repeat Asymmetric DP Split.

Implements audit fixes (#1, #2, #3, #15):
  - Explicitly labels two-stage pipeline as SERIAL baseline (see Experiment 09 for overlapped pipeline)
  - Separates input H2D, stage 1 pure compute, inter-card host handoff, stage 2 pure compute, and output D2H
  - Runs each data-parallel split for 3 repeats x 4.0s sustained windows (not 56-116 ms single trials),
    in randomized order, reporting median, min, max, and stdev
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
from stress_common import (
    ThermalAbort,
    check_guard,
    make_recorder,
    save_json,
    summarize,
    verify_device_mapping,
)

DP_WINDOW_S = 4.0
DP_REPEATS = 3


def run_serial_two_stage(
    dev_s1,
    dev_s2,
    stage1_layers: int,
    stage2_layers: int,
    batch_m: int,
    hidden_k: int,
    steps: int,
    label: str,
    recorder,
) -> Dict[str, object]:
    recorder.set_phase(label)
    cfg1 = ttnn.init_device_compute_kernel_config(dev_s1.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False)
    cfg2 = ttnn.init_device_compute_kernel_config(dev_s2.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False)

    torch.manual_seed(555)
    w_s1 = [
        ttnn.from_torch(torch.randn((hidden_k, hidden_k), dtype=torch.bfloat16) * 0.03, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_s1)
        for _ in range(stage1_layers)
    ]
    w_s2 = [
        ttnn.from_torch(torch.randn((hidden_k, hidden_k), dtype=torch.bfloat16) * 0.03, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_s2)
        for _ in range(stage2_layers)
    ]
    x_host = torch.randn((batch_m, hidden_k), dtype=torch.bfloat16) * 0.1

    def run_step(inp: torch.Tensor):
        t0 = time.perf_counter()
        h = ttnn.from_torch(inp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_s1)
        ttnn.synchronize_device(dev_s1)
        t1 = time.perf_counter()

        for w in w_s1:
            nxt = ttnn.matmul(h, w, compute_kernel_config=cfg1)
            h.deallocate(True)
            h = ttnn.gelu(nxt)
            nxt.deallocate(True)
        ttnn.synchronize_device(dev_s1)
        t2 = time.perf_counter()

        mid_host = ttnn.to_torch(h)
        h.deallocate(True)
        h2 = ttnn.from_torch(mid_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_s2)
        ttnn.synchronize_device(dev_s2)
        t3 = time.perf_counter()

        for w in w_s2:
            nxt = ttnn.matmul(h2, w, compute_kernel_config=cfg2)
            h2.deallocate(True)
            h2 = ttnn.gelu(nxt)
            nxt.deallocate(True)
        ttnn.synchronize_device(dev_s2)
        t4 = time.perf_counter()

        _ = ttnn.to_torch(h2)
        h2.deallocate(True)
        t5 = time.perf_counter()
        return (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)

    try:
        run_step(x_host)  # warmup
        h2d_in, s1_c, ho_t, s2_c, d2h_out = [], [], [], [], []
        t_all0 = time.perf_counter()
        for _ in range(steps):
            check_guard(recorder)
            a, b, c, d, e = run_step(x_host)
            h2d_in.append(a * 1000.0)
            s1_c.append(b * 1000.0)
            ho_t.append(c * 1000.0)
            s2_c.append(d * 1000.0)
            d2h_out.append(e * 1000.0)
        t_all = time.perf_counter() - t_all0
    finally:
        for w in w_s1:
            w.deallocate(True)
        for w in w_s2:
            w.deallocate(True)

    done = len(s1_c)
    flops_per_step = (stage1_layers + stage2_layers) * 2.0 * batch_m * hidden_k * hidden_k
    eff_tflops = (done * flops_per_step) / max(t_all, 1e-6) / 1e12
    res = {
        "config": label,
        "execution_mode": "serial_non_overlapped",
        "stage1_layers": stage1_layers,
        "stage2_layers": stage2_layers,
        "steps": done,
        "total_s": round(t_all, 3),
        "input_h2d_ms": round(summarize(h2d_in)["median"], 2),
        "stage1_compute_ms": round(summarize(s1_c)["median"], 2),
        "handoff_ms": round(summarize(ho_t)["median"], 2),
        "stage2_compute_ms": round(summarize(s2_c)["median"], 2),
        "output_d2h_ms": round(summarize(d2h_out)["median"], 2),
        "samples_per_s": round((done * batch_m) / max(t_all, 1e-6), 1),
        "effective_tflops": round(eff_tflops, 3),
    }
    print(
        f"  [{label}] H2D={res['input_h2d_ms']}ms | S1_comp={res['stage1_compute_ms']}ms | "
        f"HO={res['handoff_ms']}ms | S2_comp={res['stage2_compute_ms']}ms | D2H={res['output_d2h_ms']}ms | {res['effective_tflops']} TF"
    )
    return res


def run_dp_splits(dev0, dev1, batch_m: int, hidden_k: int, recorder) -> List[Dict[str, object]]:
    cfg0 = ttnn.init_device_compute_kernel_config(dev0.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False)
    cfg1 = ttnn.init_device_compute_kernel_config(dev1.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False)
    torch.manual_seed(555)
    w_pt = torch.randn((hidden_k, hidden_k), dtype=torch.bfloat16) * 0.03
    x_pt = torch.randn((batch_m, hidden_k), dtype=torch.bfloat16) * 0.1

    w0 = ttnn.from_torch(w_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0)
    x0 = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0)
    w1 = ttnn.from_torch(w_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)
    x1 = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)

    splits = [
        ("dp_e150_only_10_0", 10, 0),
        ("dp_e75_only_0_10", 0, 10),
        ("dp_naive_5_5", 5, 5),
        ("dp_proportional_6_4", 6, 4),
        ("dp_skewed_7_3", 7, 3),
    ]
    rng = random.Random(505)
    plan = [s for _ in range(DP_REPEATS) for s in rng.sample(splits, len(splits))]
    acc: Dict[str, List[float]] = {name: [] for name, _, _ in splits}

    try:
        # Warmup
        c0 = ttnn.matmul(x0, w0, compute_kernel_config=cfg0)
        c1 = ttnn.matmul(x1, w1, compute_kernel_config=cfg1)
        ttnn.synchronize_device(dev0)
        ttnn.synchronize_device(dev1)
        c0.deallocate(True)
        c1.deallocate(True)

        for name, n0, n1 in plan:
            recorder.set_phase(name)
            t0 = time.perf_counter()
            gemms = 0
            while (time.perf_counter() - t0) < DP_WINDOW_S:
                check_guard(recorder)
                o0 = [ttnn.matmul(x0, w0, compute_kernel_config=cfg0) for _ in range(n0)]
                o1 = [ttnn.matmul(x1, w1, compute_kernel_config=cfg1) for _ in range(n1)]
                if n0:
                    ttnn.synchronize_device(dev0)
                if n1:
                    ttnn.synchronize_device(dev1)
                for o in o0:
                    o.deallocate(True)
                for o in o1:
                    o.deallocate(True)
                gemms += n0 + n1
            dt = time.perf_counter() - t0
            tf = (gemms * 2.0 * batch_m * hidden_k * hidden_k) / max(dt, 1e-6) / 1e12
            acc[name].append(tf)
    finally:
        w0.deallocate(True)
        x0.deallocate(True)
        w1.deallocate(True)
        x1.deallocate(True)

    out = []
    for name, n0, n1 in splits:
        st = summarize(acc[name])
        row = {
            "config": name,
            "e150_share": n0,
            "e75_share": n1,
            "window_s": DP_WINDOW_S,
            "combined_tflops": round(st["median"], 3),
            "tflops_stats": st,
        }
        out.append(row)
        print(f"  [{name}] split {n0}:{n1} -> median {st['median']:.2f} TF/s (min={st['min']:.2f}, max={st['max']:.2f}, stdev={st['stdev']:.2f})")
    return out


def main() -> int:
    recorder = make_recorder("05_dual_pipeline")
    recorder.start()
    print("=== Experiment 05 (Audited): Serial Dual-Card Baseline & Multi-Repeat DP Splits ===")
    pipelines: List[Dict[str, object]] = []
    dps: List[Dict[str, object]] = []
    aborted = None

    try:
        devs = ttnn.CreateDevices([0, 1])
        try:
            verify_device_mapping(devs)
            dev0, dev1 = devs[0], devs[1]
            dev0.enable_program_cache()
            dev1.enable_program_cache()
            pipelines.append(run_serial_two_stage(dev0, dev1, 6, 4, 1024, 1536, 20, "serial_e150_6L_to_e75_4L", recorder))
            pipelines.append(run_serial_two_stage(dev1, dev0, 6, 4, 1024, 1536, 20, "serial_e75_6L_to_e150_4L", recorder))
            dps = run_dp_splits(dev0, dev1, 2048, 2048, recorder)
        except (ThermalAbort, KeyboardInterrupt) as e:
            aborted = f"{type(e).__name__}: {e}"
            print("ABORT:", aborted)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        recorder.stop_and_save()
        save_json(
            "05_dual_pipeline_results.json",
            {
                "experiment": "05_dual_card_heterogeneous_pipeline",
                "aborted": aborted,
                "pipelines": pipelines,
                "data_parallel_splits": dps,
            },
        )
    print("Saved Experiment 05 results.")
    return 0 if aborted is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
