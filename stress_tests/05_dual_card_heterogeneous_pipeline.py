#!/usr/bin/env python3
"""Novel Experiment 05: Heterogeneous Dual-Card Neural Pipeline & Asymmetric Load Balancing.

Uses ttnn.CreateDevices([0, 1]) to run a live 2-stage Transformer-MLP pipeline split
across BOTH heterogeneous Grayskull cards (e150 + e75) simultaneously:
  - Config A (Forward):   Stage 1 (heavy) on e150 (108 cores, 1202 MHz, Gen4x16) -> host handoff -> Stage 2 (light) on e75 (88 cores, 1000 MHz, Gen3x4)
  - Config B (Inverted):  Stage 1 (heavy) on e75 -> host handoff -> Stage 2 (light) on e150
  - Config C (Proportional Split): Concurrent data-parallel batches split 3:2 (e150:e75)
    matching theoretical compute ratio (108*1202)/(88*1000) = 1.475x vs 1:1 naive split.

Measures end-to-end throughput (samples/sec & effective TFLOP/s), host handoff overhead,
scaling efficiency, and cross-card thermal behavior.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telemetry import TelemetryRecorder

DATA_DIR = Path(__file__).resolve().parent / "data"


def run_two_stage_pipeline(
    dev_s1,
    dev_s2,
    stage1_layers: int,
    stage2_layers: int,
    batch_m: int,
    hidden_k: int,
    steps: int,
    label: str,
    recorder: TelemetryRecorder,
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

    def run_step(inp: torch.Tensor) -> tuple[float, float, float]:
        t0 = time.perf_counter()
        h = ttnn.from_torch(inp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_s1)
        for w in w_s1:
            nxt = ttnn.matmul(h, w, compute_kernel_config=cfg1)
            h.deallocate(True)
            h = ttnn.gelu(nxt)
            nxt.deallocate(True)
        ttnn.synchronize_device(dev_s1)
        t1 = time.perf_counter()

        # Host PCIe handoff between cards (D2H from stage 1 -> H2D to stage 2)
        mid_host = ttnn.to_torch(h)
        h.deallocate(True)
        h2 = ttnn.from_torch(mid_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_s2)
        ttnn.synchronize_device(dev_s2)
        t2 = time.perf_counter()

        for w in w_s2:
            nxt = ttnn.matmul(h2, w, compute_kernel_config=cfg2)
            h2.deallocate(True)
            h2 = ttnn.gelu(nxt)
            nxt.deallocate(True)
        ttnn.synchronize_device(dev_s2)
        _ = ttnn.to_torch(h2)
        h2.deallocate(True)
        t3 = time.perf_counter()
        return (t1 - t0), (t2 - t1), (t3 - t2)

    # Warmup
    run_step(x_host)

    s1_times, ho_times, s2_times = [], [], []
    t_all0 = time.perf_counter()
    for _ in range(steps):
        if recorder.thermal_tripped:
            break
        dt1, dth, dt2 = run_step(x_host)
        s1_times.append(dt1)
        ho_times.append(dth)
        s2_times.append(dt2)
    t_all = time.perf_counter() - t_all0

    for w in w_s1:
        w.deallocate(True)
    for w in w_s2:
        w.deallocate(True)

    done = len(s1_times)
    flops_per_step = (stage1_layers + stage2_layers) * 2.0 * batch_m * hidden_k * hidden_k
    eff_tflops = (done * flops_per_step) / max(t_all, 1e-6) / 1e12
    samples_per_s = (done * batch_m) / max(t_all, 1e-6)
    res = {
        "config": label,
        "stage1_layers": stage1_layers,
        "stage2_layers": stage2_layers,
        "steps": done,
        "total_s": round(t_all, 3),
        "avg_stage1_ms": round(sum(s1_times) / max(done, 1) * 1000, 2),
        "avg_handoff_ms": round(sum(ho_times) / max(done, 1) * 1000, 2),
        "avg_stage2_ms": round(sum(s2_times) / max(done, 1) * 1000, 2),
        "samples_per_s": round(samples_per_s, 1),
        "effective_tflops": round(eff_tflops, 3),
    }
    print(
        f"  [{label}] s1={res['avg_stage1_ms']}ms | handoff={res['avg_handoff_ms']}ms | "
        f"s2={res['avg_stage2_ms']}ms | {res['samples_per_s']} samples/s | {res['effective_tflops']} TF"
    )
    return res


def run_data_parallel_split(
    dev0, dev1, n0: int, n1: int, rounds: int, batch_m: int, hidden_k: int, label: str, recorder: TelemetryRecorder
) -> Dict[str, object]:
    recorder.set_phase(label)
    cfg0 = ttnn.init_device_compute_kernel_config(dev0.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False)
    cfg1 = ttnn.init_device_compute_kernel_config(dev1.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False)
    w_pt = torch.randn((hidden_k, hidden_k), dtype=torch.bfloat16) * 0.03
    x_pt = torch.randn((batch_m, hidden_k), dtype=torch.bfloat16) * 0.1

    w0 = ttnn.from_torch(w_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0)
    x0 = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0)
    w1 = ttnn.from_torch(w_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)
    x1 = ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)

    # Warmup
    c0 = ttnn.matmul(x0, w0, compute_kernel_config=cfg0)
    c1 = ttnn.matmul(x1, w1, compute_kernel_config=cfg1)
    ttnn.synchronize_device(dev0)
    ttnn.synchronize_device(dev1)
    c0.deallocate(True)
    c1.deallocate(True)

    t0 = time.perf_counter()
    completed = 0
    for _ in range(rounds):
        if recorder.thermal_tripped:
            break
        outs0 = [ttnn.matmul(x0, w0, compute_kernel_config=cfg0) for _ in range(n0)]
        outs1 = [ttnn.matmul(x1, w1, compute_kernel_config=cfg1) for _ in range(n1)]
        ttnn.synchronize_device(dev0)
        ttnn.synchronize_device(dev1)
        for o in outs0:
            o.deallocate(True)
        for o in outs1:
            o.deallocate(True)
        completed += 1
    dt = time.perf_counter() - t0

    w0.deallocate(True)
    x0.deallocate(True)
    w1.deallocate(True)
    x1.deallocate(True)

    total_gemms = completed * (n0 + n1)
    flops = total_gemms * 2.0 * batch_m * hidden_k * hidden_k
    tflops = flops / max(dt, 1e-6) / 1e12
    samples_per_s = (total_gemms * batch_m) / max(dt, 1e-6)
    res = {
        "config": label,
        "e150_share": n0,
        "e75_share": n1,
        "total_gemms": total_gemms,
        "duration_s": round(dt, 3),
        "samples_per_s": round(samples_per_s, 1),
        "combined_tflops": round(tflops, 3),
    }
    print(f"  [{label}] split {n0}:{n1} -> {total_gemms} GEMMs in {dt:.2f}s | {res['combined_tflops']} TF | {res['samples_per_s']} samples/s")
    return res


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    recorder = TelemetryRecorder(DATA_DIR / "05_dual_pipeline_telemetry.csv", interval_s=0.25, thermal_limit_c=72.0)
    recorder.start()
    print("=== Experiment 05: Dual-Card Heterogeneous Pipeline & Load Balancing ===")

    try:
        devs = ttnn.CreateDevices([0, 1])
        dev0, dev1 = devs[0], devs[1]
        dev0.enable_program_cache()
        dev1.enable_program_cache()
        try:
            # 10-layer MLP pipeline split 6:4 matching e150:e75 (~1.48x) ratio vs inverted
            p_fwd = run_two_stage_pipeline(dev0, dev1, 6, 4, 1024, 1536, 20, "pipeline_e150_6L_to_e75_4L", recorder)
            p_inv = run_two_stage_pipeline(dev1, dev0, 6, 4, 1024, 1536, 20, "pipeline_e75_6L_to_e150_4L", recorder)

            # Data-parallel asymmetric scheduling sweeps (2048x2048)
            dp_e150_only = run_data_parallel_split(dev0, dev1, 10, 0, 12, 2048, 2048, "dp_e150_only_10_0", recorder)
            dp_e75_only = run_data_parallel_split(dev0, dev1, 0, 10, 12, 2048, 2048, "dp_e75_only_0_10", recorder)
            dp_naive = run_data_parallel_split(dev0, dev1, 5, 5, 12, 2048, 2048, "dp_naive_5_5", recorder)
            dp_prop = run_data_parallel_split(dev0, dev1, 6, 4, 12, 2048, 2048, "dp_proportional_6_4", recorder)
            dp_skew = run_data_parallel_split(dev0, dev1, 7, 3, 12, 2048, 2048, "dp_skewed_7_3", recorder)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        recorder.stop_and_save()

    out = {
        "experiment": "05_dual_card_heterogeneous_pipeline",
        "pipelines": [p_fwd, p_inv],
        "data_parallel_splits": [dp_e150_only, dp_e75_only, dp_naive, dp_prop, dp_skew],
    }
    (DATA_DIR / "05_dual_pipeline_results.json").write_text(json.dumps(out, indent=2))
    print("Saved Experiment 05 results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
