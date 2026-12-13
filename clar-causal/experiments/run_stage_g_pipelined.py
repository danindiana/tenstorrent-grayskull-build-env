"""Stage G Supplement: Single-Card e150 vs Overlapped Double-Buffered Dual-Card (e150 + e75)
Throughput under Heavy Counterfactual Sweep (N_cf = 16 counterfactual queries per batch)."""

from __future__ import annotations
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import ttnn

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    devices = ttnn.CreateDevices([0, 1])
    dev0, dev1 = devices[0], devices[1]
    dev0.enable_program_cache()
    dev1.enable_program_cache()
    hifi2 = ttnn.GrayskullComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2)

    results = []
    try:
        for D, B, T, N_cf in [(1024, 64, 16, 16), (2048, 64, 16, 16), (2048, 256, 16, 16)]:
            torch.manual_seed(8003 + D)
            K_pad = 32
            x_seq = [torch.randn((B, D), dtype=torch.bfloat16) * 0.5 for _ in range(T)]
            W_in = torch.randn((D, D), dtype=torch.bfloat16) / math.sqrt(D)
            W_cfs = [torch.randn((D, K_pad), dtype=torch.bfloat16) / math.sqrt(D) for _ in range(N_cf)]

            xs0 = [ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0) for x in x_seq]
            wi0 = ttnn.from_torch(W_in, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0)
            wc0 = [ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0) for w in W_cfs]
            wc1 = [ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1) for w in W_cfs]
            # Heavy counterfactual latent transition W_e75 on dev1 representing counterfactual rollout
            W_cf_dyn = torch.randn((D, D), dtype=torch.bfloat16) / math.sqrt(D)
            wcf_dyn0 = ttnn.from_torch(W_cf_dyn, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0)
            wcf_dyn1 = ttnn.from_torch(W_cf_dyn, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)

            def _e150_step(dev, xs, wi):
                h = ttnn.zeros((B, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                for t in range(T):
                    h = ttnn.tanh(ttnn.add(h, ttnn.matmul(xs[t], wi, compute_kernel_config=hifi2)))
                return h

            def _cf_sweep(dev, M_in, w_dyn, wcs):
                # 16 counterfactual queries: rollout + valuation
                out = None
                cur = M_in
                for wc in wcs:
                    cur = ttnn.tanh(ttnn.matmul(cur, w_dyn, compute_kernel_config=hifi2))
                    out = ttnn.matmul(cur, wc, compute_kernel_config=hifi2)
                return out

            # Warmup
            M0 = _e150_step(dev0, xs0, wi0)
            _ = _cf_sweep(dev0, M0, wcf_dyn0, wc0)
            ttnn.synchronize_device(dev0)
            M1_w = ttnn.from_torch(ttnn.to_torch(M0).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)
            _ = _cf_sweep(dev1, M1_w, wcf_dyn1, wc1)
            ttnn.synchronize_device(dev1)

            n_eps = 10
            # 1. Single-card e150 executing BOTH reservoir rollout + 16 counterfactual queries sequentially
            t0 = time.perf_counter()
            for _ in range(n_eps):
                M0 = _e150_step(dev0, xs0, wi0)
                _ = _cf_sweep(dev0, M0, wcf_dyn0, wc0)
            ttnn.synchronize_device(dev0)
            single_ms = (time.perf_counter() - t0) * 1000.0 / n_eps

            # 2. Pipelined Dual-Card (e150 runs ep k+1 reservoir WHILE e75 runs ep k counterfactual sweep!)
            t0 = time.perf_counter()
            M_prev = _e150_step(dev0, xs0, wi0)
            ttnn.synchronize_device(dev0)
            for _ in range(n_eps - 1):
                M_host = ttnn.to_torch(M_prev)
                M_e75 = ttnn.from_torch(M_host.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)
                # Async enqueue BOTH devices before synchronizing!
                _ = _cf_sweep(dev1, M_e75, wcf_dyn1, wc1)
                M_next = _e150_step(dev0, xs0, wi0)
                ttnn.synchronize_device(dev0)
                ttnn.synchronize_device(dev1)
                M_prev = M_next
            # Drain final episode on e75
            M_e75 = ttnn.from_torch(ttnn.to_torch(M_prev).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)
            _ = _cf_sweep(dev1, M_e75, wcf_dyn1, wc1)
            ttnn.synchronize_device(dev1)
            pipe_ms = (time.perf_counter() - t0) * 1000.0 / n_eps

            row = {
                "D": D, "B": B, "T": T, "N_cf": N_cf,
                "single_e150_ms_per_ep": single_ms,
                "pipelined_dual_ms_per_ep": pipe_ms,
                "dual_pipelined_speedup": single_ms / max(pipe_ms, 1e-6),
            }
            results.append(row)
            print(
                f"Pipelined D={D:4d} B={B:3d} N_cf={N_cf} | single_e150={single_ms:6.2f}ms | "
                f"dual_pipe={pipe_ms:6.2f}ms | speedup={row['dual_pipelined_speedup']:.2f}x"
            )
    finally:
        ttnn.CloseDevices(devices)

    out_path = ROOT / "results" / "stage_g_grayskull_pipelined.json"
    out_path.write_text(json.dumps({"stage": "G_pipelined_dual_card", "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
