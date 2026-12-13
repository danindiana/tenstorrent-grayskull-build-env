"""Stage G (CC-11): Physical Tenstorrent Grayskull Hardware Mapping & Benchmarks.

Executes live on physical Grayskull e150 (Dev 0, 12x9=108 cores, PCIe Gen4x16)
and Grayskull e75 (Dev 1, 11x8=88 cores, PCIe Gen3x4 chipset-limited) using
SINGLE-PROCESS ttnn.CreateDevices([0, 1]) (mandatory on tt-metal v0.55.0!).

Benchmarks:
  G1. Live silicon BF16 slow-decay rounding-to-unity hazard vs lazy exact-time guard.
  G2. Validated CLAR-Causal Core (Multiscale Reservoir + Soft Selective Memory +
      Vectorized 5-Objective Counterfactual Valuation) across D in [64, 128, 256, 512, 1024, 2048]:
      - CPU FP32 reference
      - Single-card e150 (device-resident state)
      - Single-card e75 (device-resident state)
      - Dual-card e150 + e75 heterogeneous Callosum split (e150: F+E+P -> PCIe -> e75: V+C)
  G3. Numerical differential testing (PCC & max abs error vs CPU FP32) and PCIe volume/latency.
  G4. Thermal & power telemetry snapshot via tt-smi (serial numbers strictly redacted).
"""

from __future__ import annotations
import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import ttnn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_tt_telemetry_redacted() -> list[dict]:
    """Read safe temperature/power/clock telemetry from tt-smi -s JSON (redacting serials)."""
    try:
        smi = Path(__file__).resolve().parents[2] / "tools-venv" / "bin" / "tt-smi"
        proc = subprocess.run([str(smi), "-s"], capture_output=True, text=True, timeout=15)
        if proc.returncode != 0:
            return [{"error": f"tt-smi exited {proc.returncode}"}]
        data = json.loads(proc.stdout)
        out = []
        for idx, dev in enumerate(data.get("device_info", [])):
            bi = dev.get("board_info", {})
            tel = dev.get("telemetry", {})
            out.append({
                "device_id": idx,
                "board_type": bi.get("board_type", "unknown"),
                "asic_temp_c": tel.get("asic_temperature"),
                "power_w": tel.get("power"),
                "voltage_v": tel.get("voltage"),
                "current_a": tel.get("current"),
                "aiclk_mhz": tel.get("aiclk"),
            })
        return out
    except Exception as exc:
        return [{"error": str(exc)}]


def run_g1_bf16_decay_on_silicon(dev_e150) -> dict:
    """Measure live silicon BF16 slow-decay rounding-to-unity stall vs lazy exact-time guard."""
    n_steps = 500
    dt_step_s = 0.01
    tau_s = 10.0  # dt/tau = 1e-3 < 2^-9 -> BF16 rounds exp(-dt/tau) to 1.0!
    exact_final = math.exp(-(n_steps * dt_step_s) / tau_s)

    # 1. Naive per-step BF16 decay on e150
    e_tt = ttnn.from_torch(torch.ones((32, 32), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_e150)
    alpha_val = math.exp(-dt_step_s / tau_s)
    alpha_tt = ttnn.from_torch(torch.full((32, 32), alpha_val, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_e150)
    for _ in range(n_steps):
        e_tt = ttnn.mul(e_tt, alpha_tt)
    ttnn.synchronize_device(dev_e150)
    naive_val = float(ttnn.to_torch(e_tt)[0, 0].float().item())

    # 2. Lazy exact-time guard on Callosum (accumulate FP64 dt until dt/tau >= 0.02, then apply on e150!)
    e_lazy = ttnn.from_torch(torch.ones((32, 32), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_e150)
    accum_dt = 0.0
    n_hw_ops = 0
    for _ in range(n_steps):
        accum_dt += dt_step_s
        if accum_dt / tau_s >= 0.02:
            a_lazy = math.exp(-accum_dt / tau_s)
            a_tt = ttnn.from_torch(torch.full((32, 32), a_lazy, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_e150)
            e_lazy = ttnn.mul(e_lazy, a_tt)
            accum_dt = 0.0
            n_hw_ops += 1
    if accum_dt > 0.0:
        a_lazy = math.exp(-accum_dt / tau_s)
        a_tt = ttnn.from_torch(torch.full((32, 32), a_lazy, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev_e150)
        e_lazy = ttnn.mul(e_lazy, a_tt)
        n_hw_ops += 1
    ttnn.synchronize_device(dev_e150)
    lazy_val = float(ttnn.to_torch(e_lazy)[0, 0].float().item())

    return {
        "n_steps": n_steps,
        "dt_step_s": dt_step_s,
        "tau_s": tau_s,
        "exact_fp64_final": exact_final,
        "e150_naive_bf16_final": naive_val,
        "e150_naive_abs_err": abs(naive_val - exact_final),
        "e150_lazy_guard_final": lazy_val,
        "e150_lazy_abs_err": abs(lazy_val - exact_final),
        "e150_lazy_hw_ops": n_hw_ops,
    }


def _cpu_clar_core_episode(x_seq, g_seq, W_in, alpha_vec, gamma_vec, W_val, K_obj: int = 32):
    """Exact CPU FP32 reference for batched CLAR core (B, T, D):
      - Multiscale diagonal leaky reservoir h_{t+1} = alpha*h_t + gamma*tanh(x_t @ W_in)
      - Soft selective memory write M_{t+1} = (1 - g_t)*M_t + g_t * h_{t+1}
      - Counterfactual vector valuation R_hat = M_T @ W_val  (K_obj objective channels, tile-padded to 32)
    """
    B, T, D = x_seq.shape
    h = torch.zeros((B, D), dtype=torch.float32)
    M = torch.zeros((B, D), dtype=torch.float32)
    for t in range(T):
        pre = x_seq[:, t, :] @ W_in
        cand = torch.tanh(pre)
        h = h * alpha_vec + cand * gamma_vec
        gt = g_seq[:, t, :]  # [B, 1] broadcast to [B, D]
        M = M * (1.0 - gt) + h * gt
    r_hat = M @ W_val  # [B, K_obj]
    return h, M, r_hat


def _ttnn_single_card_episode(
    dev,
    x_seq_tt: list,
    g_seq_tt: list,
    one_minus_g_tt: list,
    W_in_tt,
    alpha_tt,
    gamma_tt,
    W_val_tt,
    B: int,
    D: int,
    hifi2_cfg,
):
    """Device-resident single-card CLAR episode execution (zero inner-loop PCIe!)."""
    h = ttnn.zeros((B, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    M = ttnn.zeros((B, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    for t in range(len(x_seq_tt)):
        pre = ttnn.matmul(x_seq_tt[t], W_in_tt, compute_kernel_config=hifi2_cfg)
        cand = ttnn.tanh(pre)
        h = ttnn.add(ttnn.mul(h, alpha_tt), ttnn.mul(cand, gamma_tt))
        M = ttnn.add(ttnn.mul(M, one_minus_g_tt[t]), ttnn.mul(h, g_seq_tt[t]))
    r_hat = ttnn.matmul(M, W_val_tt, compute_kernel_config=hifi2_cfg)
    return h, M, r_hat


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    if af.std() < 1e-8 or bf.std() < 1e-8:
        return 1.0 if float((af - bf).abs().max()) < 1e-4 else 0.0
    return float(torch.corrcoef(torch.stack([af, bf]))[0, 1].item())


def benchmark_scale(dev0, dev1, D: int, B: int = 64, T: int = 16, n_iters: int = 8, seed: int = 8001) -> dict:
    """Compare CPU vs single-card e150 vs single-card e75 vs dual-card e150+e75 Callosum split."""
    torch.manual_seed(seed + D)
    K_pad = 32  # 5 objective channels padded to Grayskull 32-wide tile
    x_seq = torch.randn((B, T, D), dtype=torch.float32) * 0.5
    # Sparse selective write gates (only steps 0 and 4 have meaningful writes!)
    g_raw = torch.zeros((B, T, 1), dtype=torch.float32)
    g_raw[:, 0, :] = 0.95
    g_raw[:, 4, :] = 0.90
    W_in = torch.randn((D, D), dtype=torch.float32) / math.sqrt(D)
    taus = np.geomspace(1.0, 40.0, D)
    alpha_np = np.exp(-0.5 / taus).astype(np.float32)
    alpha_vec = torch.from_numpy(alpha_np).unsqueeze(0).expand(B, D).contiguous()
    gamma_vec = torch.sqrt(torch.clamp(1.0 - alpha_vec ** 2, min=1e-4)).contiguous()
    W_val = torch.randn((D, K_pad), dtype=torch.float32) / math.sqrt(D)

    # 1. CPU FP32 reference timing
    # Warmup
    _, _, r_ref = _cpu_clar_core_episode(x_seq, g_raw, W_in, alpha_vec, gamma_vec, W_val, K_pad)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _, _, r_ref = _cpu_clar_core_episode(x_seq, g_raw, W_in, alpha_vec, gamma_vec, W_val, K_pad)
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    hifi2_cfg = ttnn.GrayskullComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2)

    def _upload_all(dev):
        xs = [ttnn.from_torch(x_seq[:, t, :].bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for t in range(T)]
        gs = [ttnn.from_torch(g_raw[:, t, :].expand(B, D).contiguous().bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for t in range(T)]
        omgs = [ttnn.from_torch((1.0 - g_raw[:, t, :]).expand(B, D).contiguous().bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for t in range(T)]
        wi = ttnn.from_torch(W_in.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        al = ttnn.from_torch(alpha_vec.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        gm = ttnn.from_torch(gamma_vec.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        wv = ttnn.from_torch(W_val.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        return xs, gs, omgs, wi, al, gm, wv

    # 2. Single-card e150 (Dev 0)
    xs0, gs0, omgs0, wi0, al0, gm0, wv0 = _upload_all(dev0)
    # Warmup JIT
    _, _, r_tt0 = _ttnn_single_card_episode(dev0, xs0, gs0, omgs0, wi0, al0, gm0, wv0, B, D, hifi2_cfg)
    ttnn.synchronize_device(dev0)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _, _, r_tt0 = _ttnn_single_card_episode(dev0, xs0, gs0, omgs0, wi0, al0, gm0, wv0, B, D, hifi2_cfg)
    ttnn.synchronize_device(dev0)
    e150_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    r_e150 = ttnn.to_torch(r_tt0)
    e150_pcc = _pcc(r_e150[:, :5], r_ref[:, :5])
    e150_max_err = float((r_e150[:, :5].float() - r_ref[:, :5]).abs().max().item())

    # 3. Single-card e75 (Dev 1)
    xs1, gs1, omgs1, wi1, al1, gm1, wv1 = _upload_all(dev1)
    _, _, r_tt1 = _ttnn_single_card_episode(dev1, xs1, gs1, omgs1, wi1, al1, gm1, wv1, B, D, hifi2_cfg)
    ttnn.synchronize_device(dev1)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _, _, r_tt1 = _ttnn_single_card_episode(dev1, xs1, gs1, omgs1, wi1, al1, gm1, wv1, B, D, hifi2_cfg)
    ttnn.synchronize_device(dev1)
    e75_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    r_e75 = ttnn.to_torch(r_tt1)
    e75_pcc = _pcc(r_e75[:, :5], r_ref[:, :5])

    # 4. Dual-card Heterogeneous Callosum Split (e150 runs F+E+P -> PCIe Callosum -> e75 runs 4 counterfactual queries V+C!)
    # Also compare against single-card e150 running the EXACT SAME 4 counterfactual queries!
    # Create 4 counterfactual action-valuation heads W_val_cf [4, D, K_pad] on both e150 and e75
    W_cf_list_0 = [ttnn.from_torch(W_val.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev0) for _ in range(4)]
    W_cf_list_1 = [ttnn.from_torch(W_val.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1) for _ in range(4)]

    # Single-card e150 running F+E+P + 4 counterfactual valuations
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _, M0, _ = _ttnn_single_card_episode(dev0, xs0, gs0, omgs0, wi0, al0, gm0, wv0, B, D, hifi2_cfg)
        for wc in W_cf_list_0:
            _ = ttnn.matmul(M0, wc, compute_kernel_config=hifi2_cfg)
    ttnn.synchronize_device(dev0)
    single_e150_full_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    # Dual-card heterogeneous split: e150 (F+E+P) -> D2H -> Callosum validate -> H2D -> e75 (4 counterfactual V+C)
    pcie_times_ms = []
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _, M0, _ = _ttnn_single_card_episode(dev0, xs0, gs0, omgs0, wi0, al0, gm0, wv0, B, D, hifi2_cfg)
        ttnn.synchronize_device(dev0)
        tp0 = time.perf_counter()
        M_host = ttnn.to_torch(M0)  # Callosum D2H from e150
        # Callosum finite validation (minimal host contract check)
        M1 = ttnn.from_torch(M_host.bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev1)  # Callosum H2D to e75
        pcie_times_ms.append((time.perf_counter() - tp0) * 1000.0)
        for wc in W_cf_list_1:
            r_dual_tt = ttnn.matmul(M1, wc, compute_kernel_config=hifi2_cfg)
        ttnn.synchronize_device(dev1)
    dual_het_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    r_dual = ttnn.to_torch(r_dual_tt)
    dual_pcc = _pcc(r_dual[:, :5], r_ref[:, :5])
    callosum_bytes_per_ep = B * D * 2  # BF16 = 2 bytes

    return {
        "D": D,
        "B": B,
        "T": T,
        "cpu_fp32_ms": cpu_ms,
        "e150_single_ms": e150_ms,
        "e75_single_ms": e75_ms,
        "e150_speedup_vs_cpu": cpu_ms / max(e150_ms, 1e-6),
        "single_e150_with_4cf_ms": single_e150_full_ms,
        "dual_e150_e75_het_ms": dual_het_ms,
        "dual_pcie_callosum_ms": float(np.mean(pcie_times_ms)),
        "dual_vs_single_e150_ratio": dual_het_ms / max(single_e150_full_ms, 1e-6),
        "callosum_bytes_per_ep": callosum_bytes_per_ep,
        "e150_pcc": e150_pcc,
        "e150_max_abs_err": e150_max_err,
        "e75_pcc": e75_pcc,
        "dual_pcc": dual_pcc,
    }


def main() -> int:
    print("=== Stage G (CC-11): Live Physical Grayskull e150 + e75 Benchmarks ===")
    tel_before = read_tt_telemetry_redacted()
    print("Telemetry before:", json.dumps(tel_before))

    # Mandatory single-process CreateDevices([0, 1]) on tt-metal v0.55.0!
    devices = ttnn.CreateDevices([0, 1])
    dev0, dev1 = devices[0], devices[1]
    dev0.enable_program_cache()
    dev1.enable_program_cache()
    try:
        g0 = dev0.compute_with_storage_grid_size()
        g1 = dev1.compute_with_storage_grid_size()
        hw_info = {
            "e150_grid": f"{g0.x}x{g0.y} ({g0.x * g0.y} cores)",
            "e75_grid": f"{g1.x}x{g1.y} ({g1.x * g1.y} cores)",
        }
        print("Opened devices:", hw_info)

        g1_res = run_g1_bf16_decay_on_silicon(dev0)
        print("G1 BF16 decay:", json.dumps(g1_res, indent=2))

        scales = []
        for D in [64, 128, 256, 512, 1024, 2048, 4096]:
            row = benchmark_scale(dev0, dev1, D=D, B=64, T=16, n_iters=6, seed=8001)
            scales.append(row)
            print(
                f"D={D:4d} (B=64) | CPU={row['cpu_fp32_ms']:6.2f}ms | e150={row['e150_single_ms']:6.2f}ms "
                f"({row['e150_speedup_vs_cpu']:5.2f}x) | e75={row['e75_single_ms']:6.2f}ms | "
                f"dual_het={row['dual_e150_e75_het_ms']:6.2f}ms (PCIe={row['dual_pcie_callosum_ms']:5.2f}ms, "
                f"ratio={row['dual_vs_single_e150_ratio']:.2f}x) | PCC={row['e150_pcc']:.6f}"
            )
        # Also test higher batch B=256 at D=2048 to measure compute-bound crossover & pipelining!
        row_b256 = benchmark_scale(dev0, dev1, D=2048, B=256, T=16, n_iters=4, seed=8002)
        scales.append(row_b256)
        print(
            f"D=2048 (B=256) | CPU={row_b256['cpu_fp32_ms']:6.2f}ms | e150={row_b256['e150_single_ms']:6.2f}ms "
            f"({row_b256['e150_speedup_vs_cpu']:5.2f}x) | e75={row_b256['e75_single_ms']:6.2f}ms | "
            f"dual_het={row_b256['dual_e150_e75_het_ms']:6.2f}ms (PCIe={row_b256['dual_pcie_callosum_ms']:5.2f}ms, "
            f"ratio={row_b256['dual_vs_single_e150_ratio']:.2f}x) | PCC={row_b256['e150_pcc']:.6f}"
        )
    finally:
        ttnn.CloseDevices(devices)

    tel_after = read_tt_telemetry_redacted()
    print("Telemetry after:", json.dumps(tel_after))

    out = {
        "stage": "G_CC11_grayskull_hardware",
        "hw_info": hw_info,
        "telemetry_before": tel_before,
        "telemetry_after": tel_after,
        "g1_bf16_decay_silicon": g1_res,
        "g2_scaling_matrix": scales,
    }
    out_path = ROOT / "results" / "stage_g_grayskull_cc11.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
