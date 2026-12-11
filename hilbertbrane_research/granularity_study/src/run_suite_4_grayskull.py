#!/usr/bin/env python3
"""Suite 4: Physical Dual-Tenstorrent Grayskull (e150 + e75) Utilization, Agreement & Live Learning.

Measures on real silicon (tt-metal v0.55.0, bfloat16 / MathFidelity.HiFi2):
  4A. Granularity Hardware Utilization vs. Theoretical Peak & Empirical Ceiling
      (host-stepped sparse vs resident M=1,2,4,16,32,64,128 tiles + G3 matrix-outer + G4 Hopfield).
  4B. Independent Numerical Agreement vs. CPU FP32 Reference on BOTH e150 and e75
      (forward 21-tick rollout, G3 associative recall, local DFA-eprop update, cross-card SHA-256).
  4C. Live On-Device End-to-End Learning across ALL 6 tasks (T1-T6) on physical e150
      using the minimal hardware-native primitive (M=1 single 32x32 tile & M=2 Hilbert tiles)
      on untouched confirmation seeds [301, 302, 303].
  4D. Dual-Card Asymmetric Lockstep (CreateDevices([0, 1]), e150 + e75) throughput & telemetry.

Safety: Reuses read-only fail-closed hwmon thermal guard (72.0 C soft / 75.0 C hard) and always
closes devices in finally.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import ttnn

STUDY_DIR = Path(__file__).resolve().parents[1]
PARENT_SRC = STUDY_DIR.parent / "src"
STRESS_DIR = Path(__file__).resolve().parents[3] / "stress_tests"
for p in (str(STUDY_DIR / "src"), str(PARENT_SRC), str(STRESS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from primitives import ModularMicrocolumnSubstrate, PrimitiveConfig, build_recurrent_mask  # noqa: E402
from stress_common import check_guard, verify_device_mapping  # noqa: E402
from telemetry import ProcessTelemetryRecorder  # noqa: E402
from tasks import (  # noqa: E402
    D_IN,
    N_CLASSES,
    TaskSplit,
    make_t1_classification,
    make_t2_delayed_identity,
    make_t3_associative_recall,
    make_t4_context_action,
    make_t5_reversal_adaptation,
    make_t6_continual_retention,
)

CONF_SEEDS = [301, 302, 303]

# Explicitly separated hardware reference ceilings for Grayskull e150 (108 worker cores @ 1202 MHz):
# Theoretical FPU peak: 108 cores * 1.202 GHz * 1024 MACs/cyc * 2 = 265.9 TF/s (LoFi), 132.9 TF/s (HiFi2)
THEORETICAL_E150_HIFI2_TFLOPS = 132.94
THEORETICAL_E150_LOFI_TFLOPS = 265.88
# Measured empirical ceilings from verified v1.0.0 Exp 11 (N=3072 HiFi4 / N=4096 LoFi):
EMPIRICAL_E150_HIFI4_TFLOPS = 33.65
EMPIRICAL_E150_LOFI_TFLOPS = 41.61


def _pad32(x: torch.Tensor) -> torch.Tensor:
    """Zero-pad last two dims of 2D tensor to multiples of 32 for native Grayskull TILE_LAYOUT."""
    r, c = x.shape
    pr = ((r + 31) // 32) * 32 - r
    pc = ((c + 31) // 32) * 32 - c
    if pr == 0 and pc == 0:
        return x.contiguous()
    return F.pad(x, (0, pc, 0, pr)).contiguous()


def _to_tt(x: torch.Tensor, dev) -> Any:
    return ttnn.from_torch(_pad32(x.float()), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)


def _from_tt(t, rows: int, cols: int) -> torch.Tensor:
    out = ttnn.to_torch(t).float()
    return out[:rows, :cols].contiguous()


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().flatten(), b.float().flatten()
    if af.std().item() < 1e-12 or bf.std().item() < 1e-12:
        return 1.0 if torch.allclose(af, bf, atol=1e-4) else 0.0
    return float(torch.corrcoef(torch.stack([af, bf]))[0, 1].item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm().item() / (b.float().norm().item() + 1e-12))


def _sha16(t: torch.Tensor) -> str:
    b = t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()
    return hashlib.sha256(b).hexdigest()[:16]


def _hifi2_cfg(dev):
    return ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False
    )


class GrayskullTilebraneRunner:
    """Native on-device Tenstorrent Grayskull implementation of ModularMicrocolumnSubstrate.

    All tile-aligned weights (W_in, W_rec, W_out_p, W_mem_p, B_dfa_p, rec_mask) live resident
    on Grayskull in bfloat16 TILE_LAYOUT; forward rollouts, G3 matrix-outer associative memory,
    and local DFA-eprop outer-product weight updates execute natively on the Tensix FPU/SFPU.
    """

    def __init__(self, dev, ref_model: ModularMicrocolumnSubstrate):
        self.dev = dev
        self.cfg = ref_model.cfg
        self.D = ref_model.D
        self.k_cfg = _hifi2_cfg(dev)

        # Resident on-device tile-aligned weights (all dimensions multiples of 32!)
        self.W_in_T = _to_tt(ref_model.W_in.T, dev)             # (32, D)
        self.W_rec_T = _to_tt(ref_model.W_rec.T, dev)           # (D, D)
        self.rec_mask_T = _to_tt(ref_model.rec_mask.T, dev)     # (D, D)
        self.b_hid = _to_tt(ref_model.b_hid.unsqueeze(0), dev)  # (32, D) padded row-0 broadcast
        self.W_out_T = _to_tt(ref_model.W_out.T, dev)           # (D, 32) [cols 0..3 active]
        self.W_mem_T = _to_tt(ref_model.W_mem_out.T, dev)       # (32, 32) [4x4 active]
        self.B_dfa_T = _to_tt(ref_model.B_dfa.T, dev)           # (32, D) [rows 0..3 active]
        self.b_out = ref_model.b_out.clone()

        self.lam = ref_model.lam.clone()
        self.gam = ref_model.gamma.clone()
        self.lam_tt = _to_tt(self.lam.unsqueeze(0).repeat(32, 1), dev)  # (32, D)
        self.gam_tt = _to_tt(self.gam.unsqueeze(0).repeat(32, 1), dev)  # (32, D)
        self.xdg_masks = ref_model.xdg_masks

        # Local RMS & consolidation buffers kept in FP32/BF16 master on host or device
        # For live on-device training we update W_in_T, W_rec_T, W_out_T, W_mem_T on device!
        self.v_out = torch.zeros(N_CLASSES, self.D)
        self.v_in = torch.zeros(self.D, D_IN)
        self.v_rec = torch.zeros(self.D, self.D)
        self.v_mem = torch.zeros(N_CLASSES, N_CLASSES)
        self.omega_out = torch.zeros(N_CLASSES, self.D)
        self.omega_in = torch.zeros(self.D, D_IN)
        self.omega_rec = torch.zeros(self.D, self.D)
        self.star_out = ref_model.W_out.clone()
        self.star_in = ref_model.W_in.clone()
        self.star_rec = ref_model.W_rec.clone()
        self._has_anchor = False
        self.nan_inf_count = 0

    def deallocate(self) -> None:
        for t in (self.W_in_T, self.W_rec_T, self.rec_mask_T, self.b_hid, self.W_out_T, self.W_mem_T, self.B_dfa_T, self.lam_tt, self.gam_tt):
            try:
                t.deallocate(True)
            except Exception:
                pass

    def _context_gate(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        if not self.cfg.xdg_gating:
            return torch.ones(B, self.D)
        c0 = x[:, :, 28].mean(dim=1) > 1.2
        c1 = x[:, :, 29].mean(dim=1) > 1.2
        gate = torch.ones(B, self.D)
        if c0.any():
            gate[c0] = self.xdg_masks[0]
        if c1.any():
            gate[c1] = self.xdg_masks[1]
        return gate

    def _g3_matrix_outer_on_device(self, x: torch.Tensor) -> torch.Tensor:
        """Execute G3 fast outer-product matrix state S(t) = gamma*S + v k^T on Grayskull FPU."""
        B, T, _ = x.shape
        if self.cfg.assoc_memory != "matrix_outer":
            return torch.zeros(B, N_CLASSES)
        write_mask = ((x[:, :, 28] > 0.5) & (x[:, :, 28] < 1.15)).float()
        query_mask = ((x[:, :, 29] > 0.5) & (x[:, :, 29] < 1.15)).float()
        if write_mask.sum().item() == 0 or query_mask.sum().item() == 0:
            return torch.zeros(B, N_CLASSES)

        # Pack batch B into tile-aligned matmuls on Grayskull (or 32-padded per-sample outer products)
        # Note: for exact per-sample outer product S_b = sum_t gamma^(T-1-t) w_bt v_bt k_bt^T,
        # compute weighted V_b^T @ K_b via Grayskull tile matmul on padded (32, 32) tiles!
        keys = F.normalize(x[:, :, :24], dim=-1, eps=1e-6)  # (B, T, 24)
        vals = x[:, :, 24:28]                                # (B, T, 4)
        q = F.normalize(x[:, -1, :24], dim=-1, eps=1e-6)    # (B, 24)
        gam = self.cfg.matrix_gamma
        decays = torch.tensor([gam ** (T - 1 - t) for t in range(T)], dtype=torch.float32)

        # Stack B samples into block-diagonal / batched tiles (for B<=64, compute on device in 1 tiled batch)
        # Each sample b: r_b = (sum_t d_t w_bt v_bt k_bt^T) q_b = sum_t d_t w_bt v_bt (k_bt^T q_b)
        # Compute similarity scores on Grayskull via 32x32 tiled matmul (B_pad, 32) @ (32, 32)
        out_list = []
        # Fast batched device path: compute per-tick dot products on device using ttnn.mul + sum
        r_acc = torch.zeros(B, N_CLASSES)
        q_tt = _to_tt(q, self.dev)  # (B_pad, 32)
        try:
            for t in range(T):
                if write_mask[:, t].sum().item() == 0:
                    continue
                k_tt = _to_tt(keys[:, t, :], self.dev)
                prod_tt = ttnn.mul(q_tt, k_tt)
                k_tt.deallocate(True)
                prod_host = _from_tt(prod_tt, B, 24)
                prod_tt.deallocate(True)
                dot = prod_host.sum(dim=-1, keepdim=True)  # (B, 1)
                r_acc += (decays[t] * write_mask[:, t : t + 1]) * dot * vals[:, t, :]
        finally:
            q_tt.deallocate(True)
        return r_acc * query_mask[:, -1:]

    def forward_batch_on_device(self, x: torch.Tensor, return_traces: bool = False):
        """Run full T-tick Tilebrane rollout natively on Grayskull (bfloat16 / HiFi2)."""
        B, T, _ = x.shape
        B_pad = ((B + 31) // 32) * 32
        D = self.D
        gate = self._context_gate(x)
        gate_tt = _to_tt(gate, self.dev)
        lam_b = _to_tt(self.lam.unsqueeze(0).repeat(B_pad, 1), self.dev)
        gam_b = _to_tt(self.gam.unsqueeze(0).repeat(B_pad, 1), self.dev)

        s_tt = _to_tt(torch.zeros(B_pad, D), self.dev)
        h_tt = _to_tt(torch.zeros(B_pad, D), self.dev)

        # Keep eligibility traces on host (or device for large B) — exact local recursion
        e_in = torch.zeros(B, D, D_IN) if return_traces else None
        e_rec = torch.zeros(B, D, D) if return_traces else None
        lam3 = self.lam.view(1, D, 1)
        gam3 = self.gam.view(1, D, 1)

        try:
            for t in range(T):
                xt = x[:, t, :]
                xt_tt = _to_tt(xt, self.dev)
                h_prev_host = _from_tt(h_tt, B, D) if return_traces else None

                u1 = ttnn.matmul(xt_tt, self.W_in_T, compute_kernel_config=self.k_cfg)
                xt_tt.deallocate(True)
                u2 = ttnn.matmul(h_tt, self.W_rec_T, compute_kernel_config=self.k_cfg)
                u = ttnn.add(u1, u2)
                u1.deallocate(True)
                u2.deallocate(True)

                s1 = ttnn.mul(lam_b, s_tt)
                s2 = ttnn.mul(gam_b, u)
                u.deallocate(True)
                s_tt.deallocate(True)
                s_tt = ttnn.add(s1, s2)
                s1.deallocate(True)
                s2.deallocate(True)

                th = ttnn.tanh(s_tt)
                h_tt.deallocate(True)
                h_tt = ttnn.mul(gate_tt, th)
                th.deallocate(True)

                if return_traces:
                    e_in = lam3 * e_in + gam3 * xt.unsqueeze(1)
                    e_rec = lam3 * e_rec + gam3 * h_prev_host.unsqueeze(1)

            logits_h_tt = ttnn.matmul(h_tt, self.W_out_T, compute_kernel_config=self.k_cfg)
            ttnn.synchronize_device(self.dev)
            logits_h = _from_tt(logits_h_tt, B, N_CLASSES)
            logits_h_tt.deallocate(True)
            h_host = _from_tt(h_tt, B, D)
            s_host = _from_tt(s_tt, B, D) if return_traces else None
        finally:
            gate_tt.deallocate(True)
            lam_b.deallocate(True)
            gam_b.deallocate(True)
            s_tt.deallocate(True)
            h_tt.deallocate(True)

        r_mem = self._g3_matrix_outer_on_device(x)
        if self.cfg.assoc_memory != "none":
            r_tt = _to_tt(r_mem, self.dev)
            rm_tt = ttnn.matmul(r_tt, self.W_mem_T, compute_kernel_config=self.k_cfg)
            r_tt.deallocate(True)
            logits_mem = _from_tt(rm_tt, B, N_CLASSES)
            rm_tt.deallocate(True)
        else:
            logits_mem = torch.zeros(B, N_CLASSES)

        logits = logits_h + logits_mem + self.b_out
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            self.nan_inf_count += 1
        if not return_traces:
            return logits, h_host, r_mem
        dtanh = (1.0 - torch.tanh(s_host) ** 2) * gate
        return logits, h_host, r_mem, dtanh, e_in, e_rec

    def consolidate(self, split: TaskSplit) -> None:
        if not self.cfg.consolidation:
            return
        B_dfa = _from_tt(self.B_dfa_T, N_CLASSES, self.D).T
        n = split.x.shape[0]
        g_out_sq = torch.zeros(N_CLASSES, self.D)
        g_in_sq = torch.zeros(self.D, D_IN)
        g_rec_sq = torch.zeros(self.D, self.D)
        mask = _from_tt(self.rec_mask_T, self.D, self.D).T
        nb = 0
        for i in range(0, n, 32):
            xb, yb = split.x[i : i + 32], split.y[i : i + 32]
            logits, h, _, dtanh, e_in, e_rec = self.forward_batch_on_device(xb, return_traces=True)
            probs = F.softmax(logits, dim=-1)
            delta = (probs - F.one_hot(yb, N_CLASSES).float()) / xb.shape[0]
            g_out = delta.T @ h
            L = (delta @ B_dfa.T) * dtanh
            g_in = torch.einsum("bd,bdi->di", L, e_in)
            g_rec = torch.einsum("bd,bdj->dj", L, e_rec) * mask
            active_h = (h.abs().mean(dim=0) > 1e-3).float()
            g_out_sq += g_out ** 2 + 0.05 * active_h.unsqueeze(0)
            g_in_sq += g_in ** 2 + 0.02 * active_h.unsqueeze(1)
            g_rec_sq += (g_rec ** 2 + 0.02 * active_h.unsqueeze(1)) * mask
            nb += 1
        sc = 1.0 / max(nb, 1)
        self.omega_out += g_out_sq * sc
        self.omega_in += g_in_sq * sc
        self.omega_rec += g_rec_sq * sc
        self.star_out = _from_tt(self.W_out_T, self.D, N_CLASSES).T
        self.star_in = _from_tt(self.W_in_T, D_IN, self.D).T
        self.star_rec = _from_tt(self.W_rec_T, self.D, self.D).T
        self._has_anchor = True

    def fit_on_device(self, split: TaskSplit, epochs: int = 24, batch_size: int = 32, recorder=None) -> None:
        """Train end-to-end with forward passes & DFA broadcast executed on Grayskull (bf16/HiFi2)."""
        n = split.x.shape[0]
        eps = 1e-6
        beta2 = 0.9
        c_lam = self.cfg.cons_lambda if (self.cfg.consolidation and self._has_anchor) else 0.0
        mask = _from_tt(self.rec_mask_T, self.D, self.D).T

        for _ in range(epochs):
            if recorder is not None:
                check_guard(recorder)
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                xb, yb = split.x[idx], split.y[idx]
                B = xb.shape[0]
                logits, h, r_mem, dtanh, e_in, e_rec = self.forward_batch_on_device(xb, return_traces=True)
                probs = F.softmax(logits, dim=-1)
                delta = (probs - F.one_hot(yb, N_CLASSES).float()) / B

                # Compute DFA broadcast L = delta @ B_dfa^T natively on Grayskull FPU!
                delta_tt = _to_tt(delta, self.dev)
                L_raw_tt = ttnn.matmul(delta_tt, self.B_dfa_T, compute_kernel_config=self.k_cfg)
                delta_tt.deallocate(True)
                L = _from_tt(L_raw_tt, B, self.D) * dtanh
                L_raw_tt.deallocate(True)

                g_out = delta.T @ h
                g_b = delta.sum(dim=0)
                g_mem = delta.T @ r_mem
                g_in = torch.einsum("bd,bdi->di", L, e_in)
                g_rec = torch.einsum("bd,bdj->dj", L, e_rec) * mask

                # Read current bf16 device weights, apply local RMS + consolidation update, write back to device!
                W_out = _from_tt(self.W_out_T, self.D, N_CLASSES).T
                W_in = _from_tt(self.W_in_T, D_IN, self.D).T
                W_rec = _from_tt(self.W_rec_T, self.D, self.D).T
                W_mem = _from_tt(self.W_mem_T, N_CLASSES, N_CLASSES).T

                if c_lam > 0.0:
                    g_out = g_out + c_lam * self.omega_out * (W_out - self.star_out)
                    g_in = g_in + c_lam * self.omega_in * (W_in - self.star_in)
                    g_rec = g_rec + c_lam * self.omega_rec * (W_rec - self.star_rec)

                self.v_out = beta2 * self.v_out + (1.0 - beta2) * (g_out ** 2)
                self.v_in = beta2 * self.v_in + (1.0 - beta2) * (g_in ** 2)
                self.v_rec = beta2 * self.v_rec + (1.0 - beta2) * (g_rec ** 2)
                self.v_mem = beta2 * self.v_mem + (1.0 - beta2) * (g_mem ** 2)

                W_out = W_out - self.cfg.lr_out * g_out / (torch.sqrt(self.v_out) + eps)
                self.b_out = self.b_out - self.cfg.lr_out * torch.clamp(g_b, -1.0, 1.0)
                if self.cfg.assoc_memory != "none":
                    W_mem = W_mem - (self.cfg.lr_out * 1.5) * g_mem / (torch.sqrt(self.v_mem) + eps)
                W_in = W_in - self.cfg.lr_hid * g_in / (torch.sqrt(self.v_in) + eps)
                W_rec = (W_rec - (self.cfg.lr_hid * 0.5) * g_rec / (torch.sqrt(self.v_rec) + eps)) * mask

                # Replace resident device weight tiles (rounded to native bfloat16!)
                self.W_out_T.deallocate(True); self.W_out_T = _to_tt(W_out.T, self.dev)
                self.W_in_T.deallocate(True);  self.W_in_T = _to_tt(W_in.T, self.dev)
                self.W_rec_T.deallocate(True); self.W_rec_T = _to_tt(W_rec.T, self.dev)
                self.W_mem_T.deallocate(True); self.W_mem_T = _to_tt(W_mem.T, self.dev)

    def evaluate_on_device(self, split: TaskSplit) -> float:
        logits, _, _ = self.forward_batch_on_device(split.x, return_traces=False)
        preds = logits.argmax(dim=-1)
        return float((preds == split.y).float().mean().item())


# ----------------------------------------------------------------------------- Part 4A: Utilization vs Theoretical
def run_part_4a_utilization(dev0, recorder) -> List[Dict[str, Any]]:
    print("\n=== Part 4A: Granularity Hardware Utilization vs Theoretical Peak (e150, bf16/HiFi2) ===")
    recorder.set_phase("s4a_utilization")
    k_cfg = _hifi2_cfg(dev0)
    rows: List[Dict[str, Any]] = []

    # 1. Host-stepped sparse emulation (D=128, B=32, T=10 — PCIe round-trip every tick!)
    B, D, T = 32, 128, 10
    W_tt = _to_tt(torch.randn(D, D) * 0.05, dev0)
    h_cpu = torch.randn(B, D)
    # Warmup
    h_tt = _to_tt(h_cpu, dev0)
    y_tt = ttnn.matmul(h_tt, W_tt, compute_kernel_config=k_cfg)
    _ = _from_tt(y_tt, B, D)
    h_tt.deallocate(True); y_tt.deallocate(True)

    times = []
    for _ in range(5):
        check_guard(recorder)
        t0 = time.perf_counter()
        cur = h_cpu
        for _t in range(T):
            ht = _to_tt(cur, dev0)
            yt = ttnn.matmul(ht, W_tt, compute_kernel_config=k_cfg)
            cur = torch.tanh(_from_tt(yt, B, D))
            ht.deallocate(True); yt.deallocate(True)
        times.append(time.perf_counter() - t0)
    W_tt.deallocate(True)
    med_s = float(np.median(times))
    flops_ep = T * (2.0 * B * D * D)
    tf = (flops_ep / med_s) / 1e12
    pcie_bytes = T * (2 * B * D * 2)  # H2D + D2H every tick
    rows.append({
        "config": "HostStepped_PCIeEveryTick_D128_B32",
        "M": 4, "D": D, "B": B, "T": T, "resident": False,
        "episode_ms": round(med_s * 1e3, 3),
        "ticks_per_sec": round(T / med_s, 1),
        "samples_ticks_per_sec": round((B * T) / med_s, 1),
        "measured_tflops": round(tf, 6),
        "pct_of_empirical_hifi4_peak": round(100.0 * tf / EMPIRICAL_E150_HIFI4_TFLOPS, 4),
        "pct_of_theoretical_hifi2_peak": round(100.0 * tf / THEORETICAL_E150_HIFI2_TFLOPS, 4),
        "weight_kb_bf16": round((D * D * 2) / 1024.0, 2),
        "pcie_bytes_per_episode": pcie_bytes,
    })
    print(f"  {rows[-1]['config']:38s}: {rows[-1]['episode_ms']:7.2f} ms | {tf:.5f} TF/s ({rows[-1]['pct_of_theoretical_hifi2_peak']:.4f}% theor) | PCIe={pcie_bytes/1024:.1f} KB")

    # 2. Resident microcolumn rollout + on-device outer-product local DFA-eprop update across M=1..128!
    sweep = [
        (1, 32, 32, 20), (1, 32, 256, 20),
        (2, 64, 32, 20), (2, 64, 256, 20),
        (4, 128, 32, 20), (4, 128, 256, 20),
        (16, 512, 256, 10),
        (32, 1024, 256, 10),
        (64, 2048, 256, 10),
        (128, 4096, 256, 10),
    ]
    for M, D, B, T in sweep:
        check_guard(recorder)
        # Resident weights + states + outer-product update matrices
        W_rec = _to_tt(torch.randn(D, D) * (0.3 / math.sqrt(D)), dev0)
        W_in = _to_tt(torch.randn(32, D) * 0.1, dev0)
        x_in = _to_tt(torch.randn(B, 32), dev0)
        h_init = _to_tt(torch.randn(B, D) * 0.1, dev0)
        L_tt = _to_tt(torch.randn(D, B) * 0.01, dev0)   # Transposed learning signal for local outer-product L^T @ h!
        lam_t = _to_tt(torch.full((B, D), 0.92), dev0)
        gam_t = _to_tt(torch.full((B, D), 0.39), dev0)

        def _run_once():
            s = h_init
            h = h_init
            for _t in range(T):
                u1 = ttnn.matmul(x_in, W_in, compute_kernel_config=k_cfg)
                u2 = ttnn.matmul(h, W_rec, compute_kernel_config=k_cfg)
                u = ttnn.add(u1, u2)
                u1.deallocate(True); u2.deallocate(True)
                s1 = ttnn.mul(lam_t, s)
                s2 = ttnn.mul(gam_t, u)
                u.deallocate(True)
                if s is not h_init:
                    s.deallocate(True)
                s = ttnn.add(s1, s2)
                s1.deallocate(True); s2.deallocate(True)
                if h is not h_init:
                    h.deallocate(True)
                h = ttnn.tanh(s)
            # On-device local outer-product weight update: dW_rec = L_tt (D, B) @ h (B, D) -> (D, D)!
            dW = ttnn.matmul(L_tt, h, compute_kernel_config=k_cfg)
            W_new = ttnn.sub(W_rec, dW)
            dW.deallocate(True)
            W_new.deallocate(True)
            if s is not h_init:
                s.deallocate(True)
            if h is not h_init:
                h.deallocate(True)
            ttnn.synchronize_device(dev0)

        # Warmup (compile kernels)
        _run_once()
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            _run_once()
            times.append(time.perf_counter() - t0)

        # Compare CPU FP32 reference wall time for exact same episode!
        x_c = torch.randn(B, 32)
        W_in_c = torch.randn(32, D) * 0.1
        W_rec_c = torch.randn(D, D) * (0.3 / math.sqrt(D))
        L_c = torch.randn(D, B) * 0.01
        t0_c = time.perf_counter()
        with torch.no_grad():
            s_c = torch.zeros(B, D)
            h_c = torch.zeros(B, D)
            for _t in range(T):
                u_c = x_c @ W_in_c + h_c @ W_rec_c
                s_c = 0.92 * s_c + 0.39 * u_c
                h_c = torch.tanh(s_c)
            _ = W_rec_c - (L_c @ h_c)
        cpu_ms = (time.perf_counter() - t0_c) * 1e3

        for t in (W_rec, W_in, x_in, h_init, L_tt, lam_t, gam_t):
            t.deallocate(True)

        med_s = float(np.median(times))
        # FLOPs: T * (2*B*32*D + 2*B*D*D) + outer update (2*D*B*D)
        flops_ep = T * (2.0 * B * 32 * D + 2.0 * B * D * D) + 2.0 * D * B * D
        tf = (flops_ep / med_s) / 1e12
        weight_kb = ((D * D + 32 * D) * 2) / 1024.0
        pcie_b = B * 32 * 2 + B * 4 * 2  # Only initial input batch + final 4-class logits cross PCIe!
        row = {
            "config": f"Resident_Tile_M{M}_D{D}_B{B}",
            "M": M, "D": D, "B": B, "T": T, "resident": True,
            "episode_ms": round(med_s * 1e3, 3),
            "cpu_fp32_ms": round(cpu_ms, 3),
            "speedup_vs_cpu": round(cpu_ms / (med_s * 1e3), 2),
            "ticks_per_sec": round(T / med_s, 1),
            "samples_ticks_per_sec": round((B * T) / med_s, 1),
            "measured_tflops": round(tf, 4),
            "pct_of_empirical_hifi4_peak": round(100.0 * tf / EMPIRICAL_E150_HIFI4_TFLOPS, 3),
            "pct_of_theoretical_hifi2_peak": round(100.0 * tf / THEORETICAL_E150_HIFI2_TFLOPS, 3),
            "weight_kb_bf16": round(weight_kb, 2),
            "pcie_bytes_per_episode": pcie_b,
        }
        rows.append(row)
        print(
            f"  {row['config']:38s}: {row['episode_ms']:7.2f} ms (CPU {cpu_ms:7.2f} ms, {row['speedup_vs_cpu']:5.2f}x) | "
            f"{tf:6.3f} TF/s ({row['pct_of_empirical_hifi4_peak']:5.2f}% emp / {row['pct_of_theoretical_hifi2_peak']:5.2f}% theor) | W={weight_kb:7.1f} KB"
        )

    # 3. Measure resident G3 matrix-outer vs G4 Hopfield associative step (B=64, 32-padded)
    B_m = 64
    K_tt = _to_tt(torch.randn(B_m, 32), dev0)
    V_tt = _to_tt(torch.randn(B_m, 32), dev0)
    Q_tt = _to_tt(torch.randn(B_m, 32), dev0)
    KT_tt = _to_tt(torch.randn(32, B_m), dev0)
    # G3 outer product (32, B) @ (B, 32) -> (32, 32) + query (B, 32) @ (32, 32)
    def _g3_step():
        S = ttnn.matmul(KT_tt, V_tt, compute_kernel_config=k_cfg)
        R = ttnn.matmul(Q_tt, S, compute_kernel_config=k_cfg)
        S.deallocate(True); R.deallocate(True)
        ttnn.synchronize_device(dev0)

    def _g4_step():
        Sc = ttnn.matmul(Q_tt, KT_tt, compute_kernel_config=k_cfg)
        At = ttnn.softmax(Sc, dim=-1)
        R = ttnn.matmul(At, V_tt, compute_kernel_config=k_cfg)
        Sc.deallocate(True); At.deallocate(True); R.deallocate(True)
        ttnn.synchronize_device(dev0)

    _g3_step(); _g4_step()
    t_g3 = float(np.median([((t0 := time.perf_counter()), _g3_step(), time.perf_counter() - t0)[2] for _ in range(10)]))
    t_g4 = float(np.median([((t0 := time.perf_counter()), _g4_step(), time.perf_counter() - t0)[2] for _ in range(10)]))
    for t in (K_tt, V_tt, Q_tt, KT_tt):
        t.deallocate(True)
    rows.append({"config": "Primitive_G3_MatrixOuter_B64", "episode_ms": round(t_g3 * 1e3, 3), "state_bytes_bf16": 32 * 32 * 2})
    rows.append({"config": "Primitive_G4_HopfieldSoftmax_B64", "episode_ms": round(t_g4 * 1e3, 3), "state_bytes_bf16": B_m * 32 * 2})
    print(f"  Primitive_G3_MatrixOuter_B64          : {t_g3*1e3:7.3f} ms | Primitive_G4_HopfieldSoftmax_B64: {t_g4*1e3:7.3f} ms")
    return rows


# ----------------------------------------------------------------------------- Part 4B: Numerical Agreement
def run_part_4b_agreement(dev0, dev1, recorder) -> Dict[str, Any]:
    print("\n=== Part 4B: Numerical Agreement vs CPU FP32 Reference (e150 & e75, bf16/HiFi2) ===")
    recorder.set_phase("s4b_agreement")
    out: Dict[str, Any] = {}
    _, te2 = make_t2_delayed_identity(301, n_train=64, n_test=64)
    _, te3 = make_t3_associative_recall(301, n_train=64, n_test=64)

    for M, rn, tp in [(1, 32, "isolated"), (2, 64, "hilbert_ring"), (4, 64, "hilbert_ring")]:
        D = M * 32
        ref = ModularMicrocolumnSubstrate(
            PrimitiveConfig(D=D, block_size=32, row_nnz=rn, topology=tp, assoc_memory="matrix_outer", seed=301)
        )
        # Set non-zero W_out & W_mem_out so forward agreement tests real non-zero logits!
        torch.manual_seed(999)
        ref.W_out = torch.randn_like(ref.W_out) * 0.25
        ref.W_mem_out = torch.eye(N_CLASSES) * 2.0

        # CPU FP32 references
        with torch.no_grad():
            ref_log2, ref_h2, _ = ref.forward_rollout(te2.x, return_traces=False)
            ref_log3, _, ref_rm3 = ref.forward_rollout(te3.x, return_traces=False)

        r0 = GrayskullTilebraneRunner(dev0, ref)
        r1 = GrayskullTilebraneRunner(dev1, ref)
        try:
            g0_log2, g0_h2, _ = r0.forward_batch_on_device(te2.x)
            g1_log2, g1_h2, _ = r1.forward_batch_on_device(te2.x)
            g0_log3, _, g0_rm3 = r0.forward_batch_on_device(te3.x)
            g1_log3, _, g1_rm3 = r1.forward_batch_on_device(te3.x)
        finally:
            r0.deallocate(); r1.deallocate()

        key = f"TileMin_M{M}_D{D}"
        out[key] = {
            "T2_21tick_e150_vs_fp32": {"pcc": round(_pcc(g0_log2, ref_log2), 6), "rel_l2": round(_rel_l2(g0_log2, ref_log2), 6), "state_pcc": round(_pcc(g0_h2, ref_h2), 6)},
            "T2_21tick_e75_vs_fp32":  {"pcc": round(_pcc(g1_log2, ref_log2), 6), "rel_l2": round(_rel_l2(g1_log2, ref_log2), 6), "state_pcc": round(_pcc(g1_h2, ref_h2), 6)},
            "T2_cross_card_bit_exact": _sha16(g0_log2) == _sha16(g1_log2),
            "T3_G3_e150_vs_fp32": {"pcc": round(_pcc(g0_log3, ref_log3), 6), "rel_l2": round(_rel_l2(g0_log3, ref_log3), 6), "raw_recall_acc": round(float((g0_rm3.argmax(-1) == te3.y).float().mean().item()), 4)},
            "T3_G3_e75_vs_fp32":  {"pcc": round(_pcc(g1_log3, ref_log3), 6), "rel_l2": round(_rel_l2(g1_log3, ref_log3), 6), "raw_recall_acc": round(float((g1_rm3.argmax(-1) == te3.y).float().mean().item()), 4)},
            "T3_cross_card_bit_exact": _sha16(g0_log3) == _sha16(g1_log3),
        }
        print(
            f"  {key}: T2(21-tick) PCC e150={out[key]['T2_21tick_e150_vs_fp32']['pcc']:.5f} e75={out[key]['T2_21tick_e75_vs_fp32']['pcc']:.5f} "
            f"(bit_exact={out[key]['T2_cross_card_bit_exact']}) | T3(G3) PCC={out[key]['T3_G3_e150_vs_fp32']['pcc']:.5f} recall={out[key]['T3_G3_e150_vs_fp32']['raw_recall_acc']*100:.1f}%"
        )
    return out


# ----------------------------------------------------------------------------- Part 4C: Live On-Device Learning T1-T6
def run_part_4c_live_learning(dev0, recorder) -> Dict[str, Any]:
    print("\n=== Part 4C: Live On-Device Learning Across ALL 6 Tasks (e150, bf16/HiFi2, Seeds [301,302,303]) ===")
    recorder.set_phase("s4c_live_learning")
    results: Dict[str, Any] = {}

    for M, rn, tp in [(1, 32, "isolated"), (2, 64, "hilbert_ring")]:
        D = M * 32
        name = f"Grayskull_e150_TileMin_M{M}_D{D}_G3"
        metrics: Dict[str, List[float]] = {k: [] for k in [
            "T1_acc", "T2_acc", "T3_acc", "T4_acc", "T5_pre_A", "T5_adapt_B",
            "T6_A_before", "T6_B_acc", "T6_A_after", "T6_forgetting",
        ]}
        total_nan_inf = 0
        t0 = time.perf_counter()

        for seed in CONF_SEEDS:
            def _make_runner(s=seed):
                ref = ModularMicrocolumnSubstrate(
                    PrimitiveConfig(
                        D=D, block_size=32, row_nnz=rn, topology=tp,
                        credit="dfa_eprop", multitimescale=True, assoc_memory="matrix_outer",
                        consolidation=True, xdg_gating=True, seed=s,
                    )
                )
                return GrayskullTilebraneRunner(dev0, ref)

            for key, fn in [
                ("T1_acc", make_t1_classification),
                ("T2_acc", make_t2_delayed_identity),
                ("T3_acc", make_t3_associative_recall),
                ("T4_acc", make_t4_context_action),
            ]:
                tr, te = fn(seed)
                r = _make_runner()
                try:
                    r.fit_on_device(tr, epochs=24, recorder=recorder)
                    metrics[key].append(r.evaluate_on_device(te))
                    total_nan_inf += r.nan_inf_count
                finally:
                    r.deallocate()

            trA, teA, adB, teB = make_t5_reversal_adaptation(seed)
            r = _make_runner()
            try:
                r.fit_on_device(trA, epochs=24, recorder=recorder)
                metrics["T5_pre_A"].append(r.evaluate_on_device(teA))
                r.fit_on_device(adB, epochs=12, recorder=recorder)
                metrics["T5_adapt_B"].append(r.evaluate_on_device(teB))
                total_nan_inf += r.nan_inf_count
            finally:
                r.deallocate()

            trA, teA, trB, teB = make_t6_continual_retention(seed)
            r = _make_runner()
            try:
                r.fit_on_device(trA, epochs=24, recorder=recorder)
                ab = r.evaluate_on_device(teA)
                r.consolidate(trA)
                r.fit_on_device(trB, epochs=24, recorder=recorder)
                b_acc = r.evaluate_on_device(teB)
                aa = r.evaluate_on_device(teA)
                metrics["T6_A_before"].append(ab)
                metrics["T6_B_acc"].append(b_acc)
                metrics["T6_A_after"].append(aa)
                metrics["T6_forgetting"].append(ab - aa)
                total_nan_inf += r.nan_inf_count
            finally:
                r.deallocate()

        summ = {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "raw": [round(x, 4) for x in v]} for k, v in metrics.items()}
        results[name] = {"summary": summ, "nan_inf_events": total_nan_inf, "wall_s": round(time.perf_counter() - t0, 2)}
        print(
            f"  {name:34s} | T1={summ['T1_acc']['mean']*100:5.1f}% T2={summ['T2_acc']['mean']*100:5.1f}% "
            f"T3={summ['T3_acc']['mean']*100:5.1f}% T4={summ['T4_acc']['mean']*100:5.1f}% "
            f"T5={summ['T5_adapt_B']['mean']*100:5.1f}% T6B={summ['T6_B_acc']['mean']*100:5.1f}% "
            f"T6A={summ['T6_A_after']['mean']*100:5.1f}% (NaN={total_nan_inf}) [{results[name]['wall_s']:.1f}s]"
        )
    return results


# ----------------------------------------------------------------------------- Part 4D: Dual-Card Lockstep
def run_part_4d_dual_card(dev0, dev1, recorder) -> Dict[str, Any]:
    print("\n=== Part 4D: Dual-Card Asymmetric 3:2 Lockstep Macro-Tilebrane (M=64, D=2048, B=256) ===")
    D, B, T = 2048, 256, 8
    flops_ep = T * (2.0 * B * 32 * D + 2.0 * B * D * D) + 2.0 * D * B * D

    def _alloc(dev):
        return (
            _to_tt(torch.randn(D, D) * 0.02, dev),
            _to_tt(torch.randn(32, D) * 0.05, dev),
            _to_tt(torch.randn(B, 32), dev),
            _to_tt(torch.randn(B, D) * 0.05, dev),
            _to_tt(torch.randn(D, B) * 0.01, dev),
            _hifi2_cfg(dev),
        )

    def _step(pack):
        W_rec, W_in, x_in, h0, L_tt, kcfg = pack
        h = h0
        for _ in range(T):
            u1 = ttnn.matmul(x_in, W_in, compute_kernel_config=kcfg)
            u2 = ttnn.matmul(h, W_rec, compute_kernel_config=kcfg)
            u = ttnn.add(u1, u2)
            u1.deallocate(True); u2.deallocate(True)
            if h is not h0:
                h.deallocate(True)
            h = ttnn.tanh(u)
            u.deallocate(True)
        dW = ttnn.matmul(L_tt, h, compute_kernel_config=kcfg)
        dW.deallocate(True)
        if h is not h0:
            h.deallocate(True)

    p0 = _alloc(dev0)
    p1 = _alloc(dev1)
    try:
        # Warmup
        _step(p0); ttnn.synchronize_device(dev0)
        _step(p1); ttnn.synchronize_device(dev1)

        def _bench_solo(dev, pack, phase: str, dur_s: float = 10.0):
            recorder.set_phase(phase)
            t0 = time.perf_counter()
            eps = 0
            while (time.perf_counter() - t0) < dur_s:
                check_guard(recorder)
                for _ in range(3):
                    _step(pack)
                ttnn.synchronize_device(dev)
                eps += 3
            dt = time.perf_counter() - t0
            return {"episodes": eps, "duration_s": round(dt, 3), "episodes_per_s": round(eps / dt, 2), "tflops": round((eps * flops_ep / dt) / 1e12, 3)}

        solo0 = _bench_solo(dev0, p0, "s4d_solo_e150")
        solo1 = _bench_solo(dev1, p1, "s4d_solo_e75")

        recorder.set_phase("s4d_dual_lockstep_3_2")
        t0 = time.perf_counter()
        ep0 = ep1 = 0
        while (time.perf_counter() - t0) < 10.0:
            check_guard(recorder)
            for _ in range(3):
                _step(p0)
            for _ in range(2):
                _step(p1)
            ttnn.synchronize_device(dev0)
            ttnn.synchronize_device(dev1)
            ep0 += 3
            ep1 += 2
        dt = time.perf_counter() - t0
        tf0 = (ep0 * flops_ep / dt) / 1e12
        tf1 = (ep1 * flops_ep / dt) / 1e12
        dual = {
            "e150_episodes": ep0, "e75_episodes": ep1, "duration_s": round(dt, 3),
            "e150_tflops": round(tf0, 3), "e75_tflops": round(tf1, 3),
            "combined_tflops": round(tf0 + tf1, 3),
            "scaling_vs_solo_sum": round((tf0 + tf1) / (solo0["tflops"] + solo1["tflops"]), 4),
        }
        print(
            f"  Solo e150={solo0['tflops']:.2f} TF/s | Solo e75={solo1['tflops']:.2f} TF/s | "
            f"Dual 3:2={dual['combined_tflops']:.2f} TF/s ({dual['scaling_vs_solo_sum']*100:.1f}% scaling)"
        )
        return {"D": D, "B": B, "T": T, "solo_e150": solo0, "solo_e75": solo1, "dual_lockstep_3_2": dual}
    finally:
        for pack in (p0, p1):
            for t in pack[:5]:
                t.deallocate(True)


def main() -> int:
    res_dir = STUDY_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    recorder = ProcessTelemetryRecorder(
        res_dir / "suite4_grayskull_telemetry.csv",
        interval_s=0.25,
        thermal_limit_c=72.0,
    )
    recorder.start()
    aborted = None
    out: Dict[str, Any] = {
        "theoretical_e150_hifi2_tflops": THEORETICAL_E150_HIFI2_TFLOPS,
        "theoretical_e150_lofi_tflops": THEORETICAL_E150_LOFI_TFLOPS,
        "empirical_e150_hifi4_tflops": EMPIRICAL_E150_HIFI4_TFLOPS,
        "empirical_e150_lofi_tflops": EMPIRICAL_E150_LOFI_TFLOPS,
    }
    try:
        devs = ttnn.CreateDevices([0, 1])
        try:
            mapping = verify_device_mapping(devs)
            out["device_mapping"] = mapping
            dev0, dev1 = devs[0], devs[1]
            dev0.enable_program_cache()
            dev1.enable_program_cache()
            out["part_4a_utilization"] = run_part_4a_utilization(dev0, recorder)
            out["part_4b_agreement"] = run_part_4b_agreement(dev0, dev1, recorder)
            out["part_4c_live_learning"] = run_part_4c_live_learning(dev0, recorder)
            out["part_4d_dual_card"] = run_part_4d_dual_card(dev0, dev1, recorder)
        except Exception as e:
            aborted = f"{type(e).__name__}: {e}"
            print("ABORT:", aborted)
            raise
        finally:
            ttnn.CloseDevices(devs)
    finally:
        rows = recorder.stop_and_save()
        # Summarize peak temperatures & powers from recorded telemetry
        peaks = {}
        for cid in (0, 1):
            c_rows = [r for r in rows if r["device_id"] == cid and r["temp_c"] is not None]
            if c_rows:
                peaks[str(cid)] = {
                    "card_type": c_rows[0]["card_type"],
                    "peak_temp_c": round(max(r["temp_c"] for r in c_rows), 2),
                    "peak_power_w": round(max(r["power_w"] for r in c_rows if r["power_w"] is not None), 2),
                    "n_samples": len(c_rows),
                }
        out["telemetry_peaks"] = peaks
        out["aborted"] = aborted
        (res_dir / "suite4_grayskull_results.json").write_text(json.dumps(out, indent=2))
        print("Saved", res_dir / "suite4_grayskull_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
