#!/usr/bin/env python3
"""Test 07: Decouple the confounds behind the HiFi4 < LoFi accuracy anomaly (audit #6).

Exp 03 found bf16/HiFi4 (rel-L2 5.4%) LESS accurate than bf16/LoFi (3.2%), with math_approx_mode
toggled only for LoFi, a reference built from unquantized FP32 inputs, and the output dtype tied
to the input dtype. This test varies one factor at a time on a common input set:

  A. fidelity {HiFi4,HiFi2,LoFi} x approx_mode {False,True}  (bf16 in / bf16 out)
  B. input dtype {bf16,bf8_b,bf4_b} with FIXED bf16 output
  C. output dtype {bf16,bf8_b,bf4_b} with FIXED bf16 inputs
  D. fp32_dest_acc_en {False,True} when the kernel config supports it (skipped if not)
  E. two input distributions: N(0, 0.05) and U(-1, 1)
Errors are reported against BOTH (i) an FP64 reference on the original inputs and (ii) an FP64
reference on the dtype-quantized inputs (read back from device), separating quantization error
from compute/accumulation error. Each point is repeated; PCC and rel-L2 are medians.

NOT RUN YET. ~1-2 min per card (no sustained load). Output: data/07_accuracy_isolation_results.json
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stress_common import ThermalAbort, check_guard, make_recorder, save_json, summarize, verify_device_mapping

N = 1024
REPEATS = 5
FIDS = {"HiFi4": ttnn.MathFidelity.HiFi4, "HiFi2": ttnn.MathFidelity.HiFi2, "LoFi": ttnn.MathFidelity.LoFi}
DTYPES = {"bf16": ttnn.bfloat16, "bf8_b": ttnn.bfloat8_b, "bf4_b": ttnn.bfloat4_b}


def metrics(out: torch.Tensor, ref: torch.Tensor) -> Dict[str, float]:
    o = out.double().flatten()
    r = ref.flatten()
    pcc = torch.corrcoef(torch.stack([o, r]))[0, 1].item()
    rel = (torch.norm(o - r) / torch.norm(r)).item()
    return {"pcc": pcc, "rel_l2": rel}


def make_cfg(dev, fid, approx: bool, fp32_acc: Optional[bool]):
    kwargs = dict(math_fidelity=fid, math_approx_mode=approx)
    if fp32_acc is not None:
        kwargs["fp32_dest_acc_en"] = fp32_acc
    return ttnn.init_device_compute_kernel_config(dev.arch(), **kwargs)


def one_point(dev, a_pt, b_pt, in_dt, out_dt, fid, approx, fp32_acc) -> Dict[str, object]:
    cfg = make_cfg(dev, fid, approx, fp32_acc)
    a = ttnn.from_torch(a_pt, dtype=in_dt, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(b_pt, dtype=in_dt, layout=ttnn.TILE_LAYOUT, device=dev)
    # Quantized-input reference: read the operands back as stored on device.
    a_q = ttnn.to_torch(a).double()
    b_q = ttnn.to_torch(b).double()
    ref_orig = a_pt.double() @ b_pt.double()
    ref_quant = a_q @ b_q
    vs_orig, vs_quant = [], []
    for _ in range(REPEATS):
        c = ttnn.matmul(a, b, compute_kernel_config=cfg, dtype=out_dt)
        ttnn.synchronize_device(dev)
        out = ttnn.to_torch(c)
        c.deallocate(True)
        vs_orig.append(metrics(out, ref_orig))
        vs_quant.append(metrics(out, ref_quant))
    a.deallocate(True)
    b.deallocate(True)
    return {
        "vs_original_inputs": {k: summarize([m[k] for m in vs_orig]) for k in ("pcc", "rel_l2")},
        "vs_quantized_inputs": {k: summarize([m[k] for m in vs_quant]) for k in ("pcc", "rel_l2")},
    }


def run_card(dev, device_id: int, label: str, rec) -> Dict[str, object]:
    rec.set_phase(f"t07_{label}")
    torch.manual_seed(2468)
    dists = {
        "normal_0.05": (torch.randn((N, N)) * 0.05, torch.randn((N, N)) * 0.05),
        "uniform_pm1": (torch.rand((N, N)) * 2 - 1, torch.rand((N, N)) * 2 - 1),
    }
    pts: List[Dict[str, object]] = []

    def record(factor, dist, in_n, out_n, fid_n, approx, acc, r):
        row = {"factor": factor, "dist": dist, "in_dtype": in_n, "out_dtype": out_n, "fidelity": fid_n,
               "approx_mode": approx, "fp32_dest_acc": acc, **r}
        pts.append(row)
        print(f"  [{label}] {factor:6s} {dist:11s} in={in_n:5s} out={out_n:5s} {fid_n:5s} approx={approx!s:5s} acc={acc!s:5s} "
              f"relL2(orig)={r['vs_original_inputs']['rel_l2']['median']:.4f} relL2(quant)={r['vs_quantized_inputs']['rel_l2']['median']:.4f}")

    for dist, (a_f, b_f) in dists.items():
        a_pt, b_pt = a_f.to(torch.bfloat16), b_f.to(torch.bfloat16)  # identical bf16 host inputs for all configs
        # A: fidelity x approx (bf16 in/out)
        for fid_n, fid in FIDS.items():
            for approx in (False, True):
                check_guard(rec)
                record("A", dist, "bf16", "bf16", fid_n, approx, None, one_point(dev, a_pt, b_pt, DTYPES["bf16"], DTYPES["bf16"], fid, approx, None))
        # B: input dtype sweep, fixed bf16 output, HiFi4, approx False
        for in_n, in_dt in DTYPES.items():
            check_guard(rec)
            record("B", dist, in_n, "bf16", "HiFi4", False, None, one_point(dev, a_pt, b_pt, in_dt, DTYPES["bf16"], FIDS["HiFi4"], False, None))
        # C: output dtype sweep, fixed bf16 inputs
        for out_n, out_dt in DTYPES.items():
            check_guard(rec)
            record("C", dist, "bf16", out_n, "HiFi4", False, None, one_point(dev, a_pt, b_pt, DTYPES["bf16"], out_dt, FIDS["HiFi4"], False, None))
        # D: fp32 dest accumulation (may be unsupported on this arch/version -> recorded as skipped)
        for acc in (False, True):
            check_guard(rec)
            try:
                record("D", dist, "bf16", "bf16", "HiFi4", False, acc, one_point(dev, a_pt, b_pt, DTYPES["bf16"], DTYPES["bf16"], FIDS["HiFi4"], False, acc))
            except Exception as e:  # unsupported kwarg / kernel config on Grayskull
                pts.append({"factor": "D", "dist": dist, "fp32_dest_acc": acc, "skipped": f"{type(e).__name__}: {e}"})
                print(f"  [{label}] D fp32_dest_acc={acc} skipped: {type(e).__name__}")
    return {"device_id": device_id, "card_type": label, "matrix_n": N, "points": pts}


def main() -> int:
    rec = make_recorder("07_accuracy_isolation")
    rec.start()
    print("=== Test 07: Accuracy confound isolation ===")
    results: List[Dict[str, object]] = []
    aborted = None
    try:
        devs = ttnn.CreateDevices([0, 1])
        verify_device_mapping(devs)
        try:
            results.append(run_card(devs[0], 0, "e150", rec))
            results.append(run_card(devs[1], 1, "e75", rec))
        except ThermalAbort as e:
            aborted = str(e)
            print("THERMAL ABORT:", e)
        finally:
            ttnn.CloseDevices(devs)
    finally:
        rec.stop_and_save()
        save_json("07_accuracy_isolation_results.json", {"experiment": "07_accuracy_confound_isolation", "aborted": aborted, "cards": results})
    return 0 if aborted is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
