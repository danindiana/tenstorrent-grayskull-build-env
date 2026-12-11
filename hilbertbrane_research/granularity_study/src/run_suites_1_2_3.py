#!/usr/bin/env python3
"""Execute Frozen Suites 1, 2, and 3 (CPU Reference + Positive Controls).

Suite 1 (Validation seeds [201, 202, 203]):
  Independent single-mechanism isolation (M1-M6) BEFORE combining.
Suite 2 (Validation seeds [201, 202, 203]):
  Computational granularity as an independent experimental variable (G1, G2a-d, G3, G4)
  under exact iso-parameter budget (D=128, P_rec=8,192).
Suite 3 (UNTOUCHED Confirmation seeds [301, 302, 303]):
  Minimal hardware-native primitive search (M=1, 2, 4 tiles; G3 vs G4) against matched-budget
  conventional positive controls (LinearRidge, MLP, BPTT-GRU H=16/32/52/128, BPTT-GRU+EWC,
  and Hilbertbrane-Mini).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch

STUDY_DIR = Path(__file__).resolve().parents[1]
PARENT_SRC = STUDY_DIR.parent / "src"
for p in (str(STUDY_DIR / "src"), str(PARENT_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hilbertbrane_mini import HilbertbraneConfig, HilbertbraneMini  # noqa: E402
from models import LinearRidgeBaseline, MLP2LayerBaseline  # noqa: E402
from primitives import IsoBudgetBPTTGRU, ModularMicrocolumnSubstrate, PrimitiveConfig  # noqa: E402
from tasks import (  # noqa: E402
    make_t1_classification,
    make_t2_delayed_identity,
    make_t3_associative_recall,
    make_t4_context_action,
    make_t5_reversal_adaptation,
    make_t6_continual_retention,
)

VAL_SEEDS = [201, 202, 203]
CONF_SEEDS = [301, 302, 303]


def _agg(vals: List[float]) -> Dict[str, float]:
    a = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std()), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "n": len(vals),
    }


def eval_model_on_all_6_tasks(factory: Callable[[int], Any], seeds: List[int]) -> Dict[str, Any]:
    """Evaluate a model factory across all 6 tasks (T1-T6) over `seeds`."""
    metrics: Dict[str, List[float]] = {
        "T1_acc": [],
        "T2_acc": [],
        "T3_acc": [],
        "T4_acc": [],
        "T5_pre_A": [],
        "T5_adapt_B": [],
        "T6_A_before": [],
        "T6_B_acc": [],
        "T6_A_after": [],
        "T6_forgetting": [],
    }
    resources = None
    t0 = time.perf_counter()

    for seed in seeds:
        # T1: 4-class stimulus classification
        tr, te = make_t1_classification(seed)
        m = factory(seed)
        if resources is None and hasattr(m, "count_resources"):
            resources = m.count_resources(t_steps=8)
        m.fit(tr)
        metrics["T1_acc"].append(m.evaluate(te))

        # T2: Delayed stimulus identity (delay=16 ticks)
        tr, te = make_t2_delayed_identity(seed)
        m = factory(seed)
        m.fit(tr)
        metrics["T2_acc"].append(m.evaluate(te))

        # T3: In-episode partial-cue associative recall
        tr, te = make_t3_associative_recall(seed)
        m = factory(seed)
        m.fit(tr)
        metrics["T3_acc"].append(m.evaluate(te))

        # T4: Context-dependent action selection
        tr, te = make_t4_context_action(seed)
        m = factory(seed)
        m.fit(tr)
        metrics["T4_acc"].append(m.evaluate(te))

        # T5: Abrupt mapping reversal (adapt for fixed 120-trial budget; no consolidation)
        trA, teA, adB, teB = make_t5_reversal_adaptation(seed)
        m = factory(seed)
        m.fit(trA)
        metrics["T5_pre_A"].append(m.evaluate(teA))
        # Fixed reversal adaptation budget (120 trials x 12 epochs)
        m.fit(adB, epochs=12)
        metrics["T5_adapt_B"].append(m.evaluate(teB))

        # T6: Continual retention (Context 0 -> consolidate -> Context 1 -> retest Context 0, zero replay)
        trA, teA, trB, teB = make_t6_continual_retention(seed)
        m = factory(seed)
        m.fit(trA)
        acc_a_before = m.evaluate(teA)
        if hasattr(m, "consolidate"):
            m.consolidate(trA)
        m.fit(trB)
        acc_b = m.evaluate(teB)
        acc_a_after = m.evaluate(teA)
        metrics["T6_A_before"].append(acc_a_before)
        metrics["T6_B_acc"].append(acc_b)
        metrics["T6_A_after"].append(acc_a_after)
        metrics["T6_forgetting"].append(acc_a_before - acc_a_after)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "summary": {k: _agg(v) for k, v in metrics.items()},
        "raw": {k: [round(x, 4) for x in v] for k, v in metrics.items()},
        "resources": resources,
        "wall_s": elapsed,
    }


def eval_hilbertbrane_mini_on_all_6(seeds: List[int]) -> Dict[str, Any]:
    """Evaluate faithful Hilbertbrane-Mini replica (sparse LIF, Q12, k_m=3, scalar 3-factor)."""
    metrics: Dict[str, List[float]] = {k: [] for k in [
        "T1_acc", "T2_acc", "T3_acc", "T4_acc", "T5_pre_A", "T5_adapt_B",
        "T6_A_before", "T6_B_acc", "T6_A_after", "T6_forgetting",
    ]}
    t0 = time.perf_counter()
    for seed in seeds:
        def _mk():
            return HilbertbraneMini(HilbertbraneConfig(seed=seed, learning_rule="three_factor", precision="q12_det"))

        for key, fn in [
            ("T1_acc", make_t1_classification),
            ("T2_acc", make_t2_delayed_identity),
            ("T3_acc", make_t3_associative_recall),
            ("T4_acc", make_t4_context_action),
        ]:
            tr, te = fn(seed)
            hb = _mk()
            hb.train_online(tr, epochs=1)
            metrics[key].append(hb.evaluate(te)["motor_action_acc"])

        trA, teA, adB, teB = make_t5_reversal_adaptation(seed)
        hb = _mk()
        hb.train_online(trA, epochs=1)
        metrics["T5_pre_A"].append(hb.evaluate(teA)["motor_action_acc"])
        hb.train_online(adB, epochs=1)
        metrics["T5_adapt_B"].append(hb.evaluate(teB)["motor_action_acc"])

        trA, teA, trB, teB = make_t6_continual_retention(seed)
        hb = _mk()
        hb.train_online(trA, epochs=1)
        ab = hb.evaluate(teA)["motor_action_acc"]
        hb.train_online(trB, epochs=1)
        b_acc = hb.evaluate(teB)["motor_action_acc"]
        aa = hb.evaluate(teA)["motor_action_acc"]
        metrics["T6_A_before"].append(ab)
        metrics["T6_B_acc"].append(b_acc)
        metrics["T6_A_after"].append(aa)
        metrics["T6_forgetting"].append(ab - aa)

    return {
        "summary": {k: _agg(v) for k, v in metrics.items()},
        "raw": {k: [round(x, 4) for x in v] for k, v in metrics.items()},
        "resources": {
            "D": 512, "block_size": 1, "n_blocks": 512,
            "p_total": int(64 * 32 + 384 * 16 + 64 * 3), "p_rec": int(384 * 16),
            "param_bytes_bf16": int((64 * 32 + 384 * 16 + 64 * 3) * 2),
            "state_bytes_bf16_per_sample": 512 * 2,
            "interblock_comm_bytes_bf16_per_tick": int(384 * 16 * 2),
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _print_row(name: str, res: Dict[str, Any]) -> None:
    s = res["summary"]
    p = (res["resources"] or {}).get("p_total", "—")
    c = (res["resources"] or {}).get("interblock_comm_bytes_bf16_per_tick", "—")
    print(
        f"  {name:34s} | P={str(p):6s} Comm={str(c):6s}B | "
        f"T1={s['T1_acc']['mean']*100:5.1f}% T2={s['T2_acc']['mean']*100:5.1f}% "
        f"T3={s['T3_acc']['mean']*100:5.1f}% T4={s['T4_acc']['mean']*100:5.1f}% "
        f"T5={s['T5_adapt_B']['mean']*100:5.1f}% T6B={s['T6_B_acc']['mean']*100:5.1f}% "
        f"T6A={s['T6_A_after']['mean']*100:5.1f}% (fg={s['T6_forgetting']['mean']*100:+5.1f}pp) [{res['wall_s']:.1f}s]"
    )


def run_suite_1() -> Dict[str, Any]:
    print("\n================ SUITE 1: Independent Mechanism Isolation (Val Seeds [201,202,203]) ================")
    configs = [
        # --- Part 1A: Pure standalone additions on Base-0 (scalar 3-factor reward) ---
        ("S1_Base0_scalar3f_b1",          dict(block_size=1,  credit="scalar_3f",   multitimescale=False, assoc_memory="none",          consolidation=False, xdg_gating=False)),
        ("S1_Shuffled3f_control",         dict(block_size=1,  credit="shuffled_3f", multitimescale=False, assoc_memory="none",          consolidation=False, xdg_gating=False)),
        ("S1_plus_M1_dense_local_only",   dict(block_size=32, credit="scalar_3f",   multitimescale=False, assoc_memory="none",          consolidation=False, xdg_gating=False)),
        ("S1_plus_M2_vector_credit_only", dict(block_size=1,  credit="dfa_eprop",   multitimescale=False, assoc_memory="none",          consolidation=False, xdg_gating=False)),
        ("S1_plus_M3_multitimescale_only",dict(block_size=1,  credit="scalar_3f",   multitimescale=True,  assoc_memory="none",          consolidation=False, xdg_gating=False)),
        ("S1_plus_M4a_matrix_mem_only",   dict(block_size=1,  credit="scalar_3f",   multitimescale=False, assoc_memory="matrix_outer",  consolidation=False, xdg_gating=False)),
        ("S1_plus_M4b_hopfield_only",     dict(block_size=1,  credit="scalar_3f",   multitimescale=False, assoc_memory="hopfield_slot", consolidation=False, xdg_gating=False)),
        # --- Part 1B: Conditional single-mechanism additions ON TOP OF working vector credit (+M2) ---
        ("S1_M2_plus_M1_dense_b32",       dict(block_size=32, credit="dfa_eprop",   multitimescale=False, assoc_memory="none",          consolidation=False, xdg_gating=False)),
        ("S1_M2_plus_M3_multitimescale",  dict(block_size=1,  credit="dfa_eprop",   multitimescale=True,  assoc_memory="none",          consolidation=False, xdg_gating=False)),
        ("S1_M2_plus_M4a_matrix_outer",   dict(block_size=1,  credit="dfa_eprop",   multitimescale=False, assoc_memory="matrix_outer",  consolidation=False, xdg_gating=False)),
        ("S1_M2_plus_M4b_hopfield_slot",  dict(block_size=1,  credit="dfa_eprop",   multitimescale=False, assoc_memory="hopfield_slot", consolidation=False, xdg_gating=False)),
        ("S1_M2M3_plus_M5a_cons_only",    dict(block_size=32, credit="dfa_eprop",   multitimescale=True,  assoc_memory="none",          consolidation=True,  xdg_gating=False)),
        ("S1_M2M3_plus_XdG_only",         dict(block_size=32, credit="dfa_eprop",   multitimescale=True,  assoc_memory="none",          consolidation=False, xdg_gating=True)),
        ("S1_M2M3_plus_M5b_cons_and_XdG", dict(block_size=32, credit="dfa_eprop",   multitimescale=True,  assoc_memory="none",          consolidation=True,  xdg_gating=True)),
        # --- Part 1C: M6 Inter-block sparse communication topology at b=32 (M=4) ---
        ("S1_M6_isolated_r0",             dict(block_size=32, credit="dfa_eprop",   multitimescale=True,  topology="isolated",          consolidation=False, xdg_gating=False)),
        ("S1_M6_hilbert_ring_r1",         dict(block_size=32, credit="dfa_eprop",   multitimescale=True,  topology="hilbert_ring",      consolidation=False, xdg_gating=False)),
        ("S1_M6_random_sparse_r1",        dict(block_size=32, credit="dfa_eprop",   multitimescale=True,  topology="random_sparse",     consolidation=False, xdg_gating=False)),
        ("S1_M6_dense_all_r3",            dict(block_size=32, credit="dfa_eprop",   multitimescale=True,  topology="dense_all",         consolidation=False, xdg_gating=False)),
    ]
    out: Dict[str, Any] = {}
    for name, kw in configs:
        res = eval_model_on_all_6_tasks(
            lambda s, kw=kw, nm=name: ModularMicrocolumnSubstrate(PrimitiveConfig(name=nm, D=128, row_nnz=64, seed=s, **kw)),
            VAL_SEEDS,
        )
        out[name] = res
        _print_row(name, res)
    return out


def run_suite_2() -> Dict[str, Any]:
    print("\n================ SUITE 2: Iso-Budget Granularity Sweep G1-G4 (Val Seeds [201,202,203]) ================")
    out: Dict[str, Any] = {}
    gran_configs = [
        ("G1_Scalar_b1",           dict(block_size=1,  assoc_memory="none")),
        ("G2a_Vector_b4",          dict(block_size=4,  assoc_memory="none")),
        ("G2b_Vector_b8",          dict(block_size=8,  assoc_memory="none")),
        ("G2c_Vector_b16",         dict(block_size=16, assoc_memory="none")),
        ("G2d_TileMicrocol_b32",   dict(block_size=32, assoc_memory="none")),
        ("G3_MatrixRecurrent_b32", dict(block_size=32, assoc_memory="matrix_outer")),
        ("G4_HopfieldMicrocol_b32",dict(block_size=32, assoc_memory="hopfield_slot")),
    ]
    for name, kw in gran_configs:
        res = eval_model_on_all_6_tasks(
            lambda s, kw=kw, nm=name: ModularMicrocolumnSubstrate(
                PrimitiveConfig(
                    name=nm, D=128, row_nnz=64, topology="hilbert_ring",
                    credit="dfa_eprop", multitimescale=True,
                    consolidation=True, xdg_gating=True, seed=s, **kw,
                )
            ),
            VAL_SEEDS,
        )
        out[name] = res
        _print_row(name, res)

    # Iso-param GRU positive control (H=52 => 13,628 params ~ 12,816 params)
    for nm, ewc in [("PosCtrl_BPTT_GRU_H52", False), ("PosCtrl_BPTT_GRU_EWC_H52", True)]:
        res = eval_model_on_all_6_tasks(lambda s, ewc=ewc: IsoBudgetBPTTGRU(hidden=52, seed=s, use_ewc=ewc), VAL_SEEDS)
        out[nm] = res
        _print_row(nm, res)
    return out


def run_suite_3() -> Dict[str, Any]:
    print("\n================ SUITE 3: Minimal Primitive Search (UNTOUCHED Confirmation Seeds [301,302,303]) ================")
    out: Dict[str, Any] = {}

    # Non-neuromorphic baselines
    res_lin = eval_model_on_all_6_tasks(lambda _s: LinearRidgeBaseline(reg=1.0), CONF_SEEDS)
    res_lin["resources"] = {"p_total": 65 * 4, "interblock_comm_bytes_bf16_per_tick": 0}
    out["Baseline_LinearRidge"] = res_lin
    _print_row("Baseline_LinearRidge", res_lin)

    res_mlp = eval_model_on_all_6_tasks(lambda s: MLP2LayerBaseline(seed=s, hidden=64), CONF_SEEDS)
    res_mlp["resources"] = {"p_total": 64 * 64 + 64 + 64 * 4 + 4, "interblock_comm_bytes_bf16_per_tick": 0}
    out["Baseline_MLP2Layer_H64"] = res_mlp
    _print_row("Baseline_MLP2Layer_H64", res_mlp)

    res_hb = eval_hilbertbrane_mini_on_all_6(CONF_SEEDS)
    out["Baseline_Hilbertbrane_Mini"] = res_hb
    _print_row("Baseline_Hilbertbrane_Mini", res_hb)

    # Minimal hardware-native primitives: M=1 (single 32x32 tile!), M=2 (2 Hilbert tiles), M=4 (4 Hilbert tiles)
    for M, row_nnz in [(1, 32), (2, 64), (4, 64)]:
        D = M * 32
        topo = "isolated" if M == 1 else "hilbert_ring"
        for tag, amode in [("G3_MatrixOuter", "matrix_outer"), ("G4_HopfieldSlot", "hopfield_slot")]:
            name = f"TileMin_M{M}_D{D}_{tag}"
            res = eval_model_on_all_6_tasks(
                lambda s, D=D, rn=row_nnz, tp=topo, am=amode, nm=name: ModularMicrocolumnSubstrate(
                    PrimitiveConfig(
                        name=nm, D=D, block_size=32, row_nnz=rn, topology=tp,
                        credit="dfa_eprop", multitimescale=True, assoc_memory=am,
                        consolidation=True, xdg_gating=True, seed=s,
                    )
                ),
                CONF_SEEDS,
            )
            out[name] = res
            _print_row(name, res)

    # Matched-parameter conventional BPTT-GRU positive controls (H=16 ~ M1, H=32 ~ M2, H=52 ~ M4, H=128 large)
    for H, ewc in [(16, False), (32, False), (52, False), (52, True), (128, False), (128, True)]:
        nm = f"PosCtrl_BPTT_GRU{'_EWC' if ewc else ''}_H{H}"
        res = eval_model_on_all_6_tasks(lambda s, H=H, ewc=ewc: IsoBudgetBPTTGRU(hidden=H, seed=s, use_ewc=ewc), CONF_SEEDS)
        out[nm] = res
        _print_row(nm, res)

    return out


def main() -> int:
    # Single-thread PyTorch avoids 16-thread OpenMP barrier thrashing on small (32, 128) matrices!
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    res_dir = STUDY_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    s1 = run_suite_1()
    (res_dir / "suite1_mechanism_isolation.json").write_text(json.dumps({"val_seeds": VAL_SEEDS, "results": s1}, indent=2))

    s2 = run_suite_2()
    (res_dir / "suite2_granularity_sweep.json").write_text(json.dumps({"val_seeds": VAL_SEEDS, "results": s2}, indent=2))

    s3 = run_suite_3()
    (res_dir / "suite3_minimal_primitive_confirmation.json").write_text(
        json.dumps({"confirmation_seeds": CONF_SEEDS, "results": s3}, indent=2)
    )
    print(f"\n=== Completed Suites 1, 2, 3 in {time.perf_counter() - t0:.1f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
