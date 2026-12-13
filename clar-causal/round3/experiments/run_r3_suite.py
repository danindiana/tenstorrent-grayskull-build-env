"""CLAR-Causal Round 3 Unified Experiment Suite Runner (`--split dev|val|confirm`).

Enforces hard confirmation seed/graph isolation via `protocols/seed_guard_r3.py`.
Computes unbiased sample standard deviation (`ddof=1`), saves full structured JSON
results to `clar-causal/round3/results/r3_<split>_all.json`, and persists real
trained parameter tensors (W_unmix, w_q_salience, w_r_delayed, W_rev_causal,
interaction weights) to `clar-causal/round3/checkpoints/r3_<split>_checkpoints.npz`.
"""

from __future__ import annotations
import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from protocols.seed_guard_r3 import get_r3_seeds, get_r3_graph_ids
from environments.unified_env import build_unified_benchmark_bundle
from integrated.persistent_clar import PersistentCLAR, run_r302_compositional_study
from baselines.strong_competitors import run_r309_strong_competitors_and_ablations
from interactions.sparse_discovery import generate_r303_unknown_interaction_task, evaluate_r303_discovery
from memory.delayed_credit_diag import forensic_autopsy_seed_29003, summarize_reliability_across_seeds
from interfaces.semantic_contracts import DRIFT_TYPES, run_r306_interface_challenge
from integrated.persistent_trajectory import generate_r307_10regime_stream, run_r307_persistent_trajectory
from hermes.persistent_hermes_r3 import run_r310_persistent_hermes

# Cleanly load hyphenated directory module `hybrid-learning/two_timescale.py`
_spec_r305 = importlib.util.spec_from_file_location(
    "two_timescale", os.path.join(ROOT, "hybrid-learning", "two_timescale.py")
)
_mod_r305 = importlib.util.module_from_spec(_spec_r305)
_spec_r305.loader.exec_module(_mod_r305)
run_r305_hybrid_learning = _mod_r305.run_r305_hybrid_learning


def _agg(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1 if len(a) > 1 else 0)),
        "median": float(np.median(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "values": [float(v) for v in a],
    }


def run_suite(split: str) -> dict:
    t0 = time.perf_counter()
    seeds = get_r3_seeds(split)
    graph_ids = get_r3_graph_ids(split)
    # Pair each seed with its distinct procedural graph topology!
    n_runs = min(len(seeds), len(graph_ids))
    run_pairs = [(graph_ids[i], seeds[i]) for i in range(n_runs)]

    print(f"[CLAR-R3] Running split='{split}' across {n_runs} distinct (graph, seed) pairs: {run_pairs}")

    # ---- R3-02 (Compositional Sufficiency) & R3-09 (Strong Competitors + Ablations) ----
    r302_runs, r309_runs = {}, {}
    ckpt_arrays: dict[str, np.ndarray] = {}

    for gid, s in run_pairs:
        bundle = build_unified_benchmark_bundle(gid, s)
        r302_runs[f"{gid}_s{s}"] = run_r302_compositional_study(bundle)
        r309_runs[f"{gid}_s{s}"] = run_r309_strong_competitors_and_ablations(bundle)

        # Train one real PersistentCLAR instance and save actual weight tensors into checkpoint archive!
        L = bundle["learner"]
        model = PersistentCLAR(K_lat=L["K_lat"], seed=s)
        model.learn_discovery(L["discovery"])
        model.learn_delayed(L["delayed"], use_ledger=True, local_only=False)
        model.learn_interactions(L["interaction"])
        model.learn_spurious_robust(L["spurious"])
        model.learn_revision(L["revision"])
        ckpt_arrays[f"{gid}_s{s}__W_unmix"] = model.Theta_t["W_unmix"].astype(np.float64)
        ckpt_arrays[f"{gid}_s{s}__wq_del"] = model.Theta_t["wq_del"].astype(np.float64)
        ckpt_arrays[f"{gid}_s{s}__wr_del"] = model.Theta_t["wr_del"].astype(np.float64)
        ckpt_arrays[f"{gid}_s{s}__W_rev"] = model.Theta_t["W_rev"].astype(np.float64)
        ckpt_arrays[f"{gid}_s{s}__W_spurious_causal"] = model.Theta_t["W_spurious_causal"].astype(np.float64)

    # Aggregate R3-02
    r302_agg = {
        "integrated_discovery_mcc": _agg([r["integrated_hybrid"]["discovery_mcc"] for r in r302_runs.values()]),
        "integrated_delayed_mae": _agg([r["integrated_hybrid"]["delayed_mae"] for r in r302_runs.values()]),
        "integrated_interaction_mse": _agg([r["integrated_hybrid"]["interaction_mse"] for r in r302_runs.values()]),
        "integrated_spurious_mae": _agg([r["integrated_hybrid"]["spurious_causal_mae"] for r in r302_runs.values()]),
        "integrated_revision_id_acc": _agg([r["integrated_hybrid"]["revision_id_acc"] for r in r302_runs.values()]),
        "integrated_revision_cf_mae": _agg([r["integrated_hybrid"]["revision_cf_mae"] for r in r302_runs.values()]),
        "integrated_revision_unaff_drift": _agg([r["integrated_hybrid"]["revision_unaff_drift"] for r in r302_runs.values()]),
        "local_only_delayed_mae": _agg([r["integrated_local_only"]["delayed_mae"] for r in r302_runs.values()]),
        "monolithic_spurious_leak": _agg([r["monolithic_obs_control"]["spurious_leak"] for r in r302_runs.values()]),
        "monolithic_shared_interference_J": _agg([r["monolithic_obs_control"]["shared_weight_interference_J"] for r in r302_runs.values()]),
        "clar_max_abs_offdiag_J": _agg([r["max_abs_offdiag_J_clar"] for r in r302_runs.values()]),
        "clar_commutativity_kappa_disc_rev": _agg([r["commutativity_kappa_disc_rev"] for r in r302_runs.values()]),
        "clar_commutativity_kappa_disc_del": _agg([r["commutativity_kappa_disc_del"] for r in r302_runs.values()]),
        "reset_counts": [r["reset_count"] for r in r302_runs.values()],
    }

    # Aggregate R3-09
    r309_agg = {"competitors": {}, "ablations_retrained": {}, "ablations_inference_only": {}}
    comp_names = list(next(iter(r309_runs.values()))["competitors"].keys())
    for cn in comp_names:
        r309_agg["competitors"][cn] = {
            "delayed_mae": _agg([r["competitors"][cn]["delayed_mae"] for r in r309_runs.values()]),
            "total_persistent_bytes": next(iter(r309_runs.values()))["competitors"][cn].get("total_persistent_bytes"),
            "privileged_oracle": next(iter(r309_runs.values()))["competitors"][cn]["privileged_oracle"],
        }
        if "discovery_mcc" in next(iter(r309_runs.values()))["competitors"][cn]:
            r309_agg["competitors"][cn]["discovery_mcc"] = _agg([r["competitors"][cn]["discovery_mcc"] for r in r309_runs.values()])
            r309_agg["competitors"][cn]["interaction_mse"] = _agg([r["competitors"][cn]["interaction_mse"] for r in r309_runs.values()])
    for ak in next(iter(r309_runs.values()))["ablations_retrained"].keys():
        r309_agg["ablations_retrained"][ak] = _agg([r["ablations_retrained"][ak] for r in r309_runs.values()])
    for ak in next(iter(r309_runs.values()))["ablations_inference_only"].keys():
        r309_agg["ablations_inference_only"][ak] = _agg([r["ablations_inference_only"][ak] for r in r309_runs.values()])

    # ---- R3-03 (Unknown Higher-Order Interaction Discovery across K = 8, 16, 32, 64) ----
    r303_by_k = {}
    for K in (8, 16, 32, 64):
        per_s = [evaluate_r303_discovery(generate_r303_unknown_interaction_task(K=K, seed=s)) for _, s in run_pairs]
        methods_k = list(per_s[0].keys())
        r303_by_k[str(K)] = {
            m: {
                "f1": _agg([d[m]["f1"] for d in per_s]),
                "fdr": _agg([d[m]["fdr"] for d in per_s]),
                "cf_mse": _agg([d[m]["cf_mse"] for d in per_s]),
                "wall_ms": _agg([d[m]["wall_ms"] for d in per_s]),
                "privileged_oracle": per_s[0][m]["privileged_oracle"],
            }
            for m in methods_k
        }

    # ---- R3-04 (Delayed-Credit Forensic Autopsy + Multi-Seed Reliability) ----
    # On dev: 20-seed reliability [31001..31020] at d=64.
    # On confirm: untouched confirm seeds [39001..39005] at BOTH d=64 AND harder d=96!
    r304_out = {"autopsy_r2_29003_vs_29004": forensic_autopsy_seed_29003() if split == "dev" else "recorded_in_dev"}
    if split == "dev":
        dev20 = list(range(31001, 31021))
        r304_out["reliability_d64_20dev"] = summarize_reliability_across_seeds(dev20, n_distractors=64)["summary"]
    else:
        r304_out["reliability_d64"] = summarize_reliability_across_seeds(seeds, n_distractors=64)["summary"]
        if split == "confirm":
            r304_out["reliability_d96"] = summarize_reliability_across_seeds(seeds, n_distractors=96)["summary"]

    # ---- R3-05 (Hybrid Two-Timescale Local + Global Learning) ----
    r305_per = [run_r305_hybrid_learning(seed=s) for _, s in run_pairs]
    r305_methods = list(r305_per[0].keys())
    r305_agg = {
        m: {
            "pre_shift_mae": _agg([d[m]["pre_shift_mae"] for d in r305_per]),
            "immediate_post_shift_mae": _agg([d[m]["immediate_post_shift_mae"] for d in r305_per]),
            "final_post_shift_mae": _agg([d[m]["final_post_shift_mae"] for d in r305_per]),
            "local_grad_cosine_mean": _agg([d[m]["local_grad_cosine_mean"] for d in r305_per]),
            "compute_units": float(r305_per[0][m]["compute_units"]),
            "sample_weighted_flops": float(r305_per[0][m]["sample_weighted_flops"]),
            "compute_ratio_vs_bptt": float(r305_per[0][m]["compute_ratio_vs_bptt"]),
            "n_local_updates": int(r305_per[0][m]["n_local_updates"]),
            "n_global_updates": int(r305_per[0][m]["n_global_updates"]),
        }
        for m in r305_methods
    }

    # ---- R3-06 (Semantic Learning Interfaces across all 6 drift types x 10 strategies) ----
    r306_by_drift = {}
    for dt in DRIFT_TYPES:
        per_d = [run_r306_interface_challenge(drift_type=dt, seed=s) for _, s in run_pairs]
        strat_names = list(per_d[0]["strategies"].keys())
        r306_by_drift[dt] = {
            "raw_cka": _agg([d["raw_cka"] for d in per_d]),
            "raw_svcca": _agg([d["raw_svcca"] for d in per_d]),
            "strategies": {
                sn: {
                    "E_iface": _agg([d["strategies"][sn]["E_iface"] for d in per_d]),
                    "cal_samples": per_d[0]["strategies"][sn]["cal_samples"],
                    "abstained_pre_cal": per_d[0]["strategies"][sn].get("abstained_pre_cal", False),
                }
                for sn in strat_names
            },
        }

    # ---- R3-07 (Persistent 10-Regime Structural Learning, ZERO RESETS!) ----
    r307_per = [run_r307_persistent_trajectory(generate_r307_10regime_stream(seed=s)) for _, s in run_pairs]
    r307_models = list(r307_per[0].keys())
    r307_agg = {
        m: {
            "mean_active_regime_mae": _agg([d[m]["mean_active_regime_mae"] for d in r307_per]),
            "R6_recurrence_recovery_steps": _agg([float(d[m]["R6_recurrence_recovery_steps"]) for d in r307_per]),
            "R8_unidentifiable_drift": _agg([d[m]["R8_unidentifiable_drift"] for d in r307_per]),
            "R9_dormancy_drift": _agg([d[m]["R9_dormancy_drift"] for d in r307_per]),
            "n_structural_ops": _agg([float(d[m]["n_structural_ops"]) for d in r307_per]),
            "R1_mae": _agg([d[m]["R1_mae"] for d in r307_per]),
            "R6_mae": _agg([d[m]["R6_mae"] for d in r307_per]),
            "R10_mae": _agg([d[m]["R10_mae"] for d in r307_per]),
        }
        for m in r307_models
    }

    # ---- R3-08 (Live Grayskull Adaptive Scheduler reference link) ----
    hw_path = os.path.join(ROOT, "results", "r3_08_adaptive_grayskull.json")
    r308_summary = None
    if os.path.exists(hw_path):
        with open(hw_path) as f:
            hw_d = json.load(f)
        r308_summary = {
            "hardware_mode": hw_d["hardware_mode"],
            "mixed_stream_totals": hw_d["mixed_stream_totals"],
            "snapshot_guard": {k: v for k, v in hw_d["snapshot_guard_test"].items() if k != "log"},
            "w4_async_speedup_vs_e150": hw_d["per_workload"]["W4_HeavyBalanced_B256_D2048"]["speedup_async_vs_e150"],
            "w5_async_speedup_vs_e150": hw_d["per_workload"]["W5_HeavyLarge_B256_D3072"]["speedup_async_vs_e150"],
        }

    # ---- R3-10 (Persistent Realistic Hermes Advisory Evaluation) ----
    # On confirm: evaluates transfer to UNSEEN held-out Python bug families F09..F12!
    h_mode = "confirm" if split == "confirm" else "dev"
    r310_per = [run_r310_persistent_hermes(seed=s, split_mode=h_mode) for _, s in run_pairs]
    adv_names = list(r310_per[0]["advisors"].keys())
    kpi_names = list(r310_per[0]["advisors"][adv_names[0]].keys())
    r310_agg = {
        "split_mode": h_mode,
        "telemetry_prior": r310_per[0]["telemetry_prior"],
        "advisors": {
            an: {kpi: _agg([float(d["advisors"][an][kpi]) for d in r310_per]) for kpi in kpi_names}
            for an in adv_names
        },
    }

    # Save real trained weight checkpoints!
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"r3_{split}_checkpoints.npz")
    np.savez(ckpt_path, **ckpt_arrays)

    out = {
        "split": split,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_pairs": [{"graph_id": g, "seed": s} for g, s in run_pairs],
        "checkpoint_file": f"checkpoints/r3_{split}_checkpoints.npz",
        "checkpoint_tensor_count": len(ckpt_arrays),
        "wall_seconds": float(time.perf_counter() - t0),
        "R3_02_compositional": {"aggregate": r302_agg, "per_run": r302_runs},
        "R3_03_interaction_discovery": r303_by_k,
        "R3_04_delayed_reliability": r304_out,
        "R3_05_hybrid_learning": r305_agg,
        "R3_06_semantic_interfaces": r306_by_drift,
        "R3_07_persistent_trajectory": r307_agg,
        "R3_08_adaptive_grayskull": r308_summary,
        "R3_09_strong_competitors": {"aggregate": r309_agg, "per_run": r309_runs},
        "R3_10_persistent_hermes": r310_agg,
    }

    res_dir = os.path.join(ROOT, "results")
    os.makedirs(res_dir, exist_ok=True)
    res_path = os.path.join(res_dir, f"r3_{split}_all.json")
    with open(res_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[CLAR-R3] Completed split='{split}' in {out['wall_seconds']:.1f}s -> {res_path} (+ {len(ckpt_arrays)} weight tensors in {ckpt_path})")
    return out


def main():
    parser = argparse.ArgumentParser(description="Run CLAR-Causal Round 3 benchmark suite.")
    parser.add_argument("--split", choices=("dev", "val", "confirm"), required=True)
    args = parser.parse_args()
    run_suite(args.split)


if __name__ == "__main__":
    main()
