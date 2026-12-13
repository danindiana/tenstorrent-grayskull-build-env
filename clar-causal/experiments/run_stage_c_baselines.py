"""Stage C Baseline Evaluation Runner on dev seeds [1001, 1002, 1003]."""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environments.scms import (
    generate_cc01,
    generate_cc02,
    generate_cc03_confounded,
    generate_cc04,
    generate_cc06,
)
from baselines.credit_baselines import (
    cc01_baselines,
    cc02_baselines,
    cc03_baselines,
    cc04_baselines,
    cc06_baselines,
)


def run_stage_c(seeds: list[int] = [1001, 1002, 1003]) -> dict:
    summary = {"stage": "C_baselines_dev", "seeds": seeds, "results": {}}

    # CC-01
    cc01_agg = {}
    for s in seeds:
        env = generate_cc01(seed=s)
        gt = env["oracle_truth"]["true_credit_matrix"]
        res = cc01_baselines(env["learner_data"], seed=s)
        for name, d in res.items():
            cm = d["credit_matrix"]
            main_mae = float(0.5 * (abs(cm[0, 0] - gt[0, 0]) + abs(cm[1, 1] - gt[1, 1])))
            offdiag = float(0.5 * (abs(cm[0, 1]) + abs(cm[1, 0])))
            cc01_agg.setdefault(name, []).append({"main_mae": main_mae, "offdiag_leak": offdiag})
    summary["results"]["CC-01"] = {
        k: {
            "main_mae_mean": float(np.mean([x["main_mae"] for x in v])),
            "offdiag_leak_mean": float(np.mean([x["offdiag_leak"] for x in v])),
        }
        for k, v in cc01_agg.items()
    }

    # CC-02 (n_distractors=32, T_phys=20s)
    cc02_agg = {}
    for s in seeds:
        env = generate_cc02(n_episodes=300, n_distractors=32, total_phys_time_s=20.0, seed=s)
        gt_all = env["oracle_truth"]["true_step_credit"]
        n_tr = int(0.7 * len(gt_all))
        gt_te = gt_all[n_tr:]
        res = cc02_baselines(env["learner_data"], seed=s)
        for name, d in res.items():
            sc = d["step_credit_te"]
            t0_mae = float(np.mean(np.abs(sc[:, 0] - gt_te[:, 0])))
            dist_leak = float(np.mean(np.abs(sc[:, -1])))
            cc02_agg.setdefault(name, []).append({"t0_mae": t0_mae, "dist_leak": dist_leak})
    summary["results"]["CC-02_d32_20s"] = {
        k: {
            "t0_mae_mean": float(np.mean([x["t0_mae"] for x in v])),
            "dist_leak_mean": float(np.mean([x["dist_leak"] for x in v])),
        }
        for k, v in cc02_agg.items()
    }

    # CC-03
    cc03_agg = {}
    for s in seeds:
        env = generate_cc03_confounded(seed=s)
        gt_c = env["oracle_truth"]["true_causal_credit"]
        res = cc03_baselines(env["learner_data"], seed=s)
        for name, d in res.items():
            cc03_agg.setdefault(name, []).append({
                "credit_est": d["credit_est"],
                "mae": abs(d["credit_est"] - gt_c),
                "sign_ok": float(np.sign(d["credit_est"]) == np.sign(gt_c)),
            })
    summary["results"]["CC-03_Confounded"] = {
        k: {
            "credit_mean": float(np.mean([x["credit_est"] for x in v])),
            "mae_mean": float(np.mean([x["mae"] for x in v])),
            "sign_acc": float(np.mean([x["sign_ok"] for x in v])),
        }
        for k, v in cc03_agg.items()
    }

    # CC-04 (AND, OR, XOR, INHIBITION)
    cc04_agg = {}
    for mech in ["AND", "OR", "XOR", "INHIBITION"]:
        for s in seeds:
            env = generate_cc04(mechanism=mech, seed=s)
            gt_d = env["oracle_truth"]["decomp"]
            gt_c = np.array([gt_d.r00, gt_d.r10, gt_d.r01, gt_d.r11])
            res = cc04_baselines(env["learner_data"], seed=s)
            for name, d in res.items():
                iab_err = abs(d["iab_est"] - gt_d.interaction_iab)
                cf_mse = float(np.mean((d["r_corners"] - gt_c) ** 2))
                cc04_agg.setdefault(f"{mech}::{name}", []).append({"iab_err": iab_err, "cf_mse": cf_mse})
    summary["results"]["CC-04"] = {
        k: {
            "iab_mae": float(np.mean([x["iab_err"] for x in v])),
            "cf_mse": float(np.mean([x["cf_mse"] for x in v])),
        }
        for k, v in cc04_agg.items()
    }

    # CC-06
    cc06_agg = {}
    for s in seeds:
        env = generate_cc06(seed=s)
        res = cc06_baselines(env["learner_data"], seed=s)
        for name, d in res.items():
            cc06_agg.setdefault(name, []).append({
                "ca_err": abs(d["credit_a"] - 2.0),
                "cs_abs": abs(d["credit_s"]),
                "ood_mse": d["ood_mse"],
            })
    summary["results"]["CC-06_Spurious"] = {
        k: {
            "credit_a_mae": float(np.mean([x["ca_err"] for x in v])),
            "spurious_credit_abs": float(np.mean([x["cs_abs"] for x in v])),
            "ood_mse": float(np.mean([x["ood_mse"] for x in v])),
        }
        for k, v in cc06_agg.items()
    }

    out_tag = "confirm" if seeds == [9001, 9002, 9003, 9004, 9005] else "dev"
    out_path = ROOT / "results" / f"stage_c_baselines_{out_tag}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    seeds = [9001, 9002, 9003, 9004, 9005] if "--confirm" in sys.argv else [1001, 1002, 1003]
    res = run_stage_c(seeds=seeds)
    print(json.dumps(res["results"], indent=2))
