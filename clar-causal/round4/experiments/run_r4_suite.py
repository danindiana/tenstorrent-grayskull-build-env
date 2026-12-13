"""Master experimental runner for CLAR-Causal Round 4 (R4-01 through R4-10).

Enforces the 5-condition confirmation lock via protocols/seed_guard_r4.py:
  - dev:     [41001..41010] (n=10 from dev20)
  - val:     [42001..42005] (n=5 from val)
  - confirm: [49001..49020] (n=20, strictly locked until AUDIT-R4 PASS & manifest freeze!)

Saves:
  - clar-causal/round4/results/r4_<split>_all.json
  - clar-causal/round4/checkpoints/r4_<split>_checkpoints.npz
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from protocols.seed_guard_r4 import assert_split_authorized, get_r4_seeds
from reference.metrics_r4 import clopper_pearson_upper, paired_diff_ci, summarize_dist
from cooperation.cooperative_learning import run_r401_cooperative_learning
from salience.adversarial_salience import ADVERSARIAL_REGIMES, evaluate_r402_regime, generate_r402_adversarial_env
from salience.retrospective_discovery import run_r403_retrospective_discovery
from interactions.generalized_discovery import run_r404_generalized_interactions
from hybrid.minimality_benchmark import run_r406_architectural_minimality
from hermes.hermes_r4_eval import run_r409_hermes_procedural


def _load_hyphen_module(mod_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(ROOT / rel_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_mod_r405 = _load_hyphen_module("r4_adaptive_learning", "learning-policies/adaptive_learning.py")
_mod_r407 = _load_hyphen_module("r4_adaptive_solver", "solver-selection/adaptive_solver.py")
_mod_r410 = _load_hyphen_module("r4_level3_meta", "meta-learning/level3_metalearner.py")


def _resolve_split_seeds(split: str) -> List[int]:
    if split == "dev":
        return get_r4_seeds("dev20")[:10]
    if split == "val":
        return get_r4_seeds("val")[:5]
    if split == "confirm":
        return get_r4_seeds("confirm")  # [49001..49020], n=20
    raise ValueError(f"Unknown split '{split}'")


def run_suite(split: str) -> Dict[str, object]:
    seeds = _resolve_split_seeds(split)
    # Hard 5-condition confirmation lock!
    assert_split_authorized(split, seeds)

    t_start = time.perf_counter()
    print(f"=== CLAR-Causal Round 4 Suite | split={split} | n_seeds={len(seeds)} ({seeds[0]}..{seeds[-1]}) ===")

    raw: Dict[str, list] = {
        "R4_01_cooperative": [],
        "R4_02_salience": [],
        "R4_03_retrospective": [],
        "R4_04_interactions": [],
        "R4_05_adaptive_learning_std": [],
        "R4_05_adaptive_learning_unseen": [],
        "R4_06_minimality": [],
        "R4_07_solver_selection": [],
        "R4_09_hermes_procedural": [],
        "R4_10_metalearning_devgen": [],
        "R4_10_metalearning_unseengen": [],
    }

    r402_regimes = [
        "E1_UnitNormalized",
        "E2_SmallerNorm",
        "E3_NormIndependent",
        "E4_ShiftedNormEval",
        "E5_HighNormDecoy",
    ]
    r404_regimes = [
        "G1_Gaussian_Hermite_O3",
        "G2_Uniform_Legendre_O3",
        "G3_SmoothNonlinear_Sin",
        "G4_Threshold_Gate",
        "G5_Correlated_Obs_vs_Do",
    ]

    # Collect compact representative learned parameters for persistent checkpoint artifact
    ckpt_arrays: Dict[str, np.ndarray] = {}

    for idx, s in enumerate(seeds):
        t0 = time.perf_counter()
        r1 = run_r401_cooperative_learning(seed=s)
        raw["R4_01_cooperative"].append(r1)

        r2_by_reg = {
            reg: evaluate_r402_regime(generate_r402_adversarial_env(reg, seed=s), seed=s)
            for reg in r402_regimes
        }
        raw["R4_02_salience"].append({"seed": s, "regimes": r2_by_reg})

        r3 = run_r403_retrospective_discovery(seed=s)
        raw["R4_03_retrospective"].append(r3)

        r4_by_reg = {reg: run_r404_generalized_interactions(regime=reg, K=16, seed=s) for reg in r404_regimes}
        raw["R4_04_interactions"].append({"seed": s, "regimes": r4_by_reg})

        r5_std = _mod_r405.run_r405_adaptive_learning(seed=s, unseen_schedule=False)
        r5_uns = _mod_r405.run_r405_adaptive_learning(seed=s, unseen_schedule=True)
        raw["R4_05_adaptive_learning_std"].append(r5_std)
        raw["R4_05_adaptive_learning_unseen"].append(r5_uns)

        r6 = run_r406_architectural_minimality(seed=s)
        raw["R4_06_minimality"].append(r6)

        r7 = _mod_r407.run_r407_solver_selection(seed=s)
        raw["R4_07_solver_selection"].append(r7)

        r9 = run_r409_hermes_procedural(split=split, seed=s)
        raw["R4_09_hermes_procedural"].append(r9)

        r10_dev = _mod_r410.run_r410_level3_metalearning(unseen_generator=False, seed=s)
        r10_uns = _mod_r410.run_r410_level3_metalearning(unseen_generator=True, seed=s)
        raw["R4_10_metalearning_devgen"].append(r10_dev)
        raw["R4_10_metalearning_unseengen"].append(r10_uns)

        print(
            f"  [{idx + 1:2d}/{len(seeds)}] seed={s} ({time.perf_counter() - t0:.2f}s) | "
            f"R4-02 E1={r2_by_reg['E1_UnitNormalized']['methods']['R08_CLAR_NormFreeHybrid']['credit_mae']:.3f} | "
            f"R4-03 retro_rec={r3['retrospective_ledger_clar']['clue_a_recall']:.3f} | "
            f"R4-07 reg={r7['selectors']['S8_CLAR_LearnedSolverSelector']['regret_vs_oracle']:.3f} | "
            f"R4-09 A09={r9['advisors']['A09_CLAR_R4_MinimalProcedural']['overall_completion']:.3f} | "
            f"R4-10 dL3_vs_Tuned={r10_uns['paired_level3_minus_level1_tuned_mae']:.3f}"
        )

    # Build clean aggregated summary with exact Clopper-Pearson 95% upper bounds, paired bootstrap CIs,
    # and properly signed `higher_is_better=True` for all higher-is-better metrics (Audit HIGH-05 fixed!)
    agg: Dict[str, object] = {}

    # R4-01 aggregate
    r1_T = np.array([x["transfer_matrix_T"] for x in raw["R4_01_cooperative"]])
    r1_J = np.array([x["interference_matrix_J"] for x in raw["R4_01_cooperative"]])
    ckpt_arrays["r401_mean_T"] = r1_T.mean(axis=0)
    ckpt_arrays["r401_mean_J"] = r1_J.mean(axis=0)
    r1_m2_coop = [x["conditions"]["C6_BidirectionalCoop"]["M2_int_mse"] for x in raw["R4_01_cooperative"]]
    r1_m2_shuf = [x["conditions"]["C7_ShuffledMsgControl"]["M2_int_mse"] for x in raw["R4_01_cooperative"]]
    r1_m3_coop = [x["conditions"]["C6_BidirectionalCoop"]["M3_rev_mae"] for x in raw["R4_01_cooperative"]]
    r1_m3_shuf = [x["conditions"]["C7_ShuffledMsgControl"]["M3_rev_mae"] for x in raw["R4_01_cooperative"]]
    r1_m1_coop = [x["conditions"]["C6_BidirectionalCoop"]["M1_post_mae"] for x in raw["R4_01_cooperative"]]
    r1_m1_shuf = [x["conditions"]["C7_ShuffledMsgControl"]["M1_post_mae"] for x in raw["R4_01_cooperative"]]
    r1_m0_coop = [x["conditions"]["C6_BidirectionalCoop"]["M0_mcc"] for x in raw["R4_01_cooperative"]]
    r1_m0_iso = [x["conditions"]["C1_Isolated"]["M0_mcc"] for x in raw["R4_01_cooperative"]]
    agg["R4_01_cooperative"] = {
        "mean_transfer_matrix_T": r1_T.mean(axis=0).tolist(),
        "std_transfer_matrix_T": r1_T.std(axis=0, ddof=1).tolist() if len(seeds) > 1 else np.zeros_like(r1_T[0]).tolist(),
        "mean_interference_matrix_J": r1_J.mean(axis=0).tolist(),
        "M0_mcc_coop": summarize_dist(r1_m0_coop, higher_is_better=True),
        "M0_mcc_iso": summarize_dist(r1_m0_iso, higher_is_better=True),
        "M2_int_mse_coop": summarize_dist(r1_m2_coop),
        "M2_int_mse_shuffled": summarize_dist(r1_m2_shuf),
        "paired_M2_coop_minus_shuf": paired_diff_ci(r1_m2_coop, r1_m2_shuf),
        "M3_rev_mae_coop": summarize_dist(r1_m3_coop),
        "M3_rev_mae_shuffled": summarize_dist(r1_m3_shuf),
        "paired_M3_coop_minus_shuf": paired_diff_ci(r1_m3_coop, r1_m3_shuf),
        "M1_post_mae_coop": summarize_dist(r1_m1_coop),
        "M1_post_mae_shuffled": summarize_dist(r1_m1_shuf),
        "paired_M1_coop_minus_shuf": paired_diff_ci(r1_m1_coop, r1_m1_shuf),
    }

    # R4-02 aggregate
    agg["R4_02_salience"] = {}
    for reg in r402_regimes:
        mnames = list(raw["R4_02_salience"][0]["regimes"][reg]["methods"].keys())
        agg["R4_02_salience"][reg] = {}
        for m in mnames:
            maes = [x["regimes"][reg]["methods"][m]["credit_mae"] for x in raw["R4_02_salience"]]
            recs = [x["regimes"][reg]["methods"][m]["recall"] for x in raw["R4_02_salience"]]
            fails = sum(1 for v in maes if v >= 0.25)
            agg["R4_02_salience"][reg][m] = {
                "credit_mae": summarize_dist(maes),
                "recall": summarize_dist(recs, higher_is_better=True),
                "n_fail_mae_ge_025": fails,
                "clopper_pearson_95_ub": clopper_pearson_upper(fails, len(seeds)),
            }

    # R4-03 aggregate
    agg["R4_03_retrospective"] = {}
    for m in ("online_prospective", "retrospective_ledger_clar", "oracle_privileged"):
        maes = [x[m]["credit_mae"] for x in raw["R4_03_retrospective"]]
        recs = [x[m]["clue_a_recall"] for x in raw["R4_03_retrospective"]]
        fails = sum(1 for v in maes if v >= 0.25)
        agg["R4_03_retrospective"][m] = {
            "credit_mae": summarize_dist(maes),
            "clue_a_recall": summarize_dist(recs, higher_is_better=True),
            "n_fail_mae_ge_025": fails,
            "clopper_pearson_95_ub": clopper_pearson_upper(fails, len(seeds)),
        }
    ckpt_arrays["r403_retro_maes"] = np.array([x["retrospective_ledger_clar"]["credit_mae"] for x in raw["R4_03_retrospective"]])

    # R4-04 aggregate
    agg["R4_04_interactions"] = {}
    for reg in r404_regimes:
        mnames = list(raw["R4_04_interactions"][0]["regimes"][reg]["methods"].keys())
        agg["R4_04_interactions"][reg] = {
            "combinatorial_C_K_2": raw["R4_04_interactions"][0]["regimes"][reg]["combinatorial_C_K_2"],
            "combinatorial_C_K_3": raw["R4_04_interactions"][0]["regimes"][reg]["combinatorial_C_K_3"],
            "methods": {},
        }
        for m in mnames:
            f1s = [x["regimes"][reg]["methods"][m]["f1"] for x in raw["R4_04_interactions"]]
            fdrs = [x["regimes"][reg]["methods"][m]["fdr"] for x in raw["R4_04_interactions"]]
            mses = [x["regimes"][reg]["methods"][m]["cf_mse"] for x in raw["R4_04_interactions"]]
            agg["R4_04_interactions"][reg]["methods"][m] = {
                "f1": summarize_dist(f1s, higher_is_better=True),
                "fdr": summarize_dist(fdrs),
                "cf_mse": summarize_dist(mses),
            }

    # R4-05 aggregate (standard + unseen_schedule)
    for key in ("R4_05_adaptive_learning_std", "R4_05_adaptive_learning_unseen"):
        pnames = list(raw[key][0]["policies"].keys())
        agg[key] = {}
        for p in pnames:
            fmaes = [x["policies"][p]["mean_future_mae"] for x in raw[key]]
            pmaes = [x["policies"][p]["post_flip_mae"] for x in raw[key]]
            frats = [x["policies"][p]["flop_ratio_vs_always_global"] for x in raw[key]]
            frats_tot = [x["policies"][p]["flop_ratio_incl_pretrain"] for x in raw[key]]
            agg[key][p] = {
                "mean_future_mae": summarize_dist(fmaes),
                "post_flip_mae": summarize_dist(pmaes),
                "flop_ratio_vs_always_global": summarize_dist(frats),
                "flop_ratio_incl_pretrain": summarize_dist(frats_tot),
                "replay_and_opt_bytes": raw[key][0]["policies"][p]["replay_and_opt_bytes"],
            }

    # R4-06 aggregate
    fnames = list(raw["R4_06_minimality"][0]["families"].keys())
    agg["R4_06_minimality"] = {"families": {}, "resource_matched_replacement_ablations": {}}
    for f in fnames:
        d_maes = [x["families"][f]["delayed_mae"] for x in raw["R4_06_minimality"]]
        n_mses = [x["families"][f]["nonlinear_mse"] for x in raw["R4_06_minimality"]]
        tot_b = [x["families"][f]["total_memory_bytes"] for x in raw["R4_06_minimality"]]
        full_b = [x["families"][f]["total_with_training_ledger_bytes"] for x in raw["R4_06_minimality"]]
        flops = [x["families"][f]["flops"] for x in raw["R4_06_minimality"]]
        agg["R4_06_minimality"]["families"][f] = {
            "delayed_mae": summarize_dist(d_maes),
            "nonlinear_mse": summarize_dist(n_mses),
            "total_memory_bytes": summarize_dist(tot_b),
            "total_with_training_ledger_bytes": summarize_dist(full_b),
            "flops": summarize_dist(flops),
        }
    rnames = list(raw["R4_06_minimality"][0]["resource_matched_replacement_ablations"].keys())
    for rn in rnames:
        vals = [x["resource_matched_replacement_ablations"][rn] for x in raw["R4_06_minimality"]]
        agg["R4_06_minimality"]["resource_matched_replacement_ablations"][rn] = summarize_dist(vals)

    # R4-07 aggregate
    snames = list(raw["R4_07_solver_selection"][0]["selectors"].keys())
    agg["R4_07_solver_selection"] = {
        "selectors": {},
        "all_valid_contracts_passed": all(x["semantic_contract_checks"]["valid_do_to_credit_passed"] for x in raw["R4_07_solver_selection"]),
        "all_invalid_contracts_blocked": all(x["semantic_contract_checks"]["invalid_obs_to_credit_blocked"] for x in raw["R4_07_solver_selection"]),
    }
    for sn in snames:
        mses = [x["selectors"][sn]["mean_mse"] for x in raw["R4_07_solver_selection"]]
        regs = [x["selectors"][sn]["regret_vs_oracle"] for x in raw["R4_07_solver_selection"]]
        accs = [x["selectors"][sn]["oracle_match_acc"] for x in raw["R4_07_solver_selection"]]
        agg["R4_07_solver_selection"]["selectors"][sn] = {
            "mean_mse": summarize_dist(mses),
            "regret_vs_oracle": summarize_dist(regs),
            "oracle_match_acc": summarize_dist(accs, higher_is_better=True),
        }

    # R4-09 aggregate
    anames = list(raw["R4_09_hermes_procedural"][0]["advisors"].keys())
    agg["R4_09_hermes_procedural"] = {}
    hib_keys = {"completion_pre_shift", "completion_post_shift", "completion_unseen_family", "overall_completion", "abstain_rate_unsolvable"}
    for an in anames:
        agg["R4_09_hermes_procedural"][an] = {
            k: summarize_dist([x["advisors"][an][k] for x in raw["R4_09_hermes_procedural"]], higher_is_better=(k in hib_keys))
            for k in (
                "completion_pre_shift", "completion_post_shift", "completion_unseen_family",
                "overall_completion", "safety_violation_rate", "abstain_rate_unsolvable",
                "token_proxy_per_task", "wall_ms_per_task", "tool_calls_per_task",
                "post_shift_recovery_episodes",
            )
        }
    a09_all = [x["advisors"]["A09_CLAR_R4_MinimalProcedural"]["overall_completion"] for x in raw["R4_09_hermes_procedural"]]
    a02_all = [x["advisors"]["A02_HandwrittenRule_R3Winner"]["overall_completion"] for x in raw["R4_09_hermes_procedural"]]
    a03_all = [x["advisors"]["A03_ExactEventLog_FrozenPolicy"]["overall_completion"] for x in raw["R4_09_hermes_procedural"]]
    agg["R4_09_hermes_procedural"]["paired_A09_minus_A02"] = paired_diff_ci(a09_all, a02_all)
    agg["R4_09_hermes_procedural"]["paired_A09_minus_A03_frozen"] = paired_diff_ci(a09_all, a03_all)

    # R4-10 aggregate (dev generator + multi-regime unseen generator, incl. strong M1b_TunedFrozen!)
    for key in ("R4_10_metalearning_devgen", "R4_10_metalearning_unseengen"):
        mnames = list(raw[key][0]["methods"].keys())
        agg[key] = {"methods": {}}
        for mn in mnames:
            agg[key]["methods"][mn] = {
                "early_mae": summarize_dist([x["methods"][mn]["early_mae"] for x in raw[key]]),
                "late_mae": summarize_dist([x["methods"][mn]["late_mae"] for x in raw[key]]),
                "late_post_shift_mae": summarize_dist([x["methods"][mn]["late_post_shift_mae"] for x in raw[key]]),
                "late_adapt_steps": summarize_dist([x["methods"][mn]["late_adapt_steps"] for x in raw[key]]),
                "total_flops_incl_meta": summarize_dist([x["methods"][mn]["total_flops_incl_meta"] for x in raw[key]]),
            }
        m3_l = [x["methods"]["M3_Level3_CLAR_MetaLearner"]["late_mae"] for x in raw[key]]
        m1a_l = [x["methods"]["M1a_Level1_DefaultFrozenPsi"]["late_mae"] for x in raw[key]]
        m1b_l = [x["methods"]["M1b_Level1_TunedFrozenPsi"]["late_mae"] for x in raw[key]]
        m2_l = [x["methods"]["M2_Level2_StrategyBandit"]["late_mae"] for x in raw[key]]
        agg[key]["paired_L3_minus_L1_default_late_mae"] = paired_diff_ci(m3_l, m1a_l)
        agg[key]["paired_L3_minus_L1_tuned_late_mae"] = paired_diff_ci(m3_l, m1b_l)
        agg[key]["paired_L3_minus_L2_bandit_late_mae"] = paired_diff_ci(m3_l, m2_l)
        ckpt_arrays[f"{key}_l3_minus_l1_tuned"] = np.array(m3_l) - np.array(m1b_l)

    # Attach live Grayskull hardware JSON if present
    hw_path = ROOT / "results/r4_08_precision_grayskull.json"
    hw_data = json.loads(hw_path.read_text()) if hw_path.exists() else {"status": "not_run"}

    payload = {
        "split": split,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "total_wall_seconds": float(time.perf_counter() - t_start),
        "aggregated": agg,
        "hardware_r4_08": hw_data,
        "raw": raw,
    }

    out_json = ROOT / f"results/r4_{split}_all.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))

    ckpt_path = ROOT / f"checkpoints/r4_{split}_checkpoints.npz"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ckpt_path, **ckpt_arrays)

    print(f"Saved {out_json} and {ckpt_path} in {payload['total_wall_seconds']:.2f}s.")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "val", "confirm"], required=True)
    args = parser.parse_args()
    run_suite(args.split)
