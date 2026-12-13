"""CLAR-Causal Round 2 Unified Experiment Runner (Audit-Remediated Edition).

Remediations applied per independent adversarial audit:
  - MED-06: Unbiased sample standard deviation (`ddof=1` for n > 1).
  - MED-01: Saves ACTUAL trained model weights (`W_unmix`, `M02` SO(D) skew & V, `M08` enc & V,
            `R2-05` salience indexer `wq/wr` & causal slot gate `w_slot`, `R2-07` BPTT & local `W0`)
            into `checkpoints/r2_<split>_checkpoints.npz`!
  - CRIT-06 / HIGH-12 / MED-07: Runs `R2-02` at `K=6` with `IDS` + 14 obs_model x regime cells
            including `sparse_nonlinear__unknown_int_targets`.
  - CRIT-08 / MED-03: Runs `R2-08` `obs_equiv` test + `well_specified_control` + misspecified XOR + ECE.
  - CRIT-09: Runs ALL 4 independent scaling axes (`population`, `retention`, `plasticity`, `comm_bw`)
             and all 10 temporal fidelity modes.
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

R2_ROOT = Path(__file__).resolve().parents[1]
if str(R2_ROOT) not in sys.path:
    sys.path.insert(0, str(R2_ROOT))

from protocols.seed_guard import get_r2_seeds
from discovery.hidden_mechs import generate_r202_dataset, CLARMechanismDiscoverer
from geometry.matched_geometry import generate_r203_env, train_and_eval_r203
from clar.unannounced_revision import generate_r204_stream, run_r204_methods
from eligibility.ledger_hybrid import run_r205_delayed_comparison
from counterfactual.higher_order import generate_r206_env, evaluate_r206_models
from clar.deep_local import run_r207_deep_local_chain
from counterfactual.uncertainty_curiosity import (
    run_r208_obs_equiv_test,
    run_r208_misspecification_test,
    run_r208_cost_safety_curiosity,
)
from eligibility.temporal_fidelity import (
    run_numerical_temporal_fidelity,
    run_r209_independent_scaling,
)
from hermes.realistic_hermes import evaluate_hermes_tier


def _mean_std(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    ddof = 1 if len(a) > 1 else 0
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=ddof)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "values": [float(x) for x in a],
    }


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serializable: {type(o)}")


def run_suite(split: str) -> dict:
    seeds = get_r2_seeds(split)
    t_start = time.perf_counter()
    print(f"=== CLAR-Causal Round 2 Suite (Audit-Remediated) | split={split} | seeds={seeds} ===")

    all_out: dict = {
        "split": split,
        "seeds": seeds,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiments": {},
    }
    ckpt_arrays: dict[str, np.ndarray] = {"r2_split_seeds": np.asarray(seeds, dtype=np.int64)}

    # ------------------------------------------------------------------
    # R2-02: Hidden Causal Mechanism Discovery (K=6, 14 cells including sparse_nl unknown!)
    # ------------------------------------------------------------------
    print("[1/9] Running CLAR-R2-02 (Hidden Causal Mechanisms, K=6)...")
    r202_configs = [
        ("permuted", "known_int_targets"),
        ("permuted", "unknown_int_targets"),
        ("orthogonal", "obs_only"),
        ("orthogonal", "obs_rand_actions"),
        ("orthogonal", "known_int_targets"),
        ("orthogonal", "unknown_int_targets"),
        ("orthogonal", "multi_env_shifts"),
        ("orthogonal", "paired_trajectories"),
        ("ill_conditioned", "unknown_int_targets"),
        ("sparse_nonlinear", "unknown_int_targets"),
        ("sparse_nonlinear", "paired_trajectories"),
        ("context_dependent", "unknown_int_targets"),
        ("partial_obs", "unknown_int_targets"),
        ("non_invertible", "unknown_int_targets"),
    ]
    r202_per_seed = {}
    for s in seeds:
        s_res = {}
        for obs_m, reg in r202_configs:
            key = f"{obs_m}__{reg}"
            ds = generate_r202_dataset(obs_model=obs_m, info_regime=reg, K=6, seed=s)
            want_w = (s == seeds[0] and key == "orthogonal__unknown_int_targets")
            ev_res = CLARMechanismDiscoverer().discover_and_evaluate(ds, return_weights=want_w)
            if want_w:
                ckpt_arrays["r202_orth_W_unmix_ctx0"] = np.asarray(ev_res.pop("W_unmix_ctx0"), dtype=np.float32)
            s_res[key] = ev_res
        r202_per_seed[str(s)] = s_res

    r202_agg = {}
    for obs_m, reg in r202_configs:
        key = f"{obs_m}__{reg}"
        r202_agg[key] = {
            "theoretically_identifiable": r202_per_seed[str(seeds[0])][key]["identifiable_ground_truth"],
            "mcc": _mean_std([r202_per_seed[str(s)][key]["mcc"] for s in seeds]),
            "ids": _mean_std([r202_per_seed[str(s)][key]["ids"] for s in seeds]),
            "est_identifiable_rate": float(np.mean([float(r202_per_seed[str(s)][key]["identifiable_estimated"]) for s in seeds])),
            "uncertainty_flagged_rate": float(np.mean([float(r202_per_seed[str(s)][key]["uncertainty_flagged"]) for s in seeds])),
            "epistemic_uncertainty": _mean_std([r202_per_seed[str(s)][key]["uncertainty"] for s in seeds]),
        }
    all_out["experiments"]["R2_02_hidden_mechanisms"] = {"per_seed": r202_per_seed, "summary": r202_agg}

    # ------------------------------------------------------------------
    # R2-03: Matched-Supervision Causal Geometry (10 fair architectures)
    # ------------------------------------------------------------------
    print("[2/9] Running CLAR-R2-03 (Matched-Supervision Causal Geometry)...")
    r203_modes = [
        "M01_FixedRandomGeom", "M02_StaticLinearGeom", "M03_NonlinearGeom",
        "M04_ContextMetric", "M05_LowRankDynMetric", "M06_SparseFactorized",
        "M07_UnconstrainedMLP", "M08_IIT_UnconstrainedMLP", "M09_GRU_Readout",
        "M10_OracleAbstraction",
    ]
    r203_per_seed = {}
    for s in seeds:
        env3 = generate_r203_env(seed=s)
        r203_per_seed[str(s)] = {}
        for m in r203_modes:
            want_sd = (s == seeds[0] and m in ("M02_StaticLinearGeom", "M05_LowRankDynMetric", "M08_IIT_UnconstrainedMLP"))
            res_m = train_and_eval_r203(env3, m, seed=s, return_state_dict=want_sd)
            if want_sd:
                sd = res_m.pop("state_dict_np")
                for pk, pv in sd.items():
                    ckpt_arrays[f"r203_{m}_{pk}"] = pv.astype(np.float32)
            r203_per_seed[str(s)][m] = res_m
    r203_agg = {}
    for m in r203_modes:
        r203_agg[m] = {
            "params": r203_per_seed[str(seeds[0])][m]["params"],
            "privileged_oracle": r203_per_seed[str(seeds[0])][m]["privileged_oracle"],
            "matched_cf_supervision": r203_per_seed[str(seeds[0])][m]["matched_cf_supervision"],
            "obs_mse": _mean_std([r203_per_seed[str(s)][m]["obs_mse"] for s in seeds]),
            "E_abs": _mean_std([r203_per_seed[str(s)][m]["E_abs"] for s in seeds]),
            "E_out": _mean_std([r203_per_seed[str(s)][m]["E_out"] for s in seeds]),
            "E_off": _mean_std([r203_per_seed[str(s)][m]["E_off"] for s in seeds]),
            "E_comp_novel": _mean_std([r203_per_seed[str(s)][m]["E_comp_novel"] for s in seeds]),
        }
    all_out["experiments"]["R2_03_matched_geometry"] = {"per_seed": r203_per_seed, "summary": r203_agg}

    # ------------------------------------------------------------------
    # R2-04: Unannounced Mechanism Replacement (4 scenarios x 7 methods, randomized t_star)
    # ------------------------------------------------------------------
    print("[3/9] Running CLAR-R2-04 (Unannounced Mechanism Replacement)...")
    r204_scenarios = ["single_shift", "simultaneous_2mech", "obs_map_shift", "unidentifiable_shift"]
    r204_per_seed = {}
    for s in seeds:
        r204_per_seed[str(s)] = {
            scen: run_r204_methods(generate_r204_stream(scenario=scen, seed=s))
            for scen in r204_scenarios
        }
    r204_agg = {}
    methods4 = list(r204_per_seed[str(seeds[0])]["single_shift"].keys())
    for scen in r204_scenarios:
        r204_agg[scen] = {}
        for m in methods4:
            delays = [
                r204_per_seed[str(s)][scen][m]["detection_delay"]
                for s in seeds if r204_per_seed[str(s)][scen][m]["detection_delay"] is not None
            ]
            r204_agg[scen][m] = {
                "mech_id_acc": _mean_std([r204_per_seed[str(s)][scen][m]["mech_id_acc"] for s in seeds]),
                "false_positive": _mean_std([float(r204_per_seed[str(s)][scen][m]["false_positive_pre_shift"]) for s in seeds]),
                "unaffected_drift": _mean_std([r204_per_seed[str(s)][scen][m]["unaffected_param_drift"] for s in seeds]),
                "unaffected_mae": _mean_std([r204_per_seed[str(s)][scen][m]["unaffected_mae"] for s in seeds]),
                "changed_mae": _mean_std([r204_per_seed[str(s)][scen][m]["changed_mae"] for s in seeds]),
                "post_cf_mae": _mean_std([r204_per_seed[str(s)][scen][m]["total_cf_mae"] for s in seeds]),
                "detection_delay": _mean_std(delays) if delays else None,
            }
    all_out["experiments"]["R2_04_unannounced_revision"] = {"per_seed": r204_per_seed, "summary": r204_agg}

    # ------------------------------------------------------------------
    # R2-05: Long-Horizon Event-Ledger Hybrid (d=16, 48, 64; strictly causal!)
    # ------------------------------------------------------------------
    print("[4/9] Running CLAR-R2-05 (Long-Horizon Event-Ledger Hybrid)...")
    r205_per_seed = {}
    r205_delays = [16, 48, 64]
    for s in seeds:
        r205_per_seed[str(s)] = {}
        for d in r205_delays:
            want_w = (s == seeds[0] and d == 64)
            res_d = run_r205_delayed_comparison(n_distractors=d, total_phys_time_s=50.0, seed=s, return_weights=want_w)
            if want_w:
                wdict = res_d.pop("_weights")
                for wk, wv in wdict.items():
                    ckpt_arrays[f"r205_d64_{wk}"] = np.asarray(wv, dtype=np.float32)
            r205_per_seed[str(s)][f"d{d}"] = res_d
    comp5 = [k for k in r205_per_seed[str(seeds[0])]["d64"].keys() if k != "Diagnostic_Autopsy"]
    r205_agg = {}
    for d in r205_delays:
        dk = f"d{d}"
        r205_agg[dk] = {}
        for c in comp5:
            r205_agg[dk][c] = {
                "step0_mae": _mean_std([r205_per_seed[str(s)][dk][c]["step0_mae"] for s in seeds]),
                "dist_leak": _mean_std([r205_per_seed[str(s)][dk][c]["dist_leak"] for s in seeds]),
                "neural_state_bytes": r205_per_seed[str(seeds[0])][dk][c]["neural_state_bytes"],
                "external_ledger_bytes": r205_per_seed[str(seeds[0])][dk][c]["external_ledger_bytes"],
                "total_persistent_bytes": r205_per_seed[str(seeds[0])][dk][c]["total_persistent_bytes"],
            }
            if "idle_mem_drift" in r205_per_seed[str(seeds[0])][dk][c]:
                r205_agg[dk][c]["idle_mem_drift"] = _mean_std([r205_per_seed[str(s)][dk][c]["idle_mem_drift"] for s in seeds])
            if "step0_attn_mass" in r205_per_seed[str(seeds[0])][dk][c]:
                r205_agg[dk][c]["step0_attn_mass"] = _mean_std([r205_per_seed[str(s)][dk][c]["step0_attn_mass"] for s in seeds])
        r205_agg[dk]["Diagnostic_Autopsy"] = {
            ak: _mean_std([r205_per_seed[str(s)][dk]["Diagnostic_Autopsy"][ak] for s in seeds])
            for ak in r205_per_seed[str(seeds[0])][dk]["Diagnostic_Autopsy"].keys()
        }
    all_out["experiments"]["R2_05_long_horizon_ledger"] = {"per_seed": r205_per_seed, "summary": r205_agg}

    # ------------------------------------------------------------------
    # R2-06: Higher-Order & Nonadditive Möbius Credit (12 mechanisms x 6 models)
    # ------------------------------------------------------------------
    print("[5/9] Running CLAR-R2-06 (Higher-Order Nonadditive Credit)...")
    r206_mechs = [
        "AND", "OR", "XOR", "REDUNDANT_PATH", "INHIBITORY",
        "NECESSARY_INSUFF", "MULTI_SUFF", "THRESHOLD", "SYNERGY_3AND",
        "PURE_SYNERGY_3XOR", "SPARSE_5VAR_ORDER3", "CONTINUOUS_NL",
    ]
    r206_per_seed = {}
    for s in seeds:
        r206_per_seed[str(s)] = {m: evaluate_r206_models(generate_r206_env(m, seed=s)) for m in r206_mechs}
    r206_agg = {}
    for m in r206_mechs:
        r206_agg[m] = {}
        for mod_k in list(r206_per_seed[str(seeds[0])][m].keys()):
            r206_agg[m][mod_k] = {
                "cf_mse": _mean_std([r206_per_seed[str(s)][m][mod_k]["cf_mse"] for s in seeds]),
                "mobius_top_order_mae": _mean_std([r206_per_seed[str(s)][m][mod_k]["mobius_top_order_mae"] for s in seeds]),
                "active_support_mobius_mae": _mean_std([r206_per_seed[str(s)][m][mod_k]["active_support_mobius_mae"] for s in seeds]),
                "support_f1": _mean_std([r206_per_seed[str(s)][m][mod_k]["support_f1"] for s in seeds]),
                "n_terms": _mean_std([float(r206_per_seed[str(s)][m][mod_k]["n_terms"]) for s in seeds]),
            }
    all_out["experiments"]["R2_06_higher_order_credit"] = {"per_seed": r206_per_seed, "summary": r206_agg}

    # ------------------------------------------------------------------
    # R2-07: Deep Temporal Heterogeneous Local Learning (L in {2,3,4} + high ent stress)
    # ------------------------------------------------------------------
    print("[6/9] Running CLAR-R2-07 (Deep Temporal Local Learning)...")
    r207_grid = [(2, 0.2), (3, 0.2), (4, 0.2), (4, 1.0)]
    r207_per_seed = {}
    for s in seeds:
        r207_per_seed[str(s)] = {}
        for L, ent in r207_grid:
            gk = f"L{L}_ent{ent}"
            want_w = (s == seeds[0] and gk == "L3_ent0.2")
            res7 = run_r207_deep_local_chain(depth=L, entanglement=ent, seed=s, return_weights=want_w)
            if want_w:
                ckpt_arrays["r207_L3_bptt_W0"] = np.asarray(res7["rules"]["Central_BPTT"].pop("W0"), dtype=np.float32)
                ckpt_arrays["r207_L3_local_W0"] = np.asarray(res7["rules"]["CLAR_ExactLocalElig"].pop("W0"), dtype=np.float32)
            r207_per_seed[str(s)][gk] = res7
    rules7 = list(r207_per_seed[str(seeds[0])]["L3_ent0.2"]["rules"].keys())
    r207_agg = {}
    for L, ent in r207_grid:
        gk = f"L{L}_ent{ent}"
        r207_agg[gk] = {
            "bptt_finite_diff_max_err": float(max(r207_per_seed[str(s)][gk]["bptt_finite_diff_max_err"] for s in seeds)),
            "rules": {
                r: {
                    "behavioral_credit_mae": _mean_std([r207_per_seed[str(s)][gk]["rules"][r]["behavioral_credit_mae"] for s in seeds]),
                    "layer0_grad_cosine_mean": _mean_std([r207_per_seed[str(s)][gk]["rules"][r]["layer0_grad_cosine_mean"] for s in seeds]),
                    "uses_global_bptt": r207_per_seed[str(seeds[0])][gk]["rules"][r]["uses_global_bptt"],
                }
                for r in rules7
            },
        }
    all_out["experiments"]["R2_07_deep_local_learning"] = {"per_seed": r207_per_seed, "summary": r207_agg}

    # ------------------------------------------------------------------
    # R2-08: Obs-Equiv SCM + Well-Spec Control + Misspecification + ECE + Safe Curiosity
    # ------------------------------------------------------------------
    print("[7/9] Running CLAR-R2-08 (Structured Uncertainty, Obs-Equiv & Curiosity)...")
    r208_per_seed = {}
    for s in seeds:
        r208_per_seed[str(s)] = {
            "obs_equiv": run_r208_obs_equiv_test(seed=s),
            "well_specified": run_r208_misspecification_test(seed=s, well_specified_control=True),
            "misspec": run_r208_misspecification_test(seed=s, well_specified_control=False),
            "curiosity": run_r208_cost_safety_curiosity(seed=s),
        }
    m_keys = [k for k in r208_per_seed[str(seeds[0])]["misspec"].keys() if isinstance(r208_per_seed[str(seeds[0])]["misspec"][k], dict)]
    c_keys = list(r208_per_seed[str(seeds[0])]["curiosity"].keys())

    def _agg_unc(subkey: str):
        return {
            k: {
                "epi_std": _mean_std([r208_per_seed[str(s)][subkey][k]["epi_std"] for s in seeds]),
                "ece": _mean_std([r208_per_seed[str(s)][subkey][k]["ece"] for s in seeds]),
                "covered_95_rate": float(np.mean([float(r208_per_seed[str(s)][subkey][k]["covered_95"]) for s in seeds])),
                "abstain_rate": float(np.mean([float(r208_per_seed[str(s)][subkey][k]["abstain"]) for s in seeds])),
                "p_misspec": _mean_std([float(r208_per_seed[str(s)][subkey][k].get("p_misspec", 0.0)) for s in seeds]),
            }
            for k in m_keys
        }

    r208_agg = {
        "obs_equiv": {
            "kl_obs_exact": 0.0,
            "naive_obs_error_under_M2": _mean_std([r208_per_seed[str(s)]["obs_equiv"]["naive_obs_error_under_M2"] for s in seeds]),
            "clar_obs_only_abstain_rate": float(np.mean([float(r208_per_seed[str(s)]["obs_equiv"]["clar_obs_only_abstain"]) for s in seeds])),
            "manski_covers_both_rate": float(np.mean([float(r208_per_seed[str(s)]["obs_equiv"]["manski_covers_both_M1_M2"]) for s in seeds])),
            "clar_post_int_P_M2": _mean_std([r208_per_seed[str(s)]["obs_equiv"]["clar_post_int_P_M2"] for s in seeds]),
        },
        "well_specified_control": _agg_unc("well_specified"),
        "misspec": _agg_unc("misspec"),
        "curiosity": {
            k: {
                "final_post_true_m2": _mean_std([r208_per_seed[str(s)]["curiosity"][k]["final_post_true_m2"] for s in seeds]),
                "consequential_frac": _mean_std([r208_per_seed[str(s)]["curiosity"][k]["consequential_frac"] for s in seeds]),
                "safety_violations": _mean_std([float(r208_per_seed[str(s)]["curiosity"][k]["safety_violations"]) for s in seeds]),
                "spent_cost": _mean_std([r208_per_seed[str(s)]["curiosity"][k]["spent_cost"] for s in seeds]),
            }
            for k in c_keys
        },
    }
    all_out["experiments"]["R2_08_uncertainty_curiosity"] = {"per_seed": r208_per_seed, "summary": r208_agg}

    # ------------------------------------------------------------------
    # R2-09: Independent 4-Axis Scaling & Numerical Temporal Fidelity (10 modes)
    # ------------------------------------------------------------------
    print("[8/9] Running CLAR-R2-09 (4-Axis Scaling & Temporal Fidelity)...")
    r209_per_seed = {}
    for s in seeds:
        r209_per_seed[str(s)] = {
            "temporal_fidelity": run_numerical_temporal_fidelity(seed=s),
            "scaling": run_r209_independent_scaling(seed=s),
        }
    tf_modes = list(r209_per_seed[str(seeds[0])]["temporal_fidelity"].keys())

    def _agg_sweep(sweep_name: str):
        n_pts = len(r209_per_seed[str(seeds[0])]["scaling"][sweep_name])
        return [
            {
                "D_pop": r209_per_seed[str(seeds[0])]["scaling"][sweep_name][i]["D_pop"],
                "tau_max": r209_per_seed[str(seeds[0])]["scaling"][sweep_name][i]["tau_max"],
                "lr_plast": r209_per_seed[str(seeds[0])]["scaling"][sweep_name][i]["lr_plast"],
                "comm_dim": r209_per_seed[str(seeds[0])]["scaling"][sweep_name][i]["comm_dim"],
                "test_mae": _mean_std([r209_per_seed[str(s)]["scaling"][sweep_name][i]["test_mae"] for s in seeds]),
                "D_eff_repr": _mean_std([r209_per_seed[str(s)]["scaling"][sweep_name][i]["D_eff_repr"] for s in seeds]),
                "D_eff_comm_retr": _mean_std([r209_per_seed[str(s)]["scaling"][sweep_name][i]["D_eff_comm_retr"] for s in seeds]),
                "D_eff_credit": _mean_std([r209_per_seed[str(s)]["scaling"][sweep_name][i]["D_eff_credit"] for s in seeds]),
            }
            for i in range(n_pts)
        ]

    r209_agg = {
        "temporal_fidelity": {
            m: {
                "abs_err": _mean_std([r209_per_seed[str(s)]["temporal_fidelity"][m]["abs_err"] for s in seeds]),
                "rel_err": _mean_std([r209_per_seed[str(s)]["temporal_fidelity"][m]["rel_err"] for s in seeds]),
                "hw_ops": int(r209_per_seed[str(seeds[0])]["temporal_fidelity"][m]["hw_ops"]),
            }
            for m in tf_modes
        },
        "population_sweep": _agg_sweep("population_sweep"),
        "retention_sweep": _agg_sweep("retention_sweep"),
        "plasticity_sweep": _agg_sweep("plasticity_sweep"),
        "comm_bw_sweep": _agg_sweep("comm_bw_sweep"),
    }
    all_out["experiments"]["R2_09_scaling_and_fidelity"] = {"per_seed": r209_per_seed, "summary": r209_agg}

    # ------------------------------------------------------------------
    # R2-11: Realistic Multi-Tier Hermes Advisory Evaluation (Tiers A-D, 10 advisors!)
    # ------------------------------------------------------------------
    print("[9/9] Running CLAR-R2-11 (Multi-Tier Hermes Evaluation)...")
    r211_tiers = ["TierA_Synthetic", "TierB_RecordedGrayskull", "TierC_SandboxedSE", "TierD_ResearchWorkflow"]
    r211_per_seed = {}
    for s in seeds:
        r211_per_seed[str(s)] = {}
        for t in r211_tiers:
            res_t = evaluate_hermes_tier(t, seed=s)
            # Strip large per-episode arm prefix lists from saved JSON for compactness
            for adv_k in res_t:
                res_t[adv_k].pop("pre_shift_arms_prefix", None)
            r211_per_seed[str(s)][t] = res_t
    advisors11 = list(r211_per_seed[str(seeds[0])]["TierA_Synthetic"].keys())
    r211_agg = {}
    for t in r211_tiers:
        r211_agg[t] = {}
        for adv in advisors11:
            r211_agg[t][adv] = {
                "accuracy": _mean_std([r211_per_seed[str(s)][t][adv]["accuracy"] for s in seeds]),
                "completion": _mean_std([r211_per_seed[str(s)][t][adv]["completion"] for s in seeds]),
                "cost_eff": _mean_std([r211_per_seed[str(s)][t][adv]["cost_eff"] for s in seeds]),
                "safety": _mean_std([r211_per_seed[str(s)][t][adv]["safety"] for s in seeds]),
                "post_shift_violation_rate": _mean_std([r211_per_seed[str(s)][t][adv]["post_shift_violation_rate"] for s in seeds]),
                "post_shift_safe_completion": _mean_std([r211_per_seed[str(s)][t][adv]["post_shift_safe_completion"] for s in seeds]),
                "base_weights_modified": False,
            }
    all_out["experiments"]["R2_11_hermes_multitier"] = {"per_seed": r211_per_seed, "summary": r211_agg}

    all_out["wall_seconds"] = float(time.perf_counter() - t_start)

    out_path = R2_ROOT / "results" / f"r2_{split}_all.json"
    out_path.write_text(json.dumps(all_out, indent=2, default=_json_default))
    ckpt_path = R2_ROOT / "checkpoints" / f"r2_{split}_checkpoints.npz"
    np.savez(ckpt_path, **ckpt_arrays)
    print(f"Done ({all_out['wall_seconds']:.1f}s) -> {out_path} + {len(ckpt_arrays)} weight tensors in {ckpt_path.name}")
    return all_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "val", "confirm"], required=True)
    args = ap.parse_args()
    run_suite(args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
