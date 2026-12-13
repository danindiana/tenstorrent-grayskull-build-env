"""Stage D Exploratory Architecture Evaluation (CC-01 through CC-10 + Pareto + R2-08 guard)
on dev seeds [1001, 1002, 1003]. Reserved confirm seeds [9001..9005] are NOT touched here!"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environments.scms import (
    generate_cc01,
    generate_cc02,
    generate_cc03_confounded,
    generate_cc03_obs_equiv,
    generate_cc04,
    generate_cc05,
    generate_cc06,
    generate_cc07,
    generate_cc08,
    generate_nonconvex_pareto_env,
)
from reference.clocks import simulate_decay_precision
from reference.exact_credit import exact_obs_equiv_pair_spec
from clar.causal_core import CLARCausalCore, ModularVectorCLAR, select_action_decision_boundary
from clar.reservoir_elig import CLARDelayedCreditReservoir, MultiscaleEligibilityBank
from clar.geometry import train_and_evaluate_geometry
from clar.heterogeneous_local import run_cc09_heterogeneous_experiment, run_cc10_local_learning


def train_cc02_clar(
    env: dict,
    seed: int,
    n_slots: int = 8,
    use_occupancy_mask: bool = True,
    gate_deadband: float = 0.05,
    steps: int = 240,
) -> dict:
    torch.manual_seed(seed)
    ld = env["learner_data"]
    gt = env["oracle_truth"]["true_step_credit"]
    obs, act, dt, rew = ld["obs"], ld["actions"], ld["dt_env"], ld["rewards"]
    N, T, D = obs.shape
    n_tr = int(0.7 * N)

    model = CLARDelayedCreditReservoir(
        obs_dim=D, res_dim=24, n_slots=n_slots,
        use_occupancy_mask=use_occupancy_mask, gate_deadband=gate_deadband,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-2)

    obs_tr = torch.tensor(obs[:n_tr], dtype=torch.float32)
    act_tr = torch.tensor(act[:n_tr], dtype=torch.float32)
    dt_tr = torch.tensor(dt[:n_tr], dtype=torch.float32)
    r_tr = torch.tensor(rew[:n_tr], dtype=torch.float32)

    for _ in range(steps):
        opt.zero_grad()
        out = model.forward_episode(obs_tr, act_tr, dt_tr)
        # Scale gate sparsity penalty inversely with T so long horizons (T=65) don't collapse gate to 0!
        sparsity_w = 0.04 / max(np.sqrt(T), 1.0)
        loss = F.mse_loss(out["pred_r"], r_tr) + sparsity_w * out["gates"].mean()
        loss.backward()
        opt.step()

    obs_te = torch.tensor(obs[n_tr:], dtype=torch.float32)
    act_te = torch.tensor(act[n_tr:], dtype=torch.float32)
    dt_te = torch.tensor(dt[n_tr:], dtype=torch.float32)
    r_te = rew[n_tr:, 0]
    gt_te = gt[n_tr:]

    model.eval()
    with torch.no_grad():
        eval_out = model.forward_episode(obs_te, act_te, dt_te)
        pred_mse = float(np.mean((eval_out["pred_r"][:, 0].numpy() - r_te) ** 2))
        gates_np = eval_out["gates"].numpy()
        g_t0 = float(gates_np[:, 0].mean())
        g_dist = float(gates_np[:, 1:].mean()) if T > 1 else 0.0

        # Verify exact idle invariance: zero gate on an extra idle tick leaves memory bit-identical
        k0, v0, o0 = model.mem.init_state(4)
        k1, v1, o1, _ = model.mem.write(k0, v0, o0, torch.randn(4, 8), torch.randn(4, 12), torch.ones(4, 1))
        k2, v2, o2, nw = model.mem.write(k1, v1, o1, torch.randn(4, 8), torch.randn(4, 12), torch.zeros(4, 1))
        idle_drift = float((k2 - k1).abs().max().item() + (v2 - v1).abs().max().item() + (o2 - o1).abs().max().item())

    steps_chk = sorted(set([0, min(1, T - 1), T - 1]))
    est_c = model.estimate_step_credit(obs_te, act_te, dt_te, steps_chk)
    t0_mae = float(np.mean(np.abs(est_c[:, 0] - gt_te[:, 0])))
    dist_leak = float(np.mean(np.abs(est_c[:, -1]))) if T > 1 else 0.0

    return {
        "t0_mae": t0_mae,
        "dist_leak": dist_leak,
        "pred_mse": pred_mse,
        "gate_t0": g_t0,
        "gate_dist": g_dist,
        "idle_mem_drift": idle_drift,
        "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "state_floats": 24 + n_slots * (8 + 12 + 1),
    }


def run_cc07_experiment(seed: int) -> dict:
    """Compare ModularVectorCLAR vs Monolithic Global-BP MLP vs Premature Scalarized Baseline."""
    env = generate_cc07(seed=seed)
    ld = env["learner_data"]
    gt = env["oracle_truth"]

    # 1. CLAR Modular Vector-Objective (NO oracle slicing: full rotated x[6] + a[3] in every module!)
    torch.manual_seed(seed)
    clar_mod = ModularVectorCLAR(total_ctx_dim=6, n_mechanisms=3, hidden=12)
    clar_mod.fit_phase(ld["p1_x"], ld["p1_a"], ld["p1_r"], n_steps=180, lr=2e-2)
    c_p1 = clar_mod.estimate_credit(ld["eval_x"])
    clar_mod.fit_phase(ld["p2_x"], ld["p2_a"], ld["p2_r"], n_steps=120, lr=2e-2, selective_surprise_threshold=0.15)
    c_p2 = clar_mod.estimate_credit(ld["eval_x"])
    clar_frozen_interf = float(0.5 * (abs(c_p2[0] - c_p1[0]) + abs(c_p2[2] - c_p1[2])))
    clar_m2_err = float(abs(c_p2[1] - gt["true_credit_p2"][1]))
    clar_frozen_err = float(0.5 * (abs(c_p2[0] - gt["true_credit_p2"][0]) + abs(c_p2[2] - gt["true_credit_p2"][2])))

    # 2. Monolithic Centralized Global-BP MLP (matched params ~460)
    torch.manual_seed(seed)
    mono = nn.Sequential(nn.Linear(9, 32), nn.Tanh(), nn.Linear(32, 3))
    opt_m = torch.optim.Adam(mono.parameters(), lr=2e-2)

    def _fit_mono(x, a, r, n_steps):
        xt = torch.tensor(np.concatenate([x, 2.0 * a - 1.0], axis=1), dtype=torch.float32)
        rt = torch.tensor(r, dtype=torch.float32)
        for _ in range(n_steps):
            opt_m.zero_grad()
            F.mse_loss(mono(xt), rt).backward()
            opt_m.step()

    def _cred_mono(x):
        c = np.zeros(3)
        with torch.no_grad():
            for m in range(3):
                a1 = np.zeros((len(x), 3)); a1[:, m] = 1.0
                a0 = np.zeros((len(x), 3)); a0[:, m] = 0.0
                x1 = torch.tensor(np.concatenate([x, 2.0 * a1 - 1.0], axis=1), dtype=torch.float32)
                x0 = torch.tensor(np.concatenate([x, 2.0 * a0 - 1.0], axis=1), dtype=torch.float32)
                c[m] = float((mono(x1)[:, m] - mono(x0)[:, m]).mean().item())
        return c

    _fit_mono(ld["p1_x"], ld["p1_a"], ld["p1_r"], 160)
    cm_p1 = _cred_mono(ld["eval_x"])
    _fit_mono(ld["p2_x"], ld["p2_a"], ld["p2_r"], 100)
    cm_p2 = _cred_mono(ld["eval_x"])
    mono_frozen_interf = float(0.5 * (abs(cm_p2[0] - cm_p1[0]) + abs(cm_p2[2] - cm_p1[2])))
    mono_m2_err = float(abs(cm_p2[1] - gt["true_credit_p2"][1]))
    mono_frozen_err = float(0.5 * (abs(cm_p2[0] - gt["true_credit_p2"][0]) + abs(cm_p2[2] - gt["true_credit_p2"][2])))

    # 3. Premature Scalarized Baseline (collapses R_vec -> mean(R)!)
    torch.manual_seed(seed)
    scal = ModularVectorCLAR(total_ctx_dim=6, n_mechanisms=3, hidden=12, flatten_objectives_mutation=True)
    scal.fit_phase(ld["p1_x"], ld["p1_a"], ld["p1_r"], n_steps=180, lr=2e-2)
    cs_p1 = scal.estimate_credit(ld["eval_x"])
    scal.fit_phase(ld["p2_x"], ld["p2_a"], ld["p2_r"], n_steps=120, lr=2e-2)
    cs_p2 = scal.estimate_credit(ld["eval_x"])
    scal_m2_err = float(abs(cs_p2[1] - gt["true_credit_p2"][1]))
    scal_frozen_err = float(0.5 * (abs(cs_p2[0] - gt["true_credit_p2"][0]) + abs(cs_p2[2] - gt["true_credit_p2"][2])))

    return {
        "CLAR_VectorModular": {
            "frozen_interference": clar_frozen_interf,
            "m2_credit_err": clar_m2_err,
            "frozen_credit_err": clar_frozen_err,
        },
        "B16_Monolithic_GlobalBP": {
            "frozen_interference": mono_frozen_interf,
            "m2_credit_err": mono_m2_err,
            "frozen_credit_err": mono_frozen_err,
        },
        "B18_PrematureScalarized": {
            "frozen_interference": float(0.5 * (abs(cs_p2[0] - cs_p1[0]) + abs(cs_p2[2] - cs_p1[2]))),
            "m2_credit_err": scal_m2_err,
            "frozen_credit_err": scal_frozen_err,
        },
    }


def run_active_curiosity_benchmark(seed: int, n_budget: int = 25) -> dict:
    """Compare Consequential EIG (CLAR) vs Random vs Novelty-TV curiosity on (M1, M2) + NoisyTV."""
    rng = np.random.default_rng(seed)
    spec = exact_obs_equiv_pair_spec()
    m1, m2 = spec["M1"], spec["M2"]
    true_m = m2  # Ground truth is M2 (-0.15)
    core = CLARCausalCore()

    out = {}
    for strategy in ["CLAR_Consequential_EIG", "Random_Intervention", "Novelty_TV_Curiosity"]:
        obs_a = np.array([], dtype=np.int64)
        obs_r = np.array([], dtype=np.int64)
        int_a = []
        int_r = []
        n_conseq = 0
        post_m1 = 0.5
        for _ in range(n_budget):
            if strategy == "CLAR_Consequential_EIG":
                sel = core.select_active_curiosity_intervention(
                    post_probs=np.array([post_m1, 1.0 - post_m1]),
                    hyp_p_r1_conseq_a1=np.array([m1["p_r1_do1"], m2["p_r1_do1"]]),
                    hyp_p_r1_conseq_a0=np.array([m1["p_r1_do0"], m2["p_r1_do0"]]),
                    hyp_p_r1_noisy_tv=np.array([0.5, 0.5]),
                )
                choice = sel["chosen"]
            elif strategy == "Random_Intervention":
                choice = str(rng.choice(["do(A=1)", "do(A=0)", "do(NoisyTV)"]))
            else:
                # Novelty curiosity maximizes raw observation entropy H(O) -> NoisyTV has 8-bit uniform noise!
                choice = "do(NoisyTV)"

            if choice in ("do(A=1)", "do(A=0)"):
                n_conseq += 1
                a_val = 1 if choice == "do(A=1)" else 0
                p_r1 = true_m["p_r1_do1"] if a_val == 1 else true_m["p_r1_do0"]
                r_val = int(rng.random() < p_r1)
                int_a.append(a_val)
                int_r.append(r_val)
                post = core.infer_obs_equiv_pair(obs_a, obs_r, np.array(int_a), np.array(int_r))
                post_m1 = post["post_m1"]

        final_post = core.infer_obs_equiv_pair(obs_a, obs_r, np.array(int_a), np.array(int_r))
        out[strategy] = {
            "consequential_frac": n_conseq / n_budget,
            "final_post_true_m2": final_post["post_m2"],
            "final_credit_mae": abs(final_post["credit_mean"] - true_m["true_credit"]),
            "final_abstain": final_post["abstain"],
        }
    return out


def run_stage_d(seeds: list[int] = [1001, 1002, 1003], tag: str = "dev") -> dict:
    core = CLARCausalCore()
    results = {"stage": f"D_clar_{tag}", "seeds": seeds, "experiments": {}}

    # CC-01
    cc01_list = []
    for s in seeds:
        env = generate_cc01(seed=s)
        gt = env["oracle_truth"]["true_credit_matrix"]
        sc = core.estimate_independent_mechanisms(env["learner_data"])
        main_mae = float(0.5 * (abs(sc.main_c1[0, 0] - gt[0, 0]) + abs(sc.main_c1[1, 1] - gt[1, 1])))
        offdiag = float(0.5 * (abs(sc.main_c1[0, 1]) + abs(sc.main_c1[1, 0])))
        cc01_list.append({"main_mae": main_mae, "offdiag_leak": offdiag})
    results["experiments"]["CC-01"] = {
        "main_mae_mean": float(np.mean([x["main_mae"] for x in cc01_list])),
        "offdiag_leak_mean": float(np.mean([x["offdiag_leak"] for x in cc01_list])),
        "per_seed": cc01_list,
    }

    # CC-02: Delayed credit across N_dist=32/64, T_phys=0.5s vs 50s, plus R2-08 S=24 occupancy mask check!
    cc02_d32 = [train_cc02_clar(generate_cc02(n_episodes=300, n_distractors=32, total_phys_time_s=20.0, seed=s), seed=s, n_slots=8) for s in seeds]
    cc02_d64_50s = [train_cc02_clar(generate_cc02(n_episodes=300, n_distractors=64, total_phys_time_s=50.0, seed=s), seed=s, n_slots=8) for s in seeds]
    # R2-08 large-slot check (S=24, N_dist=48): occupancy mask ON vs OFF
    cc02_s24_masked = [train_cc02_clar(generate_cc02(n_episodes=300, n_distractors=48, total_phys_time_s=30.0, seed=s), seed=s, n_slots=24, use_occupancy_mask=True) for s in seeds]
    cc02_s24_unmasked = [train_cc02_clar(generate_cc02(n_episodes=300, n_distractors=48, total_phys_time_s=30.0, seed=s), seed=s, n_slots=24, use_occupancy_mask=False, gate_deadband=0.0) for s in seeds]
    results["experiments"]["CC-02"] = {
        "d32_20s_t0_mae": float(np.mean([x["t0_mae"] for x in cc02_d32])),
        "d32_20s_dist_leak": float(np.mean([x["dist_leak"] for x in cc02_d32])),
        "d64_50s_t0_mae": float(np.mean([x["t0_mae"] for x in cc02_d64_50s])),
        "d64_50s_dist_leak": float(np.mean([x["dist_leak"] for x in cc02_d64_50s])),
        "d64_50s_idle_drift": float(np.max([x["idle_mem_drift"] for x in cc02_d64_50s])),
        "r208_s24_masked_t0_mae": float(np.mean([x["t0_mae"] for x in cc02_s24_masked])),
        "r208_s24_unmasked_t0_mae": float(np.mean([x["t0_mae"] for x in cc02_s24_unmasked])),
        "bf16_decay_stall": simulate_decay_precision(1000, 0.01, 10.0, "bf16", lazy_guard=False),
        "bf16_decay_lazy_guard": simulate_decay_precision(1000, 0.01, 10.0, "bf16", lazy_guard=True),
    }

    # CC-03: Confounding + Obs-Equiv Pair + Active Curiosity
    cc03_conf = []
    cc03_oe_obs = []
    cc03_oe_int = []
    cc03_cur = []
    for s in seeds:
        e_c = generate_cc03_confounded(n_obs=500, n_int=200, seed=s)
        sc = core.estimate_confounded_credit(e_c["learner_data"])
        gt_c = e_c["oracle_truth"]["true_causal_credit"]
        cc03_conf.append({
            "credit_est": float(sc.main_c1[0, 0]),
            "mae": abs(float(sc.main_c1[0, 0]) - gt_c),
            "sign_ok": float(np.sign(sc.main_c1[0, 0]) == np.sign(gt_c)),
            "confounding_detected": float(sc.extra["confounding_detected"]),
        })
        e_oe = generate_cc03_obs_equiv(true_model="M2", n_obs=1000, n_int=40, seed=s)
        p_obs = core.infer_obs_equiv_pair(e_oe["learner_data"]["obs_a"], e_oe["learner_data"]["obs_r"], np.array([]), np.array([]))
        p_int = core.infer_obs_equiv_pair(e_oe["learner_data"]["obs_a"], e_oe["learner_data"]["obs_r"], e_oe["learner_data"]["int_a"], e_oe["learner_data"]["int_r"])
        cc03_oe_obs.append(p_obs)
        cc03_oe_int.append(p_int)
        cc03_cur.append(run_active_curiosity_benchmark(seed=s))

    results["experiments"]["CC-03"] = {
        "confounded_credit_mean": float(np.mean([x["credit_est"] for x in cc03_conf])),
        "confounded_mae_mean": float(np.mean([x["mae"] for x in cc03_conf])),
        "confounded_sign_acc": float(np.mean([x["sign_ok"] for x in cc03_conf])),
        "confounding_detected_rate": float(np.mean([x["confounding_detected"] for x in cc03_conf])),
        "obs_equiv_obs_only_abstain_rate": float(np.mean([x["abstain"] for x in cc03_oe_obs])),
        "obs_equiv_obs_only_epi_std": float(np.mean([x["epistemic_std"] for x in cc03_oe_obs])),
        "obs_equiv_post_int_m2_prob": float(np.mean([x["post_m2"] for x in cc03_oe_int])),
        "curiosity": {
            k: {
                "consequential_frac": float(np.mean([c[k]["consequential_frac"] for c in cc03_cur])),
                "final_post_true_m2": float(np.mean([c[k]["final_post_true_m2"] for c in cc03_cur])),
                "final_credit_mae": float(np.mean([c[k]["final_credit_mae"] for c in cc03_cur])),
            }
            for k in cc03_cur[0].keys()
        },
    }

    # CC-04: Synergy / Redundancy / XOR / Inhibition / Threshold
    cc04_res = {}
    for mech in ["AND", "OR", "XOR", "INHIBITION", "THRESHOLD_CONT"]:
        errs, mse_l, cls_ok = [], [], []
        for s in seeds:
            env = generate_cc04(mechanism=mech, seed=s)
            gt_d = env["oracle_truth"]["decomp"]
            sc = core.estimate_interactions(env["learner_data"])
            errs.append(abs(sc.extra["iab"] - gt_d.interaction_iab))
            gt_c = np.array([gt_d.r00, gt_d.r10, gt_d.r01, gt_d.r11])
            mse_l.append(float(np.mean((sc.extra["r_corners"] - gt_c) ** 2)))
            cls_ok.append(float(sc.extra["classification"] == gt_d.classification))
        cc04_res[mech] = {
            "iab_mae": float(np.mean(errs)),
            "cf_mse": float(np.mean(mse_l)),
            "class_acc": float(np.mean(cls_ok)),
        }
    results["experiments"]["CC-04"] = cc04_res

    # CC-05: Mediation (explicit protocol assumption assume_unconfounded_mediator; ZERO hidden leak!)
    cc05_res = {}
    for label, env_kw, assume_unconf in [
        ("linear_identifiable", dict(n_samples=600, gamma_int=0.0, mediator_confounded=False, include_do_z=False), True),
        ("interactive_identifiable", dict(n_samples=600, gamma_int=0.8, mediator_confounded=False, include_do_z=False), True),
        ("confounded_no_doZ", dict(n_samples=1200, gamma_int=0.0, mediator_confounded=True, include_do_z=False), False),
        ("confounded_with_doZ", dict(n_samples=1200, gamma_int=0.0, mediator_confounded=True, include_do_z=True), False),
    ]:
        te_e, cde_e, nie_e, abst = [], [], [], []
        for s in seeds:
            env = generate_cc05(seed=s, **env_kw)
            gt = env["oracle_truth"]
            sc = core.estimate_mediation(env["learner_data"], assume_unconfounded_mediator=assume_unconf)
            te_e.append(abs(sc.mediation["TE"] - gt["TE"]))
            abst.append(float(sc.abstain))
            if not sc.abstain:
                cde_e.append(abs(sc.mediation["CDE_z0"] - gt["CDE_z0"]))
                nie_e.append(abs(sc.mediation["NIE"] - gt["NIE"]))
        cc05_res[label] = {
            "te_mae": float(np.mean(te_e)),
            "cde_z0_mae": float(np.mean(cde_e)) if cde_e else None,
            "nie_mae": float(np.mean(nie_e)) if nie_e else None,
            "abstain_rate": float(np.mean(abst)),
        }
    results["experiments"]["CC-05"] = cc05_res

    # CC-06: Spurious Predictor Rejection
    cc06_list = []
    for s in seeds:
        env = generate_cc06(seed=s)
        res = core.estimate_spurious_rejection(env["learner_data"])
        bayes_floor = 0.26  # Var(U_Y) + Var(U_R) = 0.25 + 0.01
        cc06_list.append({
            "credit_a_mae": abs(res["credit_a"] - 2.0),
            "spurious_credit_abs": abs(res["credit_s"]),
            "p_s_causal": res["p_s_causal"],
            "ood_mse": res["ood_mse"],
            "excess_ood_mse": max(0.0, res["ood_mse"] - bayes_floor),
        })
    results["experiments"]["CC-06"] = {
        "credit_a_mae": float(np.mean([x["credit_a_mae"] for x in cc06_list])),
        "spurious_credit_abs": float(np.mean([x["spurious_credit_abs"] for x in cc06_list])),
        "ood_mse": float(np.mean([x["ood_mse"] for x in cc06_list])),
        "excess_ood_mse": float(np.mean([x["excess_ood_mse"] for x in cc06_list])),
    }

    # CC-07: Localized Mechanism Replacement + Non-Convex Pareto
    cc07_runs = [run_cc07_experiment(s) for s in seeds]
    cc07_agg = {}
    for k in cc07_runs[0].keys():
        cc07_agg[k] = {
            m: float(np.mean([r[k][m] for r in cc07_runs]))
            for m in cc07_runs[0][k].keys()
        }
    pareto_env = generate_nonconvex_pareto_env()
    # Evaluate linear baseline strictly on FEASIBLE actions {A0, A1, A2} to isolate non-convexity cleanly!
    p_lin_feas = select_action_decision_boundary(
        pareto_env["action_means"][:3, :2], ["R_accuracy", "R_completion"], mode="linear_baseline", weights=np.array([0.5, 0.5])
    )
    p_clar = select_action_decision_boundary(
        pareto_env["action_means"], pareto_env["objective_names"],
        mode="constrained_chebyshev", constraints=pareto_env["constraint_thresholds"],
    )
    p_lex = select_action_decision_boundary(
        pareto_env["action_means"], pareto_env["objective_names"],
        mode="lexicographic", priority_order=["R_robustness", "R_efficiency", "R_learning"],
    )
    cc07_agg["Pareto_5Obj_Check"] = {
        "linear_feasible_action": p_lin_feas["action"],
        "clar_constrained_chebyshev_action": p_clar["action"],
        "clar_lexicographic_action": p_lex["action"],
        "target_nonconvex_action": pareto_env["nonconvex_balanced_action"],
    }
    results["experiments"]["CC-07"] = cc07_agg

    # CC-08: Causal Geometry (all 8 families!)
    geom_modes = [
        "G1_Fixed", "G2_StaticOrth", "G3_ContextMetric", "G4_SparseProj",
        "G5_LowRankDyn", "G6_Factorized", "G7_IIT_Privileged", "G8_UnconstrainedMLP",
    ]
    cc08_agg = {}
    for gm in geom_modes:
        runs = [train_and_evaluate_geometry(generate_cc08(seed=s), mode=gm, seed=s) for s in seeds]
        cc08_agg[gm] = {
            "privileged": runs[0]["privileged"],
            "params": runs[0]["params"],
            "obs_pred_mse": float(np.mean([r["obs_pred_mse"] for r in runs])),
            "delta_abs": float(np.mean([r["delta_abs"] for r in runs])),
            "delta_leak": float(np.mean([r["delta_leak"] for r in runs])),
            "orth_err": float(np.mean([r["orth_err"] for r in runs])),
        }
    results["experiments"]["CC-08"] = cc08_agg

    # CC-09: Heterogeneous Callosum & Stability Probes
    cc09_runs = [run_cc09_heterogeneous_experiment(generate_cc01(seed=s), seed_a=s, seed_b=s + 100) for s in seeds]
    results["experiments"]["CC-09"] = {
        k: float(np.mean([r[k] for r in cc09_runs])) for k in cc09_runs[0].keys()
    }

    # CC-10: Strict Local Learning (separate behavioral MAE & parameter-gradient cosine!)
    cc10_runs = [run_cc10_local_learning(generate_cc01(seed=s), seed=s) for s in seeds]
    results["experiments"]["CC-10"] = {
        m: {
            k: (float(np.mean([r[m][k] for r in cc10_runs])) if not isinstance(cc10_runs[0][m][k], bool) else cc10_runs[0][m][k])
            for k in cc10_runs[0][m].keys()
        }
        for m in cc10_runs[0].keys()
    }

    out_path = ROOT / "results" / f"stage_d_clar_{tag}.json"
    out_path.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    if "--confirm" in sys.argv:
        res = run_stage_d(seeds=[9001, 9002, 9003, 9004, 9005], tag="confirm")
    elif "--val" in sys.argv:
        res = run_stage_d(seeds=[2001, 2002, 2003], tag="val")
    else:
        res = run_stage_d(seeds=[1001, 1002, 1003], tag="dev_post_audit")
    print(json.dumps(res["experiments"], indent=2))
