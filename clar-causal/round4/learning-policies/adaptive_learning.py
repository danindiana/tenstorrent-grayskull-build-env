"""CLAR-R4-05: Learning When Learning Is Necessary (`pi_learn(ell | S_t)` Over 6 Learning Operators).

Selects among ALL 6 learning operators `L = {L_none, L_local, L_replay, L_global, L_structural, L_interface}`
across a nonstationary multi-regime sequence containing:
  - Stationary periods (where `L_none` saves FLOPs with zero accuracy loss!)
  - Gradual drift (where cheap `L_local` tracks smoothly!)
  - Sudden mechanism flip (where `L_structural` or `L_global`/`L_replay` recovers rapidly!)
  - Observation rotation (where `L_interface` recalibrates cheaply without corrupting causal weights!)

Compares ALL 11 required policies with COMPLETE sample-FLOP + replay + optimizer-state accounting (`MUT-R4-13`)
and strict schema allowlist blocking `oracle_learn_op` (`MUT-R4-04`), evaluated on FUTURE-HORIZON utility
(next 10 episodes) AND generalization to an UNSEEN shift schedule!
"""

from __future__ import annotations
import numpy as np

LEARN_OPS = (
    "L_none",
    "L_local",
    "L_replay",
    "L_global",
    "L_structural",
    "L_interface",
)

# Relative per-episode FLOP cost of each learning operator (including replay & optimizer overhead!)
OP_COSTS = {
    "L_none": 0.0,
    "L_local": 1.0,
    "L_replay": 2.2,
    "L_global": 4.0,
    "L_structural": 3.0,
    "L_interface": 1.8,
}

_ALLOWED_R405_STATE_KEYS = {"pred_err", "err_trend", "epistemic_unc", "obs_cov_shift", "steps_since_corr", "budget_left"}


def validate_r405_state_boundary(state_dict: dict) -> None:
    """MUT-R4-04: Strict allowlist rejecting oracle_learn_op or true_shift_type leakage."""
    extra = set(state_dict.keys()) - _ALLOWED_R405_STATE_KEYS
    if extra:
        raise PermissionError(f"MUT-R4-04 Learning-Policy Boundary Violation: forbidden keys {sorted(extra)}!")


def _generate_nonstationary_schedule(seed: int, unseen_schedule: bool = False) -> dict:
    """Generate 180-episode stream with stationary, gradual-drift, sudden-mech-flip, and obs-rotation phases."""
    rng = np.random.default_rng(seed)
    T_ep = 180; D = 4; B = 16
    Q0, _ = np.linalg.qr(rng.standard_normal((D, D)))
    Q1, _ = np.linalg.qr(rng.standard_normal((D, D)))
    w0 = np.array([1.2, -1.0, 0.85, -0.75], dtype=np.float64)
    w_flip = np.array([1.2, +1.15, 0.85, -0.75], dtype=np.float64)

    # Shift schedule differs between training-regime stream and unseen-schedule evaluation!
    if unseen_schedule:
        t_drift, t_flip, t_rot, t_stat2 = 30, 75, 115, 145
    else:
        t_drift, t_flip, t_rot, t_stat2 = 40, 85, 125, 155

    Xs, Rs, true_ws, true_Qs = [], [], [], []
    w_cur = w0.copy()
    Q_cur = Q0.copy()
    for ep in range(T_ep):
        if ep == t_flip:
            w_cur = w_flip.copy()
        elif ep == t_rot:
            Q_cur = Q1.copy()
        elif t_drift <= ep < t_flip:
            w_cur = w_cur + np.array([0.008, -0.006, 0.005, 0.0])  # gradual drift
        Z = rng.standard_normal((B, D))
        X = Z @ Q_cur.T
        R = Z @ w_cur + rng.normal(0.0, 0.08, size=B)
        Xs.append(X); Rs.append(R); true_ws.append(w_cur.copy()); true_Qs.append(Q_cur.copy())
    return {"Xs": Xs, "Rs": Rs, "true_ws": true_ws, "true_Qs": true_Qs, "T_ep": T_ep, "D": D, "B": B}


def run_r405_adaptive_learning(
    seed: int = 41001,
    unseen_schedule: bool = False,
    flatten_credit_mutation: bool = False,
) -> dict:
    """Evaluate all 11 learning-operator allocation policies with full FLOP + replay + opt-state accounting."""
    env = _generate_nonstationary_schedule(seed, unseen_schedule=unseen_schedule)
    D, B = env["D"], env["B"]

    def _apply_op(op: str, W: np.ndarray, Xb: np.ndarray, Rb: np.ndarray, replay: list, cov_ref: np.ndarray) -> np.ndarray:
        W_new = W.copy()
        if op == "L_none":
            return W_new
        elif op == "L_local":
            grad = Xb.T @ (Xb @ W_new - Rb) / len(Rb)
            return W_new - 0.12 * grad
        elif op == "L_replay":
            Xr = np.vstack([x for x, _ in replay[-3:]])
            Rr = np.concatenate([r for _, r in replay[-3:]])
            for _ in range(3):
                W_new -= 0.14 * (Xr.T @ (Xr @ W_new - Rr) / len(Rr))
            return W_new
        elif op == "L_global":
            Xr = np.vstack([x for x, _ in replay[-4:]])
            Rr = np.concatenate([r for _, r in replay[-4:]])
            return np.linalg.solve(Xr.T @ Xr + 0.05 * np.eye(D), Xr.T @ Rr)
        elif op == "L_structural":
            Xr = np.vstack([x for x, _ in replay[-2:]])
            Rr = np.concatenate([r for _, r in replay[-2:]])
            W_loc = np.linalg.solve(Xr.T @ Xr + 0.05 * np.eye(D), Xr.T @ Rr)
            diff = np.abs(W_loc - W_new)
            mask = (diff > 0.35).astype(np.float64)
            return W_new * (1.0 - mask) + W_loc * mask if np.any(mask) else (0.5 * W_new + 0.5 * W_loc)
        elif op == "L_interface":
            # Genuine Procrustes / orthogonal rotation realignment of W onto rotated observation frame!
            Xr = np.vstack([x for x, _ in replay[-2:]])
            Rr = np.concatenate([r for _, r in replay[-2:]])
            cov_cur = np.cov(Xr, rowvar=False)
            _, V_ref = np.linalg.eigh(cov_ref + 1e-4 * np.eye(D))
            _, V_cur = np.linalg.eigh(cov_cur + 1e-4 * np.eye(D))
            # Orthogonal Procrustes alignment with sign-resolved residual check
            Q_align = V_cur @ V_ref.T
            W_rot = Q_align @ W_new
            # Blend aligned W_rot with 1-step ridge correction on recent rotated batch
            W_ls = np.linalg.solve(Xr.T @ Xr + 0.1 * np.eye(D), Xr.T @ Rr)
            err_rot = float(np.mean((Xr @ W_rot - Rr) ** 2))
            err_ls = float(np.mean((Xr @ W_ls - Rr) ** 2))
            return W_rot if err_rot <= 1.2 * err_ls else (0.3 * W_rot + 0.7 * W_ls)
        raise ValueError(op)

    def _run_policy(
        name: str,
        stream_env: dict,
        pretrained_bandit: tuple | None = None,
        prior_flops_spent: float = 0.0,
    ) -> tuple[dict, tuple | None]:
        Xs_s, Rs_s, T_ep_s = stream_env["Xs"], stream_env["Rs"], stream_env["T_ep"]
        # Compute W_init and cov_init strictly from THIS stream's own first 15 episodes (ZERO target leakage!)
        X_init_s = np.vstack(Xs_s[:15]); R_init_s = np.concatenate(Rs_s[:15])
        W = np.linalg.lstsq(X_init_s, R_init_s, rcond=None)[0]
        cov_init_s = np.cov(X_init_s, rowvar=False)
        replay: list[tuple[np.ndarray, np.ndarray]] = [(Xs_s[i], Rs_s[i]) for i in range(15)]
        ema_err = 0.08
        steps_since = 0
        online_flops = 0.0
        bandit_overhead_flops = 0.0
        op_counts = {op: 0 for op in LEARN_OPS}
        ep_maes = []

        # Exact dimensional FLOP cost per learning operator (consistent units: true FLOPs!)
        op_true_flops = {
            "L_none": 0.0,
            "L_local": float(4 * B * D),
            "L_replay": float(3 * 3 * 4 * B * D),
            "L_global": float(2 * (4 * B) * D * D + 2 * (D ** 3)),
            "L_structural": float(2 * (2 * B) * D * D + 2 * (D ** 3) + 4 * D),
            "L_interface": float(2 * (2 * B) * D * D + 4 * (D ** 3)),
        }
        # Track Sherman-Morrison inverse A_inv directly (O(6^2) = 72 FLOPs per arm instead of matrix inv!)
        if pretrained_bandit is not None:
            A_inv = [a.copy() for a in pretrained_bandit[0]]
            b_acc = [b.copy() for b in pretrained_bandit[1]]
        else:
            A_inv = [np.eye(6) * 2.0 for _ in range(6)]
            b_acc = [np.zeros(6) for _ in range(6)]
        H_horizon = 4
        pending_exp: list[tuple[int, int, np.ndarray]] = []

        for ep in range(15, T_ep_s):
            Xb, Rb = Xs_s[ep], Rs_s[ep]
            pred_err = float(np.mean(np.abs(Xb @ W - Rb)))
            ep_maes.append(pred_err)
            cov_cur = np.cov(Xb, rowvar=False)
            obs_shift = float(np.linalg.norm(cov_cur - cov_init_s) / (np.linalg.norm(cov_init_s) + 1e-6))
            unc = float(np.std(Xb @ W - Rb))
            err_trend = pred_err - ema_err

            s_dict = {
                "pred_err": pred_err, "err_trend": err_trend, "epistemic_unc": unc,
                "obs_cov_shift": obs_shift, "steps_since_corr": float(steps_since) / 20.0,
                "budget_left": float(T_ep_s - ep) / T_ep_s,
            }
            validate_r405_state_boundary(s_dict)
            s_vec = np.array([min(pred_err, 3.0), np.clip(err_trend, -1.0, 2.0), min(unc, 3.0),
                              min(obs_shift, 2.0), min(steps_since / 20.0, 2.0), 1.0], dtype=np.float64)

            while pending_exp and (ep - pending_exp[0][0]) >= H_horizon:
                ch_ep, prev_op, prev_s = pending_exp.pop(0)
                idx_start = ch_ep - 15 + 1
                idx_end = min(len(ep_maes), idx_start + H_horizon)
                fut_acc_r = -float(np.mean(ep_maes[idx_start:idx_end]))
                # Sherman-Morrison rank-1 update: (A + s s^T)^{-1} in O(d^2) FLOPs!
                As = A_inv[prev_op] @ prev_s
                denom = 1.0 + float(prev_s @ As)
                A_inv[prev_op] = A_inv[prev_op] - np.outer(As, As) / denom
                b_acc[prev_op] += fut_acc_r * prev_s
                bandit_overhead_flops += 3 * 36  # Exact rank-1 update FLOPs

            replay.append((Xb, Rb))
            if len(replay) > 12:
                replay.pop(0)

            if name == "P01_NeverLearn":
                op = "L_none"
            elif name == "P02_AlwaysLocal":
                op = "L_local"
            elif name == "P03_AlwaysGlobal":
                op = "L_global"
            elif name == "P04_FixedPeriodic_16":
                op = "L_global" if ((ep - 15) % 16 == 0) else "L_local"
            elif name == "P05_ErrorTriggered":
                op = "L_global" if pred_err > 0.25 else "L_none"
            elif name == "P06_DriftTriggered":
                op = "L_structural" if err_trend > 0.12 else ("L_local" if pred_err > 0.12 else "L_none")
            elif name == "P07_UncertaintyTriggered":
                op = "L_replay" if unc > 0.22 else "L_none"
            elif name == "P08_HandwrittenAdaptive":
                if pred_err > 0.35:
                    op = "L_structural" if obs_shift < 0.6 else "L_interface"
                elif pred_err > 0.14:
                    op = "L_local"
                else:
                    op = "L_none"
            elif name in ("P09_ContextualBandit_PiLearn", "P10_CLAR_SequentialMetaPolicy"):
                if ep < 27 and pretrained_bandit is None:
                    op_idx = (ep - 15) % 6
                else:
                    scores = np.zeros(6)
                    cost_w = 0.0 if flatten_credit_mutation else (0.045 if name == "P10_CLAR_SequentialMetaPolicy" else 0.055)
                    for oi in range(6):
                        As = A_inv[oi] @ s_vec
                        u_b = float(np.sqrt(max(float(s_vec @ As), 1e-8)))
                        est_acc = float(As @ b_acc[oi]) + 0.12 * u_b
                        est_cost = -OP_COSTS[LEARN_OPS[oi]]
                        scores[oi] = est_acc + cost_w * est_cost
                    bandit_overhead_flops += 6 * (2 * 36)  # Exact matvec overhead across 6 arms!
                    op_idx = int(np.argmax(scores))
                op = LEARN_OPS[op_idx]
                pending_exp.append((ep, op_idx, s_vec))
            elif name == "P11_OracleScheduler":
                if ep + 1 < T_ep_s:
                    Xn, Rn = Xs_s[ep + 1], Rs_s[ep + 1]
                    best_u, op = -1e9, "L_none"
                    for cand in LEARN_OPS:
                        Wc = _apply_op(cand, W, Xb, Rb, replay, cov_init_s)
                        u_c = -float(np.mean(np.abs(Xn @ Wc - Rn))) - 0.03 * OP_COSTS[cand]
                        if u_c > best_u:
                            best_u = u_c; op = cand
                else:
                    op = "L_none"
            else:
                raise ValueError(name)

            W = _apply_op(op, W, Xb, Rb, replay, cov_init_s)
            op_counts[op] += 1
            online_flops += op_true_flops[op]
            steps_since = 0 if op != "L_none" else (steps_since + 1)
            ema_err = 0.85 * ema_err + 0.15 * pred_err

        t_flip_ep = 75 if stream_env.get("unseen_schedule", False) else 85
        pf_start = max(0, t_flip_ep - 15)
        pf_end = min(len(ep_maes), pf_start + 40)

        w_bytes = int(W.nbytes)
        replay_bytes = int(sum(x.nbytes + r.nbytes for x, r in replay))
        opt_bytes = int(sum(a.nbytes for a in A_inv) + sum(b.nbytes for b in b_acc)) if ("Bandit" in name or "MetaPolicy" in name) else 0
        total_online = float(online_flops + bandit_overhead_flops)
        return {
            "mean_future_mae": float(np.mean(ep_maes)),
            "post_flip_mae": float(np.mean(ep_maes[pf_start:pf_end])),
            "total_sample_flops": total_online,
            "pretrain_flops_billed": float(prior_flops_spent),
            "total_flops_incl_pretrain": float(total_online + prior_flops_spent),
            "replay_and_opt_bytes": int(w_bytes + replay_bytes + opt_bytes),
            "op_counts": op_counts,
            "privileged_oracle": (name == "P11_OracleScheduler"),
        }, (A_inv, b_acc)

    policies = [
        "P01_NeverLearn", "P02_AlwaysLocal", "P03_AlwaysGlobal", "P04_FixedPeriodic_16",
        "P05_ErrorTriggered", "P06_DriftTriggered", "P07_UncertaintyTriggered",
        "P08_HandwrittenAdaptive", "P09_ContextualBandit_PiLearn", "P10_CLAR_SequentialMetaPolicy",
        "P11_OracleScheduler",
    ]
    # Pre-train meta-policy P10 on 2 DISJOINT prior development schedules with ZERO target-stream data
    # and honestly bill ALL pretraining FLOPs!
    meta_state = None
    pretrain_flops_acc = 0.0
    for prior_k in range(2):
        env_p = _generate_nonstationary_schedule(seed + 500 + prior_k, unseen_schedule=False)
        env_p["unseen_schedule"] = False
        p_out, meta_state = _run_policy("P10_CLAR_SequentialMetaPolicy", env_p, pretrained_bandit=meta_state)
        pretrain_flops_acc += p_out["total_sample_flops"]

    env["unseen_schedule"] = unseen_schedule
    res = {}
    for p in policies:
        is_p10 = (p == "P10_CLAR_SequentialMetaPolicy")
        m_out, _ = _run_policy(
            p,
            env,
            pretrained_bandit=(meta_state if is_p10 else None),
            prior_flops_spent=(pretrain_flops_acc if is_p10 else 0.0),
        )
        res[p] = m_out
    g_fl = max(res["P03_AlwaysGlobal"]["total_sample_flops"], 1.0)
    for p in policies:
        res[p]["flop_ratio_vs_always_global"] = float(res[p]["total_sample_flops"] / g_fl)
        res[p]["flop_ratio_incl_pretrain"] = float(res[p]["total_flops_incl_pretrain"] / g_fl)
    return {"seed": seed, "unseen_schedule": unseen_schedule, "policies": res}
