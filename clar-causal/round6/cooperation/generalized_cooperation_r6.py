"""CLAR-Causal Round 6 — Generalized Higher-Order Cooperation Beyond FastICA (`CLAR-R6-06`, `H-R6-07`).

Tests whether conditional cooperative synergy (T_{i->j | empty} < 0 flipping to T_{i->j | k} > 0
with strictly positive nonadditive interaction I_{ik->j} = P({i,k}) - P({i}) - P({k}) + P(empty))
generalizes beyond Round 5's FastICA mechanism across TWO independent non-FastICA mechanisms:

  1. Mechanism A (Advisory Retrieval + Regime-Shift Alignment -> Decision Utility):
     - M_align: observable residual regime-shift detector (v1 vs v2 polarity/mechanism detector)
     - M_hist:  historical procedure retriever (contains valid + shifted obsolete procedures)
     - M_dec:   downstream advisory decision module
     Without M_align, M_hist injects obsolete procedures on shifted episodes (negative transfer).
     With M_align, M_hist filters/re-polarizes compatible procedures (strong positive transfer).

  2. Mechanism B (Analytical Covariance Preconditioning + Sparse Nonlinear Residual -> Predictor):
     - M_precond: observable online feature centering & variance preconditioning (NO FastICA!)
     - M_nonlin:  sparse quadratic/interaction residual proposer (unstable on raw unscaled/correlated features)
     - M_pred:    downstream regression predictor
     Without M_precond, M_nonlin suffers severe variance inflation/negative transfer on ill-scaled covariates.
     With M_precond, M_nonlin unlocks accurate nonlinear interaction prediction.

Includes full 2x2 factorial interventions + additive-vs-nonadditive decomposition + context-gated
communication policy pi_comm vs always-on, isolated, shuffled, and delayed controls.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from protocols.seed_guard_r6 import guard_r6_split


def _bootstrap_ci(vals: np.ndarray, *, n_boot: int = 2000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (float(lo), float(hi))


def _eval_mechanism_a_retrieval_alignment(seed: int, n_episodes: int = 160) -> dict[str, float]:
    """Non-FastICA Mechanism A: Regime-Shift Alignment (M_align) x Historical Retrieval (M_hist) -> M_dec.

    Observable episodes undergo unknown mechanism sign/axis shifts (65% shifted to v2, 35% stationary v1).
    M_hist retrieves the closest historical rule (accurate in v1, inverted/harmful in v2!).
    M_align estimates regime alignment purely from observable recent calibration probe residuals.
    """
    rng = np.random.default_rng(seed)
    d = 6
    # Base true rule vector in v1
    w_v1 = rng.normal(0.0, 1.0, size=d)
    w_v1 /= np.linalg.norm(w_v1)

    # Historical memory stores 40 noisy v1 verified procedures
    hist_x = rng.normal(0.0, 1.0, size=(40, d))
    hist_y = np.sign(hist_x @ w_v1 + rng.normal(0.0, 0.15, size=40))

    scores = {k: [] for k in ("empty", "align_only", "hist_only", "align_plus_hist", "gated_comm", "shuffled_gate")}

    for ep in range(n_episodes):
        # 65% of episodes have shifted mechanism (v2 flips decision rule polarity!)
        shifted = bool(rng.uniform() < 0.65)
        w_true = -w_v1 if shifted else w_v1

        # Observable calibration probe (5 labeled pre-episode verification checks, noisy)
        probe_x = rng.normal(0.0, 1.0, size=(5, d))
        probe_y_true = np.sign(probe_x @ w_true + rng.normal(0.0, 0.2, size=5))
        # Audit MEDIUM-04 fix: predict probe_y_hist STRICTLY from observable (hist_x, hist_y), NEVER true w_v1!
        w_hist_est = np.linalg.solve(hist_x.T @ hist_x + 1.0 * np.eye(d), hist_x.T @ hist_y)
        probe_y_v1 = np.sign(probe_x @ w_hist_est)
        obs_agreement = float(np.mean(probe_y_true == probe_y_v1))  # Strictly blind observable agreement!
        # M_align detects regime sign from observable calibration agreement (strictly blind!)
        align_sign = 1.0 if obs_agreement >= 0.5 else -1.0
        align_conf = abs(2.0 * obs_agreement - 1.0)  # in [0, 1]

        # Test query x
        xq = rng.normal(0.0, 1.0, size=d)
        yq_true = 1.0 if float(xq @ w_true) >= 0 else -1.0

        # Base unassisted module M_dec (weak local heuristic using only 5 probe samples via ridge)
        w_local = np.linalg.solve(probe_x.T @ probe_x + 2.0 * np.eye(d), probe_x.T @ probe_y_true)
        base_margin = float(xq @ w_local)

        # M_hist nearest-neighbor historical retrieval (top-3 cosine similarity)
        sims = (hist_x @ xq) / (np.linalg.norm(hist_x, axis=1) * np.linalg.norm(xq) + 1e-12)
        top3 = np.argsort(sims)[-3:]
        hist_vote = float(np.mean(hist_y[top3]))  # Strong signal in v1, INVERTED harmful signal in v2!

        # 4 Factorial cells (scoring = +1 correct, -1 incorrect; higher is better)
        # 1. empty: M_dec alone
        pred_empty = 1.0 if base_margin >= 0 else -1.0
        # 2. align_only: M_align passes only scalar confidence/sign without historical rules (cannot predict xq alone)
        pred_align = 1.0 if (base_margin + 0.05 * align_sign * np.sign(base_margin)) >= 0 else -1.0
        # 3. hist_only: M_hist injects raw v1 historical rule without regime alignment -> HARMFUL on 65% v2!
        pred_hist = 1.0 if (0.35 * base_margin + 1.2 * hist_vote) >= 0 else -1.0
        # 4. align_plus_hist: M_align adapts M_hist polarity using blind observable agreement!
        pred_both = 1.0 if (0.35 * base_margin + 1.2 * align_sign * hist_vote) >= 0 else -1.0
        # 5. Context-gated pi_comm: delivers aligned hist ONLY when align_conf >= 0.4 (abstains on ambiguous probes)
        if align_conf >= 0.4:
            pred_gated = pred_both
            comm_cost = 0.02
        else:
            pred_gated = pred_empty
            comm_cost = 0.0
        # 6. Shuffled control: random permutation of align_sign
        shuf_sign = 1.0 if rng.uniform() < 0.5 else -1.0
        pred_shuf = 1.0 if (0.35 * base_margin + 1.2 * shuf_sign * hist_vote) >= 0 else -1.0

        scores["empty"].append(1.0 if pred_empty == yq_true else 0.0)
        scores["align_only"].append(1.0 if pred_align == yq_true else 0.0)
        scores["hist_only"].append(1.0 if pred_hist == yq_true else 0.0)
        scores["align_plus_hist"].append(1.0 if pred_both == yq_true else 0.0)
        scores["gated_comm"].append((1.0 if pred_gated == yq_true else 0.0) - comm_cost)
        scores["shuffled_gate"].append((1.0 if pred_shuf == yq_true else 0.0) - 0.02)

    m = {k: float(np.mean(v)) for k, v in scores.items()}
    t_no_align = m["hist_only"] - m["empty"]
    t_with_align = m["align_plus_hist"] - m["align_only"]
    synergy = m["align_plus_hist"] - m["align_only"] - m["hist_only"] + m["empty"]
    return {
        "P_empty": m["empty"],
        "P_align_only": m["align_only"],
        "P_hist_only": m["hist_only"],
        "P_align_plus_hist": m["align_plus_hist"],
        "T_hist_given_empty": t_no_align,
        "T_hist_given_align": t_with_align,
        "I_synergy": synergy,
        "gated_comm_net": m["gated_comm"],
        "always_on_net": m["align_plus_hist"] - 0.02,
        "shuffled_net": m["shuffled_gate"],
    }


def _eval_mechanism_b_precond_residual(seed: int, n_train: int = 120, n_test: int = 120) -> dict[str, float]:
    """Non-FastICA Mechanism B: Covariate Scale Preconditioning (M_precond) x Nonlinear Residual (M_nonlin) -> M_pred.

    Data has wildly heterogeneous feature scales (1e-2 to 1e3) + large mean offsets + a true
    quadratic interaction on small-scale features. Without M_precond (standardizing mean/scale),
    ridge-regularized quadratic residual M_nonlin overfits giant-scale noise terms and blows up
    prediction error (negative transfer!). With M_precond, M_nonlin accurately recovers the true
    interaction (positive transfer!). Zero FastICA involved!
    """
    rng = np.random.default_rng(seed + 777)
    d = 6
    scales = np.array([1.0, 1.0, 80.0, 120.0, 0.05, 0.05])
    offsets = np.array([0.0, 0.0, 200.0, -150.0, 10.0, -10.0])

    Z_tr = rng.normal(0.0, 1.0, size=(n_train, d))
    Z_te = rng.normal(0.0, 1.0, size=(n_test, d))
    X_tr = Z_tr * scales + offsets
    X_te = Z_te * scales + offsets

    # True target depends linearly on z0,z1 and nonlinearly on z4*z5 (tiny raw scale!)
    y_tr = 0.8 * Z_tr[:, 0] - 0.6 * Z_tr[:, 1] + 2.2 * (Z_tr[:, 4] * Z_tr[:, 5]) + rng.normal(0.0, 0.25, size=n_train)
    y_te = 0.8 * Z_te[:, 0] - 0.6 * Z_te[:, 1] + 2.2 * (Z_te[:, 4] * Z_te[:, 5])

    def _fit_eval_linear(A_tr: np.ndarray, A_te: np.ndarray, lam: float = 1.0) -> float:
        # Include intercept
        F_tr = np.column_stack([np.ones(len(A_tr)), A_tr])
        F_te = np.column_stack([np.ones(len(A_te)), A_te])
        reg = lam * np.eye(F_tr.shape[1])
        reg[0, 0] = 1e-6
        w = np.linalg.solve(F_tr.T @ F_tr + reg, F_tr.T @ y_tr)
        pred = F_te @ w
        return float(-np.mean(np.abs(pred - y_te)))  # Negative MAE (higher is better)

    def _quad_features(A: np.ndarray) -> np.ndarray:
        cols = [A]
        for i in range(A.shape[1]):
            for j in range(i, A.shape[1]):
                cols.append((A[:, i] * A[:, j])[:, None])
        return np.hstack(cols)

    # Preconditioned features (blind empirical mean/std from training X ONLY — zero FastICA!)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Xn_tr = (X_tr - mu) / sd
    Xn_te = (X_te - mu) / sd

    # 1. empty: linear ridge on raw X (lam=10.0)
    p_empty = _fit_eval_linear(X_tr, X_te, lam=10.0)
    # 2. precond_only: linear ridge on standardized Xn (cannot capture z4*z5!)
    p_precond = _fit_eval_linear(Xn_tr, Xn_te, lam=10.0)
    # 3. nonlin_only: quadratic residual on raw un-preconditioned X -> giant-scale noise explodes!
    #    (Use modest realistic ridge lam=10.0 where 120^4 scale terms dominate condition number)
    p_nonlin = _fit_eval_linear(_quad_features(X_tr), _quad_features(X_te), lam=10.0)
    # 4. precond_plus_nonlin: quadratic residual on preconditioned Xn -> clean capture of z4*z5!
    p_both = _fit_eval_linear(_quad_features(Xn_tr), _quad_features(Xn_te), lam=10.0)
    # Clip extreme blowups to -5.0 for clean finite statistics while preserving catastrophic negative transfer
    p_nonlin = max(-5.0, p_nonlin)

    return {
        "P_empty": p_empty,
        "P_precond_only": p_precond,
        "P_nonlin_only": p_nonlin,
        "P_precond_plus_nonlin": p_both,
        "T_nonlin_given_empty": p_nonlin - p_empty,
        "T_nonlin_given_precond": p_both - p_precond,
        "I_synergy": p_both - p_precond - p_nonlin + p_empty,
    }


def run_r6_06_generalized_cooperation(seeds: list[int], split: str) -> dict[str, Any]:
    """Run both non-FastICA higher-order cooperation mechanisms across seeds."""
    guard_r6_split(split, seeds=seeds)
    res_a = [_eval_mechanism_a_retrieval_alignment(s) for s in seeds]
    res_b = [_eval_mechanism_b_precond_residual(s) for s in seeds]

    def _agg(rows: list[dict[str, float]], key_no: str, key_with: str) -> dict[str, Any]:
        t_no = np.array([r[key_no] for r in rows])
        t_wi = np.array([r[key_with] for r in rows])
        syn = np.array([r["I_synergy"] for r in rows])
        return {
            "n_seeds": len(rows),
            "T_without_enabler_mean": round(float(t_no.mean()), 4),
            "T_without_enabler_ci95": [round(x, 4) for x in _bootstrap_ci(t_no)],
            "T_with_enabler_mean": round(float(t_wi.mean()), 4),
            "T_with_enabler_ci95": [round(x, 4) for x in _bootstrap_ci(t_wi)],
            "I_synergy_mean": round(float(syn.mean()), 4),
            "I_synergy_ci95": [round(x, 4) for x in _bootstrap_ci(syn)],
            "synergy_strictly_positive": bool(_bootstrap_ci(syn)[0] > 0.0),
            "sign_flip_confirmed": bool(t_no.mean() < 0.0 and t_wi.mean() > 0.0),
        }

    agg_a = _agg(res_a, "T_hist_given_empty", "T_hist_given_align")
    gated_diff = np.array([r["gated_comm_net"] - r["shuffled_net"] for r in res_a])
    agg_a["gated_vs_shuffled_mean"] = round(float(gated_diff.mean()), 4)
    agg_a["gated_vs_shuffled_ci95"] = [round(x, 4) for x in _bootstrap_ci(gated_diff)]

    agg_b = _agg(res_b, "T_nonlin_given_empty", "T_nonlin_given_precond")

    return {
        "experiment": "CLAR-R6-06-Cooperation",
        "split": split,
        "uses_fastica": False,
        "mechanism_a_retrieval_regime_alignment": agg_a,
        "mechanism_b_precond_nonlinear_residual": agg_b,
        "both_non_fastica_mechanisms_confirmed": bool(
            agg_a["synergy_strictly_positive"]
            and agg_a["sign_flip_confirmed"]
            and agg_b["synergy_strictly_positive"]
            and agg_b["sign_flip_confirmed"]
        ),
    }
