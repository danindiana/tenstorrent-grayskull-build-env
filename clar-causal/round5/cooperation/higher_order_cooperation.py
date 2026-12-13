"""CLAR-Causal Round 5 — R5-01: Higher-Order Cooperative Interactions & Context-Gated Communication.

Investigates nonadditive causal structure of inter-module cooperation:
    T_{i -> j | S} = P_j(S union {i}) - P_j(S)
    I_{i,k -> j}   = P_j({i, k}) - P_j({i}) - P_j({k}) + P_j(empty)

Mechanisms:
  - M0 (Unmixing / Causal Representation): recovers rotated latent factors z_hat from X = Z A^T.
  - M2 (Sparse Higher-Order Interaction Discovery): extracts pairwise/3-way interactions from inputs.
  - M3 (Structured Credit Estimator): estimates interventional behavioral credit.

Crucial nonadditive phenomenon (discovered in R4, formalized in R5):
  - When M0 is ABSENT, M2 computes quadratic/higher-order products on MIXED observations X = Z A^T,
    creating dense spurious cross-terms that cause overfitting & NEGATIVE transfer T_{M2->M3 | empty} < 0!
  - When M0 is PRESENT and calibrated, M2 operates on unmixed factors Z_hat and recovers the true
    sparse causal interaction z_0 * z_1, creating strong POSITIVE SYNERGY I_{M0, M2 -> M3} > 0!

Communication policies compared (with explicit communication cost c_comm deducted):
  1. isolated (M3 alone)
  2. fixed_M2_only (M2 -> M3 always on, no M0)
  3. fully_connected (M0 + M2 -> M3 always on, even when M0 is degraded/uncalibrated!)
  4. context_gated_pi_comm (g_{M2->M3,t} = 1 iff observable M0 unmixing independence/calibration
                            score exceeds threshold, else suppresses M2->M3!)
  5. shuffled_messages_control (randomly permutes upstream messages across samples)
  6. delayed_messages_control (delivers stale t-5 upstream messages)
  7. oracle_communication (ground-truth optimal context gate)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from protocols.seed_guard_r5 import guard_seeds
from reference.metrics_r5 import paired_diff_ci, summarize_dist


def _random_orth(rng: np.random.Generator, d: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    s = np.sign(np.diag(r))
    s[s == 0] = 1.0
    return (q * s).astype(np.float64)


def _m0_unmix_blind_ica(
    X_tr: np.ndarray, X_te: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, float]:
    """Strictly blind M0 FastICA unmixing with held-out excess-kurtosis calibration (Audit HIGH-02).

    Receives ZERO regime flag and ZERO ground-truth Q. Fits whitening + FastICA on an
    internal 70% fold of X_tr and measures mean |excess kurtosis| strictly on the held-out
    30% fold so finite-sample overfitting on Gaussian data CANNOT inflate `cal_score`!
    """
    n, d = X_tr.shape
    n_fit = max(d + 4, int(0.70 * n))

    # Center & whiten strictly on 70% fit fold
    mu = np.mean(X_tr[:n_fit], axis=0)
    Xc_fit = X_tr[:n_fit] - mu
    cov = (Xc_fit.T @ Xc_fit) / max(1, Xc_fit.shape[0]) + 1e-6 * np.eye(d)
    ev, V = np.linalg.eigh(cov)
    W_white = V @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-6))) @ V.T
    Xw_fit = Xc_fit @ W_white
    Xw_cal = (X_tr[n_fit:] - mu) @ W_white

    # Blind FastICA (tanh contrast) run identically on EVERY environment
    W = np.eye(d, dtype=np.float64)
    for comp in range(d):
        w = rng.normal(size=d)
        w /= max(float(np.linalg.norm(w)), 1e-9)
        for _ in range(35):
            u = Xw_fit @ w
            g = np.tanh(u)
            gp = 1.0 - g * g
            w_new = np.mean(Xw_fit * g[:, None], axis=0) - np.mean(gp) * w
            for prev in range(comp):
                w_new -= np.dot(w_new, W[prev]) * W[prev]
            norm = float(np.linalg.norm(w_new))
            if norm < 1e-9:
                break
            w_new /= norm
            if abs(abs(np.dot(w_new, w)) - 1.0) < 1e-5:
                w = w_new
                break
            w = w_new
        W[comp] = w

    # Compute calibration score STRICTLY on held-out 30% fold (prevents Gaussian overfitting!)
    Z_cal = Xw_cal @ W.T
    # Standardized excess kurtosis per component on held-out samples
    z_std = np.maximum(np.std(Z_cal, axis=0, keepdims=True), 1e-6)
    Z_cal_n = (Z_cal - np.mean(Z_cal, axis=0, keepdims=True)) / z_std
    kurt_heldout = np.abs(np.mean(Z_cal_n ** 4, axis=0) - 3.0)
    cal_score = float(np.mean(kurt_heldout))

    # Full unmixed projections for downstream M2/M3
    Z_tr_hat = ((X_tr - mu) @ W_white) @ W.T
    Z_te_hat = ((X_te - mu) @ W_white) @ W.T
    return Z_tr_hat, Z_te_hat, cal_score


def _m2_sparse_triple_interactions(
    F_tr: np.ndarray, Y_tr: np.ndarray, F_te: np.ndarray, top_k: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Sparse Walsh-sign 3-way interaction discovery (matches R3/R4 Walsh M2 module).
    Because sign(.) does NOT commute with orthogonal mixing Q, applying Walsh M2
    directly to mixed X without M0 unmixing destroys the interaction and injects
    spurious binary regressors (negative transfer T_{M2->M3|empty} < 0!). Once M0
    unmixes X -> Z_hat, Walsh M2 recovers sign(z_0)*sign(z_1)*sign(z_2) cleanly!"""
    n_tr, d = F_tr.shape
    A = np.concatenate([F_tr, np.ones((n_tr, 1))], axis=1)
    w_lin = np.linalg.solve(A.T @ A + 0.05 * np.eye(d + 1), A.T @ Y_tr)
    resid = Y_tr - A @ w_lin

    S_tr = np.where(F_tr >= 0.0, 1.0, -1.0)
    S_te = np.where(F_te >= 0.0, 1.0, -1.0)
    triples = [(i, j, k) for i in range(d) for j in range(i + 1, d) for k in range(j + 1, d)]
    scores = []
    cols_tr = []
    for i, j, k in triples:
        c = S_tr[:, i] * S_tr[:, j] * S_tr[:, k]
        denom = max(float(np.linalg.norm(c) * np.linalg.norm(resid)), 1e-9)
        scores.append(abs(float(np.dot(c, resid))) / denom)
        cols_tr.append(c)

    best_idx = np.argsort(scores)[::-1][:top_k]
    out_tr = np.column_stack([cols_tr[idx] for idx in best_idx])
    out_te = np.column_stack(
        [
            S_te[:, triples[idx][0]] * S_te[:, triples[idx][1]] * S_te[:, triples[idx][2]]
            for idx in best_idx
        ]
    )
    return out_tr, out_te


def _fit_m3_credit_score(
    F_tr: np.ndarray,
    Y_tr: np.ndarray,
    F_te: np.ndarray,
    Y_te: np.ndarray,
    *,
    comm_cost: float = 0.0,
) -> float:
    """Fit M3 ridge credit estimator and return higher-is-better score = -MAE - comm_cost."""
    p = F_tr.shape[1]
    X_tr_a = np.concatenate([F_tr, np.ones((F_tr.shape[0], 1))], axis=1)
    X_te_a = np.concatenate([F_te, np.ones((F_te.shape[0], 1))], axis=1)
    reg = 0.08 * np.eye(p + 1)
    reg[-1, -1] = 1e-6
    w = np.linalg.solve(X_tr_a.T @ X_tr_a + reg, X_tr_a.T @ Y_tr)
    pred = X_te_a @ w
    mae = float(np.mean(np.abs(pred - Y_te)))
    return float(-mae - comm_cost)


def evaluate_cooperation_single_seed(
    seed: int,
    *,
    shuffle_messages_mutation: bool = False,
) -> dict[str, Any]:
    """Evaluate 2x2 factorial {M0, M2} -> M3 AND context-gated communication across mixed contexts."""
    rng = np.random.default_rng(seed)
    d = 6
    n_tr, n_te = 140, 140
    Q = _random_orth(rng, d)

    def _sample_env(n: int, non_gaussian: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if non_gaussian:
            Z = rng.choice([-1.0, 1.0], size=(n, d)) + rng.normal(0.0, 0.12, size=(n, d))
        else:
            Z = rng.normal(0.0, 1.0, size=(n, d))
        X = Z @ Q.T
        w_lin = np.array([0.8, -0.6, 0.4, 0.0, 0.0, 0.0], dtype=np.float64)
        # Non-Gaussian identifiable regime: sparse 3-way causal interaction z_0 * z_1 * z_2
        # Gaussian unidentifiable regime: pure linear + noise (M0 unmixing impossible!)
        inter = 1.65 * (Z[:, 0] * Z[:, 1] * Z[:, 2]) if non_gaussian else 0.0
        noise_sd = 0.08 if non_gaussian else 0.35
        Y = Z @ w_lin + inter + rng.normal(0.0, noise_sd, size=n)
        return Z, X, Y

    # --- PART 1: Exact 2x2 Factorial on Identifiable Non-Gaussian Regime (strictly blind M0!) ---
    _, X_tr, Y_tr = _sample_env(220, non_gaussian=True)
    _, X_te, Y_te = _sample_env(n_te, non_gaussian=True)
    Zhat_tr, Zhat_te, cal_ng = _m0_unmix_blind_ica(X_tr, X_te, rng)

    if shuffle_messages_mutation:
        perm_tr = rng.permutation(len(Zhat_tr))
        perm_te = rng.permutation(len(Zhat_te))
        Zhat_tr = Zhat_tr[perm_tr]
        Zhat_te = Zhat_te[perm_te]

    n_sub = 28
    # P_3(empty): M3 alone on raw mixed X
    p_empty = _fit_m3_credit_score(X_tr[:n_sub], Y_tr[:n_sub], X_te, Y_te)
    # P_3({M0}): M0 unmixing -> M3 linear only
    p_m0 = _fit_m3_credit_score(Zhat_tr[:n_sub], Y_tr[:n_sub], Zhat_te, Y_te)
    # P_3({M2}): M2 emits top-14 Walsh triples on RAW MIXED X (without M0!) -> spurious overfitting!
    M2_raw_tr, M2_raw_te = _m2_sparse_triple_interactions(X_tr[:n_sub], Y_tr[:n_sub], X_te, top_k=14)
    p_m2 = _fit_m3_credit_score(
        np.concatenate([X_tr[:n_sub], M2_raw_tr], axis=1),
        Y_tr[:n_sub],
        np.concatenate([X_te, M2_raw_te], axis=1),
        Y_te,
    )
    # P_3({M0, M2}): M2 emits top-14 Walsh triples on UNMIXED Z_hat -> cleanly discovers z_0*z_1*z_2!
    M2_unmix_tr, M2_unmix_te = _m2_sparse_triple_interactions(
        Zhat_tr[:n_sub], Y_tr[:n_sub], Zhat_te, top_k=14
    )
    p_m0_m2 = _fit_m3_credit_score(
        np.concatenate([Zhat_tr[:n_sub], M2_unmix_tr], axis=1),
        Y_tr[:n_sub],
        np.concatenate([Zhat_te, M2_unmix_te], axis=1),
        Y_te,
    )

    t_m2_given_empty = p_m2 - p_empty
    t_m2_given_m0 = p_m0_m2 - p_m0
    t_m0_given_empty = p_m0 - p_empty
    interaction_i = p_m0_m2 - p_m0 - p_m2 + p_empty

    # --- PART 2: Context-Gated Communication pi_comm across Two Contexts (strictly blind M0!) ---
    _, Xg_tr, Yg_tr = _sample_env(220, non_gaussian=False)
    _, Xg_te, Yg_te = _sample_env(n_te, non_gaussian=False)
    Zhat_g_tr, Zhat_g_te, cal_g = _m0_unmix_blind_ica(Xg_tr, Xg_te, rng)
    M2_g_tr, M2_g_te = _m2_sparse_triple_interactions(
        Zhat_g_tr[:n_sub], Yg_tr[:n_sub], Zhat_g_te, top_k=14
    )

    c_comm = 0.04
    cal_thresh = 0.90

    def _eval_context(F_tr, F_te, M2_tr, M2_te, Ytr, Yte, gate_on: bool, mode: str = "normal") -> float:
        if not gate_on:
            return _fit_m3_credit_score(F_tr[:n_sub], Ytr[:n_sub], F_te, Yte, comm_cost=0.0)
        if mode == "shuffled":
            m2_tr_use = M2_tr[rng.permutation(len(M2_tr))]
            m2_te_use = M2_te[rng.permutation(len(M2_te))]
        elif mode == "delayed":
            m2_tr_use = np.roll(M2_tr, shift=5, axis=0)
            m2_te_use = np.roll(M2_te, shift=5, axis=0)
        else:
            m2_tr_use = M2_tr
            m2_te_use = M2_te
        return _fit_m3_credit_score(
            np.concatenate([F_tr[:n_sub], m2_tr_use], axis=1),
            Ytr[:n_sub],
            np.concatenate([F_te, m2_te_use], axis=1),
            Yte,
            comm_cost=c_comm,
        )

    # Average behavioral score across both contexts (50% calibrated M0, 50% uncalibrated M0)
    policies: dict[str, float] = {}
    policies["isolated"] = 0.5 * (
        _eval_context(X_tr, X_te, M2_raw_tr, M2_raw_te, Y_tr, Y_te, False)
        + _eval_context(Xg_tr, Xg_te, M2_g_tr, M2_g_te, Yg_tr, Yg_te, False)
    )
    policies["fixed_m2_without_m0"] = 0.5 * (
        _eval_context(X_tr, X_te, M2_raw_tr, M2_raw_te, Y_tr, Y_te, True)
        + _eval_context(Xg_tr, Xg_te, M2_g_tr, M2_g_te, Yg_tr, Yg_te, True)
    )
    policies["fully_connected"] = 0.5 * (
        _eval_context(Zhat_tr, Zhat_te, M2_unmix_tr, M2_unmix_te, Y_tr, Y_te, True)
        + _eval_context(Zhat_g_tr, Zhat_g_te, M2_g_tr, M2_g_te, Yg_tr, Yg_te, True)
    )
    policies["context_gated_pi_comm"] = 0.5 * (
        _eval_context(Zhat_tr, Zhat_te, M2_unmix_tr, M2_unmix_te, Y_tr, Y_te, cal_ng > cal_thresh)
        + _eval_context(Zhat_g_tr, Zhat_g_te, M2_g_tr, M2_g_te, Yg_tr, Yg_te, cal_g > cal_thresh)
    )
    policies["shuffled_messages"] = 0.5 * (
        _eval_context(Zhat_tr, Zhat_te, M2_unmix_tr, M2_unmix_te, Y_tr, Y_te, cal_ng > cal_thresh, mode="shuffled")
        + _eval_context(Zhat_g_tr, Zhat_g_te, M2_g_tr, M2_g_te, Yg_tr, Yg_te, cal_g > cal_thresh, mode="shuffled")
    )
    policies["delayed_messages"] = 0.5 * (
        _eval_context(Zhat_tr, Zhat_te, M2_unmix_tr, M2_unmix_te, Y_tr, Y_te, cal_ng > cal_thresh, mode="delayed")
        + _eval_context(Zhat_g_tr, Zhat_g_te, M2_g_tr, M2_g_te, Yg_tr, Yg_te, cal_g > cal_thresh, mode="delayed")
    )
    policies["oracle_comm"] = 0.5 * (
        _eval_context(Zhat_tr, Zhat_te, M2_unmix_tr, M2_unmix_te, Y_tr, Y_te, True)
        + _eval_context(Zhat_g_tr, Zhat_g_te, M2_g_tr, M2_g_te, Yg_tr, Yg_te, False)
    )

    return {
        "P_empty": p_empty,
        "P_M0": p_m0,
        "P_M2": p_m2,
        "P_M0_M2": p_m0_m2,
        "T_M2_to_M3_given_empty": t_m2_given_empty,
        "T_M2_to_M3_given_M0": t_m2_given_m0,
        "T_M0_to_M3_given_empty": t_m0_given_empty,
        "I_M0_M2_to_M3": interaction_i,
        "cal_score_calibrated": cal_ng,
        "cal_score_uncalibrated": cal_g,
        "policies": policies,
    }


def run_r5_01_cooperation(seeds: list[int], split: str) -> dict[str, Any]:
    """Run R5-01 higher-order cooperative interactions across seeds."""
    guarded = guard_seeds(seeds, split)
    t_m2_empty, t_m2_m0, i_synergy = [], [], []
    policy_names = [
        "isolated",
        "fixed_m2_without_m0",
        "fully_connected",
        "context_gated_pi_comm",
        "shuffled_messages",
        "delayed_messages",
        "oracle_comm",
    ]
    pol_scores: dict[str, list[float]] = {p: [] for p in policy_names}

    for s in guarded:
        r = evaluate_cooperation_single_seed(s)
        t_m2_empty.append(r["T_M2_to_M3_given_empty"])
        t_m2_m0.append(r["T_M2_to_M3_given_M0"])
        i_synergy.append(r["I_M0_M2_to_M3"])
        for p in policy_names:
            pol_scores[p].append(r["policies"][p])

    return {
        "experiment": "R5-01",
        "split": split,
        "n_seeds": len(guarded),
        "T_M2_to_M3_given_empty": summarize_dist(t_m2_empty, higher_is_better=True),
        "T_M2_to_M3_given_M0": summarize_dist(t_m2_m0, higher_is_better=True),
        "I_M0_M2_to_M3_synergy": summarize_dist(i_synergy, higher_is_better=True),
        "I_M0_M2_to_M3_ci": paired_diff_ci(i_synergy, [0.0] * len(i_synergy)),
        "policies_score": {
            p: summarize_dist(pol_scores[p], higher_is_better=True) for p in policy_names
        },
        "paired_policy_gains": {
            "gated_vs_fully_connected": paired_diff_ci(
                pol_scores["context_gated_pi_comm"], pol_scores["fully_connected"]
            ),
            "gated_vs_isolated": paired_diff_ci(
                pol_scores["context_gated_pi_comm"], pol_scores["isolated"]
            ),
            "gated_vs_shuffled": paired_diff_ci(
                pol_scores["context_gated_pi_comm"], pol_scores["shuffled_messages"]
            ),
            "gated_vs_delayed": paired_diff_ci(
                pol_scores["context_gated_pi_comm"], pol_scores["delayed_messages"]
            ),
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_r5_01_cooperation(list(range(51001, 51006)), "dev"), indent=2))
