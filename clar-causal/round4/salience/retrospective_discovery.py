"""CLAR-R4-03: Retrospective Discovery of Previously Unremarkable Consequential Events.

Formally separates:
  - Prospective online salience `S_on(t | H_t)` (strictly F_t-measurable!)
  - Retrospective replay salience `S_ret(t | H_T)` (`T > t`, conditioned on Clue B + outcome R_T!)

Environment (Clue-A + Clue-B Deferred Relevance):
  - Episode length `T = 40`. At a random early step `t_A in [0..14]`, Clue A occurs:
      `obs[t_A] ~ N(0, I_D)` — **100% IDENTICAL marginal distribution to every distractor!**
    NO prospective online estimator at time `t_A` can distinguish `t_A` from distractors
    (theoretical Bayes-optimal online recall == 1/T = 0.025!).
  - Later at step `t_B = T - 1`, Clue B arrives containing a rotated key `k_B = obs[t_A, :4] @ Q_key.T + noise`.
  - Terminal outcome `R_T = (2*a_{t_A} - 1) * (obs[t_A, 4:] @ w_val) + noise`.
  - Thus `t_A` is **prospectively unremarkable** at time `t_A`, yet becomes **retrospectively
    identifiable** once Clue B and `R_T` enter the exact append-only ledger `E_T`!
"""

from __future__ import annotations
import numpy as np
from reference.metrics_r4 import complete_resource_bytes


def run_r403_retrospective_discovery(
    seed: int = 41001,
    n_episodes: int = 480,
    T: int = 40,
    D: int = 8,
    leak_future_to_online_mutation: bool = False,
) -> dict:
    """Compare Online-Only Prospective Salience vs. Retrospective Ledger Reconstruction."""
    rng = np.random.default_rng(seed)
    n_tr = int(0.70 * n_episodes)
    n_te = n_episodes - n_tr

    # Unknown orthogonal key-binding map between Clue B (at t_B = T-1) and Clue A (at t_A)
    q_k, r_k = np.linalg.qr(rng.standard_normal((4, 4)))
    ds = np.sign(np.diag(r_k)); ds[ds == 0] = 1.0
    Q_key = q_k * ds
    w_val = np.array([1.3, -1.0, 0.85, -0.75], dtype=np.float64)

    obs = rng.standard_normal((n_episodes, T, D))
    acts = rng.integers(0, 2, size=(n_episodes, T))
    t_a_gt = rng.integers(0, 15, size=n_episodes)
    rews = np.zeros(n_episodes, dtype=np.float64)
    gt_credit = np.zeros(n_episodes, dtype=np.float64)

    for ep in range(n_episodes):
        ta = int(t_a_gt[ep])
        # Clue A at t_A is PURE N(0, I_D) — literally indistinguishable from distractors at t_A!
        # Clue B at t_B = T-1 binds to Clue A's key subspace (:4) through unknown Q_key!
        obs[ep, T - 1, :4] = obs[ep, ta, :4] @ Q_key.T + rng.normal(0.0, 0.12, size=4)
        obs[ep, T - 1, 4:] = rng.normal(0.0, 0.3, size=4)
        eff = float(obs[ep, ta, 4:] @ w_val)
        gt_credit[ep] = 2.0 * eff
        rews[ep] = (2.0 * acts[ep, ta] - 1.0) * eff + rng.normal(0.0, 0.08)

    # ------------------------------------------------------------------
    # 1. PROSPECTIVE ONLINE SALIENCE S_on(t | H_t) (strictly causal prefix!)
    #    Even with optimal linear/norm scorer on obs[t], t_A is non-identifiable prospectively!
    # ------------------------------------------------------------------
    obs_tr, obs_te = obs[:n_tr], obs[n_tr:]
    acts_tr, acts_te = acts[:n_tr], acts[n_tr:]
    r_tr = rews[:n_tr]; ta_te = t_a_gt[n_tr:]; gt_te = gt_credit[n_tr:]

    if leak_future_to_online_mutation:
        # MUT-R4-02: Cheating online scorer peeks at future Clue B obs[:, T-1, :] using learned
        # cross-covariance (NO ground-truth Q_key — pure future-information leakage only!)
        C_leak = (np.sum(obs_tr[:, :-1, :], axis=1).T @ obs_tr[:, T - 1, :]) / n_tr
        Ul, _, Vtl = np.linalg.svd(C_leak)
        M_leak = Ul[:, :4] @ Vtl[:4, :]
        online_scores_te = -np.sum((obs_te[:, :-1, :] @ M_leak - obs_te[:, T - 1, :][:, None, :]) ** 2, axis=-1)
    else:
        # Strictly causal online scorer: can ONLY inspect obs[t] at time t (zero future Clue B!)
        mu_tr = obs_tr[:, :-1, :].reshape(-1, D).mean(axis=0)
        online_scores_te = np.linalg.norm(obs_te[:, :-1, :] - mu_tr[None, None, :], axis=-1)
    online_pred_t = np.argmax(online_scores_te, axis=1)
    online_recall = float(np.mean(online_pred_t == ta_te))

    # Online-only credit estimator (bounded exponential trace without retrospective ledger query)
    a_s = 2.0 * acts - 1.0
    phi = obs * a_s[:, :, None]
    ages = np.arange(T - 1, -1, -1, dtype=np.float64)
    dec = np.exp(-ages / 6.0); dec /= np.sum(dec)
    tr_feat = np.einsum("t,ntd->nd", dec, phi[:n_tr])
    w_on = np.linalg.solve(tr_feat.T @ tr_feat + 1e-2 * np.eye(D), tr_feat.T @ r_tr)
    c_on = np.array([2.0 * dec[ta_te[i]] * float(obs_te[i, ta_te[i]] @ w_on) for i in range(n_te)])
    online_mae = float(np.mean(np.abs(c_on - gt_te)))

    # ------------------------------------------------------------------
    # 2. RETROSPECTIVE LEDGER RECONSTRUCTION S_ret(t | H_T) (Backward Clue-B + Outcome Replay!)
    #    Learns a GENERAL D x D key-matcher M_key on FULL D-dim observations (NO hardcoded [:, :4]!)
    #    via unsupervised cross-covariance SVD + sign-flip/orthogonal multi-start EM selected
    #    strictly by training outcome MSE (ZERO t_A labels!).
    # ------------------------------------------------------------------
    # General D x D rotation-invariant SVD Procrustes EM (ZERO hardcoded [:, :4] dims or fixed rank!):
    # Works identically even under arbitrary orthogonal rotations of ALL D=8 coordinates!
    sum_prev_tr = np.sum(obs_tr[:, :-1, :], axis=1)        # [n_tr, D]
    C_cross = (sum_prev_tr.T @ obs_tr[:, T - 1, :]) / n_tr  # [D, D]
    U_s, S_s, Vt_s = np.linalg.svd(C_cross)

    def _retro_query(obs_arr: np.ndarray, U_m: np.ndarray, V_m: np.ndarray, inv_temp: float = 4.0) -> np.ndarray:
        """L2-distance matching in learned orthonormal rank-r cross-subspace (zero hardcoded dims, zero norm bias!)."""
        proj_prev = obs_arr[:, :-1, :] @ U_m             # [N, T-1, r]
        proj_b = (obs_arr[:, T - 1, :] @ V_m)[:, None, :]  # [N, 1, r]
        sq_dist = np.sum((proj_prev - proj_b) ** 2, axis=-1)  # [N, T-1]
        sc = -inv_temp * sq_dist
        ex = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
        return ex / np.sum(ex, axis=-1, keepdims=True)

    # Multi-start over candidate ranks r in {3, 4, 5} & sign flips of full-D singular basis
    cand_pairs: list[tuple[int, np.ndarray, np.ndarray]] = []
    for r_cand in (3, 4, 5):
        U0_b = U_s[:, :r_cand]
        V0_b = Vt_s[:r_cand, :].T
        n_flips = min(r_cand, 4)
        for mask in range(1 << (n_flips - 1)):
            signs = np.ones(r_cand, dtype=np.float64)
            for bit in range(n_flips - 1):
                if (mask >> bit) & 1:
                    signs[bit + 1] = -1.0
            cand_pairs.append((r_cand, U0_b * signs[None, :], V0_b))

    best_U, best_V, eff_rank = cand_pairs[0][1], cand_pairs[0][2], cand_pairs[0][0]
    best_tr_mse = float("inf")
    n_em_iters = 7
    for r_cand, U0, V0 in cand_pairs:
        Uc, Vc = U0.copy(), V0.copy()
        for it in range(n_em_iters):
            at_em = _retro_query(obs_tr, Uc, Vc, inv_temp=2.2 + 0.7 * it)
            matched_prev = np.einsum("nt,ntd->nd", at_em, obs_tr[:, :-1, :])
            C_em = (matched_prev.T @ obs_tr[:, T - 1, :]) / n_tr
            Ue, _, Vte = np.linalg.svd(C_em)
            Uc = Ue[:, :r_cand]
            Vc = Vte[:r_cand, :].T
        at_c = _retro_query(obs_tr, Uc, Vc, inv_temp=12.0)
        phi_c = np.einsum("nt,ntd->nd", at_c, phi[:n_tr, :-1, :])
        w_c = np.linalg.solve(phi_c.T @ phi_c + 1e-2 * np.eye(D), phi_c.T @ r_tr)
        tr_mse = float(np.mean((phi_c @ w_c - r_tr) ** 2))
        if tr_mse < best_tr_mse:
            best_tr_mse = tr_mse
            best_U, best_V, eff_rank = Uc, Vc, r_cand

    M_key_hat = best_U @ best_V.T
    at_ret_tr = _retro_query(obs_tr, best_U, best_V, inv_temp=12.0)
    at_ret_te = _retro_query(obs_te, best_U, best_V, inv_temp=12.0)
    retro_recall = float(np.mean(np.argmax(at_ret_te, axis=1) == ta_te))

    # Step C: Retrospective credit attribution over retrieved ledger entries
    ret_phi_tr = np.einsum("nt,ntd->nd", at_ret_tr, phi[:n_tr, :-1, :])
    w_ret = np.linalg.solve(ret_phi_tr.T @ ret_phi_tr + 1e-2 * np.eye(D), ret_phi_tr.T @ r_tr)
    c_ret = np.array([2.0 * at_ret_te[i, ta_te[i]] * float(obs_te[i, ta_te[i]] @ w_ret) for i in range(n_te)])
    retro_mae = float(np.mean(np.abs(c_ret - gt_te)))

    # 3. Oracle Retrospective Bound (knows t_A)
    phi_o = np.array([phi[ep, t_a_gt[ep]] for ep in range(n_tr)])
    w_o = np.linalg.solve(phi_o.T @ phi_o + 1e-2 * np.eye(D), phi_o.T @ r_tr)
    c_o = np.array([2.0 * float(obs_te[i, ta_te[i]] @ w_o) for i in range(n_te)])
    oracle_mae = float(np.mean(np.abs(c_o - gt_te)))

    res_retro_inf = complete_resource_bytes(
        state_arrays=[best_U, best_V, w_ret],
        ledger_arrays=[obs[0], acts[0]],
        optimizer_arrays=[C_cross, ret_phi_tr.T @ ret_phi_tr],
    )
    res_retro_full = complete_resource_bytes(
        state_arrays=[best_U, best_V, w_ret],
        ledger_arrays=[obs[:n_tr], acts[:n_tr]],
        optimizer_arrays=[C_cross, ret_phi_tr.T @ ret_phi_tr],
    )
    res_online = complete_resource_bytes(
        state_arrays=[w_on],
        ledger_arrays=[],
        optimizer_arrays=[tr_feat.T @ tr_feat],
    )
    n_cands = len(cand_pairs)
    replay_flops_full = int(
        n_tr * T * D * D
        + n_cands * (n_em_iters * (n_tr * (T - 1) * D * eff_rank * 2 + D * D * D * 2) + n_tr * D * D + D * D * D)
    )

    return {
        "seed": seed,
        "T": T,
        "chance_recall_full_T": float(1.0 / (T - 1)),
        "chance_recall_window_15": float(1.0 / 15.0),
        "learned_key_rank": eff_rank,
        "online_prospective": {
            "clue_a_recall": online_recall,
            "credit_mae": online_mae,
            "resources": res_online,
            "replay_flops": 0,
        },
        "retrospective_ledger_clar": {
            "clue_a_recall": retro_recall,
            "credit_mae": retro_mae,
            "resources_inference_1ep": res_retro_inf,
            "resources_full_training_ledger": res_retro_full,
            "replay_flops": replay_flops_full,
        },
        "oracle_privileged": {
            "clue_a_recall": 1.0,
            "credit_mae": oracle_mae,
            "privileged_oracle": True,
        },
    }
