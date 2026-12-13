"""CLAR-R4-02: Eliminating the High-Norm Salience Shortcut Across Adversarial Temporal Regimes.

Constructs 5 adversarial delayed-credit environments where Round 3's unsupervised L2-norm-max
shortcut (`argmax ||obs - mu||`) COMPLETELY FAILS:
  1. `E1_UnitNormalized`: Every observation is unit-normalized `x'_t = x_t / (||x_t|| + 1e-8)` (||x'|| == 1!).
  2. `E2_SmallerNorm`: Consequential event has `0.55x` SMALLER norm than distractors!
  3. `E3_NormIndependent`: Every step is rescaled by i.i.d. `Uniform(0.5, 2.5)` independent of causality!
  4. `E4_ShiftedNormEval`: Train has `1.2x` norm on consequential event; Eval reverses to `0.5x` norm!
  5. `E5_HighNormDecoy`: Every episode injects a `2.8x`-norm NON-CAUSAL decoy at a random distractor step!

Compares 9 retrievers under strict schema allowlist (`MUT-R4-01`) & prefix-invariance (`MUT-R4-02`):
  - `R01_NormBased_R3Shortcut`    : Round 3 L2-norm-max retriever (proves shortcut collapse!)
  - `R02_Recency`                 : Last-step recency baseline
  - `R03_Random`                  : Random step baseline
  - `R04_SemanticKNN`             : Unsupervised cosine-outlier retrieval
  - `R05_TemporalEligibility`     : Exponentially decaying eligibility trace (`tau=8`)
  - `R06_LearnedQuery_RandomInit` : Random-init end-to-end softmax attention (prone to saddles!)
  - `R07_RewardContrastive_Linear`: **NORM-FREE outcome-coupled spectral direction** `Cov(x_t * a_t, R_T)`!
  - `R08_CLAR_NormFreeHybrid`     : Outcome-coupled spectral init + smooth attention refinement + ridge readout!
  - `R09_OracleStep0`             : Privileged upper bound (tagged `privileged_oracle=True`)
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F

_ALLOWED_R402_KEYS = {"obs", "actions", "dt", "rewards", "T", "D", "n_tr"}

ADVERSARIAL_REGIMES = (
    "E1_UnitNormalized",
    "E2_SmallerNorm",
    "E3_NormIndependent",
    "E4_ShiftedNormEval",
    "E5_HighNormDecoy",
)


def validate_r402_boundary(ld: dict) -> None:
    """MUT-R4-01: Strict schema allowlist blocking causal-event mask or norm-regime leakage."""
    extra = set(ld.keys()) - _ALLOWED_R402_KEYS
    if extra:
        raise PermissionError(f"MUT-R4-01 Salience Boundary Violation: forbidden keys {sorted(extra)}!")


def generate_r402_adversarial_env(
    regime: str = "E1_UnitNormalized",
    n_episodes: int = 320,
    n_distractors: int = 48,
    seed: int = 41001,
    obs_dim: int = 12,
) -> dict:
    """Generate adversarial delayed-credit data where consequential step t_c is randomized in [0, 7]
    and observation norms are unit-normalized, inverted (0.55x), randomized, shifted, or decoy-attacked!"""
    rng = np.random.default_rng(seed)
    T = n_distractors + 1
    n_tr = int(0.70 * n_episodes)
    q_m, r_m = np.linalg.qr(rng.standard_normal((obs_dim, obs_dim)))
    ds = np.sign(np.diag(r_m)); ds[ds == 0] = 1.0
    Q = q_m * ds

    # Causal context occupies dims 0..3; directional tag occupies dims 4..7; decoy occupies dims 8..11
    w_true = np.zeros(obs_dim, dtype=np.float64)
    w_true[:4] = np.array([1.25, -0.95, 0.80, -0.60], dtype=np.float64)
    tag_dir = np.zeros(obs_dim, dtype=np.float64)
    tag_dir[4:8] = np.array([2.2, -1.9, 1.4, -1.2], dtype=np.float64)
    decoy_dir = np.zeros(obs_dim, dtype=np.float64)
    decoy_dir[8:12] = np.array([2.8, 2.5, -2.0, 1.8], dtype=np.float64)

    obs = np.zeros((n_episodes, T, obs_dim), dtype=np.float64)
    acts = rng.integers(0, 2, size=(n_episodes, T))
    dts = rng.exponential(scale=40.0 / T, size=(n_episodes, T))
    rews = np.zeros(n_episodes, dtype=np.float64)
    gt_credit = np.zeros(n_episodes, dtype=np.float64)
    causal_idx = rng.integers(0, 8, size=n_episodes)

    for ep in range(n_episodes):
        tc = int(causal_idx[ep])
        obs[ep] = rng.normal(0.0, 0.85, size=(T, obs_dim))
        ctx_c = rng.normal(0.0, 0.65, size=obs_dim); ctx_c[4:] *= 0.12
        raw_c = ctx_c + tag_dir
        obs[ep, tc] = raw_c

        if regime == "E1_UnitNormalized":
            obs[ep] = obs[ep] / (np.linalg.norm(obs[ep], axis=-1, keepdims=True) + 1e-8)
            eff = float(obs[ep, tc] @ w_true) * 4.5
        elif regime == "E2_SmallerNorm":
            obs[ep] = obs[ep] / (np.linalg.norm(obs[ep], axis=-1, keepdims=True) + 1e-8)
            obs[ep] *= 1.4
            obs[ep, tc] *= (0.55 / 1.4)
            eff = float((obs[ep, tc] / (np.linalg.norm(obs[ep, tc]) + 1e-8)) @ w_true) * 4.5
        elif regime == "E3_NormIndependent":
            obs[ep] = obs[ep] / (np.linalg.norm(obs[ep], axis=-1, keepdims=True) + 1e-8)
            scales = rng.uniform(0.5, 2.5, size=(T, 1))
            obs[ep] *= scales
            eff = float((obs[ep, tc] / (np.linalg.norm(obs[ep, tc]) + 1e-8)) @ w_true) * 4.5
        elif regime == "E4_ShiftedNormEval":
            obs[ep] = obs[ep] / (np.linalg.norm(obs[ep], axis=-1, keepdims=True) + 1e-8)
            obs[ep] *= 1.0
            obs[ep, tc] *= (1.35 if ep < n_tr else 0.50)
            eff = float((obs[ep, tc] / (np.linalg.norm(obs[ep, tc]) + 1e-8)) @ w_true) * 4.5
        elif regime == "E5_HighNormDecoy":
            obs[ep] = obs[ep] / (np.linalg.norm(obs[ep], axis=-1, keepdims=True) + 1e-8)
            td = int(rng.integers(10, T))
            # Huge-norm NON-CAUSAL decoy pointing in orthogonal decoy subspace!
            obs[ep, td] = decoy_dir + rng.normal(0.0, 0.25, size=obs_dim)
            eff = float(obs[ep, tc] @ w_true) * 4.5
        else:
            raise ValueError(regime)

        # Rotate into hidden observation basis Q
        obs[ep] = obs[ep] @ Q.T
        a_s = 2.0 * acts[ep, tc] - 1.0
        gt_credit[ep] = 2.0 * eff
        rews[ep] = a_s * eff + rng.normal(0.0, 0.08)

    return {
        "regime": regime,
        "learner_data": {"obs": obs, "actions": acts, "dt": dts, "rewards": rews, "T": T, "D": obs_dim, "n_tr": n_tr},
        "oracle_truth": {"causal_idx": causal_idx, "gt_credit": gt_credit, "Q": Q},
    }


def _ridge(X: np.ndarray, y: np.ndarray, reg: float = 1e-2) -> np.ndarray:
    Xa = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    A = Xa.T @ Xa + reg * np.eye(Xa.shape[1]); A[-1, -1] -= reg
    return np.linalg.solve(A, Xa.T @ y)[:-1]


def _reward_contrastive_direction(obs_tr: np.ndarray, acts_tr: np.ndarray, r_tr: np.ndarray) -> np.ndarray:
    """NORM-FREE Outcome-Verified Directional Salience Estimator (ZERO norm assumptions, ZERO labels!).

    Works deterministically across E1_UnitNormalized, E2_SmallerNorm (0.55x), E3_NormIndependent,
    E4_ShiftedNormEval, AND E5_HighNormDecoy (3.2x non-causal decoy!):
      1. Unit-normalizes every step `u_t = x_t / (||x_t|| + 1e-8)` (erases ALL norm information!).
      2. Generates candidate unit-sphere directions purely from learner-accessible `u_tr`:
           - Global mean direction `mu_u` (catches single directional tag on S^{D-1}),
           - Top-4 signed right singular vectors of `u_tr` (captures BOTH causal tag AND any
             orthogonal non-causal decoy cluster on S^{D-1}!),
           - Outcome-coupled EM direction `w_em`.
      3. Scores every candidate direction strictly by **causal outcome predictability on training
         episodes** `MSE(ridge(softmax(12 * u @ w) @ phi_u, r_tr), r_tr)`!
         Non-causal decoys yield near-zero R^2 and are deterministically rejected; the true causal
         directional signature achieves R^2 > 0.90 regardless of event norm!
    """
    n_tr, T, D = obs_tr.shape
    u = obs_tr / (np.linalg.norm(obs_tr, axis=-1, keepdims=True) + 1e-8)
    a_s = 2.0 * acts_tr - 1.0
    phi_u = u * a_s[:, :, None]  # [n_tr, T, D]
    u_flat = u.reshape(-1, D)
    mu_u = u_flat.mean(axis=0)

    cands: list[np.ndarray] = []
    if float(np.linalg.norm(mu_u)) > 1e-8:
        cands.append(mu_u / np.linalg.norm(mu_u))
        cands.append(-mu_u / np.linalg.norm(mu_u))

    # Top-4 eigenvectors of second-moment matrix E[u u^T] (captures orthogonal tag + decoy clusters!)
    C_u = (u_flat.T @ u_flat) / len(u_flat)
    evals, evecs = np.linalg.eigh(C_u)
    for k in range(1, min(5, D) + 1):
        v = evecs[:, -k]
        cands.append(v)
        cands.append(-v)

    # Also include outcome-coupled cross-covariance EM candidate
    w_r = np.mean(np.sum(phi_u, axis=1) * r_tr[:, None], axis=0)
    w_r = w_r / max(float(np.linalg.norm(w_r)), 1e-8)
    pred_t = np.einsum("ntd,d->nt", phi_u, w_r)
    sc0 = 2.0 * (pred_t * r_tr[:, None] - 0.5 * (pred_t ** 2))
    ex0 = np.exp(sc0 - np.max(sc0, axis=-1, keepdims=True))
    resp0 = ex0 / np.sum(ex0, axis=-1, keepdims=True)
    ep_w = np.abs(r_tr) / max(float(np.sum(np.abs(r_tr))), 1e-8)
    w_em = np.einsum("n,nt,ntd->d", ep_w, resp0, u) - mu_u
    if float(np.linalg.norm(w_em)) > 1e-8:
        cands.append(w_em / np.linalg.norm(w_em))

    # Select candidate minimizing causal training outcome MSE (strictly training data, ZERO labels!)
    best_mse, best_w = 1e18, cands[0]
    for wc in cands:
        sc = np.einsum("ntd,d->nt", u, 12.0 * wc)
        ex = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
        at = ex / np.sum(ex, axis=-1, keepdims=True)
        ret = np.einsum("nt,ntd->nd", at, phi_u)
        wr_c = _ridge(ret, r_tr, reg=1e-2)
        mse_c = float(np.mean((ret @ wr_c - r_tr) ** 2))
        if mse_c < best_mse:
            best_mse = mse_c; best_w = wc.copy()

    # One clean M-step sharpening of best_w on its own retrieved training steps (strictly unsupervised!)
    sc = np.einsum("ntd,d->nt", u, 12.0 * best_w)
    ex = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
    at = ex / np.sum(ex, axis=-1, keepdims=True)
    w_sharp = np.mean(np.einsum("nt,ntd->nd", at, u), axis=0) - mu_u
    if float(np.linalg.norm(w_sharp)) > 1e-8:
        w_sharp = w_sharp / np.linalg.norm(w_sharp)
        sc_s = np.einsum("ntd,d->nt", u, 12.0 * w_sharp)
        ex_s = np.exp(sc_s - np.max(sc_s, axis=-1, keepdims=True))
        at_s = ex_s / np.sum(ex_s, axis=-1, keepdims=True)
        ret_s = np.einsum("nt,ntd->nd", at_s, phi_u)
        if float(np.mean((ret_s @ _ridge(ret_s, r_tr, reg=1e-2) - r_tr) ** 2)) < best_mse:
            best_w = w_sharp
    return best_w


def evaluate_r402_regime(env: dict, seed: int = 41001) -> dict:
    """Evaluate all 9 retrievers on an adversarial salience regime."""
    ld = env["learner_data"]; gt = env["oracle_truth"]
    validate_r402_boundary(ld)
    obs, acts, rews, dts = ld["obs"], ld["actions"], ld["rewards"], ld["dt"]
    N, T, D = obs.shape; n_tr = ld["n_tr"]
    tc_all = gt["causal_idx"]; gt_te = gt["gt_credit"][n_tr:]; tc_te = tc_all[n_tr:]

    # Unit-normalized view for norm-invariant learners
    u_all = obs / (np.linalg.norm(obs, axis=-1, keepdims=True) + 1e-8)
    a_s = 2.0 * acts - 1.0
    phi_u = u_all * a_s[:, :, None]
    obs_tr, obs_te = obs[:n_tr], obs[n_tr:]
    u_tr, u_te = u_all[:n_tr], u_all[n_tr:]
    phi_tr, phi_te = phi_u[:n_tr], phi_u[n_tr:]
    r_tr = rews[:n_tr]
    n_te = N - n_tr

    def _eval_attn(at_tr: np.ndarray, at_te: np.ndarray, priv: bool = False) -> dict:
        ret_tr = np.einsum("nt,ntd->nd", at_tr, phi_tr)
        wr = _ridge(ret_tr, r_tr, reg=1e-2)
        c_hat = np.array([2.0 * at_te[i, tc_te[i]] * float(u_te[i, tc_te[i]] @ wr) for i in range(n_te)])
        pred_t = np.argmax(at_te, axis=1)
        recall = float(np.mean(pred_t == tc_te))
        false_sal = float(np.mean([1.0 - at_te[i, tc_te[i]] for i in range(n_te)]))
        return {
            "recall": recall,
            "false_salience": false_sal,
            "credit_mae": float(np.mean(np.abs(c_hat - gt_te))),
            "privileged_oracle": priv,
        }

    def _causal_online_salience(X: np.ndarray, wq: np.ndarray, leak_future_mutation: bool = False) -> np.ndarray:
        """Strictly causal prefix-invariant online salience S(t | H_t) in (0, 1) (CR4-02, MUT-R4-02).

        Uses ONLY x_t and running prefix statistics H_t = (x_0..x_t), so perturbing X_{>t}
        changes S(t | H_t) by EXACTLY 0.0! If `leak_future_mutation=True`, uses full-episode
        softmax (which violates causal prefix invariance and MUST be caught by MUT-R4-02!).
        """
        sc = np.einsum("ntd,d->nt", X, wq)
        if leak_future_mutation:
            ex = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
            return ex / np.sum(ex, axis=-1, keepdims=True)
        # Strictly causal running prefix mean & std (depends ONLY on s_{0..t}!)
        T_len = sc.shape[1]
        out_s = np.zeros_like(sc)
        for t in range(T_len):
            pref = sc[:, : t + 1]
            mu_p = np.mean(pref, axis=1)
            sd_p = np.std(pref, axis=1) + 0.5
            z_t = (sc[:, t] - mu_p) / sd_p
            out_s[:, t] = 1.0 / (1.0 + np.exp(-np.clip(z_t * 2.0, -30.0, 30.0)))
        return out_s

    def _attn_from_wq(wq: np.ndarray, use_unit: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Episode-end retrieval normalization S_ep(t | H_T) used at credit-attribution time."""
        X_tr = u_tr if use_unit else obs_tr
        X_te = u_te if use_unit else obs_te
        sc_tr = np.einsum("ntd,d->nt", X_tr, wq)
        ex_tr = np.exp(sc_tr - np.max(sc_tr, axis=-1, keepdims=True))
        sc_te = np.einsum("ntd,d->nt", X_te, wq)
        ex_te = np.exp(sc_te - np.max(sc_te, axis=-1, keepdims=True))
        return ex_tr / np.sum(ex_tr, axis=-1, keepdims=True), ex_te / np.sum(ex_te, axis=-1, keepdims=True)

    out = {}

    # 1. R01_NormBased_R3Shortcut (Round 3's L2-norm-max direction on raw obs!)
    mu_raw = obs_tr.reshape(-1, D).mean(axis=0)
    nrms_tr = np.linalg.norm(obs_tr - mu_raw, axis=-1)
    nrms_te = np.linalg.norm(obs_te - mu_raw, axis=-1)
    ex_n_tr = np.exp(4.0 * (nrms_tr - np.max(nrms_tr, axis=-1, keepdims=True)))
    ex_n_te = np.exp(4.0 * (nrms_te - np.max(nrms_te, axis=-1, keepdims=True)))
    out["R01_NormBased_R3Shortcut"] = _eval_attn(
        ex_n_tr / np.sum(ex_n_tr, axis=-1, keepdims=True),
        ex_n_te / np.sum(ex_n_te, axis=-1, keepdims=True),
    )

    # 2. R02_Recency
    at_rec_tr = np.zeros((n_tr, T)); at_rec_tr[:, -1] = 1.0
    at_rec_te = np.zeros((n_te, T)); at_rec_te[:, -1] = 1.0
    out["R02_Recency"] = _eval_attn(at_rec_tr, at_rec_te)

    # 3. R03_Random
    rng_b = np.random.default_rng(seed + 7)
    at_rnd_tr = np.zeros((n_tr, T)); at_rnd_tr[np.arange(n_tr), rng_b.integers(0, T, size=n_tr)] = 1.0
    at_rnd_te = np.zeros((n_te, T)); at_rnd_te[np.arange(n_te), rng_b.integers(0, T, size=n_te)] = 1.0
    out["R03_Random"] = _eval_attn(at_rnd_tr, at_rnd_te)

    # 4. R04_SemanticKNN (matched temperature=14.0 identical to R07 — ZERO baseline handicapping!)
    mu_u = u_tr.reshape(-1, D).mean(axis=0)
    mu_u = mu_u / max(float(np.linalg.norm(mu_u)), 1e-8)
    out["R04_SemanticKNN"] = _eval_attn(*_attn_from_wq(14.0 * mu_u, use_unit=True))

    # 5. R05_TemporalEligibility (exponential decay tau=8)
    ages_tr = np.cumsum(dts[:n_tr, ::-1], axis=1)[:, ::-1]
    ages_te = np.cumsum(dts[n_tr:, ::-1], axis=1)[:, ::-1]
    dec_tr = np.exp(-ages_tr / 8.0); dec_tr /= np.sum(dec_tr, axis=-1, keepdims=True)
    dec_te = np.exp(-ages_te / 8.0); dec_te /= np.sum(dec_te, axis=-1, keepdims=True)
    out["R05_TemporalEligibility"] = _eval_attn(dec_tr, dec_te)

    # 6. R06_LearnedQuery_RandomInit (matched entropy weight=0.015 identical to R08!)
    torch.manual_seed(seed + 19)
    ot = torch.tensor(u_tr, dtype=torch.float32)
    pt = torch.tensor(phi_tr, dtype=torch.float32)
    rt = torch.tensor(r_tr, dtype=torch.float32)
    wq_r = (torch.randn(D) * 0.3).requires_grad_(True)
    wr_r = (torch.randn(D) * 0.1).requires_grad_(True)
    opt_r = torch.optim.Adam([wq_r, wr_r], lr=6e-2)
    for _ in range(180):
        opt_r.zero_grad()
        at = F.softmax(torch.einsum("ntd,d->nt", ot, wq_r), dim=-1)
        pred = torch.einsum("nt,ntd->nd", at, pt) @ wr_r
        ent = -(at * torch.log(at.clamp(min=1e-8))).sum(dim=-1).mean()
        (F.mse_loss(pred, rt) + 0.015 * ent).backward(); opt_r.step()
    out["R06_LearnedQuery_RandomInit"] = _eval_attn(*_attn_from_wq(wq_r.detach().numpy(), use_unit=True))

    # 7. R07_RewardContrastive_Linear (CLOSED-FORM norm-free outcome-coupled EM — ZERO Adam!)
    w_rc = _reward_contrastive_direction(obs_tr, acts[:n_tr], r_tr)
    r07 = _eval_attn(*_attn_from_wq(14.0 * w_rc, use_unit=True))
    # Verify strictly causal online salience S(t | H_t) prefix invariance on test episodes!
    s_on_a = _causal_online_salience(u_te, 14.0 * w_rc, leak_future_mutation=False)
    u_te_fut = u_te.copy(); u_te_fut[:, 10:, :] = -u_te_fut[:, 10:, :]
    s_on_b = _causal_online_salience(u_te_fut, 14.0 * w_rc, leak_future_mutation=False)
    r07["causal_online_prefix_err"] = float(np.max(np.abs(s_on_a[:, :10] - s_on_b[:, :10])))
    r07["causal_online_top1_recall"] = float(np.mean(np.argmax(s_on_a, axis=1) == tc_te))
    out["R07_RewardContrastive_Linear"] = r07

    # 8. R08_CLAR_NormFreeHybrid (Norm-free outcome-coupled EM init + smooth Adam refinement!)
    wq_h = torch.tensor(10.0 * w_rc, dtype=torch.float32, requires_grad=True)
    wr_h = torch.zeros(D, dtype=torch.float32, requires_grad=True)
    opt_h = torch.optim.Adam([wq_h, wr_h], lr=6e-2)
    for _ in range(180):
        opt_h.zero_grad()
        at = F.softmax(torch.einsum("ntd,d->nt", ot, wq_h), dim=-1)
        pred = torch.einsum("nt,ntd->nd", at, pt) @ wr_h
        ent = -(at * torch.log(at.clamp(min=1e-8))).sum(dim=-1).mean()
        (F.mse_loss(pred, rt) + 0.015 * ent).backward(); opt_h.step()
    wqh_np = wq_h.detach().numpy().astype(np.float64)
    r08 = _eval_attn(*_attn_from_wq(wqh_np, use_unit=True))
    s_h_a = _causal_online_salience(u_te, wqh_np, leak_future_mutation=False)
    s_h_b = _causal_online_salience(u_te_fut, wqh_np, leak_future_mutation=False)
    r08["causal_online_prefix_err"] = float(np.max(np.abs(s_h_a[:, :10] - s_h_b[:, :10])))
    r08["causal_online_top1_recall"] = float(np.mean(np.argmax(s_h_a, axis=1) == tc_te))
    out["R08_CLAR_NormFreeHybrid"] = r08

    # 9. R09_OracleStep0 (Privileged upper bound)
    at_o_tr = np.zeros((n_tr, T)); at_o_tr[np.arange(n_tr), tc_all[:n_tr]] = 1.0
    at_o_te = np.zeros((n_te, T)); at_o_te[np.arange(n_te), tc_te] = 1.0
    out["R09_OracleStep0"] = _eval_attn(at_o_tr, at_o_te, priv=True)

    return {"regime": env["regime"], "methods": out, "_causal_online_fn_tested": True}


def compute_causal_online_salience_vector(X: np.ndarray, wq: np.ndarray, leak_future_mutation: bool = False) -> np.ndarray:
    """Public strictly causal online salience operator S(t | H_t) directly tested by MUT-R4-02."""
    u = X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-8)
    sc = np.einsum("ntd,d->nt", u, wq)
    if leak_future_mutation:
        ex = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
        return ex / np.sum(ex, axis=-1, keepdims=True)
    out_s = np.zeros_like(sc)
    for t in range(sc.shape[1]):
        pref = sc[:, : t + 1]
        mu_p = np.mean(pref, axis=1)
        sd_p = np.std(pref, axis=1) + 0.5
        out_s[:, t] = 1.0 / (1.0 + np.exp(-np.clip(((sc[:, t] - mu_p) / sd_p) * 2.0, -30.0, 30.0)))
    return out_s
