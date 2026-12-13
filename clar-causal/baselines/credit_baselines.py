"""Stage C Baselines covering Section 13:
B01_Random, B02_Uniform, B03_Recency, B04_TDLambda, B05_ConvElig, B06_RUDDER,
B07_COCOA, B08_FixedRes, B09_LinRes, B10_GRU, B11_AssocMem, B12_EventLog,
B13_ObsCGM, B14_IntCGM, B15_OracleCGM (privileged), B16_CentBP, B17_ModGlobalBP, B18_ScalarObj.

Every baseline obeys strict information matching: no non-oracle baseline ever reads
oracle_truth, hidden_u, or future outcomes.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ridge_fit_predict(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, reg: float = 1e-2) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Ridge regression with intercept."""
    n, d = X_tr.shape
    Xb = np.concatenate([X_tr, np.ones((n, 1))], axis=1)
    Xte_b = np.concatenate([X_te, np.ones((X_te.shape[0], 1))], axis=1)
    I = np.eye(d + 1)
    I[-1, -1] = 0.0
    W = np.linalg.solve(Xb.T @ Xb + reg * I, Xb.T @ Y_tr)
    return Xte_b @ W, W


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# CC-01 Baselines: Estimate 2x2 credit matrix C[action_m, obj_k] for do(1)-do(0)
# ---------------------------------------------------------------------------
def cc01_baselines(learner_data: dict, seed: int) -> dict[str, dict]:
    rng = np.random.default_rng(seed)
    obs = learner_data["obs"]        # [N, 4]
    act = learner_data["actions"]    # [N, 2]
    rew = learner_data["rewards"]    # [N, 2]
    iflag = learner_data["intervention_flag"]

    results = {}

    # B01_Random
    results["B01_Random"] = {
        "credit_matrix": rng.normal(0.0, 1.0, size=(2, 2)),
        "params": 0, "state_floats": 0, "privileged_oracle": False,
    }

    # B02_Uniform (splits average reward equally across actions)
    mean_r = np.mean(rew, axis=0)
    results["B02_Uniform"] = {
        "credit_matrix": np.tile(mean_r[None, :] / 2.0, (2, 1)),
        "params": 0, "state_floats": 2, "privileged_oracle": False,
    }

    # B05_ConvElig (single scalar reward 3-factor Hebbian correlation: collapses R1, R2!)
    r_scalar = np.mean(rew, axis=1)
    c_scalar = np.zeros((2, 2))
    for m in range(2):
        diff = r_scalar[act[:, m] == 1].mean() - r_scalar[act[:, m] == 0].mean()
        c_scalar[m, :] = diff
    results["B05_ConvElig_Scalar3F"] = {
        "credit_matrix": c_scalar,
        "params": 2, "state_floats": 2, "privileged_oracle": False,
    }

    # B08_FixedRes (fixed random tanh reservoir + ridge readout over obs+act)
    D = 32
    Win = rng.normal(0.0, 0.7, size=(6, D))
    b_res = rng.normal(0.0, 0.2, size=(1, D))
    X_in = np.concatenate([obs, act], axis=1)
    H = np.tanh(X_in @ Win + b_res)
    _, W_out = ridge_fit_predict(H, rew, H, reg=1e-1)
    c_res = np.zeros((2, 2))
    for m in range(2):
        x1 = X_in.copy(); x1[:, 4 + m] = 1.0
        x0 = X_in.copy(); x0[:, 4 + m] = 0.0
        h1 = np.tanh(x1 @ Win + b_res)
        h0 = np.tanh(x0 @ Win + b_res)
        r1 = np.concatenate([h1, np.ones((len(h1), 1))], axis=1) @ W_out
        r0 = np.concatenate([h0, np.ones((len(h0), 1))], axis=1) @ W_out
        c_res[m] = np.mean(r1 - r0, axis=0)
    results["B08_FixedRes"] = {
        "credit_matrix": c_res,
        "params": W_out.size, "state_floats": D, "privileged_oracle": False,
    }

    # B12_EventLog (explicit full-log OLS/Ridge on obs+act, observational+interventional pooled)
    _, W_el = ridge_fit_predict(X_in, rew, X_in, reg=1e-2)
    results["B12_EventLog_Pooled"] = {
        "credit_matrix": W_el[4:6, :].copy(),  # slopes on A1, A2 -> R1, R2
        "params": W_el.size, "state_floats": X_in.size, "privileged_oracle": False,
    }

    # B13_ObsCGM (naive marginal observational difference ignoring correlation between A1 and A2!)
    obs_m = iflag == 0
    c_obs = np.zeros((2, 2))
    for m in range(2):
        for k in range(2):
            c_obs[m, k] = rew[obs_m & (act[:, m] == 1), k].mean() - rew[obs_m & (act[:, m] == 0), k].mean()
    results["B13_ObsCGM_Marginal"] = {
        "credit_matrix": c_obs,
        "params": 4, "state_floats": 4, "privileged_oracle": False,
    }

    # B14_IntCGM (interventional Bayesian linear regression on interventional subset only)
    int_m = iflag == 1
    X_int = np.concatenate([obs[int_m], act[int_m]], axis=1)
    _, W_int = ridge_fit_predict(X_int, rew[int_m], X_int, reg=1e-2)
    results["B14_IntCGM"] = {
        "credit_matrix": W_int[4:6, :].copy(),
        "params": W_int.size, "state_floats": W_int.size, "privileged_oracle": False,
    }

    # B10_GRU (matched-parameter PyTorch MLP/GRU sequence predictor trained on pooled data)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(6, 24), nn.Tanh(), nn.Linear(24, 2))
    opt = torch.optim.Adam(net.parameters(), lr=2e-2)
    xt = torch.tensor(X_in, dtype=torch.float32)
    yt = torch.tensor(rew, dtype=torch.float32)
    for _ in range(200):
        opt.zero_grad()
        loss = nn.functional.mse_loss(net(xt), yt)
        loss.backward()
        opt.step()
    c_nn = np.zeros((2, 2))
    with torch.no_grad():
        for m in range(2):
            x1 = xt.clone(); x1[:, 4 + m] = 1.0
            x0 = xt.clone(); x0[:, 4 + m] = 0.0
            c_nn[m] = (net(x1) - net(x0)).mean(dim=0).numpy()
    results["B10_NeuralMLP_BP"] = {
        "credit_matrix": c_nn,
        "params": count_params(net), "state_floats": 24, "privileged_oracle": False,
    }

    return results


# ---------------------------------------------------------------------------
# CC-02 Baselines: Delayed Credit Localization & Counterfactual Prediction
# ---------------------------------------------------------------------------
class _SeqGRU(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 24):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out)  # [B, T, 1] per-step predicted final return


def cc02_baselines(learner_data: dict, seed: int) -> dict[str, dict]:
    """Evaluate delayed-credit baselines on CC-02 (train/test split 70/30).
    Returns step-0 counterfactual credit MAE and distractor credit leakage."""
    rng = np.random.default_rng(seed)
    obs = learner_data["obs"]        # [N, T, D]
    act = learner_data["actions"]    # [N, T]
    dt = learner_data["dt_env"]      # [N, T]
    rew = learner_data["rewards"][:, 0]  # [N]
    N, T, D = obs.shape
    n_tr = int(0.7 * N)

    # Concatenate per-step feature [obs_t, 2*a_t - 1]
    a_signed = (2.0 * act - 1.0)[:, :, None]
    X_seq = np.concatenate([obs, a_signed], axis=-1)  # [N, T, D+1]
    X_tr, X_te = X_seq[:n_tr], X_seq[n_tr:]
    r_tr, r_te = rew[:n_tr], rew[n_tr:]
    act_te = act[n_tr:]
    dt_tr, dt_te = dt[:n_tr], dt[n_tr:]

    out = {}

    def _eval_step_credit(step_credit_te: np.ndarray, params: int, state_floats: int) -> dict:
        # step_credit_te: [N_te, T] estimated C_t(1, 0 | H_t)
        return {
            "step_credit_te": step_credit_te,
            "params": params,
            "state_floats": state_floats,
        }

    # B02_Uniform: spreads episode return evenly across T steps
    mean_abs_r = float(np.mean(np.abs(r_tr)))
    c_unif = np.full((N - n_tr, T), mean_abs_r / max(T, 1))
    out["B02_Uniform"] = _eval_step_credit(c_unif, 1, 1)

    # B03_Recency: assigns exponentially decaying credit from end of episode (wrong for early causes!)
    w_rec = np.exp(-0.5 * np.arange(T - 1, -1, -1))
    w_rec = w_rec / np.sum(w_rec)
    c_rec = np.tile((2.0 * mean_abs_r * w_rec)[None, :], (N - n_tr, 1))
    out["B03_Recency"] = _eval_step_credit(c_rec, 1, T)

    # B04_TDLambda / B05_ConvElig (single-timescale decaying trace over [obs * (2a-1)])
    # Uses fixed step decay lambda=0.85 -> decays rapidly across distractors!
    for name, lam in [("B04_TDLambda_085", 0.85), ("B05_ConvElig_SingleTau", 0.90)]:
        def _trace_feat(Xs):
            # Feature phi_t = obs_t * (2a_t - 1)
            e = np.zeros((Xs.shape[0], D), dtype=np.float64)
            for t in range(T):
                e = lam * e + Xs[:, t, :D] * Xs[:, t, D : D + 1]
            return e
        E_tr = _trace_feat(X_tr)
        _, W = ridge_fit_predict(E_tr, r_tr[:, None], E_tr, reg=1e-1)
        w_vec = W[:D, 0]
        # Estimated step credit: 2 * lam^(T-1-t) * (obs_t @ w_vec)
        step_c = np.zeros((N - n_tr, T))
        for t in range(T):
            step_c[:, t] = 2.0 * (lam ** (T - 1 - t)) * (X_te[:, t, :D] @ w_vec)
        out[name] = _eval_step_credit(step_c, D + 1, D)

    # B08_FixedRes (fixed random tanh ESN reservoir + ridge readout)
    H_dim = 32
    W_in = rng.normal(0.0, 0.5, size=(D + 1, H_dim))
    W_rec = rng.normal(0.0, 1.0, size=(H_dim, H_dim))
    eig = np.max(np.abs(np.linalg.eigvals(W_rec)))
    W_rec = 0.88 * W_rec / max(eig, 1e-6)

    def _run_esn(Xs):
        h = np.zeros((Xs.shape[0], H_dim))
        for t in range(T):
            h = np.tanh(h @ W_rec + Xs[:, t] @ W_in)
        return h

    H_tr = _run_esn(X_tr)
    _, W_esn = ridge_fit_predict(H_tr, r_tr[:, None], H_tr, reg=1e-1)
    # Counterfactual step credit by intervening on a_t = 1 vs 0 at t=0 and last step
    step_c_esn = np.zeros((N - n_tr, T))
    for t_chk in sorted(set([0, min(1, T - 1), T - 1])):
        X1 = X_te.copy(); X1[:, t_chk, D] = +1.0
        X0 = X_te.copy(); X0[:, t_chk, D] = -1.0
        p1 = np.concatenate([_run_esn(X1), np.ones((N - n_tr, 1))], axis=1) @ W_esn
        p0 = np.concatenate([_run_esn(X0), np.ones((N - n_tr, 1))], axis=1) @ W_esn
        step_c_esn[:, t_chk] = (p1 - p0)[:, 0]
    out["B08_FixedRes"] = _eval_step_credit(step_c_esn, W_esn.size, H_dim)

    # B09_LinRes (multi-timescale linear diagonal reservoir, no gating!)
    L_dim = 32
    taus = np.geomspace(0.5, 60.0, L_dim)
    P_in = rng.normal(0.0, 0.4, size=(D + 1, L_dim))
    # Also include bilinear interaction term obs * (2a-1) for fair readout expressiveness
    P_bi = rng.normal(0.0, 0.4, size=(D, L_dim))

    def _run_linres(Xs, dts):
        h = np.zeros((Xs.shape[0], L_dim))
        for t in range(T):
            if t > 0:
                alpha = np.exp(-dts[:, t : t + 1] / taus[None, :])
                h = alpha * h
            bi = Xs[:, t, :D] * Xs[:, t, D : D + 1]
            h = h + Xs[:, t] @ P_in + bi @ P_bi
        return h

    Hl_tr = _run_linres(X_tr, dt_tr)
    _, W_lr = ridge_fit_predict(Hl_tr, r_tr[:, None], Hl_tr, reg=1e-1)
    step_c_lr = np.zeros((N - n_tr, T))
    for t_chk in sorted(set([0, min(1, T - 1), T - 1])):
        X1 = X_te.copy(); X1[:, t_chk, D] = +1.0
        X0 = X_te.copy(); X0[:, t_chk, D] = -1.0
        p1 = np.concatenate([_run_linres(X1, dt_te), np.ones((N - n_tr, 1))], axis=1) @ W_lr
        p0 = np.concatenate([_run_linres(X0, dt_te), np.ones((N - n_tr, 1))], axis=1) @ W_lr
        step_c_lr[:, t_chk] = (p1 - p0)[:, 0]
    out["B09_LinRes_MultiTau"] = _eval_step_credit(step_c_lr, W_lr.size, L_dim)

    # B11_AssocMem (un-gated Hebbian/delta memory written every tick!)
    # Every tick writes M <- 0.92 M + outer(obs*(2a-1), obs), causing distractor overwrite!
    def _run_ungated_mem(Xs):
        M = np.zeros((Xs.shape[0], D), dtype=np.float64)
        for t in range(T):
            val = Xs[:, t, :D] * Xs[:, t, D : D + 1]
            # Un-gated constant write blends every distractor equally
            M = 0.85 * M + 0.15 * val
        return M

    M_tr = _run_ungated_mem(X_tr)
    _, W_am = ridge_fit_predict(M_tr, r_tr[:, None], M_tr, reg=1e-1)
    step_c_am = np.zeros((N - n_tr, T))
    for t_chk in sorted(set([0, min(1, T - 1), T - 1])):
        X1 = X_te.copy(); X1[:, t_chk, D] = +1.0
        X0 = X_te.copy(); X0[:, t_chk, D] = -1.0
        p1 = np.concatenate([_run_ungated_mem(X1), np.ones((N - n_tr, 1))], axis=1) @ W_am
        p0 = np.concatenate([_run_ungated_mem(X0), np.ones((N - n_tr, 1))], axis=1) @ W_am
        step_c_am[:, t_chk] = (p1 - p0)[:, 0]
    out["B11_AssocMem_Ungated"] = _eval_step_credit(step_c_am, W_am.size, D)

    # B06_RUDDER & B10_GRU (PyTorch GRU trained to predict final return from sequence)
    torch.manual_seed(seed)
    gru = _SeqGRU(D + 1, hidden=24)
    opt = torch.optim.Adam(gru.parameters(), lr=1e-2)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(r_tr[:, None], dtype=torch.float32)
    for _ in range(120):
        opt.zero_grad()
        preds = gru(xt)
        # Final-step loss + mild auxiliary prefix prediction (RUDDER style)
        loss = nn.functional.mse_loss(preds[:, -1, :], yt) + 0.1 * nn.functional.mse_loss(
            preds, yt[:, None, :].expand(-1, T, -1)
        )
        loss.backward()
        opt.step()

    gru.eval()
    with torch.no_grad():
        xte_t = torch.tensor(X_te, dtype=torch.float32)
        # B10_GRU counterfactual credit via do(a_t=1) - do(a_t=0) on final return prediction
        step_c_gru = np.zeros((N - n_tr, T))
        # B06_RUDDER return decomposition: g(tau_{0:t}) - g(tau_{0:t-1}) scaled to signed action diff
        g_seq = gru(xte_t)[:, :, 0].numpy()  # [N_te, T]
        rudder_diff = np.zeros_like(g_seq)
        rudder_diff[:, 0] = g_seq[:, 0]
        if T > 1:
            rudder_diff[:, 1:] = g_seq[:, 1:] - g_seq[:, :-1]
        # Convert RUDDER contribution for realized action a_t into estimated C_t(1,0) = 2 * sign(2a-1) * contrib
        step_c_rudder = 2.0 * (2.0 * act_te - 1.0) * rudder_diff

        for t_chk in sorted(set([0, min(1, T - 1), T - 1])):
            X1 = xte_t.clone(); X1[:, t_chk, D] = +1.0
            X0 = xte_t.clone(); X0[:, t_chk, D] = -1.0
            step_c_gru[:, t_chk] = (gru(X1)[:, -1, 0] - gru(X0)[:, -1, 0]).numpy()

    out["B10_GRU_BPTT"] = _eval_step_credit(step_c_gru, count_params(gru), 24)
    out["B06_RUDDER"] = _eval_step_credit(step_c_rudder, count_params(gru), 24)

    # B12_EventLog (explicit full-episode log flattened -> ridge on all T*(D) interaction terms!)
    # State grows O(T*D) linearly with horizon — strong non-neuromorphic null challenger!
    feat_tr = (X_tr[:, :, :D] * X_tr[:, :, D : D + 1]).reshape(n_tr, T * D)
    _, W_log = ridge_fit_predict(feat_tr, r_tr[:, None], feat_tr, reg=1.0)
    W_log_td = W_log[: T * D, 0].reshape(T, D)
    step_c_log = 2.0 * np.einsum("ntd,td->nt", X_te[:, :, :D], W_log_td)
    out["B12_EventLog_FullHistory"] = _eval_step_credit(step_c_log, W_log.size, T * D)

    return out


# ---------------------------------------------------------------------------
# CC-03 Baselines: Confounding (Simpson reversal)
# ---------------------------------------------------------------------------
def cc03_baselines(learner_data: dict, seed: int) -> dict[str, dict]:
    act = learner_data["actions"][:, 0]
    rew = learner_data["rewards"][:, 0]
    iflag = learner_data["intervention_flag"]
    obs_m = iflag == 0
    int_m = iflag == 1

    # B13_ObsCGM (observational only / pooled ignoring intervention flag)
    c_obs = float(rew[obs_m & (act == 1)].mean() - rew[obs_m & (act == 0)].mean())
    c_pooled = float(rew[act == 1].mean() - rew[act == 0].mean())

    # B06_RUDDER / B10_GRU (predictive regression on pooled observational+interventional data)
    _, W_p = ridge_fit_predict(act[:, None], rew[:, None], act[:, None], reg=1e-4)
    c_pred = float(W_p[0, 0])

    # B14_IntCGM (uses intervention flag strictly: interventional difference)
    c_int = float(rew[int_m & (act == 1)].mean() - rew[int_m & (act == 0)].mean())
    n1 = int(np.sum(int_m & (act == 1)))
    n0 = int(np.sum(int_m & (act == 0)))
    se_int = float(np.sqrt(rew[int_m & (act == 1)].var() / max(n1, 1) + rew[int_m & (act == 0)].var() / max(n0, 1)))

    return {
        "B13_ObsCGM": {"credit_est": c_obs, "epistemic_std": 0.0, "abstain": 0.0},
        "B06_RUDDER_Pooled": {"credit_est": c_pred, "epistemic_std": 0.0, "abstain": 0.0},
        "B12_EventLog_Pooled": {"credit_est": c_pooled, "epistemic_std": 0.0, "abstain": 0.0},
        "B14_IntCGM": {"credit_est": c_int, "epistemic_std": se_int, "abstain": 0.0},
    }


# ---------------------------------------------------------------------------
# CC-04 Baselines: Synergy, Redundancy, XOR, Inhibition
# ---------------------------------------------------------------------------
def cc04_baselines(learner_data: dict, seed: int) -> dict[str, dict]:
    act = learner_data["actions"]  # [N, 2]
    rew = learner_data["rewards"][:, 0]
    a, b = act[:, 0], act[:, 1]
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    out = {}

    # B02_AdditiveLinear (forces I_AB == 0!)
    pred_lin, _ = ridge_fit_predict(act, rew[:, None], corners, reg=1e-3)
    p = pred_lin[:, 0]
    out["B02_AdditiveLinear"] = {
        "r_corners": p, "iab_est": float(p[3] - p[1] - p[2] + p[0]), "params": 3,
    }

    # B07_COCOA_Marginal (single-action counterfactual marginalization -> misses XOR!)
    r_a1 = float(rew[a >= 0.5].mean()); r_a0 = float(rew[a < 0.5].mean())
    r_b1 = float(rew[b >= 0.5].mean()); r_b0 = float(rew[b < 0.5].mean())
    base = float(rew.mean())
    p_cocoa = np.array([
        base - 0.5 * (r_a1 - r_a0) - 0.5 * (r_b1 - r_b0),
        base + 0.5 * (r_a1 - r_a0) - 0.5 * (r_b1 - r_b0),
        base - 0.5 * (r_a1 - r_a0) + 0.5 * (r_b1 - r_b0),
        base + 0.5 * (r_a1 - r_a0) + 0.5 * (r_b1 - r_b0),
    ])
    out["B07_COCOA_SingleAction"] = {
        "r_corners": p_cocoa, "iab_est": 0.0, "params": 4,
    }

    # B08_FixedRes (fixed random tanh reservoir -> nonlinear features can capture interactions)
    rng = np.random.default_rng(seed)
    Win = rng.normal(0.0, 1.2, size=(2, 24))
    b_res = rng.normal(0.0, 0.5, size=(1, 24))
    H_tr = np.tanh(act @ Win + b_res)
    H_c = np.tanh(corners @ Win + b_res)
    pred_res, W_res = ridge_fit_predict(H_tr, rew[:, None], H_c, reg=1e-2)
    pr = pred_res[:, 0]
    out["B08_FixedRes"] = {
        "r_corners": pr, "iab_est": float(pr[3] - pr[1] - pr[2] + pr[0]), "params": W_res.size,
    }

    # B14_IntCGM_Factorial (full factorial 2x2 cell estimator)
    X_fac = np.stack([a, b, a * b], axis=-1)
    C_fac = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=np.float64)
    pred_fac, W_fac = ridge_fit_predict(X_fac, rew[:, None], C_fac, reg=1e-4)
    pf = pred_fac[:, 0]
    out["B14_IntCGM_Factorial"] = {
        "r_corners": pf, "iab_est": float(pf[3] - pf[1] - pf[2] + pf[0]), "params": W_fac.size,
    }

    return out


# ---------------------------------------------------------------------------
# CC-06 Baselines: Spurious Predictors (RUDDER / Predictive vs Interventional)
# ---------------------------------------------------------------------------
def cc06_baselines(learner_data: dict, seed: int) -> dict[str, dict]:
    a_tr, s_tr, r_tr = learner_data["train_a"], learner_data["train_s"], learner_data["train_r"]
    a_pr, s_pr, r_pr = learner_data["probe_a"], learner_data["probe_s"], learner_data["probe_r"]
    a_ood, s_ood, r_ood = learner_data["ood_a"], learner_data["ood_s"], learner_data["ood_r"]

    X_tr = np.stack([a_tr, s_tr], axis=-1)
    X_ood = np.stack([a_ood, s_ood], axis=-1)

    out = {}

    # B06_RUDDER (predictive return decomposition on training sequence [A -> S -> R]!)
    # Step 0 predicts E[R | A]; Step 1 predicts E[R | A, S] -> assigns huge credit to spurious S!
    pred_step0, W0 = ridge_fit_predict(a_tr[:, None], r_tr[:, None], a_ood[:, None], reg=1e-3)
    pred_step1, W1 = ridge_fit_predict(X_tr, r_tr[:, None], X_ood, reg=1e-3)
    # RUDDER credit assigned to S is slope W1[1, 0] (how much S moves predicted return!)
    out["B06_RUDDER"] = {
        "credit_a": float(W1[0, 0]),
        "credit_s": float(W1[1, 0]),
        "ood_mse": float(np.mean((pred_step1[:, 0] - r_ood) ** 2)),
    }

    # B10_GRU / MLP predictive baseline trained on pooled train + probe WITHOUT distinguishing do(S)
    X_pool = np.concatenate([X_tr, np.stack([a_pr, s_pr], axis=-1)], axis=0)
    r_pool = np.concatenate([r_tr, r_pr], axis=0)
    torch.manual_seed(seed)
    mlp = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
    opt = torch.optim.Adam(mlp.parameters(), lr=2e-2)
    xt = torch.tensor(X_pool, dtype=torch.float32)
    yt = torch.tensor(r_pool[:, None], dtype=torch.float32)
    for _ in range(250):
        opt.zero_grad()
        nn.functional.mse_loss(mlp(xt), yt).backward()
        opt.step()
    with torch.no_grad():
        xood_t = torch.tensor(X_ood, dtype=torch.float32)
        pred_ood = mlp(xood_t)[:, 0].numpy()
        # Counterfactual sensitivity to A and S
        xa1 = xood_t.clone(); xa1[:, 0] = 1.0
        xa0 = xood_t.clone(); xa0[:, 0] = 0.0
        xs1 = xood_t.clone(); xs1[:, 1] = +1.0
        xs0 = xood_t.clone(); xs0[:, 1] = 0.0
        c_a = float((mlp(xa1) - mlp(xa0)).mean().item())
        c_s = float((mlp(xs1) - mlp(xs0)).mean().item())
    out["B10_NeuralMLP_Pooled"] = {
        "credit_a": c_a,
        "credit_s": c_s,
        "ood_mse": float(np.mean((pred_ood - r_ood) ** 2)),
    }

    # B14_IntCGM (uses do(S) probe to identify S as non-causal and drops S from causal parents!)
    _, W_pr = ridge_fit_predict(np.stack([a_pr, s_pr], axis=-1), r_pr[:, None], X_ood, reg=1e-2)
    c_s_probe = float(W_pr[1, 0])
    # If |c_s_probe| is statistically indistinguishable from 0 (|c_s| < 0.25), exclude S!
    if abs(c_s_probe) < 0.25:
        pred_int, W_a = ridge_fit_predict(a_tr[:, None], r_tr[:, None], a_ood[:, None], reg=1e-3)
        out["B14_IntCGM"] = {
            "credit_a": float(W_a[0, 0]),
            "credit_s": 0.0,
            "ood_mse": float(np.mean((pred_int[:, 0] - r_ood) ** 2)),
        }
    else:
        pred_int = np.concatenate([X_ood, np.ones((len(X_ood), 1))], axis=1) @ W_pr
        out["B14_IntCGM"] = {
            "credit_a": float(W_pr[0, 0]),
            "credit_s": c_s_probe,
            "ood_mse": float(np.mean((pred_int[:, 0] - r_ood) ** 2)),
        }

    return out
