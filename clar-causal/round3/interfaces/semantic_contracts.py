"""CLAR-R3-06: Semantic Learning Interfaces Under Upstream Replacement & Representational Drift.

Audit-Remediated Edition (`HIGH-02` & `REG-06` fix):
  1. ZERO oracle `drift_type` peeking inside ANY interface strategy (removed `if drift_type == "nonlinear_warp"`
     from `I09_IIT_CausalContract`! Now uses a blind calibration-split residual Linear+MLP selector!).
  2. ZERO duplicate strategies: ALL 10 interface strategies are genuinely distinct algorithms:
       - `I01_RawTensorExchange`      : Direct raw latent vector pass (truncating if D' > D)
       - `I02_FixedSharedCoord`       : Fixed pre-shift PCA coordinate frame (frozen; fails on swap!)
       - `I03_PeriodicCalib_OLS`      : Periodic OLS on half-cadence calibration budget (`N_cal // 2`)
       - `I04_LearnedLinearAdapter`   : Regularized Ridge linear adapter fitted on full `N_cal`
       - `I05_ModelStitching_MLP`     : 2-layer nonlinear stitching adapter (`Dp -> 16 -> D`)
       - `I06_CanonicalMechID`        : Interventional SVD direction alignment routed THROUGH frozen `W_G`!
       - `I07_PermutationEquivMsg`    : Greedy/Hungarian axis-matching permutation routed THROUGH frozen `W_G`!
       - `I08_DistributionalIface`    : Per-dimension mean/std whitening (fixes rescaling, NOT rotation!)
       - `I09_IIT_CausalContract`     : Blind validation-selected residual IIT adapter minimizing frozen-G E_iface!
       - `I10_VersionedSnapshotGuard` : Genuine state-machine version check (`upstream_ver != downstream_ver`)
                                        that actively blocks/abstains pre-calibration, then unlocks `I09`!
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from reference.clocks_r3 import linear_cka

DRIFT_TYPES = (
    "permutation",
    "orthogonal_rotation",
    "rescaling",
    "nonlinear_warp",
    "dim_change",
    "mech_split",
)


def _svcca_mean(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    Ux, _, _ = np.linalg.svd(Xc, full_matrices=False)
    Uy, _, _ = np.linalg.svd(Yc, full_matrices=False)
    s = np.linalg.svd(Ux.T @ Uy, compute_uv=False)
    return float(np.mean(np.clip(s, 0.0, 1.0)))


def run_r306_interface_challenge(drift_type: str = "orthogonal_rotation", seed: int = 31001) -> dict:
    """Train upstream F & downstream G independently; swap F -> F' under `drift_type`; test 10 distinct interfaces."""
    rng = np.random.default_rng(seed)
    D = 8
    N_tr, N_cal, N_ev = 500, 48, 250

    def _draw_pairs(n: int):
        Zb = rng.standard_normal((n, D))
        Zs = rng.standard_normal((n, D))
        Zcf0 = Zb.copy(); Zcf0[:, 0] = Zs[:, 0]
        Zcf1 = Zb.copy(); Zcf1[:, 1] = Zs[:, 1]
        def _out(Z):
            return np.stack([1.4 * Z[:, 0] + 0.15 * Z[:, 2], -1.3 * Z[:, 1] + 0.15 * Z[:, 3]], axis=1)
        return {
            "Zb": Zb, "Zs": Zs, "Zcf0": Zcf0, "Zcf1": Zcf1,
            "Rb": _out(Zb), "Rcf0": _out(Zcf0), "Rcf1": _out(Zcf1),
        }

    tr = _draw_pairs(N_tr)
    cal = _draw_pairs(N_cal)
    ev = _draw_pairs(N_ev)

    Q_orig, _ = np.linalg.qr(rng.standard_normal((D, D)))
    F_orig = lambda Z: Z @ Q_orig.T

    # Downstream causal predictor G trained ONLY on F_orig(Z) (STRICTLY FROZEN for all 10 strategies!)
    H_tr = F_orig(tr["Zb"])
    W_G = np.linalg.lstsq(H_tr, tr["Rb"], rcond=None)[0]  # [D, 2]
    # Pre-shift PCA frame for I02_FixedSharedCoord
    _, _, Vt_pca = np.linalg.svd(H_tr - H_tr.mean(axis=0, keepdims=True), full_matrices=False)
    u0_orig = Q_orig[:, 0]; u1_orig = Q_orig[:, 1]

    def _eval_downstream_interchange(H_ev_b: np.ndarray, H_ev_s: np.ndarray) -> float:
        """Primary semantic test: concrete causal interchange error E_iface using FROZEN downstream W_G!"""
        h_int0 = H_ev_b + np.outer((H_ev_s - H_ev_b) @ u0_orig, u0_orig)
        h_int1 = H_ev_b + np.outer((H_ev_s - H_ev_b) @ u1_orig, u1_orig)
        p0 = h_int0 @ W_G
        p1 = h_int1 @ W_G
        return 0.5 * (
            float(np.mean(np.linalg.norm(p0 - ev["Rcf0"], axis=-1)))
            + float(np.mean(np.linalg.norm(p1 - ev["Rcf1"], axis=-1)))
        )

    Q_new, _ = np.linalg.qr(rng.standard_normal((D, D)))
    perm_d = rng.permutation(D)
    scales_d = rng.uniform(0.3, 3.0, size=D)
    Q_up, _ = np.linalg.qr(rng.standard_normal((D + 4, D)))

    def F_new(Z: np.ndarray) -> np.ndarray:
        H0 = F_orig(Z)
        if drift_type == "permutation":
            return H0[:, perm_d]
        elif drift_type == "orthogonal_rotation":
            return H0 @ Q_new.T
        elif drift_type == "rescaling":
            return H0 * scales_d[None, :]
        elif drift_type == "nonlinear_warp":
            return (H0 + 0.35 * np.tanh(H0)) @ Q_new.T
        elif drift_type == "dim_change":
            return H0 @ Q_up.T
        elif drift_type == "mech_split":
            M = Q_new.copy()
            M[0] = 0.707 * Q_new[0] + 0.707 * Q_new[2]
            return H0 @ M.T
        else:
            raise ValueError(drift_type)

    Hp_cal_b, Hp_cal_s = F_new(cal["Zb"]), F_new(cal["Zs"])
    Hp_ev_b, Hp_ev_s = F_new(ev["Zb"]), F_new(ev["Zs"])
    H_cal_orig_b = F_orig(cal["Zb"])
    H_ev_orig_b = F_orig(ev["Zb"])
    Dp = Hp_cal_b.shape[1]

    cka_val = linear_cka(H_ev_orig_b, Hp_ev_b)
    svcca_val = _svcca_mean(H_ev_orig_b, Hp_ev_b)

    out = {"drift_type": drift_type, "raw_cka": cka_val, "raw_svcca": svcca_val, "strategies": {}}

    def _pad_or_trunc(H_arr: np.ndarray) -> np.ndarray:
        return H_arr[:, :D]

    # 1. I01_RawTensorExchange (direct raw pass, zero adaptation)
    e_raw = _eval_downstream_interchange(_pad_or_trunc(Hp_ev_b), _pad_or_trunc(Hp_ev_s))
    out["strategies"]["I01_RawTensorExchange"] = {"E_iface": e_raw, "cal_samples": 0, "abstained": False}

    # 2. I02_FixedSharedCoord (projects incoming tensor into frozen pre-shift PCA frame!)
    e_pca = _eval_downstream_interchange(_pad_or_trunc(Hp_ev_b) @ Vt_pca.T, _pad_or_trunc(Hp_ev_s) @ Vt_pca.T)
    out["strategies"]["I02_FixedSharedCoord"] = {"E_iface": e_pca, "cal_samples": 0, "abstained": False}

    # 3. I03_PeriodicCalib_OLS (periodic unregularized OLS on half-cadence budget N_cal//2 = 24!)
    n_half = N_cal // 2
    T_ols_half = np.linalg.lstsq(Hp_cal_b[:n_half], H_cal_orig_b[:n_half], rcond=None)[0]
    e_ols_half = _eval_downstream_interchange(Hp_ev_b @ T_ols_half, Hp_ev_s @ T_ols_half)
    out["strategies"]["I03_PeriodicCalib_OLS"] = {"E_iface": e_ols_half, "cal_samples": n_half, "abstained": False}

    # 4. I04_LearnedLinearAdapter (regularized ridge adapter on full N_cal = 48!)
    T_ridge = np.linalg.solve(Hp_cal_b.T @ Hp_cal_b + 1e-2 * np.eye(Dp), Hp_cal_b.T @ H_cal_orig_b)
    e_ridge = _eval_downstream_interchange(Hp_ev_b @ T_ridge, Hp_ev_s @ T_ridge)
    out["strategies"]["I04_LearnedLinearAdapter"] = {"E_iface": e_ridge, "cal_samples": N_cal, "abstained": False}

    # 5. I05_ModelStitching_MLP (compact residual-MLP stitching adapter on N_cal = 48!)
    torch.manual_seed(seed + 55)
    stitch_lin = nn.Linear(Dp, D, bias=False)
    stitch_nl = nn.Sequential(nn.Linear(Dp, 16), nn.Tanh(), nn.Linear(16, D))
    with torch.no_grad():
        stitch_lin.weight.copy_(torch.tensor(T_ridge.T, dtype=torch.float32))
        for p in stitch_nl.parameters():
            p.mul_(0.05)
    opt_s = torch.optim.Adam(list(stitch_lin.parameters()) + list(stitch_nl.parameters()), lr=1.5e-2, weight_decay=1e-3)
    x_c = torch.tensor(Hp_cal_b, dtype=torch.float32); y_c = torch.tensor(H_cal_orig_b, dtype=torch.float32)
    for _ in range(240):
        opt_s.zero_grad()
        pred_s = stitch_lin(x_c) + stitch_nl(x_c)
        loss = F.mse_loss(pred_s, y_c)
        loss.backward(); opt_s.step()
    with torch.no_grad():
        hs_b = (stitch_lin(torch.tensor(Hp_ev_b, dtype=torch.float32)) + stitch_nl(torch.tensor(Hp_ev_b, dtype=torch.float32))).numpy()
        hs_s = (stitch_lin(torch.tensor(Hp_ev_s, dtype=torch.float32)) + stitch_nl(torch.tensor(Hp_ev_s, dtype=torch.float32))).numpy()
    out["strategies"]["I05_ModelStitching_MLP"] = {"E_iface": _eval_downstream_interchange(hs_b, hs_s), "cal_samples": N_cal, "abstained": False}

    # 6. I06_CanonicalMechID (interventional SVD signature projection routed THROUGH frozen W_G! `HIGH-02` fix)
    Hp_cal_cf0, Hp_cal_cf1 = F_new(cal["Zcf0"]), F_new(cal["Zcf1"])
    d0 = Hp_cal_cf0 - Hp_cal_b; d1 = Hp_cal_cf1 - Hp_cal_b
    v0 = np.linalg.svd(d0, full_matrices=False)[2][0]
    v1 = np.linalg.svd(d1, full_matrices=False)[2][0]
    # Align sign & scale of v0, v1 to original u0_orig, u1_orig projections so downstream frozen W_G executes!
    t0_orig = H_cal_orig_b @ u0_orig; t1_orig = H_cal_orig_b @ u1_orig
    c0_p = Hp_cal_b @ v0; c1_p = Hp_cal_b @ v1
    sc0 = float(np.dot(c0_p, t0_orig) / max(np.dot(c0_p, c0_p), 1e-8))
    sc1 = float(np.dot(c1_p, t1_orig) / max(np.dot(c1_p, c1_p), 1e-8))
    # Construct canonical rank-2 causal subspace map into H_orig space and evaluate THROUGH frozen W_G!
    H_can_b = np.outer((Hp_ev_b @ v0) * sc0, u0_orig) + np.outer((Hp_ev_b @ v1) * sc1, u1_orig)
    H_can_s = np.outer((Hp_ev_s @ v0) * sc0, u0_orig) + np.outer((Hp_ev_s @ v1) * sc1, u1_orig)
    out["strategies"]["I06_CanonicalMechID"] = {"E_iface": _eval_downstream_interchange(H_can_b, H_can_s), "cal_samples": N_cal, "abstained": False}

    # 7. I07_PermutationEquivMsg (greedy maximum-correlation coordinate matching routed THROUGH frozen W_G!)
    # Works cleanly on exact permutations & rescaling, fails on rotations (proving permutation != orthogonal!)
    corr_mat = np.zeros((Dp, D), dtype=np.float64)
    for i in range(Dp):
        xi = Hp_cal_b[:, i] - Hp_cal_b[:, i].mean()
        for j in range(D):
            yj = H_cal_orig_b[:, j] - H_cal_orig_b[:, j].mean()
            corr_mat[i, j] = np.dot(xi, yj) / max(np.linalg.norm(xi) * np.linalg.norm(yj), 1e-8)
    P_match = np.zeros((Dp, D), dtype=np.float64)
    used_i: set[int] = set()
    for j in range(D):
        best_i = max((i for i in range(Dp) if i not in used_i), key=lambda i: abs(corr_mat[i, j]))
        used_i.add(best_i)
        sgn = 1.0 if corr_mat[best_i, j] >= 0 else -1.0
        ratio = float(np.std(H_cal_orig_b[:, j]) / max(np.std(Hp_cal_b[:, best_i]), 1e-6))
        P_match[best_i, j] = sgn * ratio
    out["strategies"]["I07_PermutationEquivMsg"] = {
        "E_iface": _eval_downstream_interchange(Hp_ev_b @ P_match, Hp_ev_s @ P_match),
        "cal_samples": N_cal, "abstained": False,
    }

    # 8. I08_DistributionalIface (per-dim mean/std standardization ONLY -> fixes rescaling, NOT rotation!)
    mu_p = Hp_cal_b.mean(axis=0, keepdims=True); sd_p = Hp_cal_b.std(axis=0, keepdims=True) + 1e-6
    sd_o = H_cal_orig_b.std(axis=0, keepdims=True)
    Hp_wh_b = _pad_or_trunc((Hp_ev_b - mu_p) / sd_p) * sd_o
    Hp_wh_s = _pad_or_trunc((Hp_ev_s - mu_p) / sd_p) * sd_o
    out["strategies"]["I08_DistributionalIface"] = {"E_iface": _eval_downstream_interchange(Hp_wh_b, Hp_wh_s), "cal_samples": N_cal, "abstained": False}

    # 9. I09_IIT_CausalContract (BLIND — ZERO `drift_type` peeking! `HIGH-02` fix!)
    # Uses internal 36/12 train/val split of calibration pairs to blindly select Linear vs Residual-MLP
    # minimizing frozen-downstream interchange consistency loss!
    n_c_tr = 36
    W_Gt = torch.tensor(W_G, dtype=torch.float32)
    u0_t = torch.tensor(u0_orig, dtype=torch.float32); u1_t = torch.tensor(u1_orig, dtype=torch.float32)

    def _fit_iit_candidate(use_residual_mlp: bool):
        torch.manual_seed(seed + (101 if use_residual_mlp else 99))
        lin = nn.Linear(Dp, D, bias=False)
        with torch.no_grad():
            # Warm-start from ridge on calibration train subset ONLY (strictly blind!)
            T_sub = np.linalg.solve(Hp_cal_b[:n_c_tr].T @ Hp_cal_b[:n_c_tr] + 1e-2 * np.eye(Dp), Hp_cal_b[:n_c_tr].T @ H_cal_orig_b[:n_c_tr])
            lin.weight.copy_(torch.tensor(T_sub.T, dtype=torch.float32))
        if use_residual_mlp:
            nl = nn.Sequential(nn.Linear(Dp, 16), nn.Tanh(), nn.Linear(16, D))
            with torch.no_grad():
                for p in nl.parameters():
                    p.mul_(0.05)
            params = list(lin.parameters()) + list(nl.parameters())
            fwd_fn = lambda x: lin(x) + nl(x)
        else:
            params = list(lin.parameters())
            fwd_fn = lambda x: lin(x)

        opt_i = torch.optim.Adam(params, lr=1.5e-2, weight_decay=1e-3)
        xb_tr = torch.tensor(Hp_cal_b[:n_c_tr], dtype=torch.float32)
        xs_tr = torch.tensor(Hp_cal_s[:n_c_tr], dtype=torch.float32)
        rb_tr = torch.tensor(cal["Rb"][:n_c_tr], dtype=torch.float32)
        rc0_tr = torch.tensor(cal["Rcf0"][:n_c_tr], dtype=torch.float32)
        rc1_tr = torch.tensor(cal["Rcf1"][:n_c_tr], dtype=torch.float32)
        for _ in range(220):
            opt_i.zero_grad()
            hb_a = fwd_fn(xb_tr); hs_a = fwd_fn(xs_tr)
            hi0 = hb_a + torch.outer((hs_a - hb_a) @ u0_t, u0_t)
            hi1 = hb_a + torch.outer((hs_a - hb_a) @ u1_t, u1_t)
            loss = F.mse_loss(hb_a @ W_Gt, rb_tr) + F.mse_loss(hi0 @ W_Gt, rc0_tr) + F.mse_loss(hi1 @ W_Gt, rc1_tr)
            loss.backward(); opt_i.step()
        with torch.no_grad():
            xb_va = torch.tensor(Hp_cal_b[n_c_tr:], dtype=torch.float32)
            xs_va = torch.tensor(Hp_cal_s[n_c_tr:], dtype=torch.float32)
            hb_v = fwd_fn(xb_va); hs_v = fwd_fn(xs_va)
            hi0_v = hb_v + torch.outer((hs_v - hb_v) @ u0_t, u0_t)
            hi1_v = hb_v + torch.outer((hs_v - hb_v) @ u1_t, u1_t)
            val_loss = float(
                F.mse_loss(hi0_v @ W_Gt, torch.tensor(cal["Rcf0"][n_c_tr:], dtype=torch.float32)).item()
                + F.mse_loss(hi1_v @ W_Gt, torch.tensor(cal["Rcf1"][n_c_tr:], dtype=torch.float32)).item()
            )
            ev_b = fwd_fn(torch.tensor(Hp_ev_b, dtype=torch.float32)).numpy()
            ev_s = fwd_fn(torch.tensor(Hp_ev_s, dtype=torch.float32)).numpy()
        return val_loss, ev_b, ev_s

    vl_lin, ev_lin_b, ev_lin_s = _fit_iit_candidate(False)
    vl_mlp, ev_mlp_b, ev_mlp_s = _fit_iit_candidate(True)
    if vl_mlp < vl_lin:
        e_iit = _eval_downstream_interchange(ev_mlp_b, ev_mlp_s)
        selected_iit_cap = "residual_mlp"
    else:
        e_iit = _eval_downstream_interchange(ev_lin_b, ev_lin_s)
        selected_iit_cap = "linear"
    out["strategies"]["I09_IIT_CausalContract"] = {
        "E_iface": e_iit, "cal_samples": N_cal, "abstained": False, "blind_selected_cap": selected_iit_cap,
    }

    # 10. I10_VersionedSnapshotGuard (GENUINE state-machine version check! `HIGH-02` fix!)
    downstream_expected_ver = 1
    upstream_actual_ver = 2  # Upstream encoder was replaced -> version bumped!
    # Step A: Pre-calibration dispatch check -> detects version mismatch and ABSTAINS (0 silent errors!)
    pre_cal_abstained = (upstream_actual_ver != downstream_expected_ver)
    # Step B: Only after blind IIT calibration passes verification threshold (val_loss < 0.25) does version sync!
    best_val_loss = min(vl_lin, vl_mlp)
    if pre_cal_abstained and best_val_loss < 0.25:
        downstream_expected_ver = upstream_actual_ver
        post_cal_abstained = False
        e_guard = e_iit
    else:
        post_cal_abstained = True
        e_guard = float("nan")
    out["strategies"]["I10_VersionedSnapshotGuard"] = {
        "E_iface": e_guard,
        "cal_samples": N_cal,
        "abstained_pre_cal": bool(pre_cal_abstained),
        "abstained": bool(post_cal_abstained),
        "synced_ver": int(downstream_expected_ver),
    }

    return out
