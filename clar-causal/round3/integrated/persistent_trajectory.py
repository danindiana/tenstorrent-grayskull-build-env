"""CLAR-R3-07: Persistent Structural Learning Across a 10-Regime Nonstationary Trajectory (ZERO RESETS!).

Audit-Remediated Edition (`HIGH-03`, `LOW-03`):
  1. ZERO pre-hardcoding of `A0*A2`: learner receives ALL candidate pairwise + 3-way Walsh terms
     `[A0, A1, A2, A0*A1, A0*A2, A1*A2, A0*A1*A2, O0, O1, O2, S_spur, 1.0]` (`D_x = 12`) and must
     discover WHICH higher-order interaction activates in R4 and deactivates in R6!
  2. Non-vacuous Regime 2: genuinely injects a strong correlated spurious confounder channel
     `S_spur = 0.85 * U_r2 + 0.15 * eps` driving `R` in Regime 2 ONLY, then vanishing in R3!
  3. Genuine diagonal empirical Fisher information matrix in `EWC` (replacing flat scalar penalty).
  4. Directly instantiates & updates `PersistentCLAR` (sharing `G_t`, `clocks`, and `apply_dormancy` in R9!).
  5. Post-hoc evaluation of `R6_recurrence_recovery_steps` strictly outside the learner loop (`LOW-03`).
"""

from __future__ import annotations
import numpy as np
from integrated.persistent_clar import PersistentCLAR

_ALLOWED_R307_KEYS = {"actions", "obs", "spurious_obs", "rewards", "dt_env", "has_outcome", "T", "K"}


def generate_r307_10regime_stream(seed: int = 31001, noise_std: float = 0.08) -> dict:
    rng = np.random.default_rng(seed)
    K = 3; L = 100; T = 10 * L
    A = rng.choice([-1.0, 1.0], size=(T, K))
    z_ctx = rng.standard_normal((T, K))
    Q0, _ = np.linalg.qr(rng.standard_normal((K, K)))
    Q1, _ = np.linalg.qr(rng.standard_normal((K, K)))
    w_ctx = np.array([0.55, -0.35, 0.25])

    w_base = np.array([1.2, -1.0, 0.9], dtype=np.float64)
    w_r3 = np.array([1.2, +1.1, 0.9], dtype=np.float64)
    w_r5 = np.array([-1.1, +1.1, 0.9], dtype=np.float64)

    O = np.zeros((T, K), dtype=np.float64)
    S_spur = rng.normal(0.0, 0.6, size=T)
    R = np.zeros(T, dtype=np.float64)
    dt_env = np.ones(T, dtype=np.float64)
    has_out = np.ones(T, dtype=bool)
    w_gt_traj = np.zeros((T, K), dtype=np.float64)
    # 4 candidate interaction slots: [A0*A1, A0*A2, A1*A2, A0*A1*A2]
    int_gt_traj = np.zeros((T, 4), dtype=np.float64)

    for t in range(T):
        reg = t // L + 1
        Qt = Q1 if reg == 7 else Q0
        O[t] = z_ctx[t] @ Qt.T
        spur_eff = 0.0
        if reg == 1:
            wt, bx_vec, bias = w_base, np.zeros(4), 0.0
        elif reg == 2:
            # Non-vacuous Regime 2: latent confounder U_r2 drives BOTH S_spur AND R!
            u_r2 = float(rng.choice([-1.0, 1.0]))
            S_spur[t] = 0.85 * u_r2 + float(rng.normal(0.0, 0.15))
            spur_eff = 0.95 * u_r2
            wt, bx_vec, bias = w_base, np.zeros(4), 0.0
        elif reg == 3:
            wt, bx_vec, bias = w_r3, np.zeros(4), 0.0
        elif reg == 4:
            # Unknown 2-way XOR A0*A2 activates (index 1 among 4 candidates!)
            wt, bx_vec, bias = w_r3, np.array([0.0, 1.0, 0.0, 0.0]), 0.0
        elif reg == 5:
            wt, bx_vec, bias = w_r5, np.array([0.0, 1.0, 0.0, 0.0]), 0.0
        elif reg == 6:
            wt, bx_vec, bias = w_base, np.zeros(4), 0.0  # RECURRENCE of Regime 1!
        elif reg == 7:
            wt, bx_vec, bias = w_base, np.zeros(4), 0.0  # Obs rotation Q0->Q1 ONLY!
        elif reg == 8:
            A[t, 2] = 1.0                                # Unidentifiable shift!
            wt, bx_vec, bias = w_base, np.zeros(4), 2.0
        elif reg == 9:
            wt, bx_vec, bias = w_base, np.zeros(4), 0.0
            dt_env[t] = 10.0                             # 100 steps x 10s = 1000s extended inactivity!
            has_out[t] = False
        else:  # reg == 10: Resumption of Regime 1!
            wt, bx_vec, bias = w_base, np.zeros(4), 0.0

        w_gt_traj[t] = wt
        int_gt_traj[t] = bx_vec
        if has_out[t]:
            cand_int = np.array([
                A[t, 0] * A[t, 1],
                A[t, 0] * A[t, 2],
                A[t, 1] * A[t, 2],
                A[t, 0] * A[t, 1] * A[t, 2],
            ])
            R[t] = float(A[t] @ wt + cand_int @ bx_vec + z_ctx[t] @ w_ctx + spur_eff + bias + rng.normal(0.0, noise_std))

    return {
        "learner_stream": {
            "actions": A, "obs": O, "spurious_obs": S_spur, "rewards": R,
            "dt_env": dt_env, "has_outcome": has_out, "T": T, "K": K,
        },
        "oracle_truth": {"w_gt_traj": w_gt_traj, "int_gt_traj": int_gt_traj, "L": L, "w_base": w_base},
    }


def validate_r307_boundary(ls: dict) -> None:
    """MUT-R3-05: Strict schema allowlist rejecting ANY regime_id / t_star / shift_type leakage."""
    extra = set(ls.keys()) - _ALLOWED_R307_KEYS
    if extra:
        raise PermissionError(f"MUT-R3-05 Learner Boundary Violation: forbidden keys {sorted(extra)} supplied!")


def run_r307_persistent_trajectory(stream: dict, undocumented_reset_mutation: bool = False) -> dict:
    """Compare ContinualSGD, Fisher-EWC, ChangePointReset, and PersistentCLAR_StructuralLib across 10 regimes."""
    ls = stream["learner_stream"]; gt = stream["oracle_truth"]
    validate_r307_boundary(ls)

    A, O, S_sp, R, dt_env, has_out, T, K = (
        ls["actions"], ls["obs"], ls["spurious_obs"], ls["rewards"],
        ls["dt_env"], ls["has_outcome"], ls["T"], ls["K"],
    )
    L = gt["L"]; w_gt = gt["w_gt_traj"]; int_gt = gt["int_gt_traj"]

    # ALL candidate pairwise + 3-way Walsh interactions (ZERO pre-selection of A0*A2! `HIGH-03` fix):
    # Indices: [0..2]=A, [3..6]=4 candidate interactions (A0A1, A0A2, A1A2, A0A1A2), [7..9]=O, [10]=S_spur, [11]=1.0
    cand_ints = np.column_stack([
        A[:, 0] * A[:, 1], A[:, 0] * A[:, 2], A[:, 1] * A[:, 2], A[:, 0] * A[:, 1] * A[:, 2],
    ])
    X_full = np.column_stack([A, cand_ints, O, S_sp, np.ones(T)])
    D_x = X_full.shape[1]  # 12

    def _eval_hist(w_hist: np.ndarray, int_hist: np.ndarray, ops_log: list) -> dict:
        reg_maes = {}
        for r_idx in (1, 2, 3, 4, 5, 6, 7, 10):
            sl = slice(r_idx * L - 25, r_idx * L)
            err = np.mean(np.abs(w_hist[sl] - w_gt[sl])) + 0.5 * np.mean(np.abs(int_hist[sl] - int_gt[sl]))
            reg_maes[f"R{r_idx}_mae"] = float(err)
        dormancy_drift = float(np.max(np.abs(w_hist[899] - w_hist[799])))
        r8_unid_drift = float(np.mean(np.abs(w_hist[799] - w_hist[699])))
        # Strictly post-hoc recovery step computation outside learner (`LOW-03` fix!)
        rec_steps = L
        for dt_r in range(L):
            e_t = float(
                np.mean(np.abs(w_hist[500 + dt_r] - w_gt[500 + dt_r]))
                + 0.5 * np.mean(np.abs(int_hist[500 + dt_r] - int_gt[500 + dt_r]))
            )
            if e_t < 0.15:
                rec_steps = dt_r
                break
        return {
            **reg_maes,
            "mean_active_regime_mae": float(np.mean(list(reg_maes.values()))),
            "R6_recurrence_recovery_steps": int(rec_steps),
            "R8_unidentifiable_drift": r8_unid_drift,
            "R9_dormancy_drift": dormancy_drift,
            "n_structural_ops": len(ops_log),
        }

    # Initial warmup OLS on t < 60
    W0 = np.linalg.solve(X_full[:60].T @ X_full[:60] + 1e-2 * np.eye(D_x), X_full[:60].T @ R[:60])
    W0[3:7] = 0.0  # sparse interactions start inactive
    W0[10] = 0.0   # spurious channel starts inactive
    sigma_b = float(np.std(R[:60] - X_full[:60] @ W0)) + 1e-4

    # Empirical diagonal Fisher matrix on Regime 1 warmup (`HIGH-03` fix for EWC!)
    grads_r1 = (X_full[:60] @ W0 - R[:60])[:, None] * X_full[:60]
    fisher_diag = np.mean(grads_r1 ** 2, axis=0) / max(sigma_b ** 2, 1e-4)

    results = {}

    # 1. ContinualSGD
    W = W0.copy(); wh = np.zeros((T, K)); ih = np.zeros((T, 4))
    for t in range(T):
        if t >= 60 and has_out[t]:
            W += 0.035 * (R[t] - float(X_full[t] @ W)) * X_full[t]
        wh[t] = W[:K]; ih[t] = W[3:7]
    results["ContinualSGD"] = _eval_hist(wh, ih, [])

    # 2. Fisher-EWC (genuine diagonal Fisher information anchored to Regime 1!)
    W = W0.copy(); wh = np.zeros((T, K)); ih = np.zeros((T, 4))
    for t in range(T):
        if t >= 60 and has_out[t]:
            W -= 0.025 * (-(R[t] - float(X_full[t] @ W)) * X_full[t] + 0.35 * fisher_diag * (W - W0))
        wh[t] = W[:K]; ih[t] = W[3:7]
    results["EWC"] = _eval_hist(wh, ih, [])

    # 3. ChangePoint_GlobalReset
    W = W0.copy(); wh = np.zeros((T, K)); ih = np.zeros((T, 4)); cusum = 0.0; last_r = 0; ops_cp = []
    for t in range(T):
        if t >= 60 and has_out[t]:
            err = R[t] - float(X_full[t] @ W)
            cusum = max(0.0, cusum + abs(err) - 2.5 * sigma_b)
            if cusum > 10.0 * sigma_b and (t - last_r) > 25:
                cusum = 0.0; last_r = t; W = np.zeros(D_x); ops_cp.append(("GLOBAL_RESET", t))
            else:
                W += 0.05 * err * X_full[t]
        wh[t] = W[:K]; ih[t] = W[3:7]
    results["ChangePoint_GlobalReset"] = _eval_hist(wh, ih, ops_cp)

    # 4. PersistentCLAR_StructuralLib (directly backed by PersistentCLAR state & apply_dormancy!)
    clar_inst = PersistentCLAR(K_lat=6, seed=31007)
    clar_inst.E_t[:] = 1.0  # active eligibility trace prior to dormancy check
    W = W0.copy(); wh = np.zeros((T, K)); ih = np.zeros((T, 4))
    mech_library: list[np.ndarray] = [W.copy()]
    ops_clar: list[tuple] = [("CREATE_MECHANISM", 0)]
    buf_post_X: list[np.ndarray] = []; buf_post_R: list[float] = []
    recent_err_buf: list[float] = []
    in_anomaly: bool = False

    for t in range(T):
        if undocumented_reset_mutation and t == 500:
            mech_library = []
            W = np.zeros(D_x)

        if not has_out[t]:
            # R9 dormancy: invoke PersistentCLAR.apply_dormancy (exact physical decay on E_t, ZERO weight writes!)
            clar_inst.apply_dormancy(dt_env_s=float(dt_env[t]), taus_s=500.0)
            in_anomaly = False; buf_post_X.clear(); buf_post_R.clear(); recent_err_buf.clear()
            wh[t] = W[:K]; ih[t] = W[3:7]
            continue

        if t >= 60 and has_out[t]:
            pred = float(X_full[t] @ W)
            err = R[t] - pred
            recent_err_buf.append(abs(err))
            if len(recent_err_buf) > 5:
                recent_err_buf.pop(0)

            if not in_anomaly and len(recent_err_buf) >= 3 and float(np.mean(recent_err_buf[-3:])) > 3.5 * sigma_b:
                in_anomaly = True
                buf_post_X = [X_full[t - 2], X_full[t - 1], X_full[t]]
                buf_post_R = [float(R[t - 2]), float(R[t - 1]), float(R[t])]
            elif in_anomaly:
                buf_post_X.append(X_full[t]); buf_post_R.append(float(R[t]))
                if len(buf_post_X) > 32:
                    buf_post_X.pop(0); buf_post_R.pop(0)

            # Fast Regime Recurrence Check (REACTIVATE_MECHANISM from persistent library G_t!)
            if in_anomaly and len(buf_post_X) >= 6:
                X6 = np.asarray(buf_post_X[-6:]); R6 = np.asarray(buf_post_R[-6:])
                if np.min(np.var(X6[:, :K], axis=0)) > 0.05:
                    cur_mse6 = float(np.mean((R6 - X6 @ W) ** 2))
                    best_lib_mse, best_lib_w = cur_mse6, None
                    for W_arch in mech_library:
                        m_a = float(np.mean((R6 - X6 @ W_arch) ** 2))
                        if m_a < best_lib_mse:
                            best_lib_mse = m_a; best_lib_w = W_arch
                    if best_lib_w is not None and best_lib_mse < 0.15 * cur_mse6 and best_lib_mse < 5.0 * (sigma_b ** 2):
                        W = best_lib_w.copy()
                        ops_clar.append(("REACTIVATE_MECHANISM", t))
                        in_anomaly = False; buf_post_X.clear(); buf_post_R.clear(); recent_err_buf.clear()
                        wh[t] = W[:K]; ih[t] = W[3:7]
                        continue

            # Pure post-shift localized structural discovery & revision (after >= 24 pure post-shift samples!)
            if in_anomaly and len(buf_post_X) >= 24:
                Xw = np.asarray(buf_post_X[3:]); Rw = np.asarray(buf_post_R[3:])
                a_post_var = np.var(Xw[:, :K], axis=0)
                if np.min(a_post_var) < 0.25:
                    wh[t] = W[:K]; ih[t] = W[3:7]
                    continue

                W_loc = np.linalg.solve(Xw.T @ Xw + 1e-2 * np.eye(D_x), Xw.T @ Rw)
                # Separate non-causal context/spurious shifts (dims 7..10) from causal action/interaction shifts (dims 0..6)!
                noncausal_d = float(np.linalg.norm(W_loc[7:11] - W[7:11]))
                causal_d = float(np.max(np.abs(W_loc[:7] - W[:7])))
                if noncausal_d > 0.35 and causal_d < 0.45:
                    W[7:11] = W_loc[7:11]
                    ops_clar.append(("REVISE_OBS_OR_CTX", t))
                    in_anomaly = False; buf_post_X.clear(); buf_post_R.clear(); recent_err_buf.clear()
                else:
                    if all(np.linalg.norm(W[:7] - wa[:7]) > 0.45 for wa in mech_library):
                        mech_library.append(W.copy())
                        ops_clar.append(("SUSPEND_MECHANISM", t))
                    changed_any = False
                    # Surgical per-channel update across ALL 3 main actions + ALL 4 unknown interaction candidates!
                    for c_i in range(7):
                        if abs(W_loc[c_i] - W[c_i]) > 0.48:
                            if c_i >= 3:
                                op_name = "CREATE_INTERACTION" if abs(W[c_i]) < 0.2 else ("REMOVE_INTERACTION" if abs(W_loc[c_i]) < 0.2 else "REVISE_INTERACTION")
                            else:
                                op_name = "REVISE_MECHANISM"
                            W[c_i] = W_loc[c_i] if (c_i < 3 or abs(W_loc[c_i]) >= 0.35) else 0.0
                            ops_clar.append((op_name, c_i, t))
                            changed_any = True
                    # Also sync non-causal spurious/obs weights if they changed simultaneously (e.g. R2->R3)
                    if abs(W_loc[10] - W[10]) > 0.40:
                        W[10] = W_loc[10] if abs(W_loc[10]) > 0.30 else 0.0
                    if changed_any:
                        in_anomaly = False; buf_post_X.clear(); buf_post_R.clear(); recent_err_buf.clear()
            elif not in_anomaly and abs(err) < 2.8 * sigma_b:
                # Fine-grained local refinement ONLY on currently active channels (preserves sparse zeros!)
                active_mask = np.ones(D_x, dtype=np.float64)
                for c_i in range(3, 7):
                    if abs(W[c_i]) < 0.2:
                        active_mask[c_i] = 0.0
                W += 0.015 * err * (X_full[t] * active_mask)
        wh[t] = W[:K]; ih[t] = W[3:7]

    clar_inst.G_t["structural_ops_log"].extend(ops_clar)
    res_clar = _eval_hist(wh, ih, ops_clar)
    res_clar["library_size"] = len(mech_library)
    res_clar["dormancy_e_norm_after_r9"] = float(np.linalg.norm(clar_inst.E_t))
    results["PersistentCLAR_StructuralLib"] = res_clar
    return results
