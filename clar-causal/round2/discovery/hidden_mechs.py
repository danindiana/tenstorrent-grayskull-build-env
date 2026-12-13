"""CLAR-R2-02: Hidden Causal Mechanism Discovery (L2/L3) — Audit-Remediated Edition.

Remediations applied per independent adversarial audit:
  - CRIT-05: Fixed Q_part sampled ONCE outside _mix() so partial_obs has a consistent train/test map.
  - CRIT-06: Default K=6 latent mechanisms (random-orthogonal chance MCC ~ 0.55 << 0.75, vs ~0.81 at K=3!).
  - HIGH-12: Removed `obs_model` from `learner_data`; multi-context is inferred from `ctx_obs`,
             rank-deficiency is detected via SVD singular values, and Interventional Disentanglement
             Score (IDS) is computed alongside permutation-invariant MCC!
  - CRIT-12: Enforced strict learner schema allowlist (`_ALLOWED_LEARNER_KEYS`) that rejects ANY
             oracle/hidden key (`perm`, `Q`, `A_ill`, `Z_true`, `hidden_regime_targets`, and
             `known_targets` in unknown-target regimes) structurally!
"""

from __future__ import annotations
import numpy as np
from reference.clocks_r2 import best_permutation_mcc

_ALLOWED_LEARNER_KEYS_BASE = {
    "K_dim", "info_regime", "X_obs", "X_test", "ctx_obs", "ctx_test",
    "X_act", "A_act", "ctx_act", "regimes_X", "regimes_ctx", "paired_X",
}


def _random_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    diag = np.sign(np.diag(r))
    diag[diag == 0] = 1.0
    return q * diag


def generate_r202_dataset(
    obs_model: str = "orthogonal",
    info_regime: str = "unknown_int_targets",
    K: int = 6,
    n_obs: int = 600,
    n_per_regime: int = 240,
    seed: int = 21001,
    noise_std: float = 0.05,
) -> dict:
    """Generate a hidden-mechanism SCM dataset with strict learner/evaluator separation."""
    rng = np.random.default_rng(seed)

    Q = _random_orth(K, rng)
    Q_ctx1 = _random_orth(K, rng)
    Q_part = _random_orth(K - 1, rng)  # CRIT-05 FIX: sampled ONCE for consistent train/test map!
    perm = rng.permutation(K)

    # Ill-conditioned invertible linear mixing (condition number = 25)
    U_m = _random_orth(K, rng)
    V_m = _random_orth(K, rng)
    s_vals = np.geomspace(5.0, 0.2, K)
    A_ill = U_m @ np.diag(s_vals) @ V_m.T

    # Non-invertible low-rank projection (K -> K-2)
    P_low = _random_orth(K, rng)[: max(K - 2, 1), :]

    def _mix(Z: np.ndarray, ctx: np.ndarray) -> np.ndarray:
        n = Z.shape[0]
        if obs_model == "permuted":
            X = Z[:, perm]
        elif obs_model == "orthogonal":
            X = Z @ Q.T
        elif obs_model == "ill_conditioned":
            X = Z @ A_ill.T
        elif obs_model == "sparse_nonlinear":
            # Smooth invertible elementwise nonlinearity (Z + 0.30*tanh(1.5*Z) + 0.10*Z^3) then orthogonal mix
            Z_nl = Z + 0.30 * np.tanh(1.5 * Z) + 0.10 * (Z ** 3)
            X = Z_nl @ Q.T
        elif obs_model == "context_dependent":
            X = np.empty_like(Z)
            m0 = ctx == 0
            m1 = ~m0
            X[m0] = Z[m0] @ Q.T
            X[m1] = Z[m1] @ Q_ctx1.T
        elif obs_model == "partial_obs":
            # Consistent linear observation of only K-1 latent variables (rank K-1 < K -> non-identifiable!)
            X = Z[:, : K - 1] @ Q_part.T
        elif obs_model == "non_invertible":
            X = Z @ P_low.T
        else:
            raise ValueError(f"Unknown obs_model: {obs_model}")
        return X + rng.normal(0.0, noise_std, size=X.shape)

    Z_obs = rng.standard_normal((n_obs, K))
    ctx_obs = rng.integers(0, 2, size=n_obs) if obs_model == "context_dependent" else np.zeros(n_obs, dtype=int)
    X_obs = _mix(Z_obs, ctx_obs)

    Z_test = rng.standard_normal((400, K))
    ctx_test = rng.integers(0, 2, size=400) if obs_model == "context_dependent" else np.zeros(400, dtype=int)
    X_test = _mix(Z_test, ctx_test)

    # Evaluator-only single-mechanism interventional test pairs for IDS (Interventional Disentanglement Score)
    ids_eval_pairs = []
    for j in range(K):
        Zb_e = rng.standard_normal((120, K))
        Zd_e = Zb_e.copy()
        Zd_e[:, j] = rng.normal(2.5, 0.5, size=120)
        ce = rng.integers(0, 2, size=120) if obs_model == "context_dependent" else np.zeros(120, dtype=int)
        ids_eval_pairs.append((_mix(Zb_e, ce), _mix(Zd_e, ce), ce))

    # NOTE (HIGH-12): `obs_model` is strictly in `oracle_truth`, NEVER in `learner_data`!
    learner_data: dict = {
        "K_dim": K,
        "info_regime": info_regime,
        "X_obs": X_obs,
        "X_test": X_test,
        "ctx_obs": ctx_obs,
        "ctx_test": ctx_test,
    }
    oracle_truth: dict = {
        "obs_model": obs_model,
        "Z_test": Z_test,
        "ids_eval_pairs": ids_eval_pairs,
        "perm": perm.tolist(),
        "identifiable": (obs_model not in ("partial_obs", "non_invertible")) and (info_regime != "obs_only"),
    }

    if info_regime == "obs_only":
        pass

    elif info_regime == "obs_rand_actions":
        A_act = rng.standard_normal((n_per_regime * K, K)) * 1.5
        Z_act = A_act + rng.normal(0.0, 0.25, size=A_act.shape)
        ctx_act = rng.integers(0, 2, size=len(Z_act)) if obs_model == "context_dependent" else np.zeros(len(Z_act), dtype=int)
        learner_data["X_act"] = _mix(Z_act, ctx_act)
        learner_data["A_act"] = A_act
        learner_data["ctx_act"] = ctx_act

    elif info_regime in ("known_int_targets", "unknown_int_targets", "multi_env_shifts"):
        reg_order = rng.permutation(K)
        regimes_X = []
        regimes_ctx = []
        for idx_r, j in enumerate(reg_order):
            Z_r = rng.standard_normal((n_per_regime, K))
            if info_regime == "multi_env_shifts":
                Z_r[:, j] = rng.normal(1.2, 2.2, size=n_per_regime)
            else:
                Z_r[:, j] = rng.normal(0.8, 2.6, size=n_per_regime)
            ctx_r = rng.integers(0, 2, size=n_per_regime) if obs_model == "context_dependent" else np.zeros(n_per_regime, dtype=int)
            regimes_X.append(_mix(Z_r, ctx_r))
            regimes_ctx.append(ctx_r)
        learner_data["regimes_X"] = regimes_X
        learner_data["regimes_ctx"] = regimes_ctx
        if info_regime == "known_int_targets":
            learner_data["known_targets"] = [int(j) for j in reg_order]
        else:
            oracle_truth["hidden_regime_targets"] = [int(j) for j in reg_order]

    elif info_regime == "paired_trajectories":
        reg_order = rng.permutation(K)
        pairs = []
        for j in reg_order:
            Zb = rng.standard_normal((n_per_regime, K))
            Zd = Zb.copy()
            Zd[:, j] = rng.normal(0.0, 2.4, size=n_per_regime)
            ctx_p = rng.integers(0, 2, size=n_per_regime) if obs_model == "context_dependent" else np.zeros(n_per_regime, dtype=int)
            pairs.append((_mix(Zb, ctx_p), _mix(Zd, ctx_p), ctx_p))
        learner_data["paired_X"] = pairs
        oracle_truth["hidden_pair_targets"] = [int(j) for j in reg_order]
    else:
        raise ValueError(f"Unknown info_regime: {info_regime}")

    return {"learner_data": learner_data, "oracle_truth": oracle_truth}


class CLARMechanismDiscoverer:
    """L2/L3 Causal Mechanism Discovery Engine with strict schema allowlist & SVD rank check."""

    @staticmethod
    def validate_learner_boundary(ld: dict) -> None:
        """CRIT-12: Structural schema allowlist rejecting ANY undeclared/oracle key."""
        allowed = set(_ALLOWED_LEARNER_KEYS_BASE)
        if ld.get("info_regime") == "known_int_targets":
            allowed.add("known_targets")
        unexpected = set(ld.keys()) - allowed
        if unexpected:
            raise PermissionError(
                f"R2-02 Learner Boundary Violation (MUT-R2-01/03): undeclared/privileged keys {sorted(unexpected)} "
                f"in regime '{ld.get('info_regime')}'!"
            )

    def _fit_single_context(self, X_obs: np.ndarray, regime: str, extra: dict, K: int) -> dict:
        Dx = X_obs.shape[1]
        Xc = X_obs - X_obs.mean(axis=0, keepdims=True)
        _, S_obs, Vt_obs = np.linalg.svd(Xc, full_matrices=False)
        num_rank = int(np.sum(S_obs > 1e-2 * max(float(S_obs[0]), 1e-8)))

        if Dx < K or num_rank < K:
            # Rank-deficient observation space -> formally non-identifiable!
            W_rec = np.zeros((K, Dx), dtype=np.float64)
            r_use = min(K, Vt_obs.shape[0])
            W_rec[:r_use, :] = Vt_obs[:r_use, :]
            return {"W": W_rec, "identifiable_est": False, "uncertainty": 0.90, "reason": "rank_deficient_obs"}

        if regime == "obs_only":
            W_pca = Vt_obs[:K, :]
            Z_p = Xc @ W_pca.T
            kurt = np.mean((Z_p / (np.std(Z_p, axis=0, keepdims=True) + 1e-8)) ** 4, axis=0) - 3.0
            non_gauss = float(np.max(np.abs(kurt))) > 1.2
            return {
                "W": W_pca,
                "identifiable_est": non_gauss,
                "uncertainty": 0.15 if non_gauss else 0.85,
                "reason": "non_gaussian_ica" if non_gauss else "gaussian_rotational_non_identifiability",
            }

        if regime == "obs_rand_actions":
            X_a = extra["X_act"]
            A_a = extra["A_act"]
            M_hat_T = np.linalg.lstsq(A_a, X_a - X_a.mean(axis=0, keepdims=True), rcond=None)[0]
            M_hat = M_hat_T.T
            W_unmix = np.linalg.pinv(M_hat)
            return {"W": W_unmix, "identifiable_est": True, "uncertainty": 0.08, "reason": "action_driven_mixing_inverse"}

        if regime in ("known_int_targets", "unknown_int_targets", "multi_env_shifts"):
            Sigma_obs = np.cov(X_obs, rowvar=False)
            mu_obs = X_obs.mean(axis=0)
            cols = []
            for X_r in extra["regimes_X"]:
                Sigma_r = np.cov(X_r, rowvar=False)
                delta_S = Sigma_r - Sigma_obs
                eigvals, eigvecs = np.linalg.eigh(delta_S)
                top_vec = eigvecs[:, np.argmax(eigvals)].copy()
                d_mu = X_r.mean(axis=0) - mu_obs
                if float(np.linalg.norm(d_mu)) > 0.15 and float(np.dot(top_vec, d_mu)) < 0.0:
                    top_vec = -top_vec
                cols.append(top_vec)

            if regime == "known_int_targets":
                targets = extra["known_targets"]
                M_hat = np.zeros((Dx, K), dtype=np.float64)
                for col_v, j in zip(cols, targets):
                    M_hat[:, j] = col_v
            else:
                M_hat = np.stack(cols, axis=1)

            s_m = np.linalg.svd(M_hat, compute_uv=False)
            cond = float(s_m[0] / max(float(s_m[-1]), 1e-9))
            W_unmix = np.linalg.pinv(M_hat)
            return {
                "W": W_unmix,
                "identifiable_est": cond < 60.0,
                "uncertainty": min(0.85, 0.05 * np.log1p(cond)),
                "reason": "rank1_interventional_cov_shift",
            }

        if regime == "paired_trajectories":
            cols = []
            for Xb, Xd in extra["pairs_list"]:
                dX = Xd - Xb
                _, _, Vt = np.linalg.svd(dX - dX.mean(axis=0, keepdims=True), full_matrices=False)
                cols.append(Vt[0])
            M_hat = np.stack(cols, axis=1)
            W_unmix = np.linalg.pinv(M_hat)
            return {"W": W_unmix, "identifiable_est": True, "uncertainty": 0.10, "reason": "paired_trajectory_svd"}

        raise ValueError(regime)

    def discover_and_evaluate(self, dataset: dict, return_weights: bool = False) -> dict:
        ld = dataset["learner_data"]
        gt = dataset["oracle_truth"]
        self.validate_learner_boundary(ld)

        K = ld["K_dim"]
        regime = ld["info_regime"]
        X_obs = ld["X_obs"]
        X_test = ld["X_test"]
        ctx_obs = ld["ctx_obs"]
        ctx_test = ld["ctx_test"]
        unique_ctx = sorted(set(int(c) for c in np.unique(ctx_obs)))

        W_by_ctx: dict[int, np.ndarray] = {}
        mu_by_ctx: dict[int, np.ndarray] = {}
        ident_flags = []
        uncerts = []

        for c_val in unique_ctx:
            m_obs = ctx_obs == c_val
            extra = {}
            if regime == "obs_rand_actions":
                mc = ld["ctx_act"] == c_val
                extra = {"X_act": ld["X_act"][mc], "A_act": ld["A_act"][mc]}
            elif regime in ("known_int_targets", "unknown_int_targets", "multi_env_shifts"):
                extra = {
                    "regimes_X": [xr[cr == c_val] for xr, cr in zip(ld["regimes_X"], ld["regimes_ctx"])],
                    "known_targets": ld.get("known_targets"),
                }
            elif regime == "paired_trajectories":
                extra = {"pairs_list": [(xb[cp == c_val], xd[cp == c_val]) for xb, xd, cp in ld["paired_X"]]}
            fit = self._fit_single_context(X_obs[m_obs], regime, extra, K)
            W_by_ctx[c_val] = fit["W"]
            mu_by_ctx[c_val] = X_obs[m_obs].mean(axis=0, keepdims=True)
            ident_flags.append(fit["identifiable_est"])
            uncerts.append(fit["uncertainty"])

        def _unmix(X_arr: np.ndarray, c_arr: np.ndarray) -> np.ndarray:
            Z_out = np.zeros((len(X_arr), K), dtype=np.float64)
            for c_val in unique_ctx:
                m = c_arr == c_val
                if np.any(m):
                    Z_out[m] = (X_arr[m] - mu_by_ctx[c_val]) @ W_by_ctx[c_val].T
            return Z_out

        Z_hat = _unmix(X_test, ctx_test)
        ident_est = all(ident_flags)
        uncert = float(np.mean(uncerts))

        # Evaluator-side metrics: MCC + Interventional Disentanglement Score (IDS)!
        mcc, best_p = best_permutation_mcc(gt["Z_test"], Z_hat)
        # IDS: under true single-mechanism intervention j, fraction of latent delta variance concentrated on matched dim best_p[j]
        ids_scores = []
        for j, (Xb_e, Xd_e, ce) in enumerate(gt["ids_eval_pairs"]):
            dZ = _unmix(Xd_e, ce) - _unmix(Xb_e, ce)
            # Normalize per recovered dim by its test std so scaling does not distort IDS
            z_std = np.maximum(np.std(Z_hat, axis=0), 1e-6)
            dZ_norm = dZ / z_std[None, :]
            dim_energy = np.mean(dZ_norm ** 2, axis=0)
            tot_e = float(np.sum(dim_energy))
            ids_scores.append(float(dim_energy[best_p[j]] / tot_e) if tot_e > 1e-12 else 0.0)
        ids_val = float(np.mean(ids_scores))

        res = {
            "obs_model": gt["obs_model"],
            "info_regime": regime,
            "K_dim": K,
            "mcc": mcc,
            "ids": ids_val,
            "identifiable_ground_truth": gt["identifiable"],
            "identifiable_estimated": ident_est,
            "uncertainty": uncert,
            "uncertainty_flagged": (not ident_est) or (uncert > 0.50),
        }
        if return_weights:
            res["W_unmix_ctx0"] = W_by_ctx[unique_ctx[0]]
        return res
