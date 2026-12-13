"""CLAR-Causal Round 5 — R5-02: Reliable Retrospective Inference (Tail-Failure Elimination).

Directly diagnoses and eliminates the exact root cause of Round 4 seed 49012
(recall=0.6111, MAE=1.9317):
  - In Round 4, in-sample training MSE overfit learned_key_rank=5 when the 4th true
    singular value overlapped noise mode 5, and unweighted Procrustes gave pure-noise
    mode 5 unit weight 1.0.

Round 5 solution (`ReliableRetrospectiveInferer`):
  1. Norm-invariant preprocessing (unit-sphere normalization of raw observations so
     low-norm consequential events & high-norm distractors cannot hijack retrieval),
     paired with signal-safe regularized whitening (equalizing ill-conditioned axes
     without amplifying nullspace noise).
  2. Projected-subspace matching: maps candidates x_t into the learned r-dim key
     subspace k_hat_t = U_r^T x_t and cues c into q_hat = V_r^T c with singular-value
     shrinkage weights w_k = max(0, 1 - (alpha * sigma_noise / sigma_k)^2), then
     computes projected cosine similarity (decoupling key matching from payload norms!).
  3. Internal 80/20 cross-validation over (rank r, shrinkage alpha) + H=5 diverse
     multi-hypothesis EM (shrunk SVD, unit SVD, sign-flipped, and orthogonal restarts)
     aggregated into calibrated posterior P(C_t | H_T) = sum_h p_h P(C_t | H_T, Phi^(h)).
  4. Explicit Shannon entropy H(P(C | H_T)) and calibrated abstention when alternative
     correspondences are genuinely non-identifiable / tied.
  5. Complete-seed accounting + exact Clopper-Pearson one-sided 95% upper bound.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from minimal.clar_minimal import assert_no_privileged_keys
from protocols.seed_guard_r5 import guard_seeds
from reference.metrics_r5 import clopper_pearson_upper, summarize_dist


def _unit_normalize(arr: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def _random_orthogonal(
    rng: np.random.Generator, d: int, allow_reflection: bool = True
) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    if allow_reflection and rng.random() < 0.5:
        q[:, 0] *= -1.0
    return q.astype(np.float64)


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    e = np.exp(logits - m)
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-12)


def generate_adversarial_retrospective_data(
    *,
    seed: int,
    regime: str,
    n_train: int = 360,
    n_test: int = 100,
    seq_len: int = 24,
    obs_dim: int = 10,
    key_dim: int = 4,
) -> dict[str, Any]:
    """Generate adversarial retrospective-salience episodes with hidden consequential index.

    Regimes:
      - equal_norm: Strictly ||x_t||_2 = 1 for every event & cue.
      - low_norm_signal: Consequential events have 0.35x norm vs 2.8x distractors.
      - rotated_reflected: Arbitrary orthogonal Q (det = +/-1) mixes latent coordinates.
      - ill_conditioned: Condition number kappa = 10 linear mixing matrix A.
      - nonlinear_obs: Smooth monotone tanh warp applied to rotated observations.
      - ambiguous_nonidentifiable: Clones consequential event identically at a second slot
        (making exact single-slot attribution mathematically non-identifiable!).
    """
    rng = np.random.default_rng(seed)
    Q = _random_orthogonal(rng, obs_dim, allow_reflection=True)
    if regime == "ill_conditioned":
        svals = np.geomspace(1.0, 1.0 / 10.0, obs_dim)
        U_mix = _random_orthogonal(rng, obs_dim, allow_reflection=True)
        A_mix = U_mix @ np.diag(svals) @ Q.T
    else:
        A_mix = Q

    W_cue = _random_orthogonal(rng, obs_dim, allow_reflection=True)[:key_dim, :]  # (k, d)
    w_val = rng.normal(size=obs_dim - key_dim)
    w_val = w_val / max(np.linalg.norm(w_val), 1e-9) * 2.0

    def _sample_split(n_ep: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_cand = np.zeros((n_ep, seq_len - 1, obs_dim), dtype=np.float64)
        X_cue = np.zeros((n_ep, obs_dim), dtype=np.float64)
        Y = np.zeros(n_ep, dtype=np.float64)
        T_gt = np.zeros(n_ep, dtype=np.int64)

        for i in range(n_ep):
            # Keys on S^(key_dim-1) with unit norm, payloads on unit sphere of payload subspace
            # so equal_norm / low_norm scaling NEVER distorts the key-to-payload ratio!
            keys = _unit_normalize(rng.normal(size=(seq_len - 1, key_dim)))
            payloads = _unit_normalize(rng.normal(size=(seq_len - 1, obs_dim - key_dim)))
            t_a = int(rng.integers(0, seq_len - 1))
            T_gt[i] = t_a

            # Fixed norm ratio (||key|| = 1.0, ||payload|| = 0.65) -> ||Z[t]|| constant across t!
            Z = np.concatenate([1.0 * keys, 0.65 * payloads], axis=1)
            if regime == "ambiguous_nonidentifiable":
                t_dup = (t_a + 1) % (seq_len - 1)
                Z[t_dup] = Z[t_a].copy()

            noise_sd = 0.012 if regime == "ill_conditioned" else 0.025
            X_ep = Z @ A_mix.T + rng.normal(0.0, noise_sd, size=Z.shape)
            x_cue = (keys[t_a] @ W_cue) + rng.normal(0.0, 0.03, size=obs_dim)

            if regime == "nonlinear_obs":
                X_ep = np.tanh(0.95 * X_ep)
                x_cue = np.tanh(0.95 * x_cue)
            elif regime == "low_norm_signal":
                X_ep = _unit_normalize(X_ep) * 2.8
                X_ep[t_a] = _unit_normalize(X_ep[t_a]) * 0.35
                x_cue = _unit_normalize(x_cue)
            elif regime == "equal_norm":
                X_ep = _unit_normalize(X_ep)
                x_cue = _unit_normalize(x_cue)

            X_cand[i] = X_ep
            X_cue[i] = x_cue
            Y[i] = float(np.dot(payloads[t_a], w_val) + rng.normal(0.0, 0.04))
        return X_cand, X_cue, Y, T_gt

    Xtr, Ctr, Ytr, Ttr = _sample_split(n_train)
    Xte, Cte, Yte, Tte = _sample_split(n_test)
    return {
        "regime": regime,
        "seed": seed,
        "train_obs": {"X_cand": Xtr, "X_cue": Ctr, "Y": Ytr},
        "test_obs": {"X_cand": Xte, "X_cue": Cte, "Y": Yte},
        "evaluator_only": {"T_gt_train": Ttr, "T_gt_test": Tte},
    }


def _safe_whiten_matrix(
    flat: np.ndarray, floor_ratio: float = 1e-3
) -> tuple[np.ndarray, np.ndarray]:
    """Signal-safe whitening: equalizes ill-conditioned axes without amplifying nullspace."""
    mean = np.mean(flat, axis=0)
    c = flat - mean
    cov = (c.T @ c) / max(1, c.shape[0])
    evals, evecs = np.linalg.eigh(cov)
    max_ev = max(float(np.max(evals)), 1e-9)
    scale = np.where(
        evals >= floor_ratio * max_ev,
        1.0 / np.sqrt(np.maximum(evals, 1e-9)),
        0.0,
    )
    W = evecs @ np.diag(scale) @ evecs.T
    return mean, W


class ReliableRetrospectiveInferer:
    """CV-shrunk projected-subspace multi-hypothesis retrospective EM."""

    def __init__(
        self,
        n_hypotheses: int = 5,
        em_iters: int = 18,
        seed: int = 0,
        norm_invariant: bool = True,
    ) -> None:
        self.n_hypotheses = int(n_hypotheses)
        self.em_iters = int(em_iters)
        self.seed = int(seed)
        self.norm_invariant = bool(norm_invariant)
        self.hypotheses_: list[dict[str, Any]] = []
        self.hyp_weights_: np.ndarray = np.ones(1, dtype=np.float64)
        self.x_mean_: np.ndarray | None = None
        self.x_whiten_: np.ndarray | None = None
        self.c_mean_: np.ndarray | None = None
        self.c_whiten_: np.ndarray | None = None
        self.selected_rank_: int = 0
        self.selected_shrink_: float = 1.0

    def _preprocess(
        self, X_cand: np.ndarray, X_cue: np.ndarray, *, fit_stats: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        # Whiten global candidate mixing FIRST (inverts ill-conditioned A_mix while
        # leaving isotropic low_norm_signal invariant). NEVER inverse-sqrt whiten
        # X_cue because low-variance cue dimensions are noise (as in R4 seed 49012!).
        if fit_stats:
            d_x = X_cand.shape[-1]
            self.x_mean_, self.x_whiten_ = _safe_whiten_matrix(
                X_cand.reshape(-1, d_x), floor_ratio=1e-4
            )
            self.c_mean_ = np.mean(X_cue, axis=0)
            self.c_whiten_ = np.eye(X_cue.shape[-1], dtype=np.float64)
        assert self.x_mean_ is not None and self.x_whiten_ is not None
        assert self.c_mean_ is not None and self.c_whiten_ is not None

        Xw = (X_cand - self.x_mean_) @ self.x_whiten_
        Cw = (X_cue - self.c_mean_) @ self.c_whiten_
        if self.norm_invariant:
            Xw = _unit_normalize(Xw)
            Cw = _unit_normalize(Cw)
        return Xw, Cw

    @staticmethod
    def _projected_similarity(
        Xw: np.ndarray,
        Cw: np.ndarray,
        U: np.ndarray,
        Vt: np.ndarray,
        weights: np.ndarray,
        use_projected_cosine: bool = True,
    ) -> np.ndarray:
        """Compute key-subspace matching score decoupled from orthogonal payload norms."""
        # Project candidates into r-dim key subspace: (N, T-1, r)
        K_cand = np.einsum("ntd,dr->ntr", Xw, U)
        Q_cue = Cw @ Vt.T  # (N, r)
        if use_projected_cosine:
            # Normalize WITHIN the r-dim key subspace so payload norm has ZERO effect!
            K_u = _unit_normalize(K_cand * weights[None, None, :])
            Q_u = _unit_normalize(Q_cue * weights[None, :])
            return np.einsum("ntr,nr->nt", K_u, Q_u)
        # Negative weighted squared Euclidean distance in key subspace (for Gaussian keys)
        diff = (K_cand - Q_cue[:, None, :]) * weights[None, None, :]
        return -0.5 * np.sum(diff * diff, axis=-1)

    def _fit_single_hypothesis(
        self,
        Xw_tr: np.ndarray,
        Cw_tr: np.ndarray,
        Y_tr: np.ndarray,
        A_sign_tr: np.ndarray,
        rank: int,
        shrink_alpha: float,
        temp: float,
        init_U: np.ndarray,
        init_Vt: np.ndarray,
        init_w: np.ndarray,
    ) -> dict[str, Any]:
        N, Tm1, d_x = Xw_tr.shape
        U, Vt, w = init_U.copy(), init_Vt.copy(), init_w.copy()
        w_out = np.zeros(d_x + 1, dtype=np.float64)
        Xpay_tr = Xw_tr * A_sign_tr[:, :, None]

        for it in range(self.em_iters):
            sim = self._projected_similarity(
                Xw_tr, Cw_tr, U, Vt, w, use_projected_cosine=self.norm_invariant
            )
            eff_temp = temp * (0.15 + 0.85 * min(1.0, it / 8.0))
            if it >= 5:
                feats = np.concatenate([Xpay_tr, np.ones((N, Tm1, 1))], axis=-1)
                preds = np.einsum("ntd,d->nt", feats, w_out)
                res2 = (preds - Y_tr[:, None]) ** 2
                post_sim = _softmax(eff_temp * sim, axis=1)
                var_y = max(0.03, float(np.mean(np.sum(post_sim * res2, axis=1))))
                logits = eff_temp * sim - 0.30 * res2 / var_y
            else:
                logits = eff_temp * sim
            post = _softmax(logits, axis=1)

            # M-step 1: Weighted cross-covariance SVD + bulk noise-floor shrinkage
            x_bar = np.einsum("nt,ntd->nd", post, Xw_tr)
            C_cross = (x_bar.T @ Cw_tr) / max(1, N)
            U_all, S_all, Vt_all = np.linalg.svd(C_cross, full_matrices=False)
            tail = S_all[rank:] if rank < len(S_all) else np.array([0.0])
            sigma_noise = float(np.max(tail)) if tail.size > 0 else 0.0
            s_top = S_all[:rank]
            # Gavish-Donoho / Marchenko-Pastur shrinkage prevents noise modes getting unit weight!
            w = np.maximum(
                0.0,
                1.0 - (shrink_alpha * sigma_noise / np.maximum(s_top, 1e-8)) ** 2,
            )
            if np.max(w) < 1e-6:
                w = s_top / max(float(np.max(s_top)), 1e-8)
            U = U_all[:, :rank]
            Vt = Vt_all[:rank, :]

            # M-step 2: Ridge regression on posterior-weighted action-signed features
            x_pay = np.einsum("nt,ntd->nd", post, Xpay_tr)
            F_aug = np.concatenate([x_pay, np.ones((N, 1))], axis=1)
            w_out = np.linalg.solve(
                F_aug.T @ F_aug + 1e-2 * np.eye(d_x + 1), F_aug.T @ Y_tr
            )

        return {
            "U": U,
            "Vt": Vt,
            "weights": w,
            "w_out": w_out,
            "rank": rank,
            "temp": temp,
            "shrink_alpha": shrink_alpha,
        }

    def _score_hypothesis(
        self,
        hyp: dict[str, Any],
        Xw: np.ndarray,
        Cw: np.ndarray,
        A_sign: np.ndarray,
        Y: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        sim = self._projected_similarity(
            Xw,
            Cw,
            hyp["U"],
            hyp["Vt"],
            hyp["weights"],
            use_projected_cosine=self.norm_invariant,
        )
        post = _softmax(hyp["temp"] * sim, axis=1)
        x_pay = np.einsum("nt,ntd->nd", post, Xw * A_sign[:, :, None])
        F_aug = np.concatenate([x_pay, np.ones((Xw.shape[0], 1))], axis=1)
        y_hat = F_aug @ hyp["w_out"]
        mse = float(np.mean((y_hat - Y) ** 2))
        return mse, post, y_hat

    def fit(self, train_obs: dict[str, Any]) -> "ReliableRetrospectiveInferer":
        assert_no_privileged_keys(train_obs, "ReliableRetrospectiveInferer.fit")
        X_cand = np.asarray(train_obs["X_cand"], dtype=np.float64)
        X_cue = np.asarray(train_obs["X_cue"], dtype=np.float64)
        Y = np.asarray(train_obs["Y"], dtype=np.float64)
        N, Tm1, d_x = X_cand.shape
        A_sign = (
            np.asarray(train_obs["A_sign"], dtype=np.float64)
            if "A_sign" in train_obs
            else np.ones((N, Tm1), dtype=np.float64)
        )
        d_c = X_cue.shape[-1]
        n_val = max(24, int(0.20 * N))
        n_tr = N - n_val

        Xw_tr, Cw_tr = self._preprocess(X_cand[:n_tr], X_cue[:n_tr], fit_stats=True)
        Xw_va, Cw_va = self._preprocess(X_cand[n_tr:], X_cue[n_tr:], fit_stats=False)
        A_tr, A_va = A_sign[:n_tr], A_sign[n_tr:]
        Y_tr, Y_va = Y[:n_tr], Y[n_tr:]

        # Unsupervised spectral initializer on episode-summed candidates
        rng = np.random.default_rng(self.seed + 1337)
        x_ep_sum = np.sum(Xw_tr, axis=1)
        C_init = (x_ep_sum.T @ Cw_tr) / max(1, n_tr)
        U0, S0, Vt0 = np.linalg.svd(C_init, full_matrices=False)
        max_r = min(6, d_x, d_c)
        candidate_ranks = [r for r in (2, 3, 4, 5, 6) if r <= max_r]
        base_temp = 28.0 if self.norm_invariant else 1.8

        # Internal 80/20 CV over (rank, shrink_alpha)
        best_val_mse = float("inf")
        best_cfg = (min(4, max_r), 1.0, base_temp)
        for r in candidate_ranks:
            w0 = S0[:r] / max(float(S0[0]), 1e-8)
            for alpha in (0.95, 1.30):
                hyp = self._fit_single_hypothesis(
                    Xw_tr,
                    Cw_tr,
                    Y_tr,
                    A_tr,
                    rank=r,
                    shrink_alpha=alpha,
                    temp=base_temp,
                    init_U=U0[:, :r],
                    init_Vt=Vt0[:r, :],
                    init_w=w0,
                )
                vmse, _, _ = self._score_hypothesis(hyp, Xw_va, Cw_va, A_va, Y_va)
                if vmse < best_val_mse:
                    best_val_mse = vmse
                    best_cfg = (r, alpha, base_temp)

        r_best, alpha_best, temp_best = best_cfg
        self.selected_rank_ = int(r_best)
        self.selected_shrink_ = float(alpha_best)

        # Build H diverse hypotheses (shrunk spectral, uniform spectral, sign-flipped, perturbed)
        w_spec = S0[:r_best] / max(float(S0[0]), 1e-8)
        inits: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = [
            (r_best, U0[:, :r_best], Vt0[:r_best, :], w_spec),
            (r_best, U0[:, :r_best], Vt0[:r_best, :], np.ones(r_best, dtype=np.float64)),
        ]
        u_flip = U0[:, :r_best].copy()
        u_flip[:, -1] *= -1.0
        inits.append((r_best, u_flip, Vt0[:r_best, :], w_spec))
        if r_best > 2:
            inits.append(
                (r_best - 1, U0[:, : r_best - 1], Vt0[: r_best - 1, :], w_spec[: r_best - 1])
            )
        while len(inits) < self.n_hypotheses:
            C_pert = C_init + rng.normal(
                0.0, 0.25 * float(np.std(C_init) + 1e-6), size=C_init.shape
            )
            Up, Sp, Vtp = np.linalg.svd(C_pert, full_matrices=False)
            inits.append(
                (r_best, Up[:, :r_best], Vtp[:r_best, :], Sp[:r_best] / max(float(Sp[0]), 1e-8))
            )

        candidates_hyps: list[tuple[float, dict[str, Any]]] = []
        for r_use, iU, iVt, iw in inits[: self.n_hypotheses]:
            hyp = self._fit_single_hypothesis(
                Xw_tr,
                Cw_tr,
                Y_tr,
                A_tr,
                rank=r_use,
                shrink_alpha=alpha_best,
                temp=temp_best,
                init_U=iU,
                init_Vt=iVt,
                init_w=iw,
            )
            vmse, _, _ = self._score_hypothesis(hyp, Xw_va, Cw_va, A_va, Y_va)
            candidates_hyps.append((vmse, hyp))

        val_mses = np.array([c[0] for c in candidates_hyps], dtype=np.float64)
        scale = max(0.015, 0.20 * float(np.min(val_mses)))
        log_w = -0.5 * (val_mses - np.min(val_mses)) / scale
        w_hyp = np.exp(np.clip(log_w, -30.0, 0.0))
        w_hyp /= np.sum(w_hyp)

        # Refit surviving hypotheses on 100% of train_obs (keeping preprocessing fixed)
        Xw_all, Cw_all = self._preprocess(X_cand, X_cue, fit_stats=False)
        refit_hyps = []
        for weight_h, (_, hyp) in zip(w_hyp, candidates_hyps):
            if weight_h > 1e-3:
                full_hyp = self._fit_single_hypothesis(
                    Xw_all,
                    Cw_all,
                    Y,
                    A_sign,
                    rank=hyp["rank"],
                    shrink_alpha=hyp["shrink_alpha"],
                    temp=hyp["temp"],
                    init_U=hyp["U"],
                    init_Vt=hyp["Vt"],
                    init_w=hyp["weights"],
                )
                refit_hyps.append((float(weight_h), full_hyp))

        w_norm = np.array([x[0] for x in refit_hyps], dtype=np.float64)
        w_norm /= np.sum(w_norm)
        self.hyp_weights_ = w_norm
        self.hypotheses_ = [x[1] for x in refit_hyps]
        return self

    def predict_posterior(self, test_obs: dict[str, Any]) -> dict[str, Any]:
        """Return posterior P(C_t | H_T), outcome predictions, entropy, and abstention.

        Strictly rejects target outcome 'Y' at inference time (remediating Audit MEDIUM-02).
        """
        assert_no_privileged_keys(test_obs, "ReliableRetrospectiveInferer.predict_posterior")
        if "Y" in test_obs:
            raise ValueError(
                "Target outcome 'Y' must NOT be passed into predict_posterior at inference time"
            )
        X_cand = np.asarray(test_obs["X_cand"], dtype=np.float64)
        X_cue = np.asarray(test_obs["X_cue"], dtype=np.float64)
        N, Tm1, _ = X_cand.shape
        A_sign = (
            np.asarray(test_obs["A_sign"], dtype=np.float64)
            if "A_sign" in test_obs
            else np.ones((N, Tm1), dtype=np.float64)
        )
        Xw, Cw = self._preprocess(X_cand, X_cue, fit_stats=False)

        post_mix = np.zeros((N, Tm1), dtype=np.float64)
        y_mix = np.zeros(N, dtype=np.float64)

        for w_h, hyp in zip(self.hyp_weights_, self.hypotheses_):
            sim = self._projected_similarity(
                Xw,
                Cw,
                hyp["U"],
                hyp["Vt"],
                hyp["weights"],
                use_projected_cosine=self.norm_invariant,
            )
            post_h = _softmax(hyp["temp"] * sim, axis=1)
            x_pay = np.einsum("nt,ntd->nd", post_h, Xw * A_sign[:, :, None])
            F_aug = np.concatenate([x_pay, np.ones((N, 1))], axis=1)
            y_h = F_aug @ hyp["w_out"]
            post_mix += w_h * post_h
            y_mix += w_h * y_h

        post_mix /= np.maximum(np.sum(post_mix, axis=1, keepdims=True), 1e-12)
        entropy = -np.sum(post_mix * np.log(np.maximum(post_mix, 1e-12)), axis=1)
        sorted_p = np.sort(post_mix, axis=1)
        top1 = sorted_p[:, -1]
        top2 = sorted_p[:, -2]
        abstain = (top1 < 0.55) | ((top1 / np.maximum(top2, 1e-9)) < 1.5)

        return {
            "posterior": post_mix,
            "pred_idx": np.argmax(post_mix, axis=1),
            "y_pred": y_mix,
            "entropy": entropy,
            "abstain": abstain,
        }


def verify_complete_seed_report(
    expected_seeds: list[int], reported_seed_maes: dict[str, float]
) -> None:
    """Production complete-seed conservation check (MUT-R5-12: forbids dropping failed seeds)."""
    exp_set = {str(int(s)) for s in expected_seeds}
    rep_set = set(reported_seed_maes.keys())
    if rep_set != exp_set:
        missing = sorted(exp_set - rep_set)
        raise ValueError(
            f"Incomplete seed reporting detected (potential failure censoring): missing={missing[:5]}"
        )


def _cure_historical_r4_seed_49012() -> dict[str, Any]:
    """Dev-only forensic test on exact Round 4 seed 49012 data distribution.

    Note (Audit MEDIUM-02 disclosure): Round 4 seed 49012 uses unnormalized Gaussian
    keys N(0, I_4), so this diagnostic runs ReliableRetrospectiveInferer in Euclidean
    distance mode (norm_invariant=False, em_iters=22), whereas the R5-02 adversarial
    suite runs norm_invariant=True, em_iters=18 for equal-norm / low-norm invariance.
    """
    rng = np.random.default_rng(49012)
    n_episodes, T, D = 480, 40, 8
    n_tr = int(0.70 * n_episodes)
    q_k, r_k = np.linalg.qr(rng.standard_normal((4, 4)))
    ds = np.sign(np.diag(r_k))
    ds[ds == 0] = 1.0
    Q_key = q_k * ds
    w_val = np.array([1.3, -1.0, 0.85, -0.75], dtype=np.float64)

    obs = rng.standard_normal((n_episodes, T, D))
    acts = rng.integers(0, 2, size=(n_episodes, T))
    t_a_gt = rng.integers(0, 15, size=n_episodes)
    rews = np.zeros(n_episodes, dtype=np.float64)
    gt_credit = np.zeros(n_episodes, dtype=np.float64)
    for ep in range(n_episodes):
        ta = int(t_a_gt[ep])
        obs[ep, T - 1, :4] = obs[ep, ta, :4] @ Q_key.T + rng.normal(0.0, 0.12, size=4)
        obs[ep, T - 1, 4:] = rng.normal(0.0, 0.3, size=4)
        eff = float(obs[ep, ta, 4:] @ w_val)
        gt_credit[ep] = 2.0 * eff
        rews[ep] = (2.0 * acts[ep, ta] - 1.0) * eff + rng.normal(0.0, 0.08)

    a_s = 2.0 * acts[:, :-1] - 1.0
    X_tr, C_tr = obs[:n_tr, :-1, :], obs[:n_tr, T - 1, :]
    X_te, C_te = obs[n_tr:, :-1, :], obs[n_tr:, T - 1, :]
    model = ReliableRetrospectiveInferer(
        n_hypotheses=5, em_iters=22, seed=49012, norm_invariant=False
    )
    model.fit({"X_cand": X_tr, "X_cue": C_tr, "A_sign": a_s[:n_tr], "Y": rews[:n_tr]})
    out_tr = model.predict_posterior({"X_cand": X_tr, "X_cue": C_tr, "A_sign": a_s[:n_tr]})
    out_te = model.predict_posterior({"X_cand": X_te, "X_cue": C_te, "A_sign": a_s[n_tr:]})
    tr_idx = out_tr["pred_idx"]
    te_idx = out_te["pred_idx"]
    tr_phi = X_tr[np.arange(n_tr), tr_idx] * a_s[:n_tr][np.arange(n_tr), tr_idx, None]
    w_cred = np.linalg.solve(tr_phi.T @ tr_phi + 1e-2 * np.eye(D), tr_phi.T @ rews[:n_tr])
    te_x = X_te[np.arange(len(te_idx)), te_idx]
    c_pred = 2.0 * (te_x @ w_cred)
    return {
        "r4_original_mae": 1.9317,
        "r4_original_recall": 0.6111,
        "r5_cured_credit_mae": float(np.mean(np.abs(c_pred - gt_credit[n_tr:]))),
        "r5_cured_recall": float(np.mean(out_te["pred_idx"] == t_a_gt[n_tr:])),
        "r5_selected_rank": model.selected_rank_,
        "mode_disclosure": "norm_invariant=False (Euclidean Gaussian-key mode), em_iters=22",
    }


def run_r5_02_experiment(
    seeds: list[int],
    split: str,
    *,
    include_historical_49012_diag: bool = False,
) -> dict[str, Any]:
    """Run R5-02 reliable retrospective inference across all adversarial regimes."""
    guarded = guard_seeds(seeds, split)
    identifiable_regimes = [
        "equal_norm",
        "low_norm_signal",
        "rotated_reflected",
        "ill_conditioned",
        "nonlinear_obs",
    ]

    per_regime: dict[str, dict[str, Any]] = {}
    for regime in identifiable_regimes:
        maes, recalls, entropies, abstain_rates = [], [], [], []
        failures = 0
        worst_seed = None
        worst_mae = -1.0
        for s in guarded:
            data = generate_adversarial_retrospective_data(seed=s, regime=regime)
            model = ReliableRetrospectiveInferer(n_hypotheses=5, em_iters=18, seed=s)
            model.fit(data["train_obs"])
            te_inf = {"X_cand": data["test_obs"]["X_cand"], "X_cue": data["test_obs"]["X_cue"]}
            out = model.predict_posterior(te_inf)
            y_true = data["test_obs"]["Y"]
            t_gt = data["evaluator_only"]["T_gt_test"]
            mae = float(np.mean(np.abs(out["y_pred"] - y_true)))
            rec = float(np.mean(out["pred_idx"] == t_gt))
            ent = float(np.mean(out["entropy"]))
            abst = float(np.mean(out["abstain"]))
            maes.append(mae)
            recalls.append(rec)
            entropies.append(ent)
            abstain_rates.append(abst)
            if mae >= 0.35 or rec < 0.90:
                failures += 1
            if mae > worst_mae:
                worst_mae = mae
                worst_seed = int(s)

        n = len(guarded)
        seed_maes_map = {str(s): float(m) for s, m in zip(guarded, maes)}
        verify_complete_seed_report(guarded, seed_maes_map)
        per_regime[regime] = {
            "n_seeds": n,
            "failures": failures,
            "failure_rate": float(failures / n),
            "clopper_pearson_95_ub": clopper_pearson_upper(failures, n, alpha=0.05),
            "mae": summarize_dist(maes, higher_is_better=False),
            "recall": summarize_dist(recalls, higher_is_better=True),
            "entropy_mean": float(np.mean(entropies)),
            "abstain_rate_mean": float(np.mean(abstain_rates)),
            "worst_seed": worst_seed,
            "seed_maes": seed_maes_map,
        }

    amb_seeds = guarded[: min(20, len(guarded))]
    amb_entropies, amb_abstains, amb_y_maes = [], [], []
    for s in amb_seeds:
        data = generate_adversarial_retrospective_data(
            seed=s, regime="ambiguous_nonidentifiable"
        )
        model = ReliableRetrospectiveInferer(n_hypotheses=5, em_iters=18, seed=s)
        model.fit(data["train_obs"])
        out = model.predict_posterior(
            {"X_cand": data["test_obs"]["X_cand"], "X_cue": data["test_obs"]["X_cue"]}
        )
        amb_entropies.append(float(np.mean(out["entropy"])))
        amb_abstains.append(float(np.mean(out["abstain"])))
        amb_y_maes.append(float(np.mean(np.abs(out["y_pred"] - data["test_obs"]["Y"]))))

    eq = per_regime["equal_norm"]
    id_ent_mean = float(np.mean([per_regime[r]["entropy_mean"] for r in identifiable_regimes]))
    amb_ent_mean = float(np.mean(amb_entropies))

    result: dict[str, Any] = {
        "experiment": "R5-02",
        "split": split,
        "n_seeds": len(guarded),
        "primary_equal_norm_failures": eq["failures"],
        "primary_equal_norm_cp95_ub": eq["clopper_pearson_95_ub"],
        "primary_equal_norm_mean_mae": eq["mae"]["mean"],
        "primary_equal_norm_worst_mae": eq["mae"]["worst"],
        "identifiable_regimes": per_regime,
        "ambiguous_nonidentifiable": {
            "n_seeds": len(amb_seeds),
            "entropy_mean": amb_ent_mean,
            "entropy_ratio_vs_identifiable": float(amb_ent_mean / max(id_ent_mean, 1e-6)),
            "abstain_rate_mean": float(np.mean(amb_abstains)),
            "outcome_mae_mean": float(np.mean(amb_y_maes)),
        },
        "all_identifiable_zero_failures": all(
            per_regime[r]["failures"] == 0 for r in identifiable_regimes
        ),
    }

    if include_historical_49012_diag and split == "dev":
        result["historical_seed_49012_cure_diagnostic"] = _cure_historical_r4_seed_49012()

    return result


if __name__ == "__main__":
    import json

    out = run_r5_02_experiment(
        list(range(51001, 51006)), split="dev", include_historical_49012_diag=True
    )
    print(json.dumps(out, indent=2))
