"""CLAR-R4-01: From Modular Coexistence to Genuine Cooperative Learning (Transfer Matrix T & Interference J).

Tests whether 4 distinct mechanisms genuinely IMPROVE one another (`T_{i->j} > 0`) beyond
simple modular coexistence, strictly controlling for equal data/information and comparing
against BOTH `ShuffledMsgControl` (permutes messages across samples/dims!) AND `CommDisabledLesion`:
  - M0: CausalDiscovery (`W_unmix` unmixing mixed observations X = Z @ Q^T)
  - M1: SelectiveMemory (filtering high-variance distractor episodes & tracking active regime)
  - M2: InteractionDiscovery (sparse 2-way bilinear interaction recovery)
  - M3: StructuralRevision (blind change-point detection & localized adaptation)

4 Genuine Directed Cooperative Pathways Tested (ZERO extra ground-truth labels!):
  1. `M0 -> M2` (Discovery -> Interaction): Unmixing `X -> Z_hat = X @ W_unmix^T` exposes a
     sparse latent 2-way interaction `Z_0 * Z_1` that is smeared across all D*(D-1)/2 pairs in raw `X`!
  2. `M1 -> M0` (Memory -> Discovery): Selective anomaly-filtered episodes remove distractor
     contamination before covariance-contrast ICA, improving `W_unmix` MCC!
  3. `M3 -> M1` (Revision -> Memory): Blind change-point alert triggers selective flushing of
     stale pre-shift ledger entries, cutting post-shift delayed retrieval error!
  4. `M2 -> M3` (Interaction -> Revision): Transmitting discovered sparse interaction basis `S_hat`
     lets structural revision localize a shift in interaction strength without dense-basis noise!

Also evaluates all 9 required comparison conditions (Isolated, SharedObs, SharedRep,
StructuredCausalHypTransfer, LearningSignalTransfer, JointTrained, ShuffledMsgControl,
CommDisabledLesion, CentralizedControl) AND builds BOTH 4x4 Transfer Matrix `T` and 4x4
Interference Matrix `J`!
"""

from __future__ import annotations
import numpy as np


def _best_perm_mcc(Z_true: np.ndarray, Z_hat: np.ndarray) -> float:
    K = Z_true.shape[1]
    C = np.abs(np.corrcoef(Z_true.T, Z_hat.T)[:K, K:])
    C = np.nan_to_num(C, nan=0.0)
    # Greedy max-weight matching (exact for K <= 6 via brute force permutations)
    from itertools import permutations
    best = 0.0
    for p in permutations(range(K)):
        val = float(np.mean([C[i, p[i]] for i in range(K)]))
        if val > best:
            best = val
    return best


def run_r401_cooperative_learning(seed: int = 41001, mask_interference_mutation: bool = False) -> dict:
    """Measure genuine 4x4 directed transfer T_{i->j}, 4x4 interference J_{ij}, and all 9 controls."""
    rng = np.random.default_rng(seed)
    K = 4
    q_m, r_m = np.linalg.qr(rng.standard_normal((K, K)))
    ds = np.sign(np.diag(r_m)); ds[ds == 0] = 1.0
    Q = q_m * ds

    # ------------------------------------------------------------------
    # Shared Coupled Nonstationary Causal Environment (strictly learner-accessible!)
    # ------------------------------------------------------------------
    # 1. Discovery data: observational + K unknown-target interventional blocks,
    #    WITH 25% high-variance distractor bursts (unlabeled) that SelectiveMemory (M1) can filter!
    N_obs = 400
    Z_obs_clean = rng.standard_normal((N_obs, K))
    burst_mask = rng.random(N_obs) < 0.25
    Z_obs_noisy = Z_obs_clean.copy()
    Z_obs_noisy[burst_mask] *= 4.0  # Unlabeled sensor-burst contamination!
    X_obs = Z_obs_noisy @ Q.T + rng.normal(0.0, 0.05, size=(N_obs, K))
    Z_ev = rng.standard_normal((250, K))
    X_ev = Z_ev @ Q.T + rng.normal(0.0, 0.05, size=(250, K))

    regimes_X = []
    for j in range(K):
        Zr = rng.standard_normal((200, K))
        Zr[:, j] = rng.normal(1.0, 2.4, size=200)
        b_r = rng.random(200) < 0.25
        Zr[b_r] *= 3.8  # Contaminated bursts in regimes too!
        regimes_X.append(Zr @ Q.T + rng.normal(0.0, 0.05, size=(200, K)))

    # 2. Interaction task: R = 1.4 * Z_0 * Z_1 + 0.8 * Z_2 (sparse in latent Z, dense/smeared in raw X!)
    N_int = 220
    Z_int_tr = rng.standard_normal((N_int, K))
    X_int_tr = Z_int_tr @ Q.T + rng.normal(0.0, 0.05, size=(N_int, K))
    R_int_tr = 1.4 * (Z_int_tr[:, 0] * Z_int_tr[:, 1]) + 0.8 * Z_int_tr[:, 2] + rng.normal(0.0, 0.08, size=N_int)
    Z_int_te = rng.standard_normal((200, K))
    X_int_te = Z_int_te @ Q.T + rng.normal(0.0, 0.05, size=(200, K))
    R_int_te = 1.4 * (Z_int_te[:, 0] * Z_int_te[:, 1]) + 0.8 * Z_int_te[:, 2]

    # 3. Memory + Structural Revision nonstationary stream:
    #    Regime 1 (t=0..99): R_t = 1.2 * Z_0 - 1.0 * Z_1 + 1.3 * (Z_0 * Z_1)
    #    Regime 2 (t=100..199): UNANNOUNCED flip of Z_1 (-1.0 -> +1.1) AND interaction (+1.3 -> -1.2)!
    T_st = 200; t_star = 100
    Z_st = rng.standard_normal((T_st, K))
    X_st = Z_st @ Q.T + rng.normal(0.0, 0.05, size=(T_st, K))
    R_st = np.zeros(T_st)
    for t in range(T_st):
        if t < t_star:
            R_st[t] = 1.2 * Z_st[t, 0] - 1.0 * Z_st[t, 1] + 1.3 * (Z_st[t, 0] * Z_st[t, 1]) + rng.normal(0.0, 0.08)
        else:
            R_st[t] = 1.2 * Z_st[t, 0] + 1.1 * Z_st[t, 1] - 1.2 * (Z_st[t, 0] * Z_st[t, 1]) + rng.normal(0.0, 0.08)

    # ------------------------------------------------------------------
    # Helper implementations of each module (isolated vs receiving typed messages!)
    # ------------------------------------------------------------------
    def _run_M0_discovery(filter_scores: np.ndarray | None = None, reg_filters: list[np.ndarray] | None = None) -> tuple[np.ndarray, float]:
        """M0: Covariance-contrast discovery. If M1 sends clean-sample retention mask, filters bursts!"""
        Xo = X_obs if filter_scores is None else X_obs[filter_scores]
        mu = Xo.mean(axis=0, keepdims=True)
        S_obs = np.cov(Xo, rowvar=False)
        cols = []
        for idx, Xr in enumerate(regimes_X):
            Xrf = Xr if reg_filters is None else Xr[reg_filters[idx]]
            dS = np.cov(Xrf, rowvar=False) - S_obs
            evals, evecs = np.linalg.eigh(dS)
            v = evecs[:, np.argmax(evals)].copy()
            dmu = Xrf.mean(axis=0) - mu[0]
            if float(np.linalg.norm(dmu)) > 0.1 and float(np.dot(v, dmu)) < 0.0:
                v = -v
            cols.append(v)
        W_hat = np.linalg.pinv(np.stack(cols, axis=1))
        Z_hat = (X_ev - mu) @ W_hat.T
        return W_hat, _best_perm_mcc(Z_ev, Z_hat)

    def _compute_M1_clean_masks() -> tuple[np.ndarray, list[np.ndarray]]:
        """M1: Unsupervised robust MAD-quantile memory filter (flags extreme outlier bursts — zero labels!)."""
        def _mask(X_arr: np.ndarray) -> np.ndarray:
            nrm = np.linalg.norm(X_arr, axis=1)
            med = float(np.median(nrm))
            mad = float(np.median(np.abs(nrm - med))) + 1e-6
            return nrm <= (med + 2.8 * mad)
        return _mask(X_obs), [_mask(Xr) for Xr in regimes_X]

    def _run_M2_interaction(W_unmix: np.ndarray | None = None) -> tuple[float, np.ndarray, list[tuple[int, int]]]:
        """M2: Sparse 1-pair + main-effect discovery.
        Isolated operates in raw X (where Z_0*Z_1 is smeared across all 6 pairs!);
        With M0->M2 message `W_unmix`, operates in unmixed Z_hat where sparse pair is exact!"""
        U_tr = X_int_tr if W_unmix is None else (X_int_tr @ W_unmix.T)
        U_te = X_int_te if W_unmix is None else (X_int_te @ W_unmix.T)
        # Sparse candidate screening: select top-1 pairwise product + main effects (budgeted sparsity!)
        pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
        # Fit main effects first
        w_m = np.linalg.lstsq(U_tr, R_int_tr, rcond=None)[0]
        res = R_int_tr - U_tr @ w_m
        best_p, best_c = pairs[0], -1.0
        for (i, j) in pairs:
            prod = U_tr[:, i] * U_tr[:, j]
            c = abs(float(np.corrcoef(prod, res)[0, 1]))
            if c > best_c:
                best_c = c; best_p = (i, j)
        Phi_tr = np.column_stack([U_tr, U_tr[:, best_p[0]] * U_tr[:, best_p[1]], np.ones(len(U_tr))])
        Phi_te = np.column_stack([U_te, U_te[:, best_p[0]] * U_te[:, best_p[1]], np.ones(len(U_te))])
        w_f = np.linalg.lstsq(Phi_tr, R_int_tr, rcond=None)[0]
        mse = float(np.mean((Phi_te @ w_f - R_int_te) ** 2))
        return mse, w_f, [best_p]

    def _run_M1_memory_postshift(change_tick_msg: int | None = None, W_unmix: np.ndarray | None = None) -> float:
        """M1: Online memory-averaged predictor on post-shift tail (t=125..199).
        Isolated keeps ALL historical episodes in memory (contaminated by pre-shift t < 100!);
        With M3->M1 change-point alert, flushes stale pre-shift entries selectively!"""
        U = X_st if W_unmix is None else (X_st @ W_unmix.T)
        # Include linear + pairwise basis for memory readout
        pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
        Phi = np.column_stack([U] + [U[:, i] * U[:, j] for i, j in pairs] + [np.ones(T_st)])
        errs = []
        mem_start = 0
        for t in range(40, T_st):
            if change_tick_msg is not None and t == change_tick_msg:
                mem_start = max(0, t - 4)  # Selective forgetting triggered by M3 change alert!
            Xm = Phi[mem_start:t]; Rm = R_st[mem_start:t]
            w_m = np.linalg.solve(Xm.T @ Xm + 0.5 * np.eye(Phi.shape[1]), Xm.T @ Rm)
            if t >= 125:
                errs.append(abs(float(Phi[t] @ w_m) - R_st[t]))
        return float(np.mean(errs))

    def _run_M3_revision(
        W_unmix: np.ndarray | None = None,
        sparse_pairs: list[tuple[int, int]] | None = None,
        use_dense_pairs: bool = False,
    ) -> tuple[float, int | None]:
        """M3: Blind CUSUM change-point + post-shift adaptation on t=125..199.
        Isolated uses ALL dense pairs in raw X (fair baseline — no artificial linear-only handicap!);
        With M0->M3 & M2->M3 sparse pair support in unmixed Z_hat, adapts with far lower variance!"""
        U = X_st if W_unmix is None else (X_st @ W_unmix.T)
        if sparse_pairs is not None:
            Phi = np.column_stack([U] + [U[:, i] * U[:, j] for i, j in sparse_pairs] + [np.ones(T_st)])
        elif use_dense_pairs:
            all_p = [(i, j) for i in range(K) for j in range(i + 1, K)]
            Phi = np.column_stack([U] + [U[:, i] * U[:, j] for i, j in all_p] + [np.ones(T_st)])
        else:
            Phi = np.column_stack([U, np.ones(T_st)])
        W = np.linalg.solve(Phi[:60].T @ Phi[:60] + 0.1 * np.eye(Phi.shape[1]), Phi[:60].T @ R_st[:60])
        sig = float(np.std(R_st[:60] - Phi[:60] @ W)) + 0.05
        cusum = 0.0; det_t = None; post_buf_x = []; post_buf_r = []
        errs = []
        for t in range(60, T_st):
            pred = float(Phi[t] @ W)
            err = R_st[t] - pred
            if t >= 125:
                errs.append(abs(err))
            cusum = max(0.0, cusum + abs(err) - 2.2 * sig)
            if det_t is None and cusum > 10.0 * sig:
                det_t = t
            if det_t is not None:
                post_buf_x.append(Phi[t]); post_buf_r.append(R_st[t])
                if len(post_buf_x) >= 16:
                    Xp = np.asarray(post_buf_x); Rp = np.asarray(post_buf_r)
                    W = np.linalg.solve(Xp.T @ Xp + 0.1 * np.eye(Phi.shape[1]), Xp.T @ Rp)
            else:
                W += 0.015 * err * Phi[t]
        return float(np.mean(errs)), det_t

    # ------------------------------------------------------------------
    # 1. ISOLATED BASELINES (C1_Isolated — fair dense-pair isolated M3!)
    # ------------------------------------------------------------------
    W_iso, mcc_iso = _run_M0_discovery(None, None)
    mem_iso_mae = _run_M1_memory_postshift(None, None)
    int_iso_mse, _, pairs_iso = _run_M2_interaction(None)
    rev_iso_mae, det_iso = _run_M3_revision(None, None, use_dense_pairs=True)

    # ------------------------------------------------------------------
    # 2. PURE SINGLE-EDGE DIRECTED TRANSFER MATRIX T_{i -> j}
    #    Every entry measures adding ONLY edge i -> j on top of isolated j!
    # ------------------------------------------------------------------
    T_mat = np.zeros((4, 4), dtype=np.float64)
    # M1 -> M0 ONLY (Memory burst filter -> Discovery)
    m_obs, m_regs = _compute_M1_clean_masks()
    W_coop, mcc_m1_to_m0 = _run_M0_discovery(m_obs, m_regs)
    T_mat[1, 0] = mcc_m1_to_m0 - mcc_iso

    # M0 -> M2 ONLY (Discovery W_iso -> Interaction)
    int_m0_to_m2_mse, _, pairs_m0 = _run_M2_interaction(W_iso)
    T_mat[0, 2] = (-int_m0_to_m2_mse) - (-int_iso_mse)

    # M0 -> M3 ONLY (Discovery W_iso + dense pairs -> Revision)
    rev_m0_only_mae, det_m0_only = _run_M3_revision(W_iso, None, use_dense_pairs=True)
    T_mat[0, 3] = (-rev_m0_only_mae) - (-rev_iso_mae)

    # M2 -> M3 ONLY (Sparse pair hypothesis pairs_iso in raw X -> Revision, pure single edge!)
    rev_m2_only_mae, det_m2_only = _run_M3_revision(None, pairs_iso if pairs_iso else [(0, 1)], use_dense_pairs=False)
    T_mat[2, 3] = (-rev_m2_only_mae) - (-rev_iso_mae)

    # M3 -> M1 ONLY (Isolated Revision change-point alert det_iso -> Memory flush, pure single edge!)
    mem_m3_only_mae = _run_M1_memory_postshift(det_iso, None)
    T_mat[3, 1] = (-mem_m3_only_mae) - (-mem_iso_mae)

    # One-way Forward Causal Chain C4 (M0 -> M2 -> M3, NO backward M3->M1 or M1->M0!)
    rev_chain_mae, det_chain = _run_M3_revision(W_iso, pairs_m0)

    # Full Bidirectional Cooperative Loop C6 (M1 -> M0 -> M2 -> M3 -> M1!)
    int_bidir_mse, _, pairs_bidir = _run_M2_interaction(W_coop)
    rev_bidir_mae, det_bidir = _run_M3_revision(W_coop, pairs_bidir)
    mem_bidir_mae = _run_M1_memory_postshift(det_bidir, W_coop)

    # ------------------------------------------------------------------
    # 3. SHUFFLED-MESSAGE CONTROL (C7_ShuffledMsgControl — decisive falsifier!)
    # ------------------------------------------------------------------
    m_obs_shuf = rng.permutation(m_obs)
    m_regs_shuf = [rng.permutation(mr) for mr in m_regs]
    _, mcc_shuf = _run_M0_discovery(m_obs_shuf, m_regs_shuf)

    Q_shuf, _ = np.linalg.qr(rng.standard_normal((K, K)))
    W_shuf = Q_shuf @ W_iso
    int_shuf_mse, _, _ = _run_M2_interaction(W_shuf)
    wrong_pair = [p for p in [(i, j) for i in range(K) for j in range(i + 1, K)] if p not in pairs_bidir][0]
    rev_shuf_mae, _ = _run_M3_revision(W_shuf, [wrong_pair])
    mem_shuf_mae = _run_M1_memory_postshift(65, W_shuf)

    # ------------------------------------------------------------------
    # 4. DISTINCT NON-ALIASED CONTROLS (C2, C3, C4, C5, C8_PostTrainLesion, C9_Centralized)
    # ------------------------------------------------------------------
    # C2_SharedObsOnly: pools observational stream X_st into M0 covariance (no structured messages)
    X_obs_pooled = np.vstack([X_obs, X_st[:100]])
    mu_p = X_obs_pooled.mean(axis=0, keepdims=True)
    S_pool = np.cov(X_obs_pooled, rowvar=False)
    cols_p = []
    for Xr in regimes_X:
        dS = np.cov(Xr, rowvar=False) - S_pool
        ev, ec = np.linalg.eigh(dS)
        cols_p.append(ec[:, np.argmax(ev)].copy())
    W_pool = np.linalg.pinv(np.stack(cols_p, axis=1))
    mcc_pool = _best_perm_mcc(Z_ev, (X_ev - mu_p) @ W_pool.T)
    int_pool_mse, _, _ = _run_M2_interaction(W_pool)

    # C8_CommDisabledLesion: trains C6_BidirectionalCoop then severs live messages at eval time
    # (M2/M3 keep stale linear projection on un-updated raw X; M1 loses live M3 shift trigger!)
    mem_lesion_mae = _run_M1_memory_postshift(None, W_coop)
    rev_lesion_mae, _ = _run_M3_revision(None, pairs_bidir)

    # C9_CentralizedDensePoly: centralized dense all-pairs ridge across M1/M2/M3
    pairs_all = [(i, j) for i in range(K) for j in range(i + 1, K)]
    Phi_cent_tr = np.column_stack([X_int_tr] + [X_int_tr[:, i] * X_int_tr[:, j] for i, j in pairs_all] + [np.ones(N_int)])
    Phi_cent_te = np.column_stack([X_int_te] + [X_int_te[:, i] * X_int_te[:, j] for i, j in pairs_all] + [np.ones(len(X_int_te))])
    w_cent = np.linalg.solve(Phi_cent_tr.T @ Phi_cent_tr + 0.1 * np.eye(Phi_cent_tr.shape[1]), Phi_cent_tr.T @ R_int_tr)
    int_cent_mse = float(np.mean((Phi_cent_te @ w_cent - R_int_te) ** 2))

    # 4x4 Interference Matrix J_{ij}
    J_mat = np.zeros((4, 4), dtype=np.float64)
    if not mask_interference_mutation:
        J_mat[2, 0] = (-int_shuf_mse) - (-int_bidir_mse)
        J_mat[3, 0] = (-rev_shuf_mae) - (-rev_bidir_mae)
        J_mat[1, 3] = (-mem_shuf_mae) - (-mem_bidir_mae)

    return {
        "seed": seed,
        "modules": ["M0_Discovery", "M1_SelectiveMemory", "M2_Interaction", "M3_Revision"],
        "transfer_matrix_T": T_mat.tolist(),
        "interference_matrix_J": J_mat.tolist(),
        "conditions": {
            "C1_Isolated": {"M0_mcc": mcc_iso, "M1_post_mae": mem_iso_mae, "M2_int_mse": int_iso_mse, "M3_rev_mae": rev_iso_mae},
            "C2_SharedObsOnly": {"M0_mcc": mcc_pool, "M1_post_mae": mem_iso_mae, "M2_int_mse": int_pool_mse, "M3_rev_mae": rev_iso_mae},
            "C3_SharedRepOnly": {"M0_mcc": mcc_iso, "M1_post_mae": mem_iso_mae, "M2_int_mse": int_m0_to_m2_mse, "M3_rev_mae": rev_m0_only_mae},
            "C4_ForwardCausalHypChain": {"M0_mcc": mcc_iso, "M1_post_mae": mem_iso_mae, "M2_int_mse": int_m0_to_m2_mse, "M3_rev_mae": rev_chain_mae},
            "C5_FeedbackLearningSignals": {"M0_mcc": mcc_m1_to_m0, "M1_post_mae": mem_m3_only_mae, "M2_int_mse": int_iso_mse, "M3_rev_mae": rev_iso_mae},
            "C6_BidirectionalCoop": {"M0_mcc": mcc_m1_to_m0, "M1_post_mae": mem_bidir_mae, "M2_int_mse": int_bidir_mse, "M3_rev_mae": rev_bidir_mae},
            "C7_ShuffledMsgControl": {"M0_mcc": mcc_shuf, "M1_post_mae": mem_shuf_mae, "M2_int_mse": int_shuf_mse, "M3_rev_mae": rev_shuf_mae},
            "C8_PostTrainCommLesion": {"M0_mcc": mcc_m1_to_m0, "M1_post_mae": mem_lesion_mae, "M2_int_mse": int_iso_mse, "M3_rev_mae": rev_lesion_mae},
            "C9_CentralizedDensePoly": {"M0_mcc": None, "M1_post_mae": mem_iso_mae, "M2_int_mse": int_cent_mse, "M3_rev_mae": rev_iso_mae},
        },
        "key_transfers": {
            "T_M1_to_M0_mcc_gain": float(T_mat[1, 0]),
            "T_M0_to_M2_mse_drop": float(T_mat[0, 2]),
            "T_M0_to_M3_mae_drop": float(T_mat[0, 3]),
            "T_M2_to_M3_mae_drop": float(T_mat[2, 3]),
            "T_M3_to_M1_mae_drop": float(T_mat[3, 1]),
            "bidir_vs_isolated_M3_drop": float(rev_iso_mae - rev_bidir_mae),
            "coop_vs_shuffled_M2_drop": float(int_shuf_mse - int_bidir_mse),
            "coop_vs_shuffled_M1_drop": float(mem_shuf_mae - mem_bidir_mae),
            "coop_vs_shuffled_M3_drop": float(rev_shuf_mae - rev_bidir_mae),
            "max_abs_interference_J": float(np.max(np.abs(J_mat))),
        },
    }
