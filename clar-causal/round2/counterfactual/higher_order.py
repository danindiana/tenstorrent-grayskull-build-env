"""CLAR-R2-06: Higher-Order and Nonadditive Causal Credit via Sparse Möbius Factorization (CR2-07).

Audit-Remediated Edition addressing HIGH-06 & MED-02:
  1. HIGH-06 FIX: Learner NEVER inspects `env["mechanism"]`! Domain type (binary vs. continuous)
     is detected strictly from observed action values `A` (`is_binary = np.all(np.isin(A, [0.0, 1.0]))`).
  2. MED-02 FIX:
     - Added `THRESHOLD` mechanism (3-factor threshold: fires iff sum >= 2)
     - Added `B00_ScalarCredit` and `B04_TensorFactorization` comparators
     - Separately reports `active_support_mobius_mae` (avoids 10x zero-dilution on 5-var sparse!)
       and `support_f1` alongside full `mobius_top_order_mae` and `cf_mse`!
"""

from __future__ import annotations
from itertools import combinations
import numpy as np


def exact_mobius_from_table(table: dict[tuple[int, ...], float], M: int) -> dict[tuple[int, ...], float]:
    """Exact discrete Möbius inversion: mu(S) = sum_{T subset S} (-1)^{|S|-|T|} f(T)."""
    all_subsets = [()]
    for r in range(1, M + 1):
        all_subsets.extend(combinations(range(M), r))
    mu: dict[tuple[int, ...], float] = {}
    for S in all_subsets:
        s_set = set(S)
        val = 0.0
        for T in all_subsets:
            if set(T).issubset(s_set):
                bits = tuple(1 if i in T else 0 for i in range(M))
                val += ((-1.0) ** (len(S) - len(T))) * table[bits]
        mu[S] = float(val)
    return mu


def exact_shapley_from_table(table: dict[tuple[int, ...], float], M: int) -> np.ndarray:
    """Exact cooperative Shapley value allocation of f(1..1) - f(0..0)."""
    import math
    phi = np.zeros(M, dtype=np.float64)
    fact_M = math.factorial(M)
    for i in range(M):
        others = [j for j in range(M) if j != i]
        for r in range(M):
            w = math.factorial(r) * math.factorial(M - r - 1) / fact_M
            for S in combinations(others, r):
                b0 = tuple(1 if j in S else 0 for j in range(M))
                b1 = tuple(1 if (j in S or j == i) else 0 for j in range(M))
                phi[i] += w * (table[b1] - table[b0])
    return phi


def generate_r206_env(mechanism: str, n_samples: int = 800, seed: int = 21001, noise_std: float = 0.08) -> dict:
    rng = np.random.default_rng(seed)

    if mechanism in ("AND", "OR", "XOR", "REDUNDANT_PATH", "INHIBITORY", "NECESSARY_INSUFF", "MULTI_SUFF"):
        M = 2
        A = rng.integers(0, 2, size=(n_samples, M)).astype(np.float64)
        a, b = A[:, 0], A[:, 1]
        tables = {
            "AND": {(0, 0): 0.0, (1, 0): 0.0, (0, 1): 0.0, (1, 1): 1.0},
            "OR": {(0, 0): 0.0, (1, 0): 1.0, (0, 1): 1.0, (1, 1): 1.0},
            "XOR": {(0, 0): 0.0, (1, 0): 1.0, (0, 1): 1.0, (1, 1): 0.0},
            "REDUNDANT_PATH": {(0, 0): 0.0, (1, 0): 0.9, (0, 1): 0.9, (1, 1): 0.95},
            "INHIBITORY": {(0, 0): 0.0, (1, 0): 1.0, (0, 1): 0.0, (1, 1): 0.0},
            "NECESSARY_INSUFF": {(0, 0): 0.0, (1, 0): 0.1, (0, 1): 0.1, (1, 1): 1.0},
            "MULTI_SUFF": {(0, 0): 0.0, (1, 0): 1.0, (0, 1): 1.0, (1, 1): 1.05},
        }
        tbl = tables[mechanism]
        y_clean = np.array([tbl[(int(ai), int(bi))] for ai, bi in zip(a, b)])
        y = y_clean + rng.normal(0.0, noise_std, size=n_samples)
        gt_mobius = exact_mobius_from_table(tbl, M)

    elif mechanism in ("SYNERGY_3AND", "PURE_SYNERGY_3XOR", "THRESHOLD"):
        M = 3
        A = rng.integers(0, 2, size=(n_samples, M)).astype(np.float64)
        tbl = {}
        for bits in [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]:
            if mechanism == "SYNERGY_3AND":
                tbl[bits] = float(bits[0] * bits[1] * bits[2])
            elif mechanism == "PURE_SYNERGY_3XOR":
                tbl[bits] = float((bits[0] + bits[1] + bits[2]) % 2)
            else:  # THRESHOLD: fires iff at least 2 of 3 causes active!
                tbl[bits] = 1.0 if sum(bits) >= 2 else 0.0
        y_clean = np.array([tbl[tuple(int(x) for x in row)] for row in A])
        y = y_clean + rng.normal(0.0, noise_std, size=n_samples)
        gt_mobius = exact_mobius_from_table(tbl, M)

    elif mechanism == "SPARSE_5VAR_ORDER3":
        M = 5
        A = rng.integers(0, 2, size=(n_samples, M)).astype(np.float64)
        y_clean = 1.2 * (A[:, 0] * A[:, 1] * A[:, 2]) + 0.8 * A[:, 3]
        y = y_clean + rng.normal(0.0, noise_std, size=n_samples)
        tbl = {}
        for idx in range(1 << M):
            bits = tuple((idx >> b) & 1 for b in range(M))
            tbl[bits] = 1.2 * (bits[0] * bits[1] * bits[2]) + 0.8 * bits[3]
        gt_mobius = exact_mobius_from_table(tbl, M)

    elif mechanism == "CONTINUOUS_NL":
        M = 2
        A = rng.uniform(0.0, 1.0, size=(n_samples, M))
        y_clean = 0.5 * A[:, 0] + 0.4 * A[:, 1] + 1.4 * np.sin(np.pi * A[:, 0] * A[:, 1])
        y = y_clean + rng.normal(0.0, noise_std, size=n_samples)
        tbl = {
            (0, 0): 0.0,
            (1, 0): 0.25,
            (0, 1): 0.20,
            (1, 1): 0.25 + 0.20 + 1.4 * float(np.sin(np.pi * 0.25)),
        }
        gt_mobius = exact_mobius_from_table(tbl, M)
    else:
        raise ValueError(f"Unknown R2-06 mechanism: {mechanism}")

    return {
        "learner_data": {"A": A, "y": y, "M": M},
        "oracle_truth": {"mechanism": mechanism, "table": tbl, "gt_mobius": gt_mobius},
    }


def _design_mobius(A: np.ndarray, subsets: list[tuple[int, ...]]) -> np.ndarray:
    N = A.shape[0]
    X = np.ones((N, len(subsets)), dtype=np.float64)
    for col, S in enumerate(subsets):
        if len(S) > 0:
            X[:, col] = np.prod(A[:, list(S)], axis=1)
    return X


def _subsets_up_to(M: int, max_order: int) -> list[tuple[int, ...]]:
    out = [()]
    for r in range(1, min(M, max_order) + 1):
        out.extend(combinations(range(M), r))
    return out


def evaluate_r206_models(env: dict, flatten_interactions_mutation: bool = False) -> dict:
    """Evaluate 6 models (NEVER inspecting env['oracle_truth']['mechanism'] in learner code!)."""
    ld = env["learner_data"]
    gt = env["oracle_truth"]
    A = ld["A"]
    y = ld["y"]
    M = ld["M"]
    tbl = gt["table"]
    gt_mob = gt["gt_mobius"]

    # HIGH-06 FIX: Detect continuous vs binary strictly from observed A!
    is_binary = bool(np.all((A == 0.0) | (A == 1.0)))
    scale_pt = 1.0 if is_binary else 0.5
    grid_bits = sorted(tbl.keys())
    grid_A = np.array(grid_bits, dtype=np.float64) * scale_pt
    grid_y_true = np.array([tbl[b] for b in grid_bits], dtype=np.float64)

    top_order = min(M, 3)
    top_subsets = [S for S in gt_mob if len(S) == top_order]
    active_gt_subsets = {S for S, v in gt_mob.items() if len(S) > 0 and abs(v) > 0.05}

    def _fit_and_eval(max_order: int, sparse_thresh: float = 0.0, use_poly_cont: bool = False) -> dict:
        eff_order = 1 if flatten_interactions_mutation else max_order
        subs = _subsets_up_to(M, eff_order)
        X = _design_mobius(A, subs)
        Xg = _design_mobius(grid_A, subs)
        if (not is_binary) and use_poly_cont and (not flatten_interactions_mutation):
            # Generic degree-2/4 polynomial augmentation automatically activated for continuous actions
            extra_tr = np.stack([A[:, 0] ** 2, A[:, 1] ** 2, (A[:, 0] * A[:, 1]) ** 2], axis=1)
            extra_g = np.stack([grid_A[:, 0] ** 2, grid_A[:, 1] ** 2, (grid_A[:, 0] * grid_A[:, 1]) ** 2], axis=1)
            X = np.concatenate([X, extra_tr], axis=1)
            Xg = np.concatenate([Xg, extra_g], axis=1)

        w = np.linalg.lstsq(X, y, rcond=None)[0]
        if sparse_thresh > 0.0:
            w_pruned = np.where(np.abs(w) < sparse_thresh, 0.0, w)
            keep = np.where(np.abs(w_pruned) > 0.0)[0]
            if len(keep) > 0:
                w = np.zeros_like(w)
                w[keep] = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]

        pred_g = Xg @ w
        cf_mse = float(np.mean((pred_g - grid_y_true) ** 2))
        pred_tbl = {b: float(p) for b, p in zip(grid_bits, pred_g)}
        est_mob = exact_mobius_from_table(pred_tbl, M)

        top_mae = float(np.mean([abs(est_mob[S] - gt_mob[S]) for S in top_subsets]))
        active_mae = float(np.mean([abs(est_mob[S] - gt_mob[S]) for S in active_gt_subsets])) if active_gt_subsets else 0.0
        est_active = {S for S, v in est_mob.items() if len(S) > 0 and abs(v) > 0.08}
        tp = len(est_active & active_gt_subsets)
        f1 = float(2 * tp / max(len(est_active) + len(active_gt_subsets), 1))
        return {
            "mobius_top_order_mae": top_mae,
            "active_support_mobius_mae": active_mae,
            "support_f1": f1,
            "cf_mse": cf_mse,
            "n_terms": int(np.sum(np.abs(w) > 1e-6)),
        }

    # B00: Scalar mean credit (constant predictor -> collapses all factors!)
    y_mean = float(np.mean(y))
    pred_sc = np.full_like(grid_y_true, y_mean)
    est_mob_sc = exact_mobius_from_table({b: y_mean for b in grid_bits}, M)
    sc_res = {
        "mobius_top_order_mae": float(np.mean([abs(est_mob_sc[S] - gt_mob[S]) for S in top_subsets])),
        "active_support_mobius_mae": float(np.mean([abs(est_mob_sc[S] - gt_mob[S]) for S in active_gt_subsets])),
        "support_f1": 0.0,
        "cf_mse": float(np.mean((pred_sc - grid_y_true) ** 2)),
        "n_terms": 1,
    }

    # B03: Exact Shapley additive allocation
    shap = exact_shapley_from_table(tbl, M)
    pred_shap = np.array([tbl[tuple([0] * M)] + sum(shap[i] * b[i] for i in range(M)) for b in grid_bits])
    est_mob_sh = exact_mobius_from_table({b: float(p) for b, p in zip(grid_bits, pred_shap)}, M)
    shap_res = {
        "mobius_top_order_mae": float(np.mean([abs(est_mob_sh[S] - gt_mob[S]) for S in top_subsets])),
        "active_support_mobius_mae": float(np.mean([abs(est_mob_sh[S] - gt_mob[S]) for S in active_gt_subsets])),
        "support_f1": float(2 * len({S for S in active_gt_subsets if len(S) == 1}) / max(len(active_gt_subsets) + M, 1)),
        "cf_mse": float(np.mean((pred_shap - grid_y_true) ** 2)),
        "n_terms": M + 1,
    }

    # B04: Rank-2 CP Tensor Factorization over binary/continuous inputs (smooth low-rank baseline)
    rng_tf = np.random.default_rng(17)
    U_cp = rng_tf.normal(0.0, 0.3, size=(2, M))
    b_cp = rng_tf.normal(0.0, 0.2, size=(2, M))
    c_cp = np.zeros(2)
    b0_cp = float(np.mean(y))
    for _ in range(250):
        # f(A) = b0 + sum_r c_r * prod_m (1 + U[r,m]*A_m + b[r,m])
        terms = 1.0 + A[:, None, :] * U_cp[None, :, :] + b_cp[None, :, :]  # [N, 2, M]
        prods = np.prod(terms, axis=-1)  # [N, 2]
        pred = b0_cp + prods @ c_cp
        err = (pred - y) / len(y)
        b0_cp -= 0.15 * float(np.sum(err))
        c_cp -= 0.15 * (prods.T @ err)
        for m_i in range(M):
            other_prod = np.prod(np.delete(terms, m_i, axis=-1), axis=-1)  # [N, 2]
            grad_t = (err[:, None] * c_cp[None, :]) * other_prod
            U_cp[:, m_i] -= 0.08 * np.sum(grad_t * A[:, m_i : m_i + 1], axis=0)
            b_cp[:, m_i] -= 0.08 * np.sum(grad_t, axis=0)
    terms_g = 1.0 + grid_A[:, None, :] * U_cp[None, :, :] + b_cp[None, :, :]
    pred_tf = b0_cp + np.prod(terms_g, axis=-1) @ c_cp
    est_mob_tf = exact_mobius_from_table({b: float(p) for b, p in zip(grid_bits, pred_tf)}, M)
    tf_res = {
        "mobius_top_order_mae": float(np.mean([abs(est_mob_tf[S] - gt_mob[S]) for S in top_subsets])),
        "active_support_mobius_mae": float(np.mean([abs(est_mob_tf[S] - gt_mob[S]) for S in active_gt_subsets])),
        "support_f1": float(2 * len({S for S, v in est_mob_tf.items() if len(S) > 0 and abs(v) > 0.08} & active_gt_subsets) / max(len(active_gt_subsets) + 1, 1)),
        "cf_mse": float(np.mean((pred_tf - grid_y_true) ** 2)),
        "n_terms": 2 * (2 * M + 1),
    }

    return {
        "B00_ScalarCredit": sc_res,
        "B01_AdditiveVector": _fit_and_eval(max_order=1),
        "B02_PairwiseOnly": _fit_and_eval(max_order=2),
        "B03_ExactShapley_Additive": shap_res,
        "B04_TensorFactorization_R2": tf_res,
        "CLAR_SparseMobius_Order3": _fit_and_eval(max_order=3, sparse_thresh=0.06, use_poly_cont=True),
    }
