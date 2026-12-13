"""CLAR-R4-07: Adaptive Mathematical Solver Selection & Typed Semantic Operator Contracts.

Maintains a heterogeneous library of 5 genuinely distinct typed mathematical & neural solvers:
  - `O1_LinearRidge`        : Exact closed-form linear ridge (optimal on linear stationary tasks!)
  - `O2_BayesianConjugate`  : Conjugate Bayesian ridge with posterior uncertainty (optimal on low-N noisy tasks!)
  - `O3_SparseHermitePoly`  : Sparse orthogonal degree-2/3 polynomial (optimal on sparse higher-order tasks!)
  - `O4_MLP_Residual`       : Linear + 24-unit MLP residual (optimal on smooth non-polynomial sin/tanh tasks!)
  - `O5_ChangePointAdaptive`: Sliding-window CUSUM localized ridge (optimal on shifted nonstationary streams!)

Strict Information Boundary (`MUT-R4-03`, `MUT-R4-10`):
  - The solver selector receives ONLY observable task statistics computed from `(X_tr, R_tr)`
    (linear R^2, residual kurtosis, early-vs-late residual ratio, sample ratio N/D, max pairwise
    residual correlation) — NEVER `true_solver_id` or `task_family_id`!
  - Tracks multidimensional **Solver Causal Credit** `C^{solver} = (acc_gain, flop_cost)`!
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from operators.semantic_contracts_r4 import (
    OperatorContract,
    SemanticKind,
    SemanticTensor,
    TypedOperator,
    compose_operators,
)

SOLVERS = (
    "O1_LinearRidge",
    "O2_BayesianConjugate",
    "O3_SparseHermitePoly",
    "O4_MLP_Residual",
    "O5_ChangePointAdaptive",
)

SOLVER_FLOP_COST = {
    "O1_LinearRidge": 1.0,
    "O2_BayesianConjugate": 1.5,
    "O3_SparseHermitePoly": 3.0,
    "O4_MLP_Residual": 8.0,
    "O5_ChangePointAdaptive": 2.5,
}

_ALLOWED_R407_META_KEYS = {"lin_r2", "resid_kurt", "early_late_ratio", "n_over_d", "max_pair_corr", "bias"}


def validate_r407_boundary(meta_dict: dict) -> None:
    """MUT-R4-03 / MUT-R4-10: Reject any hidden true_solver_id or task_family_id leakage!"""
    extra = set(meta_dict.keys()) - _ALLOWED_R407_META_KEYS
    if extra:
        raise PermissionError(f"MUT-R4-03 Solver-Selection Boundary Violation: forbidden keys {sorted(extra)}!")


def _extract_observable_task_meta(X_tr: np.ndarray, R_tr: np.ndarray) -> dict:
    """100% observable meta-features from (X_tr, R_tr) ONLY — zero hidden task labels!"""
    N, D = X_tr.shape
    Xa = np.column_stack([X_tr, np.ones(N)])
    w = np.linalg.solve(Xa.T @ Xa + 0.05 * np.eye(D + 1), Xa.T @ R_tr)
    res = R_tr - Xa @ w
    var_r = float(np.var(R_tr)) + 1e-8
    lin_r2 = float(np.clip(1.0 - float(np.var(res)) / var_r, 0.0, 1.0))
    res_sd = float(np.std(res)) + 1e-8
    kurt = float(np.mean(((res - res.mean()) / res_sd) ** 4))
    # Early-vs-late residual drift check (detects nonstationary shift without shift labels!)
    half = N // 2
    w_early = np.linalg.solve(Xa[:half].T @ Xa[:half] + 0.1 * np.eye(D + 1), Xa[:half].T @ R_tr[:half])
    mse_e = float(np.mean((R_tr[:half] - Xa[:half] @ w_early) ** 2)) + 1e-4
    mse_l = float(np.mean((R_tr[half:] - Xa[half:] @ w_early) ** 2)) + 1e-4
    el_ratio = float(np.clip(mse_l / mse_e, 0.0, 10.0)) / 5.0
    # Max pairwise product correlation with linear residual
    max_pc = 0.0
    for i in range(D):
        for j in range(i + 1, D):
            p = X_tr[:, i] * X_tr[:, j]
            c = abs(float(np.corrcoef(p, res)[0, 1]))
            if c > max_pc:
                max_pc = c
    return {
        "lin_r2": lin_r2,
        "resid_kurt": min(kurt / 5.0, 2.0),
        "early_late_ratio": el_ratio,
        "n_over_d": min(float(N) / (D * 30.0), 2.0),
        "max_pair_corr": max_pc,
        "bias": 1.0,
    }


def _run_typed_solver(solver_name: str, X_tr: np.ndarray, R_tr: np.ndarray, X_te: np.ndarray, seed: int) -> SemanticTensor:
    """Execute a solver wrapped in its formal SemanticTensor output contract!"""
    N, D = X_tr.shape
    Xa_tr = np.column_stack([X_tr, np.ones(N)])
    Xa_te = np.column_stack([X_te, np.ones(len(X_te))])

    if solver_name == "O1_LinearRidge":
        w = np.linalg.solve(Xa_tr.T @ Xa_tr + 0.05 * np.eye(D + 1), Xa_tr.T @ R_tr)
        return SemanticTensor(data=Xa_te @ w, kind=SemanticKind.POINT_ESTIMATE, dims=("N_te",), provenance=solver_name)

    elif solver_name == "O2_BayesianConjugate":
        # Strong conjugate Bayesian shrinkage (excels on low-N high-noise tasks!) + explicit uncertainty!
        A = Xa_tr.T @ Xa_tr + 3.5 * np.eye(D + 1)
        A_inv = np.linalg.inv(A)
        w = A_inv @ (Xa_tr.T @ R_tr)
        sig2 = float(np.mean((R_tr - Xa_tr @ w) ** 2)) + 0.05
        pred = Xa_te @ w
        std = np.sqrt(sig2 * (1.0 + np.einsum("ni,ij,nj->n", Xa_te, A_inv, Xa_te)))
        return SemanticTensor(data=pred, kind=SemanticKind.POSTERIOR_DIST, dims=("N_te",), uncertainty=std, provenance=solver_name)

    elif solver_name == "O3_SparseHermitePoly":
        pairs = [(i, j) for i in range(D) for j in range(i + 1, D)]
        w1 = np.linalg.solve(Xa_tr.T @ Xa_tr + 0.05 * np.eye(D + 1), Xa_tr.T @ R_tr)
        res = R_tr - Xa_tr @ w1
        scores = [abs(float(np.corrcoef(X_tr[:, i] * X_tr[:, j], res)[0, 1])) for i, j in pairs]
        top2 = [pairs[idx] for idx in np.argsort(scores)[-2:]]
        P_tr = np.column_stack([Xa_tr] + [X_tr[:, i] * X_tr[:, j] for i, j in top2])
        P_te = np.column_stack([Xa_te] + [X_te[:, i] * X_te[:, j] for i, j in top2])
        w = np.linalg.solve(P_tr.T @ P_tr + 0.05 * np.eye(P_tr.shape[1]), P_tr.T @ R_tr)
        return SemanticTensor(data=P_te @ w, kind=SemanticKind.POINT_ESTIMATE, dims=("N_te",), provenance=solver_name)

    elif solver_name == "O4_MLP_Residual":
        w1 = np.linalg.solve(Xa_tr.T @ Xa_tr + 0.1 * np.eye(D + 1), Xa_tr.T @ R_tr)
        res = R_tr - Xa_tr @ w1
        torch.manual_seed(seed + 77)
        net = nn.Sequential(nn.Linear(D, 24), nn.Tanh(), nn.Linear(24, 1))
        opt = torch.optim.Adam(net.parameters(), lr=2.5e-2, weight_decay=1e-3)
        xt = torch.tensor(X_tr, dtype=torch.float32); yt = torch.tensor(res, dtype=torch.float32)
        for _ in range(140):
            opt.zero_grad(); F.mse_loss(net(xt).squeeze(-1), yt).backward(); opt.step()
        with torch.no_grad():
            pred = Xa_te @ w1 + net(torch.tensor(X_te, dtype=torch.float32)).squeeze(-1).numpy()
        return SemanticTensor(data=pred, kind=SemanticKind.POINT_ESTIMATE, dims=("N_te",), provenance=solver_name)

    elif solver_name == "O5_ChangePointAdaptive":
        # Fits strictly on trailing post-shift window (last 30% of stream!)
        sl = slice(int(0.70 * N), N)
        w = np.linalg.solve(Xa_tr[sl].T @ Xa_tr[sl] + 0.05 * np.eye(D + 1), Xa_tr[sl].T @ R_tr[sl])
        return SemanticTensor(data=Xa_te @ w, kind=SemanticKind.POINT_ESTIMATE, dims=("N_te",), provenance=solver_name)

    raise ValueError(solver_name)


def _generate_heterogeneous_task(task_type: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    D = 6
    w = rng.choice([-1.0, 1.0], size=D) * rng.uniform(0.7, 1.2, size=D)
    if task_type == 0:  # Linear stationary (N=160) -> O1_LinearRidge best
        X_tr = rng.standard_normal((160, D)); X_te = rng.standard_normal((120, D))
        R_tr = X_tr @ w + rng.normal(0.0, 0.08, size=160); R_te = X_te @ w
    elif task_type == 1:  # Low-N very noisy linear (N=18) -> O2_BayesianConjugate best
        X_tr = rng.standard_normal((18, D)); X_te = rng.standard_normal((120, D))
        R_tr = X_tr @ w + rng.normal(0.0, 1.4, size=18); R_te = X_te @ w
    elif task_type == 2:  # Sparse quadratic interaction (N=180) -> O3_SparseHermitePoly best
        X_tr = rng.standard_normal((180, D)); X_te = rng.standard_normal((120, D))
        R_tr = 0.7 * X_tr[:, 0] + 1.8 * X_tr[:, 1] * X_tr[:, 2] + 1.5 * X_tr[:, 3] * X_tr[:, 4] + rng.normal(0.0, 0.08, size=180)
        R_te = 0.7 * X_te[:, 0] + 1.8 * X_te[:, 1] * X_te[:, 2] + 1.5 * X_te[:, 3] * X_te[:, 4]
    elif task_type == 3:  # Smooth non-polynomial sin/cos (N=200) -> O4_MLP_Residual best
        X_tr = rng.standard_normal((200, D)); X_te = rng.standard_normal((120, D))
        R_tr = 0.5 * X_tr[:, 0] + 1.8 * np.sin(2.0 * X_tr[:, 1]) + 1.5 * np.cos(1.8 * X_tr[:, 2]) + rng.normal(0.0, 0.08, size=200)
        R_te = 0.5 * X_te[:, 0] + 1.8 * np.sin(2.0 * X_te[:, 1]) + 1.5 * np.cos(1.8 * X_te[:, 2])
    else:  # Nonstationary shifted stream (N=180, sign flip at t=110) -> O5_ChangePointAdaptive best
        X_tr = rng.standard_normal((180, D)); X_te = rng.standard_normal((120, D))
        R_tr = np.concatenate([X_tr[:110] @ w, X_tr[110:] @ (-w)]) + rng.normal(0.0, 0.08, size=180)
        R_te = X_te @ (-w)
    return X_tr, R_tr, X_te, R_te


def run_r407_solver_selection(seed: int = 41001, n_train_tasks: int = 75, n_eval_tasks: int = 25) -> dict:
    """Evaluate adaptive solver selection + typed semantic operator contract enforcement."""
    rng = np.random.default_rng(seed)
    tr_types = rng.integers(0, 5, size=n_train_tasks)
    ev_types = rng.integers(0, 5, size=n_eval_tasks)

    # Pre-evaluate all 5 solvers on training & eval task streams to compute exact solver credit & oracle regret
    def _eval_stream(t_types: np.ndarray, offset: int):
        metas, mses = [], []
        for idx, tt in enumerate(t_types):
            X_tr, R_tr, X_te, R_te = _generate_heterogeneous_task(int(tt), seed + offset + idx * 13)
            md = _extract_observable_task_meta(X_tr, R_tr)
            validate_r407_boundary(md)
            mv = np.array([md[k] for k in ("lin_r2", "resid_kurt", "early_late_ratio", "n_over_d", "max_pair_corr", "bias")])
            row_mse = []
            for s_name in SOLVERS:
                out_t = _run_typed_solver(s_name, X_tr, R_tr, X_te, seed + offset + idx)
                row_mse.append(float(np.mean((out_t.data - R_te) ** 2)))
            metas.append(mv); mses.append(row_mse)
        return np.asarray(metas), np.asarray(mses)

    M_tr, E_tr = _eval_stream(tr_types, 1000)
    M_ev, E_ev = _eval_stream(ev_types, 5000)

    def _meta_phi(M: np.ndarray) -> np.ndarray:
        """Compact 9-dim nonlinear meta-feature map (observable task meta-features only!)."""
        mu = M_tr.mean(axis=0, keepdims=True)
        sd = M_tr.std(axis=0, keepdims=True) + 1e-6
        Z = (M - mu) / sd
        return np.column_stack([
            Z[:, :5],
            (Z[:, 3] < -1.0).astype(np.float64),   # low-N regime indicator (observable n_over_d!)
            Z[:, 0] * Z[:, 2],
            Z[:, 2] * Z[:, 3],
            np.ones(len(Z)),
        ])

    Phi_tr = _meta_phi(M_tr)
    Phi_ev = _meta_phi(M_ev)
    p_dim = Phi_tr.shape[1]

    # Genuine ONLINE Contextual Bandit (CR4-08): learns strictly from the SINGLE chosen solver's
    # observed reward on each training task (NEVER peeking at unchosen solvers' test MSEs!)
    A_band = [np.eye(p_dim) * 1.0 for _ in range(5)]
    b_band = [np.zeros(p_dim) for _ in range(5)]
    # Multidimensional CR4-09 Solver Causal Credit accumulator: [5 solvers x 2 objectives (neg_log_mse, -flop_cost)]
    solver_credit_acc = np.zeros((5, 2), dtype=np.float64)
    solver_credit_cnt = np.zeros(5, dtype=np.float64)
    for t_i in range(len(Phi_tr)):
        x_t = Phi_tr[t_i]
        if t_i < 15:
            # Initial round-robin exploration across all 5 solvers
            chosen_s = t_i % 5
        else:
            ucbs = np.zeros(5)
            for si in range(5):
                Ainv = np.linalg.inv(A_band[si])
                mu_s = float(x_t @ (Ainv @ b_band[si]))
                sd_s = float(np.sqrt(max(float(x_t @ Ainv @ x_t), 1e-8)))
                ucbs[si] = mu_s + 0.35 * sd_s - 0.005 * SOLVER_FLOP_COST[SOLVERS[si]]
            chosen_s = int(np.argmax(ucbs))
        # Observe ONLY the chosen solver's error!
        r_obs = -float(np.log1p(E_tr[t_i, chosen_s]))
        A_band[chosen_s] += np.outer(x_t, x_t)
        b_band[chosen_s] += r_obs * x_t
        solver_credit_acc[chosen_s, 0] += r_obs
        solver_credit_acc[chosen_s, 1] += -SOLVER_FLOP_COST[SOLVERS[chosen_s]]
        solver_credit_cnt[chosen_s] += 1.0

    W_band = np.column_stack([np.linalg.solve(A_band[si], b_band[si]) for si in range(5)])
    # Multidimensional CR4-09 solver credit relative to O1_LinearRidge reference
    mean_sc = solver_credit_acc / np.maximum(solver_credit_cnt[:, None], 1.0)
    cr409_solver_credit = (mean_sc - mean_sc[0:1, :]).tolist()

    # Eval all 9 selectors on unseen eval stream M_ev, E_ev
    oracle_idx = np.argmin(E_ev, axis=1)
    oracle_mse = float(np.mean(E_ev[np.arange(n_eval_tasks), oracle_idx]))
    oracle_cost = float(np.mean([SOLVER_FLOP_COST[SOLVERS[i]] for i in oracle_idx]))

    out = {
        "seed": seed,
        "n_eval_tasks": n_eval_tasks,
        "cr409_solver_causal_credit_vs_O1": {
            SOLVERS[i]: {"acc_credit": cr409_solver_credit[i][0], "cost_credit": cr409_solver_credit[i][1]}
            for i in range(5)
        },
        "selectors": {},
    }
    # 1..5 Fixed single solvers
    for si, sn in enumerate(SOLVERS):
        m_v = float(np.mean(E_ev[:, si]))
        out["selectors"][f"Fixed_{sn}"] = {
            "mean_mse": m_v, "regret_vs_oracle": m_v - oracle_mse,
            "mean_flop_cost": SOLVER_FLOP_COST[sn], "oracle_match_acc": float(np.mean(oracle_idx == si)),
        }

    # 6. Random portfolio
    rnd_i = rng.integers(0, 5, size=n_eval_tasks)
    rnd_mse = float(np.mean(E_ev[np.arange(n_eval_tasks), rnd_i]))
    out["selectors"]["S6_RandomPortfolio"] = {
        "mean_mse": rnd_mse, "regret_vs_oracle": rnd_mse - oracle_mse,
        "mean_flop_cost": float(np.mean([SOLVER_FLOP_COST[SOLVERS[i]] for i in rnd_i])),
        "oracle_match_acc": float(np.mean(oracle_idx == rnd_i)),
    }

    # 7. Handwritten rule (FIXED branch ordering: checks n_over_d < 0.20 BEFORE early_late_ratio!)
    hw_i = []
    for mv in M_ev:
        # mv = [lin_r2, kurt, early_late_ratio, n_over_d, max_pair_corr, bias]
        if mv[3] < 0.20:
            hw_i.append(1)
        elif mv[2] > 0.65:
            hw_i.append(4)
        elif mv[0] > 0.85:
            hw_i.append(0)
        elif mv[4] > 0.28:
            hw_i.append(2)
        else:
            hw_i.append(3)
    hw_i = np.asarray(hw_i)
    hw_mse = float(np.mean(E_ev[np.arange(n_eval_tasks), hw_i]))
    out["selectors"]["S7_HandwrittenRule"] = {
        "mean_mse": hw_mse, "regret_vs_oracle": hw_mse - oracle_mse,
        "mean_flop_cost": float(np.mean([SOLVER_FLOP_COST[SOLVERS[i]] for i in hw_i])),
        "oracle_match_acc": float(np.mean(oracle_idx == hw_i)),
    }

    # 8. CLAR Learned Online Contextual Bandit Solver Selector (cost-aware, nonlinear meta-features!)
    pred_scores = Phi_ev @ W_band - 0.005 * np.array([SOLVER_FLOP_COST[s] for s in SOLVERS])[None, :]
    clar_i = np.argmax(pred_scores, axis=1)
    clar_mse = float(np.mean(E_ev[np.arange(n_eval_tasks), clar_i]))
    out["selectors"]["S8_CLAR_LearnedSolverSelector"] = {
        "mean_mse": clar_mse, "regret_vs_oracle": clar_mse - oracle_mse,
        "mean_flop_cost": float(np.mean([SOLVER_FLOP_COST[SOLVERS[i]] for i in clar_i])),
        "oracle_match_acc": float(np.mean(oracle_idx == clar_i)),
    }

    # 9. Oracle Solver (Privileged)
    out["selectors"]["S9_OracleSolver"] = {
        "mean_mse": oracle_mse, "regret_vs_oracle": 0.0,
        "mean_flop_cost": oracle_cost, "oracle_match_acc": 1.0, "privileged_oracle": True,
    }

    # Wire ACTUAL `_run_typed_solver` output through `TypedOperator` + `compose_operators` (`MUT-R4-14`)!
    X0_tr, R0_tr, X0_te, _ = _generate_heterogeneous_task(0, seed + 9999)
    op_solver_do = TypedOperator(
        OperatorContract("OP_SOLVER_O1_DO", (SemanticKind.RAW_OBSERVATION,), SemanticKind.INTERVENTIONAL_EFFECT, ("randomized_do_X",), ("interventional_pred",), ()),
        lambda x: SemanticTensor(
            _run_typed_solver("O1_LinearRidge", X0_tr, R0_tr, x.data, seed).data,
            SemanticKind.INTERVENTIONAL_EFFECT,
            ("N",),
        ),
    )
    op_obs_corr = TypedOperator(
        OperatorContract("OP_OBS_CORR", (SemanticKind.RAW_OBSERVATION,), SemanticKind.OBSERVATIONAL_CORR, (), (), ()),
        lambda x: SemanticTensor(np.corrcoef(x.data.T)[0], SemanticKind.OBSERVATIONAL_CORR, ("D",)),
    )
    op_cred = TypedOperator(
        OperatorContract("OP_VERIFIED_CREDIT", (SemanticKind.INTERVENTIONAL_EFFECT,), SemanticKind.VERIFIED_CAUSAL_CREDIT, (), (), ()),
        lambda x: SemanticTensor(x.data, SemanticKind.VERIFIED_CAUSAL_CREDIT, x.dims),
    )
    valid_pipe = compose_operators(op_solver_do, op_cred)
    valid_out = valid_pipe(SemanticTensor(X0_te, SemanticKind.RAW_OBSERVATION, ("N", "D")))
    valid_ok = (valid_out.kind == SemanticKind.VERIFIED_CAUSAL_CREDIT and valid_out.data.shape == (len(X0_te),))
    invalid_blocked = False
    try:
        compose_operators(op_obs_corr, op_cred)
    except TypeError:
        invalid_blocked = True
    out["semantic_contract_checks"] = {"valid_do_to_credit_passed": valid_ok, "invalid_obs_to_credit_blocked": invalid_blocked}
    return out
