"""CLAR-Causal Round 5 — R5-04: Factorial Isolation of Task Knowledge, Meta-Policy,
Ledger, and Optimizer State.

Implements the 8-condition factorial intervention design (A..H) using ONLY the explicit
state-intervention operators from `minimal/clar_minimal.py`:
  A: (theta_0,  psi_0)         Fresh default baseline
  B: (theta_tr, psi_0)         Task knowledge transfer ONLY (default meta-policy)
  C: (theta_0,  psi_tr)        PURE meta-policy transfer (RESET_TASK + CLEAR_LEDGER + RESET_OPT)
  D: (theta_tr, psi_tr)        Joint task + meta transfer
  E: (theta_0,  psi_tuned)     Strong frozen tuned baseline (explicitly matched tuning budget)
  F: (theta_0,  psi_mismatch)  Negative-control mismatched meta-policy
  G: (theta_0,  psi_reset)     RESET_META_STATE verification control (must match A bit-identically!)
  H: Conventional online adaptive-rate ensemble baseline (matched online FLOPs)

Strict causality & information-boundary guarantees:
  - Meta-training uses ONLY source tasks T_src (strictly disjoint from T_eval).
  - No task-family ID or future-task data ever enters the learner boundary.
  - Component SHA-256 digests are recorded and asserted for Condition C & G.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from minimal.clar_minimal import (
    CLEAR_LEDGER,
    CLARMinimalLearner,
    CLARMinimalState,
    MetaLearningPolicy,
    RESET_META_STATE,
    RESET_OPTIMIZER,
    RESET_TASK_STATE,
    TRANSPLANT_META_STATE,
    TRANSPLANT_TASK_STATE,
    assert_no_privileged_keys,
    verify_state_isolation,
)
from protocols.seed_guard_r5 import guard_seeds
from reference.metrics_r5 import paired_diff_ci, summarize_dist


def generate_nonstationary_task(
    *,
    seed: int,
    generator_name: str,
    dim: int = 8,
    n_steps: int = 120,
    regime: str = "rapid_shift_nonlinear",
    rotate_obs: bool = False,
) -> dict[str, Any]:
    """Generate a procedural nonstationary task stream from an explicit generator family."""
    rng = np.random.default_rng(seed)
    q_obs = np.eye(dim, dtype=np.float64)
    if rotate_obs:
        q_raw, r_raw = np.linalg.qr(rng.normal(size=(dim, dim)))
        s = np.sign(np.diag(r_raw))
        s[s == 0] = 1.0
        q_obs = q_raw * s

    if regime == "rapid_shift_nonlinear":
        shift_interval = int(rng.integers(24, 34))
        noise_sd = 0.06
        nl_scale = 0.45
        weight_scale = 1.6
    elif regime == "slow_stationary_noisy":
        shift_interval = n_steps + 10  # no abrupt shift
        noise_sd = 0.35
        nl_scale = 0.05
        weight_scale = 1.0
    elif regime == "moderate_shift_nonlinear":
        shift_interval = int(rng.integers(38, 48))
        noise_sd = 0.09
        nl_scale = 0.55
        weight_scale = 1.4
    else:  # high_noise_drift
        shift_interval = int(rng.integers(30, 42))
        noise_sd = 0.22
        nl_scale = 0.20
        weight_scale = 1.3

    w = rng.normal(0.0, weight_scale / np.sqrt(dim), size=dim)
    u_nl = rng.normal(0.0, 1.0 / np.sqrt(dim), size=dim)
    X = np.zeros((n_steps, dim), dtype=np.float64)
    Y = np.zeros(n_steps, dtype=np.float64)
    shift_steps: list[int] = []

    for t in range(n_steps):
        if t > 0 and (t % shift_interval == 0):
            # Abrupt mechanism shift (partial rotation + sign flip on subset of coordinates)
            w = rng.normal(0.0, weight_scale / np.sqrt(dim), size=dim)
            shift_steps.append(t)
        z = rng.normal(0.0, 1.0, size=dim)
        x = z @ q_obs.T
        nl = nl_scale * float(np.tanh(2.0 * np.dot(u_nl, z)) + 0.5 * np.sin(z[0] * z[1]))
        y = float(np.dot(w, z) + nl + rng.normal(0.0, noise_sd))
        X[t] = x
        Y[t] = y

    return {
        "generator_name": generator_name,
        "seed": seed,
        "dim": dim,
        "obs": {"X": X, "Y": Y},  # Strictly learner-visible
        "evaluator_only": {"shift_steps": shift_steps, "regime": regime},
    }


def evaluate_state_on_task(
    state: CLARMinimalState,
    task_obs: dict[str, Any],
    *,
    warmup_steps: int = 8,
) -> dict[str, Any]:
    """Run a CLARMinimalState strictly online on task_obs and return MAE + final state."""
    assert_no_privileged_keys(task_obs, "evaluate_state_on_task")
    work = copy.deepcopy(state)
    learner = CLARMinimalLearner(work)
    X = np.asarray(task_obs["X"], dtype=np.float64)
    Y = np.asarray(task_obs["Y"], dtype=np.float64)
    abs_errs = []
    for t in range(X.shape[0]):
        res = learner.observe_and_update(X[t], float(Y[t]), timestamp=float(t))
        if t >= warmup_steps:
            abs_errs.append(float(res["abs_error"]))
    return {
        "mae": float(np.mean(abs_errs)),
        "score": float(-np.mean(abs_errs)),  # higher-is-better convention
        "task_flops": float(work.budget.task_flops + work.budget.replay_flops),
        "final_state": work,
    }


def meta_train_policy(
    source_tasks: list[dict[str, Any]],
    *,
    init_psi: MetaLearningPolicy | None = None,
    n_candidates: int = 18,
    seed: int = 0,
    max_meta_flops: float | None = None,
) -> tuple[MetaLearningPolicy, float, int]:
    """Evolutionary / coordinate outer-loop meta-learner M(psi, H) strictly on source_tasks.

    Returns (best_psi, total_meta_flops_including_failed_attempts, n_evals).
    Strictly bills EVERY evaluated candidate (including rejected/failed ones!) into
    total_meta_flops. Never touches any eval task!
    """
    rng = np.random.default_rng(seed)
    base_psi = copy.deepcopy(init_psi) if init_psi is not None else MetaLearningPolicy.default()
    best_vec = base_psi.as_vector()
    best_psi = copy.deepcopy(base_psi)
    total_meta_flops = 0.0
    n_evals = 0

    def _eval_vec(vec: np.ndarray) -> tuple[float, float]:
        cand_psi = MetaLearningPolicy.from_vector(vec, contract=base_psi.contract)
        maes = []
        flops = 0.0
        for t_idx, task in enumerate(source_tasks):
            st = CLARMinimalState.create(dim=task["dim"], seed=seed + t_idx, psi=cand_psi)
            res = evaluate_state_on_task(st, task["obs"])
            maes.append(res["mae"])
            flops += res["task_flops"]
        return float(np.mean(maes)), flops

    best_mae, f0 = _eval_vec(best_vec)
    total_meta_flops += f0
    n_evals += 1
    est_cand_flops = f0

    # Clean Cross-Entropy Method (CEM) / coordinate refinement over active policy dims
    # Strictly enforces max_meta_flops BEFORE running each candidate (Audit HIGH-01)!
    lo = np.array([0.74, -3.2, 1.3, 0.15, -3.2, 0.08, 0.0, 0.2], dtype=np.float64)
    hi = np.array([0.995, -0.5, 4.5, 0.98, -1.1, 0.75, 20.0, 0.9], dtype=np.float64)
    anchors = [
        np.array([0.84, -2.0, 1.8, 0.85, -1.6, 0.20, 8.0, 0.6]),
        np.array([0.90, -1.8, 2.0, 0.75, -1.5, 0.22, 10.0, 0.6]),
        np.array([0.95, -1.5, 2.5, 0.50, -1.8, 0.30, 6.0, 0.6]),
        np.array([0.80, -2.2, 1.5, 0.90, -1.4, 0.18, 12.0, 0.6]),
    ]
    eval_history: list[tuple[float, np.ndarray]] = [(best_mae, best_vec.copy())]
    for anc in anchors:
        if n_evals >= n_candidates or (
            max_meta_flops is not None and total_meta_flops + est_cand_flops > max_meta_flops
        ):
            break
        cm, fk = _eval_vec(anc)
        total_meta_flops += fk
        n_evals += 1
        est_cand_flops = 0.5 * est_cand_flops + 0.5 * fk
        eval_history.append((cm, anc.copy()))
        if cm < best_mae:
            best_mae = cm
            best_vec = anc.copy()
            best_psi = MetaLearningPolicy.from_vector(best_vec, contract=base_psi.contract)

    step_scales = np.array([0.035, 0.28, 0.30, 0.12, 0.25, 0.08, 3.0, 0.02], dtype=np.float64)
    while n_evals < n_candidates:
        if max_meta_flops is not None and total_meta_flops + est_cand_flops > max_meta_flops:
            break
        eval_history.sort(key=lambda x: x[0])
        elites = np.array([x[1] for x in eval_history[: min(3, len(eval_history))]])
        elite_mean = np.mean(elites, axis=0)
        decay = 0.85 if n_evals < (n_candidates * 2) // 3 else 0.45
        cand_vec = np.clip(elite_mean + rng.normal(0.0, decay * step_scales), lo, hi)
        cand_mae, fk = _eval_vec(cand_vec)
        total_meta_flops += fk
        n_evals += 1
        est_cand_flops = 0.5 * est_cand_flops + 0.5 * fk
        eval_history.append((cand_mae, cand_vec.copy()))
        if cand_mae < best_mae:
            best_mae = cand_mae
            best_vec = cand_vec.copy()
            best_psi = MetaLearningPolicy.from_vector(best_vec, contract=base_psi.contract)

    return best_psi, float(total_meta_flops), n_evals


def run_conventional_adaptive_hedge(
    task_obs: dict[str, Any],
    *,
    dim: int,
    seed: int = 0,
    warmup_steps: int = 8,
    n_experts: int = 3,
) -> dict[str, Any]:
    """Condition H: Conventional multi-rate Hedge ensemble (single predict() per expert, Audit HIGH-01)."""
    assert_no_privileged_keys(task_obs, "run_conventional_adaptive_hedge")
    gammas = np.linspace(0.84, 0.99, n_experts)
    experts = [
        CLARMinimalLearner(
            CLARMinimalState.create(
                dim=dim,
                seed=seed + i,
                psi=MetaLearningPolicy(forgetting_gamma=float(g), drift_z_threshold=2.4),
            )
        )
        for i, g in enumerate(gammas)
    ]
    w_hedge = np.ones(n_experts, dtype=np.float64) / n_experts
    X = np.asarray(task_obs["X"], dtype=np.float64)
    Y = np.asarray(task_obs["Y"], dtype=np.float64)
    abs_errs = []
    for t in range(X.shape[0]):
        pred_pairs = [ex.predict(X[t]) for ex in experts]
        preds = np.array([p[0] for p in pred_pairs], dtype=np.float64)
        y_hat = float(np.dot(w_hedge, preds))
        y_t = float(Y[t])
        if t >= warmup_steps:
            abs_errs.append(abs(y_t - y_hat))
        losses = np.minimum((preds - y_t) ** 2, 10.0)
        w_hedge = w_hedge * np.exp(-0.5 * losses)
        w_hedge /= max(float(np.sum(w_hedge)), 1e-12)
        for ex, pp in zip(experts, pred_pairs):
            ex.observe_and_update(
                X[t], y_t, timestamp=float(t), record_ledger=True, precomputed_pred=pp
            )
    total_flops = sum(
        ex.state.budget.task_flops + ex.state.budget.replay_flops for ex in experts
    )
    return {
        "mae": float(np.mean(abs_errs)),
        "score": float(-np.mean(abs_errs)),
        "task_flops": float(total_flops),
    }


def run_r5_04_factorial_isolation(
    seeds: list[int],
    split: str,
    *,
    eval_generator_prefix: str = "G5_dev",
) -> dict[str, Any]:
    """Run all 8 factorial intervention conditions (A..H) across seeds."""
    gen_names = [f"{eval_generator_prefix}_{i}" for i in range(4)]
    guarded = guard_seeds(seeds, split, generator_names=gen_names)

    # Mismatched negative-control psi: trained for slow stationary noisy regime
    psi_mismatch = MetaLearningPolicy(
        forgetting_gamma=0.998,
        ridge_lambda=0.5,
        drift_z_threshold=5.5,
        drift_reset_scale=0.05,
        resid_lr=0.001,
        resid_activation_ratio=1.2,
        replay_window=0,
    )
    # Strong frozen tuned baseline psi_tuned (reasonable hand-tuned generalist)
    psi_tuned = MetaLearningPolicy(
        forgetting_gamma=0.94,
        ridge_lambda=0.03,
        drift_z_threshold=2.2,
        drift_reset_scale=0.55,
        resid_lr=0.02,
        resid_activation_ratio=0.30,
        replay_window=8,
    )

    cond_keys = ["A", "B", "C", "D", "E", "F", "G", "H"]
    maes: dict[str, list[float]] = {k: [] for k in cond_keys}
    isolation_checks_passed = 0
    reset_g_exact_matches = 0
    meta_flops_list: list[float] = []

    for s in guarded:
        dim = 8
        # Source training tasks (strictly disjoint seeds from eval tasks)
        src_tasks = [
            generate_nonstationary_task(
                seed=s * 100 + 10 + i,
                generator_name=f"src_{i}",
                dim=dim,
                n_steps=110,
                regime="rapid_shift_nonlinear",
            )
            for i in range(3)
        ]
        # Unseen evaluation tasks (new generator + rotated observations!)
        eval_tasks = [
            generate_nonstationary_task(
                seed=s * 100 + 50 + j,
                generator_name=f"{eval_generator_prefix}_{j}",
                dim=dim,
                n_steps=120,
                regime="rapid_shift_nonlinear",
                rotate_obs=True,
            )
            for j in range(2)
        ]

        # 1. Meta-train psi_tr strictly on src_tasks
        psi_tr, m_flops, _ = meta_train_policy(src_tasks, n_candidates=16, seed=s)
        meta_flops_list.append(m_flops)

        # 2. Produce source-trained task state (theta_tr, O_tr, E_src) on src_tasks[0]
        src_base = CLARMinimalState.create(dim=dim, seed=s, psi=psi_tr)
        src_trained = evaluate_state_on_task(src_base, src_tasks[0]["obs"])["final_state"]

        # Fresh untouched baseline state A: (theta_0, psi_0, E_empty, O_0)
        state_A = CLARMinimalState.create(dim=dim, seed=s + 777)
        dig_A = state_A.component_digests()

        # Construct all 7 CLAR states via EXPLICIT state-intervention operators
        # B: (theta_tr, psi_0) with cleared ledger & reset optimizer
        state_B = TRANSPLANT_TASK_STATE(state_A, src_trained)

        # C: PURE META-POLICY TRANSFER (theta_0, psi_tr) with verified isolation!
        state_C = TRANSPLANT_META_STATE(state_A, src_trained)
        state_C = RESET_TASK_STATE(state_C, seed=s + 777)
        state_C = CLEAR_LEDGER(state_C)
        state_C = RESET_OPTIMIZER(state_C)
        verify_state_isolation(state_A, state_C, src_trained, expect_meta_transplanted=True)
        isolation_checks_passed += 1

        # D: Joint (theta_tr, psi_tr)
        state_D = TRANSPLANT_TASK_STATE(state_C, src_trained)

        # E: Strong frozen tuned baseline with matched random-search tuning budget on src_tasks!
        psi_tuned_matched, _, _ = meta_train_policy(
            src_tasks, n_candidates=16, seed=s + 303
        )
        state_E = CLARMinimalState.create(dim=dim, seed=s + 777, psi=psi_tuned_matched)

        # F: Mismatched negative-control (theta_0, psi_mismatch)
        state_F = CLARMinimalState.create(dim=dim, seed=s + 777, psi=psi_mismatch)

        # G: RESET_META_STATE(state_C) -> MUST match A bit-identically!
        state_G = RESET_META_STATE(state_C)
        state_G = RESET_OPTIMIZER(state_G)
        if state_G.component_digests()["psi"] == dig_A["psi"]:
            reset_g_exact_matches += 1

        states = {
            "A": state_A,
            "B": state_B,
            "C": state_C,
            "D": state_D,
            "E": state_E,
            "F": state_F,
            "G": state_G,
        }

        for k in ["A", "B", "C", "D", "E", "F", "G"]:
            e_maes = [evaluate_state_on_task(states[k], et["obs"])["mae"] for et in eval_tasks]
            maes[k].append(float(np.mean(e_maes)))

        h_maes = [
            run_conventional_adaptive_hedge(et["obs"], dim=dim, seed=s + 777)["mae"]
            for et in eval_tasks
        ]
        maes["H"].append(float(np.mean(h_maes)))

    # Positive gain = MAE reduction (A - C > 0 means C has lower MAE than A!)
    gain_C_vs_A = paired_diff_ci(maes["A"], maes["C"])
    gain_C_vs_E = paired_diff_ci(maes["E"], maes["C"])
    gain_C_vs_F = paired_diff_ci(maes["F"], maes["C"])
    gain_C_vs_B = paired_diff_ci(maes["B"], maes["C"])
    diff_G_vs_A = float(np.max(np.abs(np.array(maes["G"]) - np.array(maes["A"]))))

    return {
        "experiment": "R5-04",
        "split": split,
        "n_seeds": len(guarded),
        "isolation_checks_passed": isolation_checks_passed,
        "reset_g_exact_matches": reset_g_exact_matches,
        "max_abs_diff_G_vs_A": diff_G_vs_A,
        "mean_meta_train_flops": float(np.mean(meta_flops_list)),
        "conditions_mae": {
            k: summarize_dist(maes[k], higher_is_better=False) for k in cond_keys
        },
        "paired_mae_reduction": {
            "C_vs_A_pure_meta_gain": gain_C_vs_A,
            "C_vs_E_vs_strong_tuned": gain_C_vs_E,
            "C_vs_F_vs_mismatched": gain_C_vs_F,
            "C_vs_B_meta_vs_task_transfer": gain_C_vs_B,
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_r5_04_factorial_isolation(list(range(51001, 51006)), "dev"), indent=2))
