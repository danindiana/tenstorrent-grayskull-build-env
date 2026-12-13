"""Controlled synthetic SCM environments (CC-01 through CC-08, Obs-Equiv Pair,
Active Curiosity with Noisy-TV Distractor, and Non-Convex Multi-Objective Pareto).

STRICT BOUNDARY RULE:
Every generator returns a dict with TWO strictly separated keys:
  - "learner_data": ONLY variables legally observable by deployable learners.
  - "oracle_truth": ground-truth SCM parameters, exact credit, hidden U (EVALUATOR ONLY).
"""

from __future__ import annotations
import numpy as np
from reference.exact_credit import exact_interaction_2x2, exact_obs_equiv_pair_spec


def random_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-distributed random orthogonal matrix Q in O(dim) via QR."""
    a = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    return q * d


# ---------------------------------------------------------------------------
# CC-01: Independent Mechanisms (2 action channels -> 2 objective channels)
# ---------------------------------------------------------------------------
def generate_cc01(
    n_obs: int = 400,
    n_int: int = 200,
    seed: int = 1001,
    rotate_obs: bool = True,
    action_corr_rho: float = 0.75,
    noise_std: float = 0.2,
) -> dict:
    rng = np.random.default_rng(seed)
    beta1, beta2 = 1.0, 1.0
    w1 = np.array([0.6, -0.4], dtype=np.float64)
    w2 = np.array([-0.5, 0.7], dtype=np.float64)

    def _sample(n: int, interventional: bool):
        x = rng.standard_normal((n, 4))
        if interventional:
            a1 = rng.integers(0, 2, size=n).astype(np.float64)
            a2 = rng.integers(0, 2, size=n).astype(np.float64)
        else:
            # Correlated observational actions induced by shared latent preference U_act
            z = rng.standard_normal(n)
            a1 = (z + rng.standard_normal(n) * np.sqrt(max(1.0 - action_corr_rho, 1e-4)) > 0).astype(np.float64)
            a2 = (z + rng.standard_normal(n) * np.sqrt(max(1.0 - action_corr_rho, 1e-4)) > 0).astype(np.float64)
        u1 = rng.normal(0.0, noise_std, size=n)
        u2 = rng.normal(0.0, noise_std, size=n)
        r1 = beta1 * (2.0 * a1 - 1.0) + x[:, 0:2] @ w1 + u1
        r2 = beta2 * (2.0 * a2 - 1.0) + x[:, 2:4] @ w2 + u2
        r_vec = np.stack([r1, r2], axis=-1)
        actions = np.stack([a1, a2], axis=-1)
        return x, actions, r_vec, np.stack([u1, u2], axis=-1)

    x_obs, a_obs, r_obs, u_obs = _sample(n_obs, interventional=False)
    x_int, a_int, r_int, u_int = _sample(n_int, interventional=True)

    x_all = np.concatenate([x_obs, x_int], axis=0)
    a_all = np.concatenate([a_obs, a_int], axis=0)
    r_all = np.concatenate([r_obs, r_int], axis=0)
    u_all = np.concatenate([u_obs, u_int], axis=0)
    int_flag = np.concatenate([np.zeros(n_obs), np.ones(n_int)], axis=0).astype(np.int64)

    # Random orthogonal rotation of context X (prevents channel-index hardcoding!)
    Q = random_orthogonal(4, rng) if rotate_obs else np.eye(4)
    obs_all = x_all @ Q.T

    # Ground-truth credit matrix C[action_channel, objective_channel] for do(1) - do(0)
    true_credit = np.array([[2.0 * beta1, 0.0], [0.0, 2.0 * beta2]], dtype=np.float64)

    return {
        "env_id": "CC-01",
        "seed": seed,
        "learner_data": {
            "obs": obs_all,
            "actions": a_all,
            "rewards": r_all,
            "intervention_flag": int_flag,
            "objective_names": ["R_channel_1", "R_channel_2"],
        },
        "oracle_truth": {
            "true_credit_matrix": true_credit,  # [M=2, K=2]
            "true_interaction": np.zeros((2,), dtype=np.float64),
            "Q_rotation": Q,
            "raw_context": x_all,
            "hidden_u": u_all,
            "beta": np.array([beta1, beta2]),
            "w1": w1,
            "w2": w2,
        },
    }


# ---------------------------------------------------------------------------
# CC-02: Delayed Credit with Independent Physical Time & Distractors
# ---------------------------------------------------------------------------
def generate_cc02(
    n_episodes: int = 300,
    n_distractors: int = 16,
    total_phys_time_s: float = 10.0,
    seed: int = 1002,
    obs_dim: int = 8,
    noise_std: float = 0.15,
    beta: float = 1.0,
    rotate_obs: bool = True,
) -> dict:
    """Consequential cue+action at t=0, followed by n_distractors irrelevant ticks
    spanning total_phys_time_s seconds (independently varied from n_distractors!)."""
    rng = np.random.default_rng(seed)
    T = 1 + n_distractors
    Q = random_orthogonal(obs_dim, rng) if rotate_obs else np.eye(obs_dim)

    raw_obs = np.zeros((n_episodes, T, obs_dim), dtype=np.float64)
    actions = np.zeros((n_episodes, T), dtype=np.float64)
    dt_env = np.zeros((n_episodes, T), dtype=np.float64)
    cues = rng.choice([-1.0, 1.0], size=n_episodes)

    # Step 0: consequential cue in dim 0 + relevance marker in dim 1 + random context in dims 2..
    a0 = rng.integers(0, 2, size=n_episodes).astype(np.float64)
    raw_obs[:, 0, 0] = cues
    raw_obs[:, 0, 1] = 1.0  # salient event feature (rotated by Q so no channel shortcut!)
    raw_obs[:, 0, 2:] = rng.normal(0.0, 0.3, size=(n_episodes, obs_dim - 2))
    actions[:, 0] = a0
    dt_env[:, 0] = 0.0

    # Steps 1..T-1: distractor ticks with zero causal effect on R
    if n_distractors > 0:
        raw_obs[:, 1:, 0] = rng.normal(0.0, 0.7, size=(n_episodes, n_distractors))
        raw_obs[:, 1:, 1] = -0.2 + rng.normal(0.0, 0.1, size=(n_episodes, n_distractors))
        raw_obs[:, 1:, 2:] = rng.normal(0.0, 0.7, size=(n_episodes, n_distractors, obs_dim - 2))
        actions[:, 1:] = rng.integers(0, 2, size=(n_episodes, n_distractors)).astype(np.float64)
        # Positive variable physical intervals summing exactly to total_phys_time_s
        raw_gaps = rng.exponential(scale=1.0, size=(n_episodes, n_distractors))
        dt_env[:, 1:] = raw_gaps / np.sum(raw_gaps, axis=1, keepdims=True) * total_phys_time_s

    obs_rot = np.einsum("ntd,kd->ntk", raw_obs, Q)
    u_r = rng.normal(0.0, noise_std, size=n_episodes)
    rewards = beta * cues * (2.0 * a0 - 1.0) + u_r

    # Exact per-step ground-truth credit C_t(1, 0 | H_t): non-zero ONLY at t=0
    true_step_credit = np.zeros((n_episodes, T), dtype=np.float64)
    true_step_credit[:, 0] = 2.0 * beta * cues

    return {
        "env_id": "CC-02",
        "seed": seed,
        "learner_data": {
            "obs": obs_rot,            # [N, T, D_obs]
            "actions": actions,        # [N, T]
            "dt_env": dt_env,          # [N, T] physical seconds
            "rewards": rewards[:, None],  # [N, K=1] delivered only at episode end
            "intervention_flag": np.ones(n_episodes, dtype=np.int64),
            "objective_names": ["R_delayed"],
        },
        "oracle_truth": {
            "true_step_credit": true_step_credit,
            "consequential_step": 0,
            "cues": cues,
            "Q_rotation": Q,
            "hidden_u": u_r,
            "n_distractors": n_distractors,
            "total_phys_time_s": total_phys_time_s,
        },
    }


# ---------------------------------------------------------------------------
# CC-03: Latent Confounding (Simpson Sign Reversal) + Obs-Equiv Pair + Curiosity
# ---------------------------------------------------------------------------
def generate_cc03_confounded(
    n_obs: int = 500,
    n_int: int = 120,
    seed: int = 1003,
    theta_causal: float = -1.0,
    theta_conf: float = 3.0,
    p_a1_u1: float = 0.85,
    p_a1_u0: float = 0.15,
    noise_std: float = 0.2,
) -> dict:
    rng = np.random.default_rng(seed)

    # Observational stream (confounded by unobserved U_c!)
    u_obs = rng.integers(0, 2, size=n_obs).astype(np.float64)
    p_a = np.where(u_obs > 0.5, p_a1_u1, p_a1_u0)
    a_obs = (rng.random(n_obs) < p_a).astype(np.float64)
    eps_obs = rng.normal(0.0, noise_std, size=n_obs)
    r_obs = theta_causal * a_obs + theta_conf * u_obs + eps_obs

    # Interventional stream (randomized do(A) breaks U_c -> A)
    u_int = rng.integers(0, 2, size=n_int).astype(np.float64)
    a_int = rng.integers(0, 2, size=n_int).astype(np.float64)
    eps_int = rng.normal(0.0, noise_std, size=n_int)
    r_int = theta_causal * a_int + theta_conf * u_int + eps_int

    a_all = np.concatenate([a_obs, a_int])
    r_all = np.concatenate([r_obs, r_int])
    u_all = np.concatenate([u_obs, u_int])
    int_flag = np.concatenate([np.zeros(n_obs), np.ones(n_int)]).astype(np.int64)

    obs_naive_analytical = theta_causal + theta_conf * (p_a1_u1 - p_a1_u0)

    return {
        "env_id": "CC-03-Confounded",
        "seed": seed,
        "learner_data": {
            "obs": np.ones((n_obs + n_int, 1), dtype=np.float64),
            "actions": a_all[:, None],
            "rewards": r_all[:, None],
            "intervention_flag": int_flag,
            "objective_names": ["R_outcome"],
        },
        "oracle_truth": {
            "true_causal_credit": theta_causal,
            "analytical_naive_obs_diff": obs_naive_analytical,
            "theta_conf": theta_conf,
            "hidden_u": u_all,
        },
    }


def generate_cc03_obs_equiv(
    true_model: str = "M2",
    n_obs: int = 600,
    n_int: int = 40,
    seed: int = 1003,
) -> dict:
    """Generate data from either M1 (+0.70) or M2 (-0.15) of the observationally equivalent pair."""
    rng = np.random.default_rng(seed)
    spec = exact_obs_equiv_pair_spec()[true_model]

    def _draw(n: int, do_mode: bool):
        u = (rng.random(n) < spec["p_u1"]).astype(np.int64)
        if do_mode:
            a = rng.integers(0, 2, size=n)
        else:
            pa = np.array([spec["p_a1_given_u"][int(ui)] for ui in u])
            a = (rng.random(n) < pa).astype(np.int64)
        pr = np.array([spec["p_r1_given_a_u"][(int(ai), int(ui))] for ai, ui in zip(a, u)])
        r = (rng.random(n) < pr).astype(np.int64)
        return u, a, r

    u_obs, a_obs, r_obs = _draw(n_obs, do_mode=False)
    u_int, a_int, r_int = _draw(n_int, do_mode=True)

    return {
        "env_id": f"CC-03-ObsEquiv-{true_model}",
        "seed": seed,
        "learner_data": {
            "obs_a": a_obs,
            "obs_r": r_obs,
            "int_a": a_int,
            "int_r": r_int,
        },
        "oracle_truth": {
            "true_model": true_model,
            "true_credit": spec["true_credit"],
            "hidden_u_obs": u_obs,
            "hidden_u_int": u_int,
        },
    }


# ---------------------------------------------------------------------------
# CC-04: Synergy, Redundancy, XOR, Inhibition, Continuous Threshold
# ---------------------------------------------------------------------------
def generate_cc04(
    mechanism: str = "AND",
    n_samples: int = 400,
    seed: int = 1004,
    noise_std: float = 0.10,
) -> dict:
    rng = np.random.default_rng(seed)
    if mechanism == "THRESHOLD_CONT":
        a = rng.uniform(-1.0, 1.0, size=n_samples)
        b = rng.uniform(-1.0, 1.0, size=n_samples)
        u = rng.normal(0.0, noise_std, size=n_samples)
        r = 0.5 * a + 0.5 * b + 1.5 * (a + b > 0.5).astype(np.float64) + u
        # Reference binary corner evaluation at {0, 1}
        r00 = 0.0
        r10 = 0.5 + 1.5 * 1.0
        r01 = 0.5 + 1.5 * 1.0
        r11 = 1.0 + 1.5 * 1.0
        decomp = exact_interaction_2x2(r00, r10, r01, r11)
    else:
        a = rng.integers(0, 2, size=n_samples).astype(np.float64)
        b = rng.integers(0, 2, size=n_samples).astype(np.float64)
        u = rng.normal(0.0, noise_std, size=n_samples)
        if mechanism == "AND":
            f_val = a * b
            decomp = exact_interaction_2x2(0.0, 0.0, 0.0, 1.0)
        elif mechanism == "OR":
            f_val = np.maximum(a, b)
            decomp = exact_interaction_2x2(0.0, 1.0, 1.0, 1.0)
        elif mechanism == "XOR":
            f_val = np.abs(a - b)
            decomp = exact_interaction_2x2(0.0, 1.0, 1.0, 0.0)
        elif mechanism == "INHIBITION":
            f_val = a * (1.0 - b)
            decomp = exact_interaction_2x2(0.0, 1.0, 0.0, 0.0)
        else:
            raise ValueError(f"Unknown CC-04 mechanism: {mechanism}")
        r = f_val + u

    return {
        "env_id": f"CC-04-{mechanism}",
        "seed": seed,
        "learner_data": {
            "obs": np.ones((n_samples, 1), dtype=np.float64),
            "actions": np.stack([a, b], axis=-1),
            "rewards": r[:, None],
            "intervention_flag": np.ones(n_samples, dtype=np.int64),
            "objective_names": [f"R_{mechanism}"],
        },
        "oracle_truth": {
            "mechanism": mechanism,
            "decomp": decomp,
            "hidden_u": u,
        },
    }


# ---------------------------------------------------------------------------
# CC-05: Causal Mediation (Identifiable vs Mediator-Confounded)
# ---------------------------------------------------------------------------
def generate_cc05(
    n_samples: int = 500,
    seed: int = 1005,
    gamma_int: float = 0.0,
    mediator_confounded: bool = False,
    include_do_z: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)
    alpha = 1.5
    gamma_d = 0.4
    gamma_m = 1.2

    a = rng.integers(0, 2, size=n_samples).astype(np.float64)
    u_zr = rng.normal(0.0, 1.0, size=n_samples) if mediator_confounded else np.zeros(n_samples)
    u_z = rng.normal(0.0, 0.3, size=n_samples)
    u_r = rng.normal(0.0, 0.15, size=n_samples)

    do_z_flag = np.zeros(n_samples, dtype=np.int64)
    if include_do_z:
        # Half of samples have randomized intervention on Z
        do_z_flag[n_samples // 2 :] = 1
        z_obs = alpha * a + 0.8 * u_zr + u_z
        z_int = rng.uniform(-0.5, 2.5, size=n_samples)
        z = np.where(do_z_flag == 1, z_int, z_obs)
    else:
        z = alpha * a + 0.8 * u_zr + u_z

    r = gamma_d * a + gamma_m * z + gamma_int * (a * z) + (1.2 * u_zr) + u_r

    te = gamma_d + (gamma_m + gamma_int) * alpha
    cde_z0 = gamma_d
    cde_z1 = gamma_d + gamma_int * 1.0
    nde = gamma_d
    nie = gamma_m * alpha

    return {
        "env_id": "CC-05-Mediation",
        "seed": seed,
        "learner_data": {
            "actions": a[:, None],
            "mediator": z[:, None],
            "rewards": r[:, None],
            "intervention_a_flag": np.ones(n_samples, dtype=np.int64),
            "intervention_z_flag": do_z_flag,
            "objective_names": ["R_mediated"],
        },
        "oracle_truth": {
            "TE": te,
            "CDE_z0": cde_z0,
            "CDE_z1": cde_z1,
            "NDE": nde,
            "NIE": nie,
            "mediator_confounded": mediator_confounded,
            "cde_identifiable": (not mediator_confounded) or include_do_z,
            "te_identifiable": True,
            "hidden_u_zr": u_zr,
        },
    }


# ---------------------------------------------------------------------------
# CC-06: Spurious Predictors (Post-Causal Distractor Reversal OOD)
# ---------------------------------------------------------------------------
def generate_cc06(
    n_train: int = 500,
    n_ood: int = 300,
    n_int_probe: int = 100,
    seed: int = 1006,
) -> dict:
    """Action A causes latent outcome Y* = (2A - 1) + U_Y; noisy R = Y* + U_R.
    Spurious cue S = +0.95 * Y* + U_S in training (higher predictive R^2 than A!),
    and flips to S = -0.95 * Y* + U_S in OOD evaluation!
    Interventional probes intervene on S independently of Y* (do(S)) to test whether S causes R."""
    rng = np.random.default_rng(seed)

    def _draw(n: int, s_sign: float, do_s: bool = False):
        a = rng.integers(0, 2, size=n).astype(np.float64)
        u_y = rng.normal(0.0, 0.5, size=n)
        y_star = (2.0 * a - 1.0) + u_y
        if do_s:
            s = rng.normal(0.0, 1.2, size=n)
        else:
            s = s_sign * 0.95 * y_star + rng.normal(0.0, 0.1, size=n)
        r = y_star + rng.normal(0.0, 0.1, size=n)
        return a, s, r, y_star

    a_tr, s_tr, r_tr, y_tr = _draw(n_train, s_sign=+1.0, do_s=False)
    a_pr, s_pr, r_pr, y_pr = _draw(n_int_probe, s_sign=0.0, do_s=True)
    a_ood, s_ood, r_ood, y_ood = _draw(n_ood, s_sign=-1.0, do_s=False)

    return {
        "env_id": "CC-06-Spurious",
        "seed": seed,
        "learner_data": {
            "train_a": a_tr,
            "train_s": s_tr,
            "train_r": r_tr,
            "probe_a": a_pr,
            "probe_s": s_pr,
            "probe_r": r_pr,
            "ood_a": a_ood,
            "ood_s": s_ood,
            "ood_r": r_ood,
        },
        "oracle_truth": {
            "true_credit_a": 2.0,
            "true_credit_s": 0.0,
            "train_y_star": y_tr,
            "ood_y_star": y_ood,
        },
    }


# ---------------------------------------------------------------------------
# CC-07: Localized Mechanism Replacement (3 Mechanisms, Phase 1 -> Phase 2)
# ---------------------------------------------------------------------------
def generate_cc07(
    n_phase1: int = 450,
    n_phase2: int = 120,
    n_eval: int = 300,
    seed: int = 1007,
    noise_std: float = 0.15,
) -> dict:
    rng = np.random.default_rng(seed)
    w_ctx = np.array([
        [0.5, -0.3, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.6, 0.4, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -0.5, 0.5],
    ], dtype=np.float64)
    beta_p1 = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    beta_p2 = np.array([1.0, -1.5, 1.0], dtype=np.float64)  # ONLY Mechanism 2 flips!

    def _draw(n: int, beta: np.ndarray):
        x = rng.standard_normal((n, 6))
        a = rng.integers(0, 2, size=(n, 3)).astype(np.float64)
        u = rng.normal(0.0, noise_std, size=(n, 3))
        r = (2.0 * a - 1.0) * beta[None, :] + x @ w_ctx.T + u
        return x, a, r, u

    x1, a1, r1, u1 = _draw(n_phase1, beta_p1)
    x2, a2, r2, u2 = _draw(n_phase2, beta_p2)
    xe, ae, re, ue = _draw(n_eval, beta_p2)

    # Random orthogonal rotation Q on context X prevents column-index slicing shortcuts!
    Q = random_orthogonal(6, rng)
    x1_rot = x1 @ Q.T
    x2_rot = x2 @ Q.T
    xe_rot = xe @ Q.T

    return {
        "env_id": "CC-07-MechReplace",
        "seed": seed,
        "learner_data": {
            "p1_x": x1_rot, "p1_a": a1, "p1_r": r1,
            "p2_x": x2_rot, "p2_a": a2, "p2_r": r2,
            "eval_x": xe_rot, "eval_a": ae, "eval_r": re,
            "objective_names": ["R_accuracy", "R_completion", "R_efficiency"],
        },
        "oracle_truth": {
            "beta_phase1": beta_p1,
            "beta_phase2": beta_p2,
            "changed_mechanism": 1,  # 0-indexed Mechanism 2
            "frozen_mechanisms": [0, 2],
            "true_credit_p1": 2.0 * beta_p1,
            "true_credit_p2": 2.0 * beta_p2,
            "w_ctx": w_ctx,
            "Q_rotation": Q,
        },
    }


# ---------------------------------------------------------------------------
# CC-08: Entangled Reservoir Causal Abstraction Environment
# ---------------------------------------------------------------------------
def generate_cc08(
    n_train: int = 600,
    n_eval_pairs: int = 250,
    obs_dim: int = 16,
    seed: int = 1008,
) -> dict:
    """Two independent binary causal mechanisms Z1, Z2 in {-1, +1} plus nuisance Z_noise
    embedded through a dense random orthogonal mixing Q and mild tanh nonlinearity:
      h_raw = tanh(0.8 * (Q @ [Z1, Z2, nuisance...]))
    Outcomes:
      R1 = 1.5 * Z1 + 0.2 * Z_n0
      R2 = 1.5 * Z2 + 0.2 * Z_n1
    Provides exact counterfactual pairs for interchange evaluation (evaluator-only!)."""
    rng = np.random.default_rng(seed)
    Q = random_orthogonal(obs_dim, rng)

    def _embed(z1: np.ndarray, z2: np.ndarray, nuis: np.ndarray) -> np.ndarray:
        lat = np.concatenate([z1[:, None], z2[:, None], nuis], axis=1)
        return np.tanh(0.8 * (lat @ Q.T))

    def _outcomes(z1: np.ndarray, z2: np.ndarray, nuis: np.ndarray) -> np.ndarray:
        r1 = 1.5 * z1 + 0.2 * nuis[:, 0]
        r2 = 1.5 * z2 + 0.2 * nuis[:, 1]
        return np.stack([r1, r2], axis=-1)

    z1_tr = rng.choice([-1.0, 1.0], size=n_train)
    z2_tr = rng.choice([-1.0, 1.0], size=n_train)
    nu_tr = rng.normal(0.0, 0.5, size=(n_train, obs_dim - 2))
    h_tr = _embed(z1_tr, z2_tr, nu_tr)
    r_tr = _outcomes(z1_tr, z2_tr, nu_tr) + rng.normal(0.0, 0.08, size=(n_train, 2))

    # Interventional pairs (base, source) for interchange evaluation
    z1_b = rng.choice([-1.0, 1.0], size=n_eval_pairs)
    z2_b = rng.choice([-1.0, 1.0], size=n_eval_pairs)
    nu_b = rng.normal(0.0, 0.5, size=(n_eval_pairs, obs_dim - 2))
    h_b = _embed(z1_b, z2_b, nu_b)
    r_b = _outcomes(z1_b, z2_b, nu_b)

    z1_s = rng.choice([-1.0, 1.0], size=n_eval_pairs)
    z2_s = rng.choice([-1.0, 1.0], size=n_eval_pairs)
    nu_s = rng.normal(0.0, 0.5, size=(n_eval_pairs, obs_dim - 2))
    h_s = _embed(z1_s, z2_s, nu_s)

    # Exact abstract counterfactual outcomes under do(Z1 = Z1_src) and do(Z2 = Z2_src)
    r_cf_do_z1 = _outcomes(z1_s, z2_b, nu_b)
    r_cf_do_z2 = _outcomes(z1_b, z2_s, nu_b)

    # Separate training pairs for IIT privileged control ONLY
    z1_ib = rng.choice([-1.0, 1.0], size=n_train)
    z2_ib = rng.choice([-1.0, 1.0], size=n_train)
    nu_ib = rng.normal(0.0, 0.5, size=(n_train, obs_dim - 2))
    z1_is = rng.choice([-1.0, 1.0], size=n_train)
    z2_is = rng.choice([-1.0, 1.0], size=n_train)
    nu_is = rng.normal(0.0, 0.5, size=(n_train, obs_dim - 2))

    return {
        "env_id": "CC-08-Abstraction",
        "seed": seed,
        "learner_data": {
            "h_train": h_tr,
            "a_train": np.stack([(z1_tr > 0).astype(float), (z2_tr > 0).astype(float)], axis=-1),
            "r_train": r_tr,
            "h_base": h_b,
            "h_src": h_s,
            "r_base": r_b,
        },
        "privileged_iit_data": {
            "h_base": _embed(z1_ib, z2_ib, nu_ib),
            "h_src": _embed(z1_is, z2_is, nu_is),
            "r_cf_do_z1": _outcomes(z1_is, z2_ib, nu_ib),
            "r_cf_do_z2": _outcomes(z1_ib, z2_is, nu_ib),
        },
        "oracle_truth": {
            "Q_rotation": Q,
            "r_cf_do_z1": r_cf_do_z1,
            "r_cf_do_z2": r_cf_do_z2,
            "z1_base": z1_b, "z2_base": z2_b,
            "z1_src": z1_s, "z2_src": z2_s,
        },
    }


# ---------------------------------------------------------------------------
# Non-Convex Multi-Objective Pareto Benchmark (Section 9)
# ---------------------------------------------------------------------------
def generate_nonconvex_pareto_env() -> dict:
    """5-action multi-objective decision problem with 5 declared channels:
    (R_accuracy, R_completion, R_efficiency, R_learning, R_robustness).
    Action A2 lies in a NON-CONVEX region of the Pareto frontier:
      - A0: (0.95, 0.20, 0.90, 0.50, 0.85)  [high acc, low completion]
      - A1: (0.20, 0.95, 0.90, 0.50, 0.85)  [low acc, high completion]
      - A2: (0.55, 0.55, 0.90, 0.55, 0.90)  [BALANCED, Pareto-optimal, NON-CONVEX in (acc, comp) since 0.55 < 0.5*(0.95+0.20)=0.575!]
      - A3: (0.50, 0.50, 0.40, 0.40, 0.40)  [strictly Pareto-dominated by A2]
      - A4: (0.98, 0.98, 0.10, 0.20, 0.15)  [violates robustness/efficiency constraint]
    Proves analytically that NO positive linear scalarization over (R_acc, R_comp) can ever select A2!"""
    actions_r = np.array([
        [0.95, 0.20, 0.90, 0.50, 0.85],  # A0
        [0.20, 0.95, 0.90, 0.50, 0.85],  # A1
        [0.55, 0.55, 0.90, 0.55, 0.90],  # A2 (non-convex Pareto optimal!)
        [0.50, 0.50, 0.40, 0.40, 0.40],  # A3 (dominated by A2)
        [0.98, 0.98, 0.10, 0.20, 0.15],  # A4 (high acc/comp, violates constraints)
    ], dtype=np.float64)
    return {
        "env_id": "PARETO-5OBJ",
        "objective_names": ["R_accuracy", "R_completion", "R_efficiency", "R_learning", "R_robustness"],
        "action_means": actions_r,
        "pareto_optimal_indices": [0, 1, 2, 4],
        "dominated_indices": [3],
        "nonconvex_balanced_action": 2,
        "constraint_thresholds": {"R_accuracy": 0.50, "R_completion": 0.50, "R_robustness": 0.80},
    }
