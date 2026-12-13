"""Stage B Transparent Reference: Exact analytical causal credit, Manski bounds,
conjugate Bayesian structural posteriors P(G, theta | D), and consequential EIG.

Serves as the differential testing oracle for CLAR's optimized & neural implementations.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ExactInteractionDecomp:
    """Exact non-additive 2x2 interventional decomposition."""
    r00: float
    r10: float
    r01: float
    r11: float
    main_a_at_b0: float     # R10 - R00
    main_b_at_a0: float     # R01 - R00
    marginal_ate_a: float   # 0.5*(R10 - R00) + 0.5*(R11 - R01) under uniform B
    marginal_ate_b: float   # 0.5*(R01 - R00) + 0.5*(R11 - R10) under uniform A
    interaction_iab: float  # R11 - R10 - R01 + R00
    classification: str     # additive | synergistic | redundant | inhibitory | pure_synergy_xor


def exact_interaction_2x2(r00: float, r10: float, r01: float, r11: float, tol: float = 1e-6) -> ExactInteractionDecomp:
    main_a0 = r10 - r00
    main_b0 = r01 - r00
    ate_a = 0.5 * ((r10 - r00) + (r11 - r01))
    ate_b = 0.5 * ((r01 - r00) + (r11 - r10))
    iab = r11 - r10 - r01 + r00

    if abs(iab) <= tol:
        cls = "additive"
    elif abs(ate_a) <= tol and abs(ate_b) <= tol and abs(iab) > tol:
        cls = "pure_synergy_xor"
    elif iab > tol:
        cls = "synergistic"
    else:
        # Distinguish inhibitory (B suppresses A: R11 < R10 or A suppresses B: R11 < R01)
        # from redundancy (R11 >= max(R10, R01) - tol while I_AB < 0)
        if r11 < max(r10, r01) - tol:
            cls = "inhibitory"
        else:
            cls = "redundant"

    return ExactInteractionDecomp(
        r00=r00,
        r10=r10,
        r01=r01,
        r11=r11,
        main_a_at_b0=main_a0,
        main_b_at_a0=main_b0,
        marginal_ate_a=ate_a,
        marginal_ate_b=ate_b,
        interaction_iab=iab,
        classification=cls,
    )


def exact_manski_bounds_binary(p_a1_r1: float, p_a1_r0: float, p_a0_r1: float, p_a0_r0: float) -> tuple[float, float]:
    """Sharp assumption-free observational bounds on C(1,0) = P(R=1|do(A=1)) - P(R=1|do(A=0))
    for binary A, R in {0,1} (Manski 1990 / Pearl 2009).

    P(R=1|do(A=1)) in [P(A=1,R=1), P(A=1,R=1) + P(A=0)]
    P(R=1|do(A=0)) in [P(A=0,R=1), P(A=0,R=1) + P(A=1)]
    """
    p_a1 = p_a1_r1 + p_a1_r0
    p_a0 = p_a0_r1 + p_a0_r0
    assert abs((p_a1 + p_a0) - 1.0) < 1e-9, "Joint distribution must sum to 1."
    do1_lo, do1_hi = p_a1_r1, p_a1_r1 + p_a0
    do0_lo, do0_hi = p_a0_r1, p_a0_r1 + p_a1
    return (do1_lo - do0_hi, do1_hi - do0_lo)


def exact_obs_equiv_pair_spec() -> dict[str, dict]:
    """Exact specification of the observationally equivalent binary SCM pair (M1, M2).

    Both produce IDENTICAL P(A, R):
      P(A=1, R=1) = 0.425, P(A=1, R=0) = 0.075, P(A=0, R=1) = 0.075, P(A=0, R=0) = 0.425
    while having opposite-sign interventional effects:
      M1: C(1, 0) = +0.70  (unconfounded positive causal effect)
      M2: C(1, 0) = -0.15  (strongly confounded negative causal effect)
    """
    m1 = {
        "name": "M1_unconfounded_positive",
        "p_u1": 0.5,
        "p_a1_given_u": {0: 0.5, 1: 0.5},
        "p_r1_given_a_u": {(0, 0): 0.15, (0, 1): 0.15, (1, 0): 0.85, (1, 1): 0.85},
    }
    m2 = {
        "name": "M2_confounded_negative",
        "p_u1": 0.5,
        "p_a1_given_u": {0: 0.0, 1: 1.0},
        "p_r1_given_a_u": {(0, 0): 0.15, (0, 1): 1.0, (1, 0): 0.0, (1, 1): 0.85},
    }
    for m in (m1, m2):
        joint = {}
        for a in (0, 1):
            for r in (0, 1):
                prob = 0.0
                for u in (0, 1):
                    pu = m["p_u1"] if u == 1 else (1.0 - m["p_u1"])
                    pa = m["p_a1_given_u"][u] if a == 1 else (1.0 - m["p_a1_given_u"][u])
                    pr = m["p_r1_given_a_u"][(a, u)] if r == 1 else (1.0 - m["p_r1_given_a_u"][(a, u)])
                    prob += pu * pa * pr
                joint[(a, r)] = prob
        do1 = (1.0 - m["p_u1"]) * m["p_r1_given_a_u"][(1, 0)] + m["p_u1"] * m["p_r1_given_a_u"][(1, 1)]
        do0 = (1.0 - m["p_u1"]) * m["p_r1_given_a_u"][(0, 0)] + m["p_u1"] * m["p_r1_given_a_u"][(0, 1)]
        m["obs_joint"] = joint
        m["p_r1_do1"] = do1
        m["p_r1_do0"] = do0
        m["true_credit"] = do1 - do0
    return {"M1": m1, "M2": m2}


def exact_posterior_obs_equiv_pair(
    obs_a: np.ndarray,
    obs_r: np.ndarray,
    int_a: np.ndarray,
    int_r: np.ndarray,
    prior_m1: float = 0.5,
) -> dict[str, float]:
    """Exact Bayesian posterior P(M1 | D_obs, D_int) over the observationally equivalent pair.

    Critically:
    - Observational likelihood P(A, R | M1) == P(A, R | M2) identically, so D_obs contributes 0 log-LR.
    - Interventional likelihood P(R | do(A), M1) != P(R | do(A), M2), so D_int separates M1 and M2.
    """
    spec = exact_obs_equiv_pair_spec()
    m1, m2 = spec["M1"], spec["M2"]

    log_p1 = math.log(max(prior_m1, 1e-12))
    log_p2 = math.log(max(1.0 - prior_m1, 1e-12))

    # Observational terms (included explicitly to prove cancellation to machine precision)
    for a, r in zip(obs_a.astype(int), obs_r.astype(int)):
        log_p1 += math.log(max(m1["obs_joint"][(a, r)], 1e-15))
        log_p2 += math.log(max(m2["obs_joint"][(a, r)], 1e-15))

    # Interventional terms: graph mutilated, only P(R | do(A)) enters likelihood
    for a, r in zip(int_a.astype(int), int_r.astype(int)):
        p1_r1 = m1["p_r1_do1"] if a == 1 else m1["p_r1_do0"]
        p2_r1 = m2["p_r1_do1"] if a == 1 else m2["p_r1_do0"]
        p1 = p1_r1 if r == 1 else (1.0 - p1_r1)
        p2 = p2_r1 if r == 1 else (1.0 - p2_r1)
        log_p1 += math.log(max(p1, 1e-15))
        log_p2 += math.log(max(p2, 1e-15))

    max_lp = max(log_p1, log_p2)
    w1 = math.exp(log_p1 - max_lp)
    w2 = math.exp(log_p2 - max_lp)
    post_m1 = w1 / (w1 + w2)
    post_m2 = w2 / (w1 + w2)

    c1, c2 = m1["true_credit"], m2["true_credit"]
    mean_c = post_m1 * c1 + post_m2 * c2
    epi_var = post_m1 * (c1 - mean_c) ** 2 + post_m2 * (c2 - mean_c) ** 2
    epi_std = math.sqrt(max(epi_var, 0.0))

    # Entropy in nats
    entropy = 0.0
    for p in (post_m1, post_m2):
        if p > 1e-15:
            entropy -= p * math.log(p)

    # Abstain when posterior does not decisively identify sign/model
    abstain = float(epi_std >= 0.15 or max(post_m1, post_m2) < 0.90)

    return {
        "post_m1": post_m1,
        "post_m2": post_m2,
        "credit_mean": mean_c,
        "epistemic_std": epi_std,
        "posterior_entropy": entropy,
        "abstain": abstain,
    }


def exact_bayes_linear_credit(
    X_design: np.ndarray,
    y: np.ndarray,
    prior_var: float = 10.0,
    noise_var: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact conjugate Gaussian linear regression posterior (mean, covariance).

    Prior: w ~ N(0, prior_var * I)
    Likelihood: y | X, w ~ N(X w, noise_var * I)
    """
    n, d = X_design.shape
    prior_prec = (1.0 / prior_var) * np.eye(d, dtype=np.float64)
    if n == 0:
        return np.zeros(d, dtype=np.float64), prior_var * np.eye(d, dtype=np.float64)
    post_prec = prior_prec + (X_design.T @ X_design) / noise_var
    post_cov = np.linalg.inv(post_prec)
    post_mean = post_cov @ (X_design.T @ y) / noise_var
    return post_mean, post_cov


def exact_discrete_eig_binary(
    post_probs: np.ndarray,
    hyp_p_r1_given_do: np.ndarray,
) -> float:
    """Exact Expected Information Gain (mutual information I(H; R | do(a))) in nats
    for a binary outcome R under intervention do(a) across discrete hypotheses H.

    post_probs: [N_H] current posterior over hypotheses
    hyp_p_r1_given_do: [N_H] predicted P(R=1 | do(a), H=h)
    """
    p = np.asarray(post_probs, dtype=np.float64)
    q = np.clip(np.asarray(hyp_p_r1_given_do, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    p_r1 = float(np.sum(p * q))
    p_r1 = min(max(p_r1, 1e-12), 1.0 - 1e-12)
    # I(H; R) = H(R) - E_H[H(R | H)]
    h_marg = -(p_r1 * math.log(p_r1) + (1.0 - p_r1) * math.log(1.0 - p_r1))
    h_cond = -float(np.sum(p * (q * np.log(q) + (1.0 - q) * np.log(1.0 - q))))
    return max(0.0, h_marg - h_cond)
