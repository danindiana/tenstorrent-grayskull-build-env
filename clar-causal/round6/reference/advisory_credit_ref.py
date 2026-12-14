"""CLAR-Causal Round 6 — Clean-Room Mathematical Reference Implementations (`Section 21`).

Independent transparent reference functions used for differential testing against the
production modules (`advisor/advisory_credit.py`, `hardware/behavioral_fidelity_r6.py`,
`cooperation/generalized_cooperation_r6.py`).
"""

from __future__ import annotations

import math
from typing import Sequence


def ref_paired_help_harm(y0: Sequence[int], ya: Sequence[int]) -> dict[str, float]:
    """Reference calculation of p_help, p_harm, delta_p, and exact two-sided McNemar p."""
    assert len(y0) == len(ya) and len(y0) > 0
    n = len(y0)
    n_help = sum(1 for b, a in zip(y0, ya) if b == 0 and a == 1)
    n_harm = sum(1 for b, a in zip(y0, ya) if b == 1 and a == 0)
    k = min(n_help, n_harm)
    m = n_help + n_harm
    if m == 0:
        p_val = 1.0
    else:
        p_val = min(1.0, 2.0 * sum(math.comb(m, i) * (0.5**m) for i in range(k + 1)))
    return {
        "p_help": n_help / n,
        "p_harm": n_harm / n,
        "delta_p": (n_help - n_harm) / n,
        "mcnemar_exact_p": p_val,
    }


def ref_decision_regret(
    scores_approx: Sequence[Sequence[float]],
    scores_ref: Sequence[Sequence[float]],
    utilities: Sequence[Sequence[float]],
) -> dict[str, float]:
    """Reference calculation of argmax disagreement and external decision regret D_regret = U(a*) - U(a_hat)."""
    assert len(scores_approx) == len(scores_ref) == len(utilities) and len(scores_ref) > 0
    flips = 0
    regrets = []
    for sa, sr, u in zip(scores_approx, scores_ref, utilities):
        a_star = max(range(len(sr)), key=lambda i: sr[i])
        a_hat = max(range(len(sa)), key=lambda i: sa[i])
        if a_star != a_hat:
            flips += 1
        regrets.append(max(0.0, u[a_star] - u[a_hat]))
    n = len(scores_ref)
    return {
        "argmax_disagreement_rate": flips / n,
        "mean_decision_regret": sum(regrets) / n,
        "max_decision_regret": max(regrets),
    }


def ref_nonadditive_interaction(
    p_empty: float, p_i: float, p_k: float, p_ik: float
) -> dict[str, float]:
    """Reference calculation of conditional transfer and 2x2 nonadditive interaction I_{ik->j}."""
    t_no_k = p_i - p_empty
    t_with_k = p_ik - p_k
    synergy = p_ik - p_i - p_k + p_empty
    return {
        "T_i_given_empty": t_no_k,
        "T_i_given_k": t_with_k,
        "I_synergy": synergy,
    }
