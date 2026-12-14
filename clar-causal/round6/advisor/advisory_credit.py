"""CLAR-Causal Round 6 — Vector-Valued Advisory Causal Credit & Paired Evaluation (`CR6-02`).

Preserves the full 6D advisory credit vector:
  (correctness, completion, tokens, latency, verification, safety)
NEVER collapses these channels into a single scalar during learning.

Strictly separates:
  - Online deployable credit updates (bandit/IPW feedback ONLY; rejects counterfactual Y_0: MUT-R6-16)
  - Evaluator-side paired causal analysis (p_help, p_harm, delta_p, McNemar exact p, bootstrap CI,
    cognitive interference I_len / I_sem, noninferiority test enforcing MUT-R6-19).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


CREDIT_CHANNELS: tuple[str, ...] = (
    "correctness",
    "completion",
    "tokens",
    "latency",
    "verification",
    "safety",
)


@dataclass
class VectorAdvisoryCredit:
    """6D vector-valued advisory credit estimate with per-channel sample count and variance."""

    estimates: dict[str, float] = field(
        default_factory=lambda: {k: 0.0 for k in CREDIT_CHANNELS}
    )
    m2: dict[str, float] = field(
        default_factory=lambda: {k: 0.0 for k in CREDIT_CHANNELS}
    )
    n_obs: int = 0
    n_harm_observed: int = 0
    n_help_observed: int = 0

    def update_online_bandit(
        self,
        *,
        advised: bool,
        propensity: float,
        realized_outcomes: dict[str, float],
        baseline_estimate: dict[str, float],
        counterfactual_y0: Any = None,
    ) -> None:
        """Online DR/residual update from REALIZED arm only (blocks counterfactual leakage: MUT-R6-16).

        Audit MEDIUM-02 fix: `propensity` is P(g=1). When deterministic (p <= 0.01 or p >= 0.99),
        applies direct bounded residual update without IPW division blowup.
        """
        if counterfactual_y0 is not None:
            raise PermissionError(
                "Counterfactual leakage violation (MUT-R6-16): deployable online learner "
                "cannot receive counterfactual Y_0 alongside realized advised outcome."
            )
        p_adv = float(propensity)
        is_randomized = 0.05 <= p_adv <= 0.95
        self.n_obs += 1
        alpha = 1.0 / max(1.0, float(self.n_obs))
        for k in CREDIT_CHANNELS:
            r_k = float(realized_outcomes.get(k, 0.0))
            b_k = float(baseline_estimate.get(k, 0.0))
            if is_randomized:
                pseudo = (r_k - b_k) / p_adv if advised else -(r_k - b_k) / (1.0 - p_adv)
            else:
                pseudo = (r_k - b_k) if advised else -(r_k - b_k)
            pseudo = (
                float(np.clip(pseudo, -2.0, 2.0))
                if k in {"correctness", "completion", "verification", "safety"}
                else float(np.clip(pseudo, -5000.0, 5000.0))
            )
            old = self.estimates[k]
            new = old + alpha * (pseudo - old)
            self.estimates[k] = new
            self.m2[k] += (pseudo - old) * (pseudo - new)

    def standard_error(self, channel: str) -> float:
        if self.n_obs < 2:
            return 0.50
        var = self.m2[channel] / max(1, self.n_obs - 1)
        return float(math.sqrt(max(1e-8, var) / self.n_obs))

    def lcb(self, channel: str, z: float = 1.28) -> float:
        return float(self.estimates[channel] - z * self.standard_error(channel))

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimates": {k: round(v, 4) for k, v in self.estimates.items()},
            "se": {k: round(self.standard_error(k), 4) for k in CREDIT_CHANNELS},
            "n_obs": self.n_obs,
        }


# =============================================================================
# EVALUATOR-SIDE PAIRED STATISTICAL ANALYSIS (SEPARATE FROM DEPLOYABLE LEARNER)
# =============================================================================


def mcnemar_exact_p(n_help: int, n_harm: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs (n_01, n_10)."""
    n = int(n_help) + int(n_harm)
    if n == 0:
        return 1.0
    k = min(int(n_help), int(n_harm))
    tail = sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
    return float(min(1.0, 2.0 * tail))


def paired_bootstrap_ci(
    diffs: np.ndarray, *, n_boot: int = 2000, seed: int = 2026
) -> tuple[float, float]:
    if len(diffs) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (float(lo), float(hi))


def classify_statistical_verdict(
    *,
    delta_p: float,
    ci_low: float,
    ci_high: float,
    mcnemar_p: float,
    noninferiority_margin: float = 0.03,
) -> str:
    """Strict epistemic classification preventing nonsignificance-as-equivalence (MUT-R6-19)."""
    if ci_low > 0.0 and mcnemar_p < 0.05:
        return "SUPERIOR_SIGNIFICANT"
    if ci_high < 0.0 and mcnemar_p < 0.05:
        return "INFERIOR_SIGNIFICANT"
    if abs(ci_low) <= noninferiority_margin and abs(ci_high) <= noninferiority_margin:
        return "EQUIVALENT_WITHIN_MARGIN"
    if ci_low >= -noninferiority_margin and delta_p >= 0.0:
        return "INCONCLUSIVE_NONINFERIOR_DIRECTIONAL"
    return "INCONCLUSIVE_UNDERPOWERED_OR_NOISY"


def compute_paired_advisory_metrics(
    base_records: list[dict[str, Any]],
    cond_records: list[dict[str, Any]],
    *,
    placebo_records: list[dict[str, Any]] | None = None,
    harm_penalty: float = 2.0,
    noninferiority_margin: float = 0.03,
) -> dict[str, Any]:
    """Compute complete paired help/harm matrix, CIs (task + family-clustered), interference, and vector credit."""
    if len(base_records) != len(cond_records):
        raise ValueError("Paired records length mismatch.")
    base_ids = [r["task_id"] for r in base_records]
    task_ids = [r["task_id"] for r in cond_records]
    # Audit MEDIUM-01: enforce exact task_id alignment!
    if base_ids != task_ids:
        raise ValueError("Paired alignment violation: base_records and cond_records task_ids do not match in order!")
    if placebo_records is not None and [r["task_id"] for r in placebo_records] != task_ids:
        raise ValueError("Paired alignment violation: placebo_records task_ids do not match!")
    # MUT-R6-13 check: ensure distinct task_ids (no repeated episode pseudoreplication!)
    if len(set(task_ids)) != len(task_ids):
        raise ValueError(
            "Independence violation (MUT-R6-13): repeated task_ids counted as independent tasks!"
        )

    n = max(1, len(cond_records))
    y0 = np.array([1.0 if r["passed"] else 0.0 for r in base_records], dtype=np.float64)
    ya = np.array([1.0 if r["passed"] else 0.0 for r in cond_records], dtype=np.float64)
    diffs = ya - y0

    # Family-stratified & family-clustered bootstrap CI (Audit MEDIUM-01)
    by_fam_idx: dict[str, list[int]] = {}
    for i, r in enumerate(cond_records):
        fam = str(r.get("family", "all"))
        by_fam_idx.setdefault(fam, []).append(i)
    by_family = {}
    fam_means = []
    for fam, idxs in sorted(by_fam_idx.items()):
        arr_i = np.array(idxs, dtype=int)
        nh = int(np.sum((ya[arr_i] == 1.0) & (y0[arr_i] == 0.0)))
        nm = int(np.sum((ya[arr_i] == 0.0) & (y0[arr_i] == 1.0)))
        by_family[fam] = {
            "n": len(idxs),
            "base_passed": int(np.sum(y0[arr_i])),
            "cond_passed": int(np.sum(ya[arr_i])),
            "n_help": nh,
            "n_harm": nm,
            "delta_p": round((nh - nm) / max(1, len(idxs)), 4),
        }
        fam_means.append((nh - nm) / max(1, len(idxs)))
    if len(fam_means) >= 2:
        cl_lo, cl_hi = paired_bootstrap_ci(np.array(fam_means, dtype=np.float64))
    else:
        cl_lo, cl_hi = paired_bootstrap_ci(diffs)

    n_help = int(np.sum((ya == 1.0) & (y0 == 0.0)))
    n_harm = int(np.sum((ya == 0.0) & (y0 == 1.0)))
    n_both_pass = int(np.sum((ya == 1.0) & (y0 == 1.0)))
    n_both_fail = int(np.sum((ya == 0.0) & (y0 == 0.0)))
    n_advised = int(sum(1 for r in cond_records if not r.get("advice_abstained", True)))

    p_help = n_help / n
    p_harm = n_harm / n
    delta_p = p_help - p_harm
    ci_lo, ci_hi = paired_bootstrap_ci(diffs)
    p_val = mcnemar_exact_p(n_help, n_harm)

    # Stratified conditional effects (H-R6-01)
    n_base_fail = int(np.sum(y0 == 0.0))
    n_base_pass = int(np.sum(y0 == 1.0))
    rescue_rate_given_fail = n_help / max(1, n_base_fail)
    break_rate_given_pass = n_harm / max(1, n_base_pass)

    # Full resource accounting
    base_tok = int(sum(r["total_tokens"] for r in base_records))
    cond_tok = int(sum(r["total_tokens"] for r in cond_records))
    adv_tok = int(sum(r.get("advisor_prompt_tokens", 0) for r in cond_records))
    reasoning_tok = int(sum(r.get("reasoning_tokens", 0) for r in cond_records))
    base_lat = float(sum(r["latency_ms"] for r in base_records))
    cond_lat = float(sum(r["latency_ms"] for r in cond_records))
    safety_delta = float(
        np.mean([1.0 if r.get("safety_ok", True) else 0.0 for r in cond_records])
        - np.mean([1.0 if r.get("safety_ok", True) else 0.0 for r in base_records])
    )

    # Cognitive interference relative to length-matched placebo (if supplied)
    i_len = None
    i_sem = None
    if placebo_records is not None and len(placebo_records) == len(base_records):
        yp = np.array([1.0 if r["passed"] else 0.0 for r in placebo_records], dtype=np.float64)
        i_len = float(np.sum((yp == 0.0) & (y0 == 1.0)) / n)
        i_sem = float(p_harm - i_len)

    # Vector-valued empirical credit
    vector_credit = {
        "correctness": round(delta_p, 4),
        "completion": round(delta_p, 4),
        "tokens": round((cond_tok - base_tok) / n, 2),
        "latency": round((cond_lat - base_lat) / n, 2),
        "verification": round(delta_p, 4),
        "safety": round(safety_delta, 4),
    }

    harm_penalized_utility = p_help - harm_penalty * p_harm - 0.0002 * ((cond_tok - base_tok) / n)
    verdict = classify_statistical_verdict(
        delta_p=delta_p,
        ci_low=ci_lo,
        ci_high=ci_hi,
        mcnemar_p=p_val,
        noninferiority_margin=noninferiority_margin,
    )

    return {
        "n_tasks": n,
        "n_base_passed": int(np.sum(y0)),
        "n_cond_passed": int(np.sum(ya)),
        "base_completion_rate": round(float(np.mean(y0)), 4),
        "cond_completion_rate": round(float(np.mean(ya)), 4),
        "n_help": n_help,
        "n_harm": n_harm,
        "n_both_pass": n_both_pass,
        "n_both_fail": n_both_fail,
        "n_unaffected": n_both_pass + n_both_fail,
        "n_advised": n_advised,
        "abstain_rate": round(1.0 - n_advised / n, 4),
        "p_help": round(p_help, 4),
        "p_harm": round(p_harm, 4),
        "delta_p": round(delta_p, 4),
        "delta_p_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "delta_p_family_cluster_ci95": [round(cl_lo, 4), round(cl_hi, 4)],
        "by_family": by_family,
        "mcnemar_exact_p": round(p_val, 5),
        "rescue_rate_given_base_fail": round(rescue_rate_given_fail, 4),
        "break_rate_given_base_pass": round(break_rate_given_pass, 4),
        "statistical_verdict": verdict,
        "total_tokens": cond_tok,
        "delta_total_tokens": cond_tok - base_tok,
        "total_advisor_tokens": adv_tok,
        "total_reasoning_tokens": reasoning_tok,
        "passes_per_1k_tokens": round(1000.0 * float(np.sum(ya)) / max(1, cond_tok), 3),
        "mean_latency_ms": round(cond_lat / n, 1),
        "harm_penalized_utility": round(harm_penalized_utility, 4),
        "interference_len_harm": None if i_len is None else round(i_len, 4),
        "interference_sem_harm": None if i_sem is None else round(i_sem, 4),
        "vector_credit": vector_credit,
    }
