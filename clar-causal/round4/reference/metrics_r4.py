"""CLAR-Causal Round 4 — Statistical & Complete Resource Accounting Reference (`reference/metrics_r4.py`).

Provides:
  1. Complete distribution reporting: individual values, mean, unbiased SD (`ddof=1`), median,
     P10/P90 quantiles, worst observed, failure frequency, and exact Clopper-Pearson 95% upper
     failure bound (`1 - 0.05^(1/n)`) when 0 failures are observed!
  2. Paired difference bootstrap 95% confidence interval (`paired_diff_ci`) for rigorous
     comparisons (`Level-III vs Level-I`, `Transfer vs Shuffled`, `CLAR vs Classical`).
  3. Complete resource accounting (`complete_resource_bytes`) tracking:
       - `persistent_state_bytes` (model weights + state)
       - `event_ledger_bytes` (append-only historical storage)
       - `optimizer_state_bytes` (Adam m/v moments, covariance matrices, etc. — NEVER omitted!)
       - `total_memory_bytes`
"""

from __future__ import annotations
import numpy as np


def clopper_pearson_upper(k_fail: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper bound on failure probability p for ALL k_fail, n, alpha."""
    if n <= 0:
        return 1.0
    if k_fail >= n:
        return 1.0
    if k_fail == 0:
        return float(1.0 - (alpha ** (1.0 / n)))
    # Exact bisection solving P(Binomial(n, p) <= k_fail) = alpha using math.comb
    import math
    lo, hi = float(k_fail) / float(n), 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.0
        for i in range(k_fail + 1):
            cdf += math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return float(hi)


def summarize_dist(
    vals: list[float] | np.ndarray,
    fail_threshold: float | None = None,
    higher_is_better: bool = False,
) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    out = {
        "n": n,
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1 if n > 1 else 0)),
        "median": float(np.median(a)),
        "p10": float(np.percentile(a, 10)),
        "p90": float(np.percentile(a, 90)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "worst": float(np.min(a) if higher_is_better else np.max(a)),
        "values": [float(v) for v in a],
    }
    if fail_threshold is not None:
        fails = int(np.sum(a < fail_threshold) if higher_is_better else np.sum(a > fail_threshold))
        out["n_failures"] = fails
        out["failure_rate"] = float(fails / max(n, 1))
        out["failure_rate_ci95_upper"] = clopper_pearson_upper(fails, n)
    return out


def paired_diff_ci(
    a_vals: list[float] | np.ndarray,
    b_vals: list[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 41099,
) -> dict:
    """Compute paired difference `a - b` mean, SD, and deterministic bootstrap 95% CI."""
    d = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = np.mean(d[idx], axis=1)
    return {
        "n": n,
        "mean_diff": float(np.mean(d)),
        "std_diff": float(np.std(d, ddof=1 if n > 1 else 0)),
        "ci95_low": float(np.percentile(b_means, 2.5)),
        "ci95_high": float(np.percentile(b_means, 97.5)),
        "ci_excludes_zero": bool(np.percentile(b_means, 2.5) > 0.0 or np.percentile(b_means, 97.5) < 0.0),
    }


def complete_resource_bytes(
    state_arrays: list[np.ndarray],
    ledger_arrays: list[np.ndarray],
    optimizer_arrays: list[np.ndarray],
) -> dict:
    """Programmatic native `.nbytes` accounting across persistent state, event ledger, AND optimizer state (`MUT-R4-13`)."""
    s_b = int(sum(np.asarray(a).nbytes for a in state_arrays))
    l_b = int(sum(np.asarray(a).nbytes for a in ledger_arrays))
    o_b = int(sum(np.asarray(a).nbytes for a in optimizer_arrays))
    return {
        "persistent_state_bytes": s_b,
        "event_ledger_bytes": l_b,
        "optimizer_state_bytes": o_b,
        "total_memory_bytes": s_b + l_b + o_b,
    }
