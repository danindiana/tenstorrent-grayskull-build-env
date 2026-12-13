"""CLAR-Causal Round 5 — Exact Statistical, Resource, and Digest Utilities.

Rules enforced by construction (remediating all prior-round defects):
1. Exact Clopper-Pearson binomial CDF bisection for all (k, n, alpha).
2. Explicit higher_is_better flag in summarize_dist so 'worst' is never inverted.
3. Native .nbytes memory accounting (NEVER casting float64 -> float32).
4. Complete lifecycle resource accounting including external ledger bytes & failed attempts.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Mapping

import numpy as np


def _binom_cdf(k: int, n: int, p: float) -> float:
    """Exact P(Binomial(n, p) <= k) in log-space for numerical stability."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    log_n_fact = math.lgamma(n + 1)
    total = 0.0
    for j in range(0, k + 1):
        log_term = (
            log_n_fact
            - math.lgamma(j + 1)
            - math.lgamma(n - j + 1)
            + j * log_p
            + (n - j) * log_q
        )
        total += math.exp(log_term)
    return min(1.0, max(0.0, total))


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper bound on failure rate p.

    Solves P(Binomial(n, u) <= k) = alpha via 80 iterations of bisection.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if k == n:
        return 1.0
    if k == 0:
        return float(1.0 - (alpha ** (1.0 / n)))
    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return float(hi)


def clopper_pearson_two_sided(
    k: int, n: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson confidence interval."""
    upper = clopper_pearson_upper(k, n, alpha=alpha / 2.0)
    lower = 1.0 - clopper_pearson_upper(n - k, n, alpha=alpha / 2.0)
    return (float(max(0.0, lower)), float(min(1.0, upper)))


def summarize_dist(
    values: Iterable[float], *, higher_is_better: bool = False
) -> dict[str, float]:
    """Complete distribution summary with explicit sign convention for worst/tail."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("summarize_dist received empty sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("summarize_dist received non-finite values")
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    median = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    p90, p95 = np.percentile(arr, [90.0, 95.0])
    p05, p10 = np.percentile(arr, [5.0, 10.0])
    worst = float(np.min(arr)) if higher_is_better else float(np.max(arr))
    best = float(np.max(arr)) if higher_is_better else float(np.min(arr))
    return {
        "n": int(arr.size),
        "higher_is_better": bool(higher_is_better),
        "mean": mean,
        "std": std,
        "median": median,
        "iqr": float(q75 - q25),
        "p05": float(p05),
        "p10": float(p10),
        "p90": float(p90),
        "p95": float(p95),
        "worst": worst,
        "best": best,
    }


def paired_diff_ci(
    a: Iterable[float],
    b: Iterable[float],
    *,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 202605,
) -> dict[str, float]:
    """Paired difference summary (a - b) with deterministic percentile bootstrap CI."""
    xa = np.asarray(list(a), dtype=np.float64)
    xb = np.asarray(list(b), dtype=np.float64)
    if xa.shape != xb.shape or xa.size == 0:
        raise ValueError(f"paired_diff_ci shape mismatch: {xa.shape} vs {xb.shape}")
    diff = xa - xb
    mean = float(np.mean(diff))
    std = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    se = std / math.sqrt(diff.size) if diff.size > 1 else 0.0
    rng = np.random.default_rng(seed)
    if diff.size == 1:
        lo, hi = mean, mean
    else:
        idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
        boot_means = np.mean(diff[idx], axis=1)
        lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
        hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "n": int(diff.size),
        "mean_diff": mean,
        "std_diff": std,
        "se_diff": float(se),
        "ci95_low": lo,
        "ci95_high": hi,
        "strictly_positive": bool(lo > 0.0),
        "strictly_negative": bool(hi < 0.0),
    }


def array_native_bytes(obj: Any) -> int:
    """Compute exact memory footprint in bytes using native .nbytes without casting."""
    if obj is None:
        return 0
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, str):
        return len(obj.encode("utf-8"))
    if isinstance(obj, (int, float, bool, np.generic)):
        if isinstance(obj, np.generic):
            return int(obj.nbytes)
        return 8
    if isinstance(obj, Mapping):
        return sum(array_native_bytes(k) + array_native_bytes(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple, set)):
        return sum(array_native_bytes(x) for x in obj)
    if hasattr(obj, "__dict__"):
        return array_native_bytes(vars(obj))
    raise TypeError(f"Unsupported object type for native byte accounting: {type(obj)}")


def complete_resource_bytes(
    *,
    task_params: Any = None,
    meta_params: Any = None,
    optimizer_state: Any = None,
    external_ledger: Any = None,
    hypotheses_and_procs: Any = None,
) -> dict[str, int]:
    """Strict resource conservation: total_bytes == sum of all components."""
    b_task = array_native_bytes(task_params)
    b_meta = array_native_bytes(meta_params)
    b_opt = array_native_bytes(optimizer_state)
    b_ledger = array_native_bytes(external_ledger)
    b_hyp = array_native_bytes(hypotheses_and_procs)
    total = b_task + b_meta + b_opt + b_ledger + b_hyp
    return {
        "task_param_bytes": b_task,
        "meta_param_bytes": b_meta,
        "optimizer_bytes": b_opt,
        "external_ledger_bytes": b_ledger,
        "hypotheses_and_procs_bytes": b_hyp,
        "persistent_param_bytes": b_task + b_meta + b_opt + b_hyp,
        "total_bytes": total,
    }


def stable_digest(obj: Any) -> str:
    """Deterministic SHA-256 digest of numpy arrays / nested Python structures."""
    h = hashlib.sha256()

    def _update(x: Any) -> None:
        if x is None:
            h.update(b"N;")
        elif isinstance(x, bool):
            h.update(b"B1;" if x else b"B0;")
        elif isinstance(x, (int, np.integer)):
            h.update(f"I:{int(x)};".encode("utf-8"))
        elif isinstance(x, (float, np.floating)):
            arr = np.asarray(float(x), dtype=np.float64)
            h.update(b"F:" + arr.tobytes() + b";")
        elif isinstance(x, str):
            b = x.encode("utf-8")
            h.update(f"S:{len(b)}:".encode("utf-8") + b + b";")
        elif isinstance(x, (bytes, bytearray)):
            h.update(f"Y:{len(x)}:".encode("utf-8") + bytes(x) + b";")
        elif isinstance(x, np.ndarray):
            arr = np.ascontiguousarray(x)
            h.update(f"A:{arr.dtype}:{arr.shape}:".encode("utf-8"))
            h.update(arr.tobytes())
            h.update(b";")
        elif isinstance(x, Mapping):
            h.update(b"D{")
            for k in sorted(x.keys(), key=str):
                _update(str(k))
                _update(x[k])
            h.update(b"};")
        elif isinstance(x, (list, tuple)):
            h.update(b"L[")
            for item in x:
                _update(item)
            h.update(b"];")
        elif hasattr(x, "__dict__"):
            _update(vars(x))
        else:
            _update(json.dumps(x, sort_keys=True, default=str))

    _update(obj)
    return h.hexdigest()
