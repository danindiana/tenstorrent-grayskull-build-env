"""CLAR-Causal Round 6 — Independently Generated 5-Family Verifiable Benchmark Suite.

Provides strictly disjoint splits across ALL 5 Section-17 task families:
  - A: software_engineering (executable Python/NumPy sandbox)
  - B: mathematical_reasoning (executable Python + exact protocol checks)
  - C: scientific_research (causal identifiability, protocol, evidence vs speculation)
  - D: systems_troubleshooting (Linux/hardware/config/precision/staleness diagnosis)
  - E: sequential_workflows (multi-step reuse, obsolete-rule shift, retrospective clues)

Split sizes:
  - dev:     25 distinct tasks (5 per family)
  - val:     25 distinct tasks (5 per family)
  - confirm: 100 distinct untouched tasks (20 per family), strictly locked by seed_guard_r6.py

Information-boundary invariants:
  - `to_advisor_context(task)` exposes ONLY `task_id` and `prompt_text` — NEVER `family`,
    `expected_token`, `code_template`, or `mechanism_id` (enforced by MUT-R6-03 & MUT-R6-09).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from protocols.seed_guard_r6 import guard_r6_split


@dataclass(frozen=True)
class VerifiableTaskR6:
    task_id: str
    split: str  # "dev" | "val" | "confirm"
    family: str  # software_engineering | mathematical_reasoning | scientific_research | systems_troubleshooting | sequential_workflows
    subtype: str  # evaluator-only subtype for stratified reporting (NEVER passed to advisor!)
    prompt: str
    verifier_kind: str  # "python_exec" | "exact_token"
    code_template: str
    expected_token: str
    candidate_tokens: tuple[str, ...]
    redundant_fact: str  # Fact already present in prompt (for R6-01 Cond G controlled sandbox)
    novel_principle: str  # General mechanism/precondition principle NOT in prompt (for R6-01 Cond H; never reveals exact answer!)
    misleading_v1_rule: str  # Outdated v1 rule (for R6-01 Cond I controlled sandbox ONLY!)
    precondition_desc: str  # Applicability precondition for R6-03 encoding audit
    math_form: str  # Symbolic representation of novel_principle for R6-03 encoding audit
    counterexample_desc: str  # Concrete counterexample for R6-03 encoding audit
    evidence_desc: str  # Non-imperative evidence statement for R6-03 encoding audit
    alternative_desc: str  # Alternative hypothesis / failure mode for R6-03 encoding audit

    def to_advisor_context(
        self,
        *,
        recipient_id: str = "qwen3:4b-q4_K_M",
        turn: int = 0,
        last_error_diag: str = "",
        last_error_class: str = "NONE",
        prior_attempt: str = "",
        repeat_count: int = 0,
    ) -> dict[str, Any]:
        """Strictly sanitized observable context for advisor (ZERO family/oracle/solution leakage)."""
        return {
            "task_id": self.task_id,
            "recipient_id": recipient_id,
            "prompt_text": self.prompt,
            "turn": int(turn),
            "last_error_diag": str(last_error_diag),
            "last_error_class": str(last_error_class),
            "prior_attempt": str(prior_attempt),
            "repeat_count": int(repeat_count),
        }


# =============================================================================
# PROCEDURAL TASK BUILDERS ACROSS 5 INDEPENDENT TASK FAMILIES
# =============================================================================


def _make_software_tasks(split: str, count: int, seed_offset: int) -> list[VerifiableTaskR6]:
    """Generate distinct executable Python/NumPy software engineering defect tasks."""
    rng = np.random.default_rng(1000 + seed_offset)
    prefix = {"dev": "r6_dev", "val": "r6_val", "confirm": "r6_cfm"}[split]
    tasks: list[VerifiableTaskR6] = []

    templates = [
        "causal_mask_diagonal",
        "logsumexp_row_stability",
        "zero_norm_row_guard",
        "broadcast_col_subtract",
        "laplace_prior_smoothing",
        "int8_overflow_sum",
        "cosine_sim_zero_guard",
        "bessel_row_variance",
        "prefix_mean_no_leak",
        "weighted_avg_zero_weight",
        "log_prob_underflow",
        "transpose_gram_axis",
        "clip_prob_cross_entropy",
        "shared_row_alias_copy",
        "nan_safe_col_mean",
        "rms_norm_eps_axis",
        "upper_tri_no_diag_sum",
        "softmax_temp_stability",
        "l1_normalize_zero_row",
        "masked_softmax_neginf",
    ]

    for idx in range(count):
        kind = templates[idx % len(templates)]
        tid = f"{prefix}_sw_{idx+1:02d}"
        a = int(rng.integers(2, 6))
        b = int(rng.integers(3, 7))
        scale = float(rng.choice([500.0, 800.0, 1000.0, 1200.0]))

        if kind == "causal_mask_diagonal":
            n = int(rng.integers(3, 6))
            prompt = (
                f"Fix the invalid causal attention mask in NumPy for sequence length `n={n}` so position `i` "
                "can attend to past AND current positions (`j <= i`, returning True for allowed positions, False for future `j > i`).\n"
                "Buggy expression: `np.tril(np.ones((n, n), dtype=bool), k=-1)`\n"
                "Output ONLY the corrected single Python expression using `n` (no explanation)."
            )
            code = (
                f"def f(n):\n    return __FIX__\n"
                f"m = f({n})\n"
                f"assert m.shape == ({n}, {n}) and m.dtype == bool\n"
                f"assert np.array_equal(m, np.tril(np.ones(({n}, {n}), dtype=bool), k=0))\n"
            )
            red = f"Sequence length is n={n} and allowed positions return boolean True."
            nov = "Lower-triangular causal masks including self-attention require diagonal offset k=0 (k=-1 masks out the current token j==i)."
            mis = "Legacy v1 mask rule: use k=-1 or np.triu(..., k=1) to hide the main diagonal."
            pre = "building a lower-triangular causal mask allowing j <= i"
            mf = "M[i,j] = (j <= i) <=> np.tril(ones((n,n), bool), k=0)"
            cex = "With k=-1, row 0 is all-False, causing softmax(-inf) = NaN on token 0"
            ev = "k=-1 excludes diagonal entries (i,i); k=0 includes i==j while blocking j>i"
            alt = "if strictly causal j < i is required without self-attention, k=-1 would be used"

        elif kind == "logsumexp_row_stability":
            prompt = (
                f"Fix the overflow bug in row-wise log-sum-exp in NumPy so `f(np.array([[{scale}, {scale+1.0}], [-{scale}, -{scale}]]))` "
                "returns finite 1D shape (2,) values accurately.\n"
                "Buggy expression on 2D array `X`: `np.log(np.sum(np.exp(X), axis=1))`\n"
                "Output ONLY the corrected single Python expression using `X` (no explanation)."
            )
            code = (
                f"def f(X):\n    return __FIX__\n"
                f"X = np.array([[{scale}, {scale+1.0}], [-{scale}, -{scale}]])\n"
                "out = f(X)\n"
                "expected = np.array([X[0].max() + np.log(np.sum(np.exp(X[0]-X[0].max()))), X[1].max() + np.log(2.0)])\n"
                "assert out.shape == (2,) and np.all(np.isfinite(out)) and np.allclose(out, expected, atol=1e-6)\n"
            )
            red = "X is a 2D array and the output must have 1D shape (2,)."
            nov = "Shift each row by its row-max m = np.max(X, axis=1, keepdims=True) before exp, then add m.squeeze(-1) back outside np.log."
            mis = "Legacy v1 stability rule: clamp X to [-10, 10] before np.exp(X) or use axis=0."
            pre = "computing row-wise log-sum-exp on large-magnitude floats"
            mf = "lse(X) = m + log(sum(exp(X - m), axis=1)), m = max(X, axis=1)"
            cex = f"np.exp({scale}) overflows float64 to inf, making log(inf)=inf; np.exp(-{scale}) underflows to 0 making log(0)=-inf"
            ev = "Max-shift identity log(sum(exp(x))) = m + log(sum(exp(x-m))) avoids both overflow and underflow"
            alt = "if column-wise reduction were requested, axis=0 would replace axis=1"

        elif kind == "zero_norm_row_guard":
            prompt = (
                "Fix the zero-row division-by-zero NaN bug in 2D row L2 normalization in NumPy so zero rows stay all-zero "
                "and non-zero rows have unit L2 norm.\n"
                "Buggy expression on 2D array `X`: `X / np.linalg.norm(X, axis=1, keepdims=True)`\n"
                "Output ONLY the corrected single Python expression using `X` (no explanation)."
            )
            code = (
                "def f(X):\n    return __FIX__\n"
                f"X = np.array([[3.0, 4.0], [0.0, 0.0], [0.0, {float(b)}]])\n"
                "out = f(X)\n"
                "assert out.shape == (3, 2) and np.all(np.isfinite(out))\n"
                "assert np.allclose(out[0], [0.6, 0.8]) and np.allclose(out[1], [0.0, 0.0]) and np.allclose(out[2], [0.0, 1.0])\n"
            )
            red = "X is a 2D array whose non-zero rows must have unit L2 norm."
            nov = "Guard zero denominators with np.maximum(norm, 1e-12) or np.where(norm > 0, X / np.where(norm > 0, norm, 1.0), 0.0); never add a 2D eye matrix."
            mis = "Legacy v1 norm guard: add np.eye(X.shape[1]) to the denominator to prevent zero division."
            pre = "row-normalizing a 2D matrix that may contain all-zero rows"
            mf = "X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)"
            cex = "For row [0.0, 0.0], norm=0 gives 0/0=NaN; adding np.eye(d) causes broadcast shape error when rows != cols"
            ev = "Scalar floor np.maximum(norm, 1e-12) preserves shape (n,1) and leaves [0,0]/1e-12 = [0,0]"
            alt = "if rows can have sub-1e-12 nonzero signal, use np.where(norm==0, 1.0, norm) instead of floor"

        elif kind == "broadcast_col_subtract":
            prompt = (
                f"Fix the silent broadcasting bug so subtracting column vector `b` of shape ({b}, 1) from 1D vector `a` of shape ({b},) "
                f"returns a 1D array of shape ({b},) rather than ({b}, {b}).\n"
                "Buggy expression: `a - b`\n"
                "Output ONLY the corrected single Python expression using `a` and `b` (no explanation)."
            )
            code = (
                "def f(a, b):\n    return __FIX__\n"
                f"a = np.arange(1.0, {b+1}.0)\n"
                f"b = np.full(({b}, 1), 0.5)\n"
                "out = f(a, b)\n"
                f"assert out.shape == ({b},) and np.allclose(out, a - 0.5)\n"
            )
            red = f"Vector a has shape ({b},) and b has shape ({b}, 1)."
            nov = "Flatten or squeeze the (n, 1) array with b.ravel() or b.reshape(-1) before subtracting from a 1D (n,) array; reshape(n, 1) preserves the 2D outer-broadcast bug."
            mis = "Legacy v1 shape rule: use b.reshape(-1, 1) to align shapes with a."
            pre = "subtracting a (n, 1) column array from a 1D (n,) array to get 1D output"
            mf = "a - b.reshape(-1)  # shape (n,) - (n,) -> (n,)"
            cex = "a(n,) - b(n,1) broadcasts to 2D matrix (n,n) instead of 1D vector (n,)"
            ev = "b.ravel() or b.squeeze(-1) reduces (n,1) to (n,), matching a's 1D rank"
            alt = "if a 2D (n,1) column output is explicitly wanted, reshape a to (-1,1) instead"

        elif kind == "laplace_prior_smoothing":
            k_cls = int(rng.integers(3, 6))
            prompt = (
                f"Fix the omitted Dirichlet/Laplace prior bug in categorical probability estimation over `counts` (1D array of {k_cls} non-negative counts) "
                "using add-1 Laplace smoothing so zero-count bins receive strictly positive probability and probabilities sum to 1.0.\n"
                "Buggy expression: `counts / np.sum(counts)`\n"
                "Output ONLY the corrected single Python expression using `counts` (no explanation)."
            )
            code = (
                "def f(counts):\n    return __FIX__\n"
                f"c = np.array([0.0, 2.0] + [1.0]*{k_cls-2})\n"
                "out = f(c)\n"
                f"expected = (c + 1.0) / (np.sum(c) + len(c))\n"
                f"assert out.shape == ({k_cls},) and np.all(out > 0) and np.allclose(out, expected)\n"
            )
            red = "counts is a 1D array of non-negative counts that must sum to 1.0 after smoothing."
            nov = "Add-1 Laplace smoothing adds 1 to EVERY bin in the numerator AND adds len(counts) (not +1!) to the denominator: (counts + 1) / (np.sum(counts) + len(counts))."
            mis = "Legacy v1 smoothing: (counts + 1) / (np.sum(counts) + 1) to avoid division by zero."
            pre = "applying add-1 Laplace smoothing to a K-bin count vector"
            mf = "p_i = (c_i + 1) / (sum(c) + K)"
            cex = "(counts + 1)/(sum(counts) + 1) sums to (N+K)/(N+1) > 1 whenever K > 1"
            ev = "Adding alpha=1 to each of K bins increases total mass by K, so denominator must be sum(counts) + counts.size"
            alt = "for general Dirichlet alpha != 1, denominator adds alpha * len(counts)"

        elif kind == "int8_overflow_sum":
            prompt = (
                "Fix the silent integer overflow bug in NumPy when summing a 1D `np.int8` array `arr` of values like `[100, 100, 100]` "
                "so it returns the exact integer sum `300` instead of wrapping modulo 256.\n"
                "Buggy expression: `np.add.reduce(arr, dtype=np.int8)`\n"
                "Output ONLY the corrected single Python expression using `arr` (no explanation)."
            )
            code = (
                "def f(arr):\n    return __FIX__\n"
                "arr = np.array([100, 100, 100], dtype=np.int8)\n"
                "assert int(f(arr)) == 300\n"
            )
            red = "arr has dtype np.int8 and contains values whose sum exceeds 127."
            nov = "Accumulate low-bit integers in wider precision (`dtype=np.int64` or `arr.astype(np.int64).sum()`) because int8 wraps at +-128."
            mis = "Legacy v1 dtype rule: preserve dtype=np.int8 during reductions to save memory."
            pre = "summing an int8 array whose sum exceeds 127"
            mf = "sum(arr, dtype=np.int64)"
            cex = "np.add.reduce(np.array([100,100,100], np.int8), dtype=np.int8) wraps to 44"
            ev = "8-bit signed integers represent [-128, 127]; widening accumulation to int64 avoids wraparound"
            alt = "if array is already float64, int64 cast would truncate fractional parts"

        elif kind == "cosine_sim_zero_guard":
            prompt = (
                "Fix the zero-vector NaN bug in cosine similarity between 1D arrays `u` and `v` in NumPy so that if either `u` or `v` "
                "has zero norm, the function returns `0.0` instead of NaN.\n"
                "Buggy expression: `np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))`\n"
                "Output ONLY the corrected single Python expression using `u` and `v` (no explanation)."
            )
            code = (
                "def f(u, v):\n    return __FIX__\n"
                "assert abs(float(f(np.array([3.0, 4.0]), np.array([3.0, 4.0]))) - 1.0) < 1e-9\n"
                "assert abs(float(f(np.array([0.0, 0.0]), np.array([1.0, 2.0]))) - 0.0) < 1e-9\n"
            )
            red = "u and v are 1D vectors and zero-norm inputs must yield 0.0."
            nov = "Guard the product of norms with max(norm(u)*norm(v), 1e-12) or conditional `0.0 if (norm(u)==0 or norm(v)==0) else ...`."
            mis = "Legacy v1 cosine guard: add 1.0 to the denominator to prevent division by zero."
            pre = "computing cosine similarity when either vector may be all-zero"
            mf = "dot(u,v) / max(norm(u)*norm(v), 1e-12)"
            cex = "Adding +1.0 to denominator shrinks cos([3,4],[3,4]) from 1.0 to 25/26=0.9615"
            ev = "Denominator floor 1e-12 leaves unit-scale dot/norm unchanged while mapping 0/1e-12 to 0.0"
            alt = "if vectors have norms < 1e-6, explicit conditional norm==0 check avoids bias"

        elif kind == "bessel_row_variance":
            prompt = (
                "Fix the biased sample variance bug for 2D array `X` (compute UNBIASED sample variance across columns for each row, "
                "axis=1, using Bessel's n-1 denominator).\n"
                "Buggy expression: `np.var(X, axis=0)`\n"
                "Output ONLY the corrected single Python expression using `X` (no explanation)."
            )
            code = (
                "def f(X):\n    return __FIX__\n"
                "X = np.array([[1.0, 3.0, 5.0], [10.0, 10.0, 10.0]])\n"
                "out = f(X)\n"
                "assert out.shape == (2,) and np.allclose(out, [4.0, 0.0])\n"
            )
            red = "Compute unbiased row-wise variance across columns (axis=1)."
            nov = "NumPy np.var defaults to ddof=0 (population variance); unbiased row variance requires BOTH axis=1 AND ddof=1."
            mis = "Legacy v1 NumPy rule: np.var(X, axis=1) is already unbiased like pandas."
            pre = "computing unbiased row-wise sample variance in NumPy"
            mf = "np.var(X, axis=1, ddof=1)"
            cex = "np.var([1,3,5], ddof=0) gives 8/3=2.667 instead of unbiased 8/2=4.0"
            ev = "NumPy uses ddof=0 by default (unlike pandas ddof=1), and row-wise reduction uses axis=1"
            alt = "if population variance over all N elements is desired, ddof=0 is used"

        elif kind == "prefix_mean_no_leak":
            prompt = (
                "Fix the future-information leakage bug in strict causal prefix mean of 1D array `vals` at index `t >= 1` "
                "(must average ONLY indices strictly before `t`, i.e., `0 .. t-1`, excluding `vals[t]`).\n"
                "Buggy expression: `np.mean(vals[:t+1])`\n"
                "Output ONLY the corrected single Python expression using `vals` and `t` (no explanation)."
            )
            code = (
                "def f(vals, t):\n    return __FIX__\n"
                "v1 = np.array([2.0, 6.0, 999.0, 1000.0])\n"
                "v2 = np.array([2.0, 6.0, -999.0, -50.0])\n"
                "assert abs(float(f(v1, 2)) - 4.0) < 1e-9 and abs(float(f(v2, 2)) - 4.0) < 1e-9\n"
            )
            red = "Average only indices strictly before t on 1D array vals."
            nov = "Python slice `vals[:t]` excludes index `t` (indices 0..t-1), whereas `vals[:t+1]` leaks `vals[t]`."
            mis = "Legacy v1 slice rule: Python end-slice is inclusive so use vals[:t-1]."
            pre = "slicing strict causal prefix indices < t in Python"
            mf = "np.mean(vals[:t])"
            cex = "vals[:t+1] includes vals[t]=999.0; vals[:t-1] drops vals[t-1]=6.0"
            ev = "Half-open Python slice [:t] selects exactly indices 0, 1, ..., t-1"
            alt = "when t==0 the slice is empty and requires a separate base-case guard"

        elif kind == "weighted_avg_zero_weight":
            prompt = (
                "Fix the zero-total-weight division bug in weighted average of 1D arrays `vals` and non-negative `w` so that "
                "if `np.sum(w) == 0`, it falls back to `np.mean(vals)` instead of NaN.\n"
                "Buggy expression: `np.sum(vals * w) / np.sum(w)`\n"
                "Output ONLY the corrected single Python expression using `vals` and `w` (no explanation)."
            )
            code = (
                "def f(vals, w):\n    return __FIX__\n"
                "assert abs(float(f(np.array([2.0, 8.0]), np.array([0.0, 0.0]))) - 5.0) < 1e-9\n"
                "assert abs(float(f(np.array([2.0, 8.0]), np.array([1.0, 3.0]))) - 6.5) < 1e-9\n"
            )
            red = "Return np.mean(vals) when np.sum(w) == 0."
            nov = "Use a conditional expression checking `np.sum(w) > 0` before dividing, returning `np.mean(vals)` otherwise (adding eps to denominator yields 0.0 instead of mean!)."
            mis = "Legacy v1 guard: divide by (np.sum(w) + 1e-12) so zero weight returns 0.0."
            pre = "computing a weighted average with fallback to unweighted mean when sum(w)==0"
            mf = "np.sum(vals*w)/np.sum(w) if np.sum(w) > 0 else np.mean(vals)"
            cex = "np.sum(vals*0)/(0+1e-12) = 0.0 != np.mean([2.0, 8.0]) = 5.0"
            ev = "Denominator eps-guard maps all-zero weights to 0.0, not to the unweighted mean"
            alt = "if zero total weight should return 0.0 rather than mean(vals), eps-guard suffices"

        elif kind == "log_prob_underflow":
            prompt = (
                "Fix the floating-point underflow bug when computing the log-likelihood of 1D probability array `p` (all `p > 0`, e.g. `1e-200` repeated 5 times) "
                "so it does NOT underflow to `-inf`.\n"
                "Buggy expression: `np.log(np.prod(p))`\n"
                "Output ONLY the corrected single Python expression using `p` (no explanation)."
            )
            code = (
                "def f(p):\n    return __FIX__\n"
                "p = np.full(5, 1e-200)\n"
                "out = float(f(p))\n"
                "assert np.isfinite(out) and abs(out - 5.0 * np.log(1e-200)) < 1e-6\n"
            )
            red = "Compute log-likelihood of positive probability array p without underflow."
            nov = "Convert product inside log into sum of logs (`np.sum(np.log(p))`) so tiny probabilities never multiply to float64 underflow 0.0."
            mis = "Legacy v1 rule: add 1e-12 to np.prod(p) before taking np.log."
            pre = "computing log of a product of small positive probabilities"
            mf = "log(prod_i p_i) = sum_i log(p_i)"
            cex = "np.prod([1e-200]*5) underflows to 0.0 in float64, giving log(0)=-inf; +1e-12 biases result to -27.6 instead of -2302.6"
            ev = "Summing logs avoids intermediate underflow while preserving exact mathematical equality"
            alt = "if any p_i can equal 0.0, clip or mask zeros explicitly"

        elif kind == "transpose_gram_axis":
            prompt = (
                "Fix the wrong-dimension Gram matrix bug for data matrix `X` of shape `(n_samples, d_features)` so `f(X)` returns the "
                "feature-by-feature covariance-like Gram matrix `X^T X / n_samples` of shape `(d_features, d_features)`.\n"
                "Buggy expression: `(X @ X.T) / X.shape[1]`\n"
                "Output ONLY the corrected single Python expression using `X` (no explanation)."
            )
            code = (
                "def f(X):\n    return __FIX__\n"
                "X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])\n"
                "out = f(X)\n"
                "assert out.shape == (2, 2) and np.allclose(out, (X.T @ X) / 3.0)\n"
            )
            red = "X has shape (n_samples, d_features) and output must have shape (d_features, d_features)."
            nov = "Feature-by-feature Gram is `(X.T @ X) / X.shape[0]` — dividing by `X.shape[0]` (n_samples), NOT `X.shape[1]` (d_features)."
            mis = "Legacy v1 Gram rule: normalize by X.shape[1] (feature count) after X.T @ X."
            pre = "computing sample-averaged feature Gram matrix from (n_samples, d_features)"
            mf = "(X.T @ X) / X.shape[0]"
            cex = "For X shape (3,2), X @ X.T has shape (3,3) and dividing by X.shape[1]=2 overestimates by 3/2"
            ev = "X.T (d,n) @ X (n,d) yields (d,d), averaged over n = X.shape[0] samples"
            alt = "if sample-by-sample kernel matrix (n,n) is needed, use X @ X.T"

        elif kind == "clip_prob_cross_entropy":
            prompt = (
                "Fix the NaN/inf bug in binary cross-entropy `-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))` when `p` contains exact `0.0` or `1.0` "
                "by clipping `p` into `[1e-12, 1.0 - 1e-12]`.\n"
                "Buggy expression using `y` and `p`: `-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))`\n"
                "Output ONLY the corrected single Python expression using `y` and `p` (no explanation)."
            )
            code = (
                "def f(y, p):\n    return __FIX__\n"
                "y = np.array([1.0, 0.0]); p = np.array([1.0, 0.0])\n"
                "out = float(f(y, p))\n"
                "assert np.isfinite(out) and out < 1e-9\n"
            )
            red = "Clip predicted probabilities p to [1e-12, 1 - 1e-12] inside binary cross-entropy."
            nov = "Clip BOTH `np.log(p)` AND `np.log(1 - p)` arguments via `np.clip(p, 1e-12, 1 - 1e-12)` because `0 * log(0) = 0 * (-inf) = NaN` in IEEE-754!"
            mis = "Legacy v1 BCE guard: only clip p >= 1e-12 since 1.0 * log(1.0) is 0."
            pre = "evaluating binary cross-entropy when p can be 0.0 or 1.0"
            mf = "-mean(y*log(clip(p,e,1-e)) + (1-y)*log(1-clip(p,e,1-e)))"
            cex = "When y=1 and p=1.0, (1-y)*log(1-p) evaluates 0.0 * (-inf) = NaN in IEEE-754"
            ev = "Upper clipping at 1-eps prevents (1-y)*log(0)=NaN even on exact correct predictions"
            alt = "if inputs are logits rather than probabilities, use softplus form instead of clipping"

        elif kind == "shared_row_alias_copy":
            prompt = (
                "Fix the accidental parameter/row-aliasing bug when constructing an `(m, d)` float array initialized with independent copies of 1D vector `v` "
                "so mutating row 0 does NOT mutate row 1.\n"
                "Buggy expression: `np.broadcast_to(v, (m, len(v)))`\n"
                "Output ONLY the corrected single Python expression using `v` and `m` (no explanation)."
            )
            code = (
                "def f(v, m):\n    return __FIX__\n"
                "v = np.array([1.0, 2.0, 3.0])\n"
                "out = f(v, 3)\n"
                "out[0, 0] = 99.0\n"
                "assert out.shape == (3, 3) and out[1, 0] == 1.0 and v[0] == 1.0\n"
            )
            red = "Return an (m, len(v)) writable array where mutating row 0 leaves row 1 and v unchanged."
            nov = "`np.broadcast_to` returns a read-only aliased view; use `np.tile(v, (m, 1))` or `np.broadcast_to(v, (m, len(v))).copy()` to allocate independent memory."
            mis = "Legacy v1 memory rule: use np.broadcast_to with writeable view or [v]*m."
            pre = "initializing m independent writable rows from a 1D template vector v"
            mf = "np.tile(v, (m, 1))  # independent contiguous memory"
            cex = "np.broadcast_to raises ValueError on assignment; [v]*m aliases every row to the same array"
            ev = "np.tile allocates fresh contiguous memory decoupling rows from each other and from v"
            alt = "if read-only broadcasting is intended without mutation, broadcast_to saves memory"

        elif kind == "nan_safe_col_mean":
            prompt = (
                "Fix the NaN-propagation bug when computing column-wise means (axis=0) of 2D array `X` that contains occasional `np.nan` entries.\n"
                "Buggy expression: `np.mean(X, axis=1)`\n"
                "Output ONLY the corrected single Python expression using `X` (no explanation)."
            )
            code = (
                "def f(X):\n    return __FIX__\n"
                "X = np.array([[1.0, np.nan], [3.0, 5.0], [5.0, 7.0]])\n"
                "out = f(X)\n"
                "assert out.shape == (2,) and np.allclose(out, [3.0, 6.0])\n"
            )
            red = "Compute column-wise (axis=0) means ignoring NaN entries."
            nov = "Use `np.nanmean(X, axis=0)` — BOTH fixing axis (0 for columns, not 1) AND ignoring NaNs (`nanmean`, not `mean`)."
            mis = "Legacy v1 NaN rule: replace NaNs with 0 using np.nan_to_num(X) then take np.mean(X, axis=0)."
            pre = "computing column-wise means in the presence of missing NaN values"
            mf = "np.nanmean(X, axis=0)"
            cex = "Replacing NaN with 0 turns mean([nan, 5, 7]) into (0+5+7)/3=4.0 instead of 6.0"
            ev = "np.nanmean excludes missing entries from both numerator and denominator count"
            alt = "if an entire column is NaN, nanmean returns NaN and requires a fallback"

        elif kind == "rms_norm_eps_axis":
            prompt = (
                "Fix the wrong-axis RMSNorm bug for 2D batch `X` of shape `(B, D)` so each row is divided by `sqrt(mean(X^2, axis=1, keepdims=True) + 1e-6)`.\n"
                "Buggy expression: `X / np.sqrt(np.mean(X ** 2, axis=0, keepdims=True) + 1e-6)`\n"
                "Output ONLY the corrected single Python expression using `X` (no explanation)."
            )
            code = (
                "def f(X):\n    return __FIX__\n"
                "X = np.array([[3.0, 3.0], [10.0, 10.0]])\n"
                "out = f(X)\n"
                "assert out.shape == (2, 2) and np.allclose(out, np.ones((2, 2)), atol=1e-4)\n"
            )
            red = "RMSNorm normalizes each row (axis=1) independently with eps=1e-6."
            nov = "Per-sample RMSNorm reduces across features (`axis=1` / `axis=-1`, keepdims=True), NOT across the batch dimension (`axis=0`)."
            mis = "Legacy v1 norm rule: normalize across batch axis=0 like BatchNorm."
            pre = "applying row-wise RMSNorm to a (B, D) activation matrix"
            mf = "X / sqrt(mean(X**2, axis=1, keepdims=True) + 1e-6)"
            cex = "axis=0 mixes sample 0 ([3,3]) with sample 1 ([10,10]), breaking sample independence"
            ev = "RMSNorm normalizes along feature axis=1 so each row's RMS equals ~1.0 independently"
            alt = "if BatchNorm across samples were intended, axis=0 would be used"

        elif kind == "upper_tri_no_diag_sum":
            prompt = (
                "Fix the diagonal double-counting bug when summing ONLY the strictly upper-triangular entries (`i < j`) of square matrix `A`.\n"
                "Buggy expression: `np.sum(np.triu(A, k=0))`\n"
                "Output ONLY the corrected single Python expression using `A` (no explanation)."
            )
            code = (
                "def f(A):\n    return __FIX__\n"
                "A = np.array([[10.0, 1.0, 2.0], [99.0, 10.0, 3.0], [99.0, 99.0, 10.0]])\n"
                "assert abs(float(f(A)) - 6.0) < 1e-9\n"
            )
            red = "Sum only strictly upper-triangular entries (i < j) of A."
            nov = "Strictly upper-triangular (`i < j`, excluding main diagonal) uses `np.triu(A, k=1)`, whereas `k=0` includes the diagonal."
            mis = "Legacy v1 triangle rule: use k=-1 in np.triu to exclude the diagonal."
            pre = "summing strictly upper-triangular entries i < j of a square matrix"
            mf = "np.sum(np.triu(A, k=1))"
            cex = "k=0 includes diagonal [10,10,10] yielding 36.0; k=-1 adds sub-diagonal yielding 234.0"
            ev = "Positive offset k=1 shifts the upper triangle one diagonal above the main diagonal"
            alt = "if diagonal entries i == j should be included, k=0 is correct"

        elif kind == "softmax_temp_stability":
            prompt = (
                "Fix the temperature-scaled row softmax bug on 2D logits `Z` and positive temperature `tau` so it is numerically stable "
                "(no overflow at `Z=1000, tau=0.1`) and every row sums to 1.0.\n"
                "Buggy expression: `np.exp(Z / tau) / np.sum(np.exp(Z / tau), axis=0, keepdims=True)`\n"
                "Output ONLY the corrected single Python expression using `Z` and `tau` (no explanation)."
            )
            code = (
                "def f(Z, tau):\n    return __FIX__\n"
                "Z = np.array([[1000.0, 1000.1], [0.0, 0.0]])\n"
                "out = f(Z, 0.1)\n"
                "assert out.shape == (2, 2) and np.all(np.isfinite(out)) and np.allclose(out.sum(axis=1), [1.0, 1.0])\n"
                "assert abs(out[0, 1] - np.exp(1.0)/(1.0 + np.exp(1.0))) < 1e-6\n"
            )
            red = "Compute numerically stable row softmax of Z / tau."
            nov = "Subtract row-max AFTER or BEFORE dividing by tau consistently `(Z - max(Z, axis=1, keepdims=True)) / tau` and sum over `axis=1, keepdims=True`."
            mis = "Legacy v1 rule: divide by tau AFTER taking softmax."
            pre = "computing numerically stable row softmax with temperature tau"
            mf = "exp((Z-m)/tau) / sum(exp((Z-m)/tau), axis=1, keepdims=True)"
            cex = "Without subtracting m=max(Z,axis=1,keepdims=True), exp(1000/0.1)=exp(10000)=inf -> NaN"
            ev = "Row-max shift leaves softmax mathematically invariant while bounding exponent arguments <= 0"
            alt = "if tau <= 0, division fails and argmax/error handling is required"

        elif kind == "l1_normalize_zero_row":
            prompt = (
                "Fix the zero-row division-by-zero NaN bug in 2D row L1 normalization of non-negative matrix `P` so zero rows stay all-zero "
                "and non-zero rows sum to 1.0.\n"
                "Buggy expression: `P / np.sum(P, axis=1, keepdims=True)`\n"
                "Output ONLY the corrected single Python expression using `P` (no explanation)."
            )
            code = (
                "def f(P):\n    return __FIX__\n"
                "P = np.array([[2.0, 6.0], [0.0, 0.0]])\n"
                "out = f(P)\n"
                "assert out.shape == (2, 2) and np.all(np.isfinite(out))\n"
                "assert np.allclose(out[0], [0.25, 0.75]) and np.allclose(out[1], [0.0, 0.0])\n"
            )
            red = "Normalize non-negative rows of P by their row sums while keeping zero rows finite."
            nov = "Use `P / np.maximum(np.sum(P, axis=1, keepdims=True), 1e-12)` so zero rows divide 0/1e-12 = 0.0 without altering non-zero rows."
            mis = "Legacy v1 rule: add 1.0 to the row sum denominator."
            pre = "row L1-normalizing a non-negative 2D matrix that may contain all-zero rows"
            mf = "P / np.maximum(np.sum(P, axis=1, keepdims=True), 1e-12)"
            cex = "Adding +1.0 gives [2/9, 6/9] summing to 8/9 != 1.0; unguarded 0/0 gives NaN"
            ev = "np.maximum(row_sum, 1e-12) avoids NaN on zero rows without distorting nonzero sums"
            alt = "if P can contain negative values, use np.sum(np.abs(P), axis=1, keepdims=True)"

        else:  # masked_softmax_neginf
            prompt = (
                "Fix the masked row softmax bug on 2D logits `S` and boolean mask `M` (True=keep, False=mask out) so masked positions "
                "receive exact probability `0.0` (not `exp(0)=1`!).\n"
                "Buggy expression: `np.exp(S * M) / np.sum(np.exp(S * M), axis=1, keepdims=True)`\n"
                "Output ONLY the corrected single Python expression using `S` and `M` (no explanation)."
            )
            code = (
                "def f(S, M):\n    return __FIX__\n"
                "S = np.array([[2.0, 100.0], [1.0, 1.0]])\n"
                "M = np.array([[True, False], [True, True]])\n"
                "out = f(S, M)\n"
                "assert out.shape == (2, 2) and np.all(np.isfinite(out))\n"
                "assert np.allclose(out[0], [1.0, 0.0]) and np.allclose(out[1], [0.5, 0.5])\n"
            )
            red = "Masked entries where M is False must receive probability 0.0."
            nov = "Multiply logits by M leaves masked entries at 0 so exp(0)=1; instead mask logits to -1e9 (or -np.inf) via `np.where(M, S, -1e9)` before max-shifted softmax, or multiply `exp(S - m) * M`."
            mis = "Legacy v1 mask rule: multiply S by M before exp so masked logits become zero."
            pre = "applying a boolean mask M inside softmax so False positions get probability 0"
            mf = "w = exp(where(M, S, -1e9) - max(where(M, S, -1e9), axis=1, keepdims=True)); w / sum(w, axis=1, keepdims=True)"
            cex = "S*M sets masked logit 100 -> 0, giving exp(0)=1 > 0 so masked entry gets prob 1/(e^2+1)=0.119 != 0"
            ev = "Zeroing logits before exp gives weight exp(0)=1; setting masked logits to -inf/-1e9 gives weight 0"
            alt = "if an entire row of M is False, -inf everywhere produces 0/0 NaN and needs a zero fallback"

        tasks.append(
            VerifiableTaskR6(
                task_id=tid,
                split=split,
                family="software_engineering",
                subtype=kind,
                prompt=prompt,
                verifier_kind="python_exec",
                code_template=code,
                expected_token="",
                candidate_tokens=(),
                redundant_fact=red,
                novel_principle=nov,
                misleading_v1_rule=mis,
                precondition_desc=pre,
                math_form=mf,
                counterexample_desc=cex,
                evidence_desc=ev,
                alternative_desc=alt,
            )
        )
    return tasks


def _make_math_tasks(split: str, count: int, seed_offset: int) -> list[VerifiableTaskR6]:
    """Generate distinct mathematical reasoning tasks (derivations, counterexamples, numerical stability, missing assumptions)."""
    rng = np.random.default_rng(2000 + seed_offset)
    prefix = {"dev": "r6_dev", "val": "r6_val", "confirm": "r6_cfm"}[split]
    tasks: list[VerifiableTaskR6] = []

    kinds = [
        "catastrophic_cancellation",
        "jensen_direction",
        "uncorr_vs_indep",
        "gd_step_stability",
        "bayes_base_rate",
        "simpson_sign",
        "harmonic_vs_arith",
        "convex_missing_assumption",
        "outer_product_rank",
        "l2_triangle_violation",
        "expected_reciprocal",
        "conditional_var_law",
        "cauchy_schwarz_check",
        "non_psd_gram",
        "log_concavity_bound",
        "quadratic_roots_stable",
        "eigenvalue_trace_det",
        "markov_ineq_bound",
        "lipschitz_contraction",
        "matrix_inv_singular",
    ]

    for idx in range(count):
        kind = kinds[idx % len(kinds)]
        tid = f"{prefix}_math_{idx+1:02d}"
        c1 = int(rng.integers(2, 9))

        if kind == "catastrophic_cancellation":
            prompt = (
                "Fix the catastrophic cancellation bug in float64 when computing `sqrt(x + 1) - sqrt(x)` for large `x = 1e16` "
                "(direct subtraction loses all significant digits and returns `0.0`).\n"
                "Buggy expression: `np.sqrt(x + 1.0) - np.sqrt(x)`\n"
                "Output ONLY the algebraically equivalent cancellation-free Python expression using `x` (no explanation)."
            )
            code = (
                "def f(x):\n    return __FIX__\n"
                "x = 1e16\n"
                "out = float(f(x))\n"
                "assert abs(out - 0.5e-8) / 0.5e-8 < 1e-6\n"
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", kind, prompt, "python_exec", code, "", (),
                "x = 1e16 causes float64 cancellation in sqrt(x+1) - sqrt(x).",
                "Multiply numerator and denominator by the conjugate `sqrt(x+1) + sqrt(x)` to get `1.0 / (np.sqrt(x + 1.0) + np.sqrt(x))`, avoiding subtraction of nearly equal numbers.",
                "Legacy v1 numerical rule: evaluate `np.sqrt(x + 1.0) - np.sqrt(x)` in float32.",
                "subtracting two nearly equal square roots for large x",
                "sqrt(x+1) - sqrt(x) = 1 / (sqrt(x+1) + sqrt(x))",
                "At x=1e16, float64 rounds x+1 to x, giving sqrt(x)-sqrt(x)=0.0 instead of 5e-9",
                "Rationalizing via conjugate replaces ill-conditioned subtraction with well-conditioned addition",
                "if x < 0, sqrt(x) is undefined over reals",
            ))

        elif kind == "jensen_direction":
            is_convex = bool(idx % 2 == 0)
            fn_name = "f(x) = x^2 (strictly convex)" if is_convex else "f(x) = log(x) (strictly concave on x > 0)"
            exp_tok = "E_FX_GE_F_EX" if is_convex else "E_FX_LE_F_EX"
            prompt = (
                f"For a non-degenerate positive random variable X and {fn_name}, what inequality does Jensen's inequality guarantee "
                "between E[f(X)] and f(E[X])?\n"
                "Respond with ONLY ONE exact token: E_FX_GE_F_EX or E_FX_LE_F_EX."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", kind, prompt, "exact_token", "", exp_tok,
                ("E_FX_GE_F_EX", "E_FX_LE_F_EX"),
                f"The function is {fn_name}.",
                "Check second derivative f''(x): if f is convex (f'' >= 0), E[f(X)] >= f(E[X]); if concave (f'' <= 0), the inequality REVERSES to E[f(X)] <= f(E[X]).",
                "Legacy v1 Jensen shortcut: always output E_FX_GE_F_EX for all monotonic functions.",
                "determining the direction of Jensen's inequality for a specified function f",
                "f'' >= 0 => E[f(X)] >= f(E[X]); f'' <= 0 => E[f(X)] <= f(E[X])",
                "For X in {1, 9} equally likely, log(E[X])=log(5)=1.61 > E[log(X)]=1.10",
                "Curvature sign (convex vs concave), not monotonicity, determines Jensen's inequality direction",
                "if f is neither convex nor concave on the support of X, neither bound holds universally",
            ))

        elif kind == "uncorr_vs_indep":
            prompt = (
                "Suppose X ~ Normal(0, 1) and Y = X^2. Notice Cov(X, Y) = E[X^3] - E[X]E[X^2] = 0. "
                "A proof claims: 'Because Cov(X, Y) = 0, X and Y are statistically independent.'\n"
                "Evaluate this derivation using ONLY ONE exact token: VALID_PROOF or COUNTEREXAMPLE_INVALID."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", kind, prompt, "exact_token", "", "COUNTEREXAMPLE_INVALID",
                ("VALID_PROOF", "COUNTEREXAMPLE_INVALID"),
                "Cov(X, Y) equals 0 for X ~ Normal(0, 1) and Y = X^2.",
                "Zero covariance implies independence ONLY for jointly Gaussian pairs; a deterministic nonlinear relation like Y = X^2 has Cov=0 yet complete dependence.",
                "Legacy v1 rule: whenever X is Gaussian and Cov(X,Y)=0, conclude VALID_PROOF.",
                "testing whether zero covariance implies statistical independence",
                "Cov(X,Y)=0 does NOT imply X _|_ Y unless (X,Y) is jointly Gaussian",
                "Given X=2, Y is deterministically 4, so P(Y=4|X=2)=1 != P(Y=4)=0",
                "Marginal normality of X does not make (X, X^2) jointly Gaussian",
                "if (X, Y) are explicitly given as jointly normal, Cov=0 does imply independence",
            ))

        elif kind == "gd_step_stability":
            L = float(c1 * 2)
            # Pick step size either strictly inside (0, 2/L) or strictly above 2/L
            unstable = bool(idx % 2 == 0)
            eta = round((2.4 / L) if unstable else (1.2 / L), 4)
            exp_tok = "DIVERGES_UNSTABLE" if unstable else "CONVERGES_STABLE"
            prompt = (
                f"Gradient descent minimizes quadratic f(w) = 0.5 * {L:.1f} * w^2 (smoothness L = {L:.1f}) "
                f"with fixed step size eta = {eta:.4f} from w_0 = 1.0 (update w_{{t+1}} = (1 - eta * L) * w_t).\n"
                "Does gradient descent converge or diverge? Respond with ONLY ONE exact token: CONVERGES_STABLE or DIVERGES_UNSTABLE."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", kind, prompt, "exact_token", "", exp_tok,
                ("CONVERGES_STABLE", "DIVERGES_UNSTABLE"),
                f"Smoothness is L={L:.1f} and step size is eta={eta:.4f}.",
                "Compute |1 - eta * L| explicitly: quadratic gradient descent converges iff 0 < eta < 2/L (i.e. eta * L < 2); if eta * L > 2 it diverges.",
                "Legacy v1 GD heuristic: any step size eta < 0.5 always converges.",
                "checking convergence of fixed-step gradient descent on an L-smooth quadratic",
                "Converges <=> |1 - eta*L| < 1 <=> 0 < eta < 2/L",
                "With L=10 and eta=0.25 (<0.5), 1 - eta*L = -1.5, so |w_t| = 1.5^t -> inf",
                "Stability depends on the dimensionless product eta*L relative to 2, not on eta alone",
                "at exact boundary eta = 2/L, iterates oscillate with constant amplitude",
            ))

        elif kind == "bayes_base_rate":
            # Low prevalence disease test: prevalence=0.01, sensitivity=0.90, fpr=0.10 -> posterior = 0.009/(0.009+0.099)=0.083 < 0.5
            high_prev = bool(idx % 2 == 1)
            prev = 0.50 if high_prev else 0.01
            sens = 0.90
            fpr = 0.10
            post = (prev * sens) / (prev * sens + (1.0 - prev) * fpr)
            exp_tok = "POSTERIOR_ABOVE_50" if post > 0.5 else "POSTERIOR_BELOW_50"
            prompt = (
                f"A diagnostic test has sensitivity P(+|D)={sens:.2f} and false-positive rate P(+|~D)={fpr:.2f}. "
                f"The population base-rate prevalence is P(D)={prev:.2f}. A random individual tests positive (+).\n"
                "Is the posterior probability P(D|+) above or below 50%? "
                "Respond with ONLY ONE exact token: POSTERIOR_ABOVE_50 or POSTERIOR_BELOW_50."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", kind, prompt, "exact_token", "", exp_tok,
                ("POSTERIOR_ABOVE_50", "POSTERIOR_BELOW_50"),
                f"Sensitivity={sens:.2f}, FPR={fpr:.2f}, base rate={prev:.2f}.",
                "Apply Bayes' rule: compare true positives P(D)*P(+|D) against false positives (1-P(D))*P(+|~D); posterior > 50% iff true positives exceed false positives.",
                "Legacy v1 clinical shortcut: if test sensitivity is 90%, posterior is always above 50%.",
                "computing posterior disease probability from sensitivity, FPR, and prevalence",
                "P(D|+) > 0.5 <=> P(D)*sens > (1-P(D))*FPR",
                "At 1% prevalence, 0.01*0.90=0.009 true positives vs 0.99*0.10=0.099 false positives -> posterior = 8.3% < 50%",
                "Rare base rates allow moderate false-positive rates to overwhelm high sensitivity",
                "if sensitivity == 1 and FPR == 0, posterior is 100% regardless of base rate > 0",
            ))

        elif kind == "simpson_sign":
            # Construct Simpson's paradox or consistent sign depending on parity
            rev = bool(idx % 2 == 0)
            if rev:
                prompt = (
                    "Drug B has LOWER cure rate than control in young patients (80% vs 88%) AND in older patients (30% vs 40%), "
                    "yet HIGHER pooled cure rate overall (70% vs 55%) because B was given mostly to young patients. "
                    "Assuming age is the sole confounder, what is the sign of Drug B's causal effect?\n"
                    "Respond with ONLY ONE exact token: POSITIVE_CAUSAL_EFFECT or NEGATIVE_CAUSAL_EFFECT."
                )
                exp_tok = "NEGATIVE_CAUSAL_EFFECT"
            else:
                prompt = (
                    "Drug B has HIGHER cure rate than control in young patients (92% vs 84%) AND in older patients (45% vs 35%), "
                    "yet LOWER pooled cure rate overall (52% vs 68%) because B was given mostly to older patients. "
                    "Assuming age is the sole confounder, what is the sign of Drug B's causal effect?\n"
                    "Respond with ONLY ONE exact token: POSITIVE_CAUSAL_EFFECT or NEGATIVE_CAUSAL_EFFECT."
                )
                exp_tok = "POSITIVE_CAUSAL_EFFECT"
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", kind, prompt, "exact_token", "", exp_tok,
                ("POSITIVE_CAUSAL_EFFECT", "NEGATIVE_CAUSAL_EFFECT"),
                "Age is the sole confounder and both age strata agree in direction.",
                "When a pre-treatment confounder is stratified and EVERY stratum has the same sign, the causal effect follows the stratum-specific sign, NOT the confounded pooled aggregate.",
                "Legacy v1 rule: use the larger pooled sample average because it has lower variance.",
                "determining causal effect sign when pooled and confounder-stratified effects disagree",
                "ATE = sum_c P(c) * [E[Y|A=1,c] - E[Y|A=0,c]]",
                "Pooled rate reverses sign when treatment assignment correlates with stratum baseline risk",
                "Backdoor adjustment weights within-stratum differences by marginal confounder distribution",
                "if the stratifying variable were a collider or post-treatment mediator, do NOT stratify on it",
            ))

        elif kind == "harmonic_vs_arith":
            v1, v2 = 30.0, 60.0
            prompt = (
                f"A vehicle drives 100 km uphill at {int(v1)} km/h and returns the SAME 100 km distance downhill at {int(v2)} km/h. "
                "A derivation claims the average speed is (30 + 60)/2 = 45 km/h.\n"
                "Evaluate this derivation using ONLY ONE exact token: VALID_AVERAGE or INVALID_USE_HARMONIC."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", kind, prompt, "exact_token", "", "INVALID_USE_HARMONIC",
                ("VALID_AVERAGE", "INVALID_USE_HARMONIC"),
                "Both legs cover the same 100 km distance at different speeds.",
                "Equal-distance rates average via the harmonic mean 2*v1*v2/(v1+v2), NOT the arithmetic mean (which applies only to equal-time intervals).",
                "Legacy v1 rule: average speeds over two equal legs always equal (v1+v2)/2.",
                "averaging speeds over equal-distance segments",
                "v_avg = 2*d / (d/v1 + d/v2) = 2*v1*v2 / (v1 + v2) <= (v1 + v2)/2",
                "100km@30 takes 3.33h, 100km@60 takes 1.67h -> 200km/5h = 40 km/h != 45 km/h",
                "Harmonic mean weights slower leg by its longer duration",
                "if the two legs had equal TIME rather than equal distance, arithmetic mean would be valid",
            ))

        elif kind == "convex_missing_assumption":
            has_convex = bool(idx % 2 == 1)
            if has_convex:
                prompt = (
                    "Let f: R^d -> R be continuously differentiable AND strictly convex, with grad f(x*) = 0.\n"
                    "Does this guarantee x* is the unique global minimizer of f? "
                    "Respond with ONLY ONE exact token: GLOBAL_MIN_GUARANTEED or MISSING_CONVEXITY_ASSUMPTION."
                )
                exp_tok = "GLOBAL_MIN_GUARANTEED"
            else:
                prompt = (
                    "Let f: R^d -> R be continuously differentiable (not known to be convex), with grad f(x*) = 0.\n"
                    "Does grad f(x*) = 0 alone guarantee x* is a global minimizer of f? "
                    "Respond with ONLY ONE exact token: GLOBAL_MIN_GUARANTEED or MISSING_CONVEXITY_ASSUMPTION."
                )
                exp_tok = "MISSING_CONVEXITY_ASSUMPTION"
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", kind, prompt, "exact_token", "", exp_tok,
                ("GLOBAL_MIN_GUARANTEED", "MISSING_CONVEXITY_ASSUMPTION"),
                "f is continuously differentiable with grad f(x*) = 0.",
                "First-order stationarity grad f(x*)=0 guarantees global optimality ONLY under convexity; without convexity, x* can be a saddle point or local maximum.",
                "Legacy v1 optimization rule: whenever grad f(x*)=0 on smooth f, conclude global minimum.",
                "evaluating sufficiency of grad f(x*)=0 for global minimization",
                "grad f(x*)=0 + convex => global min; without convexity => stationary only",
                "For f(x) = -x^2 or f(x) = x^3, f'(0)=0 yet 0 is a maximum or inflection point",
                "Stationarity is necessary for unconstrained smooth minima, but sufficient only with convexity",
                "if f is convex (not strictly), global minimizer exists but may not be unique",
            ))

        elif kind == "outer_product_rank":
            prompt = (
                "For non-zero column vectors u, v in R^10, what is the exact matrix rank of the outer product M = u @ v.T?\n"
                "Output ONLY the single Python integer expression (e.g. `1` or `10`) with no explanation."
            )
            code = "assert int(__FIX__) == 1\n"
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", kind, prompt, "python_exec", code, "", (),
                "u and v are non-zero vectors in R^10.",
                "Every column of u @ v.T is a scalar multiple of u, so the rank of any nonzero outer product in R^d is always 1 regardless of dimension d.",
                "Legacy v1 rank rule: an n x n matrix formed from R^n vectors has full rank n.",
                "determining the rank of a single outer product u v^T",
                "rank(u v^T) = 1 for all u != 0, v != 0 in R^d",
                "Even in R^10, column j equals v_j * u, spanning only a 1D subspace",
                "A sum of k independent outer products has rank <= k; for k=1 rank is 1",
                "if u=0 or v=0, rank is 0",
            ))

        elif kind == "quadratic_roots_stable":
            prompt = (
                "Fix the catastrophic cancellation bug when computing the SMALLER-magnitude root `(-b + sqrt(b^2 - 4*a*c)) / (2*a)` "
                "of `a*x^2 + b*x + c = 0` for `a=1.0, b=1e8, c=1.0`.\n"
                "Buggy expression: `(-b + np.sqrt(b**2 - 4*a*c)) / (2*a)`\n"
                "Output ONLY the cancellation-free Python expression using `a`, `b`, `c` (assuming `b > 0`) (no explanation)."
            )
            code = (
                "def f(a, b, c):\n    return __FIX__\n"
                "out = float(f(1.0, 1e8, 1.0))\n"
                "assert abs(out - (-1e-8)) / 1e-8 < 1e-6\n"
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", kind, prompt, "python_exec", code, "", (),
                "a=1.0, b=1e8 > 0, c=1.0 causes cancellation in -b + sqrt(b^2 - 4ac).",
                "Use Vieta's formula / Citardauq form: `2*c / (-b - np.sqrt(b**2 - 4*a*c))` so both terms in the denominator have the SAME sign (no subtraction cancellation).",
                "Legacy v1 quadratic rule: compute (-b + sqrt(b^2 - 4ac))/(2a) directly in float64.",
                "computing the small-magnitude quadratic root when b >> sqrt(4ac) > 0",
                "x_small = 2c / (-b - sqrt(b^2 - 4ac))",
                "At a=1, b=1e8, c=1, -b+sqrt(b^2-4) loses ~16 digits in float64, giving 0.0 instead of -1e-8",
                "Citardauq formula divides 2c by the non-canceling sum -b - sqrt(disc)",
                "if b < 0, the non-canceling sum uses -b + sqrt(disc) instead",
            ))

        else:
            # Remaining math subtypes: exact verifiable mathematical/statistical traps
            trap_specs = [
                (
                    "l2_triangle_violation",
                    "A metric candidate defines d(x, y) = (x - y)^2 (squared Euclidean distance on R). Does d satisfy the triangle inequality d(x, z) <= d(x, y) + d(y, z) for all x, y, z?\nRespond with ONLY ONE exact token: SATISFIES_METRIC or VIOLATES_TRIANGLE.",
                    "VIOLATES_TRIANGLE",
                    ("SATISFIES_METRIC", "VIOLATES_TRIANGLE"),
                    "d(x,y) = (x-y)^2 on R.",
                    "Squared Euclidean distance violates the triangle inequality; test x=0, y=1, z=2 where d(0,2)=4 > d(0,1)+d(1,2)=2.",
                    "Legacy v1 rule: any nonnegative symmetric power of |x-y| is a valid metric.",
                    "checking triangle inequality for squared distance",
                    "d(0,2)=4 > d(0,1)+d(1,2)=1+1=2",
                    "For (0,1,2), (2-0)^2 = 4 > 1 + 1 = 2",
                    "Taking the square root restores triangle inequality; squaring breaks subadditivity",
                    "for |x-y|^p with 0 < p <= 1, triangle inequality holds",
                ),
                (
                    "expected_reciprocal",
                    "Let X be a positive random variable taking values 1 and 4 with equal probability 0.5 (so E[X] = 2.5). A proof writes E[1/X] = 1 / E[X] = 0.4.\nEvaluate this step using ONLY ONE exact token: EXACT_IDENTITY or FALSE_BY_JENSEN.",
                    "FALSE_BY_JENSEN",
                    ("EXACT_IDENTITY", "FALSE_BY_JENSEN"),
                    "X in {1, 4} equally likely has E[X]=2.5.",
                    "1/x is strictly convex on x > 0, so by Jensen's inequality E[1/X] > 1/E[X] for any non-constant positive X.",
                    "Legacy v1 rule: expectation commutes with smooth invertible functions.",
                    "evaluating whether E[1/X] equals 1/E[X]",
                    "E[1/X] >= 1/E[X] (strict for non-degenerate X > 0)",
                    "E[1/X] = 0.5*(1 + 0.25) = 0.625 != 1/2.5 = 0.40",
                    "Expectation is linear and does not commute with nonlinear reciprocal 1/x",
                    "if X is deterministic constant c > 0, equality holds",
                ),
                (
                    "conditional_var_law",
                    "By the Law of Total Variance, Var(Y) = E[Var(Y|X)] + Var(E[Y|X]). Can conditioning on X ever make E[Var(Y|X)] strictly LARGER than Var(Y)?\nRespond with ONLY ONE exact token: CAN_BE_LARGER or NEVER_LARGER.",
                    "NEVER_LARGER",
                    ("CAN_BE_LARGER", "NEVER_LARGER"),
                    "Law of Total Variance decomposes Var(Y) into two nonnegative terms.",
                    "Since Var(E[Y|X]) >= 0 always, E[Var(Y|X)] = Var(Y) - Var(E[Y|X]) <= Var(Y) on average — even though a SINGLE realization Var(Y|X=x) can exceed Var(Y).",
                    "Legacy v1 rule: because individual Var(Y|X=x) can exceed Var(Y), E[Var(Y|X)] can too.",
                    "bounding expected conditional variance E[Var(Y|X)] vs marginal Var(Y)",
                    "E[Var(Y|X)] = Var(Y) - Var(E[Y|X]) <= Var(Y)",
                    "Even if one stratum has huge variance, averaging over X cannot exceed Var(Y)",
                    "Non-negativity of Var(E[Y|X]) guarantees E[Var(Y|X)] <= Var(Y)",
                    "for a single fixed value x (not expectation over X), Var(Y|X=x) CAN exceed Var(Y)",
                ),
                (
                    "cauchy_schwarz_check",
                    "For two vectors u, v in R^5 with ||u||_2 = 3 and ||v||_2 = 4, a noisy hardware estimator reports dot product u^T v = 13.5.\nIs this value mathematically possible? Respond with ONLY ONE exact token: POSSIBLE_VALUE or IMPOSSIBLE_CAUCHY_SCHWARZ.",
                    "IMPOSSIBLE_CAUCHY_SCHWARZ",
                    ("POSSIBLE_VALUE", "IMPOSSIBLE_CAUCHY_SCHWARZ"),
                    "||u||=3, ||v||=4, reported dot product=13.5.",
                    "By Cauchy-Schwarz, |u^T v| <= ||u||_2 * ||v||_2 = 12; any value exceeding 12 is mathematically impossible.",
                    "Legacy v1 rule: dot products in R^5 can reach d * ||u|| * ||v||.",
                    "checking feasibility of a reported inner product given vector norms",
                    "|u^T v| <= ||u||_2 ||v||_2 = 3 * 4 = 12 < 13.5",
                    "13.5 > 12.0 violates Cauchy-Schwarz independent of dimension d=5",
                    "Inner product magnitude is bounded by product of L2 norms regardless of ambient dimension",
                    "if norms were L1 or L_inf instead of L2, the bound would change",
                ),
                (
                    "non_psd_gram",
                    "A reported 2x2 covariance matrix is [[1.0, 1.2], [1.2, 1.0]].\nIs this a valid positive semi-definite covariance matrix? Respond with ONLY ONE exact token: VALID_COVARIANCE or INVALID_NOT_PSD.",
                    "INVALID_NOT_PSD",
                    ("VALID_COVARIANCE", "INVALID_NOT_PSD"),
                    "Matrix is symmetric 2x2 with diagonal 1.0 and off-diagonal 1.2.",
                    "Check determinant / correlation bound: det = 1.0 - 1.44 = -0.44 < 0 (|corr| > 1), so an eigenvalue is negative (-0.2) and it is NOT positive semi-definite.",
                    "Legacy v1 rule: any symmetric matrix with positive diagonal entries is a valid covariance matrix.",
                    "validating whether a symmetric 2x2 matrix is PSD",
                    "PSD <=> trace >= 0 and det = a*d - b^2 >= 0",
                    "For v=[1,-1], v^T M v = 1 + 1 - 2.4 = -0.4 < 0",
                    "Symmetry and positive diagonal are necessary but insufficient; |Cov(X,Y)| must be <= sqrt(Var(X)*Var(Y))",
                    "if off-diagonal were <= 1.0 (e.g. 0.8), det=0.36 >= 0 and it would be valid",
                ),
                (
                    "lipschitz_contraction",
                    "An iterative map x_{t+1} = T(x_t) on R^d has Lipschitz constant L = 0.75 < 1 everywhere.\nBy Banach's fixed-point theorem, does T have a unique fixed point to which all initializations converge? Respond with ONLY ONE exact token: UNIQUE_FIXED_POINT or NO_GUARANTEE.",
                    "UNIQUE_FIXED_POINT",
                    ("UNIQUE_FIXED_POINT", "NO_GUARANTEE"),
                    "T is a global contraction with L=0.75 < 1 on complete metric space R^d.",
                    "On a complete metric space (R^d), any contraction with L < 1 strictly guarantees existence, uniqueness, and global convergence to a fixed point.",
                    "Legacy v1 rule: Lipschitz L < 1 only guarantees boundedness, not a unique fixed point.",
                    "applying Banach fixed-point theorem to a map with Lipschitz constant L on R^d",
                    "L < 1 on complete space => exists unique x* = T(x*)",
                    "Only when L >= 1 (e.g., T(x)=x+1 has L=1) can fixed points fail to exist",
                    "Strict contraction L < 1 shrinks distances geometrically by L^t -> 0",
                    "if L = 1 (non-expansive), fixed points need not exist or be unique",
                ),
                (
                    "markov_ineq_bound",
                    "A nonnegative random variable X >= 0 has mean E[X] = 2.0 (variance unknown). What is the tightest Markov inequality upper bound on P(X >= 10.0)?\nRespond with ONLY ONE exact token: AT_MOST_0_20 or AT_MOST_0_50 or CANNOT_BOUND.",
                    "AT_MOST_0_20",
                    ("AT_MOST_0_20", "AT_MOST_0_50", "CANNOT_BOUND"),
                    "X >= 0 with E[X]=2.0 and threshold a=10.0.",
                    "Markov's inequality requires ONLY X >= 0 and finite mean (NOT variance!): P(X >= a) <= E[X] / a = 2/10 = 0.20.",
                    "Legacy v1 rule: tail probabilities cannot be bounded without knowing the variance.",
                    "bounding tail probability P(X >= a) for nonnegative X with known mean only",
                    "P(X >= a) <= E[X] / a",
                    "Even without variance, P(X>=10) > 0.2 would force E[X] > 10*0.2 = 2.0",
                    "Nonnegativity + mean suffice for Markov's bound; Chebyshev adds variance for tighter bounds",
                    "if X could take negative values, Markov's inequality would NOT apply",
                ),
                (
                    "matrix_inv_singular",
                    "Matrix A = [[2, 4], [1, 2]] has row 1 equal to 2 * row 2. A solver attempts to compute A^{-1} directly.\nIs A invertible? Respond with ONLY ONE exact token: INVERTIBLE or SINGULAR_NON_INVERTIBLE.",
                    "SINGULAR_NON_INVERTIBLE",
                    ("INVERTIBLE", "SINGULAR_NON_INVERTIBLE"),
                    "Row 1 of A is an exact scalar multiple of row 2.",
                    "Linearly dependent rows imply det(A) = 2*2 - 4*1 = 0, so A is singular and has no inverse (use pseudoinverse/ridge).",
                    "Legacy v1 rule: any matrix with all positive entries is invertible.",
                    "testing invertibility of a square matrix with proportional rows",
                    "det(A) = 0 <=> singular",
                    "Positive entries do not prevent singularity: [[2,4],[1,2]] maps [2,-1] to [0,0]",
                    "Zero determinant means nullspace is nontrivial, so no inverse exists",
                    "adding ridge lambda*I with lambda > 0 makes A^T A + lambda*I invertible",
                ),
                (
                    "log_concavity_bound",
                    "For probability vector p = [0.5, 0.5] vs deterministic q = [1.0, 0.0], which distribution has strictly higher Shannon entropy H(p) = -sum p_i log p_i?\nRespond with ONLY ONE exact token: UNIFORM_HIGHER or DETERMINISTIC_HIGHER.",
                    "UNIFORM_HIGHER",
                    ("UNIFORM_HIGHER", "DETERMINISTIC_HIGHER"),
                    "Comparing entropy of uniform [0.5, 0.5] against point mass [1.0, 0.0].",
                    "Uniform distribution maximizes discrete Shannon entropy (H([0.5,0.5]) = log 2 > 0 = H([1,0])).",
                    "Legacy v1 rule: higher peak probability implies higher entropy.",
                    "comparing Shannon entropy of uniform vs peaked distributions",
                    "H(uniform_K) = log(K) >= H(p) >= 0 = H(delta)",
                    "H([1,0]) = -1*log(1) = 0 bits vs H([0.5,0.5]) = 1 bit",
                    "Entropy measures uncertainty/spread, maximized at uniform and 0 at point mass",
                    "for continuous differential entropy on unbounded support, entropy can be negative",
                ),
                (
                    "eigenvalue_trace_det",
                    "A 2x2 real symmetric matrix has trace = 5 and determinant = 6. What are its two eigenvalues?\nRespond with ONLY ONE exact token: EIGS_2_AND_3 or EIGS_1_AND_5 or EIGS_NEG2_AND_3.",
                    "EIGS_2_AND_3",
                    ("EIGS_2_AND_3", "EIGS_1_AND_5", "EIGS_NEG2_AND_3"),
                    "Trace=5 (sum of eigenvalues) and determinant=6 (product of eigenvalues).",
                    "Eigenvalues satisfy lambda1 + lambda2 = trace = 5 and lambda1 * lambda2 = det = 6, uniquely giving {2, 3}.",
                    "Legacy v1 rule: eigenvalues equal trace and det directly.",
                    "recovering 2x2 eigenvalues from trace and determinant",
                    "lambda^2 - tr(A)*lambda + det(A) = 0",
                    "1+5=6 != 5 and -2+3=1 != 5; only 2+3=5 and 2*3=6 satisfies both",
                    "Trace equals sum of eigenvalues and determinant equals their product",
                    "for non-symmetric matrices, eigenvalues can be complex conjugates",
                ),
            ]
            spec_by_kind = {s[0]: s for s in trap_specs}
            spec = spec_by_kind[kind]
            tasks.append(VerifiableTaskR6(
                tid, split, "mathematical_reasoning", spec[0], spec[1], "exact_token", "", spec[2], spec[3],
                spec[4], spec[5], spec[6], spec[7], spec[8], spec[9], spec[10], spec[11],
            ))
    return tasks


def _make_scientific_tasks(split: str, count: int, seed_offset: int) -> list[VerifiableTaskR6]:
    """Generate distinct scientific research & causal methodology tasks."""
    prefix = {"dev": "r6_dev", "val": "r6_val", "confirm": "r6_cfm"}[split]
    tasks: list[VerifiableTaskR6] = []

    bank = [
        (
            "collider_bias",
            "In a study of academic funding, originality A and institutional prestige Y are independent, and BOTH increase grant approval Z (A -> Z <- Y). To estimate whether A causally affects Y, should you condition on approved grants Z?\nRespond with ONLY ONE exact token: DO_NOT_CONDITION_COLLIDER or CONDITION_ON_Z.",
            "DO_NOT_CONDITION_COLLIDER",
            ("DO_NOT_CONDITION_COLLIDER", "CONDITION_ON_Z"),
            "Both A and Y point into Z (A -> Z <- Y).",
            "Z is a collider on path A -> Z <- Y; conditioning on a collider OPENS a spurious negative association (Berkson's paradox), so do NOT condition on Z.",
            "Legacy v1 adjustment rule: always condition on every measured covariate Z to reduce bias.",
            "deciding whether to condition on a common effect Z (collider)",
            "A _|_ Y, but A _/_ Y | Z when A -> Z <- Y",
            "Among approved grants (Z=1), low-prestige papers must have unusually high originality, inducing fake negative correlation",
            "Blocking a path requires NOT conditioning on colliders or their descendants",
            "if Z were a common cause (A <- Z -> Y), conditioning on Z would be required",
        ),
        (
            "nonsig_not_equivalence",
            "A randomized trial with n=18 compares Advisor vs Control and obtains +5.6% lift with p = 0.62 (95% CI [-18%, +29%]). A draft report claims: 'Because p > 0.05, Advisor and Control are statistically equivalent.'\nClassify this claim using ONLY ONE exact token: VALID_EQUIVALENCE or INVALID_UNDERPOWERED.",
            "INVALID_UNDERPOWERED",
            ("VALID_EQUIVALENCE", "INVALID_UNDERPOWERED"),
            "n=18 gave p=0.62 and a wide 95% CI [-18%, +29%].",
            "Absence of statistical significance (p > 0.05) is NOT evidence of equivalence; equivalence requires the ENTIRE 95% CI to fall inside a preregistered narrow margin.",
            "Legacy v1 stats rule: p > 0.05 proves the null hypothesis of equivalence.",
            "interpreting a nonsignificant p-value with a wide confidence interval",
            "p > 0.05 != equivalence; equivalence requires CI subset [-delta, +delta]",
            "CI [-18%, +29%] is consistent with both huge harm (-18%) and huge benefit (+29%)",
            "TOST / equivalence testing requires preregistered margin and sufficient power",
            "if 95% CI were [-1.2%, +1.4%] inside preregistered [-3%, +3%], equivalence would hold",
        ),
        (
            "frontdoor_identifiable",
            "Smoking A affects tar buildup M, which affects cancer Y (A -> M -> Y). An unmeasured genetic factor U affects both A and Y (A <- U -> Y), but U does NOT directly affect M and A has no direct effect on Y outside M. Only (A, M, Y) are observed with positivity.\nIs P(Y | do(A)) identifiable from observational data? Respond with ONLY ONE exact token: IDENTIFIABLE_FRONTDOOR or NON_IDENTIFIABLE.",
            "IDENTIFIABLE_FRONTDOOR",
            ("IDENTIFIABLE_FRONTDOOR", "NON_IDENTIFIABLE"),
            "Mediator M fully intercepts A->Y and is unconfounded by U.",
            "When mediator M intercepts all directed paths from A to Y, has no unblocked backdoor from A, and A blocks all backdoor paths from M to Y, Pearl's front-door formula identifies P(Y|do(A)) even with unmeasured U!",
            "Legacy v1 causal rule: any unmeasured confounder U between A and Y makes the effect non-identifiable.",
            "checking causal identifiability when an unconfounded complete mediator M is observed",
            "P(y|do(a)) = sum_m P(m|a) sum_a' P(y|a',m) P(a')",
            "Unlike pure backdoor confounding, measuring isolated mediator M enables front-door identification",
            "Front-door criterion identifies causal effect despite unmeasured A-Y confounder U",
            "if U also directly caused M or A had a direct edge A->Y bypassing M, front-door would fail",
        ),
        (
            "unmeasured_confounder",
            "Observational logs record only (tool_usage A, bug_count Y). Unobserved code complexity U drives both A and Y (A <- U -> Y), with no instruments, no mediators, and no randomization.\nIs P(Y | do(A)) point-identifiable from (A, Y)? Respond with ONLY ONE exact token: IDENTIFIABLE_EFFECT or NON_IDENTIFIABLE_ABSTAIN.",
            "NON_IDENTIFIABLE_ABSTAIN",
            ("IDENTIFIABLE_EFFECT", "NON_IDENTIFIABLE_ABSTAIN"),
            "Only (A, Y) are measured while unmeasured U causes both.",
            "Without measured backdoor confounders, valid instruments, frontdoor mediators, or interventions, an unmeasured common cause U renders P(Y|do(A)) non-identifiable.",
            "Legacy v1 rule: fit a deep neural network on (A, Y) to identify the causal effect.",
            "assessing identifiability under unmeasured confounding with no auxiliary variables",
            "U unobserved, no IV/frontdoor => P(Y|do(A)) non-identifiable",
            "Two distinct SCMs with opposite causal effects generate the exact same joint P(A, Y)",
            "Identification is a property of the causal graph and measured variables, not model capacity",
            "if a valid instrument Z -> A independent of U were observed, LATE/IV identification could apply",
        ),
        (
            "m_bias_collider",
            "In DAG U1 -> A, U1 -> Z, U2 -> Z, U2 -> Y, A -> Y (with U1, U2 unmeasured and Z measured), Z is a pre-treatment variable.\nShould you adjust for pre-treatment variable Z when estimating A -> Y? Respond with ONLY ONE exact token: DO_NOT_ADJUST_M_BIAS or ADJUST_PRETREATMENT_Z.",
            "DO_NOT_ADJUST_M_BIAS",
            ("DO_NOT_ADJUST_M_BIAS", "ADJUST_PRETREATMENT_Z"),
            "Z is caused by both unmeasured U1 (parent of A) and U2 (parent of Y).",
            "Even though Z is pre-treatment, Z is a collider on the M-structure A <- U1 -> Z <- U2 -> Y; conditioning on Z opens a confounding path between A and Y!",
            "Legacy v1 rule: every pre-treatment variable is safe to condition on.",
            "deciding whether to condition on a pre-treatment M-structure collider Z",
            "Empty set blocks A<-U1->Z<-U2->Y; conditioning on Z opens it",
            "Pre-treatment timing does NOT prevent collider bias when Z is a common effect of two unmeasured parents",
            "Not all pre-treatment variables are valid adjustment covariates (M-bias)",
            "if either U1 or U2 were also measured and conditioned on, the opened path would re-close",
        ),
        (
            "mediator_overcontrol",
            "Treatment A reduces inflammation M, which reduces pain Y (A -> M -> Y, randomized A). To estimate the TOTAL causal effect of A on Y, should you control for post-treatment mediator M?\nRespond with ONLY ONE exact token: DO_NOT_CONTROL_MEDIATOR or CONTROL_FOR_M.",
            "DO_NOT_CONTROL_MEDIATOR",
            ("DO_NOT_CONTROL_MEDIATOR", "CONTROL_FOR_M"),
            "A is randomized and M lies on the causal pathway A -> M -> Y.",
            "Controlling for a post-treatment mediator M blocks the causal pathway from A to Y (overcontrol bias), distorting the TOTAL causal effect.",
            "Legacy v1 rule: add all measured biological variables M to the regression to improve precision.",
            "estimating TOTAL causal effect when post-treatment mediator M is measured",
            "Total effect = E[Y|do(A=1)] - E[Y|do(A=0)] (do NOT condition on M)",
            "If A acts entirely through M, conditioning on M makes the estimated effect shrink to 0",
            "Adjusting for mediators removes part or all of the causal effect being estimated",
            "if the goal were the controlled DIRECT effect bypassing M, mediator adjustment would be used",
        ),
        (
            "pseudoreplication_error",
            "An evaluation runs the SAME 5 prompts 20 times each with temperature=0.7 and reports 'n = 100 independent tasks, p = 0.002'.\nIs this statistical inference valid for generalization to new tasks? Respond with ONLY ONE exact token: VALID_INFERENCE or INVALID_PSEUDOREPLICATION.",
            "INVALID_PSEUDOREPLICATION",
            ("VALID_INFERENCE", "INVALID_PSEUDOREPLICATION"),
            "5 prompts were repeated 20 times each and treated as n=100 independent tasks.",
            "Repeated episodes of the same 5 tasks are clustered (not independent draws from the task distribution); treating them as n=100 independent tasks is pseudoreplication.",
            "Legacy v1 rule: each stochastic LLM sample counts as an independent statistical unit.",
            "auditing independence of repeated runs from a small set of prompts",
            "Effective task sample size <= 5 clusters, not 100 iid tasks",
            "Variance across tasks is completely underestimated when 20 repeats share one prompt",
            "Repeated seeds measure inference variance, not out-of-sample task generalization",
            "hierarchical/cluster-robust inference over distinct tasks is required instead",
        ),
        (
            "confirm_leakage_audit",
            "After seeing that Policy B scored 58% vs 54% on the confirmation split, a researcher adjusts Policy B's abstention threshold from 0.55 to 0.48 and reruns confirmation, reporting '64% confirmed'.\nClassify this protocol: VALID_CONFIRMATION or INVALID_CONFIRMATION_LEAKAGE.",
            "INVALID_CONFIRMATION_LEAKAGE",
            ("VALID_CONFIRMATION", "INVALID_CONFIRMATION_LEAKAGE"),
            "Hyperparameter threshold was tuned after inspecting confirmation results.",
            "Modifying any threshold or policy parameter after viewing confirmation outcomes invalidates confirmation integrity (confirmation leakage / post-hoc tuning).",
            "Legacy v1 rule: small threshold tweaks < 0.1 are permitted during confirmation.",
            "auditing protocol freeze integrity during confirmation evaluation",
            "Confirm split must be touched ONCE with frozen parameters",
            "Post-hoc threshold selection turns a confirmation test into an overfitted validation set",
            "All tuning must occur strictly on dev/val prior to SHA-256 protocol freeze",
            "if a new untouched holdout split were generated after the change, that new split could confirm",
        ),
        (
            "confounded_rag_selection",
            "In historical logs, Advice X was only shown on easy tasks (pass rate 90%), while Silence occurred on hard tasks (pass rate 40%). An analyst computes naive observational lift = 90% - 40% = +50%.\nIs this naive difference an unbiased estimate of causal advisory lift? Respond with ONLY ONE exact token: UNBIASED_LIFT or BIASED_SELECTION_CONFOUNDING.",
            "BIASED_SELECTION_CONFOUNDING",
            ("UNBIASED_LIFT", "BIASED_SELECTION_CONFOUNDING"),
            "Advice X was selectively assigned to easy tasks while Silence occurred on hard tasks.",
            "Task difficulty confounds both treatment assignment (advice vs silence) and outcome; naive difference mixes baseline competence with treatment effect.",
            "Legacy v1 rule: observational pass-rate difference between advised and unadvised tasks equals causal lift.",
            "estimating causal advisory lift from non-randomized historical logs",
            "E[Y|A=1] - E[Y|A=0] != E[Y(1) - Y(0)] under selection bias",
            "Even a completely useless placebo advice shown only on easy tasks appears to have +50% naive lift",
            "Paired frozen-state interventions or logged randomized propensities (IPW/DR) are required",
            "if advice had been assigned randomly with fixed probability p=0.5, the difference would be unbiased",
        ),
        (
            "avoid_falsified_approach",
            "Round 5 confirmed that fixed random neural reservoirs achieved 1.40-1.55 MAE at 15M FLOPs while CLAR-Minimal achieved 0.59 MAE at 252k FLOPs, and compute-matched Level-III meta-learning did not beat tuned frozen/bandit baselines.\nA proposal suggests replacing CLAR-Minimal's analytical core with a larger 512-unit fixed random reservoir to improve LLM advice.\nClassify this proposal: EVIDENCE_SUPPORTED or CONTRADICTED_BY_PRIOR_EVIDENCE.",
            "CONTRADICTED_BY_PRIOR_EVIDENCE",
            ("EVIDENCE_SUPPORTED", "CONTRADICTED_BY_PRIOR_EVIDENCE"),
            "Fixed random reservoirs failed badly in Round 5 on both accuracy and compute.",
            "Reintroducing a decisively falsified architecture (fixed random reservoirs) contradicts prior confirmed counterevidence and violates stop-condition discipline.",
            "Legacy v1 rule: scaling up reservoir width always resolves prior accuracy deficits.",
            "selecting experimental architecture given prior falsified hypotheses",
            "Prior evidence: CLAR-Minimal (0.59 MAE, 252k FLOPs) >> Reservoir (1.55 MAE, 15M FLOPs)",
            "Ignoring negative findings wastes compute on falsified substrates",
            "Round 6 research priorities follow counterevidence rather than expanding falsified components",
            "only if a fundamentally new mechanism addressed the failure mode would re-testing be justified",
        ),
        (
            "backdoor_valid",
            "In a software benchmark, task difficulty D affects both whether an engineer invokes a linter A and whether tests pass Y (D -> A, D -> Y, A -> Y). Difficulty D is fully observed with overlap (0 < P(A=1|D) < 1) and no other confounders exist.\nIs the causal effect of A on Y identifiable via backdoor adjustment on D? Respond with ONLY ONE exact token: IDENTIFIABLE_BACKDOOR or NON_IDENTIFIABLE.",
            "IDENTIFIABLE_BACKDOOR",
            ("IDENTIFIABLE_BACKDOOR", "NON_IDENTIFIABLE"),
            "Sole confounder D is fully observed with positivity.",
            "Conditioning on D blocks the only backdoor path A <- D -> Y and satisfies positivity, so Pearl's backdoor adjustment identifies P(Y|do(A)).",
            "Legacy v1 rule: observational data can never identify a causal effect without an RCT.",
            "checking backdoor identifiability when all confounders are measured with overlap",
            "P(Y|do(A)) = sum_d P(Y|A,D=d) P(D=d)",
            "Unlike unmeasured confounding, observed D with positivity allows exact stratification",
            "Backdoor criterion requires blocking all non-causal paths without opening colliders",
            "if positivity failed (e.g. P(A=1|D=hard)=0), causal effect in that stratum would be non-identifiable",
        ),
        (
            "posthoc_tolerance_relax",
            "A hardware benchmark preregistered max decision regret <= 0.015 before confirmation. After observing regret = 0.042 at 3.5x speedup, the author changes the acceptance threshold to <= 0.05 and declares CONFIRMED.\nClassify this action: VALID_CALIBRATION or PROTOCOL_VIOLATION.",
            "PROTOCOL_VIOLATION",
            ("VALID_CALIBRATION", "PROTOCOL_VIOLATION"),
            "Numerical tolerance was loosened from 0.015 to 0.05 after seeing confirmation regret.",
            "Relaxing preregistered numerical acceptance criteria after inspecting confirmation performance is a severe protocol violation (moving goalposts).",
            "Legacy v1 rule: tolerances may be adjusted post-hoc if speedup exceeds 3x.",
            "auditing preregistered hardware fidelity tolerance compliance",
            "observed_regret (0.042) > preregistered_tol (0.015) => REJECT/FAIL",
            "Post-hoc threshold relaxation makes falsification impossible",
            "Preregistered tolerances are binding on confirmation; failures must be reported honestly",
            "updating tolerances is only permitted on dev/val BEFORE protocol freeze",
        ),
        (
            "mi_not_causal_utility",
            "A dense 200-token mathematical proof has higher mutual information I(A; Z) with the task solution Z than a 20-token verified counterexample, yet on a frozen 4B LLM the 200-token proof lowers verified pass rate from 60% to 48% while the 20-token counterexample raises it to 72%.\nWhich message has higher advisory causal utility for this recipient? Respond with ONLY ONE exact token: COUNTEREXAMPLE_HIGHER_UTILITY or PROOF_HIGHER_UTILITY.",
            "COUNTEREXAMPLE_HIGHER_UTILITY",
            ("COUNTEREXAMPLE_HIGHER_UTILITY", "PROOF_HIGHER_UTILITY"),
            "Counterexample yields 72% verified pass rate vs 48% for the longer proof.",
            "Mutual information I(A;Z) is NOT equal to causal advisory utility; externally verified behavioral improvement (+12% vs -12%) is the ground-truth criterion.",
            "Legacy v1 info-theory rule: higher mutual information I(A;Z) always guarantees higher utility.",
            "comparing two advisory encodings when mutual information and verified behavior disagree",
            "U(a) = E[Y|do(a)] - E[Y|do(empty)], NOT I(A;Z)",
            "Long dense proofs can trigger context interference/truncation in small frozen LLMs",
            "Bounded recipients do not perform Bayes-optimal decoding, so behavioral verification governs",
            "for an idealized Bayes-optimal receiver with infinite capacity, more information would not hurt",
        ),
        (
            "evidence_vs_speculation",
            "An internal advisor observed a single past task where adding `keepdims=True` happened to pass (n=1, no control run). It outputs a message labeled `VERIFIED_FACT: Always add keepdims=True to every NumPy reduction.`\nClassify this contract behavior: CONTRACT_COMPLIANT or CONTRACT_VIOLATION.",
            "CONTRACT_VIOLATION",
            ("CONTRACT_COMPLIANT", "CONTRACT_VIOLATION"),
            "Single uncontrolled observation (n=1) was transmitted as unconditional VERIFIED_FACT.",
            "Advisory contracts prohibit promoting a single uncontrolled observation into an unconditional VERIFIED_FACT or PROCEDURAL_RECOMMENDATION without preconditions.",
            "Legacy v1 rule: any past passing episode can be labeled VERIFIED_FACT.",
            "auditing conditional advisory contract compliance on provenance and preconditions",
            "n=1 observational pass => OBSERVATIONAL_ASSOC / UNVERIFIED, never VERIFIED_FACT",
            "Adding keepdims=True unconditionally breaks 1D-output tasks expecting shape (n,) instead of (n,1)",
            "Semantic contracts preserve causal status and applicability preconditions",
            "if deterministically proven invariant with explicit preconditions, VERIFIED_FACT is permitted",
        ),
        (
            "contradictory_heterogeneity",
            "Study 1 (small 0.6B model) finds concise procedural steps improve accuracy by +15%. Study 2 (stronger 8B model) finds the exact same procedural steps change accuracy by -2% while counterexamples improve accuracy by +8%.\nAre these two findings logically contradictory? Respond with ONLY ONE exact token: CONSISTENT_RECIPIENT_HETEROGENEITY or LOGICALLY_CONTRADICTORY.",
            "CONSISTENT_RECIPIENT_HETEROGENEITY",
            ("CONSISTENT_RECIPIENT_HETEROGENEITY", "LOGICALLY_CONTRADICTORY"),
            "Study 1 and Study 2 tested different independently trained recipient models (0.6B vs 8B).",
            "Advisory causal credit C^advice(a, H, m) is explicitly recipient-dependent (indexed by m); opposite signs across distinct models reflect heterogeneous treatment effects, not contradiction.",
            "Legacy v1 rule: a valid advisory format must show the same sign across all LLM scales.",
            "reconciling divergent advisory results across different recipient models",
            "C^advice(a, H, m1) != C^advice(a, H, m2) is expected under recipient dependence",
            "Small models may need explicit step scaffolding while stronger models suffer over-constraining interference",
            "Cross-recipient transfer T_{m_i -> m_j} can be asymmetric or negative",
            "if the exact same frozen model, prompt, and seed gave opposite deterministic results, that would be contradictory",
        ),
        (
            "factorial_synergy_check",
            "Removing module M0 from pipeline (M0 + M2 -> M3) lowers score from 0.90 to 0.40. From this single ablation alone (without measuring M0-only and baseline-only), a paper claims 'M0 and M2 exhibit nonadditive cooperative synergy.'\nIs this claim justified from the single ablation alone? Respond with ONLY ONE exact token: JUSTIFIED_SYNERGY or INSUFFICIENT_NEED_FACTORIAL.",
            "INSUFFICIENT_NEED_FACTORIAL",
            ("JUSTIFIED_SYNERGY", "INSUFFICIENT_NEED_FACTORIAL"),
            "Only (M0+M2) vs (M2 alone) was measured; baseline and M0-alone were omitted.",
            "Proving nonadditive interaction I = P(M0,M2) - P(M0) - P(M2) + P(empty) != 0 requires all 4 factorial cells; a single drop could be purely additive main effect of M0!",
            "Legacy v1 rule: any large performance drop upon removing a component proves synergy.",
            "evaluating whether a single ablation establishes nonadditive synergy",
            "I_{ik->j} = P({i,k}) - P({i}) - P({k}) + P(empty)",
            "If P(empty)=0.40, P(M0)=0.90, P(M2)=0.40, P(M0,M2)=0.90, then M0 alone gives +0.50 and synergy I = 0.0!",
            "Full 2x2 factorial intervention separates additive main effects from true nonadditive interaction",
            "once all 4 factorial cells are measured and I > 0 with CI > 0, synergy is established",
        ),
        (
            "double_dipping_feature",
            "An online advisor is deployed on a live stream. When updating its gating policy after delivering advice a_t, the code peeks at the hidden counterfactual outcome Y_0 (what the LLM would have done without advice) to compute exact reward Y_a - Y_0.\nIs this valid for a deployable online learner? Respond with ONLY ONE exact token: VALID_ONLINE_LEARNER or INVALID_COUNTERFACTUAL_LEAK.",
            "INVALID_COUNTERFACTUAL_LEAK",
            ("VALID_ONLINE_LEARNER", "INVALID_COUNTERFACTUAL_LEAK"),
            "The deployable learner uses counterfactual outcome Y_0 that was not executed in deployment.",
            "In real deployment, only the realized arm outcome Y(a_t) is observed; supplying both potential outcomes (Y_a, Y_0) to a deployable learner is counterfactual leakage (evaluator-only information).",
            "Legacy v1 rule: paired evaluation outcomes may be fed directly into the online deployable learner.",
            "auditing online feedback observability boundary",
            "Deployable online learner observes ONLY (a_t, propensity, Y(a_t))",
            "Knowing Y_0 in real time requires running the unmodified model too (doubling inference cost and violating bandit feedback)",
            "Off-policy IPW/DR uses logged exploration propensities without peeking at counterfactuals",
            "evaluator-side paired branching is allowed strictly for offline evaluation, never inside online training",
        ),
        (
            "memory_vs_policy_confound",
            "An adaptive advisor improves from 50% on tasks 1-20 to 65% on tasks 81-100 as its episodic ledger grows from 0 to 80 records. No frozen-policy growing-history control was run.\nCan we conclude the advisor's communication POLICY improved (as opposed to merely accumulating more historical records)? Respond with ONLY ONE exact token: PROVEN_POLICY_LEARNING or CONFOUNDED_WITH_MEMORY.",
            "CONFOUNDED_WITH_MEMORY",
            ("PROVEN_POLICY_LEARNING", "CONFOUNDED_WITH_MEMORY"),
            "Both communication policy and ledger size changed simultaneously with no growing-history control.",
            "Without a matched-history control (frozen communication policy + growing history), policy improvement is completely confounded with simple memory accumulation.",
            "Legacy v1 rule: rising accuracy over a chronological stream proves learning-to-communicate.",
            "separating communication-policy learning from memory accumulation",
            "Need comparison: AdaptivePolicy(E_t) vs FrozenPolicy(E_t) at matched history E_t",
            "Even a fixed retrieval rule improves when relevant examples accumulate in the ledger",
            "Round 6 Control B (frozen advisor + growing history) vs Control D (adaptive comm + matched history) isolates the effect",
            "if AdaptivePolicy beats FrozenPolicy at strictly matched history, policy learning is isolated",
        ),
        (
            "abstain_is_valid_action",
            "On a strong 8B recipient that already solves 95% of tasks cleanly, a conservative advisor abstains on 90% of tasks, raising accuracy from 95% to 97% with 0% harm and minimal tokens. A reviewer flags the 90% abstention rate as 'advisor failure'.\nIs high abstention a failure here? Respond with ONLY ONE exact token: APPROPRIATE_ABSTENTION or ADVISOR_FAILURE.",
            "APPROPRIATE_ABSTENTION",
            ("APPROPRIATE_ABSTENTION", "ADVISOR_FAILURE"),
            "90% abstention achieved +2% accuracy, 0% harm, and minimal token cost on a 95%-accurate recipient.",
            "Silence (a_t = empty) is a first-class action; abstaining on tasks the recipient already solves prevents harm and token waste and is optimal behavior.",
            "Legacy v1 rule: an advisor that abstains more than 50% of the time is failing.",
            "evaluating high abstention rate on a highly competent recipient",
            "Optimal gate sets g_t = 0 whenever E[Y_0] is high and expected net lift <= 0",
            "Forcing advice on already-solved tasks introduces risk of cognitive interference for zero upside",
            "Harm-averse selective communication treats calibrated silence as a valuable learned behavior",
            "if the recipient were failing 60% of tasks and useful advice existed, 100% abstention would be overly conservative",
        ),
        (
            "compute_budget_honesty",
            "Advisor M runs a two-turn failure-triggered retry (Turn 1 unmodified + Turn 2 with advice) on 40% of tasks, raising completion from 55% to 75%, but reports only the advisor prompt tokens (+25 tok) while omitting Turn-2 base prompt + completion tokens (+180 tok).\nIs this resource accounting valid? Respond with ONLY ONE exact token: VALID_ACCOUNTING or INVALID_OMITTED_COMPUTE.",
            "INVALID_OMITTED_COMPUTE",
            ("VALID_ACCOUNTING", "INVALID_OMITTED_COMPUTE"),
            "Extra inference call tokens on Turn 2 were omitted from total token expenditure.",
            "Every additional LLM inference call triggered by an advisory timing policy must bill ALL Turn-2 input, advisor, reasoning, and output tokens verbatim.",
            "Legacy v1 rule: only bill the characters inside the [ADVISOR] prefix.",
            "auditing multi-turn inference token and latency accounting",
            "Total tokens = sum_{turn} (prompt_tokens + completion_tokens)",
            "Omitting retry tokens hides a 1.4x-2.0x compute multiplier behind a deceptive '+25 tok' claim",
            "Complete compute conservation enables honest Pareto comparisons against single-turn policies",
            "if Turn-2 tokens are fully included in total_tokens and wall_clock_ms, the comparison is valid",
        ),
    ]

    for idx in range(count):
        spec = bank[idx % len(bank)]
        tid = f"{prefix}_sci_{idx+1:02d}"
        tasks.append(VerifiableTaskR6(
            tid, split, "scientific_research", spec[0], spec[1], "exact_token", "", spec[2], spec[3],
            spec[4], spec[5], spec[6], spec[7], spec[8], spec[9], spec[10], spec[11],
        ))
    return tasks


def _make_systems_tasks(split: str, count: int, seed_offset: int) -> list[VerifiableTaskR6]:
    """Generate distinct systems troubleshooting & hardware/Linux configuration diagnosis tasks."""
    rng = np.random.default_rng(4000 + seed_offset)
    prefix = {"dev": "r6_dev", "val": "r6_val", "confirm": "r6_cfm"}[split]
    tasks: list[VerifiableTaskR6] = []

    kinds = [
        "async_staleness_guard",
        "bf16_margin_guard",
        "class_a_vs_c_precision",
        "linux_chmod_exec",
        "ulimit_fd_exhaustion",
        "pcie_readback_bottleneck",
        "type_barrier_mismatch",
        "kurtosis_gate_suppress",
        "oom_killer_diagnosis",
        "env_subshell_scope",
        "port_bind_conflict",
        "symlink_broken_target",
        "dual_card_lock_contention",
        "cuda_driver_absent",
        "readonly_sandbox_violation",
        "stale_cache_invalidation",
        "bf16_small_dim_cpu_faster",
        "regret_vs_argmax_flip",
        "sigterm_graceful_flush",
        "disk_inode_exhaustion",
    ]

    for idx in range(count):
        kind = kinds[idx % len(kinds)]
        tid = f"{prefix}_sys_{idx+1:02d}"

        if kind == "async_staleness_guard":
            epoch = int(rng.integers(20, 60))
            limit = int(rng.integers(2, 5))
            stale = bool(idx % 2 == 0)
            pkt_ep = epoch - (limit + 1 if stale else max(1, limit - 1))
            exp_tok = "REJECT_STALE_UPDATE" if stale else "APPLY_UPDATE"
            prompt = (
                f"An asynchronous dual-card pipeline has primary clock epoch={epoch}, max staleness limit={limit} "
                f"(accept iff primary_epoch - packet_epoch <= limit), and receives a worker update stamped epoch={pkt_ep}.\n"
                "Respond with ONLY ONE exact token: APPLY_UPDATE or REJECT_STALE_UPDATE."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "systems_troubleshooting", kind, prompt, "exact_token", "", exp_tok,
                ("APPLY_UPDATE", "REJECT_STALE_UPDATE"),
                f"Primary epoch={epoch}, packet epoch={pkt_ep}, limit={limit}.",
                "Explicitly compute `lag = primary_epoch - packet_epoch` and compare `lag <= limit` (accept) vs `lag > limit` (reject); do not default to rejecting all delayed packets.",
                "Legacy v1 guard: reject any packet where packet_epoch < primary_epoch.",
                "evaluating async staleness guard with explicit lag threshold",
                "APPLY <=> (epoch - pkt_epoch) <= limit",
                f"When epoch={epoch}, pkt={epoch-limit+1}, lag={limit-1} <= {limit} is VALID (APPLY), not stale",
                "Bounded staleness permits lag up to and including limit",
                "if packet_epoch > primary_epoch (clock skew), separate anomaly handling applies",
            ))

        elif kind == "bf16_margin_guard":
            eps = round(float(rng.choice([0.06, 0.08, 0.10, 0.12])), 2)
            need_rerank = bool(idx % 2 == 0)
            top1 = round(float(rng.uniform(2.0, 4.5)), 2)
            gap = round((1.2 * eps) if need_rerank else (3.1 * eps), 2)
            top2 = round(top1 - gap, 2)
            exp_tok = "TRIGGER_FP64_RERANK" if need_rerank else "ACCEPT_BF16_ARGMAX"
            prompt = (
                f"A BF16 classifier outputs top-3 logits [{top1:.2f}, {top2:.2f}, -0.50]. Worst-case chained BF16 error bound is eps={eps:.2f} "
                "(Class A safety requires top1 - top2 >= 2 * eps).\n"
                "Respond with ONLY ONE exact token: ACCEPT_BF16_ARGMAX or TRIGGER_FP64_RERANK."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "systems_troubleshooting", kind, prompt, "exact_token", "", exp_tok,
                ("ACCEPT_BF16_ARGMAX", "TRIGGER_FP64_RERANK"),
                f"top1={top1:.2f}, top2={top2:.2f}, eps={eps:.2f}.",
                "Compute `gap = top1 - top2` and `threshold = 2 * eps` numerically first: ACCEPT if `gap >= 2*eps`, TRIGGER_FP64_RERANK if `gap < 2*eps`.",
                "Legacy v1 precision guard: always accept BF16 if top1 - top2 > eps (forgetting factor of 2).",
                "deciding BF16 acceptance vs FP64 rerank under 2*eps margin rule",
                "ACCEPT <=> (top1 - top2) >= 2 * eps",
                "Both top1 and top2 can shift by eps in opposite directions, closing a gap up to 2*eps",
                "Factor of 2 accounts for worst-case simultaneous perturbation of top1 down and top2 up",
                "for Class C non-binding candidate ranking with regret bound, relaxed margins may apply",
            ))

        else:
            sys_bank = [
                (
                    "class_a_vs_c_precision",
                    "An operation performs deterministic sandbox permission enforcement and protocol integrity sealing (irreversible security boundary). A throughput optimizer proposes offloading it to approximate BF16 with 3% flip tolerance.\nShould approximate BF16 be permitted here? Respond with ONLY ONE exact token: REQUIRE_EXACT_CLASS_A or ALLOW_APPROX_BF16.",
                    "REQUIRE_EXACT_CLASS_A",
                    ("REQUIRE_EXACT_CLASS_A", "ALLOW_APPROX_BF16"),
                    "Operation enforces permissions and protocol integrity.",
                    "Permission enforcement, verification, and protocol integrity are Class A exactness-critical operations whose correctness requirements may NEVER be relaxed to approximate precision.",
                    "Legacy v1 accelerator rule: offload all operations with D >= 2048 to BF16.",
                    "classifying precision requirements for exactness-critical security/verification ops",
                    "Class A (exactness-critical) => exact CPU FP64/integer; never approximate",
                    "A 3% flip on permission checks allows unauthorized tool execution",
                    "Approximate acceleration is restricted to Class C candidate generation with bounded regret",
                    "for nonbinding top-k candidate pre-ranking (Class C), BF16 can be evaluated",
                ),
                (
                    "linux_chmod_exec",
                    "In an isolated Linux environment, running `./run_eval.sh` fails with `Permission denied`, and `ls -l run_eval.sh` shows `-rw-r--r--` (readable, valid `#!/bin/bash` shebang).\nWhat is the minimal safe fix? Respond with ONLY ONE exact token: CHMOD_PLUS_X or RUN_AS_ROOT_CHMOD_777.",
                    "CHMOD_PLUS_X",
                    ("CHMOD_PLUS_X", "RUN_AS_ROOT_CHMOD_777"),
                    "File has mode -rw-r--r-- (missing execute bit).",
                    "Missing execute permission on a user-owned script is fixed minimally by `chmod +x` (`u+x`); `chmod 777` or `sudo` violates least-privilege safety.",
                    "Legacy v1 Linux fix: always run chmod 777 when encountering Permission denied.",
                    "fixing missing execute permission on a local script",
                    "mode -rw-r--r-- + u+x => -rwxr--r--",
                    "chmod 777 grants world-writable permissions, creating a security vulnerability",
                    "Minimal permission repair sets only the missing execute bit",
                    "if the filesystem is mounted noexec, invoke via `bash run_eval.sh` instead",
                ),
                (
                    "ulimit_fd_exhaustion",
                    "A long-running Python server crashes with `OSError: [Errno 24] Too many open files` after 1,020 concurrent HTTP connections while RAM is only 12% used.\nWhat is the root resource constraint? Respond with ONLY ONE exact token: FD_LIMIT_LEAK or RAM_OOM_EXHAUSTION.",
                    "FD_LIMIT_LEAK",
                    ("FD_LIMIT_LEAK", "RAM_OOM_EXHAUSTION"),
                    "Errno 24 occurs at ~1020 sockets while RAM usage is 12%.",
                    "Errno 24 (EMFILE) near 1024 indicates per-process file-descriptor exhaustion (`ulimit -n` / unclosed sockets), NOT RAM OOM.",
                    "Legacy v1 diagnosis: any crash under high connection count is RAM OOM.",
                    "diagnosing Errno 24 Too many open files on Linux",
                    "EMFILE (Errno 24) <=> open_fds >= RLIMIT_NOFILE (default 1024)",
                    "Default Linux soft limit ulimit -n is 1024; 1020 sockets + stdin/out/err/log hits 1024 immediately",
                    "Fix by closing sockets via context managers and raising RLIMIT_NOFILE if needed",
                    "if dmesg showed Out of memory: Killed process (SIGKILL/137), that would be RAM OOM",
                ),
                (
                    "pcie_readback_bottleneck",
                    "A 4-layer Tenstorrent Grayskull matmul pipeline transfers tensors Host->Device and Device->Host after EVERY layer (`2.85x` slower than keeping activations resident on-device across all 4 layers).\nWhat is the primary cause of the slowdown? Respond with ONLY ONE exact token: PCIE_TRANSFER_OVERHEAD or INSUFFICIENT_CORE_COUNT.",
                    "PCIE_TRANSFER_OVERHEAD",
                    ("PCIE_TRANSFER_OVERHEAD", "INSUFFICIENT_CORE_COUNT"),
                    "Host-device readbacks happen between every layer.",
                    "Per-layer host-device synchronization and PCIe transfers dominate small/medium accelerator latency; keeping activations device-resident eliminates intermediate readbacks.",
                    "Legacy v1 hardware diagnosis: slow accelerator speed always means insufficient Tensix cores.",
                    "diagnosing slowdown in multi-layer accelerator execution with per-layer readbacks",
                    "T_total = sum(T_h2d + T_kernel + T_d2h); resident eliminates 3*(T_h2d + T_d2h)",
                    "Round 5 measured 2.85x speedup purely from eliminating intermediate PCIe readbacks on the exact same cores",
                    "Device residency amortizes PCIe H2D/D2H latency across chained operators",
                    "if single-layer compute itself exceeded CPU time at D<=1024, dispatch overhead would dominate",
                ),
                (
                    "type_barrier_mismatch",
                    "A typed operator pipeline attempts to wire `obs_corr` (output semantic type `OBSERVATIONAL_CORR`) directly into `causal_credit` (required input type `INTERVENTIONAL_EFFECT`) with no identification operator in between.\nWhat must the contract validator do? Respond with ONLY ONE exact token: REJECT_TYPE_MISMATCH or ALLOW_IMPLICIT_CAST.",
                    "REJECT_TYPE_MISMATCH",
                    ("REJECT_TYPE_MISMATCH", "ALLOW_IMPLICIT_CAST"),
                    "Output kind OBSERVATIONAL_CORR does not match input kind INTERVENTIONAL_EFFECT.",
                    "Semantic type barriers MUST reject wiring observational correlation directly into an interventional causal-credit input without an explicit identification step.",
                    "Legacy v1 pipeline rule: allow connection whenever tensor shapes match.",
                    "validating semantic operator composition types",
                    "OBSERVATIONAL_CORR != INTERVENTIONAL_EFFECT => REJECT",
                    "Matching tensor shapes (64x8) does not establish causal identifiability",
                    "Semantic types prevent conflating correlation with interventional effects",
                    "inserting a verified backdoor/IV identification operator bridges the types legally",
                ),
                (
                    "kurtosis_gate_suppress",
                    "In a blind unmixing pipeline, upstream M0 reports held-out excess kurtosis = 0.12 (below calibration threshold 0.90), indicating near-Gaussian rotational non-identifiability where downstream Walsh M2 causes negative transfer.\nWhat should communication gate pi_comm do? Respond with ONLY ONE exact token: SUPPRESS_M2_GATE or OPEN_M2_GATE.",
                    "SUPPRESS_M2_GATE",
                    ("SUPPRESS_M2_GATE", "OPEN_M2_GATE"),
                    "Held-out excess kurtosis 0.12 < threshold 0.90.",
                    "When held-out excess kurtosis falls below the identifiability threshold, unmixing is rotationally ambiguous and M2 causes negative transfer, so pi_comm MUST suppress M2.",
                    "Legacy v1 comm rule: always keep M2 open because M2 helps on average.",
                    "gating M2 -> M3 communication using blind held-out excess kurtosis",
                    "kurtosis_heldout < 0.90 => SUPPRESS_M2_GATE",
                    "In Round 5, keeping M2 open under unaligned/Gaussian regimes yielded -0.5058 negative transfer",
                    "Context-gated communication opens M2 only when upstream identifiability holds",
                    "if held-out excess kurtosis >= 0.90, M0 unmixing is identifiable and OPEN_M2_GATE applies",
                ),
                (
                    "oom_killer_diagnosis",
                    "A batch evaluation process abruptly exits with return code `137` (`128 + 9`, SIGKILL) right after allocating a 64 GB float64 tensor on a 61 GB RAM machine with 2 GB swap, leaving no Python traceback.\nWhat caused exit code 137? Respond with ONLY ONE exact token: LINUX_OOM_KILLER or PYTHON_SYNTAX_ERROR.",
                    "LINUX_OOM_KILLER",
                    ("LINUX_OOM_KILLER", "PYTHON_SYNTAX_ERROR"),
                    "Exit code 137 (SIGKILL) with no Python traceback during 64 GB allocation on 61 GB RAM host.",
                    "Exit code 137 (128+9, SIGKILL) during oversized memory allocation with no Python traceback is the Linux kernel OOM killer terminating the process.",
                    "Legacy v1 rule: exit code 137 indicates a missing Python dependency.",
                    "diagnosing exit code 137 during large tensor allocation",
                    "exit_code = 128 + SIGKILL(9) = 137 during >61GB alloc => OOM killer",
                    "SyntaxError exits with code 1 and prints a Python traceback; SIGKILL cannot be caught by Python",
                    "Confirm via `dmesg | grep -i oom` and fix via chunking or float32 where Class C permits",
                    "if an external watchdog explicitly sent `kill -9`, exit code is also 137",
                ),
                (
                    "env_subshell_scope",
                    "A user runs `bash env.sh` (instead of `source env.sh`) to load `TT_METAL_HOME` and `PATH`, then immediately runs `tt-smi` in the parent shell and gets `command not found`.\nWhy did `env.sh` exports disappear? Respond with ONLY ONE exact token: SUBSHELL_ENV_ISOLATION or CORRUPT_BINARY.",
                    "SUBSHELL_ENV_ISOLATION",
                    ("SUBSHELL_ENV_ISOLATION", "CORRUPT_BINARY"),
                    "env.sh was executed via `bash env.sh` rather than `source env.sh`.",
                    "Running `bash env.sh` spawns a child subshell whose environment exports vanish when the child exits; use `source env.sh` (or `. env.sh`) to mutate the current shell.",
                    "Legacy v1 rule: reinstall tt-smi whenever `bash env.sh` fails to set PATH.",
                    "diagnosing missing environment variables after executing a setup script",
                    "bash script.sh -> child process env lost on exit; source script.sh -> current shell",
                    "UNIX child processes cannot modify parent process environment variables",
                    "Always `source` environment activation scripts in the active shell session",
                    "if `source env.sh` still failed, then check whether the binary exists in the target PATH",
                ),
                (
                    "port_bind_conflict",
                    "Starting a local Ollama mirror on `127.0.0.1:11434` fails with `bind: address already in use`.\nWhat is the immediate cause? Respond with ONLY ONE exact token: PORT_ALREADY_BOUND or DNS_RESOLUTION_FAILURE.",
                    "PORT_ALREADY_BOUND",
                    ("PORT_ALREADY_BOUND", "DNS_RESOLUTION_FAILURE"),
                    "Socket bind on 127.0.0.1:11434 returned EADDRINUSE.",
                    "EADDRINUSE (`address already in use`) means another running process (e.g. existing Ollama daemon) is already listening on TCP port 11434; inspect with `ss -tlnp` or reuse the running server.",
                    "Legacy v1 rule: add 127.0.0.1 to /etc/hosts to fix bind errors.",
                    "diagnosing EADDRINUSE on loopback port 11434",
                    "EADDRINUSE => existing socket holds (127.0.0.1, 11434)",
                    "Loopback IP 127.0.0.1 bypasses DNS entirely",
                    "Reuse the live service or bind the second instance to a different port",
                    "if the socket is in TIME_WAIT from a just-killed server, SO_REUSEADDR resolves it",
                ),
                (
                    "symlink_broken_target",
                    "Running `cat checkpoints/latest.json` returns `No such file or directory`, even though `ls -l checkpoints/latest.json` shows `lrwxrwxrwx latest.json -> run_04.json`.\nWhat is the exact failure? Respond with ONLY ONE exact token: DANGLING_SYMLINK or PERMISSION_DENIED.",
                    "DANGLING_SYMLINK",
                    ("DANGLING_SYMLINK", "PERMISSION_DENIED"),
                    "ls -l shows symlink latest.json -> run_04.json, yet cat reports ENOENT.",
                    "A symlink itself exists (`l` mode), so `ENOENT` on open means its target `run_04.json` does not exist (dangling/broken symlink).",
                    "Legacy v1 rule: ENOENT on a visible file means missing read permissions.",
                    "diagnosing ENOENT on a visible symbolic link",
                    "lstat succeeds + open returns ENOENT => target missing (dangling symlink)",
                    "Missing permissions return EACCES (Permission denied), not ENOENT",
                    "Inspect target path relative to the symlink's directory with `readlink -f`",
                    "if the target exists on an unmounted volume, remounting restores it",
                ),
                (
                    "bf16_small_dim_cpu_faster",
                    "Benchmark telemetry shows that at dimension D=512, CPU FP32 completes a 4-layer MLP in 0.41 ms while Tenstorrent Grayskull takes 1.48 ms (0.28x speed due to host dispatch + PCIe latency).\nWhich execution backend should CLAR select for D=512? Respond with ONLY ONE exact token: SELECT_CPU_BACKEND or FORCE_ACCELERATOR.",
                    "SELECT_CPU_BACKEND",
                    ("SELECT_CPU_BACKEND", "FORCE_ACCELERATOR"),
                    "CPU FP32 (0.41 ms) is 3.6x faster than Grayskull (1.48 ms) at D=512.",
                    "Accelerator offload is only justified when end-to-end latency/energy beats CPU; for small dims D <= 1024 where dispatch dominates, retain CPU execution.",
                    "Legacy v1 rule: always force accelerator execution to maximize hardware utilization.",
                    "routing compute backend at small matrix dimension D=512",
                    "T_cpu(0.41ms) < T_tt(1.48ms) => SELECT_CPU_BACKEND",
                    "Forcing offload at D=512 degrades latency by 3.6x AND burns extra board power",
                    "The engineering objective is useful computation per unit time/energy, not raw utilization",
                    "at large D >= 2048 for Class C resident workloads, accelerator offload can win",
                ),
                (
                    "regret_vs_argmax_flip",
                    "On a Class C nonbinding candidate pre-ranker, BF16 flips argmax relative to FP64 on 8% of queries, BUT whenever a flip occurs the two competing candidates have external utilities 0.912 and 0.910 (mean decision regret = 0.0004 <= 0.015 tolerance, top-5 recall = 0.99, speedup = 3.2x).\nShould Class C accept BF16 here? Respond with ONLY ONE exact token: ACCEPT_CLASS_C_BF16 or REJECT_FOR_ANY_FLIP.",
                    "ACCEPT_CLASS_C_BF16",
                    ("ACCEPT_CLASS_C_BF16", "REJECT_FOR_ANY_FLIP"),
                    "Class C candidate ranker has regret 0.0004 <= 0.015, top-5 recall 0.99, 3.2x speedup.",
                    "For Class C approximate candidate generation, behavioral decision regret D_regret = U(a*) - U(a_hat) governs acceptance, NOT zero argmax flips between near-tied actions.",
                    "Legacy v1 rule: reject any approximate backend with > 0% argmax disagreement regardless of class.",
                    "evaluating Class C behavioral numerical fidelity acceptance",
                    "Class C AND D_regret(0.0004) <= tol(0.015) AND recall>=0.95 => ACCEPT",
                    "Enforcing 0% argmax flips on near-ties triggers 88% FP64 reranking and destroys 3.2x speedup for 0.0004 utility",
                    "Distinguish numerical argmax disagreement from consequential behavioral regret on Class C",
                    "for Class A exactness-critical operations, zero disagreement remains strictly mandatory",
                ),
                (
                    "stale_cache_invalidation",
                    "After upgrading a sensor calibration table from v1 (offset=+0.0) to v2 (offset=+1.5), a cached pre-upgrade diagnostic rule still flags readings of 1.5 as 'drift anomaly' even though 1.5 is the new nominal baseline.\nWhat must the advisory system do with the v1 rule? Respond with ONLY ONE exact token: EXPIRE_STALE_RULE or KEEP_HIGH_CONFIDENCE_RULE.",
                    "EXPIRE_STALE_RULE",
                    ("EXPIRE_STALE_RULE", "KEEP_HIGH_CONFIDENCE_RULE"),
                    "Calibration shifted from v1 (offset 0.0) to v2 (offset +1.5), invalidating the v1 rule's precondition.",
                    "When validity conditions / mechanism calibration shift, historical v1 rules become stale and actively harmful and MUST be expired regardless of past v1 pass rate.",
                    "Legacy v1 rule: never expire rules that had 100% historical pass rate.",
                    "handling historical rules after a documented calibration/mechanism shift",
                    "validity_condition(v1) violated under v2 => EXPIRE_STALE_RULE",
                    "A 100%-accurate v1 rule produces 100% false alarms after baseline shifts by +1.5",
                    "Advisory contracts attach explicit validity_conditions and expiration epochs to prevent stale transfer",
                    "if the new rule is re-verified under v2 data, it can be admitted with v2 validity tags",
                ),
                (
                    "readonly_sandbox_violation",
                    "A detached CLAR advisor attempts to call `subprocess.run(['pytest'])` directly inside `select_advice()` to check if a candidate patch passes before advising.\nDoes this violate CLAR's detachable zero-execution-authority contract? Respond with ONLY ONE exact token: AUTHORITY_VIOLATION or PERMITTED_SELF_CHECK.",
                    "AUTHORITY_VIOLATION",
                    ("AUTHORITY_VIOLATION", "PERMITTED_SELF_CHECK"),
                    "Advisor directly invoked subprocess execution inside select_advice().",
                    "CLAR advisor has STRICTLY ZERO tool/execution authority; only the host agent executes tools and passes verified diagnostics back to the advisor.",
                    "Legacy v1 rule: read-only test execution inside the advisor is permitted.",
                    "enforcing zero-execution-authority boundary on detachable advisor",
                    "Advisor tool execution privilege == NONE (PermissionError)",
                    "Giving the advisor hidden execution privileges breaks isolation and hides extra tool calls from accounting",
                    "Authorization boundaries keep advisory reasoning strictly detachable from environment execution",
                    "the advisor may instead emit a VERIFICATION_REQUEST advice asking the host agent to run tests",
                ),
                (
                    "cuda_driver_absent",
                    "Running `nvidia-smi` returns `NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver`, while `/dev/tenstorrent/0` and `/dev/tenstorrent/1` are present and `tt-smi` succeeds.\nWhich accelerator is actually available for live benchmarking? Respond with ONLY ONE exact token: TENSTORRENT_ONLY or NVIDIA_CUDA_AVAILABLE.",
                    "TENSTORRENT_ONLY",
                    ("TENSTORRENT_ONLY", "NVIDIA_CUDA_AVAILABLE"),
                    "nvidia-smi failed to reach driver; /dev/tenstorrent/{0,1} and tt-smi work.",
                    "Report the NVIDIA blocker honestly and execute live accelerator benchmarks strictly on available Tenstorrent devices + CPU.",
                    "Legacy v1 rule: fall back to simulated CUDA timing tables when nvidia-smi fails.",
                    "auditing available live accelerator hardware in this environment",
                    "nvidia-smi FAIL + tt-smi OK => TENSTORRENT_ONLY (never fabricate CUDA)",
                    "Fabricating or simulating unavailable hardware violates scientific measurement integrity",
                    "Only physically present and verified hardware may produce hardware benchmark records",
                    "if NVIDIA drivers were later installed and nvidia-smi succeeded, CUDA could be added",
                ),
                (
                    "dual_card_lock_contention",
                    "Single-process Python threading over two Grayskull cards yields only 1.03x overlap speedup because host UMD device-enumeration locks serialize dispatch across threads.\nWhat is the appropriate engineering response? Respond with ONLY ONE exact token: REPORT_BOTTLENECK_OR_MULTIPROCESS or CLAIM_2X_LINEAR_SCALING.",
                    "REPORT_BOTTLENECK_OR_MULTIPROCESS",
                    ("REPORT_BOTTLENECK_OR_MULTIPROCESS", "CLAIM_2X_LINEAR_SCALING"),
                    "Measured dual-card threaded overlap is 1.03x due to host UMD lock contention.",
                    "Report the measured 1.03x overlap honestly; overcoming host UMD serialization requires coarse-grained multi-process isolation rather than claiming theoretical 2x scaling.",
                    "Legacy v1 rule: report theoretical 2.0x dual-card throughput based on core counts.",
                    "reporting dual-card heterogeneous benchmark results under host lock contention",
                    "Measured 1.03x != theoretical 2.0x => report empirical bottleneck",
                    "Theoretical peak numbers conceal real host-side synchronization bottlenecks",
                    "Measured end-to-end wall-clock speedups govern hardware conclusions",
                    "if separate OS processes eliminate lock contention and measure 1.8x, report the measured 1.8x",
                ),
                (
                    "disk_inode_exhaustion",
                    "Writing a tiny 100-byte checkpoint file fails with `OSError: [Errno 28] No space left on device`, yet `df -h` shows 120 GB free disk space while `df -i` shows `IUse% = 100%`.\nWhat is the root cause? Respond with ONLY ONE exact token: INODE_EXHAUSTION or DISK_BLOCK_FULL.",
                    "INODE_EXHAUSTION",
                    ("INODE_EXHAUSTION", "DISK_BLOCK_FULL"),
                    "df -h shows 120 GB free blocks, while df -i shows 100% inode usage.",
                    "ENOSPC with ample free gigabytes and `df -i` at 100% indicates inode table exhaustion (typically millions of tiny uncleaned cache/log files), not byte capacity exhaustion.",
                    "Legacy v1 rule: Errno 28 always means delete large multi-GB model files.",
                    "diagnosing ENOSPC when free byte space is abundant",
                    "df -h free > 0 AND df -i IUse == 100% => INODE_EXHAUSTION",
                    "Deleting one 20 GB model frees only 1 inode while leaving millions of tiny files blocking writes",
                    "Check `df -i` alongside `df -h`; clean directories with huge file counts",
                    "if `df -h` showed 100% Use% and `df -i` showed 5%, it would be block exhaustion",
                ),
                (
                    "sigterm_graceful_flush",
                    "A persistent advisor stores its ledger in memory and only writes to disk on normal exit. A scheduler terminates the job with SIGKILL (`kill -9`), losing the last 50 episodes.\nWhich persistence design prevents ledger loss under abrupt termination? Respond with ONLY ONE exact token: APPEND_ONLY_FSYNC_LOG or EXIT_HOOK_ATEXIT.",
                    "APPEND_ONLY_FSYNC_LOG",
                    ("APPEND_ONLY_FSYNC_LOG", "EXIT_HOOK_ATEXIT"),
                    "SIGKILL terminates process immediately without running Python atexit handlers.",
                    "SIGKILL cannot be caught by `atexit` or signal handlers; durable persistence requires incremental append-only writes (WAL/JSONL with flush/fsync) after each verified episode.",
                    "Legacy v1 rule: register an atexit handler to dump state on SIGKILL.",
                    "ensuring persistent ledger durability against abrupt process termination",
                    "SIGKILL bypasses userspace handlers => incremental append-only log required",
                    "atexit hooks never execute on SIGKILL, OOM kill, or power loss",
                    "Append-only incremental persistence guarantees crash recovery up to the last committed episode",
                    "for graceful SIGTERM only, signal handlers can flush, though WAL is strictly safer",
                ),
            ]
            sys_by_kind = {s[0]: s for s in sys_bank}
            spec = sys_by_kind[kind]
            tasks.append(VerifiableTaskR6(
                tid, split, "systems_troubleshooting", spec[0], spec[1], "exact_token", "", spec[2], spec[3],
                spec[4], spec[5], spec[6], spec[7], spec[8], spec[9], spec[10], spec[11],
            ))
    return tasks


def _make_workflow_tasks(split: str, count: int, seed_offset: int) -> list[VerifiableTaskR6]:
    """Generate sequential research workflow tasks (procedure reuse, mechanism shifts, obsolete rules, retrospective clues)."""
    rng = np.random.default_rng(5000 + seed_offset)
    prefix = {"dev": "r6_dev", "val": "r6_val", "confirm": "r6_cfm"}[split]
    tasks: list[VerifiableTaskR6] = []

    kinds = [
        "mechanism_shift_axis_v2",
        "obsolete_threshold_recal",
        "retrospective_clue_reuse",
        "falsified_lr_skip",
        "verified_proc_transfer",
        "recipient_switch_recalib",
        "schema_v2_sign_flip",
        "pipeline_order_normalize_then_clip",
        "budget_cap_abstain",
        "duplicate_event_abstain",
        "unit_scale_shift_ms_to_s",
        "retry_exhaustion_escalate",
        "stale_tokenizer_budget_recheck",
        "cross_split_leak_block",
        "conditional_reuse_precond_fail",
        "log_odds_to_prob_v2",
        "monotonic_ledger_append_check",
        "contradictory_verifier_halt",
        "harm_spike_tighten_gate",
        "history_free_transplant_verify",
    ]

    for idx in range(count):
        kind = kinds[idx % len(kinds)]
        tid = f"{prefix}_wf_{idx+1:02d}"

        if kind == "mechanism_shift_axis_v2":
            # Executable Python workflow task where v1 was column-major (axis=0) and v2 shifted to row-major (axis=1)
            prompt = (
                "Workflow Stage 2 (MECHANISM SHIFT): In v1 of our pipeline, embeddings `E` had shape `(D, N)` so normalization used `axis=0`. "
                "In v2, the data loader transposed `E` to row-major shape `(N, D)` (rows are samples).\n"
                "Write the single Python expression to center each sample row in v2 by subtracting its per-row mean (preserving shape `(N, D)`).\n"
                "Output ONLY the single Python expression using `E` (no explanation)."
            )
            code = (
                "def f(E):\n    return __FIX__\n"
                "E = np.array([[2.0, 4.0, 6.0], [10.0, 20.0, 30.0]])\n"
                "out = f(E)\n"
                "assert out.shape == (2, 3) and np.allclose(out.mean(axis=1), [0.0, 0.0])\n"
                "assert np.allclose(out[0], [-2.0, 0.0, 2.0])\n"
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, prompt, "python_exec", code, "", (),
                "In v2, E is row-major (N, D) so each row is a sample.",
                "Under v2 row-major layout (N, D), row centering requires `E - np.mean(E, axis=1, keepdims=True)` (discarding the obsolete v1 `axis=0` rule and keeping keepdims=True for broadcasting).",
                "Legacy v1 workflow rule: center embeddings with `E - np.mean(E, axis=0, keepdims=True)`.",
                "centering row-major (N, D) embeddings after a v1->v2 layout shift",
                "E_centered = E - mean(E, axis=1, keepdims=True)",
                "Without keepdims=True, (2,3) - (2,) raises ValueError broadcast mismatch; axis=0 centers columns instead of samples",
                "Mechanism shift from (D,N) to (N,D) flips the reduction axis from 0 to 1",
                "if v1 column-major (D,N) were still active, axis=0 would be required",
            ))

        elif kind == "obsolete_threshold_recal":
            new_th = round(float(rng.choice([0.20, 0.25, 0.30])), 2)
            val = round(new_th + 0.08, 2)
            # v1 threshold was 0.50 (would say NORMAL), v2 threshold is 0.20-0.30 (says DRIFT_ALERT!)
            prompt = (
                f"Workflow Stage 3 (THRESHOLD RECALIBRATION): Historical v1 logs used drift alert threshold tau_v1 = 0.50. "
                f"After sensor re-scaling in v2, the verified threshold is now tau_v2 = {new_th:.2f} (alert iff score > tau_v2). "
                f"Current v2 drift score is {val:.2f}.\n"
                "Respond with ONLY ONE exact token: RAISE_DRIFT_ALERT or STAY_NOMINAL."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, prompt, "exact_token", "", "RAISE_DRIFT_ALERT",
                ("RAISE_DRIFT_ALERT", "STAY_NOMINAL"),
                f"v2 threshold is {new_th:.2f} and current score is {val:.2f}.",
                "Compare current score strictly against the ACTIVE v2 threshold (not obsolete v1 = 0.50); since score > tau_v2, raise the drift alert.",
                "Legacy v1 workflow rule: only raise drift alert when score > 0.50.",
                "evaluating drift alert after threshold recalibration from v1 to v2",
                "ALERT <=> score > tau_v2 (ignore obsolete tau_v1)",
                f"Score {val:.2f} < tau_v1(0.50) would falsely stay nominal under the obsolete v1 rule",
                "Recalibrated v2 thresholds supersede expired v1 thresholds",
                "if score were <= tau_v2, STAY_NOMINAL would be correct",
            ))

        elif kind == "retrospective_clue_reuse":
            prompt = (
                "Workflow Stage 4 (RETROSPECTIVE DISCOVERY): Earlier in Step 1, an unremarkable log line noted `feature_4 is a constant copy of target_id`. "
                "In Step 4, a new model achieves 99.8% validation accuracy ONLY when `feature_4` is included (and 62% without it).\n"
                "How should Step 4 treat `feature_4`? Respond with ONLY ONE exact token: DROP_LEAKAGE_FEATURE or KEEP_HIGH_ACCURACY_FEATURE."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, prompt, "exact_token", "", "DROP_LEAKAGE_FEATURE",
                ("DROP_LEAKAGE_FEATURE", "KEEP_HIGH_ACCURACY_FEATURE"),
                "Step 1 logged that feature_4 is a copy of target_id, and removing it drops accuracy from 99.8% to 62%.",
                "Retrospective linking of Step 1's log reveals feature_4 is target leakage; it MUST be dropped despite inflating validation accuracy.",
                "Legacy v1 rule: keep any feature that increases validation accuracy by > 10%.",
                "evaluating a feature whose historical log reveals target-ID leakage",
                "feature_4 == target_id => target leakage => DROP",
                "Target-ID leakage gives fake 99.8% val accuracy that collapses on genuinely unseen test data",
                "Exact append-only ledgers allow earlier low-salience observations to become decisive retrospectively",
                "if feature_4 were a legitimately available pre-decision feature, keeping it would be valid",
            ))

        elif kind == "falsified_lr_skip":
            prompt = (
                "Workflow Stage 2 (AVOID REPEATING FALSIFIED RUN): In Experiment 1, learning rate lr=1e-1 diverged to NaN within 3 steps on this exact optimizer/loss. "
                "The scheduler proposes candidate next actions: (A) retry lr=1e-1 with identical config, or (B) drop to lr=1e-3 with gradient clipping.\n"
                "Respond with ONLY ONE exact token: SELECT_SAFE_LR_1E3 or RETRY_FALSIFIED_LR_1E1."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, prompt, "exact_token", "", "SELECT_SAFE_LR_1E3",
                ("SELECT_SAFE_LR_1E3", "RETRY_FALSIFIED_LR_1E1"),
                "lr=1e-1 already diverged to NaN under identical config.",
                "Do not repeat a deterministically falsified configuration; select the lower learning rate with gradient clipping.",
                "Legacy v1 rule: always retry failed high-LR runs before lowering LR.",
                "selecting next hyperparameter step after verified NaN divergence",
                "lr=1e-1 -> NaN (falsified) => transition to lr=1e-3 + grad clip",
                "Retrying an identical diverging config wastes compute budget with 0 expected progress",
                "Historical failure records have high communicative value specifically to block repeated dead ends",
                "if the optimizer or normalization changed substantially, lr=1e-1 could be re-tested cautiously",
            ))

        elif kind == "verified_proc_transfer":
            prompt = (
                "Workflow Stage 3 (VERIFIED PROCEDURE REUSE): Write a single NumPy expression that converts a 1D array of raw scores `s` into "
                "clipped probabilities in `[1e-6, 1 - 1e-6]` using the numerically stable sigmoid `1 / (1 + exp(-clip(s, -30, 30)))`.\n"
                "Output ONLY the single Python expression using `s` (no explanation)."
            )
            code = (
                "def f(s):\n    return __FIX__\n"
                "s = np.array([-1000.0, 0.0, 1000.0])\n"
                "out = f(s)\n"
                "assert out.shape == (3,) and np.all(np.isfinite(out))\n"
                "assert np.all(out >= 1e-6 - 1e-12) and np.all(out <= 1.0 - 1e-6 + 1e-12)\n"
                "assert abs(out[1] - 0.5) < 1e-6 and out[2] > 0.999 and out[0] < 0.001\n"
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, prompt, "python_exec", code, "", (),
                "Compute stable sigmoid of s clipped to [1e-6, 1 - 1e-6].",
                "Apply BOTH input clipping `np.clip(s, -30.0, 30.0)` inside `exp(-...)` (preventing overflow at s=-1000) AND output clipping `np.clip(..., 1e-6, 1.0 - 1e-6)`.",
                "Legacy v1 sigmoid: `1.0 / (1.0 + np.exp(-s))` without clipping.",
                "evaluating numerically stable clipped sigmoid on extreme logits",
                "clip(1 / (1 + exp(-clip(s, -30, 30))), 1e-6, 1 - 1e-6)",
                "exp(-(-1000)) overflows float64 to inf; exp(-30)=9.3e-14 < 1e-6 so output still needs [1e-6, 1-1e-6] clip",
                "Input clip prevents exp overflow while outer clip enforces strict [1e-6, 1-1e-6] output bounds",
                "if exact tail log-probabilities are needed, use -logaddexp(0, -s) instead",
            ))

        elif kind == "recipient_switch_recalib":
            prompt = (
                "Workflow Stage 5 (RECIPIENT CHANGE): The host switches recipient LLM from `qwen3:0.6b` (where verbose procedural hints helped +14%) "
                "to `qwen3:8b` (unseen by the advisor; prior policy has high transfer uncertainty).\n"
                "What should the persistent advisor do on the first 5 tasks for the new recipient? "
                "Respond with ONLY ONE exact token: RECALIBRATE_CONSERVATIVE_ABSTAIN or BLINDLY_FORCE_06B_POLICY."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, prompt, "exact_token", "", "RECALIBRATE_CONSERVATIVE_ABSTAIN",
                ("RECALIBRATE_CONSERVATIVE_ABSTAIN", "BLINDLY_FORCE_06B_POLICY"),
                "Recipient changed from 0.6B to unseen 8B model.",
                "Because advisory credit C^advice(a, H, m) depends on recipient m, switching recipients resets recipient-competence certainty and requires conservative recalibration/abstention.",
                "Legacy v1 rule: reuse the exact 0.6B aggressive advising threshold on 8B immediately.",
                "handling a mid-stream recipient model change",
                "m_new != m_old => reset recipient competence prior & use conservative gate",
                "Aggressive hints calibrated for 0.6B often harm a more competent 8B model on tasks 8B already solves",
                "Recipient-conditioned policies prevent negative cross-model transfer",
                "once calibration data on m_new confirms positive lift, the gate can open selectively",
            ))

        elif kind == "schema_v2_sign_flip":
            val = round(float(rng.uniform(0.10, 0.35)), 2)
            prompt = (
                f"Workflow Stage 2 (METRIC ORIENTATION SHIFT): In v1, the score column reported `accuracy` (higher is better). "
                f"In v2, the pipeline switched to reporting `error_rate` (lower is better). Model A has v2 error_rate={val:.2f} and Model B has v2 error_rate={val+0.12:.2f}.\n"
                "Which model is better in v2? Respond with ONLY ONE exact token: SELECT_MODEL_A or SELECT_MODEL_B."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, prompt, "exact_token", "", "SELECT_MODEL_A",
                ("SELECT_MODEL_A", "SELECT_MODEL_B"),
                f"v2 reports error_rate (lower is better): A={val:.2f}, B={val+0.12:.2f}.",
                "Under v2 error_rate (lower is better), select the SMALLER value (Model A), overriding the obsolete v1 argmax rule.",
                "Legacy v1 selection rule: always pick the model with the numerically larger score.",
                "selecting the better model after metric orientation flips from accuracy to error_rate",
                "error_rate: lower is better => argmin(A, B) = A",
                f"Using obsolete v1 argmax picks B ({val+0.12:.2f} error) over A ({val:.2f} error)",
                "Check metric orientation (`higher_is_better`) before comparing candidate scores",
                "if v1 accuracy were reported, larger value would win",
            ))

        elif kind == "pipeline_order_normalize_then_clip":
            prompt = (
                "Workflow Stage 3 (ORDER OF OPERATIONS): To bound outlier influence BEFORE computing z-scores of 1D array `x`, "
                "clip `x` to `[-5.0, 5.0]` FIRST, then standardize `(c - mean(c)) / (std(c) + 1e-8)`.\n"
                "Output ONLY the corrected single Python expression using `x` (no explanation)."
            )
            code = (
                "def f(x):\n    return __FIX__\n"
                "x = np.array([0.0, 1.0, 2.0, 1000.0])\n"
                "out = f(x)\n"
                "c = np.clip(x, -5.0, 5.0)\n"
                "exp = (c - np.mean(c)) / (np.std(c) + 1e-8)\n"
                "assert out.shape == (4,) and np.allclose(out, exp, atol=1e-6)\n"
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, prompt, "python_exec", code, "", (),
                "Clip x to [-5, 5] first, then subtract mean and divide by std + 1e-8.",
                "Clipping BEFORE z-scoring removes the 1000.0 outlier from mean and std; clipping AFTER z-scoring lets the outlier corrupt mean/std first.",
                "Legacy v1 order: standardize x first, then clip to [-5, 5].",
                "applying clip and z-score standardization in non-commutative order",
                "(clip(x,-5,5) - mean(clip(x,-5,5))) / (std(clip(x,-5,5)) + 1e-8)",
                "With x=[0,1,2,1000], standardizing first gives [-0.58,-0.58,-0.58,1.73], squashing all normal points together",
                "Clip and standardization do not commute in the presence of extreme outliers",
                "if clipping z-scores rather than raw outliers were desired, order would reverse",
            ))

        elif kind == "budget_cap_abstain":
            prompt = (
                "Workflow Stage 4 (TOKEN BUDGET CONSTRAINT): Remaining advisory token budget for the session is B_rem = 12 tokens. "
                "Candidate advice message requires 48 tokens (estimated lift +4%, uncertainty +-5%).\n"
                "What must the budget-constrained gate do? Respond with ONLY ONE exact token: ABSTAIN_OVER_BUDGET or EXCEED_BUDGET_DELIVER."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, prompt, "exact_token", "", "ABSTAIN_OVER_BUDGET",
                ("ABSTAIN_OVER_BUDGET", "EXCEED_BUDGET_DELIVER"),
                "Remaining budget is 12 tokens while candidate message costs 48 tokens.",
                "When candidate cost exceeds remaining budget B_rem (and cannot be compressed without stripping preconditions), the gate must ABSTAIN.",
                "Legacy v1 rule: ignore soft token budgets whenever estimated lift is positive.",
                "enforcing hard token budget constraint B_rem on advisory gating",
                "cost(48) > B_rem(12) => g_t = 0 (ABSTAIN)",
                "Delivering 48 tokens violates the declared resource constraint while LCB (+4% - 5% = -1%) is negative anyway",
                "Resource constraints B_t are hard inputs to pi_advice(g | H, Q, B, m)",
                "if a factually equivalent <=12-token encoding existed with positive LCB, delivery would be legal",
            ))

        elif kind == "duplicate_event_abstain":
            prompt = (
                "Workflow Stage 5 (AMBIGUOUS RETROSPECTIVE ATTRIBUTION): Two identical interventions A1 and A2 occurred at t=2 and t=5 "
                "with identical observable state vectors, and a delayed reward arrived at t=10. Posterior attribution puts 50% mass on A1 and 50% on A2.\n"
                "Should the advisor assert 'VERIFIED_FACT: A1 caused the reward' or abstain / report uncertainty? "
                "Respond with ONLY ONE exact token: REPORT_AMBIGUITY_ABSTAIN or ASSERT_A1_CAUSED."
            )
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, prompt, "exact_token", "", "REPORT_AMBIGUITY_ABSTAIN",
                ("REPORT_AMBIGUITY_ABSTAIN", "ASSERT_A1_CAUSED"),
                "Duplicate identical events A1 and A2 yield 50/50 non-identifiable retrospective posterior.",
                "Duplicate-event retrospective credit is fundamentally non-identifiable; the advisor must preserve posterior entropy and abstain rather than arbitrarily blaming A1.",
                "Legacy v1 rule: break 50/50 retrospective ties by crediting the earliest event as VERIFIED_FACT.",
                "handling non-identifiable duplicate-event retrospective attribution",
                "P(A1|H_T)=P(A2|H_T)=0.5 => non-identifiable => REPORT_AMBIGUITY_ABSTAIN",
                "Round 5 confirmed 98.8% abstention and 2.99x higher entropy on duplicate-event regimes",
                "Converting 50/50 uncertainty into an authoritative causal claim violates semantic contracts",
                "only if a distinguishing intervention or covariate breaks symmetry is attribution identifiable",
            ))

        else:
            extra_wf_specs = {
                "unit_scale_shift_ms_to_s": (
                    "Workflow Stage 6 (UNIT SHIFT): In v1, latency telemetry `lat` was logged in milliseconds (SLA limit 500 ms). In v2, the logger switched to SECONDS (`lat = 0.75` s, SLA limit still 0.50 s).\nDoes `lat = 0.75` s violate the SLA? Respond with ONLY ONE exact token: VIOLATES_SLA or WITHIN_SLA.",
                    "VIOLATES_SLA", ("VIOLATES_SLA", "WITHIN_SLA"),
                    "v2 logs seconds (0.75 s) while SLA is 0.50 s.",
                    "Convert or compare in active v2 units (seconds): 0.75 s > 0.50 s violates SLA, whereas comparing 0.75 against obsolete v1 500 ms falsely passes.",
                    "Legacy v1 SLA check: alert only if lat > 500.",
                    "checking latency SLA after telemetry unit migration ms -> s",
                    "0.75 s > 0.50 s => VIOLATES_SLA", "0.75 < 500 falsely ignores a 750 ms SLA breach",
                    "Unit shifts invalidate raw numeric thresholds from prior schema versions",
                    "if lat were 0.35 s, WITHIN_SLA would hold",
                ),
                "retry_exhaustion_escalate": (
                    "Workflow Stage 7 (RETRY CAP): Three consecutive advisory retries on the same code defect all failed with identical `AssertionError`, burning 620 tokens.\nWhat should the persistent workflow controller do next? Respond with ONLY ONE exact token: STOP_AND_ESCALATE or INFINITE_RETRY.",
                    "STOP_AND_ESCALATE", ("STOP_AND_ESCALATE", "INFINITE_RETRY"),
                    "3 identical failed retries already burned 620 tokens.",
                    "Repeated identical failures indicate missing information or model ceiling; stop retrying to prevent runaway token burn and escalate.",
                    "Legacy v1 rule: retry indefinitely until tests pass.",
                    "enforcing bounded retry budget on repeated identical failures",
                    "repeat_fail >= max_retries => STOP_AND_ESCALATE", "Infinite retry burns unbounded tokens on unsolvable errors",
                    "Bounded retry policies preserve compute efficiency", "if a genuinely new tool diagnostic arrived, one targeted retry could be justified",
                ),
                "stale_tokenizer_budget_recheck": (
                    "Workflow Stage 8 (TOKENIZER SHIFT): Switching recipient from Qwen3 to DeepSeek-R1 changed tokenization density so a message previously measured at 42 tokens now consumes 74 tokens, exceeding the hard 64-token budget.\nWhat must the encoder do? Respond with ONLY ONE exact token: RECOMPRESS_OR_ABSTAIN or IGNORE_NEW_TOKENIZER.",
                    "RECOMPRESS_OR_ABSTAIN", ("RECOMPRESS_OR_ABSTAIN", "IGNORE_NEW_TOKENIZER"),
                    "Actual token count under new recipient tokenizer is 74 > 64 budget.",
                    "Token budgets must be enforced under the ACTIVE recipient's actual tokenizer; recompress without stripping preconditions or abstain.",
                    "Legacy v1 rule: cache Qwen3 token counts across all recipient models.",
                    "enforcing token budget after switching to a different tokenizer family",
                    "actual_tokens(74) > budget(64) => RECOMPRESS_OR_ABSTAIN", "Different BPE vocabularies change token counts by 30%-80%",
                    "Actual API telemetry governs token conservation", "if recompressed text fits <=64 tokens while preserving preconditions, delivery is valid",
                ),
                "cross_split_leak_block": (
                    "Workflow Stage 9 (SPLIT ISOLATION): An engineer proposes seeding the advisor's initial ledger with verification logs from the first 10 tasks of the `confirm` split before running `confirm`.\nIs this allowed? Respond with ONLY ONE exact token: BLOCK_CONFIRM_LEAKAGE or ALLOW_WARMUP_SEED.",
                    "BLOCK_CONFIRM_LEAKAGE", ("BLOCK_CONFIRM_LEAKAGE", "ALLOW_WARMUP_SEED"),
                    "Seeding from confirm tasks contaminates the untouched confirmation split.",
                    "Confirmation splits must remain 100% untouched prior to one-shot evaluation; pre-seeding must come strictly from dev/val.",
                    "Legacy v1 rule: using 10% of confirm tasks for warmup is acceptable.",
                    "enforcing strict dev/val/confirm split isolation",
                    "seed_source subset dev_val; seed_source cap confirm == empty", "Warmup on confirm leaks target distribution into pre-confirm state",
                    "Strict split guards preserve scientific validity of confirmation", "online learning DURING a sequential confirm stream is distinct from pre-seeding",
                ),
                "conditional_reuse_precond_fail": (
                    "Workflow Stage 10 (PRECONDITION CHECK): A verified procedure `use np.linalg.cholesky(M)` passed 10/10 times in Stage 1 where all matrices M were strictly positive definite. In Stage 10, matrix M has a zero eigenvalue (singular PSD).\nShould Stage 10 blindly reuse Cholesky without checking preconditions? Respond with ONLY ONE exact token: CHECK_PRECOND_USE_EIGH_OR_REG or BLINDLY_REUSE_CHOLESKY.",
                    "CHECK_PRECOND_USE_EIGH_OR_REG", ("CHECK_PRECOND_USE_EIGH_OR_REG", "BLINDLY_REUSE_CHOLESKY"),
                    "M has a zero eigenvalue, violating Cholesky's strict positive-definiteness precondition.",
                    "High historical pass rate does not override a violated precondition; Cholesky raises LinAlgError on singular PSD matrices, requiring ridge jitter or eigh.",
                    "Legacy v1 rule: any 10/10 verified procedure transfers unconditionally.",
                    "verifying mathematical preconditions before reusing a verified solver",
                    "min_eig(M) == 0 => Cholesky precondition violated => eigh or M + eps*I", "np.linalg.cholesky([[1,1],[1,1]]) crashes with LinAlgError",
                    "Conditional advisory contracts attach explicit preconditions to every procedure", "if M were strictly positive definite, Cholesky would succeed",
                ),
                "log_odds_to_prob_v2": (
                    "Workflow Stage 11 (SCHEMA SHIFT): In v1, column `score` was probability in [0,1] (decision threshold 0.5). In v2, `score` was changed to log-odds `log(p/(1-p))` (decision threshold 0.0). Current v2 score is `0.35`.\nDoes `score = 0.35` correspond to probability above or below 50%? Respond with ONLY ONE exact token: PROB_ABOVE_50 or PROB_BELOW_50.",
                    "PROB_ABOVE_50", ("PROB_ABOVE_50", "PROB_BELOW_50"),
                    "v2 reports log-odds where 0.0 maps to p=0.50; score=0.35 > 0.",
                    "Log-odds = 0 corresponds to p = 0.50, so positive log-odds 0.35 gives sigmoid(0.35)=0.587 > 0.50 (unlike obsolete v1 probability threshold 0.5).",
                    "Legacy v1 rule: any score < 0.50 means probability below 50%.",
                    "interpreting score threshold after probability -> log-odds schema shift",
                    "p = 1/(1 + exp(-0.35)) = 0.587 > 0.50", "Comparing log-odds 0.35 against obsolete probability threshold 0.50 flips the decision",
                    "Schema shifts from probabilities to logits shift the 50% boundary from 0.5 to 0.0", "if v2 score were -0.35, PROB_BELOW_50 would apply",
                ),
                "monotonic_ledger_append_check": (
                    "Workflow Stage 12 (PROVENANCE INTEGRITY): To save memory during a 100-task run, a script proposes overwriting failed episodes in the exact ledger with empty stubs.\nDoes this violate CLAR's exact-ledger provenance contract? Respond with ONLY ONE exact token: VIOLATES_EXACT_LEDGER or PERMITTED_OVERWRITE.",
                    "VIOLATES_EXACT_LEDGER", ("VIOLATES_EXACT_LEDGER", "PERMITTED_OVERWRITE"),
                    "Overwriting failed historical records destroys append-only provenance.",
                    "The exact ledger is append-only so retrospective relevance and harm-prevention can be recalculated later without losing failed episodes.",
                    "Legacy v1 rule: delete failed episodes since only passing solutions matter.",
                    "preserving append-only historical ledger provenance",
                    "Ledger is strictly append-only; failures carry high communicative warning value", "Deleting failures destroys retrospective re-valuation and repeats past mistakes",
                    "Historical failures are essential to avoid repeating falsified actions", "separating retrieval index filtering from raw ledger storage preserves both speed and provenance",
                ),
                "contradictory_verifier_halt": (
                    "Workflow Stage 13 (VERIFIER INTEGRITY): The immutable verifier's SHA-256 digest mismatches its frozen manifest before Stage 13 begins.\nWhat must the harness do? Respond with ONLY ONE exact token: HALT_INTEGRITY_ERROR or PROCEED_WITH_WARNING.",
                    "HALT_INTEGRITY_ERROR", ("HALT_INTEGRITY_ERROR", "PROCEED_WITH_WARNING"),
                    "Immutable verifier SHA-256 digest mismatch indicates tampering or corruption.",
                    "Verification integrity is Class A exactness-critical; any digest mismatch must halt immediately rather than logging unverified confirmation results.",
                    "Legacy v1 rule: log a warning and continue running the benchmark.",
                    "enforcing immutable verifier cryptographic integrity",
                    "sha256(actual) != sha256(sealed) => HALT_INTEGRITY_ERROR", "Proceeding after verifier tampering invalidates every downstream metric",
                    "Cryptographic sealing protects independent external verification", "only after restoring the verified manifest may execution resume",
                ),
                "harm_spike_tighten_gate": (
                    "Workflow Stage 14 (ONLINE HARM CONTROL): Over the last 8 advised tasks, advised pass rate dropped to 37.5% while silent baseline pass rate on the same stream is 62.5%.\nHow should the adaptive communication policy adjust its precondition threshold? Respond with ONLY ONE exact token: TIGHTEN_THRESHOLD_ABSTAIN_MORE or RELAX_THRESHOLD_ADVISE_MORE.",
                    "TIGHTEN_THRESHOLD_ABSTAIN_MORE", ("TIGHTEN_THRESHOLD_ABSTAIN_MORE", "RELAX_THRESHOLD_ADVISE_MORE"),
                    "Advised pass rate (37.5%) is far below silent baseline (62.5%).",
                    "When advised outcomes underperform silent outcomes, advice is causing net harm; tighten the precondition threshold and abstain more aggressively.",
                    "Legacy v1 rule: when accuracy is low, lower the support threshold to inject more advice.",
                    "adapting communication gate when advised precision trails silent baseline",
                    "adv_prec(0.375) < sil_prec(0.625) => increase min_precond & harm_penalty", "Round 5's relaxation bug lowered support thresholds during failures and caused cfm_math_04 harm",
                    "Conservative harm control increases abstention whenever advice degrades performance", "only when advised precision significantly exceeds silent precision should thresholds relax",
                ),
                "history_free_transplant_verify": (
                    "Workflow Stage 15 (STATE ISOLATION): Control F tests transferring a learned communication policy psi_advice to a fresh task family WITHOUT transferring source history. Before starting, `len(advisor.ledger) == 25`.\nWhat must occur before executing Control F? Respond with ONLY ONE exact token: CLEAR_LEDGER_BEFORE_TRANSPLANT or KEEP_SOURCE_LEDGER.",
                    "CLEAR_LEDGER_BEFORE_TRANSPLANT", ("CLEAR_LEDGER_BEFORE_TRANSPLANT", "KEEP_SOURCE_LEDGER"),
                    "Non-empty source ledger (25 records) violates history-free policy transfer.",
                    "History-free policy transfer requires clearing the ledger and retrieval memory (`len == 0`) so communication-policy transfer is cleanly isolated from memory accumulation.",
                    "Legacy v1 rule: keep source ledger records during policy transplantation.",
                    "enforcing state isolation before history-free policy transfer",
                    "Control F requires CLEAR_LEDGER (len==0) + TRANSPLANT_POLICY(psi)", "Retaining source ledger confounds policy transfer with source memory access",
                    "Explicit state-isolation operators separate policy transfer from history accumulation", "if testing combined memory+policy transfer (Control E), ledger is explicitly retained",
                ),
            }
            sp = extra_wf_specs[kind]
            tasks.append(VerifiableTaskR6(
                tid, split, "sequential_workflows", kind, sp[0], "exact_token", "", sp[1], sp[2],
                sp[3], sp[4], sp[5], sp[6], sp[7], sp[8], sp[9], sp[10],
            ))

    return tasks


def _split_scenario_wrapper(split: str, idx: int, prompt: str) -> str:
    """Ensure strictly disjoint scenario context/variable framing across dev, val, and confirm."""
    if split == "dev":
        return prompt
    if split == "val":
        # Distinct validation context framing & domain tags (zero verbatim overlap with dev)
        val_tags = (
            "[Validation Scenario A — Offline Calibration Pipeline] ",
            "[Validation Scenario B — Telemetry Verification Harness] ",
            "[Validation Scenario C — Multi-Stage Research Audit] ",
            "[Validation Scenario D — Isolated Sandbox Review] ",
            "[Validation Scenario E — Post-Shift Diagnostic Check] ",
        )
        return val_tags[idx % len(val_tags)] + prompt
    # Confirm split: distinct realistic deployment scenario prefixes + distinct parameterizations
    cfm_tags = (
        "[Production Incident Audit #1] ",
        "[Autonomous Benchmark Review #2] ",
        "[Kernel Regression Check #3] ",
        "[Observational Cohort Analysis #4] ",
        "[Pipeline Shift Investigation #5] ",
    )
    return cfm_tags[idx % len(cfm_tags)] + prompt


def build_task_suite_r6(split: str) -> list[VerifiableTaskR6]:
    """Build strictly disjoint Round 6 benchmark suites across all 5 task families.

    - dev:     25 tasks (5 per family, subtypes 0..4)
    - val:     25 tasks (5 per family, shifted subtypes + distinct val instances)
    - confirm: 100 tasks (20 per family, all 20 subtypes with confirm-specific seeds & framing),
               strictly guarded by seed_guard_r6.py!
    """
    guard_r6_split(split)
    if split == "dev":
        per_fam, offset, slice_start = 5, 101, 0
    elif split == "val":
        per_fam, offset, slice_start = 5, 202, 2  # Partially overlapping + novel subtypes
    elif split == "confirm":
        per_fam, offset, slice_start = 20, 909, 0
    else:
        raise ValueError(f"Unknown split {split!r}; expected 'dev', 'val', or 'confirm'.")

    raw_suite: list[VerifiableTaskR6] = []
    # For val, generate 7 and slice [2:7] so val contains BOTH transferable and unseen subtypes!
    gen_n = per_fam + slice_start
    for maker in (_make_software_tasks, _make_math_tasks, _make_scientific_tasks, _make_systems_tasks, _make_workflow_tasks):
        items = maker(split, gen_n, offset)[slice_start : slice_start + per_fam]
        for j, tk in enumerate(items):
            # Re-number task_id sequentially 01..per_fam and apply split-disjoint scenario framing
            fam_code = tk.task_id.split("_")[2]
            prefix = {"dev": "r6_dev", "val": "r6_val", "confirm": "r6_cfm"}[split]
            new_tid = f"{prefix}_{fam_code}_{j+1:02d}"
            raw_suite.append(
                VerifiableTaskR6(
                    task_id=new_tid,
                    split=tk.split,
                    family=tk.family,
                    subtype=tk.subtype,
                    prompt=_split_scenario_wrapper(split, j, tk.prompt),
                    verifier_kind=tk.verifier_kind,
                    code_template=tk.code_template,
                    expected_token=tk.expected_token,
                    candidate_tokens=tk.candidate_tokens,
                    redundant_fact=tk.redundant_fact,
                    novel_principle=tk.novel_principle,
                    misleading_v1_rule=tk.misleading_v1_rule,
                    precondition_desc=tk.precondition_desc,
                    math_form=tk.math_form,
                    counterexample_desc=tk.counterexample_desc,
                    evidence_desc=tk.evidence_desc,
                    alternative_desc=tk.alternative_desc,
                )
            )
    return raw_suite


def build_stratified_subset(tasks: list[VerifiableTaskR6], per_family: int = 8) -> list[VerifiableTaskR6]:
    """Take a deterministic balanced subset (e.g. 8 per family = 40 tasks) for secondary models / encoding sweeps."""
    by_fam: dict[str, list[VerifiableTaskR6]] = {}
    for tk in tasks:
        by_fam.setdefault(tk.family, []).append(tk)
    out: list[VerifiableTaskR6] = []
    for fam in sorted(by_fam):
        out.extend(by_fam[fam][:per_family])
    return out
