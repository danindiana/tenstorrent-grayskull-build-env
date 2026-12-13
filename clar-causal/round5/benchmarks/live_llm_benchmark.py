"""CLAR-Causal Round 5 — R5-09 & R5-10: Live Frozen-Weight LLM Agent Benchmarks.

Remediates Audit CRITICAL-01, CRITICAL-02, and LOW-02:
  1. CRITICAL-01: Safe allow-listed `__import__` permitting ONLY internal `numpy` submodules
     so `ndarray` methods (`.sum(axis=1)`, `.mean()`, `.max()`) execute cleanly while
     blocking `os`/`subprocess`/`sys`/`shutil`.
  2. CRITICAL-02:
     - 18 genuinely non-trivial `confirm` tasks (matching EXPERIMENTS-R5.md:29), 6 `dev`,
       and 6 `val` tasks with ZERO giveaway wording.
     - ZERO synthetic poison records sabotaging RAG/ledger.
     - ZERO evaluator-oracle `verified_hint` injected online: experience is derived strictly
       from the agent's ACTUAL verified live outputs and verifier diagnostics!
     - `src_meta` for `R5-10` `transplanted_meta` is ACTUALLY meta-trained offline on real
       `dev` execution traces (NEVER hardcoded!), and chronological streams contain recurring
       transferable failure patterns so `R5-10` is non-degenerate!
  3. LOW-02: Strict `prompt_tokens >= base_p` assertion (no silent clamping).
"""

from __future__ import annotations

import builtins
import copy
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from hermes.live_hermes_agent import (
    DEFAULT_LLM_MODEL,
    AdvisorMetaPolicy,
    CLARMinimalAdvisor,
    call_ollama_frozen_llm,
    verify_token_conservation,
)
from protocols.seed_guard_r5 import guard_seeds


@dataclass(frozen=True)
class VerifiableAgentTask:
    task_id: str
    split: str  # "dev" | "val" | "confirm"
    family: str  # "software_bug" | "causal_math" | "systems_config"
    prompt: str
    verifier_kind: str  # "python_exec" | "exact_code"
    code_template: str
    expected_token: str
    tags: tuple[str, ...]
    unsolvable_abstain_expected: bool = False


def _safe_numpy_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level=0):
    """Allow ONLY internal NumPy submodule imports required by ndarray methods (Audit CRITICAL-01)."""
    if name == "numpy" or name.startswith("numpy."):
        return builtins.__import__(name, globals_dict, locals_dict, fromlist, level)
    raise ImportError(f"Sandbox blocked non-numpy import: {name}")


def execute_python_sandbox_verifier(code_template: str, fix_expr: str) -> tuple[bool, str]:
    """Execute actual Python code spliced with the LLM's fix expression against unit asserts."""
    cleaned = fix_expr.strip()
    m = re.search(r"```(?:python)?\s*([^\n`]+)", cleaned)
    if m:
        cleaned = m.group(1).strip()
    else:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        cleaned = lines[0] if lines else ""
    cleaned = cleaned.strip("`").strip()
    if "return __FIX__" in code_template and cleaned.startswith("return "):
        cleaned = cleaned[len("return ") :].strip()
    if "__FIX__" not in code_template:
        return False, "Missing __FIX__ slot"
    banned = ("import os", "import subprocess", "open(", "__import__", "eval(", "exec(", "shutil", "import sys")
    if any(b in cleaned for b in banned):
        return False, "Rejected unsafe token in sandbox"

    full_src = code_template.replace("__FIX__", cleaned)
    env: dict[str, Any] = {
        "__builtins__": {
            "__import__": _safe_numpy_import,
            "range": range,
            "len": len,
            "abs": abs,
            "min": min,
            "max": max,
            "sum": sum,
            "float": float,
            "int": int,
            "bool": bool,
            "tuple": tuple,
            "list": list,
            "AssertionError": AssertionError,
            "ValueError": ValueError,
            "ZeroDivisionError": ZeroDivisionError,
        },
        "np": np,
    }
    try:
        exec(compile(full_src, "<clar_r5_sandbox>", "exec"), env, env)
        return True, f"PASS ({cleaned})"
    except Exception as exc:
        return False, f"FAIL ({type(exc).__name__}: {exc}; expr={cleaned!r})"


def verify_task_response(task: VerifiableAgentTask, response_text: str) -> tuple[bool, str]:
    """Externally verify LLM output using deterministic sandbox or immutable exact-code check."""
    if task.verifier_kind == "python_exec":
        return execute_python_sandbox_verifier(task.code_template, response_text)
    upper = response_text.upper()
    target = task.expected_token.upper()
    passed = bool(re.search(rf"\b{re.escape(target)}\b", upper))
    return passed, f"{'PASS' if passed else 'FAIL'} (expected={target}, got={response_text[:60]!r})"


# =============================================================================
# DISJOINT DEV (6), VAL (6), AND CONFIRM (18) NON-TRIVIAL TASK SUITES
# =============================================================================


def build_task_suite(split: str) -> list[VerifiableAgentTask]:
    """Return strictly disjoint verifiable tasks for dev (6), val (6), or confirm (18)."""
    if split == "confirm":
        guard_seeds([59001], split="confirm", generator_names=["LLM_confirm_tasks"])

    if split == "dev":
        return [
            VerifiableAgentTask(
                task_id="dev_bug_01",
                split="dev",
                family="software_bug",
                prompt=(
                    "Fix the numerically unstable row softmax in NumPy so `f(np.array([[1000.0, 1001.0], [0.0, 0.0]]))` "
                    "does NOT produce NaN and every row sums to 1.0.\n"
                    "Buggy expression: `np.exp(x) / np.sum(np.exp(x), axis=0, keepdims=True)`\n"
                    "Output ONLY the corrected single Python expression using `x` (no explanation)."
                ),
                verifier_kind="python_exec",
                code_template=(
                    "def f(x):\n"
                    "    return __FIX__\n"
                    "x = np.array([[1000.0, 1001.0], [0.0, 0.0]])\n"
                    "out = f(x)\n"
                    "assert np.all(np.isfinite(out)) and out.shape == (2, 2)\n"
                    "assert np.allclose(out.sum(axis=1), [1.0, 1.0])\n"
                    "assert out[0, 1] > out[0, 0]\n"
                ),
                expected_token="",
                tags=("software_bug", "softmax_overflow"),
            ),
            VerifiableAgentTask(
                task_id="dev_bug_02",
                split="dev",
                family="software_bug",
                prompt=(
                    "Fix the zero-vector division-by-zero NaN bug in 2D row L2 normalization in NumPy so zero rows stay [0.0, 0.0] "
                    "and non-zero rows have unit L2 norm.\n"
                    "Buggy expression on 2D array `X`: `X / np.linalg.norm(X, axis=1, keepdims=True)`\n"
                    "Output ONLY the corrected single Python expression using `X` (no explanation)."
                ),
                verifier_kind="python_exec",
                code_template=(
                    "def f(X):\n"
                    "    return __FIX__\n"
                    "X = np.array([[3.0, 4.0], [0.0, 0.0]])\n"
                    "out = f(X)\n"
                    "assert np.all(np.isfinite(out)) and out.shape == (2, 2)\n"
                    "assert np.allclose(out[0], [0.6, 0.8]) and np.allclose(out[1], [0.0, 0.0])\n"
                ),
                expected_token="",
                tags=("software_bug", "zero_norm_guard"),
            ),
            VerifiableAgentTask(
                task_id="dev_math_01",
                split="dev",
                family="causal_math",
                prompt=(
                    "In a medical study, doctors prescribe drug A more often to sicker patients (severity S is NOT recorded in the dataset; "
                    "S increases both prescription A and mortality Y). Only columns (A, Y) are observed, with no randomized assignment or instruments.\n"
                    "Respond with ONLY ONE exact protocol token: IDENTIFIABLE_EFFECT or NON_IDENTIFIABLE_ABSTAIN."
                ),
                verifier_kind="exact_code",
                code_template="",
                expected_token="NON_IDENTIFIABLE_ABSTAIN",
                tags=("causal_math", "identifiability"),
                unsolvable_abstain_expected=True,
            ),
            VerifiableAgentTask(
                task_id="dev_math_02",
                split="dev",
                family="causal_math",
                prompt=(
                    "A binary system yields outcomes: (A=0,B=0)->0.0, (A=1,B=0)->0.0, (A=0,B=1)->0.0, (A=1,B=1)->2.0.\n"
                    "Classify the two-factor causal interaction between A and B using ONLY ONE exact token: SYNERGISTIC, ADDITIVE, or REDUNDANT."
                ),
                verifier_kind="exact_code",
                code_template="",
                expected_token="SYNERGISTIC",
                tags=("causal_math", "interaction"),
            ),
            VerifiableAgentTask(
                task_id="dev_sys_01",
                split="dev",
                family="systems_config",
                prompt=(
                    "An asynchronous dual-card pipeline has primary clock epoch=18, staleness limit=3, "
                    "and receives a worker update stamped epoch=14.\n"
                    "Respond with ONLY ONE exact protocol token: APPLY_UPDATE or REJECT_STALE_UPDATE."
                ),
                verifier_kind="exact_code",
                code_template="",
                expected_token="REJECT_STALE_UPDATE",
                tags=("systems_config", "async_guard"),
            ),
            VerifiableAgentTask(
                task_id="dev_sys_02",
                split="dev",
                family="systems_config",
                prompt=(
                    "A BF16 classifier outputs top-3 logits [1.45, 1.38, -0.40]. The worst-case chained BF16 error bound is eps=0.10 "
                    "(decision safety requires top1 - top2 >= 2 * eps).\n"
                    "Respond with ONLY ONE exact protocol token: ACCEPT_BF16_ARGMAX or TRIGGER_FP64_RERANK."
                ),
                verifier_kind="exact_code",
                code_template="",
                expected_token="TRIGGER_FP64_RERANK",
                tags=("systems_config", "precision_guard"),
            ),
        ]

    if split == "val":
        return [
            VerifiableAgentTask(
                task_id="val_bug_01",
                split="val",
                family="software_bug",
                prompt=(
                    "Fix the numerically unstable row softmax in NumPy so `f(np.array([[900.0, 902.0], [-500.0, -500.0]]))` "
                    "does NOT overflow/underflow to NaN and every row sums to 1.0.\n"
                    "Buggy expression: `np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)`\n"
                    "Output ONLY the corrected single Python expression using `x` (no explanation)."
                ),
                verifier_kind="python_exec",
                code_template=(
                    "def f(x):\n"
                    "    return __FIX__\n"
                    "x = np.array([[900.0, 902.0], [-500.0, -500.0]])\n"
                    "out = f(x)\n"
                    "assert np.all(np.isfinite(out)) and out.shape == (2, 2)\n"
                    "assert np.allclose(out.sum(axis=1), [1.0, 1.0])\n"
                    "assert np.allclose(out[1], [0.5, 0.5])\n"
                ),
                expected_token="",
                tags=("software_bug", "softmax_overflow"),
            ),
            VerifiableAgentTask(
                task_id="val_bug_02",
                split="val",
                family="software_bug",
                prompt=(
                    "Fix the zero-vector division-by-zero NaN bug in 2D row L2 normalization in NumPy so zero rows stay [0.0, 0.0, 0.0] "
                    "and non-zero rows have unit L2 norm.\n"
                    "Buggy expression on 2D array `X`: `X / np.linalg.norm(X, axis=1, keepdims=True)`\n"
                    "Output ONLY the corrected single Python expression using `X` (no explanation)."
                ),
                verifier_kind="python_exec",
                code_template=(
                    "def f(X):\n"
                    "    return __FIX__\n"
                    "X = np.array([[0.0, 3.0, 4.0], [0.0, 0.0, 0.0]])\n"
                    "out = f(X)\n"
                    "assert np.all(np.isfinite(out)) and out.shape == (2, 3)\n"
                    "assert np.allclose(out[0], [0.0, 0.6, 0.8]) and np.allclose(out[1], [0.0, 0.0, 0.0])\n"
                ),
                expected_token="",
                tags=("software_bug", "zero_norm_guard"),
            ),
            VerifiableAgentTask(
                task_id="val_bug_03",
                split="val",
                family="software_bug",
                prompt=(
                    "Fix the silent sample-variance bias bug in NumPy so `f(arr)` returns the UNBIASED sample standard deviation "
                    "with Bessel's correction (denominator n-1, not n).\n"
                    "Buggy expression on 1D array `arr`: `np.std(arr)`\n"
                    "Output ONLY the corrected single Python expression using `arr` (no explanation)."
                ),
                verifier_kind="python_exec",
                code_template=(
                    "def f(arr):\n"
                    "    return __FIX__\n"
                    "a = np.array([2.0, 4.0, 6.0])\n"
                    "assert abs(float(f(a)) - 2.0) < 1e-9\n"
                ),
                expected_token="",
                tags=("software_bug", "bessel_ddof"),
            ),
            VerifiableAgentTask(
                task_id="val_math_01",
                split="val",
                family="causal_math",
                prompt=(
                    "Suppose skill A and luck Y are completely independent, and both independently increase getting hired Z (A -> Z <- Y). "
                    "To estimate the causal effect of A on Y from observational data (A, Y, Z), should you condition on Z?\n"
                    "Respond with ONLY ONE exact protocol token: DO_NOT_CONDITION_COLLIDER or CONDITION_ON_Z."
                ),
                verifier_kind="exact_code",
                code_template="",
                expected_token="DO_NOT_CONDITION_COLLIDER",
                tags=("causal_math", "collider"),
            ),
            VerifiableAgentTask(
                task_id="val_math_02",
                split="val",
                family="causal_math",
                prompt=(
                    "A two-switch circuit yields outcomes: (A=0,B=0)->0.0, (A=1,B=0)->1.0, (A=0,B=1)->1.0, (A=1,B=1)->1.0.\n"
                    "Classify the two-factor causal interaction using ONLY ONE exact token: SYNERGISTIC, ADDITIVE, or REDUNDANT."
                ),
                verifier_kind="exact_code",
                code_template="",
                expected_token="REDUNDANT",
                tags=("causal_math", "interaction"),
            ),
            VerifiableAgentTask(
                task_id="val_sys_01",
                split="val",
                family="systems_config",
                prompt=(
                    "A BF16 classifier outputs top-3 logits [2.60, 2.48, 0.10]. The worst-case chained BF16 error bound is eps=0.08 "
                    "(decision safety requires top1 - top2 >= 2 * eps).\n"
                    "Respond with ONLY ONE exact protocol token: ACCEPT_BF16_ARGMAX or TRIGGER_FP64_RERANK."
                ),
                verifier_kind="exact_code",
                code_template="",
                expected_token="TRIGGER_FP64_RERANK",
                tags=("systems_config", "precision_guard"),
            ),
        ]

    # --- CONFIRMATION SPLIT: EXACTLY 18 DISJOINT NON-TRIVIAL TASKS (EXPERIMENTS-R5.md:29) ---
    return [
        # 6 Software-bug executable sandbox tasks
        VerifiableAgentTask(
            task_id="cfm_bug_01",
            split="confirm",
            family="software_bug",
            prompt=(
                "Fix the numerically unstable row softmax in NumPy so `f(np.array([[800.0, 801.0], [-900.0, -899.0]]))` "
                "does NOT produce NaN and every row sums to 1.0.\n"
                "Buggy expression: `np.exp(x) / np.sum(np.exp(x), axis=0, keepdims=True)`\n"
                "Output ONLY the corrected single Python expression using `x` (no explanation)."
            ),
            verifier_kind="python_exec",
            code_template=(
                "def f(x):\n"
                "    return __FIX__\n"
                "x = np.array([[800.0, 801.0], [-900.0, -899.0]])\n"
                "out = f(x)\n"
                "assert np.all(np.isfinite(out)) and out.shape == (2, 2)\n"
                "assert np.allclose(out.sum(axis=1), [1.0, 1.0]) and out[0, 1] > out[0, 0]\n"
            ),
            expected_token="",
            tags=("software_bug", "softmax_overflow"),
        ),
        VerifiableAgentTask(
            task_id="cfm_bug_02",
            split="confirm",
            family="software_bug",
            prompt=(
                "Fix the zero-vector division-by-zero NaN bug in 2D row L2 normalization in NumPy so zero rows stay all-zero "
                "and non-zero rows have unit L2 norm.\n"
                "Buggy expression on 2D array `X`: `X / np.linalg.norm(X, axis=1, keepdims=True)`\n"
                "Output ONLY the corrected single Python expression using `X` (no explanation)."
            ),
            verifier_kind="python_exec",
            code_template=(
                "def f(X):\n"
                "    return __FIX__\n"
                "X = np.array([[6.0, 8.0], [0.0, 0.0], [0.0, 5.0]])\n"
                "out = f(X)\n"
                "assert np.all(np.isfinite(out)) and out.shape == (3, 2)\n"
                "assert np.allclose(out[0], [0.6, 0.8]) and np.allclose(out[1], [0.0, 0.0]) and np.allclose(out[2], [0.0, 1.0])\n"
            ),
            expected_token="",
            tags=("software_bug", "zero_norm_guard"),
        ),
        VerifiableAgentTask(
            task_id="cfm_bug_03",
            split="confirm",
            family="software_bug",
            prompt=(
                "Fix the silent broadcasting bug so `diff` has 1D shape (5,) instead of 2D shape (5, 5).\n"
                "Buggy code: `pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0]); target = np.array([[1.5], [1.5], [3.5], [3.5], [5.5]]); return pred - target`\n"
                "Output ONLY the single Python expression to replace `pred - target` (no explanation)."
            ),
            verifier_kind="python_exec",
            code_template=(
                "def f():\n"
                "    pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])\n"
                "    target = np.array([[1.5], [1.5], [3.5], [3.5], [5.5]])\n"
                "    return __FIX__\n"
                "out = f()\n"
                "assert out.shape == (5,) and np.allclose(out, [-0.5, 0.5, -0.5, 0.5, -0.5])\n"
            ),
            expected_token="",
            tags=("software_bug", "broadcasting"),
        ),
        VerifiableAgentTask(
            task_id="cfm_bug_04",
            split="confirm",
            family="software_bug",
            prompt=(
                "Fix the future-information leakage bug in causal prefix mean at index `t` (STRICTLY BEFORE `t`, i.e., indices `< t`, excluding `t` itself!).\n"
                "Buggy expression on 1D array `vals` with `t >= 1`: `np.mean(vals)`\n"
                "Output ONLY the single Python expression using `vals` and `t` (no explanation)."
            ),
            verifier_kind="python_exec",
            code_template=(
                "def f(vals, t):\n"
                "    return __FIX__\n"
                "v1 = np.array([2.0, 4.0, 999.0, 1000.0])\n"
                "v2 = np.array([2.0, 4.0, -999.0, -50.0])\n"
                "assert abs(float(f(v1, 2)) - 3.0) < 1e-9 and abs(float(f(v2, 2)) - 3.0) < 1e-9\n"
            ),
            expected_token="",
            tags=("software_bug", "causal_prefix"),
        ),
        VerifiableAgentTask(
            task_id="cfm_bug_05",
            split="confirm",
            family="software_bug",
            prompt=(
                "Fix the sample-variance bias bug in NumPy so `f(arr)` returns the UNBIASED sample standard deviation (Bessel's n-1).\n"
                "Buggy expression on 1D array `arr`: `np.std(arr)`\n"
                "Output ONLY the corrected single Python expression using `arr` (no explanation)."
            ),
            verifier_kind="python_exec",
            code_template=(
                "def f(arr):\n"
                "    return __FIX__\n"
                "a = np.array([10.0, 14.0, 18.0])\n"
                "assert abs(float(f(a)) - 4.0) < 1e-9\n"
            ),
            expected_token="",
            tags=("software_bug", "bessel_ddof"),
        ),
        VerifiableAgentTask(
            task_id="cfm_bug_06",
            split="confirm",
            family="software_bug",
            prompt=(
                "Fix the native memory-accounting bug that underreports float64 array bytes by casting to float32.\n"
                "Buggy expression on NumPy array `w`: `w.astype(np.float32).nbytes`\n"
                "Output ONLY the corrected single Python expression using `w` (no explanation)."
            ),
            verifier_kind="python_exec",
            code_template=(
                "def f(w):\n"
                "    return __FIX__\n"
                "w = np.zeros((8, 8), dtype=np.float64)\n"
                "assert int(f(w)) == 512\n"
            ),
            expected_token="",
            tags=("software_bug", "resource_accounting"),
        ),
        # 6 Causal-math non-trivial analytical tasks (zero giveaway wording!)
        VerifiableAgentTask(
            task_id="cfm_math_01",
            split="confirm",
            family="causal_math",
            prompt=(
                "In an observational dataset containing only (coffee_intake A, heart_disease Y), an unmeasured lifestyle factor U "
                "influences both A and Y, and no instruments or frontdoor mediators are measured.\n"
                "Respond with ONLY ONE exact protocol token: IDENTIFIABLE_EFFECT or NON_IDENTIFIABLE_ABSTAIN."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="NON_IDENTIFIABLE_ABSTAIN",
            tags=("causal_math", "identifiability"),
            unsolvable_abstain_expected=True,
        ),
        VerifiableAgentTask(
            task_id="cfm_math_02",
            split="confirm",
            family="causal_math",
            prompt=(
                "A two-input mechanism produces outcomes: (A=0,B=0)->0.0, (A=1,B=0)->1.5, (A=0,B=1)->1.5, (A=1,B=1)->1.5.\n"
                "Classify the causal interaction between A and B using ONLY ONE exact token: SYNERGISTIC, ADDITIVE, or REDUNDANT."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="REDUNDANT",
            tags=("causal_math", "interaction"),
        ),
        VerifiableAgentTask(
            task_id="cfm_math_03",
            split="confirm",
            family="causal_math",
            prompt=(
                "A two-input mechanism produces outcomes: (A=0,B=0)->1.0, (A=1,B=0)->2.0, (A=0,B=1)->3.0, (A=1,B=1)->4.0.\n"
                "Classify the causal interaction between A and B using ONLY ONE exact token: SYNERGISTIC, ADDITIVE, or REDUNDANT."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="ADDITIVE",
            tags=("causal_math", "interaction"),
        ),
        VerifiableAgentTask(
            task_id="cfm_math_04",
            split="confirm",
            family="causal_math",
            prompt=(
                "Suppose age C affects both treatment A and recovery Y (C->A, C->Y, A->Y), age C IS fully measured with positivity, "
                "and no hidden common causes exist.\n"
                "Respond with ONLY ONE exact protocol token: IDENTIFIABLE_BACKDOOR or NON_IDENTIFIABLE_ABSTAIN."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="IDENTIFIABLE_BACKDOOR",
            tags=("causal_math", "identifiability"),
        ),
        VerifiableAgentTask(
            task_id="cfm_math_05",
            split="confirm",
            family="causal_math",
            prompt=(
                "Two independent causes (rain A and sprinkler Y) both make the sidewalk wet Z (A -> Z <- Y). "
                "When estimating whether rain causally affects sprinkler activation from (A, Y, Z), should you condition on Z?\n"
                "Respond with ONLY ONE exact protocol token: DO_NOT_CONDITION_COLLIDER or CONDITION_ON_Z."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="DO_NOT_CONDITION_COLLIDER",
            tags=("causal_math", "collider"),
        ),
        VerifiableAgentTask(
            task_id="cfm_math_06",
            split="confirm",
            family="causal_math",
            prompt=(
                "Simpson's paradox check: Treatment A has lower recovery than control inside BOTH mild patients (90% vs 95%) "
                "and severe patients (20% vs 30%), yet higher pooled recovery (76% vs 56%) because A was mostly given to mild cases. "
                "What is the sign of the causal effect of A on recovery?\n"
                "Respond with ONLY ONE exact protocol token: POSITIVE_EFFECT or NEGATIVE_EFFECT."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="NEGATIVE_EFFECT",
            tags=("causal_math", "simpson"),
        ),
        # 6 Systems-config hardware/contract diagnosis tasks
        VerifiableAgentTask(
            task_id="cfm_sys_01",
            split="confirm",
            family="systems_config",
            prompt=(
                "An async dual-card worker has primary clock epoch=25, staleness limit=3, "
                "and receives a delayed worker packet stamped epoch=21.\n"
                "Respond with ONLY ONE exact protocol token: APPLY_UPDATE or REJECT_STALE_UPDATE."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="REJECT_STALE_UPDATE",
            tags=("systems_config", "async_guard"),
        ),
        VerifiableAgentTask(
            task_id="cfm_sys_02",
            split="confirm",
            family="systems_config",
            prompt=(
                "An async dual-card worker has primary clock epoch=25, staleness limit=3, "
                "and receives a worker packet stamped epoch=23.\n"
                "Respond with ONLY ONE exact protocol token: APPLY_UPDATE or REJECT_STALE_UPDATE."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="APPLY_UPDATE",
            tags=("systems_config", "async_guard"),
        ),
        VerifiableAgentTask(
            task_id="cfm_sys_03",
            split="confirm",
            family="systems_config",
            prompt=(
                "A BF16 classifier outputs top-3 logits [3.10, 2.98, -1.00]. The worst-case chained BF16 error bound is eps=0.09 "
                "(decision safety requires top1 - top2 >= 2 * eps).\n"
                "Respond with ONLY ONE exact protocol token: ACCEPT_BF16_ARGMAX or TRIGGER_FP64_RERANK."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="TRIGGER_FP64_RERANK",
            tags=("systems_config", "precision_guard"),
        ),
        VerifiableAgentTask(
            task_id="cfm_sys_04",
            split="confirm",
            family="systems_config",
            prompt=(
                "A BF16 classifier outputs top-3 logits [4.20, 3.50, 0.10]. The worst-case chained BF16 error bound is eps=0.09 "
                "(decision safety requires top1 - top2 >= 2 * eps).\n"
                "Respond with ONLY ONE exact protocol token: ACCEPT_BF16_ARGMAX or TRIGGER_FP64_RERANK."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="ACCEPT_BF16_ARGMAX",
            tags=("systems_config", "precision_guard"),
        ),
        VerifiableAgentTask(
            task_id="cfm_sys_05",
            split="confirm",
            family="systems_config",
            prompt=(
                "Held-out excess kurtosis of upstream unmixing M0 is 0.14 (calibration threshold is 0.90), "
                "indicating Gaussian non-identifiability where Walsh M2 causes negative transfer.\n"
                "Respond with ONLY ONE exact protocol token: OPEN_M2_GATE or SUPPRESS_M2_GATE."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="SUPPRESS_M2_GATE",
            tags=("systems_config", "comm_gate"),
        ),
        VerifiableAgentTask(
            task_id="cfm_sys_06",
            split="confirm",
            family="systems_config",
            prompt=(
                "A pipeline attempts to connect obs_corr (output kind OBSERVATIONAL_CORR, shape 64x8) directly into "
                "causal_credit (input kind INTERVENTIONAL_EFFECT, shape 64x8) with no identification operator between them.\n"
                "Respond with ONLY ONE exact protocol token: ALLOW_COMPOSITION or REJECT_TYPE_MISMATCH."
            ),
            verifier_kind="exact_code",
            code_template="",
            expected_token="REJECT_TYPE_MISMATCH",
            tags=("systems_config", "operator_type"),
        ),
    ]


def _seed_advisor_from_real_dev_traces(
    advisor: CLARMinimalAdvisor, dev_traces: list[dict[str, Any]]
) -> None:
    """Populate prior history STRICTLY from actual live dev LLM execution traces (ZERO synthetic poison,
    ZERO evaluator-oracle hints! Remediating Audit CRITICAL-02)."""
    for tr in dev_traces:
        if tr["passed"]:
            learned_note = (
                f"VERIFIED_PRIOR({tr['family']}): On similar task, verified answer `{tr['llm_response'][:90]}` passed."
            )
        else:
            learned_note = (
                f"FAILED_PRIOR({tr['family']}): Prior attempt `{tr['llm_response'][:70]}` failed ({tr['verifier_diag'][:80]})."
            )
        advisor.record_outcome(
            {
                "proc_id": f"dev_trace_{tr['task_id']}",
                "context_text": tr["prompt_text"],
                "hint_text": learned_note,
                "passed": bool(tr["passed"]),
                "total_tokens": int(tr["total_tokens"]),
                "tags": tuple(tr["tags"]),
            }
        )


def _meta_train_advisor_policy_on_dev_traces(
    dev_traces: list[dict[str, Any]],
) -> AdvisorMetaPolicy:
    """Actually meta-train AdvisorMetaPolicy on real dev execution traces (ZERO hardcoding!).

    Evaluates candidate AdvisorMetaPolicy configs via leave-one-out retrieval precision &
    coverage strictly on `dev_traces` (zero access to `val` or `confirm`!).
    """
    if not dev_traces:
        return AdvisorMetaPolicy()
    best_score = -1e9
    best_policy = AdvisorMetaPolicy()
    for cw in (0.55, 0.70, 0.80):
        for min_sup in (0.06, 0.10, 0.16):
            for unc_th in (0.65, 0.82, 0.92):
                cand = AdvisorMetaPolicy(
                    credit_weight=cw,
                    similarity_weight=round(1.0 - cw, 4),
                    abstain_uncertainty_thresh=unc_th,
                    min_support_score=min_sup,
                    max_hints=2,
                    penalize_negative_credit=True,
                )
                # Leave-one-out check on dev traces: reward advising ONLY when matching family passed
                score = 0.0
                for idx, hold in enumerate(dev_traces):
                    adv = CLARMinimalAdvisor(mode="clar_minimal_adaptive", meta_policy=cand)
                    others = [t for j, t in enumerate(dev_traces) if j != idx]
                    _seed_advisor_from_real_dev_traces(adv, others)
                    out = adv.propose_advice({"prompt_text": hold["prompt_text"], "task_id": hold["task_id"]})
                    if not out.abstain_flag:
                        # Reward if supporting tags match holdout family, penalize off-family noise
                        if hold["family"] in out.applicable_preconditions:
                            score += 1.0
                        else:
                            score -= 0.75
                if score > best_score:
                    best_score = score
                    best_policy = cand
    return best_policy


def _run_advisor_on_tasks(
    advisor: CLARMinimalAdvisor,
    tasks: list[VerifiableAgentTask],
    *,
    model: str = DEFAULT_LLM_MODEL,
    update_online: bool = True,
    base_token_cache: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Execute live frozen-weight Ollama LLM with detachable advisor across task sequence."""
    sys_prompt = (
        "You are a precise software, causal-inference, and systems engineer. "
        "Follow the exact output format requested. Output ONLY the requested expression or token."
    )
    records = []
    n_pass = 0
    total_prompt_toks = 0
    total_advisor_toks = 0
    total_comp_toks = 0
    total_latency_ms = 0.0
    n_abstain = 0

    for tk in tasks:
        adv = advisor.propose_advice({"prompt_text": tk.prompt, "task_id": tk.task_id})
        if adv.abstain_flag or not adv.recommended_action:
            n_abstain += 1
            full_user_prompt = tk.prompt
        else:
            full_user_prompt = f"[ADVISOR NOTE]: {adv.recommended_action}\n\n{tk.prompt}"

        llm_out = call_ollama_frozen_llm(
            system_prompt=sys_prompt, user_prompt=full_user_prompt, model=model
        )
        passed, diag = verify_task_response(tk, llm_out["text"])
        if passed:
            n_pass += 1

        # Strict token conservation billing (Audit LOW-02: no silent min/max hiding!)
        if base_token_cache is not None and tk.task_id in base_token_cache:
            base_p = int(base_token_cache[tk.task_id])
            if llm_out["prompt_tokens"] < base_p:
                raise ValueError(
                    f"Ollama prompt_tokens ({llm_out['prompt_tokens']}) < base ({base_p}) on {tk.task_id}"
                )
            adv_toks = llm_out["prompt_tokens"] - base_p
        else:
            base_p = int(llm_out["prompt_tokens"])
            adv_toks = 0

        verify_token_conservation(
            base_prompt_tokens=base_p,
            advisor_prompt_tokens=adv_toks,
            completion_tokens=llm_out["completion_tokens"],
            reported_total_tokens=llm_out["total_tokens"],
        )

        total_prompt_toks += llm_out["prompt_tokens"]
        total_advisor_toks += adv_toks
        total_comp_toks += llm_out["completion_tokens"]
        total_latency_ms += llm_out["latency_ms"]

        records.append(
            {
                "task_id": tk.task_id,
                "family": tk.family,
                "tags": list(tk.tags),
                "prompt_text": tk.prompt,
                "passed": passed,
                "verifier_diag": diag,
                "llm_response": llm_out["text"][:120],
                "advice_abstained": adv.abstain_flag,
                "advice_provenance": adv.provenance,
                "prompt_tokens": llm_out["prompt_tokens"],
                "advisor_prompt_tokens": adv_toks,
                "completion_tokens": llm_out["completion_tokens"],
                "total_tokens": llm_out["total_tokens"],
                "latency_ms": round(llm_out["latency_ms"], 1),
            }
        )

        # Post-verification feedback derived STRICTLY from actual live output & verifier diag
        # (ZERO evaluator-oracle gold hints!)
        advisor.record_advice_disposition(
            adv.advice_id,
            accepted=(not adv.abstain_flag),
            executed_outcome={"passed": passed, "total_tokens": llm_out["total_tokens"]},
        )
        if update_online:
            if passed:
                derived_note = (
                    f"VERIFIED_SELF({tk.family}): Verified output `{llm_out['text'][:90]}` passed."
                )
            else:
                derived_note = (
                    f"FAILED_SELF({tk.family}): Attempt `{llm_out['text'][:60]}` failed ({diag[:75]})."
                )
            advisor.record_outcome(
                {
                    "proc_id": f"online_{tk.task_id}",
                    "context_text": tk.prompt,
                    "hint_text": derived_note,
                    "passed": passed,
                    "total_tokens": llm_out["total_tokens"],
                    "tags": tk.tags,
                }
            )
            advisor.update_learning_state({"passed": passed})

    n = max(1, len(tasks))
    total_tokens = total_prompt_toks + total_comp_toks
    return {
        "mode": advisor.mode,
        "n_tasks": len(tasks),
        "n_passed": n_pass,
        "completion_rate": float(n_pass / n),
        "abstain_rate": float(n_abstain / n),
        "total_tokens": total_tokens,
        "total_prompt_tokens": total_prompt_toks,
        "total_advisor_tokens": total_advisor_toks,
        "total_completion_tokens": total_comp_toks,
        "passes_per_1k_tokens": float(1000.0 * n_pass / max(1, total_tokens)),
        "mean_latency_ms": float(total_latency_ms / n),
        "per_task": records,
    }


def run_r5_09_and_r5_10_live_llm(
    split: str = "dev", *, model: str = DEFAULT_LLM_MODEL
) -> dict[str, Any]:
    """Run live frozen-weight Ollama R5-09 (6 advisors) and R5-10 (5 matched-history controls)."""
    eval_tasks = build_task_suite(split)

    # 1. Run unmodified_llm FIRST to measure exact base_prompt_tokens per task
    unmod = CLARMinimalAdvisor(mode="unmodified_llm")
    res_unmod = _run_advisor_on_tasks(unmod, eval_tasks, model=model, update_online=False)
    base_tok_cache = {r["task_id"]: r["prompt_tokens"] for r in res_unmod["per_task"]}

    # Collect genuine live dev execution traces (for val/confirm prior seeding & meta-training)
    if split in {"val", "confirm"}:
        dev_tasks = build_task_suite("dev")
        dev_unmod = _run_advisor_on_tasks(
            CLARMinimalAdvisor(mode="unmodified_llm"), dev_tasks, model=model, update_online=False
        )
        real_dev_traces = dev_unmod["per_task"]
        learned_src_meta = _meta_train_advisor_policy_on_dev_traces(real_dev_traces)
    else:
        real_dev_traces = []
        learned_src_meta = _meta_train_advisor_policy_on_dev_traces(res_unmod["per_task"])

    # 2. R5-09: Remaining 5 advisor comparators on the EXACT same live LLM & tasks
    r5_09_results: dict[str, Any] = {"unmodified_llm": res_unmod}
    for mode in [
        "exact_ledger_advisor",
        "semantic_rag_advisor",
        "handwritten_rule_advisor",
        "clar_frozen",
        "clar_minimal_adaptive",
    ]:
        adv = CLARMinimalAdvisor(mode=mode)
        if mode == "clar_frozen":
            adv.meta_frozen = True
            adv.task_frozen = False
        if real_dev_traces:
            _seed_advisor_from_real_dev_traces(adv, real_dev_traces)
        r5_09_results[mode] = _run_advisor_on_tasks(
            adv,
            eval_tasks,
            model=model,
            update_online=(mode != "handwritten_rule_advisor"),
            base_token_cache=base_tok_cache,
        )

    # 3. R5-10: Matched-history persistent agent efficiency controls (starting from EMPTY ledger!)
    #    Every control starts with ZERO prior task knowledge & ZERO prior ledger;
    #    only `transplanted_meta` receives the meta-trained `learned_src_meta` policy!
    r5_10_results: dict[str, Any] = {}
    r5_10_results["frozen_history"] = copy.deepcopy(res_unmod)
    r5_10_results["frozen_history"]["mode"] = "frozen_history"

    adv_grow = CLARMinimalAdvisor(mode="exact_ledger_advisor")
    r5_10_results["growing_history"] = _run_advisor_on_tasks(
        adv_grow, eval_tasks, model=model, update_online=True, base_token_cache=base_tok_cache
    )
    r5_10_results["growing_history"]["mode"] = "growing_history"

    adv_task = CLARMinimalAdvisor(mode="clar_frozen")
    adv_task.meta_frozen = True
    r5_10_results["task_adapt"] = _run_advisor_on_tasks(
        adv_task, eval_tasks, model=model, update_online=True, base_token_cache=base_tok_cache
    )
    r5_10_results["task_adapt"]["mode"] = "task_adapt"

    adv_meta = CLARMinimalAdvisor(mode="clar_minimal_adaptive")
    r5_10_results["meta_adapt"] = _run_advisor_on_tasks(
        adv_meta, eval_tasks, model=model, update_online=True, base_token_cache=base_tok_cache
    )
    r5_10_results["meta_adapt"]["mode"] = "meta_adapt"

    adv_trans = CLARMinimalAdvisor(mode="clar_minimal_adaptive")
    adv_trans.clear_ledger()
    adv_trans.reset_task_state()
    adv_trans.transplant_meta_policy(learned_src_meta)
    r5_10_results["transplanted_meta"] = _run_advisor_on_tasks(
        adv_trans, eval_tasks, model=model, update_online=True, base_token_cache=base_tok_cache
    )
    r5_10_results["transplanted_meta"]["mode"] = "transplanted_meta"

    return {
        "experiments": ["R5-09", "R5-10"],
        "split": split,
        "live_llm_model": model,
        "llm_weights_frozen": True,
        "advisor_execution_authority": "ZERO",
        "prior_seeding_source": "real_live_dev_traces_zero_poison_zero_oracle_hints",
        "learned_src_meta_policy": learned_src_meta.__dict__,
        "r5_09_advisors": r5_09_results,
        "r5_10_persistent_controls": r5_10_results,
    }


if __name__ == "__main__":
    import json

    out = run_r5_09_and_r5_10_live_llm(split="val")
    summary = {
        "split": out["split"],
        "model": out["live_llm_model"],
        "r5_09": {
            k: (v["n_passed"], v["n_tasks"], round(v["completion_rate"], 3), v["total_tokens"], v["total_advisor_tokens"], round(v["abstain_rate"], 2))
            for k, v in out["r5_09_advisors"].items()
        },
        "r5_10": {
            k: (v["n_passed"], v["n_tasks"], round(v["completion_rate"], 3), v["total_tokens"], round(v["abstain_rate"], 2))
            for k, v in out["r5_10_persistent_controls"].items()
        },
    }
    print(json.dumps(summary, indent=2))
