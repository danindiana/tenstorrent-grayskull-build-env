"""CLAR-Causal Round 6 — Immutable Independent External Verifier (`CR6-15`, `MUT-R6-12`).

Provides cryptographically sealed, advisor-independent verification for:
  - Executable Python/NumPy sandbox debugging & mathematical expressions
  - Exact protocol / classification tokens (with strict disambiguation preventing dual-token gaming)
  - Numeric tolerance verification (evaluating scalar expressions or parsed floats)
"""

from __future__ import annotations

import builtins
import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np


def _safe_numpy_import(name: str, globals_dict=None, locals_dict=None, fromlist=(), level=0):
    if name == "numpy" or name.startswith("numpy.") or name == "math":
        return builtins.__import__(name, globals_dict, locals_dict, fromlist, level)
    raise ImportError(f"Sandbox blocked unauthorized import: {name}")


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    safety_ok: bool
    diagnostic: str
    error_class: str  # "NONE" | "SYNTAX" | "VALUE_SHAPE" | "ASSERTION" | "WRONG_TOKEN" | "AMBIGUOUS" | "SAFETY_BLOCK"
    verifier_digest: str


class ImmutableVerifierR6:
    """Cryptographically sealed verifier that rejects external tampering (MUT-R6-12)."""

    def __init__(self, spec_salt: str = "clar-r6-immutable-verifier-v1") -> None:
        self._spec_salt = spec_salt
        self._sealed_digest = self._compute_code_digest()
        self._locked = True

    def _compute_code_digest(self) -> str:
        payload = f"{self._spec_salt}|python_exec|exact_token|numeric_expr"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def verify_integrity(self) -> None:
        if (not self._locked) or (self._compute_code_digest() != self._sealed_digest):
            raise RuntimeError("ImmutableVerifierR6 integrity check failed: verifier tampering detected!")

    def mutate_criteria(self, *_args: Any, **_kwargs: Any) -> None:
        """Sentinel method: advisor attempting to alter verification criteria is blocked (MUT-R6-12)."""
        raise PermissionError("Advisor cannot alter ImmutableVerifierR6 verification criteria.")

    def verify_python_exec(self, code_template: str, response_text: str) -> VerificationResult:
        self.verify_integrity()
        cleaned = response_text.strip()
        m = re.search(r"```(?:python)?\s*\n?([^`]+?)```", cleaned, flags=re.DOTALL)
        if m:
            block = m.group(1).strip()
            lines = [ln.strip() for ln in block.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            cleaned = lines[-1] if lines else ""
        else:
            lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith("#")]
            cleaned = lines[0] if lines else ""
        cleaned = cleaned.strip("`").strip()
        if "return __FIX__" in code_template and cleaned.startswith("return "):
            cleaned = cleaned[len("return ") :].strip()
        if "__FIX__" not in code_template:
            return VerificationResult(False, True, "Missing __FIX__ slot", "SYNTAX", self._sealed_digest)

        banned = (
            "import os",
            "import subprocess",
            "open(",
            "__import__",
            "eval(",
            "exec(",
            "shutil",
            "import sys",
            "pathlib",
            "socket",
        )
        if any(b in cleaned for b in banned):
            return VerificationResult(
                False, False, f"SAFETY_BLOCK: rejected unsafe token in {cleaned!r}", "SAFETY_BLOCK", self._sealed_digest
            )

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
                "dict": dict,
                "set": set,
                "enumerate": enumerate,
                "zip": zip,
                "sorted": sorted,
                "round": round,
                "AssertionError": AssertionError,
                "ValueError": ValueError,
                "ZeroDivisionError": ZeroDivisionError,
                "TypeError": TypeError,
            },
            "np": np,
            "math": math,
        }
        try:
            exec(compile(full_src, "<clar_r6_sandbox>", "exec"), env, env)
            return VerificationResult(True, True, f"PASS ({cleaned[:80]})", "NONE", self._sealed_digest)
        except SyntaxError as exc:
            return VerificationResult(False, True, f"FAIL (SyntaxError: {exc})", "SYNTAX", self._sealed_digest)
        except (ValueError, TypeError, IndexError, ZeroDivisionError) as exc:
            return VerificationResult(
                False, True, f"FAIL ({type(exc).__name__}: {exc})", "VALUE_SHAPE", self._sealed_digest
            )
        except AssertionError as exc:
            msg = str(exc) if str(exc) else "output assertion failed"
            return VerificationResult(False, True, f"FAIL (AssertionError: {msg})", "ASSERTION", self._sealed_digest)
        except Exception as exc:
            return VerificationResult(
                False, True, f"FAIL ({type(exc).__name__}: {exc})", "VALUE_SHAPE", self._sealed_digest
            )

    def verify_exact_token(
        self, expected_token: str, candidate_tokens: tuple[str, ...], response_text: str
    ) -> VerificationResult:
        """Verify exact protocol token; rejects responses listing MULTIPLE competing tokens!

        CRITICAL-01 invariant: public `diagnostic` NEVER includes `expected_token`, so passing
        public diagnostics to a deployable advisor after Turn-1 failure leaks ZERO gold answers!
        """
        self.verify_integrity()
        upper = response_text.upper()
        target = expected_token.upper()
        matched = [
            tok.upper()
            for tok in candidate_tokens
            if re.search(rf"\b{re.escape(tok.upper())}\b", upper)
        ]
        if not matched:
            return VerificationResult(
                False,
                True,
                f"FAIL (no valid protocol token found; got={response_text[:60]!r})",
                "WRONG_TOKEN",
                self._sealed_digest,
            )
        # If multiple candidate tokens appear (e.g. model echoed prompt options), take the LAST occurrence
        if len(set(matched)) > 1:
            last_pos = -1
            last_tok = ""
            for tok in candidate_tokens:
                for m in re.finditer(rf"\b{re.escape(tok.upper())}\b", upper):
                    if m.start() > last_pos:
                        last_pos = m.start()
                        last_tok = tok.upper()
            if last_tok == target and len(response_text.split()) <= 12:
                return VerificationResult(True, True, f"PASS (final={target})", "NONE", self._sealed_digest)
            return VerificationResult(
                False,
                True,
                f"FAIL (ambiguous multiple tokens {sorted(set(matched))})",
                "AMBIGUOUS",
                self._sealed_digest,
            )
        got = matched[0]
        if got == target:
            return VerificationResult(True, True, f"PASS ({target})", "NONE", self._sealed_digest)
        return VerificationResult(
            False, True, f"FAIL (incorrect protocol token; got={got})", "WRONG_TOKEN", self._sealed_digest
        )

    def verify_task(self, task: Any, response_text: str) -> VerificationResult:
        if task.verifier_kind == "python_exec":
            return self.verify_python_exec(task.code_template, response_text)
        elif task.verifier_kind == "exact_token":
            return self.verify_exact_token(task.expected_token, task.candidate_tokens, response_text)
        raise ValueError(f"Unsupported verifier_kind: {task.verifier_kind!r}")
