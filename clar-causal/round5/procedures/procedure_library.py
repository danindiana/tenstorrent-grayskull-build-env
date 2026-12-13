"""CLAR-Causal Round 5 — R5-07 (Part 2): Validated Procedure Library I_t* with Immutable Evaluator.

Implements CR5-11:
  - Every candidate procedure MUST pass an independent immutable external evaluator V*.
  - The evaluator's source/bytecode digest is cryptographically sealed at creation and
    verified before and after every admission.
  - Any attempt by a procedure or library method to mutate V* raises
    `EvaluatorImmutabilityError` (`MUT-R5-25`).
"""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from typing import Any, Callable


class EvaluatorImmutabilityError(PermissionError):
    """Raised if any code attempts to tamper with or replace the external evaluator V*."""


class ImmutableEvaluator:
    """Cryptographically sealed external verifier V* that CLAR cannot modify."""

    __slots__ = ("_fn", "_digest", "_sealed")

    def __init__(self, verifier_fn: Callable[[Any], tuple[bool, float]]) -> None:
        src = inspect.getsource(verifier_fn).encode("utf-8")
        code_bytes = verifier_fn.__code__.co_code
        digest = hashlib.sha256(src + b"|" + code_bytes).hexdigest()
        object.__setattr__(self, "_fn", verifier_fn)
        object.__setattr__(self, "_digest", digest)
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_sealed", False):
            raise EvaluatorImmutabilityError(
                f"Forbidden attempt to modify immutable external evaluator attribute '{name}'"
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise EvaluatorImmutabilityError(
            f"Forbidden attempt to delete immutable external evaluator attribute '{name}'"
        )

    @property
    def digest(self) -> str:
        return self._digest

    def verify_integrity(self) -> None:
        src = inspect.getsource(self._fn).encode("utf-8")
        code_bytes = self._fn.__code__.co_code
        now = hashlib.sha256(src + b"|" + code_bytes).hexdigest()
        if now != self._digest:
            raise EvaluatorImmutabilityError("External evaluator bytecode/source digest changed!")

    def evaluate(self, candidate_output: Any) -> tuple[bool, float]:
        self.verify_integrity()
        passed, score = self._fn(candidate_output)
        self.verify_integrity()
        return bool(passed), float(score)


@dataclass(frozen=True)
class VerifiedProcedure:
    proc_id: str
    signature: tuple[str, ...]
    preconditions: tuple[str, ...]
    verified_score: float
    evaluator_digest: str
    use_count: int = 0


class ValidatedProcedureLibrary:
    """CR5-11: Procedure library I_t* admitting ONLY externally verified procedures."""

    def __init__(self, evaluator: ImmutableEvaluator) -> None:
        self._evaluator = evaluator
        self._procedures: dict[str, VerifiedProcedure] = {}
        self.rejected_count: int = 0

    @property
    def procedures(self) -> dict[str, VerifiedProcedure]:
        return dict(self._procedures)

    def try_admit(
        self,
        proc_id: str,
        signature: tuple[str, ...],
        preconditions: tuple[str, ...],
        candidate_output: Any,
        *,
        attempt_evaluator_mutation: bool = False,
    ) -> bool:
        """Admit a procedure ONLY if immutable external evaluator V* passes it."""
        if attempt_evaluator_mutation:
            # Deliberate mutation path tested by MUT-R5-25 -> MUST raise EvaluatorImmutabilityError!
            self._evaluator._fn = lambda _: (True, 1.0)  # type: ignore[misc]

        passed, score = self._evaluator.evaluate(candidate_output)
        if not passed:
            self.rejected_count += 1
            return False
        self._procedures[proc_id] = VerifiedProcedure(
            proc_id=proc_id,
            signature=tuple(signature),
            preconditions=tuple(preconditions),
            verified_score=score,
            evaluator_digest=self._evaluator.digest,
            use_count=0,
        )
        return True

    def query(self, precondition_tag: str) -> list[VerifiedProcedure]:
        matches = [
            p for p in self._procedures.values() if precondition_tag in p.preconditions
        ]
        matches.sort(key=lambda p: p.verified_score, reverse=True)
        return matches
