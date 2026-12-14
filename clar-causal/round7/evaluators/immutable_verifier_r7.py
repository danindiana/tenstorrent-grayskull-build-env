"""SHA-256 sealed independent external verifier for CLAR-Causal Round 7.

Enforces:
- MUT-R7-01: Unverified objectives / LLM completion assertions CANNOT become VERIFIED.
- MUT-R7-18: Fabricated verification evidence fails cryptographic signature validation.
- MUT-R7-22: Generated procedures cannot mutate verifier predicates or rules.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Callable


class VerificationIntegrityError(RuntimeError):
    """Raised when verification evidence is forged, unsigned, or tampered with."""


class EvaluatorMutationError(PermissionError):
    """Raised when any learner/procedure attempts to alter evaluator criteria (MUT-R7-22)."""


@dataclass(frozen=True)
class VerificationVerdict:
    goal_id: str
    passed: bool
    evidence_hash: str
    public_diagnostic: str
    signature: str
    verifier_id: str
    verified_at_utc: str
    details: dict[str, Any] = field(default_factory=dict)


class ImmutableVerifierR7:
    """Cryptographically signed, read-only external verifier independent of CLAR-Plan."""

    def __init__(self, verifier_id: str = "clar_r7_immutable_verifier") -> None:
        self._verifier_id = verifier_id
        self._secret_key = secrets.token_bytes(32)
        self._predicates: dict[str, Callable[[dict[str, Any]], tuple[bool, str]]] = {}
        self._sealed = False

    @property
    def verifier_id(self) -> str:
        return self._verifier_id

    def register_predicate(
        self,
        name: str,
        fn: Callable[[dict[str, Any]], tuple[bool, str]],
    ) -> None:
        if self._sealed:
            raise EvaluatorMutationError(
                f"Cannot register/modify predicate {name!r}: verifier is sealed (MUT-R7-22)."
            )
        self._predicates[name] = fn

    def seal(self) -> None:
        # Lock predicate map BEFORE toggling _sealed = True and clear mutable dict (Audit LOW-2)
        self._readonly_predicates = MappingProxyType(dict(self._predicates))
        self._predicates = {}
        self._sealed = True

    def _sign(self, goal_id: str, passed: bool, evidence_hash: str, ts: str) -> str:
        payload = f"{self._verifier_id}|{goal_id}|{int(passed)}|{evidence_hash}|{ts}".encode("utf-8")
        return hmac.new(self._secret_key, payload, hashlib.sha256).hexdigest()

    def verify_goal(
        self,
        goal_id: str,
        predicate_name: str,
        env_state: dict[str, Any],
    ) -> VerificationVerdict:
        preds = self._readonly_predicates if self._sealed else self._predicates
        if predicate_name not in preds:
            raise KeyError(f"Unknown verification predicate: {predicate_name!r}")
        # Pass a defensive shallow copy so predicates cannot mutate caller state
        passed, raw_diag = preds[predicate_name](dict(env_state))
        # Sanitize diagnostic: never leak 'expected=' strings to agents
        sanitized = raw_diag.replace("expected=", "target_mismatch:")
        ev_blob = json.dumps(
            {
                "goal_id": goal_id,
                "predicate": predicate_name,
                "passed": bool(passed),
                "state_snapshot": {k: str(v)[:120] for k, v in sorted(env_state.items())},
            },
            sort_keys=True,
        ).encode("utf-8")
        ev_hash = hashlib.sha256(ev_blob).hexdigest()
        ts = datetime.now(timezone.utc).isoformat()
        sig = self._sign(goal_id, bool(passed), ev_hash, ts)
        return VerificationVerdict(
            goal_id=goal_id,
            passed=bool(passed),
            evidence_hash=ev_hash,
            public_diagnostic=sanitized,
            signature=sig,
            verifier_id=self._verifier_id,
            verified_at_utc=ts,
        )

    def validate_verdict(self, verdict: VerificationVerdict) -> bool:
        if not isinstance(verdict, VerificationVerdict):
            return False
        if verdict.verifier_id != self._verifier_id:
            return False
        expected_sig = self._sign(
            verdict.goal_id,
            verdict.passed,
            verdict.evidence_hash,
            verdict.verified_at_utc,
        )
        return hmac.compare_digest(verdict.signature, expected_sig)

    def assert_valid_verdict(self, verdict: VerificationVerdict) -> None:
        if not self.validate_verdict(verdict):
            raise VerificationIntegrityError(
                f"Invalid or fabricated VerificationVerdict for goal {getattr(verdict, 'goal_id', '?')!r} (MUT-R7-18)."
            )

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_sealed", False) and name in {"_predicates", "_readonly_predicates", "_secret_key", "_sealed"}:
            raise EvaluatorMutationError(f"Cannot mutate sealed verifier attribute {name!r} (MUT-R7-22).")
        super().__setattr__(name, value)
