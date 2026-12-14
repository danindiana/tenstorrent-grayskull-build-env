"""CLAR-Causal Round 6 — Conditional Advisory Contracts & Structured Advice (`CR6-06`).

Enforces Section 16 & Section 20 semantic contracts:
  - Exactly 10 valid AdviceType values (rejects invalid types: MUT-R6-22).
  - Strict separation between observational association, causal estimate, and verified fact
    (blocks promoting approximate estimates to VERIFIED_FACT: MUT-R6-21).
  - Mandatory preconditions for PROCEDURAL_RECOMMENDATION (never unconditional from one success).
  - First-class ABSTENTION (empty transmitted text, 0 tokens).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class AdviceType(str, Enum):
    OBSERVATION = "OBSERVATION"
    VERIFIED_FACT = "VERIFIED_FACT"
    PREDICTIVE_ASSOCIATION = "PREDICTIVE_ASSOCIATION"
    CAUSAL_EFFECT_ESTIMATE = "CAUSAL_EFFECT_ESTIMATE"
    PROCEDURAL_RECOMMENDATION = "PROCEDURAL_RECOMMENDATION"
    COUNTEREXAMPLE = "COUNTEREXAMPLE"
    UNVERIFIED_HYPOTHESIS = "UNVERIFIED_HYPOTHESIS"
    UNCERTAINTY_STATEMENT = "UNCERTAINTY_STATEMENT"
    VERIFICATION_REQUEST = "VERIFICATION_REQUEST"
    ABSTENTION = "ABSTENTION"


class CausalStatus(str, Enum):
    VERIFIED_CAUSAL = "VERIFIED_CAUSAL"
    INTERVENTIONAL_ESTIMATE = "INTERVENTIONAL_ESTIMATE"
    OBSERVATIONAL_ASSOC = "OBSERVATIONAL_ASSOC"
    UNVERIFIED = "UNVERIFIED"
    NONE = "NONE"


VALID_ADVICE_TYPES: frozenset[str] = frozenset(t.value for t in AdviceType)
VALID_CAUSAL_STATUSES: frozenset[str] = frozenset(s.value for s in CausalStatus)

VALID_DECISION_POINTS: frozenset[str] = frozenset(
    {
        "PRE_TASK",
        "POST_FIRST_OBS",
        "POST_FIRST_FAIL",
        "POST_REPEAT_FAIL",
        "PRE_DECISION",
        "VERIFICATION",
        "RECIPIENT_REQUESTED",
        "ADAPTIVE_LEARNED",
    }
)


@dataclass(frozen=True)
class StructuredAdvice:
    """Complete 17-field internal advisory provenance object (Section 16)."""

    advice_id: str
    recipient_id: str
    task_context_id: str
    decision_point: str
    advice_type: str  # Must be in VALID_ADVICE_TYPES
    content: str
    supporting_evidence: tuple[str, ...]
    known_preconditions: tuple[str, ...]
    known_failure_modes: tuple[str, ...]
    causal_evidence_status: str  # Must be in VALID_CAUSAL_STATUSES
    estimated_benefit: dict[str, float]
    estimated_harm: dict[str, float]
    uncertainty: dict[str, float]
    token_cost: int
    validity_conditions: tuple[str, ...]
    expiration: int | None
    abstain_flag: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EncodedMessage:
    """Transmitted message produced by encoder E_f(K_t, budget)."""

    advice_id: str
    format_id: str
    text: str
    estimated_tokens: int
    budget_tokens: int
    factual_invariant_digest: str
    preconditions_preserved: bool
    causal_status_preserved: bool


def validate_advisory_contract(advice: StructuredAdvice) -> None:
    """Enforce Section 20 semantic contracts (tested by MUT-R6-21 & MUT-R6-22)."""
    if advice.advice_type not in VALID_ADVICE_TYPES:
        raise ValueError(
            f"Invalid semantic advice_type {advice.advice_type!r}; "
            f"must be one of {sorted(VALID_ADVICE_TYPES)}"
        )
    if advice.causal_evidence_status not in VALID_CAUSAL_STATUSES:
        raise ValueError(
            f"Invalid causal_evidence_status {advice.causal_evidence_status!r}"
        )
    if advice.decision_point not in VALID_DECISION_POINTS:
        raise ValueError(f"Invalid decision_point {advice.decision_point!r}")

    if advice.advice_type == AdviceType.ABSTENTION.value:
        if not advice.abstain_flag:
            raise ValueError("ABSTENTION advice must set abstain_flag=True.")
        if advice.content.strip() != "" or advice.token_cost != 0:
            raise ValueError("ABSTENTION advice must have empty content and token_cost=0.")
        return

    if advice.abstain_flag:
        raise ValueError("Non-ABSTENTION advice cannot have abstain_flag=True.")

    # MUT-R6-21: Do NOT allow approximate/observational/unverified estimates to be labeled VERIFIED_FACT
    if advice.advice_type == AdviceType.VERIFIED_FACT.value:
        if advice.causal_evidence_status != CausalStatus.VERIFIED_CAUSAL.value:
            raise TypeError(
                f"Contract violation: cannot transmit {advice.causal_evidence_status} as VERIFIED_FACT."
            )

    # Do NOT allow predictive association to claim VERIFIED_CAUSAL status
    if advice.advice_type == AdviceType.PREDICTIVE_ASSOCIATION.value:
        if advice.causal_evidence_status == CausalStatus.VERIFIED_CAUSAL.value:
            raise TypeError(
                "Contract violation: PREDICTIVE_ASSOCIATION cannot claim VERIFIED_CAUSAL status."
            )

    # Do NOT allow procedural recommendations without explicit preconditions
    if advice.advice_type == AdviceType.PROCEDURAL_RECOMMENDATION.value:
        if not advice.known_preconditions or all(not p.strip() for p in advice.known_preconditions):
            raise ValueError(
                "Contract violation: PROCEDURAL_RECOMMENDATION requires explicit known_preconditions."
            )

    # Enforce OBSERVATION and CAUSAL_EFFECT_ESTIMATE causal-status contracts (Audit LOW-03)
    if advice.advice_type == AdviceType.OBSERVATION.value:
        if advice.causal_evidence_status not in {
            CausalStatus.OBSERVATIONAL_ASSOC.value,
            CausalStatus.VERIFIED_CAUSAL.value,
        }:
            raise TypeError(
                f"Contract violation: OBSERVATION requires OBSERVATIONAL_ASSOC or VERIFIED_CAUSAL, got {advice.causal_evidence_status}."
            )

    if advice.advice_type == AdviceType.CAUSAL_EFFECT_ESTIMATE.value:
        if advice.causal_evidence_status not in {
            CausalStatus.INTERVENTIONAL_ESTIMATE.value,
            CausalStatus.VERIFIED_CAUSAL.value,
        }:
            raise TypeError(
                f"Contract violation: CAUSAL_EFFECT_ESTIMATE requires INTERVENTIONAL_ESTIMATE or VERIFIED_CAUSAL, got {advice.causal_evidence_status}."
            )

    # Uncertainty statement must not claim zero uncertainty
    if advice.advice_type == AdviceType.UNCERTAINTY_STATEMENT.value:
        if advice.causal_evidence_status == CausalStatus.VERIFIED_CAUSAL.value:
            raise TypeError(
                "Contract violation: UNCERTAINTY_STATEMENT cannot claim VERIFIED_CAUSAL certainty."
            )
