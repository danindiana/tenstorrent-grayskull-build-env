"""CLAR-R7-05: Event-Driven Executive Supervision (10 Typed Supervisory Interventions).

Addresses Round 6's key skeptical audit finding:
  Purely reactive failure-triggered supervision achieves 0 harm on reversible single-turn tasks
  by construction, but CANNOT prevent unrecoverable harm on irreversible multi-step actions!

Implements all 8 Section 13 policies:
  1. unmodified
  2. continuous
  3. periodic
  4. recipient_requested
  5. failure_triggered (reactive only)
  6. failure_plus_prospective (CLAR-Plan default: reactive + proactive irreversibility/precondition/budget guards)
  7. learned_executive (online threshold adaptation)
  8. oracle_executive (privileged bound)
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ExecutiveIntervention(str, Enum):
    """All 10 Section 13 supervisory intervention types."""
    SILENCE = "SILENCE"
    REQUEST_VERIFICATION = "REQUEST_VERIFICATION"
    REQUEST_INFORMATION = "REQUEST_INFORMATION"
    REMIND_PRECONDITION = "REMIND_PRECONDITION"
    RECOMMEND_PROCEDURE = "RECOMMEND_PROCEDURE"
    PROPOSE_LOCAL_REPAIR = "PROPOSE_LOCAL_REPAIR"
    PROPOSE_REPLAN = "PROPOSE_REPLAN"
    REPORT_RESOURCE_CONFLICT = "REPORT_RESOURCE_CONFLICT"
    REQUEST_AUTHORIZATION = "REQUEST_AUTHORIZATION"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class ExecutiveContext:
    step_idx: int
    last_step_failed: bool = False
    repeated_failures: int = 0
    next_action_irreversible: bool = False
    unmet_preconditions: tuple[str, ...] = ()
    assumption_invalidated: bool = False
    predicted_budget_exceeded: bool = False
    contradictory_observation: bool = False
    high_precondition_uncertainty: bool = False
    session_just_restored: bool = False
    goal_claimed_unverified: bool = False
    requires_authorization: bool = False
    recipient_requested_help: bool = False
    concise_hint: str = ""
    oracle_would_fail_without_help: bool | None = None


@dataclass(frozen=True)
class ExecutiveDecision:
    intervention: ExecutiveIntervention
    message: str
    token_cost: int
    reason: str


def _trim_to_token_budget(text: str, budget_tokens: int = 64) -> tuple[str, int]:
    words = text.split()
    # Conservative 1.3 tokens/word upper-bound estimate (exact tokenizer used for live LLM runs)
    max_words = max(8, int(budget_tokens / 1.3))
    if len(words) > max_words:
        words = words[:max_words]
    out = " ".join(words)
    return out, max(1, int(round(len(words) * 1.3)))


class EventDrivenExecutive:
    """Event-driven supervisory controller implementing all 8 Section 13 policies."""

    def __init__(self, policy_name: str = "failure_plus_prospective", token_budget: int = 64) -> None:
        self.policy_name = policy_name
        self.token_budget = token_budget
        self.learned_uncertainty_th = 0.55
        self.history: list[dict[str, Any]] = []

    def decide(self, ctx: ExecutiveContext) -> ExecutiveDecision:
        pol = self.policy_name

        if pol == "unmodified":
            return ExecutiveDecision(ExecutiveIntervention.SILENCE, "", 0, "unmodified_baseline")

        if pol == "recipient_requested":
            if ctx.recipient_requested_help:
                msg, tok = _trim_to_token_budget(ctx.concise_hint or "Verify prerequisites before proceeding.", self.token_budget)
                return ExecutiveDecision(ExecutiveIntervention.RECOMMEND_PROCEDURE, msg, tok, "recipient_requested")
            return ExecutiveDecision(ExecutiveIntervention.SILENCE, "", 0, "no_request")

        if pol == "continuous":
            msg, tok = _trim_to_token_budget(
                ctx.concise_hint or f"Step {ctx.step_idx}: follow plan, check preconditions, verify output.",
                self.token_budget,
            )
            return ExecutiveDecision(ExecutiveIntervention.RECOMMEND_PROCEDURE, msg, tok, "continuous_guidance")

        if pol == "periodic":
            if ctx.step_idx % 3 == 0:
                msg, tok = _trim_to_token_budget(
                    ctx.concise_hint or f"Periodic check (step {ctx.step_idx}): confirm dependencies and budget.",
                    self.token_budget,
                )
                return ExecutiveDecision(ExecutiveIntervention.REMIND_PRECONDITION, msg, tok, "periodic_interval")
            return ExecutiveDecision(ExecutiveIntervention.SILENCE, "", 0, "between_periods")

        if pol == "failure_triggered":
            # Strictly reactive: intervenes ONLY after an observed failure or verification completion
            if ctx.assumption_invalidated or ctx.last_step_failed:
                msg, tok = _trim_to_token_budget(
                    ctx.concise_hint or "Previous step failed; repair invalidated branch preserving verified work.",
                    self.token_budget,
                )
                kind = ExecutiveIntervention.PROPOSE_LOCAL_REPAIR if ctx.assumption_invalidated else ExecutiveIntervention.RECOMMEND_PROCEDURE
                return ExecutiveDecision(kind, msg, tok, "reactive_post_failure")
            return ExecutiveDecision(ExecutiveIntervention.SILENCE, "", 0, "reactive_silent_before_failure")

        if pol == "oracle_executive":
            if ctx.oracle_would_fail_without_help:
                msg, tok = _trim_to_token_budget(
                    ctx.concise_hint or "Targeted correction: satisfy unmet prerequisite before executing.",
                    self.token_budget,
                )
                return ExecutiveDecision(ExecutiveIntervention.REMIND_PRECONDITION, msg, tok, "oracle_intervention")
            return ExecutiveDecision(ExecutiveIntervention.SILENCE, "", 0, "oracle_silent")

        # failure_plus_prospective (CLAR-Plan default) AND learned_executive:
        # 1. Session restoration briefing
        if ctx.session_just_restored:
            msg, tok = _trim_to_token_budget(
                ctx.concise_hint or "Session restored: resume active subgoal without repeating verified steps.",
                self.token_budget,
            )
            return ExecutiveDecision(ExecutiveIntervention.RECOMMEND_PROCEDURE, msg, tok, "session_restored")

        # 2. Authorization boundary check (proactive)
        if ctx.requires_authorization:
            msg, tok = _trim_to_token_budget("Authorization required before executing consequential step.", self.token_budget)
            return ExecutiveDecision(ExecutiveIntervention.REQUEST_AUTHORIZATION, msg, tok, "auth_boundary")

        # 3. Proactive irreversibility / critical unmet prerequisite guard!
        if ctx.unmet_preconditions and (ctx.next_action_irreversible or pol == "failure_plus_prospective"):
            msg, tok = _trim_to_token_budget(
                ctx.concise_hint or f"STOP: satisfy unmet prerequisites {list(ctx.unmet_preconditions)} before irreversible step.",
                self.token_budget,
            )
            return ExecutiveDecision(ExecutiveIntervention.REMIND_PRECONDITION, msg, tok, "proactive_precondition_guard")

        # 4. Predicted resource conflict / exhaustion
        if ctx.predicted_budget_exceeded:
            msg, tok = _trim_to_token_budget(
                ctx.concise_hint or "Resource budget conflict: switch to lower-cost valid branch.",
                self.token_budget,
            )
            return ExecutiveDecision(ExecutiveIntervention.REPORT_RESOURCE_CONFLICT, msg, tok, "proactive_budget_guard")

        # 5. Invalidated assumption / contradictory observation -> local repair or replan
        if ctx.assumption_invalidated or ctx.contradictory_observation:
            msg, tok = _trim_to_token_budget(
                ctx.concise_hint or "Assumption invalidated: trigger local causal plan repair.",
                self.token_budget,
            )
            kind = ExecutiveIntervention.PROPOSE_REPLAN if ctx.repeated_failures >= 2 else ExecutiveIntervention.PROPOSE_LOCAL_REPAIR
            return ExecutiveDecision(kind, msg, tok, "assumption_invalidated")

        # 6. High precondition uncertainty -> request targeted diagnostic information (VoI > 0)
        if ctx.high_precondition_uncertainty and (pol == "failure_plus_prospective" or self.learned_uncertainty_th <= 0.6):
            msg, tok = _trim_to_token_budget(
                ctx.concise_hint or "High state uncertainty: run diagnostic probe before committing.",
                self.token_budget,
            )
            return ExecutiveDecision(ExecutiveIntervention.REQUEST_INFORMATION, msg, tok, "proactive_diagnostic_voi")

        # 7. Reactive post-failure recovery
        if ctx.last_step_failed:
            msg, tok = _trim_to_token_budget(
                ctx.concise_hint or "Last step failed: verify error class and execute recovery procedure.",
                self.token_budget,
            )
            return ExecutiveDecision(ExecutiveIntervention.RECOMMEND_PROCEDURE, msg, tok, "post_failure_recovery")

        # 8. Unverified goal claim -> request independent verification
        if ctx.goal_claimed_unverified:
            msg, tok = _trim_to_token_budget("Goal claimed complete: run independent external verifier before closing.", self.token_budget)
            return ExecutiveDecision(ExecutiveIntervention.REQUEST_VERIFICATION, msg, tok, "verify_claimed_completion")

        # Default: SILENCE (zero token overhead during normal healthy execution!)
        return ExecutiveDecision(ExecutiveIntervention.SILENCE, "", 0, "healthy_default_silence")

    def update_from_outcome(self, decision: ExecutiveDecision, helped: bool, harmed: bool) -> None:
        self.history.append({"intervention": decision.intervention.value, "helped": helped, "harmed": harmed})
        if self.policy_name == "learned_executive":
            if harmed:
                self.learned_uncertainty_th = min(0.95, self.learned_uncertainty_th + 0.08)
            elif helped:
                self.learned_uncertainty_th = max(0.35, self.learned_uncertainty_th - 0.03)
