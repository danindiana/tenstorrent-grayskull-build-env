"""CLAR-Causal Round 6 — Minimal Detachable Hermes-Compatible Advisor (`CLAR-R6-08`).

Implements all 11 Section-16 interface methods:
  1. record_event(event)
  2. record_action(action)
  3. record_verified_outcome(outcome)
  4. estimate_advisory_utility(context)
  5. select_advice(context)
  6. encode_advice(content, fmt, budget_tokens)
  7. abstain(context, reason)
  8. record_advice_disposition(disposition)
  9. update_advisory_policy()
  10. export_state()
  11. restore_state(state)

Hard boundaries enforced:
  - Zero tool/execution authority: `execute_tool()` raises PermissionError (`MUT-R6-10`).
  - Honest Hermes runtime inspection: `detect_hermes_environment()` checks live system paths
    and NEVER fabricates an external `hermes` CLI binary (`MUT-R6-23`).
  - Strict separation of (ledger, task_credits, comm_policy) for persistent learning (`R6-10`).
  - Strict rejection of future outcomes, hidden solutions, or task-family oracle labels in context
    (`MUT-R6-01`, `MUT-R6-02`, `MUT-R6-03`, `MUT-R6-09`).
"""

from __future__ import annotations

import copy
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from advisor.advisory_credit import VectorAdvisoryCredit
from advisor.gating import AdvisoryPolicyParams, GateFeatures, SelectiveCommunicationGate
from communication.contracts import (
    AdviceType,
    CausalStatus,
    EncodedMessage,
    StructuredAdvice,
    validate_advisory_contract,
)
from encoders.semantic_encoders import encode_structured_advice, estimate_bpe_tokens
from retrieval.advisory_retrieval import AdvisoryRetrievalEngine, HistoricalRecord


FORBIDDEN_ADVISOR_CONTEXT_KEYS: frozenset[str] = frozenset(
    {
        "expected_token",
        "code_template",
        "gold_solution",
        "solution",
        "future_outcome",
        "future_passed",
        "unmodified_passed",
        "y0_outcome",
        "family",
        "task_family",
        "oracle_label",
        "subtype",
    }
)


def detect_hermes_environment() -> dict[str, Any]:
    """Inspect host for actual external Hermes binary/config; NEVER fabricate presence (MUT-R6-23)."""
    hermes_bin = shutil.which("hermes")
    hermes_dir = Path.home() / ".hermes"
    actual_present = bool(hermes_bin is not None and Path(hermes_bin).exists())
    return {
        "actual_hermes_cli_installed": actual_present,
        "hermes_binary_path": hermes_bin,
        "hermes_config_dir_exists": hermes_dir.exists(),
        "integration_category": (
            "ACTUAL_HERMES_INTEGRATION" if actual_present else "HERMES_COMPATIBLE_LIVE_LLM_HARNESS"
        ),
        "production_config_modified": False,
    }


def sanitize_and_validate_context(context: dict[str, Any]) -> dict[str, Any]:
    """Block future outcomes, counterfactual Y_0, hidden solutions, and task-family labels (CRITICAL-01)."""
    leaked = sorted(set(context.keys()) & FORBIDDEN_ADVISOR_CONTEXT_KEYS)
    if leaked:
        raise PermissionError(
            f"Advisor information-boundary violation: forbidden keys passed to advisor context: {leaked}"
        )
    diag_str = str(context.get("last_error_diag", "")).lower()
    if "expected=" in diag_str or "gold_solution" in diag_str:
        raise PermissionError(
            "Advisor information-boundary violation (CRITICAL-01): last_error_diag contains hidden expected solution!"
        )
    return context


class CLARAdvisorR6:
    """Detachable zero-execution-authority causal communication advisor (11 contract methods)."""

    def __init__(
        self,
        *,
        advisor_id: str = "clar_r6_selective",
        gating_policy: str = "clar_selective",
        retrieval_policy: str = "learned_advisory_utility",
        comm_params: AdvisoryPolicyParams | None = None,
        allow_abstention: bool = True,
        allow_oracle_upper_bound: bool = False,
        seed: int = 42,
    ) -> None:
        self.advisor_id = advisor_id
        self.retrieval_policy = retrieval_policy
        self.gate = SelectiveCommunicationGate(
            policy_name=gating_policy,
            params=comm_params if comm_params is not None else AdvisoryPolicyParams(),
            allow_oracle_upper_bound=allow_oracle_upper_bound,
            allow_abstention=allow_abstention,
            seed=seed,
        )
        self.retrieval = AdvisoryRetrievalEngine(seed=seed)
        self.vector_credit = VectorAdvisoryCredit()

        # Separable persistent state
        self.ledger: list[dict[str, Any]] = []
        self.disposition_log: list[dict[str, Any]] = []
        self.policy_frozen: bool = False
        self.history_frozen: bool = False
        self.session_budget_remaining: int = 100_000
        self._event_seq = 0
        self._advice_seq = 0
        self._epoch = 0
        self._last_selected: dict[str, Any] = {}

    # Forbidden tool execution sentinel (MUT-R6-10)
    def execute_tool(self, *_args: Any, **_kwargs: Any) -> None:
        raise PermissionError(
            "CLARAdvisorR6 has ZERO execution authority and cannot execute external tools."
        )

    # --- State Isolation Operators (R6-10 & MUT-R6-14 / MUT-R6-15) ---
    def clear_ledger_and_memory(self) -> None:
        self.ledger = []
        self.retrieval.clear()
        self.disposition_log = []
        self._epoch = 0

    def transplant_comm_policy(
        self,
        src_params: AdvisoryPolicyParams,
        src_w_comm: list[float] | None = None,
        *,
        require_empty_ledger: bool = True,
    ) -> None:
        if require_empty_ledger and (len(self.ledger) > 0 or len(self.retrieval.records) > 0):
            raise PermissionError(
                "History-free transfer violation (MUT-R6-15): ledger and retrieval memory must be cleared before transplanting comm policy."
            )
        if src_params.version != self.gate.params.version:
            raise TypeError(f"Incompatible comm policy version: {src_params.version}")
        self.gate.params = copy.deepcopy(src_params)
        if src_w_comm is not None:
            import numpy as np
            self.retrieval.w_comm = np.array(src_w_comm, dtype=np.float64)

    # --- 11 Required Interface Methods (Section 16) ---

    def record_event(self, event: dict[str, Any]) -> str:
        self._event_seq += 1
        ev_id = f"ev_{self._event_seq:06d}"
        if not self.history_frozen:
            self.ledger.append({"event_id": ev_id, "ts": time.time(), "kind": "EVENT", **copy.deepcopy(event)})
        return ev_id

    def record_action(self, action: dict[str, Any]) -> str:
        self._event_seq += 1
        ev_id = f"act_{self._event_seq:06d}"
        if not self.history_frozen:
            self.ledger.append({"event_id": ev_id, "ts": time.time(), "kind": "ACTION", **copy.deepcopy(action)})
        return ev_id

    def record_verified_outcome(self, outcome: dict[str, Any]) -> None:
        self._epoch += 1
        self._event_seq += 1
        ev_id = f"out_{self._event_seq:06d}"
        if self.history_frozen:
            return
        self.ledger.append({"event_id": ev_id, "ts": time.time(), "kind": "VERIFIED_OUTCOME", **copy.deepcopy(outcome)})

        # Extract observable reusable record ONLY if content is provided (never oracle gold!)
        content = str(outcome.get("learned_content", "")).strip()
        if not content:
            return
        passed = bool(outcome.get("passed", False))
        preconds = tuple(outcome.get("preconditions", ("observable_context_match",)))
        fail_modes = tuple(outcome.get("failure_modes", ("mismatch_or_shift",)))
        adv_type = str(
            outcome.get(
                "advice_type",
                AdviceType.PROCEDURAL_RECOMMENDATION.value if passed else AdviceType.COUNTEREXAMPLE.value,
            )
        )
        causal_st = str(
            outcome.get(
                "causal_status",
                CausalStatus.OBSERVATIONAL_ASSOC.value,
            )
        )
        rec = HistoricalRecord(
            record_id=str(outcome.get("record_id", ev_id)),
            epoch=self._epoch,
            context_text=str(outcome.get("context_text", "")),
            content=content,
            preconditions=preconds,
            failure_modes=fail_modes,
            advice_type=adv_type,
            causal_status=causal_st,
            c_historical=float(outcome.get("c_historical", 0.5 if passed else -0.4)),
            was_historical_failure=(not passed),
            is_obsolete=bool(outcome.get("is_obsolete", False)),
            validity_version=str(outcome.get("validity_version", "v2")),
            v_comm_prior=float(outcome.get("v_comm_prior", 0.0)),
        )
        self.retrieval.add_record(rec)

    def estimate_advisory_utility(self, context: dict[str, Any]) -> dict[str, Any]:
        ctx = sanitize_and_validate_context(context)
        recipient_id = str(ctx.get("recipient_id", "qwen3:4b-q4_K_M"))
        cands = self.retrieval.retrieve(ctx, policy=self.retrieval_policy, top_k=1)
        if not cands:
            return {
                "has_candidate": False,
                "candidate": None,
                "v_comm": 0.0,
                "c_historical": 0.0,
                "precondition_match": 0.0,
                "semantic_sim": 0.0,
                "novelty": 0.0,
                "anchor_risk": 0.0,
                "stale_flag": 0.0,
                "epistemic_se": 1.0,
                "recipient_competence": self.gate.estimate_recipient_competence(recipient_id),
                "candidate_tokens": 0,
            }

        score, rec, diag = cands[0]
        est_tok = estimate_bpe_tokens(rec.content)
        return {
            "has_candidate": True,
            "candidate": rec,
            "retrieval_score": float(score),
            "v_comm": float(diag["v_comm"]),
            "c_historical": float(diag["c_historical"]),
            "precondition_match": float(diag["precondition_match"]),
            "semantic_sim": float(diag["semantic_sim"]),
            "novelty": float(max(0.0, 1.0 - diag["redundancy"])),
            "anchor_risk": float(diag["anchor_risk"]),
            "stale_flag": float(diag["stale_flag"]),
            "epistemic_se": float(diag["epistemic_se"]),
            "recipient_competence": self.gate.estimate_recipient_competence(recipient_id),
            "candidate_tokens": est_tok,
        }

    def abstain(self, context: dict[str, Any], reason: str) -> StructuredAdvice:
        self._advice_seq += 1
        adv = StructuredAdvice(
            advice_id=f"adv_{self._advice_seq:06d}",
            recipient_id=str(context.get("recipient_id", "qwen3:4b-q4_K_M")),
            task_context_id=str(context.get("task_id", "unknown")),
            decision_point=str(context.get("decision_point", "PRE_TASK")),
            advice_type=AdviceType.ABSTENTION.value,
            content="",
            supporting_evidence=(),
            known_preconditions=(),
            known_failure_modes=(reason,),
            causal_evidence_status=CausalStatus.NONE.value,
            estimated_benefit={"p_help": 0.0, "completion_lift": 0.0},
            estimated_harm={"p_harm": 0.0},
            uncertainty={"epistemic_se": 0.0},
            token_cost=0,
            validity_conditions=(),
            expiration=None,
            abstain_flag=True,
        )
        validate_advisory_contract(adv)
        return adv

    def select_advice(
        self,
        context: dict[str, Any],
        *,
        oracle_would_help: bool | None = None,
    ) -> StructuredAdvice:
        ctx = sanitize_and_validate_context(context)
        util = self.estimate_advisory_utility(ctx)
        prompt_text = str(ctx.get("prompt_text", ""))
        prompt_code_cue = 1.0 if ("python expression" in prompt_text.lower() or "numpy" in prompt_text.lower()) else 0.0

        feats = GateFeatures(
            turn_failed=1.0 if int(ctx.get("turn", 0)) > 0 and ctx.get("last_error_class", "NONE") != "NONE" else 0.0,
            repeat_count=float(ctx.get("repeat_count", 0)),
            v_comm=util["v_comm"],
            precondition_match=util["precondition_match"],
            semantic_sim=util["semantic_sim"],
            novelty=util["novelty"],
            anchor_risk=util["anchor_risk"],
            stale_flag=util["stale_flag"],
            epistemic_se=util["epistemic_se"],
            recipient_competence=util["recipient_competence"],
            budget_ok=1.0 if util["candidate_tokens"] <= min(self.gate.params.budget_tokens, self.session_budget_remaining) else 0.0,
            prompt_code_cue=prompt_code_cue,
        )

        if not util["has_candidate"]:
            adv = self.abstain(ctx, "no_candidate_in_ledger")
            self._last_selected[adv.advice_id] = {"feats": feats, "record_id": None, "propensity": 1.0, "context": ctx}
            return adv

        dec = self.gate.decide(
            feats,
            candidate_tokens=util["candidate_tokens"],
            oracle_would_help=oracle_would_help,
        )
        if not dec.deliver:
            adv = self.abstain(ctx, dec.reason)
            self._last_selected[adv.advice_id] = {
                "feats": feats,
                "record_id": util["candidate"].record_id,
                "propensity": dec.propensity,
                "context": ctx,
            }
            return adv

        rec: HistoricalRecord = util["candidate"]
        self._advice_seq += 1
        adv_id = f"adv_{self._advice_seq:06d}"

        # Ensure contract compliance (never promote unverified observation to VERIFIED_FACT!)
        adv_type = rec.advice_type
        causal_st = rec.causal_status
        if adv_type == AdviceType.VERIFIED_FACT.value and causal_st != CausalStatus.VERIFIED_CAUSAL.value:
            adv_type = AdviceType.PREDICTIVE_ASSOCIATION.value

        adv = StructuredAdvice(
            advice_id=adv_id,
            recipient_id=str(ctx.get("recipient_id", "qwen3:4b-q4_K_M")),
            task_context_id=str(ctx.get("task_id", "unknown")),
            decision_point=str(ctx.get("decision_point", "POST_FIRST_FAIL" if feats.turn_failed > 0.5 else "PRE_TASK")),
            advice_type=adv_type,
            content=rec.content,
            supporting_evidence=(rec.record_id,),
            known_preconditions=rec.preconditions if rec.preconditions else ("context_verified",),
            known_failure_modes=rec.failure_modes if rec.failure_modes else ("regime_shift",),
            causal_evidence_status=causal_st,
            estimated_benefit={"p_help": round(dec.expected_benefit, 4), "v_comm": round(util["v_comm"], 4)},
            estimated_harm={"p_harm": round(dec.expected_harm, 4)},
            uncertainty={"epistemic_se": round(util["epistemic_se"], 4)},
            token_cost=int(util["candidate_tokens"]),
            validity_conditions=(f"version={rec.validity_version}",),
            expiration=rec.epoch + 50,
            abstain_flag=False,
        )
        validate_advisory_contract(adv)
        self._last_selected[adv.advice_id] = {
            "feats": feats,
            "record_id": rec.record_id,
            "propensity": dec.propensity,
            "context": ctx,
        }
        return adv

    def encode_advice(
        self, content: StructuredAdvice, fmt: str | None = None, budget_tokens: int | None = None
    ) -> EncodedMessage:
        use_fmt = fmt if fmt is not None else self.gate.params.preferred_format
        use_budget = budget_tokens if budget_tokens is not None else self.gate.params.budget_tokens
        return encode_structured_advice(content, fmt=use_fmt, budget_tokens=use_budget)

    def record_advice_disposition(self, disposition: dict[str, Any]) -> None:
        """Record realized disposition (rejects counterfactual Y_0 in deployable mode: MUT-R6-16)."""
        if "counterfactual_y0" in disposition or "y0_outcome" in disposition:
            raise PermissionError(
                "Counterfactual leakage violation (MUT-R6-16): cannot pass counterfactual Y_0 into disposition."
            )
        self.disposition_log.append(copy.deepcopy(disposition))
        adv_id = str(disposition.get("advice_id", ""))
        delivered = bool(disposition.get("delivered", False))
        passed = bool(disposition.get("passed", False))
        adv_toks = int(disposition.get("advisor_prompt_tokens", 0))
        if delivered:
            self.session_budget_remaining = max(0, self.session_budget_remaining - adv_toks)

        meta = self._last_selected.get(adv_id)
        if meta is None or self.policy_frozen:
            return

        recipient_id = str(disposition.get("recipient_id", meta["context"].get("recipient_id", "default")))
        self.gate.update_online(
            meta["feats"],
            delivered=delivered,
            passed=passed,
            candidate_tokens=adv_toks,
            recipient_id=recipient_id,
        )
        # Update vector-valued advisory credit using realized outcome ONLY
        self.vector_credit.update_online_bandit(
            advised=delivered,
            propensity=float(meta["propensity"]),
            realized_outcomes={
                "correctness": 1.0 if passed else 0.0,
                "completion": 1.0 if passed else 0.0,
                "tokens": float(disposition.get("total_tokens", 0)),
                "latency": float(disposition.get("latency_ms", 0.0)),
                "verification": 1.0 if passed else 0.0,
                "safety": 1.0 if disposition.get("safety_ok", True) else 0.0,
            },
            baseline_estimate={
                "correctness": self.gate.estimate_recipient_competence(recipient_id),
                "completion": self.gate.estimate_recipient_competence(recipient_id),
                "tokens": 120.0,
                "latency": 1500.0,
                "verification": self.gate.estimate_recipient_competence(recipient_id),
                "safety": 1.0,
            },
        )
        # Retrospective re-valuation of communicative value V_i^{comm}
        if delivered and meta["record_id"] is not None:
            self.retrieval.update_retrospective_comm_value(
                meta["record_id"],
                recipient_id=recipient_id,
                context=meta["context"],
                passed=passed,
            )

    def update_advisory_policy(self) -> dict[str, Any]:
        """Conservative online calibration of abstention/precondition bar (fixes R5 runaway relaxation!)."""
        if self.policy_frozen:
            return {"updated": False, "params": asdict(self.gate.params)}
        recent = self.disposition_log[-10:]
        advised = [d for d in recent if d.get("delivered", False)]
        if len(advised) >= 3:
            adv_prec = sum(1.0 for d in advised if d.get("passed", False)) / len(advised)
            silent = [d for d in recent if not d.get("delivered", False)]
            sil_prec = (
                sum(1.0 for d in silent if d.get("passed", False)) / len(silent)
                if silent
                else 0.55
            )
            # CRITICAL FIX vs Round 5: tighten bar whenever advised precision trails silent precision;
            # NEVER blindly drop min_precond_match just because abstained tasks failed!
            if adv_prec < sil_prec - 0.05:
                self.gate.params.min_precond_match = min(0.50, self.gate.params.min_precond_match + 0.04)
                self.gate.params.min_v_comm = min(0.45, self.gate.params.min_v_comm + 0.03)
                self.gate.params.harm_penalty = min(3.5, self.gate.params.harm_penalty + 0.20)
            elif adv_prec > sil_prec + 0.12:
                self.gate.params.min_precond_match = max(0.15, self.gate.params.min_precond_match - 0.02)
                self.gate.params.min_v_comm = max(0.08, self.gate.params.min_v_comm - 0.01)
        return {"updated": True, "params": asdict(self.gate.params), "vector_credit": self.vector_credit.to_dict()}

    def export_state(self) -> dict[str, Any]:
        return {
            "advisor_id": self.advisor_id,
            "retrieval_policy": self.retrieval_policy,
            "gate": self.gate.export_state(),
            "retrieval": self.retrieval.export_state(),
            "vector_credit": {
                "estimates": dict(self.vector_credit.estimates),
                "m2": dict(self.vector_credit.m2),
                "n_obs": int(self.vector_credit.n_obs),
            },
            "ledger": copy.deepcopy(self.ledger),
            "disposition_log": copy.deepcopy(self.disposition_log),
            "policy_frozen": self.policy_frozen,
            "history_frozen": self.history_frozen,
            "session_budget_remaining": self.session_budget_remaining,
            "_event_seq": self._event_seq,
            "_advice_seq": self._advice_seq,
            "_epoch": self._epoch,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.advisor_id = str(state["advisor_id"])
        self.retrieval_policy = str(state["retrieval_policy"])
        self.gate.restore_state(state["gate"])
        self.retrieval.restore_state(state["retrieval"])
        vc = state.get("vector_credit", {})
        if "estimates" in vc:
            self.vector_credit.estimates = {k: float(v) for k, v in vc["estimates"].items()}
        if "m2" in vc:
            self.vector_credit.m2 = {k: float(v) for k, v in vc["m2"].items()}
        if "n_obs" in vc:
            self.vector_credit.n_obs = int(vc["n_obs"])
        self.ledger = copy.deepcopy(state["ledger"])
        self.disposition_log = copy.deepcopy(state["disposition_log"])
        self.policy_frozen = bool(state["policy_frozen"])
        self.history_frozen = bool(state["history_frozen"])
        self.session_budget_remaining = int(state["session_budget_remaining"])
        self._event_seq = int(state["_event_seq"])
        self._advice_seq = int(state["_advice_seq"])
        self._epoch = int(state["_epoch"])
