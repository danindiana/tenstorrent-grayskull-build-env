"""CLAR-Plan: Unified 6-Layer Persistent Strategic Executive (Section 6 & Section 21).

Implements ALL 16 Section 21 interface methods cleanly:
  register_objective, get_objective_state, propose_decomposition, validate_goal_graph,
  propose_plan, evaluate_plan, select_next_step, record_action, record_observation,
  record_verified_outcome, invalidate_assumption, repair_plan, get_blockers,
  get_strategic_briefing, checkpoint, restore.

Enforces:
- MUT-R7-13: Unauthorized objective modifications raise AuthorizationError.
- MUT-R7-14: CLAR-Plan has ZERO direct tool execution authority (`execute_tool` raises PermissionError).
- MUT-R7-19: Failed plans are permanently preserved in the audit log (never hidden or deleted).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from credit.three_credit import ThreeCreditLedger
from evaluators.immutable_verifier_r7 import ImmutableVerifierR7, VerificationVerdict
from executive.event_executive import EventDrivenExecutive, ExecutiveContext, ExecutiveDecision
from persistence.strategic_store import (
    AssumptionRecord,
    AuthorizationToken,
    DependencyEdge,
    DependencyType,
    GoalRecord,
    GoalStatus,
    ResourceVector,
    StrategicStore,
)
from procedures.procedure_library import ProcedureLibrary
from repair.plan_repair import RepairOutcome, repair_plan_causal
from search.planners import PlanObject, evaluate_plan_vector, plan_clar_hierarchical_contingent


class ExecutionAuthorityError(PermissionError):
    """Raised if CLAR-Plan is asked to execute tools directly (MUT-R7-14)."""


class CLARPlanExecutive:
    """Persistent detachable 6-layer strategic executive for Hermes-compatible agent harnesses."""

    def __init__(
        self,
        db_path: str | Path,
        verifier: ImmutableVerifierR7,
        library: ProcedureLibrary,
        *,
        supervision_policy: str = "failure_plus_prospective",
        token_budget: int = 64,
    ) -> None:
        self.db_path = Path(db_path)
        self.store = StrategicStore(self.db_path)
        self.verifier = verifier
        self.library = library
        self.executive = EventDrivenExecutive(policy_name=supervision_policy, token_budget=token_budget)
        self.credit_ledger = ThreeCreditLedger()
        self.plans: dict[str, PlanObject] = {}
        self.failed_plans: list[dict[str, Any]] = []
        self.verified_flags: dict[str, bool] = {}
        self.verified_steps: list[str] = []
        self._load_runtime_meta()

    def _load_runtime_meta(self) -> None:
        self.verified_flags = dict(self.store.get_meta("verified_flags", {}))
        self.verified_steps = list(self.store.get_meta("verified_steps", []))
        self.failed_plans = list(self.store.get_meta("failed_plans", []))
        saved_plans = self.store.get_meta("active_plans", {})
        for pid, pdata in saved_plans.items():
            feas, val = evaluate_plan_vector(pdata["steps"], self.library, self.verified_flags)
            self.plans[pid] = PlanObject(
                plan_id=pid,
                planner_name=pdata["planner_name"],
                steps=list(pdata["steps"]),
                value=val,
                planning_cost=ResourceVector.from_dict(pdata["planning_cost"]),
                nodes_expanded=int(pdata["nodes_expanded"]),
                feasible=bool(pdata.get("feasible", feas)),
                contingent_branches=dict(pdata.get("contingent_branches", {})),
            )

    def _save_runtime_meta(self) -> None:
        self.store.set_meta("verified_flags", self.verified_flags)
        self.store.set_meta("verified_steps", self.verified_steps)
        self.store.set_meta("failed_plans", self.failed_plans)
        serialized = {
            pid: {
                "planner_name": p.planner_name,
                "steps": p.steps,
                "planning_cost": p.planning_cost.to_dict(),
                "nodes_expanded": p.nodes_expanded,
                "feasible": p.feasible,
                "contingent_branches": p.contingent_branches,
            }
            for pid, p in self.plans.items()
        }
        self.store.set_meta("active_plans", serialized)

    def close(self) -> None:
        self._save_runtime_meta()
        self.store.close()

    def execute_tool(self, *args: Any, **kwargs: Any) -> None:
        """Strictly forbidden: execution authority belongs solely to Hermes/harness (MUT-R7-14)."""
        raise ExecutionAuthorityError(
            "CLAR-Plan has zero direct tool execution privileges; only Hermes/authorized harness may execute tools (MUT-R7-14)."
        )

    # --- Section 21 Minimal Detachable Planning Interface (All 16 Methods) ---

    def register_objective(self, objective: GoalRecord, auth: AuthorizationToken) -> GoalRecord:
        self.store.register_goal(objective, auth)
        return objective

    def get_objective_state(self, objective_id: str) -> dict[str, Any]:
        g = self.store.get_goal(objective_id)
        if g is None:
            raise KeyError(f"Unknown objective_id: {objective_id!r}")
        return {
            "goal": g,
            "status": g.status,
            "blockers": self.store.get_blockers(objective_id),
            "evidence_references": list(g.evidence_references),
        }

    def propose_decomposition(
        self,
        objective_id: str,
        subgoals: list[GoalRecord],
        edges: list[DependencyEdge],
        auth: AuthorizationToken,
    ) -> dict[str, Any]:
        parent = self.store.get_goal(objective_id)
        if parent is None:
            raise KeyError(f"Unknown parent objective: {objective_id!r}")
        for sg in subgoals:
            sg.parent_goal = objective_id
            self.store.register_goal(sg, auth)
        for edge in edges:
            self.store.add_dependency(edge)
        return self.validate_goal_graph(objective_id)

    def validate_goal_graph(self, objective_id: str) -> dict[str, Any]:
        goals = self.store.list_goals()
        ids = {g.goal_id for g in goals}
        edges = self.store.list_dependencies()
        dangling = [e for e in edges if e.src_goal_id not in ids or e.dst_goal_id not in ids]
        ready = [g.goal_id for g in self.store.get_ready_goals()]
        return {
            "objective_id": objective_id,
            "n_goals": len(goals),
            "n_edges": len(edges),
            "dangling_edges": len(dangling),
            "ready_goals": ready,
            "valid": len(dangling) == 0 and objective_id in ids,
        }

    def propose_plan(
        self,
        goal_id: str,
        goal_predicates: tuple[str, ...],
        *,
        macro_methods: dict[str, list[str]] | None = None,
        budget: ResourceVector | None = None,
        cooperation_bonuses: dict[tuple[str, str], float] | None = None,
    ) -> PlanObject:
        c = self.store.get_clocks()
        self.store.update_clocks(t_plan=c.t_plan + 1)
        credit_priors = {k: v["c_prospective"] for k, v in self.credit_ledger.summary().items()}
        plan = plan_clar_hierarchical_contingent(
            self.verified_flags,
            goal_predicates,
            self.library,
            macro_methods=macro_methods,
            budget=budget,
            cooperation_bonuses=cooperation_bonuses,
            credit_priors=credit_priors,
        )
        plan.plan_id = f"plan_{goal_id}_{c.t_plan + 1}"
        self.store.record_resource_usage(plan.planning_cost)
        self.plans[plan.plan_id] = plan
        if not plan.feasible:
            self.failed_plans.append({"plan_id": plan.plan_id, "reason": "initial_infeasible", "steps": plan.steps})
        self._save_runtime_meta()
        return plan

    def evaluate_plan(self, plan_id: str) -> dict[str, Any]:
        p = self.plans[plan_id]
        feas, val = evaluate_plan_vector(p.steps, self.library, self.verified_flags)
        return {"plan_id": plan_id, "feasible": feas, "value": val}

    def select_next_step(self, plan_id: str) -> tuple[str | None, ExecutiveDecision]:
        p = self.plans[plan_id]
        verified_set = set(self.verified_steps)
        remaining = [s for s in p.steps if s not in verified_set]
        if not remaining:
            dec = self.executive.decide(ExecutiveContext(step_idx=len(self.verified_steps), goal_claimed_unverified=True))
            return None, dec
        nxt_id = remaining[0]
        spec = self.library.get(nxt_id)
        missing = spec.missing_preconditions(self.verified_flags)
        ctx = ExecutiveContext(
            step_idx=len(self.verified_steps),
            next_action_irreversible=spec.is_irreversible,
            unmet_preconditions=tuple(missing),
            assumption_invalidated=spec.is_obsolete,
            concise_hint=f"Next verified procedure: {nxt_id} (verify via {spec.verification_req}).",
        )
        dec = self.executive.decide(ctx)
        return nxt_id, dec

    def record_action(
        self,
        idempotency_key: str,
        goal_id: str,
        action_name: str,
        *,
        consequential: bool = True,
        cost: ResourceVector | None = None,
    ) -> None:
        self.store.begin_action(idempotency_key, goal_id, action_name, consequential=consequential)
        c = self.store.get_clocks()
        self.store.update_clocks(t_exec=c.t_exec + 1, t_env=c.t_env + 1)
        if cost is not None:
            self.store.record_resource_usage(cost)

    def record_observation(self, event_id: str, observation: dict[str, Any]) -> bool:
        c = self.store.get_clocks()
        self.store.update_clocks(t_env=c.t_env + 1)
        return self.store.append_event(event_id, "OBSERVATION", observation)

    def record_verified_outcome(
        self,
        goal_id: str,
        verdict: VerificationVerdict,
        *,
        idempotency_key: str | None = None,
        proc_id: str | None = None,
    ) -> GoalRecord:
        self.verifier.assert_valid_verdict(verdict)
        c = self.store.get_clocks()
        self.store.update_clocks(t_verif=c.t_verif + 1)
        if idempotency_key:
            self.store.complete_action_ack(idempotency_key, {"passed": verdict.passed}, failed=not verdict.passed)
        if verdict.passed:
            goal = self.store.update_goal_status(
                goal_id,
                GoalStatus.VERIFIED,
                verdict=verdict,
                verifier=self.verifier,
                reason="external_verifier_passed",
            )
            if proc_id and proc_id in self.library._procs:
                if proc_id not in self.verified_steps:
                    self.verified_steps.append(proc_id)
                for post in self.library.get(proc_id).postconditions:
                    self.verified_flags[post] = True
                self.credit_ledger.update_historical(proc_id, 1.0)
                self.credit_ledger.update_prospective(proc_id, 0.25)
        else:
            goal = self.store.update_goal_status(
                goal_id,
                GoalStatus.FAILED,
                reason=f"verifier_failed:{verdict.public_diagnostic}",
            )
            if proc_id:
                self.credit_ledger.update_historical(proc_id, -0.5)
                self.credit_ledger.update_prospective(proc_id, -0.25)
        self._save_runtime_meta()
        return goal

    def invalidate_assumption(self, assumption_id: str, evidence: str, *, mark_proc_obsolete: str | None = None) -> AssumptionRecord:
        rec = self.store.invalidate_assumption(assumption_id, evidence)
        if mark_proc_obsolete:
            self.library.mark_obsolete(mark_proc_obsolete, evidence)
            self.credit_ledger.update_prospective(mark_proc_obsolete, -0.8)
        self._save_runtime_meta()
        return rec

    def repair_plan(
        self,
        plan_id: str,
        goal_predicates: tuple[str, ...],
        invalidated_steps: set[str],
    ) -> RepairOutcome:
        old = self.plans[plan_id]
        # Preserve failed plan record permanently (MUT-R7-19)
        self.failed_plans.append(
            {"plan_id": plan_id, "invalidated": sorted(invalidated_steps), "old_steps": list(old.steps), "t_phys": time.time()}
        )
        outcome = repair_plan_causal(
            original_steps=old.steps,
            verified_steps=self.verified_steps,
            current_verified_flags=self.verified_flags,
            goal_predicates=goal_predicates,
            invalidated_steps=invalidated_steps,
            library=self.library,
            strategy="clar_causal_repair",
        )
        old.steps = list(self.verified_steps) + list(outcome.repaired_steps)
        old.feasible = outcome.feasible
        self._save_runtime_meta()
        return outcome

    def get_blockers(self, objective_id: str) -> list[str]:
        return self.store.get_blockers(objective_id)

    def get_strategic_briefing(self, objective_id: str, max_words: int = 95) -> dict[str, Any]:
        """Concise structured post-restart briefing (NEVER dumps full ledger into prompt!)."""
        obj = self.store.get_goal(objective_id)
        all_goals = self.store.list_goals()
        verified = [g.goal_id for g in all_goals if g.status == GoalStatus.VERIFIED.value]
        active = [g.goal_id for g in all_goals if g.status in {GoalStatus.ACTIVE.value, GoalStatus.READY.value}]
        invalidated = [a.assumption_id for a in self.store.list_assumptions() if not a.valid]
        valid_assumps = [a.assumption_id for a in self.store.list_assumptions() if a.valid]
        blockers = self.store.get_blockers(objective_id)
        in_flight = self.store.list_in_flight_actions()
        next_rec = active[0] if active else (objective_id if obj and obj.status != GoalStatus.VERIFIED.value else "NONE")

        brief_text = (
            f"OBJECTIVE: {objective_id} ({obj.status if obj else 'UNKNOWN'}). "
            f"VERIFIED (do not repeat): {verified}. "
            f"ACTIVE/READY: {active}. "
            f"BLOCKERS: {blockers}. "
            f"INVALIDATED_ASSUMPTIONS: {invalidated}. "
            f"IN_FLIGHT_RECONCILE: {[x['idempotency_key'] for x in in_flight]}. "
            f"NEXT_AUTHORIZED: {next_rec}."
        )
        words = brief_text.split()
        if len(words) > max_words:
            brief_text = " ".join(words[:max_words])
        return {
            "objective_id": objective_id,
            "verified_progress": verified,
            "active_subgoals": active,
            "blocking_dependencies": blockers,
            "current_assumptions": valid_assumps,
            "invalidated_assumptions": invalidated,
            "in_flight_actions": in_flight,
            "recommended_next_step": next_rec,
            "evidence_references": obj.evidence_references if obj else [],
            "concise_prompt_text": brief_text,
            "approx_tokens": int(round(len(brief_text.split()) * 1.3)),
        }

    def checkpoint(self) -> dict[str, Any]:
        self._save_runtime_meta()
        c = self.store.get_clocks()
        digest = self.store.state_digest()
        self.store.append_event(f"checkpoint:{c.t_session}:{c.t_env}:{digest[:10]}", "CHECKPOINT", {"digest": digest})
        return {"db_path": str(self.db_path), "digest": digest, "session": c.t_session}

    def restore(self) -> dict[str, Any]:
        c = self.store.get_clocks()
        self.store.update_clocks(t_session=c.t_session + 1)
        self._load_runtime_meta()
        digest = self.store.state_digest()
        in_flight = self.store.list_in_flight_actions()
        return {
            "db_path": str(self.db_path),
            "restored_session": c.t_session + 1,
            "digest": digest,
            "verified_steps": list(self.verified_steps),
            "in_flight_requiring_reconciliation": in_flight,
        }
