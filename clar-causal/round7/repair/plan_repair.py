"""CLAR-R7-06: Dynamic Causal Plan Repair Under Unannounced Environmental Changes.

Compares:
  1. continue_no_revision
  2. full_restart
  3. dependency_only_repair
  4. mpc_replan
  5. clar_causal_repair (preserves unaffected verified progress; replaces only causally broken subgraph)
  6. oracle_repair (privileged bound)

Enforces MUT-R7-11: Selective causal repair MUST preserve unaffected verified progress
AND verify actual downstream feasibility (never equating fewer modified nodes with validity!).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from procedures.procedure_library import ProcedureLibrary
from search.planners import PlanObject, evaluate_plan_vector, plan_clar_hierarchical_contingent, plan_goap_backward


@dataclass
class RepairOutcome:
    strategy: str
    repaired_steps: list[str]
    feasible: bool
    preserved_verified_count: int
    total_verified_before: int
    repeated_work_steps: int
    unaffected_branches_modified: int
    recovery_latency_ms: float
    final_goal_prob: float


def repair_plan_causal(
    original_steps: list[str],
    verified_steps: list[str],
    current_verified_flags: dict[str, bool],
    goal_predicates: tuple[str, ...],
    invalidated_steps: set[str],
    library: ProcedureLibrary,
    *,
    strategy: str = "clar_causal_repair",
) -> RepairOutcome:
    """Repair a plan after an unannounced environmental disruption."""
    t0 = time.perf_counter()
    verified_set = set(verified_steps)
    unaffected_verified = [s for s in verified_steps if s not in invalidated_steps]

    if strategy == "continue_no_revision":
        rem = [s for s in original_steps if s not in verified_set]
        feas, val = evaluate_plan_vector(rem, library, current_verified_flags)
        return RepairOutcome(
            strategy=strategy,
            repaired_steps=rem,
            feasible=feas,
            preserved_verified_count=len(unaffected_verified),
            total_verified_before=len(verified_steps),
            repeated_work_steps=0,
            unaffected_branches_modified=0,
            recovery_latency_ms=(time.perf_counter() - t0) * 1000.0,
            final_goal_prob=val.goal_prob if feas else 0.0,
        )

    if strategy == "full_restart":
        # Discards ALL verified progress and replans from initial state {"start": True}!
        init_only = {"start": True} if current_verified_flags.get("start", False) else {}
        fresh_plan = plan_goap_backward(init_only, goal_predicates, library, prefer_reliability=True, planner_name="full_restart")
        repeated = len(set(fresh_plan.steps) & set(unaffected_verified))
        return RepairOutcome(
            strategy=strategy,
            repaired_steps=fresh_plan.steps,
            feasible=fresh_plan.feasible,
            preserved_verified_count=0,
            total_verified_before=len(verified_steps),
            repeated_work_steps=repeated,
            unaffected_branches_modified=len(unaffected_verified),
            recovery_latency_ms=(time.perf_counter() - t0) * 1000.0,
            final_goal_prob=fresh_plan.value.goal_prob if fresh_plan.feasible else 0.0,
        )

    if strategy == "dependency_only_repair":
        # Replaces only direct invalidated steps syntactically without checking downstream precondition validity
        valid_pool = library.list_valid()
        repaired: list[str] = []
        for s in original_steps:
            if s in verified_set and s not in invalidated_steps:
                continue
            if s in invalidated_steps:
                old_p = library.get(s)
                # Naive syntactic match on primary postcondition
                sub = next((p.proc_id for p in valid_pool if set(old_p.postconditions).issubset(set(p.postconditions))), None)
                if sub:
                    repaired.append(sub)
            else:
                repaired.append(s)
        feas, val = evaluate_plan_vector(repaired, library, current_verified_flags)
        return RepairOutcome(
            strategy=strategy,
            repaired_steps=repaired,
            feasible=feas,
            preserved_verified_count=len(unaffected_verified),
            total_verified_before=len(verified_steps),
            repeated_work_steps=0,
            unaffected_branches_modified=0,
            recovery_latency_ms=(time.perf_counter() - t0) * 1000.0,
            final_goal_prob=val.goal_prob if feas else 0.0,
        )

    if strategy == "mpc_replan":
        # Replans from current verified state using receding-horizon GOAP
        mpc_plan = plan_goap_backward(current_verified_flags, goal_predicates, library, prefer_reliability=False, planner_name="mpc_replan")
        repeated = len(set(mpc_plan.steps) & set(unaffected_verified))
        return RepairOutcome(
            strategy=strategy,
            repaired_steps=mpc_plan.steps,
            feasible=mpc_plan.feasible,
            preserved_verified_count=len(unaffected_verified) - repeated,
            total_verified_before=len(verified_steps),
            repeated_work_steps=repeated,
            unaffected_branches_modified=0,
            recovery_latency_ms=(time.perf_counter() - t0) * 1000.0,
            final_goal_prob=mpc_plan.value.goal_prob if mpc_plan.feasible else 0.0,
        )

    # CLAR selective causal repair (and oracle_repair with full updated library):
    # 1. Strip ONLY flags produced by invalidated_steps (keeping all unaffected verified flags intact!).
    preserved_flags = dict(current_verified_flags)
    for bad_id in invalidated_steps:
        if bad_id in library._procs:
            for post in library.get(bad_id).postconditions:
                preserved_flags[post] = False

    # 2. Plan ONLY the remaining/invalidated causal subgraph from preserved_flags!
    repaired_plan: PlanObject = plan_clar_hierarchical_contingent(
        preserved_flags,
        goal_predicates,
        library,
    )
    repeated = len(set(repaired_plan.steps) & set(unaffected_verified))
    # Verify actual downstream feasibility from preserved_flags
    feas, val = evaluate_plan_vector(repaired_plan.steps, library, preserved_flags)
    return RepairOutcome(
        strategy=strategy,
        repaired_steps=repaired_plan.steps,
        feasible=feas,
        preserved_verified_count=len(unaffected_verified) - repeated,
        total_verified_before=len(verified_steps),
        repeated_work_steps=repeated,
        unaffected_branches_modified=0,
        recovery_latency_ms=(time.perf_counter() - t0) * 1000.0,
        final_goal_prob=val.goal_prob if feas else 0.0,
    )
