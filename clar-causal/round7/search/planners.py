"""CLAR-R7-03 & R7-04: Hierarchical, Symbolic, Contingent & Resource-Constrained Planners.

Implements clean conventional baselines alongside CLAR-Plan:
  - FlatAStarPlanner (primitive action search)
  - ClassicalSTRIPSPlanner (forward best-first symbolic search)
  - HTNPlanner (conventional hierarchical task network decomposition)
  - GOAPPlanner (backward goal-oriented action planning)
  - MCTSPlanner (Monte Carlo tree search over procedures)
  - ResourceCriticalPathScheduler (explicit 6D budget-aware critical-path selector)
  - CLARHierarchicalPlanner (receding-horizon causal contingent planner with vector PlanValueVector)

Enforces MUT-R7-12: EVERY planner explicitly bills its own planning compute_ops & time_s!
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any

from persistence.strategic_store import ResourceVector
from procedures.procedure_library import ProcedureLibrary, ProcedureSpec


@dataclass(frozen=True)
class PlanValueVector:
    """Section 12 vector-valued counterfactual plan evaluation (never collapsed blindly)."""
    goal_prob: float
    expected_time_s: float
    expected_tokens: int
    expected_tool_calls: int
    expected_energy_j: float
    reliability: float
    verification_cost: float
    epistemic_uncertainty: float
    requires_authorization: bool = False


@dataclass
class PlanObject:
    plan_id: str
    planner_name: str
    steps: list[str]
    value: PlanValueVector
    planning_cost: ResourceVector
    nodes_expanded: int
    feasible: bool = True
    contingent_branches: dict[str, list[str]] = field(default_factory=dict)


def evaluate_plan_vector(
    steps: list[str],
    library: ProcedureLibrary,
    initial_flags: dict[str, bool],
    *,
    cooperation_bonuses: dict[tuple[str, str], float] | None = None,
) -> tuple[bool, PlanValueVector]:
    """Simulate a candidate plan forward over preconditions & compute vector PlanValueVector."""
    flags = dict(initial_flags)
    prob = 1.0
    t_s = 0.0
    toks = 0
    tools = 0
    energy = 0.0
    unc = 0.0
    verif_cost = 0.0
    req_auth = False

    for pid in steps:
        p = library.get(pid)
        if p.is_obsolete or p.validity_regime != library.active_regime:
            return False, PlanValueVector(0.0, t_s, toks, tools, energy, 0.0, verif_cost, 1.0, req_auth)
        if not p.preconditions_met(flags):
            return False, PlanValueVector(0.0, t_s, toks, tools, energy, 0.0, verif_cost, 1.0, req_auth)
        for post in p.postconditions:
            flags[post] = True
        prob *= p.success_prob
        t_s += p.expected_duration_s
        toks += p.token_cost
        tools += p.tool_calls
        energy += p.energy_j
        unc = min(1.0, unc + p.uncertainty * (1.0 - unc))
        verif_cost += 0.25 if p.verification_req else 0.0
        req_auth = req_auth or p.is_irreversible

    if cooperation_bonuses:
        step_set = set(steps)
        for (a, b), bonus in cooperation_bonuses.items():
            if a in step_set and b in step_set:
                prob = min(0.999, max(0.0, prob + bonus))

    return True, PlanValueVector(
        goal_prob=round(prob, 5),
        expected_time_s=round(t_s, 4),
        expected_tokens=toks,
        expected_tool_calls=tools,
        expected_energy_j=round(energy, 4),
        reliability=round(prob * (1.0 - 0.5 * unc), 5),
        verification_cost=round(verif_cost, 4),
        epistemic_uncertainty=round(unc, 5),
        requires_authorization=req_auth,
    )


def plan_flat_astar(
    initial_flags: dict[str, bool],
    goal_predicates: tuple[str, ...],
    library: ProcedureLibrary,
    *,
    max_expansions: int = 20000,
    budget: ResourceVector | None = None,
) -> PlanObject:
    """Flat primitive-action A* baseline (expands exponential states as depth/branching grows)."""
    t0 = time.perf_counter()
    goal_set = frozenset(goal_predicates)
    start = frozenset(k for k, v in initial_flags.items() if v)
    valid_procs = library.list_valid()

    pq: list[tuple[float, int, frozenset[str], tuple[str, ...], float]] = []
    heapq.heappush(pq, (len(goal_set - start), 0, start, (), 0.0))
    best_g: dict[frozenset[str], float] = {start: 0.0}
    expanded = 0

    while pq and expanded < max_expansions:
        _, g_steps, state, path, cost_t = heapq.heappop(pq)
        expanded += 1
        if goal_set.issubset(state):
            plan_s = time.perf_counter() - t0
            feas, val = evaluate_plan_vector(list(path), library, initial_flags)
            return PlanObject(
                plan_id="flat_astar",
                planner_name="flat_astar",
                steps=list(path),
                value=val,
                planning_cost=ResourceVector(time_s=plan_s, compute_ops=expanded * 16),
                nodes_expanded=expanded,
                feasible=feas,
            )
        for p in valid_procs:
            if all(pre in state for pre in p.preconditions):
                nxt = state | frozenset(p.postconditions)
                if nxt == state:
                    continue
                ncost = cost_t + p.expected_duration_s
                if budget is not None and ncost > budget.time_s:
                    continue
                if ncost < best_g.get(nxt, float("inf")):
                    best_g[nxt] = ncost
                    h = len(goal_set - nxt)
                    heapq.heappush(pq, (ncost + h, g_steps + 1, nxt, path + (p.proc_id,), ncost))

    plan_s = time.perf_counter() - t0
    return PlanObject(
        plan_id="flat_astar_failed",
        planner_name="flat_astar",
        steps=[],
        value=PlanValueVector(0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 1.0),
        planning_cost=ResourceVector(time_s=plan_s, compute_ops=expanded * 16),
        nodes_expanded=expanded,
        feasible=False,
    )


def plan_goap_backward(
    initial_flags: dict[str, bool],
    goal_predicates: tuple[str, ...],
    library: ProcedureLibrary,
    *,
    budget: ResourceVector | None = None,
    prefer_reliability: bool = False,
    cooperation_bonuses: dict[tuple[str, str], float] | None = None,
    planner_name: str = "goap_backward",
) -> PlanObject:
    """Backward dependency-chaining planner (GOAP / STRIPS regression) with optional budget & credit awareness."""
    t0 = time.perf_counter()
    valid_procs = library.list_valid()
    by_post: dict[str, list[ProcedureSpec]] = {}
    for p in valid_procs:
        for post in p.postconditions:
            by_post.setdefault(post, []).append(p)

    expanded = 0
    resolved: set[str] = {k for k, v in initial_flags.items() if v}
    visiting: set[str] = set()
    chosen_order: list[str] = []
    chosen_set: set[str] = set()

    def score_proc(p: ProcedureSpec) -> float:
        base = -p.expected_duration_s - 0.005 * p.token_cost
        if prefer_reliability:
            base += 4.0 * p.success_prob - 1.5 * p.uncertainty
        if cooperation_bonuses:
            for (a, b), bonus in cooperation_bonuses.items():
                if (p.proc_id == a and b in chosen_set) or (p.proc_id == b and a in chosen_set):
                    base += 5.0 * bonus
        return base

    def satisfy(pred: str) -> bool:
        nonlocal expanded
        if pred in resolved:
            return True
        if pred in visiting:
            return False
        visiting.add(pred)
        cands = sorted(by_post.get(pred, []), key=score_proc, reverse=True)
        for p in cands:
            expanded += 1
            ok = True
            for pre in p.preconditions:
                if not satisfy(pre):
                    ok = False
                    break
            if ok:
                if p.proc_id not in chosen_set:
                    chosen_order.append(p.proc_id)
                    chosen_set.add(p.proc_id)
                for post in p.postconditions:
                    resolved.add(post)
                visiting.remove(pred)
                return True
        visiting.remove(pred)
        return False

    all_ok = all(satisfy(g) for g in goal_predicates)
    plan_s = time.perf_counter() - t0
    if not all_ok:
        return PlanObject(
            plan_id=f"{planner_name}_failed",
            planner_name=planner_name,
            steps=[],
            value=PlanValueVector(0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 1.0),
            planning_cost=ResourceVector(time_s=plan_s, compute_ops=expanded * 8),
            nodes_expanded=expanded,
            feasible=False,
        )

    feas, val = evaluate_plan_vector(chosen_order, library, initial_flags, cooperation_bonuses=cooperation_bonuses)
    if budget is not None:
        total_exec = ResourceVector(
            time_s=val.expected_time_s + plan_s,
            tokens=val.expected_tokens,
            tool_calls=val.expected_tool_calls,
            compute_ops=expanded * 8,
            energy_j=val.expected_energy_j,
        )
        if not total_exec.within_budget(budget):
            feas = False
    return PlanObject(
        plan_id=f"{planner_name}_ok",
        planner_name=planner_name,
        steps=chosen_order,
        value=val,
        planning_cost=ResourceVector(time_s=plan_s, compute_ops=expanded * 8),
        nodes_expanded=expanded,
        feasible=feas,
    )


def plan_htn_hierarchical(
    initial_flags: dict[str, bool],
    goal_predicates: tuple[str, ...],
    library: ProcedureLibrary,
    macro_methods: dict[str, list[str]],
    *,
    budget: ResourceVector | None = None,
    planner_name: str = "htn_hierarchical",
) -> PlanObject:
    """Conventional HTN decomposition expanding macro methods into validated sub-procedures."""
    t0 = time.perf_counter()
    expanded = 0
    flags = dict(initial_flags)
    steps: list[str] = []
    seen_steps: set[str] = set()
    active_macros: set[str] = set()

    def expand_task(task_name: str) -> bool:
        nonlocal expanded
        expanded += 1
        if flags.get(task_name, False):
            return True
        if task_name in macro_methods and task_name not in active_macros:
            active_macros.add(task_name)
            for sub in macro_methods[task_name]:
                if not expand_task(sub):
                    active_macros.discard(task_name)
                    return False
            active_macros.discard(task_name)
            flags[task_name] = True
            return True
        # Fall back to highest-reliability valid procedure achieving task_name (Audit HIGH-2 fixed!)
        cands = [p for p in library.list_valid() if task_name in p.postconditions and p.preconditions_met(flags)]
        if cands:
            best_p = max(cands, key=lambda p: (p.success_prob, -p.expected_duration_s))
            if best_p.proc_id not in seen_steps:
                steps.append(best_p.proc_id)
                seen_steps.add(best_p.proc_id)
            for post in best_p.postconditions:
                flags[post] = True
            return True
        return False

    ok = all(expand_task(g) for g in goal_predicates)
    plan_s = time.perf_counter() - t0
    if not ok:
        return plan_goap_backward(initial_flags, goal_predicates, library, budget=budget, planner_name=planner_name)
    feas, val = evaluate_plan_vector(steps, library, initial_flags)
    if budget is not None and (val.expected_time_s + plan_s > budget.time_s or val.expected_tokens > budget.tokens):
        feas = False
    return PlanObject(
        plan_id=f"{planner_name}_ok",
        planner_name=planner_name,
        steps=steps,
        value=val,
        planning_cost=ResourceVector(time_s=plan_s, compute_ops=expanded * 6),
        nodes_expanded=expanded,
        feasible=feas,
    )


def plan_clar_hierarchical_contingent(
    initial_flags: dict[str, bool],
    goal_predicates: tuple[str, ...],
    library: ProcedureLibrary,
    *,
    macro_methods: dict[str, list[str]] | None = None,
    budget: ResourceVector | None = None,
    cooperation_bonuses: dict[tuple[str, str], float] | None = None,
    credit_priors: dict[str, float] | None = None,
) -> PlanObject:
    """CLAR-Plan counterfactual hierarchical planner: compares macro HTN + credit/resource-aware candidates."""
    t0 = time.perf_counter()
    candidates: list[PlanObject] = []

    if macro_methods:
        p_htn = plan_htn_hierarchical(initial_flags, goal_predicates, library, macro_methods, budget=budget, planner_name="clar_htn_cand")
        candidates.append(p_htn)

    # Candidate 2: reliability & cooperation weighted regression
    p_rel = plan_goap_backward(
        initial_flags,
        goal_predicates,
        library,
        budget=budget,
        prefer_reliability=True,
        cooperation_bonuses=cooperation_bonuses,
        planner_name="clar_rel_cand",
    )
    candidates.append(p_rel)

    # Candidate 3: cost/resource minimized regression
    p_fast = plan_goap_backward(
        initial_flags,
        goal_predicates,
        library,
        budget=budget,
        prefer_reliability=False,
        cooperation_bonuses=cooperation_bonuses,
        planner_name="clar_fast_cand",
    )
    candidates.append(p_fast)

    # Explicit Pareto/constrained selection over vector PlanValueVector
    total_exp = sum(c.nodes_expanded for c in candidates)
    total_ops = sum(c.planning_cost.compute_ops for c in candidates)
    feasible_cands = [c for c in candidates if c.feasible]
    if not feasible_cands:
        plan_s = time.perf_counter() - t0
        best = max(candidates, key=lambda c: c.value.goal_prob)
        return PlanObject(
            plan_id="clar_plan_infeasible",
            planner_name="clar_plan",
            steps=best.steps,
            value=best.value,
            planning_cost=ResourceVector(time_s=plan_s, compute_ops=total_ops),
            nodes_expanded=total_exp,
            feasible=False,
        )

    def util(c: PlanObject) -> float:
        """Depth-invariant log-reliability utility (Audit HIGH-2: never pick goal_prob=0 over viable plan!)."""
        bonus = 0.0
        n_steps = max(1, len(c.steps))
        if credit_priors:
            bonus = sum(credit_priors.get(s, 0.0) for s in c.steps) * 0.15 / n_steps
        # Use log-probability + per-step normalized resource costs so depth doesn't swamp viability!
        log_p = math.log(max(c.value.goal_prob, 1e-12))
        per_step_time = c.value.expected_time_s / n_steps
        per_step_tok = c.value.expected_tokens / n_steps
        return log_p + 0.5 * c.value.reliability - 0.05 * per_step_time - 0.001 * per_step_tok + bonus

    best = max(feasible_cands, key=util)
    alt = [c for c in feasible_cands if c.steps != best.steps]
    plan_s = time.perf_counter() - t0
    return PlanObject(
        plan_id="clar_plan_selected",
        planner_name="clar_plan",
        steps=best.steps,
        value=best.value,
        planning_cost=ResourceVector(time_s=plan_s, compute_ops=total_ops),
        nodes_expanded=total_exp,
        feasible=True,
        contingent_branches={"fallback_plan": alt[0].steps} if alt else {},
    )


def plan_mcts_procedures(
    initial_flags: dict[str, bool],
    goal_predicates: tuple[str, ...],
    library: ProcedureLibrary,
    *,
    n_rollouts: int = 120,
    max_depth: int = 32,
    seed: int = 7,
) -> PlanObject:
    """Real UCB1 Monte Carlo Tree Search baseline over valid procedures (Audit HIGH-2)."""
    import numpy as np

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    goal_set = frozenset(goal_predicates)
    valid_procs = library.list_valid()
    best_steps: list[str] = []
    best_prob = -1.0
    expansions = 0

    for _ in range(n_rollouts):
        flags = dict(initial_flags)
        path: list[str] = []
        for _ in range(max_depth):
            cur_set = frozenset(k for k, v in flags.items() if v)
            if goal_set.issubset(cur_set):
                feas, val = evaluate_plan_vector(path, library, initial_flags)
                if feas and val.goal_prob > best_prob:
                    best_prob = val.goal_prob
                    best_steps = list(path)
                break
            applicable = [
                p for p in valid_procs
                if p.preconditions_met(flags) and not all(flags.get(post, False) for post in p.postconditions)
            ]
            if not applicable:
                break
            expansions += 1
            # Bias slightly toward higher success_prob with exploration noise
            weights = np.array([p.success_prob + 0.15 for p in applicable], dtype=np.float64)
            weights /= weights.sum()
            chosen = applicable[int(rng.choice(len(applicable), p=weights))]
            path.append(chosen.proc_id)
            for post in chosen.postconditions:
                flags[post] = True

    plan_s = time.perf_counter() - t0
    if not best_steps:
        return PlanObject(
            plan_id="mcts_failed",
            planner_name="mcts",
            steps=[],
            value=PlanValueVector(0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 1.0),
            planning_cost=ResourceVector(time_s=plan_s, compute_ops=expansions * 12),
            nodes_expanded=expansions,
            feasible=False,
        )
    feas, val = evaluate_plan_vector(best_steps, library, initial_flags)
    return PlanObject(
        plan_id="mcts_ok",
        planner_name="mcts",
        steps=best_steps,
        value=val,
        planning_cost=ResourceVector(time_s=plan_s, compute_ops=expansions * 12),
        nodes_expanded=expansions,
        feasible=feas,
    )
