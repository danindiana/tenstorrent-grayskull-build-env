"""Core unit & differential reference verification tests for CLAR-Causal Round 7."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROUND7_ROOT = Path(__file__).resolve().parent.parent
if str(ROUND7_ROOT) not in sys.path:
    sys.path.insert(0, str(ROUND7_ROOT))

from credit.three_credit import ThreeCreditLedger, compute_valid_policy_interaction
from environments.planning_benchmarks import generate_hierarchical_depth_instance
from evaluators.immutable_verifier_r7 import ImmutableVerifierR7
from experiments.run_r7_e2e_demo import run_e2e_demo
from persistence.strategic_store import (
    AuthorizationToken,
    DependencyEdge,
    DependencyType,
    GoalRecord,
    GoalStatus,
    ResourceVector,
    StrategicStore,
)
from procedures.procedure_library import ProcedureLibrary, ProcedureSpec
from reference.clar_plan_reference import (
    ref_exact_bayes_posterior,
    ref_exact_i_ab,
    ref_exact_shortest_plan,
    ref_exact_voi,
)
from search.planners import plan_flat_astar
from world_models.prospective_models import BeliefState, bayes_update_regime, compute_diagnostic_voi


def test_differential_shortest_plan_matches_exact_dp() -> None:
    lib = ProcedureLibrary(active_regime="v2")
    lib.register(ProcedureSpec("p1", "d", ("start",), ("a",), ("s1",), "a", "v", expected_duration_s=1.0))
    lib.register(ProcedureSpec("p2_slow", "d", ("a",), ("goal",), ("s2",), "goal", "v", expected_duration_s=5.0))
    lib.register(ProcedureSpec("p2_fast", "d", ("a",), ("goal",), ("s2f",), "goal", "v", expected_duration_s=1.5))
    ref_cost, ref_path = ref_exact_shortest_plan({"start": True}, ("goal",), lib)
    astar = plan_flat_astar({"start": True}, ("goal",), lib)
    assert astar.feasible
    assert abs(astar.value.expected_time_s - ref_cost) < 1e-6
    assert astar.steps == ref_path == ["p1", "p2_fast"]


def test_differential_bayes_and_voi_match_reference() -> None:
    prior = {"regime_a": 0.4, "regime_b": 0.6}
    liks = {"regime_a": {"o1": 0.85, "o2": 0.15}, "regime_b": {"o1": 0.20, "o2": 0.80}}
    utils = {"regime_a": {"a1": 1.0, "a2": 0.0}, "regime_b": {"a1": 0.0, "a2": 1.0}}
    b = BeliefState(var_probs={}, regime_posterior=dict(prior))
    b_post = bayes_update_regime(b, "o1", liks)
    ref_post = ref_exact_bayes_posterior(prior, {"regime_a": 0.85, "regime_b": 0.20})
    for k in prior:
        assert abs(b_post.regime_posterior[k] - ref_post[k]) < 1e-9

    voi = compute_diagnostic_voi(b, utils, liks, diag_cost=0.12)
    ref_v = ref_exact_voi(prior, utils, liks, cost=0.12)
    assert abs(voi["net_voi"] - ref_v) < 1e-4


def test_differential_valid_policy_interaction_matches_reference() -> None:
    vals = {(True, True): 0.91, (True, False): 0.45, (False, True): 0.38, (False, False): 0.29}
    got = compute_valid_policy_interaction(lambda a, b: vals[(a, b)])
    ref = ref_exact_i_ab(0.91, 0.45, 0.38, 0.29)
    assert abs(got["I_AB"] - ref) < 1e-5


def test_dependency_semantics_or_and_mutex(tmp_path: Path) -> None:
    st = StrategicStore(tmp_path / "deps.sqlite3")
    auth = AuthorizationToken("a1", ("*",))
    v = ImmutableVerifierR7()
    v.register_predicate("ok", lambda env: (True, "ok"))
    v.seal()
    for gid in ("pA", "pB", "m1", "target"):
        st.register_goal(GoalRecord(gid, None, "a1", "ok", [], [], [], 1.0, {}, None, "ok", [], []), auth)
    st.add_dependency(DependencyEdge("pA", "target", DependencyType.OR_PREREQ.value))
    st.add_dependency(DependencyEdge("pB", "target", DependencyType.OR_PREREQ.value))
    st.add_dependency(DependencyEdge("m1", "target", DependencyType.MUTEX.value))
    assert any("OR_UNMET" in b for b in st.get_blockers("target"))

    # Verify pB satisfies OR dependency
    ver = v.verify_goal("pB", "ok", {})
    st.update_goal_status("pB", GoalStatus.VERIFIED, verdict=ver, verifier=v)
    assert st.get_blockers("target") == []

    # Activating mutex m1 blocks target
    st.update_goal_status("m1", GoalStatus.ACTIVE)
    assert any("MUTEX_CONFLICT" in b for b in st.get_blockers("target"))
    st.close()


def test_runnable_12_stage_e2e_demo_real_os_restart(tmp_path: Path) -> None:
    res = run_e2e_demo(output_path=tmp_path / "demo_trace.json")
    assert res["real_os_process_restart_verified"] is True
    assert res["phase1_pid"] != res["phase2_pid"]
    assert res["final_objective_verified"] is True
    assert res["duplicate_consequential_executions"] == 0
    assert res["failed_plans_preserved"] >= 1


def test_hierarchical_depth_zero_filler() -> None:
    inst = generate_hierarchical_depth_instance(32, seed=71005)
    assert inst.required_depth == 32
    assert inst.meaningful_decisions == 32
    assert inst.filler_events == 0
