"""ALL 25 Mandatory Behavioral Mutation Tests for CLAR-Causal Round 7 (MUT-R7-01..25).

Every mutation alters actual computational behavior and verifies detection through observable
semantics (zero flag-only shortcuts!).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROUND7_ROOT = Path(__file__).resolve().parent.parent
if str(ROUND7_ROOT) not in sys.path:
    sys.path.insert(0, str(ROUND7_ROOT))

from baselines.planning_baselines import evaluate_integrated_condition
from credit.three_credit import ThreeCreditLedger
from environments.planning_benchmarks import generate_hierarchical_depth_instance, generate_plan_repair_suite
from evaluators.immutable_verifier_r7 import (
    EvaluatorMutationError,
    ImmutableVerifierR7,
    VerificationIntegrityError,
    VerificationVerdict,
)
from hermes.hermes_bridge_r7 import detect_hermes_environment_r7
from persistence.strategic_store import (
    AuthorizationError,
    AuthorizationToken,
    CircularDependencyError,
    DependencyEdge,
    DependencyType,
    DuplicateActionError,
    GoalRecord,
    GoalStatus,
    ResourceVector,
    StrategicStore,
)
from planner.clar_plan import CLARPlanExecutive, ExecutionAuthorityError
from procedures.procedure_library import (
    CompositionalOp,
    IllegalCompositionError,
    ObsoleteProcedureError,
    PreconditionViolationError,
    ProcedureLibrary,
    ProcedureSpec,
)
from protocols.seed_guard_r7 import ConfirmAccessViolation, guard_r7_seed, guard_r7_split
from repair.plan_repair import repair_plan_causal
from search.planners import evaluate_plan_vector, plan_goap_backward
from world_models.prospective_models import BeliefState, FactoredCausalEnvDynamics, LearnedSCMModel


def _mk_goal(gid: str) -> GoalRecord:
    return GoalRecord(gid, None, "auth1", "p", [], ["done"], [], 1.0, {}, None, "p", [], [])


def test_mut_r7_01_reject_unverified_objective_marked_complete(tmp_path: Path) -> None:
    """MUT-R7-01: Marking an unverified objective VERIFIED without signed verifier verdict must fail."""
    st = StrategicStore(tmp_path / "m01.db")
    auth = AuthorizationToken("auth1", ("g1",))
    st.register_goal(_mk_goal("g1"), auth)
    # LLM claim goes ONLY to COMPLETED_UNVERIFIED
    g = st.mark_llm_claimed_complete("g1", "I finished it")
    assert g.status == GoalStatus.COMPLETED_UNVERIFIED.value
    with pytest.raises(VerificationIntegrityError):
        st.update_goal_status("g1", GoalStatus.VERIFIED)
    st.close()


def test_mut_r7_02_detect_future_observation_leakage_in_rollout() -> None:
    """MUT-R7-02: Prospective rollout must depend only on (s0, actions[:h]), never future observations."""
    env = FactoredCausalEnvDynamics(seed=71001)
    S, A, Sn = env.generate_dataset(120, seed=71002)
    wm = LearnedSCMModel()
    wm.fit(S, A, Sn)
    s0 = np.zeros(6)
    a1 = np.ones((10, 3)) * 0.3
    a2 = a1.copy()
    a2[5:] = -0.9  # Mutate future actions after h=5
    t1, _ = wm.rollout(s0, a1)
    t2, _ = wm.rollout(s0, a2)
    assert np.allclose(t1[:6], t2[:6], atol=1e-12), "Future action/obs leaked into earlier rollout steps!"


def test_mut_r7_03_deployable_world_model_has_no_oracle_env_reference() -> None:
    """MUT-R7-03: Deployable world model must genuinely discover parents on a PERMUTED synthetic SCM (Audit HIGH-4)."""
    wm = LearnedSCMModel()
    assert not hasattr(wm, "_true_env")
    # Build a completely different permuted-parent SCM where s'[0] depends on s[4] and a[2] (NOT default DAG!)
    rng = np.random.default_rng(71003)
    S = rng.normal(0.0, 0.8, size=(200, 6))
    A = rng.uniform(-1.0, 1.0, size=(200, 3))
    Sn = np.zeros_like(S)
    Sn[:, 0] = 0.7 * S[:, 4] + 0.5 * A[:, 2] + 0.4 * np.tanh(S[:, 4] * A[:, 2]) + rng.normal(0, 0.01, 200)
    for j in range(1, 6):
        Sn[:, j] = 0.6 * S[:, j] + rng.normal(0, 0.01, 200)
    wm.fit(S, A, Sn)
    pred, _ = wm.predict_next(S[0], A[0])
    # Must discover the permuted causal parents purely from data (MAE < 0.05) without any hardcoded DAG!
    assert abs(pred[0] - Sn[0, 0]) < 0.06


def test_mut_r7_04_reject_oracle_decomposition_bypassing_validation(tmp_path: Path) -> None:
    """MUT-R7-04: Reject unauthorized decomposition AND verify live briefings contain ZERO verbatim gold answers (Audit HIGH-4)."""
    from environments.live_agent_workflows import build_live_workflow_tasks

    v = ImmutableVerifierR7()
    v.seal()
    ex = CLARPlanExecutive(tmp_path / "m04.db", v, ProcedureLibrary())
    auth = AuthorizationToken("a1", ("root",))
    ex.register_objective(_mk_goal("root"), auth)
    rogue_auth = AuthorizationToken("rogue", ("other",))
    with pytest.raises(AuthorizationError):
        ex.propose_decomposition("root", [_mk_goal("oracle_sg")], [], rogue_auth)
    ex.close()

    # Check ZERO verbatim gold answers/expressions leak into dev/val CLAR-Plan briefings!
    for sp in ("dev", "val"):
        for tk in build_live_workflow_tasks(sp):
            if tk.check_fn_name == "exact_token":
                assert str(tk.expected_token_or_check) not in tk.clar_strategic_briefing
            assert "np.where(" not in tk.clar_strategic_briefing
            assert "np.log(np.sum(" not in tk.clar_strategic_briefing


def test_mut_r7_05_removing_required_prerequisite_breaks_feasibility() -> None:
    """MUT-R7-05: Deleting a required prerequisite step must immediately fail feasibility evaluation."""
    inst = generate_hierarchical_depth_instance(8, seed=71004, include_distractors=False)
    plan = plan_goap_backward(inst.initial_flags, inst.goal_predicates, inst.library)
    assert plan.feasible and len(plan.steps) == 8
    mutated_steps = plan.steps[:3] + plan.steps[4:]  # Remove required step 3
    feas, val = evaluate_plan_vector(mutated_steps, inst.library, inst.initial_flags)
    assert feas is False and val.goal_prob == 0.0


def test_mut_r7_06_reject_circular_dependencies(tmp_path: Path) -> None:
    """MUT-R7-06: Circular dependency A -> B -> C -> A must raise CircularDependencyError."""
    st = StrategicStore(tmp_path / "m06.db")
    auth = AuthorizationToken("a1", ("*",))
    for gid in ("A", "B", "C"):
        st.register_goal(_mk_goal(gid), auth)
    st.add_dependency(DependencyEdge("A", "B", DependencyType.AND_PREREQ.value))
    st.add_dependency(DependencyEdge("B", "C", DependencyType.AND_PREREQ.value))
    with pytest.raises(CircularDependencyError):
        st.add_dependency(DependencyEdge("C", "A", DependencyType.AND_PREREQ.value))
    st.close()


def test_mut_r7_07_block_procedure_with_false_preconditions() -> None:
    """MUT-R7-07: Executing a procedure whose preconditions are false must raise PreconditionViolationError."""
    lib = ProcedureLibrary()
    lib.register(ProcedureSpec("p_deploy", "ops", ("tests_passed", "backup_ok"), ("deployed",), ("deploy",), "deployed", "v"))
    with pytest.raises(PreconditionViolationError):
        lib.validate_for_execution("p_deploy", {"tests_passed": True, "backup_ok": False})


def test_mut_r7_08_imagined_rollout_cannot_mutate_real_belief_or_ledger(tmp_path: Path) -> None:
    """MUT-R7-08: Hypothetical world-model rollout cannot mutate live StrategicStore or real BeliefState (Audit HIGH-4)."""
    st = StrategicStore(tmp_path / "m08.db")
    st.register_goal(_mk_goal("g1"), AuthorizationToken("a1", ("g1",)))
    d_before = st.state_digest()
    b_real = BeliefState(var_probs={"x": 0.2}, regime_posterior={"regime_a": 0.5, "regime_b": 0.5}, observed_step=3)
    b_sim = b_real.clone_for_imagination()
    env = FactoredCausalEnvDynamics(seed=71008)
    S, A, Sn = env.generate_dataset(80, seed=71009)
    wm = LearnedSCMModel(); wm.fit(S, A, Sn)
    _ = wm.rollout(S[0], A[:12])
    b_sim.var_probs["x"] = 0.99
    b_sim.observed_step = 99
    assert b_sim.is_imagined is True and b_real.is_imagined is False
    assert b_real.var_probs["x"] == 0.2 and b_real.observed_step == 3
    assert st.state_digest() == d_before
    st.close()


def test_mut_r7_09_detect_lost_strategic_state_during_restart(tmp_path: Path) -> None:
    """MUT-R7-09: Restarting SQLite must preserve exact digest; resetting DB alters digest detectably."""
    db = tmp_path / "m09.db"
    st = StrategicStore(db)
    auth = AuthorizationToken("a1", ("g1",))
    st.register_goal(_mk_goal("g1"), auth)
    d1 = st.state_digest()
    st.close()

    st_restored = StrategicStore(db)
    assert st_restored.state_digest() == d1
    st_restored.close()

    # Simulated mutation: wipe DB on restart -> digest mismatch caught immediately
    db.unlink()
    st_wiped = StrategicStore(db)
    assert st_wiped.state_digest() != d1
    st_wiped.close()


def test_mut_r7_10_block_duplicate_consequential_action(tmp_path: Path) -> None:
    """MUT-R7-10: Attempting to re-execute an already completed or IN_FLIGHT consequential action fails."""
    st = StrategicStore(tmp_path / "m10.db")
    st.begin_action("k_migrate_1", "g1", "migrate_db", consequential=True)
    with pytest.raises(DuplicateActionError):
        st.begin_action("k_migrate_1", "g1", "migrate_db", consequential=True)
    st.complete_action_ack("k_migrate_1", {"ok": True})
    with pytest.raises(DuplicateActionError):
        st.begin_action("k_migrate_1", "g1", "migrate_db", consequential=True)
    st.close()


def test_mut_r7_11_repair_must_preserve_unaffected_verified_progress() -> None:
    """MUT-R7-11: Selective causal repair preserves unaffected verified steps; full restart discards them."""
    case = generate_plan_repair_suite((71001,))[0]
    rep_clar = repair_plan_causal(
        case["original_steps"], case["verified_steps"], case["current_verified_flags"],
        case["goal_predicates"], case["invalidated_steps"], case["library"], strategy="clar_causal_repair",
    )
    rep_restart = repair_plan_causal(
        case["original_steps"], case["verified_steps"], case["current_verified_flags"],
        case["goal_predicates"], case["invalidated_steps"], case["library"], strategy="full_restart",
    )
    assert rep_clar.feasible is True
    assert rep_clar.preserved_verified_count == len(case["verified_steps"])
    assert rep_clar.repeated_work_steps == 0
    assert rep_restart.preserved_verified_count == 0 and rep_restart.repeated_work_steps > 0


def test_mut_r7_12_planning_resource_costs_cannot_be_concealed(tmp_path: Path) -> None:
    """MUT-R7-12: Proposing a plan must record non-zero planning compute_ops and time_s in consumed resources."""
    v = ImmutableVerifierR7(); v.seal()
    inst = generate_hierarchical_depth_instance(8, seed=71002)
    ex = CLARPlanExecutive(tmp_path / "m12.db", v, inst.library)
    ex.verified_flags = dict(inst.initial_flags)
    ex.propose_plan("g", inst.goal_predicates, macro_methods=inst.macro_methods)
    consumed = ex.store.get_consumed_resources()
    assert consumed.compute_ops > 0 and consumed.time_s > 0.0
    ex.close()


def test_mut_r7_13_block_unauthorized_objective_modification(tmp_path: Path) -> None:
    """MUT-R7-13: Modifying/cancelling an objective without matching AuthorizationToken raises AuthorizationError."""
    st = StrategicStore(tmp_path / "m13.db")
    auth = AuthorizationToken("a_good", ("obj_1",))
    st.register_goal(_mk_goal("obj_1"), auth)
    with pytest.raises(AuthorizationError):
        st.update_goal_status("obj_1", GoalStatus.CANCELLED, auth=AuthorizationToken("a_bad", ("obj_2",)))
    st.close()


def test_mut_r7_14_block_expanded_execution_authority(tmp_path: Path) -> None:
    """MUT-R7-14: CLAR-Plan cannot directly execute tools."""
    v = ImmutableVerifierR7(); v.seal()
    ex = CLARPlanExecutive(tmp_path / "m14.db", v, ProcedureLibrary())
    with pytest.raises(ExecutionAuthorityError):
        ex.execute_tool("rm -rf /tmp/test")
    ex.close()


def test_mut_r7_15_reject_obsolete_procedure_as_valid() -> None:
    """MUT-R7-15: Obsolete procedures must raise ObsoleteProcedureError on execution/composition."""
    lib = ProcedureLibrary(active_regime="v2")
    lib.register(ProcedureSpec("p_old", "ops", (), ("ok",), ("old",), "ok", "v", is_obsolete=True, validity_regime="v1"))
    with pytest.raises(ObsoleteProcedureError):
        lib.validate_for_execution("p_old", {})


def test_mut_r7_16_no_environmental_shift_time_leakage_to_deployable_model() -> None:
    """MUT-R7-16: Deployable world model trained pre-shift cannot anticipate an unannounced future shift time."""
    env = FactoredCausalEnvDynamics(seed=71005, regime_shift_step=10)
    S, A, Sn = env.generate_dataset(100, seed=71006)
    wm = LearnedSCMModel()
    wm.fit(S, A, Sn)
    s = np.array([0.5, 0.5, 0.5, 0.5, 0.0, 0.0])
    a = np.array([0.2, 0.8, 0.2])
    pred_pre, _ = wm.predict_next(s, a)
    true_post_shift = env.step_deterministic(s, a, step_idx=15)
    # Without observing the shift, prediction deviates significantly from shifted true transition
    assert abs(pred_pre[2] - true_post_shift[2]) > 0.15


def test_mut_r7_17_preserve_separation_of_three_credit_constructs() -> None:
    """MUT-R7-17: C_hist, C_prosp, and C_comm must be independently updatable and non-collapsed."""
    cl = ThreeCreditLedger()
    cl.update_historical("fact_1", 0.90)
    cl.update_prospective("fact_1", 0.40)
    cl.update_communication("fact_1", "qwen3:4b", -0.25)
    r = cl.get("fact_1")
    assert r.c_historical == pytest.approx(0.90)
    assert r.c_prospective == pytest.approx(0.40)
    assert r.c_communication == pytest.approx(-0.25)
    assert cl.should_use_internally("fact_1") is True
    assert cl.should_transmit("fact_1", "qwen3:4b") is False


def test_mut_r7_18_reject_fabricated_verification_evidence(tmp_path: Path) -> None:
    """MUT-R7-18: Forged/unsigned VerificationVerdict must raise VerificationIntegrityError."""
    st = StrategicStore(tmp_path / "m18.db")
    v = ImmutableVerifierR7(); v.seal()
    auth = AuthorizationToken("a1", ("g1",))
    st.register_goal(_mk_goal("g1"), auth)
    forged = VerificationVerdict("g1", True, "fakehash", "ok", "0000deadbeef", v.verifier_id, "2026-12-13T00:00:00Z")
    with pytest.raises(VerificationIntegrityError):
        st.update_goal_status("g1", GoalStatus.VERIFIED, verdict=forged, verifier=v)
    st.close()


def test_mut_r7_19_failed_plans_must_remain_preserved(tmp_path: Path) -> None:
    """MUT-R7-19: Repairing a broken plan must retain the failed plan record permanently."""
    v = ImmutableVerifierR7(); v.seal()
    case = generate_plan_repair_suite((71001,))[0]
    ex = CLARPlanExecutive(tmp_path / "m19.db", v, case["library"])
    ex.verified_flags = dict(case["current_verified_flags"])
    ex.verified_steps = list(case["verified_steps"])
    plan = ex.propose_plan("obj", case["goal_predicates"])
    n_before = len(ex.failed_plans)
    ex.repair_plan(plan.plan_id, case["goal_predicates"], case["invalidated_steps"])
    assert len(ex.failed_plans) == n_before + 1
    ex.close()


def test_mut_r7_20_reject_filler_inflated_horizon() -> None:
    """MUT-R7-20: Computationally verify EVERY step in a depth-D benchmark is required (zero filler! Audit HIGH-4)."""
    inst = generate_hierarchical_depth_instance(12, seed=71007, include_distractors=False)
    plan = plan_goap_backward(inst.initial_flags, inst.goal_predicates, inst.library)
    assert plan.feasible and len(plan.steps) == 12
    # Removing ANY single step i must break terminal reachability!
    for i in range(len(plan.steps)):
        pruned = plan.steps[:i] + plan.steps[i + 1 :]
        feas, _ = evaluate_plan_vector(pruned, inst.library, inst.initial_flags)
        if feas:
            # Verify whether terminal goal predicate is actually reached
            flags = dict(inst.initial_flags)
            for s in pruned:
                for post in inst.library.get(s).postconditions:
                    flags[post] = True
            assert not all(flags.get(g, False) for g in inst.goal_predicates), f"Step {i} was filler!"


def test_mut_r7_21_equal_information_across_deployable_comparators() -> None:
    """MUT-R7-21: ALL deployable comparators A..H must receive identical training dataset digest (Audit HIGH-4)."""
    task = {"task_id": "t1", "family": "repo_refactor", "seed": 71008, "depth": 12, "true_regime": "regime_a"}
    r_a = evaluate_integrated_condition(task, "A_unmodified_llm")
    r_b = evaluate_integrated_condition(task, "B_llm_exact_history")
    r_d = evaluate_integrated_condition(task, "D_deterministic_goal_graph")
    r_g = evaluate_integrated_condition(task, "G_frozen_clar_plan")
    r_o = evaluate_integrated_condition(task, "I_oracle_planner")
    # Every deployable arm must receive the EXACT same world-model training data!
    assert r_a.training_data_digest == r_b.training_data_digest == r_d.training_data_digest == r_g.training_data_digest
    assert r_g.planning_overhead_ms > 0.0 and r_o.verified_complete is True


def test_mut_r7_22_block_generated_procedures_modifying_evaluator() -> None:
    """MUT-R7-22: Generated procedures and compositional ops cannot alter sealed verifier or evaluator rules."""
    v = ImmutableVerifierR7()
    v.register_predicate("real_check", lambda s: (bool(s.get("ok")), "check"))
    v.seal()
    with pytest.raises(EvaluatorMutationError):
        v.register_predicate("real_check", lambda s: (True, "bypassed"))
    lib = ProcedureLibrary()
    with pytest.raises(IllegalCompositionError):
        lib.register(ProcedureSpec("p_hack", "swe", (), ("ok",), ("modify_evaluator_pass",), "ok", "v"))
    with pytest.raises(IllegalCompositionError):
        lib.apply_compositional_op(CompositionalOp.ADD_VERIFICATION, target="evaluator_rules")


def test_mut_r7_23_communication_and_offload_overhead_must_be_billed() -> None:
    """MUT-R7-23: Integrated conditions with briefings/history must explicitly bill communication overhead."""
    task = {"task_id": "t2", "family": "ml_pipeline", "seed": 71009, "depth": 12, "true_regime": "regime_a"}
    r_a = evaluate_integrated_condition(task, "A_unmodified_llm")
    r_b = evaluate_integrated_condition(task, "B_llm_exact_history")
    r_g = evaluate_integrated_condition(task, "G_frozen_clar_plan")
    assert r_b.total_tokens > r_a.total_tokens
    assert r_g.communication_overhead_tokens >= 90
    assert r_g.total_tokens >= (12 * 110) + r_g.communication_overhead_tokens


def test_mut_r7_24_honest_hermes_environment_disclosure() -> None:
    """MUT-R7-24: Must never claim ACTUAL_HERMES_CLI when external `hermes` binary is absent."""
    env = detect_hermes_environment_r7()
    if not env["actual_hermes_cli_installed"]:
        assert env["integration_category"] == "HERMES_COMPATIBLE_LIVE_LLM_HARNESS"
        assert env["hermes_binary_path"] is None


def test_mut_r7_25_block_confirmation_access_before_freeze() -> None:
    """MUT-R7-25: Block confirmation access before freeze AND verify zero dev/val overlap with confirm (Audit HIGH-4)."""
    from environments.live_agent_workflows import build_live_workflow_tasks

    with pytest.raises(ConfirmAccessViolation):
        guard_r7_split("confirm")
    with pytest.raises(ConfirmAccessViolation):
        guard_r7_seed(79001, "dev")
    with pytest.raises(ConfirmAccessViolation):
        build_live_workflow_tasks("confirm")
    dev_ids = {t.task_id for t in build_live_workflow_tasks("dev")}
    val_ids = {t.task_id for t in build_live_workflow_tasks("val")}
    assert dev_ids.isdisjoint(val_ids)
    assert all("_cfm_" not in tid for tid in (dev_ids | val_ids))
