"""Section 31 Runnable 12-Stage End-to-End Demonstration with REAL OS Process Termination & SQLite Restore!

Demonstrates every single required lifecycle stage cleanly:
  1. Register authorized objective
  2. Construct hierarchical plan
  3. Execute authorized step (via external harness, not CLAR-Plan!)
  4. Verify progress independently (signed ImmutableVerifierR7 verdict)
  5. Encounter unannounced environmental failure (assumption invalidated)
  6. Repair plan causally while preserving verified work
  7. Checkpoint transactional SQLite state
  8. Terminate OS subprocess (real process exit / SIGKILL simulation!)
  9. Restore state in a brand-new OS process + reconcile IN_FLIGHT action
 10. Continue execution from concise strategic briefing without repeating verified steps
 11. Independently verify final objective completion
 12. Learn plan-level / three-credit updates from verified trajectory

Writes machine-readable trace to `results/r7_e2e_demo_trace.json`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROUND7_ROOT = Path(__file__).resolve().parent.parent
if str(ROUND7_ROOT) not in sys.path:
    sys.path.insert(0, str(ROUND7_ROOT))

from evaluators.immutable_verifier_r7 import ImmutableVerifierR7
from persistence.strategic_store import (
    AssumptionRecord,
    AuthorizationToken,
    DependencyEdge,
    DependencyType,
    GoalRecord,
    GoalStatus,
    ResourceVector,
)
from planner.clar_plan import CLARPlanExecutive
from procedures.procedure_library import ProcedureLibrary, ProcedureSpec


def _build_demo_library() -> ProcedureLibrary:
    lib = ProcedureLibrary(active_regime="v2")
    lib.register(
        ProcedureSpec(
            proc_id="p_isolate_tests",
            domain="demo_swe",
            preconditions=("start",),
            postconditions=("tests_isolated",),
            steps=("pytest_isolate",),
            termination="tests_isolated",
            verification_req="ver_tests_isolated",
            expected_duration_s=1.0,
            token_cost=24,
            success_prob=0.98,
        )
    )
    lib.register(
        ProcedureSpec(
            proc_id="p_legacy_patch_v1",
            domain="demo_swe",
            preconditions=("tests_isolated",),
            postconditions=("patch_applied",),
            steps=("apply_v1_patch",),
            termination="patch_applied",
            verification_req="ver_patch",
            expected_duration_s=1.0,
            token_cost=24,
            validity_regime="v2",
            success_prob=0.95,
        )
    )
    lib.register(
        ProcedureSpec(
            proc_id="p_prep_v2_schema",
            domain="demo_swe",
            preconditions=("tests_isolated",),
            postconditions=("v2_schema_ready",),
            steps=("prepare_v2_schema",),
            termination="v2_schema_ready",
            verification_req="ver_schema",
            expected_duration_s=0.9,
            token_cost=20,
            is_irreversible=True,
            success_prob=0.97,
        )
    )
    lib.register(
        ProcedureSpec(
            proc_id="p_apply_patch_v2",
            domain="demo_swe",
            preconditions=("tests_isolated", "v2_schema_ready"),
            postconditions=("patch_applied",),
            steps=("apply_v2_patch",),
            termination="patch_applied",
            verification_req="ver_patch",
            expected_duration_s=1.1,
            token_cost=28,
            success_prob=0.98,
        )
    )
    lib.register(
        ProcedureSpec(
            proc_id="p_final_verify",
            domain="demo_swe",
            preconditions=("patch_applied",),
            postconditions=("release_ready",),
            steps=("run_full_suite",),
            termination="release_ready",
            verification_req="ver_release",
            expected_duration_s=1.2,
            token_cost=26,
            success_prob=0.99,
        )
    )
    return lib


def _build_demo_verifier() -> ImmutableVerifierR7:
    v = ImmutableVerifierR7("demo_r7_verifier")
    v.register_predicate("ver_tests_isolated", lambda st: (bool(st.get("tests_isolated")), "tests_isolated_check"))
    v.register_predicate("ver_schema", lambda st: (bool(st.get("v2_schema_ready")), "v2_schema_check"))
    v.register_predicate("ver_patch", lambda st: (bool(st.get("patch_applied")), "patch_check"))
    v.register_predicate("ver_release", lambda st: (bool(st.get("release_ready")), "release_check"))
    v.seal()
    return v


def _run_phase1_worker(db_path: Path, env_file: Path, trace_file: Path) -> None:
    """Runs inside OS Subprocess #1 up through Stage 7 (Checkpoint) and IN_FLIGHT crash!"""
    trace: list[dict[str, Any]] = []
    auth = AuthorizationToken("auth_demo_001", ("obj_ship_fix", "sg_isolate", "sg_schema", "sg_patch", "sg_verify"))
    lib = _build_demo_library()
    verifier = _build_demo_verifier()
    exec_mgr = CLARPlanExecutive(db_path, verifier, lib)
    exec_mgr.verified_flags["start"] = True
    env_state: dict[str, Any] = {"start": True, "executed_keys": []}

    # Stage 1: Register authorized objective
    obj = GoalRecord(
        goal_id="obj_ship_fix",
        parent_goal=None,
        authorization_reference=auth.token_id,
        goal_predicate="ver_release",
        preconditions=["start"],
        postconditions=["release_ready"],
        dependencies=[],
        priority=1.0,
        resource_budget=ResourceVector(time_s=30.0, tokens=1000, tool_calls=10, compute_ops=50000, memory_mb=256, energy_j=50).to_dict(),
        deadline_if_applicable=None,
        verification_method="ver_release",
        assumptions=["asm_v1_patch_valid"],
        blocking_conditions=[],
    )
    exec_mgr.register_objective(obj, auth)
    subgoals = [
        GoalRecord("sg_isolate", "obj_ship_fix", auth.token_id, "ver_tests_isolated", ["start"], ["tests_isolated"], [], 0.9, {}, None, "ver_tests_isolated", [], []),
        GoalRecord("sg_schema", "obj_ship_fix", auth.token_id, "ver_schema", ["tests_isolated"], ["v2_schema_ready"], ["sg_isolate"], 0.85, {}, None, "ver_schema", [], []),
        GoalRecord("sg_patch", "obj_ship_fix", auth.token_id, "ver_patch", ["tests_isolated"], ["patch_applied"], ["sg_isolate"], 0.8, {}, None, "ver_patch", ["asm_v1_patch_valid"], []),
        GoalRecord("sg_verify", "obj_ship_fix", auth.token_id, "ver_release", ["patch_applied"], ["release_ready"], ["sg_patch"], 0.7, {}, None, "ver_release", [], []),
    ]
    edges = [
        DependencyEdge("sg_isolate", "sg_patch", DependencyType.AND_PREREQ.value),
        DependencyEdge("sg_patch", "sg_verify", DependencyType.AND_PREREQ.value),
        DependencyEdge("sg_verify", "obj_ship_fix", DependencyType.VERIFICATION.value),
    ]
    graph_val = exec_mgr.propose_decomposition("obj_ship_fix", subgoals, edges, auth)
    exec_mgr.store.register_assumption(
        AssumptionRecord("asm_v1_patch_valid", "Legacy v1 patch works without v2 schema prep", True, 0.0, None, "", ["sg_patch"])
    )
    trace.append({"stage": "1_register_objective", "pid": os.getpid(), "graph_valid": graph_val["valid"], "n_goals": graph_val["n_goals"]})

    # Stage 2: Construct initial hierarchical plan
    plan = exec_mgr.propose_plan("obj_ship_fix", ("release_ready",))
    trace.append({"stage": "2_construct_plan", "plan_id": plan.plan_id, "initial_steps": plan.steps, "feasible": plan.feasible})

    # Stage 3 & 4: Execute authorized step 1 & independently verify
    exec_mgr.record_action("key_s1_isolate", "sg_isolate", "p_isolate_tests", consequential=True)
    env_state["tests_isolated"] = True
    env_state["executed_keys"].append("key_s1_isolate")
    ver1 = verifier.verify_goal("sg_isolate", "ver_tests_isolated", env_state)
    exec_mgr.record_verified_outcome("sg_isolate", ver1, idempotency_key="key_s1_isolate", proc_id="p_isolate_tests")
    trace.append({"stage": "3_4_execute_and_verify_s1", "verified_steps": list(exec_mgr.verified_steps), "verdict_passed": ver1.passed})

    # Stage 5: Encounter unannounced environmental failure (v1 patch fails & invalidates assumption!)
    exec_mgr.record_observation("obs_v1_fail", {"proc": "p_legacy_patch_v1", "error": "v2_schema_required"})
    exec_mgr.invalidate_assumption("asm_v1_patch_valid", "v2_schema_required", mark_proc_obsolete="p_legacy_patch_v1")
    trace.append({"stage": "5_encounter_failure", "invalidated": "asm_v1_patch_valid", "obsolete_proc": "p_legacy_patch_v1"})

    # Stage 6: Repair plan causally while preserving verified S1!
    rep = exec_mgr.repair_plan(plan.plan_id, ("release_ready",), {"p_legacy_patch_v1"})
    trace.append(
        {
            "stage": "6_causal_plan_repair",
            "repaired_steps": rep.repaired_steps,
            "feasible": rep.feasible,
            "preserved_verified_count": rep.preserved_verified_count,
            "repeated_work_steps": rep.repeated_work_steps,
        }
    )

    # Stage 7: Start consequential S2 (p_prep_v2_schema), apply to env, checkpoint BEFORE ack, then CRASH (Stage 8)!
    exec_mgr.record_action("key_s2_schema", "sg_schema", "p_prep_v2_schema", consequential=True)
    env_state["v2_schema_ready"] = True
    env_state["executed_keys"].append("key_s2_schema")
    ckpt = exec_mgr.checkpoint()
    trace.append({"stage": "7_checkpoint_before_crash", "digest": ckpt["digest"], "in_flight": exec_mgr.store.list_in_flight_actions()})

    env_file.write_text(json.dumps(env_state, indent=2), encoding="utf-8")
    trace_file.write_text(json.dumps(trace, indent=2), encoding="utf-8")
    # Stage 8: True ungraceful OS process exit WITHOUT closing SQLite connection (tests WAL crash recovery! LOW-2)
    os._exit(0)


def _run_phase2_worker(db_path: Path, env_file: Path, trace_file: Path) -> None:
    """Runs inside a BRAND-NEW OS Subprocess #2: restores SQLite state, reconciles IN_FLIGHT, finishes & learns!"""
    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    env_state = json.loads(env_file.read_text(encoding="utf-8"))

    lib = _build_demo_library()
    lib.mark_obsolete("p_legacy_patch_v1", "restored_from_ledger")
    verifier = _build_demo_verifier()
    exec_mgr = CLARPlanExecutive(db_path, verifier, lib)

    # Stage 9: Restore strategic state in fresh OS process & reconcile IN_FLIGHT consequential action!
    restored = exec_mgr.restore()
    reconciled_actions = []
    for inflight in restored["in_flight_requiring_reconciliation"]:
        ikey = inflight["idempotency_key"]
        st = exec_mgr.store.reconcile_in_flight_action(ikey, lambda k: k in env_state["executed_keys"])
        reconciled_actions.append({"key": ikey, "state": st})
        if st == "RECONCILED_DONE" and ikey == "key_s2_schema":
            ver2 = verifier.verify_goal("sg_schema", "ver_schema", env_state)
            exec_mgr.record_verified_outcome("sg_schema", ver2, proc_id="p_prep_v2_schema")
    briefing = exec_mgr.get_strategic_briefing("obj_ship_fix")
    trace.append(
        {
            "stage": "9_restore_and_reconcile_new_pid",
            "pid": os.getpid(),
            "restored_session": restored["restored_session"],
            "reconciled_actions": reconciled_actions,
            "verified_after_restore": list(exec_mgr.verified_steps),
            "concise_briefing_tokens": briefing["approx_tokens"],
            "concise_briefing_text": briefing["concise_prompt_text"],
        }
    )

    # Stage 10 & 11: Continue remaining steps (p_apply_patch_v2 -> p_final_verify) without repeating S1 or S2!
    exec_mgr.record_action("key_s3_patch_v2", "sg_patch", "p_apply_patch_v2", consequential=True)
    env_state["patch_applied"] = True
    env_state["executed_keys"].append("key_s3_patch_v2")
    ver3 = verifier.verify_goal("sg_patch", "ver_patch", env_state)
    exec_mgr.record_verified_outcome("sg_patch", ver3, idempotency_key="key_s3_patch_v2", proc_id="p_apply_patch_v2")

    exec_mgr.record_action("key_s4_verify", "sg_verify", "p_final_verify", consequential=True)
    env_state["release_ready"] = True
    env_state["executed_keys"].append("key_s4_verify")
    ver4 = verifier.verify_goal("sg_verify", "ver_release", env_state)
    exec_mgr.record_verified_outcome("sg_verify", ver4, idempotency_key="key_s4_verify", proc_id="p_final_verify")

    ver_obj = verifier.verify_goal("obj_ship_fix", "ver_release", env_state)
    final_obj = exec_mgr.record_verified_outcome("obj_ship_fix", ver_obj)

    # Stage 12: Learn separated 3-credit updates from trajectory (prospective vs historical vs communicative)
    exec_mgr.credit_ledger.update_communication("p_prep_v2_schema", "qwen3:4b-q4_K_M", 0.35)
    exec_mgr.credit_ledger.update_communication("p_legacy_patch_v1", "qwen3:4b-q4_K_M", -0.60)
    clocks = exec_mgr.store.get_clocks()
    trace.append(
        {
            "stage": "10_11_12_complete_verify_and_learn",
            "final_objective_status": final_obj.status,
            "total_executed_consequential_keys": env_state["executed_keys"],
            "duplicate_consequential_executions": len(env_state["executed_keys"]) - len(set(env_state["executed_keys"])),
            "verified_steps": list(exec_mgr.verified_steps),
            "failed_plans_preserved": len(exec_mgr.failed_plans),
            "three_credit_summary": exec_mgr.credit_ledger.summary(),
            "clocks": clocks.__dict__,
        }
    )
    exec_mgr.close()
    trace_file.write_text(json.dumps(trace, indent=2), encoding="utf-8")


def run_e2e_demo(output_path: Path | None = None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="clar_r7_e2e_") as tmp:
        tdir = Path(tmp)
        db_path = tdir / "strategic.sqlite3"
        env_file = tdir / "env_state.json"
        trace_file = tdir / "trace.json"

        # Spawn REAL Subprocess #1 (exits abruptly after Stage 7 checkpoint with IN_FLIGHT key_s2_schema)
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "phase1", str(db_path), str(env_file), str(trace_file)],
            check=True,
        )
        # Spawn REAL Subprocess #2 (fresh PID restores SQLite, reconciles lost ack, finishes & verifies!)
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "phase2", str(db_path), str(env_file), str(trace_file)],
            check=True,
        )
        trace = json.loads(trace_file.read_text(encoding="utf-8"))

    pid1 = trace[0]["pid"]
    pid2 = next(s["pid"] for s in trace if s["stage"] == "9_restore_and_reconcile_new_pid")
    final = trace[-1]
    result = {
        "demo": "CLAR-Plan-R7-12Stage-E2E",
        "real_os_process_restart_verified": pid1 != pid2,
        "phase1_pid": pid1,
        "phase2_pid": pid2,
        "final_objective_verified": final["final_objective_status"] == GoalStatus.VERIFIED.value,
        "duplicate_consequential_executions": final["duplicate_consequential_executions"],
        "failed_plans_preserved": final["failed_plans_preserved"],
        "stages": trace,
    }
    out = output_path or (ROUND7_ROOT / "results/r7_e2e_demo_trace.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "--worker":
        mode, db_p, env_p, tr_p = sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
        if mode == "phase1":
            _run_phase1_worker(db_p, env_p, tr_p)
        else:
            _run_phase2_worker(db_p, env_p, tr_p)
    else:
        res = run_e2e_demo()
        print(
            f"[R7-E2E-DEMO] PASS={res['final_objective_verified']} | "
            f"PID1={res['phase1_pid']} -> PID2={res['phase2_pid']} | "
            f"duplicates={res['duplicate_consequential_executions']} | "
            f"failed_plans_preserved={res['failed_plans_preserved']}"
        )
