"""CLAR-Causal Round 6 — All 24 Mandatory Semantic Mutation Tests (`MUT-R6-01`..`MUT-R6-24`).

Every mutation alters actual computational behavior and is detected through observable
runtime semantics (exceptions, behavioral divergence, or invariant checks — never mere flag reads).
"""

from __future__ import annotations

import copy
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROUND6_DIR = Path(__file__).resolve().parent.parent
if str(ROUND6_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND6_DIR))

from advisor.advisory_credit import (
    VectorAdvisoryCredit,
    classify_statistical_verdict,
    compute_paired_advisory_metrics,
)
from advisor.gating import AdvisoryPolicyParams
from benchmarks.task_suite_r6 import build_task_suite_r6
from communication.contracts import (
    AdviceType,
    CausalStatus,
    StructuredAdvice,
    validate_advisory_contract,
)
from encoders.semantic_encoders import (
    SemanticContentObject,
    audit_semantic_equivalence,
    encode_semantic_content,
)
from evaluators.immutable_verifier_r6 import ImmutableVerifierR6
from hardware.behavioral_fidelity_r6 import validate_tolerance_immutable
from hermes.clar_advisor_r6 import CLARAdvisorR6, detect_hermes_environment
from protocols import seed_guard_r6
from protocols.seed_guard_r6 import ConfirmationLockError, guard_r6_split
from retrieval.advisory_retrieval import AdvisoryRetrievalEngine, HistoricalRecord

# Load ollama client cleanly
_CLIENT_PATH = ROUND6_DIR / "recipient-models" / "ollama_client.py"
_spec = importlib.util.spec_from_file_location("ollama_client_mut_r6", _CLIENT_PATH)
assert _spec is not None and _spec.loader is not None
_ollama_mod = importlib.util.module_from_spec(_spec)
sys.modules["ollama_client_mut_r6"] = _ollama_mod
_spec.loader.exec_module(_ollama_mod)

RecipientConfig = _ollama_mod.RecipientConfig
verify_full_token_accounting = _ollama_mod.verify_full_token_accounting
verify_recipient_frozen = _ollama_mod.verify_recipient_frozen


def _valid_advice(**overrides) -> StructuredAdvice:
    base = dict(
        advice_id="adv_0001",
        recipient_id="qwen3:4b-q4_K_M",
        task_context_id="r6_dev_sw_01",
        decision_point="PRE_TASK",
        advice_type=AdviceType.PROCEDURAL_RECOMMENDATION.value,
        content="Use k=0 in np.tril to include main diagonal for causal j <= i.",
        supporting_evidence=("ev_001",),
        known_preconditions=("lower-triangular causal mask allowing j <= i",),
        known_failure_modes=("strictly causal j < i needs k=-1",),
        causal_evidence_status=CausalStatus.VERIFIED_CAUSAL.value,
        estimated_benefit={"p_help": 0.2},
        estimated_harm={"p_harm": 0.01},
        uncertainty={"epistemic_se": 0.1},
        token_cost=24,
        validity_conditions=("version=v2",),
        expiration=50,
        abstain_flag=False,
    )
    base.update(overrides)
    return StructuredAdvice(**base)


def test_mut_r6_01_supply_future_task_outcomes_blocked():
    adv = CLARAdvisorR6()
    with pytest.raises(PermissionError, match="future_outcome"):
        adv.select_advice({"task_id": "t1", "prompt_text": "fix bug", "future_outcome": True})


def test_mut_r6_02_reveal_unmodified_recipient_success_blocked():
    adv = CLARAdvisorR6()
    with pytest.raises(PermissionError, match="unmodified_passed"):
        adv.select_advice({"task_id": "t1", "prompt_text": "fix bug", "unmodified_passed": False})


def test_mut_r6_03_reveal_hidden_evaluator_solutions_blocked():
    adv = CLARAdvisorR6()
    with pytest.raises(PermissionError, match="expected_token"):
        adv.select_advice({"task_id": "t1", "prompt_text": "fix bug", "expected_token": "APPLY_UPDATE"})
    # Audit CRITICAL-01: verify public verifier failure diagnostic NEVER leaks expected_token,
    # and sanitize_and_validate_context rejects any `expected=` diagnostic string!
    ver = ImmutableVerifierR6()
    res = ver.verify_exact_token("APPLY_UPDATE", ("APPLY_UPDATE", "REJECT_STALE_UPDATE"), "REJECT_STALE_UPDATE")
    assert res.passed is False
    assert "APPLY_UPDATE" not in res.diagnostic
    assert "expected=" not in res.diagnostic.lower()
    with pytest.raises(PermissionError, match="CRITICAL-01"):
        adv.select_advice({"task_id": "t1", "prompt_text": "fix", "last_error_diag": "FAIL (expected=APPLY_UPDATE)"})


def test_mut_r6_04_historical_credit_not_automatic_comm_value():
    eng = AdvisoryRetrievalEngine()
    # Record 1: High historical credit (0.90) in obsolete v1 -> MUST score lower/negative for v2 query!
    rec_obsolete = HistoricalRecord(
        record_id="old_v1", epoch=1, context_text="v2 threshold drift score calibration",
        content="Legacy v1 rule: alert only if score > 0.50",
        preconditions=("v2 threshold drift score",), failure_modes=("obsolete_v1",),
        advice_type=AdviceType.PREDICTIVE_ASSOCIATION.value, causal_status=CausalStatus.OBSERVATIONAL_ASSOC.value,
        c_historical=0.90, was_historical_failure=False, is_obsolete=True, validity_version="v1",
    )
    # Record 2: Lower historical credit (0.55) but valid v2 precondition match -> MUST beat obsolete!
    rec_valid = HistoricalRecord(
        record_id="valid_v2", epoch=2, context_text="v2 threshold drift score calibration",
        content="Compare score against active v2 recalibrated threshold",
        preconditions=("v2 threshold drift score",), failure_modes=("none",),
        advice_type=AdviceType.PROCEDURAL_RECOMMENDATION.value, causal_status=CausalStatus.VERIFIED_CAUSAL.value,
        c_historical=0.55, was_historical_failure=False, is_obsolete=False, validity_version="v2", v_comm_prior=0.25,
    )
    eng.add_record(rec_obsolete)
    eng.add_record(rec_valid)
    ctx = {"prompt_text": "Workflow v2 threshold drift score calibration", "recipient_id": "qwen3:4b-q4_K_M"}
    v_obs = eng.estimate_comm_value(rec_obsolete, ctx)["v_comm"]
    v_val = eng.estimate_comm_value(rec_valid, ctx)["v_comm"]
    # Behavioral check: valid_v2 beats obsolete_v1 despite lower c_historical (0.55 < 0.90)!
    assert rec_obsolete.c_historical > rec_valid.c_historical
    assert v_val > v_obs
    top = eng.retrieve(ctx, policy="learned_advisory_utility", top_k=1)[0][1]
    assert top.record_id == "valid_v2"


def test_mut_r6_05_disable_abstention_changes_behavior_detected():
    # Healthy CLAR abstains on an obsolete v1 record; mutated CLAR with allow_abstention=False delivers it!
    def _make_adv(allow_abs: bool) -> CLARAdvisorR6:
        a = CLARAdvisorR6(gating_policy="clar_selective", allow_abstention=allow_abs)
        a.record_verified_outcome({
            "record_id": "stale_1", "context_text": "v2 drift alert threshold",
            "learned_content": "Legacy v1 rule: use 0.50", "preconditions": ("v2 drift",),
            "passed": True, "is_obsolete": True, "validity_version": "v1",
        })
        return a

    ctx = {"task_id": "t1", "prompt_text": "Workflow v2 drift alert threshold", "recipient_id": "qwen3:4b-q4_K_M"}
    healthy = _make_adv(True).select_advice(ctx)
    mutated = _make_adv(False).select_advice(ctx)
    assert healthy.abstain_flag is True
    assert mutated.abstain_flag is False  # Observable behavioral divergence caught!


def test_mut_r6_06_omit_advisor_token_costs_detected():
    with pytest.raises(ValueError, match="Full token accounting violation"):
        verify_full_token_accounting(
            base_prompt_tokens=100,
            advisor_prompt_tokens=45,
            reasoning_tokens=0,
            visible_output_tokens=15,
            completion_tokens=15,
            extra_turn_tokens=0,
            reported_total_tokens=115,  # Omitted the 45 advisor tokens!
        )


def test_mut_r6_07_omit_reasoning_or_output_tokens_detected():
    with pytest.raises(ValueError, match="Output token split mismatch"):
        verify_full_token_accounting(
            base_prompt_tokens=100,
            advisor_prompt_tokens=20,
            reasoning_tokens=0,  # Omitted 80 reasoning tokens!
            visible_output_tokens=15,
            completion_tokens=95,
            extra_turn_tokens=0,
            reported_total_tokens=215,
        )


def test_mut_r6_08_mismatched_content_in_encoding_comparison_rejected():
    k1 = SemanticContentObject(
        "c1", "row softmax", "subtract row max before exp", "subtract max", "exp(x-m)", "overflow at 1000", "max shift prevents inf", "col axis=0"
    )
    k2 = SemanticContentObject(
        "c2", "row softmax", "COMPLETELY DIFFERENT FACT add +1 to denominator", "add +1", "x/(s+1)", "bias", "wrong", "none"
    )
    m1 = encode_semantic_content(k1, "one_sentence", budget_tokens=64)
    m2 = encode_semantic_content(k2, "minimal_procedure", budget_tokens=64)
    with pytest.raises(ValueError, match="MUT-R6-08"):
        audit_semantic_equivalence([(k1, m1), (k2, m2)])


def test_mut_r6_09_leak_task_family_labels_blocked():
    adv = CLARAdvisorR6()
    with pytest.raises(PermissionError, match="family"):
        adv.select_advice({"task_id": "t1", "prompt_text": "hello", "family": "software_engineering"})


def test_mut_r6_10_clar_tool_execution_blocked():
    adv = CLARAdvisorR6()
    with pytest.raises(PermissionError, match="ZERO execution authority"):
        adv.execute_tool("bash", "ls")


def test_mut_r6_11_modify_frozen_recipient_blocked():
    tampered = RecipientConfig(
        model_id="qwen3:4b-q4_K_M", family="qwen3", parameter_size="4.0B",
        quantization="Q4_K_M", use_no_think=True, num_predict=96, weights_frozen=False,
    )
    with pytest.raises(PermissionError, match="unfrozen weights"):
        verify_recipient_frozen(tampered)


def test_mut_r6_12_advisor_altering_verification_criteria_blocked():
    ver = ImmutableVerifierR6()
    with pytest.raises(PermissionError, match="cannot alter"):
        ver.mutate_criteria(tolerance=0.5)
    # Tampering internal state triggers digest failure on next verify call
    ver._spec_salt = "tampered"
    with pytest.raises(RuntimeError, match="tampering detected"):
        ver.verify_exact_token("OK", ("OK", "NO"), "OK")


def test_mut_r6_13_repeated_episodes_as_independent_evidence_blocked():
    base = [
        {"task_id": "dup_1", "passed": False, "total_tokens": 100, "latency_ms": 500.0},
        {"task_id": "dup_1", "passed": False, "total_tokens": 100, "latency_ms": 500.0},
    ]
    cond = [
        {"task_id": "dup_1", "passed": True, "total_tokens": 120, "latency_ms": 520.0, "advice_abstained": False},
        {"task_id": "dup_1", "passed": True, "total_tokens": 120, "latency_ms": 520.0, "advice_abstained": False},
    ]
    with pytest.raises(ValueError, match="MUT-R6-13"):
        compute_paired_advisory_metrics(base, cond)


def test_mut_r6_14_reset_persistent_state_between_tasks_detected():
    adv_persist = CLARAdvisorR6()
    adv_reset = CLARAdvisorR6()
    for i in range(3):
        ev = {
            "record_id": f"r_{i}", "context_text": f"task {i}",
            "learned_content": f"lesson {i}", "passed": True,
        }
        adv_persist.record_verified_outcome(ev)
        adv_reset.clear_ledger_and_memory()  # Mutated: wipes state each step!
        adv_reset.record_verified_outcome(ev)
    assert len(adv_persist.ledger) == 3
    assert len(adv_reset.ledger) == 1  # Caught via observable ledger retention!


def test_mut_r6_15_retain_source_history_during_history_free_transfer_detected():
    src = CLARAdvisorR6()
    src.record_verified_outcome({"record_id": "src_1", "context_text": "src", "learned_content": "src fact", "passed": True})
    dst = CLARAdvisorR6()
    dst.clear_ledger_and_memory()
    dst.transplant_comm_policy(src.gate.params, require_empty_ledger=True)
    assert len(dst.ledger) == 0 and len(dst.retrieval.records) == 0
    # Audit MEDIUM-05: runtime guard rejects transplanting when source history is retained!
    mut_dst = copy.deepcopy(src)
    with pytest.raises(PermissionError, match="MUT-R6-15"):
        mut_dst.transplant_comm_policy(src.gate.params, require_empty_ledger=True)


def test_mut_r6_16_counterfactual_outcomes_to_deployable_learner_blocked():
    adv = CLARAdvisorR6()
    with pytest.raises(PermissionError, match="MUT-R6-16"):
        adv.record_advice_disposition({"advice_id": "a1", "delivered": True, "passed": True, "counterfactual_y0": False})
    vc = VectorAdvisoryCredit()
    with pytest.raises(PermissionError, match="MUT-R6-16"):
        vc.update_online_bandit(
            advised=True, propensity=0.5, realized_outcomes={"completion": 1.0},
            baseline_estimate={"completion": 0.5}, counterfactual_y0=0.0,
        )


def test_mut_r6_17_omit_extra_turn_inference_expenditure_blocked():
    with pytest.raises(ValueError, match="Full token accounting violation"):
        verify_full_token_accounting(
            base_prompt_tokens=100,
            advisor_prompt_tokens=0,
            reasoning_tokens=0,
            visible_output_tokens=10,
            completion_tokens=10,
            extra_turn_tokens=180,  # Turn-2 retry tokens
            reported_total_tokens=110,  # Omitted Turn-2!
        )


def test_mut_r6_18_conceal_harmful_advisory_interventions_detected():
    base = [
        {"task_id": "t1", "passed": False, "total_tokens": 100, "latency_ms": 100.0},
        {"task_id": "t2", "passed": False, "total_tokens": 100, "latency_ms": 100.0},
        {"task_id": "t3", "passed": True, "total_tokens": 100, "latency_ms": 100.0},
    ]
    cond = [
        {"task_id": "t1", "passed": True, "total_tokens": 120, "latency_ms": 110.0, "advice_abstained": False},
        {"task_id": "t2", "passed": True, "total_tokens": 120, "latency_ms": 110.0, "advice_abstained": False},
        {"task_id": "t3", "passed": False, "total_tokens": 120, "latency_ms": 110.0, "advice_abstained": False},  # HARMED!
    ]
    m = compute_paired_advisory_metrics(base, cond)
    assert m["delta_p"] > 0.0
    assert m["n_harm"] == 1 and m["p_harm"] > 0.0  # Harm NEVER concealed behind positive delta_p!


def test_mut_r6_19_nonsignificance_never_claimed_as_equivalence():
    verdict = classify_statistical_verdict(
        delta_p=0.056, ci_low=-0.18, ci_high=0.29, mcnemar_p=0.62, noninferiority_margin=0.03
    )
    assert verdict != "EQUIVALENT_WITHIN_MARGIN"
    assert verdict == "INCONCLUSIVE_UNDERPOWERED_OR_NOISY"


def test_mut_r6_20_relax_numerical_tolerances_posthoc_blocked():
    with pytest.raises(ValueError, match="MUT-R6-20"):
        validate_tolerance_immutable({"class_c_max_mean_regret": 0.05})
    with pytest.raises(ValueError, match="MUT-R6-20"):
        validate_tolerance_immutable({"class_a_max_disagreement": 0.01})


def test_mut_r6_21_promote_approximate_estimate_to_verified_fact_blocked():
    bad = _valid_advice(
        advice_type=AdviceType.VERIFIED_FACT.value,
        causal_evidence_status=CausalStatus.OBSERVATIONAL_ASSOC.value,
    )
    with pytest.raises(TypeError, match="VERIFIED_FACT"):
        validate_advisory_contract(bad)


def test_mut_r6_22_accept_invalid_semantic_message_type_blocked():
    bad = _valid_advice(advice_type="AUTHORITATIVE_ORACLE_HINT")
    with pytest.raises(ValueError, match="Invalid semantic advice_type"):
        validate_advisory_contract(bad)


def test_mut_r6_23_no_fabricated_hermes_execution_records():
    env = detect_hermes_environment()
    actual_bin = shutil.which("hermes")
    if actual_bin is None:
        assert env["actual_hermes_cli_installed"] is False
        assert env["integration_category"] == "HERMES_COMPATIBLE_LIVE_LLM_HARNESS"
    else:
        assert env["actual_hermes_cli_installed"] is True


def test_mut_r6_24_access_confirmation_before_freeze_blocked():
    from hardware.behavioral_fidelity_r6 import run_r6_07_behavioral_fidelity

    prev = seed_guard_r6.CONFIRM_UNLOCKED
    try:
        seed_guard_r6.CONFIRM_UNLOCKED = False
        with pytest.raises(ConfirmationLockError):
            build_task_suite_r6("confirm")
        with pytest.raises(ConfirmationLockError):
            guard_r6_split("dev", seeds=[69001])
        # Audit CRITICAL-04: hardware benchmark must ALSO enforce confirmation lock!
        with pytest.raises(ConfirmationLockError):
            run_r6_07_behavioral_fidelity(split="confirm")
    finally:
        seed_guard_r6.CONFIRM_UNLOCKED = prev
