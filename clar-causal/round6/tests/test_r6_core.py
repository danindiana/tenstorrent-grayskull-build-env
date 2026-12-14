"""CLAR-Causal Round 6 — Unit, Contract, & Differential Reference Tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROUND6_DIR = Path(__file__).resolve().parent.parent
if str(ROUND6_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND6_DIR))

from advisor.advisory_credit import compute_paired_advisory_metrics
from benchmarks.task_suite_r6 import build_task_suite_r6
from communication.contracts import AdviceType, CausalStatus, StructuredAdvice, validate_advisory_contract
from cooperation.generalized_cooperation_r6 import run_r6_06_generalized_cooperation
from encoders.semantic_encoders import (
    BUDGET_TIERS,
    VALID_FORMATS,
    SemanticContentObject,
    audit_semantic_equivalence,
    encode_semantic_content,
)
from evaluators.immutable_verifier_r6 import ImmutableVerifierR6
from hardware.behavioral_fidelity_r6 import compute_behavioral_fidelity_metrics
from hermes.clar_advisor_r6 import CLARAdvisorR6
from reference.advisory_credit_ref import (
    ref_decision_regret,
    ref_nonadditive_interaction,
    ref_paired_help_harm,
)


def test_differential_paired_help_harm_against_reference():
    rng = np.random.default_rng(7)
    y0 = rng.integers(0, 2, size=50).tolist()
    ya = rng.integers(0, 2, size=50).tolist()
    ref = ref_paired_help_harm(y0, ya)
    base = [{"task_id": f"t{i}", "passed": bool(v), "total_tokens": 100, "latency_ms": 50.0} for i, v in enumerate(y0)]
    cond = [
        {"task_id": f"t{i}", "passed": bool(v), "total_tokens": 120, "latency_ms": 55.0, "advice_abstained": False}
        for i, v in enumerate(ya)
    ]
    prod = compute_paired_advisory_metrics(base, cond)
    assert abs(prod["p_help"] - ref["p_help"]) < 1e-4
    assert abs(prod["p_harm"] - ref["p_harm"]) < 1e-4
    assert abs(prod["delta_p"] - ref["delta_p"]) < 1e-4
    assert abs(prod["mcnemar_exact_p"] - ref["mcnemar_exact_p"]) < 1e-4


def test_differential_decision_regret_against_reference():
    rng = np.random.default_rng(11)
    s_ref = rng.normal(0.0, 1.0, size=(30, 16))
    s_app = s_ref + rng.normal(0.0, 0.12, size=(30, 16))
    u = rng.uniform(0.0, 1.0, size=(30, 16))
    ref = ref_decision_regret(s_app.tolist(), s_ref.tolist(), u.tolist())
    prod = compute_behavioral_fidelity_metrics(scores_approx=s_app, scores_fp64=s_ref, external_utilities=u, top_k=5)
    assert abs(prod["argmax_disagreement_rate"] - ref["argmax_disagreement_rate"]) < 1e-5
    assert abs(prod["mean_decision_regret"] - ref["mean_decision_regret"]) < 1e-5
    assert abs(prod["max_decision_regret"] - ref["max_decision_regret"]) < 1e-5


def test_differential_nonadditive_cooperation_formula():
    r = ref_nonadditive_interaction(0.50, 0.20, 0.55, 0.90)
    assert abs(r["T_i_given_empty"] - (-0.30)) < 1e-9
    assert abs(r["T_i_given_k"] - 0.35) < 1e-9
    assert abs(r["I_synergy"] - 0.65) < 1e-9


def test_advisor_11_methods_and_state_roundtrip():
    adv = CLARAdvisorR6(advisor_id="test_adv", gating_policy="clar_selective")
    ev_id = adv.record_event({"msg": "arrived"})
    act_id = adv.record_action({"act": "propose"})
    assert ev_id.startswith("ev_") and act_id.startswith("act_")

    adv.record_verified_outcome({
        "record_id": "rec_01",
        "context_text": "Fix causal attention mask diagonal k=0",
        "learned_content": "Use np.tril(np.ones((n, n), dtype=bool), k=0) for j <= i.",
        "preconditions": ("causal attention mask allowing j <= i",),
        "failure_modes": ("k=-1 masks diagonal",),
        "passed": True,
        "advice_type": AdviceType.PROCEDURAL_RECOMMENDATION.value,
        "causal_status": CausalStatus.VERIFIED_CAUSAL.value,
        "v_comm_prior": 0.45,
    })
    ctx = {"task_id": "t_1", "prompt_text": "Fix causal attention mask allowing j <= i", "recipient_id": "qwen3:4b-q4_K_M"}
    util = adv.estimate_advisory_utility(ctx)
    assert util["has_candidate"] is True

    selected = adv.select_advice(ctx)
    validate_advisory_contract(selected)
    encoded = adv.encode_advice(selected, fmt="minimal_procedure", budget_tokens=48)
    assert encoded.estimated_tokens <= 48

    adv.record_advice_disposition({
        "advice_id": selected.advice_id,
        "recipient_id": "qwen3:4b-q4_K_M",
        "delivered": not selected.abstain_flag,
        "passed": True,
        "advisor_prompt_tokens": encoded.estimated_tokens,
        "total_tokens": 140,
        "latency_ms": 900.0,
    })
    upd = adv.update_advisory_policy()
    assert upd["updated"] is True

    snap = adv.export_state()
    adv2 = CLARAdvisorR6()
    adv2.restore_state(snap)
    assert adv2.export_state() == snap


def test_all_10_formats_and_6_budgets_pass_equivalence_audit():
    k = SemanticContentObject(
        "k1",
        "row softmax with large logits",
        "subtract row max before exp to prevent float64 overflow",
        "subtract np.max(x, axis=1, keepdims=True) before np.exp",
        "exp(x - max(x)) / sum(exp(x - max(x)))",
        "exp(1000) overflows to inf causing inf/inf = NaN",
        "row-max shift leaves softmax mathematically identical",
        "if column softmax is needed, use axis=0",
    )
    msgs = [(k, encode_semantic_content(k, f, budget_tokens=128)) for f in VALID_FORMATS]
    aud = audit_semantic_equivalence(msgs)
    assert aud["passed"] is True
    assert len(aud["formats_audited"]) == 10
    for b in BUDGET_TIERS:
        m = encode_semantic_content(k, "minimal_procedure", budget_tokens=b)
        assert m.estimated_tokens <= max(b, 12) if b > 0 else m.estimated_tokens == 0


def test_dev_and_val_task_suites_disjoint_and_sanitized():
    dev = build_task_suite_r6("dev")
    val = build_task_suite_r6("val")
    assert len(dev) == 25 and len(val) == 25
    assert set(t.task_id for t in dev).isdisjoint(set(t.task_id for t in val))
    assert set(t.prompt for t in dev).isdisjoint(set(t.prompt for t in val))
    for tk in dev + val:
        ctx = tk.to_advisor_context()
        assert "family" not in ctx and "expected_token" not in ctx and "code_template" not in ctx


def test_non_fastica_cooperation_dev_seeds_positive_synergy():
    res = run_r6_06_generalized_cooperation(seeds=list(range(61001, 61009)), split="dev")
    assert res["uses_fastica"] is False
    assert res["both_non_fastica_mechanisms_confirmed"] is True


def test_task_generators_produce_100_unique_subtypes_and_prompts():
    """Verify Audit CRITICAL-02 fix: all 5 family generators have 20/20 unique subtypes (100 total)."""
    from benchmarks.task_suite_r6 import (
        _make_math_tasks,
        _make_scientific_tasks,
        _make_software_tasks,
        _make_systems_tasks,
        _make_workflow_tasks,
    )

    all_tks = []
    for maker in (_make_software_tasks, _make_math_tasks, _make_scientific_tasks, _make_systems_tasks, _make_workflow_tasks):
        tks = maker("dev", 20, 303)
        assert len(tks) == 20
        assert len({t.subtype for t in tks}) == 20
        assert len({t.prompt for t in tks}) == 20
        all_tks.extend(tks)
    assert len(all_tks) == 100
    assert len({t.subtype for t in all_tks}) == 100
