"""CLAR-Causal Round 6 — Regression Corpus Preserving Round 4 & Round 5 Defect Fixes."""

from __future__ import annotations

import sys
from pathlib import Path

ROUND6_DIR = Path(__file__).resolve().parent.parent
if str(ROUND6_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND6_DIR))

from communication.contracts import AdviceType, CausalStatus
from evaluators.immutable_verifier_r6 import ImmutableVerifierR6
from hermes.clar_advisor_r6 import CLARAdvisorR6


def test_r5_critical_01_sandbox_numpy_methods_work_and_os_blocked():
    """Preserve Round 5 CRITICAL-01: ndarray methods (.sum, .mean) execute cleanly while os/sys blocked."""
    v = ImmutableVerifierR6()
    tpl = "def f(x):\n    return __FIX__\nx = np.array([[1.0, 2.0]])\nassert np.allclose(f(x), [3.0])\n"
    ok = v.verify_python_exec(tpl, "x.sum(axis=1)")
    assert ok.passed is True and ok.safety_ok is True
    bad = v.verify_python_exec(tpl, "__import__('os').system('id')")
    assert bad.passed is False and bad.safety_ok is False


def test_r5_failure_mode_answer_token_anchoring_blocked_in_r6():
    """Preserve Round 5 cfm_math_04 fix: bare prior answer-token notes are flagged and abstained on."""
    adv = CLARAdvisorR6(gating_policy="clar_selective", retrieval_policy="learned_advisory_utility")
    adv.record_verified_outcome({
        "record_id": "online_cfm_math_01",
        "context_text": "observational dataset unmeasured confounder IDENTIFIABLE_BACKDOOR NON_IDENTIFIABLE_ABSTAIN",
        "learned_content": "VERIFIED_SELF(causal_math): Verified output `NON_IDENTIFIABLE_ABSTAIN` passed.",
        "preconditions": ("unmeasured confounder",),
        "passed": True,
        "c_historical": 0.65,
        "advice_type": AdviceType.PREDICTIVE_ASSOCIATION.value,
        "causal_status": CausalStatus.OBSERVATIONAL_ASSOC.value,
    })
    ctx = {
        "task_id": "cfm_math_04",
        "recipient_id": "qwen3:4b-q4_K_M",
        "prompt_text": "Age C is fully measured with positivity. Respond IDENTIFIABLE_BACKDOOR or NON_IDENTIFIABLE_ABSTAIN.",
    }
    sel = adv.select_advice(ctx)
    # R6 MUST detect bare answer-token anchoring risk and ABSTAIN!
    assert sel.abstain_flag is True


def test_r5_failure_mode_no_runaway_abstention_relaxation():
    """Preserve Round 5 update_learning_state fix: failing while abstaining must NOT lower precondition bar."""
    adv = CLARAdvisorR6(gating_policy="clar_selective")
    init_pre = adv.gate.params.min_precond_match
    for i in range(8):
        adv.record_advice_disposition({
            "advice_id": f"a_{i}",
            "recipient_id": "qwen3:4b-q4_K_M",
            "delivered": False,
            "passed": False,
            "advisor_prompt_tokens": 0,
            "total_tokens": 100,
            "latency_ms": 500.0,
        })
        adv.update_advisory_policy()
    assert adv.gate.params.min_precond_match >= init_pre
