"""CLAR-Causal Round 5 — Unit Tests for 10 State-Intervention Operators, Advisor Contract & Demo."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from hermes.live_hermes_agent import AdvisorMetaPolicy, CLARMinimalAdvisor
from minimal.clar_minimal import (
    CLEAR_LEDGER,
    CLARMinimalLearner,
    CLARMinimalState,
    FREEZE_META_STATE,
    FREEZE_TASK_STATE,
    MetaLearningPolicy,
    RESET_META_STATE,
    RESET_OPTIMIZER,
    RESET_TASK_STATE,
    RESTORE_LEDGER,
    TRANSPLANT_META_STATE,
    TRANSPLANT_OPTIMIZER,
    TRANSPLANT_TASK_STATE,
    run_nine_step_demo,
)
from procedures.procedure_library import ImmutableEvaluator, ValidatedProcedureLibrary


def _make_trained_state(seed: int = 51001, dim: int = 6) -> CLARMinimalState:
    rng = np.random.default_rng(seed)
    psi = MetaLearningPolicy(forgetting_gamma=0.88, drift_z_threshold=1.9, resid_lr=0.03)
    st = CLARMinimalState.create(dim=dim, seed=seed, psi=psi)
    lrn = CLARMinimalLearner(st)
    for t in range(12):
        lrn.observe_and_update(rng.normal(size=dim), float(rng.normal()), timestamp=float(t))
    return lrn.state


def test_all_10_state_intervention_operators_bit_exact_isolation():
    src = _make_trained_state(seed=51001, dim=6)
    dst = CLARMinimalState.create(dim=6, seed=51002)
    d_src = src.component_digests()
    d_dst = dst.component_digests()

    # 1. FREEZE_TASK_STATE
    ft = FREEZE_TASK_STATE(src)
    assert ft.task_frozen is True and ft.component_digests() == d_src
    # Frozen learner must NOT mutate theta
    CLARMinimalLearner(ft).observe_and_update(np.ones(6), 5.0)
    assert ft.component_digests()["theta"] == d_src["theta"]

    # 2. FREEZE_META_STATE
    fm = FREEZE_META_STATE(src)
    assert fm.meta_frozen is True and fm.component_digests() == d_src

    # 3. RESET_TASK_STATE: mutates ONLY theta & task hypotheses (Audit LOW-03)
    rt = RESET_TASK_STATE(src)
    drt = rt.component_digests()
    assert drt["theta"] != d_src["theta"]
    for k in ("psi", "ledger", "optimizer", "proc_lib", "budget"):
        assert drt[k] == d_src[k]

    # 4. RESET_META_STATE: mutates ONLY psi
    rm = RESET_META_STATE(src)
    drm = rm.component_digests()
    assert drm["psi"] != d_src["psi"]
    for k in ("theta", "ledger", "optimizer", "hypotheses", "proc_lib", "budget"):
        assert drm[k] == d_src[k]

    # 5. TRANSPLANT_META_STATE: copies ONLY psi
    tm = TRANSPLANT_META_STATE(dst, src)
    dtm = tm.component_digests()
    assert dtm["psi"] == d_src["psi"]
    for k in ("theta", "ledger", "optimizer", "hypotheses", "proc_lib", "budget"):
        assert dtm[k] == d_dst[k]

    # 6. TRANSPLANT_TASK_STATE: copies ONLY theta
    tt = TRANSPLANT_TASK_STATE(dst, src)
    dtt = tt.component_digests()
    assert dtt["theta"] == d_src["theta"]
    for k in ("psi", "ledger", "optimizer", "hypotheses", "proc_lib", "budget"):
        assert dtt[k] == d_dst[k]

    # 7 & 8. CLEAR_LEDGER & RESTORE_LEDGER
    cl = CLEAR_LEDGER(src)
    assert len(cl.ledger) == 0 and cl.component_digests()["theta"] == d_src["theta"]
    rl = RESTORE_LEDGER(cl, src.ledger)
    assert rl.component_digests()["ledger"] == d_src["ledger"]

    # 9 & 10. RESET_OPTIMIZER & TRANSPLANT_OPTIMIZER
    ro = RESET_OPTIMIZER(src)
    assert ro.component_digests()["optimizer"] != d_src["optimizer"]
    assert ro.component_digests()["theta"] == d_src["theta"]
    assert ro.component_digests()["psi"] == d_src["psi"]
    to = TRANSPLANT_OPTIMIZER(dst, src)
    assert to.component_digests()["optimizer"] == d_src["optimizer"]
    assert to.component_digests()["theta"] == d_dst["theta"]


def test_nine_step_local_demo_runs_cleanly():
    out = run_nine_step_demo(seed=51001)
    assert out["step4_reset_task_preserves_psi"] is True
    assert out["step5_clear_ledger_empties_E"] is True
    assert out["step6_reset_opt_preserves_psi"] is True
    assert out["step7_transplant_preserves_dst_theta"] is True
    assert out["step8_restore_ledger_exact"] is True
    assert out["step9_freeze_and_memory_bytes"]["total_bytes"] == (
        out["step9_freeze_and_memory_bytes"]["persistent_param_bytes"]
        + out["step9_freeze_and_memory_bytes"]["external_ledger_bytes"]
    )


def test_hermes_advisor_12_methods_and_export_restore():
    adv = CLARMinimalAdvisor(mode="clar_minimal_adaptive")
    ev_id = adv.record_event({"kind": "obs", "msg": "start"})
    act_id = adv.record_action({"action": "check_axis"})
    assert ev_id.startswith("ev_") and act_id.startswith("ev_")
    adv.record_outcome(
        {
            "proc_id": "p_axis",
            "context_text": "fix wrong axis softmax normalization",
            "hint_text": "Use axis=1 with keepdims=True",
            "passed": True,
            "total_tokens": 80,
            "tags": ("software_bug", "axis"),
        }
    )
    hist = adv.query_relevant_history({"prompt_text": "softmax axis normalization"}, top_k=2)
    assert len(hist) == 1
    assert adv.estimate_procedure_credit("p_axis", {})["pass_rate"] == 1.0
    assert "pass_lift" in adv.estimate_action_credit("a0", {})
    unc = adv.estimate_uncertainty({"prompt_text": "softmax axis normalization"})
    assert 0.0 <= unc["epistemic"] <= 1.0
    advice = adv.propose_advice({"prompt_text": "fix wrong axis softmax normalization"})
    assert advice.abstain_flag is False and len(advice.expected_objective_effects) >= 2
    adv.record_advice_disposition(advice.advice_id, True, {"passed": True, "total_tokens": 90})
    upd = adv.update_learning_state({"passed": True})
    assert upd["meta_updated"] is True
    snap = adv.export_state()
    adv2 = CLARMinimalAdvisor()
    adv2.restore_state(snap)
    assert adv2.export_state() == snap


def test_validated_procedure_library_admits_passing_rejects_failing():
    def _v(x):
        return (x > 0.5, float(x))

    ev = ImmutableEvaluator(_v)
    lib = ValidatedProcedureLibrary(ev)
    assert lib.try_admit("bad_p", ("a",), ("tag1",), 0.1) is False
    assert lib.rejected_count == 1
    assert lib.try_admit("good_p", ("a", "b"), ("tag1",), 0.9) is True
    assert len(lib.query("tag1")) == 1
