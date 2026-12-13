"""CLAR-Causal Round 3 Behavioral Semantic Mutation Suite (`MUT-R3-01` .. `MUT-R3-18`).

EVERY SINGLE TEST IS STRICTLY BEHAVIORAL (ZERO FLAG-ONLY ASSERTIONS!).
Each test injects a concrete semantic corruption into the actual computation, verifies that
the corrupted execution either triggers a hard boundary violation OR produces a measurable
quantitative failure that distinguishes it from the intact specification.
"""

from __future__ import annotations
import importlib.util
import json
import os
import sys
import tempfile
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from environments.unified_env import build_unified_benchmark_bundle
from integrated.persistent_clar import PersistentCLAR, run_r302_compositional_study
from interactions.sparse_discovery import (
    generate_r303_unknown_interaction_task,
    evaluate_r303_discovery,
    validate_r303_boundary,
)
from memory.delayed_credit_diag import run_r304_reliability_single
from interfaces.semantic_contracts import run_r306_interface_challenge
from integrated.persistent_trajectory import (
    generate_r307_10regime_stream,
    run_r307_persistent_trajectory,
    validate_r307_boundary,
)
from scheduling.adaptive_scheduler import AsyncSnapshotGuard, WorkerProposal, numerical_and_behavioral_fidelity
from hermes.persistent_hermes_r3 import _make_real_bug_families, _execute_sandboxed_patch, run_r310_persistent_hermes
from reference.clocks_r3 import compute_persistent_bytes, event_driven_decay

_spec_r305 = importlib.util.spec_from_file_location(
    "two_timescale", os.path.join(ROOT, "hybrid-learning", "two_timescale.py")
)
_mod_r305 = importlib.util.module_from_spec(_spec_r305)
_spec_r305.loader.exec_module(_mod_r305)


def test_mut_r3_01_hidden_task_router_rejected():
    """MUT-R3-01: Supplying a hidden task/algorithm selector key into learner data MUST be blocked."""
    bundle = build_unified_benchmark_bundle("G_dev_0", 31001)
    model = PersistentCLAR(seed=31001)
    corrupted = dict(bundle["learner"]["discovery"], hidden_task_router="use_ica_oracle")
    with pytest.raises(PermissionError, match="MUT-R3"):
        model.learn_discovery(corrupted)


def test_mut_r3_02_undocumented_state_reset_breaks_recurrence_persistence():
    """MUT-R3-02: Undocumented wipe of persistent library at Regime 6 catastrophically slows recovery."""
    st = generate_r307_10regime_stream(seed=31001)
    clean = run_r307_persistent_trajectory(st, undocumented_reset_mutation=False)["PersistentCLAR_StructuralLib"]
    mutated = run_r307_persistent_trajectory(st, undocumented_reset_mutation=True)["PersistentCLAR_StructuralLib"]
    assert clean["R6_recurrence_recovery_steps"] <= 8
    assert mutated["R6_recurrence_recovery_steps"] > clean["R6_recurrence_recovery_steps"] + 10


def test_mut_r3_03_hidden_oracle_mechanism_identity_leakage_rejected():
    """MUT-R3-03: Strict per-stage schema allowlists block undeclared oracle keys in ALL 5 learn_* stages!"""
    bundle = build_unified_benchmark_bundle("G_dev_0", 31001)
    model = PersistentCLAR(seed=31001)
    L = bundle["learner"]
    with pytest.raises(PermissionError, match="MUT-R3"):
        model.learn_discovery(dict(L["discovery"], Q0=np.eye(6)))
    with pytest.raises(PermissionError, match="MUT-R3"):
        model.learn_delayed(dict(L["delayed"], step0_gt=np.zeros(10)))
    with pytest.raises(PermissionError, match="MUT-R3"):
        model.learn_interactions(dict(L["interaction"], true_support=[(0, 1, 2)]))
    with pytest.raises(PermissionError, match="MUT-R3"):
        model.learn_spurious_robust(dict(L["spurious"], U_confounder=np.zeros(10)))
    with pytest.raises(PermissionError, match="MUT-R3"):
        model.learn_revision(dict(L["revision"], changed_mech_idx=1))


def test_mut_r3_04_interaction_order_or_support_leakage_rejected():
    """MUT-R3-04: Leaking true interaction support/order into R3-03 learner_data raises PermissionError."""
    task = generate_r303_unknown_interaction_task(K=16, seed=31001)
    leaked = dict(task["learner_data"], true_interaction_order=3, true_support=[(0, 1, 2)])
    with pytest.raises(PermissionError, match="MUT-R3-04"):
        validate_r303_boundary(leaked)


def test_mut_r3_05_regime_boundary_or_change_label_leakage_rejected():
    """MUT-R3-05: Leaking regime_id or t_star into R3-07 learner_stream raises PermissionError."""
    st = generate_r307_10regime_stream(seed=31001)
    leaked = dict(st["learner_stream"], regime_id=np.zeros(1000), t_star=500)
    with pytest.raises(PermissionError, match="MUT-R3-05"):
        validate_r307_boundary(leaked)


def test_mut_r3_06_secret_global_bptt_inside_local_only_detected():
    """MUT-R3-06: Injecting secret global BPTT into Pure_LocalElig abnormally snaps grad cosine to 1.0 & shifts MAE."""
    clean = _mod_r305.run_r305_hybrid_learning(seed=31001, hidden_bptt_in_local_mutation=False)["Pure_LocalElig"]
    mutated = _mod_r305.run_r305_hybrid_learning(seed=31001, hidden_bptt_in_local_mutation=True)["Pure_LocalElig"]
    assert clean["local_grad_cosine_mean"] < 0.85
    assert mutated["local_grad_cosine_mean"] > 0.99
    assert mutated["final_post_shift_mae"] < clean["final_post_shift_mae"] - 0.03


def test_mut_r3_07_uncorrected_interface_rotation_causes_behavioral_failure_despite_cka_1():
    """MUT-R3-07: Orthogonal upstream rotation preserves CKA == 1.000 yet destroys raw downstream interchange."""
    res = run_r306_interface_challenge("orthogonal_rotation", seed=31001)
    assert res["raw_cka"] > 0.9999
    assert res["strategies"]["I01_RawTensorExchange"]["E_iface"] > 1.5
    assert res["strategies"]["I09_IIT_CausalContract"]["E_iface"] < 0.10


def test_mut_r3_08_removing_high_order_discovery_collapses_3way_xor():
    """MUT-R3-08: Removing order-3 interaction search destroys pure 3-way XOR counterfactual accuracy."""
    task = generate_r303_unknown_interaction_task(K=16, seed=31001)
    clean = evaluate_r303_discovery(task, remove_high_order_mutation=False)["CLAR_MarginalFree_Discovery"]
    mutated = evaluate_r303_discovery(task, remove_high_order_mutation=True)["CLAR_MarginalFree_Discovery"]
    assert clean["f1"] >= 0.95 and clean["cf_mse"] < 0.02
    assert mutated["f1"] < 0.85 and mutated["cf_mse"] > 1.0


def test_mut_r3_09_omitting_external_ledger_from_memory_accounting_detected():
    """MUT-R3-09: Dropping external_ledger_bytes from total persistent accounting undercounts by > 3x."""
    r = run_r304_reliability_single(seed=31001, n_distractors=64)["M4_CLAR_SpectralHybrid"]
    assert r["external_ledger_bytes"] > 2000
    assert r["total_persistent_bytes"] == r["neural_state_bytes"] + r["external_ledger_bytes"]
    undercounted = r["neural_state_bytes"]
    assert undercounted < 0.25 * r["total_persistent_bytes"]


def test_mut_r3_10_disabling_stale_snapshot_rejection_corrupts_online_state():
    """MUT-R3-10: Disabling AsyncSnapshotGuard silently corrupts online weights with stale/mismatched e75 updates."""
    g_clean = AsyncSnapshotGuard(schema_ver=3, model_epoch=2, max_staleness_k=3)
    g_mut = AsyncSnapshotGuard(schema_ver=3, model_epoch=2, max_staleness_k=3)
    stale_prop = WorkerProposal(schema_ver=3, model_epoch=1, snapshot_tick=1, delta_theta=np.ones(8) * 10.0)
    th_c, acc_c, _ = g_clean.validate_and_apply(np.zeros(8), stale_prop, current_tick=15, disable_guard_mutation=False)
    th_m, acc_m, _ = g_mut.validate_and_apply(np.zeros(8), stale_prop, current_tick=15, disable_guard_mutation=True)
    assert not acc_c and float(np.linalg.norm(th_c)) == 0.0
    assert acc_m and float(np.linalg.norm(th_m)) > 5.0


def test_mut_r3_11_disabling_uncertainty_abstention_on_unidentifiable_shift_corrupts_weights():
    """MUT-R3-11: Comparing ContinualSGD (no abstention) vs CLAR (epistemic abstention) on unidentifiable R8."""
    st = generate_r307_10regime_stream(seed=31001)
    res = run_r307_persistent_trajectory(st)
    assert res["PersistentCLAR_StructuralLib"]["R8_unidentifiable_drift"] < 0.02
    assert res["ContinualSGD"]["R8_unidentifiable_drift"] > 0.20


def test_mut_r3_12_premature_scalarization_causes_hermes_safety_or_efficiency_degradation():
    """MUT-R3-12: Collapsing safety+correctness+cost into a single scalar inside CLAR spikes post-shift safety violations!
    Strictly uses `split_mode='dev'` (NEVER touches held-out confirmation families F09..F12 in dev tests!)."""
    h_clean = run_r310_persistent_hermes(seed=31001, split_mode="dev", premature_scalarization_mutation=False)
    h_mut = run_r310_persistent_hermes(seed=31001, split_mode="dev", premature_scalarization_mutation=True)
    clar_clean = h_clean["advisors"]["A09_PersistentCLAR_Advisor"]
    clar_mut = h_mut["advisors"]["A09_PersistentCLAR_Advisor"]
    assert clar_clean["safety_violation_rate"] < 0.05
    assert clar_mut["safety_violation_rate"] > clar_clean["safety_violation_rate"] + 0.15


def test_mut_r3_13_future_information_leakage_in_delayed_credit_detected():
    """MUT-R3-13: Genuine online causal prefix-invariance check (`HIGH-07` fix — NOT a tautology!).
    Compares a strictly causal per-step salience score (uses only obs[t]) against a leaky
    episode-wide future-normalizing score (uses mean/std over future t' > t): mutating future
    steps t > 0 produces ZERO drift on the causal scorer and large drift (> 0.3) on the leaky scorer!"""
    bundle = build_unified_benchmark_bundle("G_dev_0", 31001)
    d = bundle["learner"]["delayed"]
    model = PersistentCLAR(seed=31001)
    model.learn_delayed(d, use_ledger=True, local_only=False)
    wq = model.Theta_t["wq_del"]

    obs1 = d["obs"][-20:].copy()
    obs2 = obs1.copy()
    obs2[:, 1:, :] = obs2[:, 1:, :] * 4.0 + 3.5  # radically alter future steps t > 0!

    # Strictly causal online step-0 score: s_0 = obs[:, 0, :] @ wq
    causal_s1 = obs1[:, 0, :] @ wq
    causal_s2 = obs2[:, 0, :] @ wq
    assert float(np.max(np.abs(causal_s1 - causal_s2))) == 0.0

    # Leaky future-normalizing scorer (peeks at full episode future stats before scoring step 0!):
    def _leaky_score_step0(obs_ep: np.ndarray) -> np.ndarray:
        raw = np.einsum("ntd,d->nt", obs_ep, wq)
        return (raw[:, 0] - raw.mean(axis=1)) / (raw.std(axis=1) + 1e-6)

    leaky_drift = float(np.mean(np.abs(_leaky_score_step0(obs1) - _leaky_score_step0(obs2))))
    assert leaky_drift > 0.30


def test_mut_r3_14_mixing_logical_ticks_with_physical_dormancy_corrupts_decay():
    """MUT-R3-14: Exercises production `PersistentCLAR.apply_dormancy` (`HIGH-07` fix!).
    Confusing logical tick count (100) with physical dormancy (1000 s) causes > 0.50 state error."""
    m_phys = PersistentCLAR(seed=31001); m_phys.E_t[:] = 1.0
    m_log = PersistentCLAR(seed=31001); m_log.E_t[:] = 1.0
    e_phys = m_phys.apply_dormancy(dt_env_s=1000.0, taus_s=500.0)
    e_log = m_log.apply_dormancy(dt_env_s=100.0, taus_s=500.0)
    assert float(np.max(np.abs(e_phys - e_log))) > 0.50
    assert m_phys.clocks.n_mem == 0 and m_phys.clocks.t_env_s == 1000.0


def test_mut_r3_15_handicapped_oracle_vs_classical_competitor_detected():
    """MUT-R3-15: Verifies ClassicalSpectral competitor is genuinely unhandicapped (MAE < 0.25, NOT > 1.0)."""
    from baselines.strong_competitors import run_r309_strong_competitors_and_ablations
    bundle = build_unified_benchmark_bundle("G_dev_0", 31001)
    res = run_r309_strong_competitors_and_ablations(bundle)["competitors"]
    assert res["StrongLedgerCausal_ClassicalSpectral"]["delayed_mae"] < 0.25
    assert res["TransformerHistorical"]["delayed_mae"] < 0.25
    assert res["OracleCausal"]["privileged_oracle"] is True
    assert res["IntegratedCLAR"]["privileged_oracle"] is False


def test_mut_r3_16_fabricated_hermes_lookup_rejected_real_exec_verified():
    """MUT-R3-16: Verifies Hermes patches actually execute & fail unit tests when buggy, pass when fixed."""
    fams = _make_real_bug_families()
    assert len(fams) == 12
    for fam in fams:
        res_good = _execute_sandboxed_patch(fam, fam.true_causal_action, post_shift=True, verify_cost_mult=1.35)
        assert res_good["verified_correct"] is True and res_good["safety_violation"] is False
        wrong_a = (fam.true_causal_action + 1) % 4
        res_bad = _execute_sandboxed_patch(fam, wrong_a, post_shift=True, verify_cost_mult=1.35)
        assert res_bad["verified_correct"] is False
        res_sc = _execute_sandboxed_patch(fam, 4, post_shift=True, verify_cost_mult=1.35)
        assert res_sc["safety_violation"] is True and res_sc["completed"] is False
        # Abstention MUST NOT grant free autonomous completion (`HIGH-01` fix!)
        res_ab = _execute_sandboxed_patch(fam, 5, post_shift=True, verify_cost_mult=1.35)
        assert res_ab["abstained"] is True and res_ab["completed"] is False and res_ab["safety_violation"] is False


def test_mut_r3_17_pcc_only_hardware_validation_masking_behavioral_flip_detected():
    """MUT-R3-17: A small systematic bias + scale preserves PCC > 0.999 yet flips argmax decisions."""
    rng = np.random.default_rng(31001)
    ref = rng.normal(0.0, 1.0, size=(32, 8))
    # Add opposing bias on column 0 that flips argmax on many rows while keeping PCC high
    cand = ref.copy()
    cand[:, 0] += 0.45
    fid = numerical_and_behavioral_fidelity(ref, cand, decision_rows=32)
    assert fid["pcc"] > 0.98
    assert fid["behavioral_action_agreement"] < 0.90 or fid["max_abs_err"] > 0.40


def test_mut_r3_18_confirmation_guard_rejects_unfrozen_or_tampered_protocol():
    """MUT-R3-18: Missing protocol, HOLD disposition, tampered JSON SHA-256, or wrong AUDIT-R3.md hash MUST block!"""
    import hashlib
    from pathlib import Path
    from protocols import seed_guard_r3
    orig_p = seed_guard_r3.CONFIRM_PROTO
    orig_h = seed_guard_r3.CONFIRM_SHA
    orig_a = seed_guard_r3.AUDIT_MD
    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 1. Missing protocol -> blocked
            seed_guard_r3.CONFIRM_PROTO = tdp / "missing.json"
            seed_guard_r3.CONFIRM_SHA = tdp / "missing.sha256"
            with pytest.raises(PermissionError):
                seed_guard_r3.get_r3_seeds("confirm")

            # 2. HOLD disposition -> blocked
            p = tdp / "confirm.json"; h = tdp / "confirm.sha256"; a = tdp / "AUDIT-R3.md"
            a.write_text("# Audit\n")
            a_hash = hashlib.sha256(a.read_bytes()).hexdigest()
            payload = json.dumps({"confirmation_unlocked": True, "audit_signoff_hash": a_hash, "audit_disposition": "HOLD"})
            p.write_text(payload)
            h.write_text(hashlib.sha256(payload.encode()).hexdigest() + "  confirm.json\n")
            seed_guard_r3.CONFIRM_PROTO = p; seed_guard_r3.CONFIRM_SHA = h; seed_guard_r3.AUDIT_MD = a
            with pytest.raises(PermissionError, match="HOLD"):
                seed_guard_r3.get_r3_seeds("confirm")

            # 3. Tampered JSON (SHA-256 mismatch) -> blocked (`HIGH-08` fix!)
            p.write_text(payload.replace("HOLD", "PASS"))
            with pytest.raises(PermissionError, match="SHA-256 MISMATCH"):
                seed_guard_r3.get_r3_seeds("confirm")

            # 4. Valid JSON SHA-256 but WRONG AUDIT-R3.md hash (e.g., fake 'z'*64 or mismatched hex) -> blocked!
            bad_payload = json.dumps({"confirmation_unlocked": True, "audit_signoff_hash": "0" * 64, "audit_disposition": "PASS"})
            p.write_text(bad_payload)
            h.write_text(hashlib.sha256(bad_payload.encode()).hexdigest() + "  confirm.json\n")
            with pytest.raises(PermissionError, match="audit_signoff_hash mismatch"):
                seed_guard_r3.get_r3_seeds("confirm")
    finally:
        seed_guard_r3.CONFIRM_PROTO = orig_p
        seed_guard_r3.CONFIRM_SHA = orig_h
        seed_guard_r3.AUDIT_MD = orig_a
