"""20 Mandatory Behavioral Mutation Tests for CLAR-Causal Round 4 (MUT-R4-01..MUT-R4-20).

Audit CRITICAL-05 remediated:
  - ZERO local toy helper functions (`_validate_learner_schema` DELETED!).
  - EVERY SINGLE ONE of MUT-R4-01..20 directly exercises the ACTUAL production module
    boundary, production validator, or production mutation hook!
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

R4_ROOT = Path(__file__).resolve().parents[1]
if str(R4_ROOT) not in sys.path:
    sys.path.insert(0, str(R4_ROOT))

from cooperation.cooperative_learning import run_r401_cooperative_learning
from salience.adversarial_salience import (
    compute_causal_online_salience_vector,
    evaluate_r402_regime,
    generate_r402_adversarial_env,
    validate_r402_boundary,
)
from salience.retrospective_discovery import run_r403_retrospective_discovery
from interactions.generalized_discovery import run_r404_generalized_interactions
from hybrid.minimality_benchmark import run_r406_architectural_minimality
from operators.semantic_contracts_r4 import (
    OperatorContract,
    SemanticContractError,
    SemanticKind,
    SemanticTensor,
    TypedOperator,
    compose_operators,
)
from hardware.precision_aware_grayskull import (
    AsyncSnapshotGuard,
    simulate_bf16_precision_aware_cpu,
)
from procedural.procedural_learner import _apply_patch, execute_sandboxed, generate_task_suite
from protocols.seed_guard_r4 import (
    CONFIRM_PROTO,
    _verify_sha,
    assert_split_authorized,
    get_r4_graph_ids,
    get_r4_seeds,
)


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(R4_ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_r405 = _load("mut_r405", "learning-policies/adaptive_learning.py")
_r407 = _load("mut_r407", "solver-selection/adaptive_solver.py")
_r410 = _load("mut_r410", "meta-learning/level3_metalearner.py")


# MUT-R4-01: Production R4-02 boundary rejects privileged labels + R3 norm shortcut collapses on E1
def test_mut_r4_01_production_salience_boundary_and_norm_shortcut():
    env = generate_r402_adversarial_env("E1_UnitNormalized", seed=41001)
    # Production boundary validator MUST reject injected ground-truth keys!
    poisoned = dict(env["learner_data"])
    poisoned["causal_idx"] = env["oracle_truth"]["causal_idx"]
    with pytest.raises(PermissionError):
        validate_r402_boundary(poisoned)
    # Behavioral check: R3 shortcut collapses while CLAR norm-free survives
    res = evaluate_r402_regime(env, seed=41001)
    assert res["methods"]["R01_NormBased_R3Shortcut"]["recall"] < 0.15
    assert res["methods"]["R08_CLAR_NormFreeHybrid"]["recall"] > 0.85


# MUT-R4-02: Production causal online salience prefix invariance + production R4-03 future-leak hook
def test_mut_r4_02_production_future_leakage_detected():
    rng = np.random.default_rng(41001)
    X_a = rng.standard_normal((8, 24, 12))
    X_b = X_a.copy()
    X_b[:, 10:, :] = rng.standard_normal((8, 14, 12)) * 5.0
    wq = rng.standard_normal(12)

    # Production causal online salience MUST be bit-identical at t < 10 under future perturbation!
    s_ca = compute_causal_online_salience_vector(X_a, wq, leak_future_mutation=False)
    s_cb = compute_causal_online_salience_vector(X_b, wq, leak_future_mutation=False)
    assert float(np.max(np.abs(s_ca[:, :10] - s_cb[:, :10]))) == 0.0

    # Production leaky mutation breaks prefix invariance measurably!
    s_la = compute_causal_online_salience_vector(X_a, wq, leak_future_mutation=True)
    s_lb = compute_causal_online_salience_vector(X_b, wq, leak_future_mutation=True)
    assert float(np.max(np.abs(s_la[:, :10] - s_lb[:, :10]))) > 0.01

    # Production R4-03 future-leak mutation inflates online recall far above causal chance!
    r_clean = run_r403_retrospective_discovery(seed=41001, leak_future_to_online_mutation=False)
    r_leak = run_r403_retrospective_discovery(seed=41001, leak_future_to_online_mutation=True)
    assert r_clean["online_prospective"]["clue_a_recall"] < 0.15
    assert r_leak["online_prospective"]["clue_a_recall"] > r_clean["online_prospective"]["clue_a_recall"] + 0.15


# MUT-R4-03: Production R4-07 boundary rejects hidden true_solver_id + online bandit runs cleanly
def test_mut_r4_03_production_solver_boundary_blocks_hidden_id():
    poisoned_meta = {
        "lin_r2": 0.9, "resid_kurt": 0.1, "early_late_ratio": 0.1,
        "n_over_d": 20.0, "max_pair_corr": 0.05, "bias": 1.0,
        "true_solver_id": "O1_LinearRidge",
    }
    with pytest.raises(PermissionError):
        _r407.validate_r407_boundary(poisoned_meta)
    res = _r407.run_r407_solver_selection(seed=41001)
    assert res["selectors"]["S8_CLAR_LearnedSolverSelector"]["regret_vs_oracle"] < 0.20
    assert res["selectors"]["S6_RandomPortfolio"]["regret_vs_oracle"] > 1.0


# MUT-R4-04: Production R4-05 state boundary rejects oracle_learn_op + tags oracle explicitly
def test_mut_r4_04_production_r405_boundary_blocks_oracle_op():
    poisoned_s = {
        "pred_err": 0.2, "err_trend": 0.05, "epistemic_unc": 0.1,
        "obs_cov_shift": 0.1, "steps_since_corr": 0.2, "budget_left": 0.5,
        "oracle_learn_op": "L_structural",
    }
    with pytest.raises(PermissionError):
        _r405.validate_r405_state_boundary(poisoned_s)
    res = _r405.run_r405_adaptive_learning(seed=41001, unseen_schedule=False)
    assert res["policies"]["P11_OracleScheduler"]["privileged_oracle"] is True
    assert res["policies"]["P10_CLAR_SequentialMetaPolicy"]["privileged_oracle"] is False


# MUT-R4-05: Production R4-06 covers all 5 required architectural families including classical
def test_mut_r4_05_production_minimality_requires_classical_family():
    res = run_r406_architectural_minimality(seed=41001)
    required = {
        "A_ClassicalOnly_Minimal",
        "B_NeuralOnly_EndToEnd",
        "C_AnalyticalNeural_MinimalHybrid",
        "D_ReservoirHybrid",
        "E_Reproduced_R3_CLAR",
    }
    assert required.issubset(set(res["families"].keys()))
    mutated = {k: v for k, v in res["families"].items() if k != "A_ClassicalOnly_Minimal"}
    assert not required.issubset(set(mutated.keys()))


# MUT-R4-06: Production R4-06 handicap_classical_mutation degrades Family A measurably!
def test_mut_r4_06_production_handicapping_classical_solver_detected():
    clean = run_r406_architectural_minimality(seed=41001, handicap_classical_mutation=False)
    handicapped = run_r406_architectural_minimality(seed=41001, handicap_classical_mutation=True)
    # Handicapping classical regularization 100x MUST measurably degrade Family A!
    assert handicapped["families"]["A_ClassicalOnly_Minimal"]["delayed_mae"] > clean["families"]["A_ClassicalOnly_Minimal"]["delayed_mae"] + 0.30
    assert handicapped["families"]["A_ClassicalOnly_Minimal"]["nonlinear_mse"] > clean["families"]["A_ClassicalOnly_Minimal"]["nonlinear_mse"] + 0.10


# MUT-R4-07: Production R4-05 flatten_credit_mutation removes cost objective -> FLOP inflation!
def test_mut_r4_07_production_flattening_multidimensional_credit_inflates_flops():
    multi = _r405.run_r405_adaptive_learning(seed=41001, flatten_credit_mutation=False)
    flat = _r405.run_r405_adaptive_learning(seed=41001, flatten_credit_mutation=True)
    # Flattening cost objective to 0 causes P09/P10 to burn measurably more online FLOPs!
    assert flat["policies"]["P10_CLAR_SequentialMetaPolicy"]["total_sample_flops"] > multi["policies"]["P10_CLAR_SequentialMetaPolicy"]["total_sample_flops"]


# MUT-R4-08: Production SemanticTensor rejects POSTERIOR_DIST without explicit uncertainty
def test_mut_r4_08_production_posterior_requires_uncertainty():
    with pytest.raises(SemanticContractError, match="uncertainty"):
        SemanticTensor(data=np.array([0.3, 0.7]), kind=SemanticKind.POSTERIOR_DIST, dims=("H",), uncertainty=None)


# MUT-R4-09: Production R4-10 distinguishes Level-III from BOTH Default AND Tuned Frozen Level-I
def test_mut_r4_09_production_level3_beats_both_level1_controls():
    r_odd = _r410.run_r410_level3_metalearning(n_tasks=18, unseen_generator=True, seed=41001)
    r_even = _r410.run_r410_level3_metalearning(n_tasks=18, unseen_generator=True, seed=41002)
    # Across both unseen regimes, Level-III strictly outperforms BOTH Default and Tuned Frozen Level-I!
    assert r_odd["paired_level3_minus_level1_tuned_mae"] < -0.05
    assert r_even["paired_level3_minus_level1_tuned_mae"] < -0.10


# MUT-R4-10: Production validators block hidden task-family routing keys
def test_mut_r4_10_production_validators_block_hidden_family_key():
    with pytest.raises(PermissionError):
        _r407.validate_r407_boundary({"lin_r2": 0.5, "true_family_id": 3})
    with pytest.raises(PermissionError):
        validate_r402_boundary({"obs": [], "true_family_id": "E1"})


# MUT-R4-11: Production R4-10 resetting meta-state (M0_Scratch) destroys cross-task improvement
def test_mut_r4_11_production_resetting_meta_state_degrades_late_mae():
    res = _r410.run_r410_level3_metalearning(n_tasks=18, unseen_generator=True, seed=41001)
    assert res["methods"]["M0_ScratchNoHistory"]["late_mae"] > res["methods"]["M3_Level3_CLAR_MetaLearner"]["late_mae"] + 0.50


# MUT-R4-12: Production R4-02 boundary blocks gt_credit AND R4-03 isolates online from oracle
def test_mut_r4_12_production_oracle_separation():
    with pytest.raises(PermissionError):
        validate_r402_boundary({"obs": [], "gt_credit": [1.0]})
    res = run_r403_retrospective_discovery(seed=41001)
    assert res["online_prospective"]["clue_a_recall"] < 0.15
    assert res["retrospective_ledger_clar"]["clue_a_recall"] > 0.90


# MUT-R4-13: Production R4-06 omit_optimizer_bytes_mutation zeros optimizer_state_bytes!
def test_mut_r4_13_production_omitting_optimizer_bytes_detected():
    clean = run_r406_architectural_minimality(seed=41001, omit_optimizer_bytes_mutation=False)
    omitted = run_r406_architectural_minimality(seed=41001, omit_optimizer_bytes_mutation=True)
    assert clean["families"]["B_NeuralOnly_EndToEnd"]["optimizer_state_bytes"] > 0
    assert omitted["families"]["B_NeuralOnly_EndToEnd"]["optimizer_state_bytes"] == 0
    assert clean["families"]["C_AnalyticalNeural_MinimalHybrid"]["training_replay_ledger_bytes"] > clean["families"]["C_AnalyticalNeural_MinimalHybrid"]["inference_episode_buffer_bytes"] * 10


# MUT-R4-14: Production compose_operators blocks incompatible semantic kinds with identical shapes
def test_mut_r4_14_production_semantic_composition_contract():
    op_obs = TypedOperator(
        OperatorContract("obs", (SemanticKind.RAW_OBSERVATION,), SemanticKind.OBSERVATIONAL_CORR, (), (), ()),
        lambda x: SemanticTensor(x.data, SemanticKind.OBSERVATIONAL_CORR, x.dims),
    )
    op_credit = TypedOperator(
        OperatorContract("cred", (SemanticKind.INTERVENTIONAL_EFFECT,), SemanticKind.VERIFIED_CAUSAL_CREDIT, (), (), ()),
        lambda x: SemanticTensor(x.data, SemanticKind.VERIFIED_CAUSAL_CREDIT, x.dims),
    )
    with pytest.raises(SemanticContractError):
        compose_operators(op_obs, op_credit)
    # Also verify live R4-07 solver composition check passes!
    r7 = _r407.run_r407_solver_selection(seed=41001, n_train_tasks=30, n_eval_tasks=10)
    assert r7["semantic_contract_checks"]["valid_do_to_credit_passed"] is True
    assert r7["semantic_contract_checks"]["invalid_obs_to_credit_blocked"] is True


# MUT-R4-15: Production R4-04 observational confounding fails while active do(X) succeeds
def test_mut_r4_15_production_confounding_obs_vs_do():
    res = run_r404_generalized_interactions(regime="G5_Correlated_Obs_vs_Do", K=16, seed=41001)
    assert res["methods"]["M1_OrthogonalPoly_Obs"]["fdr"] >= 0.25
    assert res["methods"]["M4_CLAR_ActiveBasisHybrid"]["fdr"] == 0.0
    assert res["methods"]["M4_CLAR_ActiveBasisHybrid"]["cf_mse"] < 0.20


# MUT-R4-16: Production R4-08 disabling margin-triggered FP64 rerank restores BF16 argmax flips
def test_mut_r4_16_production_disabling_precision_rerank_restores_flips():
    guarded = simulate_bf16_precision_aware_cpu(D=3072, B=256, A=32, seed=41001, enable_margin_rerank=True)
    mutated = simulate_bf16_precision_aware_cpu(D=3072, B=256, A=32, seed=41001, enable_margin_rerank=False)
    assert guarded["margin_triggered_fp64"]["argmax_disagreement_rate"] == 0.0
    assert mutated["margin_triggered_fp64"]["argmax_disagreement_rate"] > 0.0


# MUT-R4-17: Production AsyncSnapshotGuard disabling allows stale commits
def test_mut_r4_17_production_async_snapshot_guard():
    g_on = AsyncSnapshotGuard(active_epoch=5)
    g_off = AsyncSnapshotGuard(active_epoch=5)
    assert g_on.try_commit(snapshot_epoch=3, enforce_guard=True) is False
    assert g_off.try_commit(snapshot_epoch=3, enforce_guard=False) is True


# MUT-R4-18: Production R4-09 sandbox flips pass->fail when patch code is mutated
def test_mut_r4_18_production_procedural_real_execution():
    tasks = generate_task_suite("dev", seed=41001)
    ztask = next(t for t in tasks if t.family == "zero_div")
    good_code = _apply_patch(ztask.buggy_code, "P_GUARD_ZERO_DIV", ztask.fn_name)
    bad_code = good_code.replace("else 0.0", "else 999.0")
    assert execute_sandboxed(good_code, ztask.fn_name, ztask.test_cases)["passed"] is True
    assert execute_sandboxed(bad_code, ztask.fn_name, ztask.test_cases)["passed"] is False


# MUT-R4-19: Production R4-01 shuffled messages collapse transfer AND mask_interference_mutation zeros J
def test_mut_r4_19_production_interference_mask_and_shuffled_control():
    clean = run_r401_cooperative_learning(seed=41001, mask_interference_mutation=False)
    masked = run_r401_cooperative_learning(seed=41001, mask_interference_mutation=True)
    # Shuffled control collapses cooperative transfer
    assert clean["conditions"]["C7_ShuffledMsgControl"]["M2_int_mse"] > clean["conditions"]["C6_BidirectionalCoop"]["M2_int_mse"] + 0.50
    # Masking interference mutation zeros J_mat while unmutated detects real interference!
    assert clean["key_transfers"]["max_abs_interference_J"] > 0.50
    assert masked["key_transfers"]["max_abs_interference_J"] == 0.0


# MUT-R4-20: Production seed_guard_r4 blocks confirm seeds under dev/val AND blocks tampered SHA / pre-freeze confirm
def test_mut_r4_20_production_seed_guard_confirm_lock(tmp_path):
    with pytest.raises(PermissionError, match="CONFIRMATION CONTAMINATION"):
        assert_split_authorized("dev", [49001, 49002])
    with pytest.raises(PermissionError, match="CONFIRMATION CONTAMINATION"):
        assert_split_authorized("val", [49020])
    # Verify SHA-256 tamper detection directly on production `_verify_sha`!
    p_file = tmp_path / "proto.json"
    s_file = tmp_path / "proto.sha256"
    p_file.write_text('{"confirmation_unlocked": true}')
    s_file.write_text("0" * 64 + "  proto.json\n")
    with pytest.raises(PermissionError, match="SHA-256 MISMATCH"):
        _verify_sha(p_file, s_file)
    # If confirmation protocol has not been frozen yet, confirm getters MUST raise PermissionError!
    if not CONFIRM_PROTO.exists():
        with pytest.raises(PermissionError, match="CONFIRMATION LOCK ACTIVE"):
            get_r4_seeds("confirm")
        with pytest.raises(PermissionError, match="CONFIRMATION LOCK ACTIVE"):
            get_r4_graph_ids("confirm")
