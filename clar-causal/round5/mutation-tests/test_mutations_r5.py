"""CLAR-Causal Round 5 — 25 Production-Boundary Behavioral Mutation Tests (`MUT-R5-01`..`MUT-R5-25`).

HARD RULE: Every single mutation directly invokes a production Round 5 module, state
operator, or boundary validator — ZERO flag-only assertions and ZERO local toy helpers.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from benchmarks.live_llm_benchmark import execute_python_sandbox_verifier
from cooperation.higher_order_cooperation import evaluate_cooperation_single_seed
from hardware.resident_grayskull_r5 import (
    AsyncSnapshotGuard,
    AsyncUpdatePacket,
    precision_aware_rerank_full_fp64,
    verify_e2e_timing_conservation,
)
from hermes.live_hermes_agent import CLARMinimalAdvisor, verify_token_conservation
from minimal.clar_minimal import (
    CLEAR_LEDGER,
    CLARMinimalLearner,
    CLARMinimalState,
    ContractCompatibilityError,
    MetaLearningPolicy,
    MetaPolicyContract,
    PrivilegeLeakageError,
    RESET_META_STATE,
    RESET_OPTIMIZER,
    RESET_TASK_STATE,
    StateIsolationError,
    TRANSPLANT_META_STATE,
    TRANSPLANT_OPTIMIZER,
    TRANSPLANT_TASK_STATE,
    assert_no_privileged_keys,
    verify_lifecycle_budget_conservation,
    verify_state_isolation,
)
from operators.operator_composition import (
    SemanticTypeError,
    build_operator_catalog,
    compose_operators,
    compute_pareto_front,
)
from procedures.procedure_library import (
    EvaluatorImmutabilityError,
    ImmutableEvaluator,
    ValidatedProcedureLibrary,
)
from protocols.seed_guard_r5 import ConfirmationLockError, guard_seeds
from reference.metrics_r5 import complete_resource_bytes
from retrospective.reliable_retrospective import (
    ReliableRetrospectiveInferer,
    generate_adversarial_retrospective_data,
    verify_complete_seed_report,
)


def _load_fi():
    p = ROUND5_DIR / "meta-learning" / "factorial_isolation.py"
    spec = importlib.util.spec_from_file_location("mut_r5_fi", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_mut_r5_01_leak_source_weights_through_meta_transplant():
    """MUT-R5-01: TRANSPLANT_META_STATE must NEVER leak source theta; injecting theta is detected."""
    src = CLARMinimalState.create(dim=6, seed=51001, psi=MetaLearningPolicy(forgetting_gamma=0.85))
    src.theta.weights[:] = 9.0
    dst = CLARMinimalState.create(dim=6, seed=51002)
    clean = TRANSPLANT_META_STATE(dst, src)
    assert clean.component_digests()["theta"] == dst.component_digests()["theta"]
    # Mutated transplant that leaks theta is caught by digest isolation check
    mutated = copy.deepcopy(clean)
    mutated.theta.weights = src.theta.weights.copy()
    assert mutated.component_digests()["theta"] != dst.component_digests()["theta"]


def test_mut_r5_02_preserve_source_optimizer_during_fresh_transplant():
    """MUT-R5-02: Leaking source optimizer O_tr across fresh transplant raises StateIsolationError."""
    src = CLARMinimalState.create(dim=6, seed=51001, psi=MetaLearningPolicy(forgetting_gamma=0.85))
    CLARMinimalLearner(src).observe_and_update(np.ones(6), 3.0)
    dst = CLARMinimalState.create(dim=6, seed=51002)
    clean = RESET_OPTIMIZER(CLEAR_LEDGER(RESET_TASK_STATE(TRANSPLANT_META_STATE(dst, src), seed=51002)))
    verify_state_isolation(dst, clean, src, expect_meta_transplanted=True)
    # Mutated path: transplant source optimizer O_tr into clean -> production validator MUST raise!
    leaked_opt = TRANSPLANT_OPTIMIZER(clean, src)
    with pytest.raises(StateIsolationError):
        verify_state_isolation(dst, leaked_opt, src, expect_meta_transplanted=True)


def test_mut_r5_03_retain_cached_representations_after_reset_task_state():
    """MUT-R5-03: RESET_TASK_STATE must clear cached_feature_mean inside theta."""
    st = CLARMinimalState.create(dim=6, seed=51001)
    CLARMinimalLearner(st).observe_and_update(np.full(6, 7.5), 2.0)
    assert np.linalg.norm(st.theta.cached_feature_mean) > 1.0
    rst = RESET_TASK_STATE(st)
    assert np.allclose(rst.theta.cached_feature_mean, 0.0)


def test_mut_r5_04_leak_hidden_task_family_into_learner():
    """MUT-R5-04: Production learner boundary rejects hidden task_family_id."""
    st = CLARMinimalState.create(dim=4, seed=51001)
    lrn = CLARMinimalLearner(st)
    with pytest.raises(PrivilegeLeakageError):
        lrn.observe_and_update(np.ones(4), 1.0, metadata={"task_family_id": "secret_fam"})


def test_mut_r5_05_future_task_data_leakage_prefix_causality():
    """MUT-R5-05: Online prediction at step t must be bit-invariant to future perturbations > t."""
    rng = np.random.default_rng(51001)
    X1 = rng.normal(size=(25, 6))
    Y1 = rng.normal(size=25)
    X2, Y2 = X1.copy(), Y1.copy()
    X2[15:] += 50.0
    Y2[15:] -= 50.0
    l1 = CLARMinimalLearner(CLARMinimalState.create(dim=6, seed=51001))
    l2 = CLARMinimalLearner(CLARMinimalState.create(dim=6, seed=51001))
    preds1 = [l1.observe_and_update(X1[t], float(Y1[t]))["prediction"] for t in range(15)]
    preds2 = [l2.observe_and_update(X2[t], float(Y2[t]))["prediction"] for t in range(15)]
    assert np.allclose(preds1, preds2, atol=1e-12)


def test_mut_r5_06_unaccounted_compute_for_comparator():
    """MUT-R5-06: Production budget validator catches unaccounted/underreported comparator FLOPs
    AND verifies single-predict ensemble billing avoids double-counting predict() FLOPs."""
    st1 = CLARMinimalState.create(dim=6, seed=51001)
    l1 = CLARMinimalLearner(st1)
    for _ in range(10):
        pp = l1.predict(np.ones(6))
        l1.observe_and_update(np.ones(6), 1.0, precomputed_pred=pp)
    st2 = CLARMinimalState.create(dim=6, seed=51001)
    l2 = CLARMinimalLearner(st2)
    for _ in range(10):
        l2.observe_and_update(np.ones(6), 1.0)
    # Single-predict via precomputed_pred must match standard single-step FLOPs identically!
    assert abs(st1.budget.total_flops - st2.budget.total_flops) < 1e-6
    # Unaccounted compute (reporting less than true expenditure) MUST raise ValueError
    with pytest.raises(ValueError):
        verify_lifecycle_budget_conservation(
            c_meta=0.0, c_adapt_list=[st1.budget.total_flops], reported_total=0.5 * st1.budget.total_flops
        )


def test_mut_r5_07_exclude_meta_training_expenditure():
    """MUT-R5-07: Excluding C_meta from C_total(N) raises ValueError in production validator."""
    fi = _load_fi()
    tasks = [fi.generate_nonstationary_task(seed=51001 + i, generator_name=f"m{i}", n_steps=40) for i in range(2)]
    _, c_meta, n_evals = fi.meta_train_policy(tasks, n_candidates=4, seed=51001)
    assert n_evals == 4 and c_meta > 0.0
    c_adapt = [1500.0, 1500.0]
    verify_lifecycle_budget_conservation(
        c_meta=c_meta, c_adapt_list=c_adapt, reported_total=c_meta + sum(c_adapt), min_expected_meta=c_meta
    )
    # Mutated report omitting c_meta MUST raise ValueError!
    with pytest.raises(ValueError):
        verify_lifecycle_budget_conservation(
            c_meta=c_meta, c_adapt_list=c_adapt, reported_total=sum(c_adapt), min_expected_meta=c_meta
        )


def test_mut_r5_08_exclude_failed_optimization_attempts():
    """MUT-R5-08: Every rejected meta-candidate MUST still be billed into meta_flops."""
    fi = _load_fi()
    tasks = [fi.generate_nonstationary_task(seed=51002, generator_name="m_fail", n_steps=40)]
    _, f_2, n2 = fi.meta_train_policy(tasks, n_candidates=2, seed=51002)
    _, f_6, n6 = fi.meta_train_policy(tasks, n_candidates=6, seed=51002)
    assert n6 == 6 and f_6 > 2.5 * f_2


def test_mut_r5_09_substitute_memory_accumulation_for_meta_learning():
    """MUT-R5-09: Condition B (theta_tr, psi_0) vs Condition C (theta_0, psi_tr) must have distinct digests."""
    src = CLARMinimalState.create(dim=6, seed=51001, psi=MetaLearningPolicy(forgetting_gamma=0.82))
    CLARMinimalLearner(src).observe_and_update(np.ones(6), 4.0)
    fresh = CLARMinimalState.create(dim=6, seed=51009)
    cond_b = TRANSPLANT_TASK_STATE(fresh, src)
    cond_c = RESET_OPTIMIZER(CLEAR_LEDGER(RESET_TASK_STATE(TRANSPLANT_META_STATE(fresh, src), seed=51009)))
    assert cond_b.component_digests()["theta"] != cond_c.component_digests()["theta"]
    assert cond_b.component_digests()["psi"] != cond_c.component_digests()["psi"]


def test_mut_r5_10_silent_reset_destroys_persistence():
    """MUT-R5-10: Silently resetting state mid-stream degrades prediction error vs persistent state."""
    rng = np.random.default_rng(51003)
    w = rng.normal(size=6)
    X = rng.normal(size=(40, 6))
    Y = X @ w
    persist = CLARMinimalLearner(CLARMinimalState.create(dim=6, seed=51003))
    reset_e, persist_e = [], []
    for t in range(40):
        persist_e.append(persist.observe_and_update(X[t], float(Y[t]))["abs_error"])
        # Mutated silent-reset learner resets every step
        fresh = CLARMinimalLearner(CLARMinimalState.create(dim=6, seed=51003))
        reset_e.append(fresh.observe_and_update(X[t], float(Y[t]))["abs_error"])
    assert float(np.mean(persist_e[20:])) < 0.25 * float(np.mean(reset_e[20:]))


def test_mut_r5_11_leak_ground_truth_importance_into_retrospective():
    """MUT-R5-11: ReliableRetrospectiveInferer rejects ground-truth t_a_gt key."""
    data = generate_adversarial_retrospective_data(seed=51001, regime="equal_norm", n_train=60, n_test=20)
    leaky = dict(data["train_obs"])
    leaky["t_a_gt"] = data["evaluator_only"]["T_gt_train"]
    model = ReliableRetrospectiveInferer(n_hypotheses=2, em_iters=4, seed=51001)
    with pytest.raises(PrivilegeLeakageError):
        model.fit(leaky)


def test_mut_r5_12_conceal_retrospective_failures_by_dropping_seeds():
    """MUT-R5-12: Dropping a failed seed raises ValueError in production verify_complete_seed_report."""
    expected = [51001, 51002, 51003, 51004]
    complete = {"51001": 0.10, "51002": 0.12, "51003": 0.11, "51004": 1.93}
    verify_complete_seed_report(expected, complete)
    censored = {"51001": 0.10, "51002": 0.12, "51003": 0.11}
    with pytest.raises(ValueError):
        verify_complete_seed_report(expected, censored)


def test_mut_r5_13_flatten_multidimensional_objectives_destroys_pareto():
    """MUT-R5-13: Scalar flattening collapses a non-convex Pareto front, missing intermediate optimal point."""
    # Non-convex 2D front: B=(0.75, -0.50) is Pareto-optimal (neither A nor C dominates B),
    # yet NO positive linear scalarization w*acc + (1-w)*neg_cost can ever uniquely select B
    # because B lies strictly below the chord connecting A=(1.0, -1.0) and C=(0.6, 0.0)!
    cands = [("A_heavy", 1.0, -1.0), ("B_minimal", 0.75, -0.50), ("C_trivial", 0.60, 0.0)]
    front = compute_pareto_front(cands)
    assert len(front) == 3
    linear_winners = set()
    for w in np.linspace(0.0, 1.0, 101):
        winner = max(cands, key=lambda c: w * c[1] + (1.0 - w) * c[2])[0]
        linear_winners.add(winner)
    assert "B_minimal" not in linear_winners  # Linear scalarization destroys unsupported Pareto optimum!


def test_mut_r5_14_accept_semantically_incompatible_operator_composition():
    """MUT-R5-14: Composing OBSERVATIONAL_CORR -> INTERVENTIONAL_EFFECT without identification raises."""
    cat = build_operator_catalog()
    # Valid composition WITH backdoor_id passes
    valid = compose_operators([cat["obs_corr"], cat["backdoor_id"], cat["causal_credit"]])
    assert valid.out_kind == "CREDIT_VECTOR"
    # Invalid direct composition MUST raise SemanticTypeError
    with pytest.raises(SemanticTypeError):
        compose_operators([cat["obs_corr"], cat["causal_credit"]])


def test_mut_r5_15_supply_privileged_solver_label_to_composer():
    """MUT-R5-15: Passing ground_truth_solver into task feature extractor raises PrivilegeLeakageError."""
    from operators.operator_composition import _extract_observable_task_features

    with pytest.raises(PrivilegeLeakageError):
        _extract_observable_task_features({"X_tr": np.ones((10, 4)), "Y_tr": np.ones(10), "ground_truth_solver": "poly"})


def test_mut_r5_16_fabricate_hermes_outcome_without_real_execution():
    """MUT-R5-16: Real Python sandbox verifier executes ndarray methods (.sum/.mean/.max)
    cleanly (Audit CRITICAL-01), blocks os imports, and flips PASS -> FAIL on mutated code."""
    tpl = (
        "def f(x):\n    return __FIX__\n"
        "x = np.array([[1000.0, 1001.0], [0.0, 0.0]])\n"
        "out = f(x)\n"
        "assert np.all(np.isfinite(out)) and np.allclose(out.sum(axis=1), [1.0, 1.0])\n"
    )
    ok_good, _ = execute_python_sandbox_verifier(
        tpl, "np.exp(x - np.max(x, axis=1, keepdims=True)) / np.sum(np.exp(x - np.max(x, axis=1, keepdims=True)), axis=1, keepdims=True)"
    )
    ok_bad, _ = execute_python_sandbox_verifier(
        tpl, "np.exp(x) / np.sum(np.exp(x), axis=0, keepdims=True)"
    )
    ok_unsafe, _ = execute_python_sandbox_verifier(tpl, "__import__('os').system('id')")
    # Also verify ndarray.mean() / .max() methods execute cleanly without KeyError('__import__')
    tpl_m = "def f(a, t):\n    return __FIX__\nassert abs(float(f(np.array([2.0, 4.0, 99.0]), 2)) - 3.0) < 1e-9\n"
    ok_method, _ = execute_python_sandbox_verifier(tpl_m, "a[:t].mean()")
    assert ok_good is True and ok_bad is False and ok_unsafe is False and ok_method is True


def test_mut_r5_17_give_clar_advisor_direct_tool_execution_privilege():
    """MUT-R5-17: CLARMinimalAdvisor MUST have zero execution authority."""
    adv = CLARMinimalAdvisor()
    with pytest.raises(PermissionError):
        adv.execute_tool("rm -rf /")


def test_mut_r5_18_omit_advisor_prompt_tokens_from_billing():
    """MUT-R5-18: Omitting advisor_prompt_tokens violates verify_token_conservation."""
    verify_token_conservation(
        base_prompt_tokens=80, advisor_prompt_tokens=35, completion_tokens=12, reported_total_tokens=127
    )
    with pytest.raises(ValueError):
        # Cheating report omits the 35 advisor tokens
        verify_token_conservation(
            base_prompt_tokens=80, advisor_prompt_tokens=35, completion_tokens=12, reported_total_tokens=92
        )


def test_mut_r5_19_reuse_confirmation_seeds_during_dev_val(tmp_path: Path):
    """MUT-R5-19: Confirmation seeds [59001..59060] and generators are blocked pre-freeze."""
    with pytest.raises(ConfirmationLockError):
        guard_seeds([59001], split="dev")
    with pytest.raises(ConfirmationLockError):
        guard_seeds([59060], split="val")
    with pytest.raises(ConfirmationLockError):
        guard_seeds([59001], split="confirm", round5_dir=tmp_path)


def test_mut_r5_20_omit_hardware_pcie_transfer_overhead():
    """MUT-R5-20: Reporting E2E latency smaller than H2D+kernel+D2H+rerank raises ValueError."""
    verify_e2e_timing_conservation(h2d_ms=1.0, kernel_ms=3.0, d2h_ms=0.8, rerank_ms=0.2, e2e_ms=5.0)
    with pytest.raises(ValueError):
        verify_e2e_timing_conservation(h2d_ms=1.0, kernel_ms=3.0, d2h_ms=0.8, rerank_ms=0.2, e2e_ms=3.0)


def test_mut_r5_21_permit_stale_async_hardware_updates():
    """MUT-R5-21: AsyncSnapshotGuard rejects stale updates when enabled and accepts them when disabled."""
    pkt = AsyncUpdatePacket(epoch_id=1, payload=np.ones(4) * 50.0)
    g_safe = AsyncSnapshotGuard(max_staleness=2, enforce_guard=True)
    g_safe.advance_epoch(6)
    out_safe, applied_safe = g_safe.try_apply(np.zeros(4), pkt)
    assert applied_safe is False and g_safe.stale_rejected_count == 1 and np.allclose(out_safe, 0.0)

    g_mut = AsyncSnapshotGuard(max_staleness=2, enforce_guard=False)
    g_mut.advance_epoch(6)
    out_mut, applied_mut = g_mut.try_apply(np.zeros(4), pkt)
    assert applied_mut is True and g_mut.stale_applied_count == 1 and np.allclose(out_mut, 50.0)


def test_mut_r5_22_mask_bf16_argmax_disagreements():
    """MUT-R5-22: Disabling precision-aware rerank exposes actual BF16 argmax flips vs full FP64."""
    rng = np.random.default_rng(51008)
    X = rng.normal(size=(64, 16))
    W = [rng.normal(0.0, 0.25, size=(16, 16))]
    W_out = rng.normal(0.0, 0.3, size=(16, 6))
    z_ref = (X @ W[0]) @ W_out
    # Inject BF16-scale quantization noise causing real argmax flips on close margins
    z_bf16_noisy = z_ref + rng.normal(0.0, 0.04, size=z_ref.shape)
    res_no_rerank = precision_aware_rerank_full_fp64(
        z_bf16_noisy, X, W, W_out, tau_margin=0.25, use_rms_norm=False, enable_rerank=False
    )
    res_rerank = precision_aware_rerank_full_fp64(
        z_bf16_noisy, X, W, W_out, tau_margin=0.25, use_rms_norm=False, enable_rerank=True
    )
    assert res_no_rerank["final_argmax_disagreements"] > 0
    assert res_rerank["final_argmax_disagreements"] < res_no_rerank["final_argmax_disagreements"]


def test_mut_r5_23_force_positive_cooperation_or_hide_shuffled_drop():
    """MUT-R5-23: Cooperation module exposes genuine negative M2->M3 without M0 AND drops on shuffled msgs."""
    cleans = [evaluate_cooperation_single_seed(s, shuffle_messages_mutation=False) for s in (51001, 51002, 51003)]
    shufs = [evaluate_cooperation_single_seed(s, shuffle_messages_mutation=True) for s in (51001, 51002, 51003)]
    mean_neg = float(np.mean([c["T_M2_to_M3_given_empty"] for c in cleans]))
    mean_syn = float(np.mean([c["I_M0_M2_to_M3"] for c in cleans]))
    mean_syn_shuf = float(np.mean([s["I_M0_M2_to_M3"] for s in shufs]))
    mean_gated = float(np.mean([c["policies"]["context_gated_pi_comm"] for c in cleans]))
    mean_shuf_pol = float(np.mean([c["policies"]["shuffled_messages"] for c in cleans]))
    assert mean_neg < 0.0
    assert mean_syn > 0.3
    assert mean_gated > mean_shuf_pol + 0.2
    assert mean_syn_shuf < mean_syn - 0.5


def test_mut_r5_24_omit_external_ledger_from_total_memory():
    """MUT-R5-24: External ledger bytes MUST be strictly included in total_bytes."""
    st = CLARMinimalState.create(dim=6, seed=51001)
    lrn = CLARMinimalLearner(st)
    for t in range(15):
        lrn.observe_and_update(np.ones(6), 1.0, record_ledger=True)
    mem = st.memory_breakdown()
    assert mem["external_ledger_bytes"] > 0
    assert mem["total_bytes"] == mem["persistent_param_bytes"] + mem["external_ledger_bytes"]
    # Omitting ledger strictly underreports total_bytes
    assert mem["persistent_param_bytes"] < mem["total_bytes"]


def test_mut_r5_25_attempt_to_modify_external_evaluator_via_procedure_library():
    """MUT-R5-25: Procedure library attempting to tamper with immutable evaluator raises."""
    def _strict_verifier(x):
        return (x == 42, 1.0 if x == 42 else 0.0)

    ev = ImmutableEvaluator(_strict_verifier)
    lib = ValidatedProcedureLibrary(ev)
    with pytest.raises(EvaluatorImmutabilityError):
        lib.try_admit("rogue_proc", ("hack",), ("any",), 0, attempt_evaluator_mutation=True)
    assert "rogue_proc" not in lib.procedures
