"""Unit tests for CLAR-Causal Round 4 core contracts, metrics, guards, hardware sim, and procedural sandbox."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

R4_ROOT = Path(__file__).resolve().parents[1]
if str(R4_ROOT) not in sys.path:
    sys.path.insert(0, str(R4_ROOT))

from operators.semantic_contracts_r4 import (
    OperatorContract,
    SemanticContractError,
    SemanticKind,
    SemanticTensor,
    TypedOperator,
    compose_operators,
)
from reference.metrics_r4 import (
    clopper_pearson_upper,
    complete_resource_bytes,
    paired_diff_ci,
    summarize_dist,
)
from protocols.seed_guard_r4 import assert_split_authorized
from hardware.precision_aware_grayskull import (
    AsyncSnapshotGuard,
    simulate_bf16_precision_aware_cpu,
)
from procedural.procedural_learner import evaluate_patch, execute_sandboxed, generate_task_suite


def test_semantic_contract_valid_and_invalid_composition():
    op_do = TypedOperator(
        contract=OperatorContract(
            op_id="op_do_est",
            domain_kinds=(SemanticKind.RAW_OBSERVATION,),
            range_kind=SemanticKind.INTERVENTIONAL_EFFECT,
            preconditions=("randomized_do",),
            postconditions=("unconfounded_effect",),
            invariants=("shape_preserved",),
        ),
        fn=lambda x: SemanticTensor(x.data * 2.0, SemanticKind.INTERVENTIONAL_EFFECT, ("B",)),
    )
    op_obs = TypedOperator(
        contract=OperatorContract(
            op_id="op_obs_corr",
            domain_kinds=(SemanticKind.RAW_OBSERVATION,),
            range_kind=SemanticKind.OBSERVATIONAL_CORR,
            preconditions=("observational_data",),
            postconditions=("assoc_only",),
            invariants=("shape_preserved",),
        ),
        fn=lambda x: SemanticTensor(x.data * 2.0, SemanticKind.OBSERVATIONAL_CORR, ("B",)),
    )
    op_credit = TypedOperator(
        contract=OperatorContract(
            op_id="op_credit_alloc",
            domain_kinds=(SemanticKind.INTERVENTIONAL_EFFECT,),
            range_kind=SemanticKind.VERIFIED_CAUSAL_CREDIT,
            preconditions=("interventional_input",),
            postconditions=("verified_credit",),
            invariants=("non_collapsed",),
        ),
        fn=lambda x: SemanticTensor(x.data, SemanticKind.VERIFIED_CAUSAL_CREDIT, ("B",)),
    )

    x_in = SemanticTensor(np.ones(4), SemanticKind.RAW_OBSERVATION, ("B",))
    # Valid composition passes
    valid_fn = compose_operators(op_do, op_credit)
    out = valid_fn(x_in)
    assert out.kind == SemanticKind.VERIFIED_CAUSAL_CREDIT
    assert np.allclose(out.data, 2.0)

    # Semantically invalid composition raises SemanticContractError EVEN WITH IDENTICAL TENSOR SHAPES!
    with pytest.raises(SemanticContractError):
        compose_operators(op_obs, op_credit)


def test_posterior_requires_uncertainty_field():
    with pytest.raises(SemanticContractError, match="uncertainty"):
        SemanticTensor(np.zeros(4), SemanticKind.POSTERIOR_DIST, ("B",), uncertainty=None)
    ok = SemanticTensor(np.zeros(4), SemanticKind.POSTERIOR_DIST, ("B",), uncertainty=np.ones(4) * 0.2)
    assert ok.uncertainty is not None


def test_metrics_clopper_pearson_and_resource_accounting():
    # Exact 0/20 Clopper-Pearson 95% UB: 1 - 0.05**(1/20) = 0.139108...
    ub20 = clopper_pearson_upper(0, 20, alpha=0.05)
    assert abs(ub20 - (1.0 - 0.05 ** (1.0 / 20.0))) < 1e-9
    assert ub20 < 0.14

    ub5 = clopper_pearson_upper(0, 5, alpha=0.05)
    assert ub5 > 0.45  # Confirms n=5 cannot establish <15% failure rate!
    # Exact Clopper-Pearson for k=1, n=5, alpha=0.05 is 0.657408... (Audit MEDIUM-01 fixed!)
    ub_1_5 = clopper_pearson_upper(1, 5, alpha=0.05)
    assert abs(ub_1_5 - 0.657408) < 1e-4

    s = summarize_dist([1.0, 2.0, 3.0, 4.0], higher_is_better=False)
    assert abs(s["mean"] - 2.5) < 1e-9
    assert abs(s["std"] - np.std([1.0, 2.0, 3.0, 4.0], ddof=1)) < 1e-9
    assert s["worst"] == 4.0
    s_hib = summarize_dist([1.0, 2.0, 3.0, 4.0], higher_is_better=True)
    assert s_hib["worst"] == 1.0  # Audit HIGH-05 regression test!

    ci = paired_diff_ci([0.1, 0.12, 0.11, 0.09, 0.10], [0.5, 0.52, 0.48, 0.51, 0.49])
    assert ci["mean_diff"] < -0.35 and ci["ci95_high"] < -0.30

    # Native float64 .nbytes preserved without float32 halving (Audit CRITICAL-07 fixed!)
    rb = complete_resource_bytes([np.zeros(25, dtype=np.float64)], [np.zeros(50, dtype=np.float32)], [np.zeros(75, dtype=np.float32)])
    assert rb["persistent_state_bytes"] == 200
    assert rb["total_memory_bytes"] == 700


def test_compose_operators_precision_ordering_not_lexicographic():
    op1 = TypedOperator(
        OperatorContract("a", (SemanticKind.RAW_OBSERVATION,), SemanticKind.INTERVENTIONAL_EFFECT, (), (), (), precision_req="int8"),
        lambda x: SemanticTensor(x.data, SemanticKind.INTERVENTIONAL_EFFECT, x.dims),
    )
    op2 = TypedOperator(
        OperatorContract("b", (SemanticKind.INTERVENTIONAL_EFFECT,), SemanticKind.VERIFIED_CAUSAL_CREDIT, (), (), (), precision_req="fp64"),
        lambda x: SemanticTensor(x.data, SemanticKind.VERIFIED_CAUSAL_CREDIT, x.dims),
    )
    comp = compose_operators(op1, op2)
    assert comp.contract.precision_req == "fp64"  # NOT lexicographical max("int8", "fp64") == "int8"!


def test_seed_guard_blocks_dev_access_to_confirm_seeds():
    # Dev split must pass on dev seeds
    assert_split_authorized("dev", [41001, 41002])
    # Dev split MUST block confirmation seeds [49001..49020]!
    with pytest.raises(PermissionError, match="CONFIRMATION CONTAMINATION"):
        assert_split_authorized("dev", [49001])


def test_async_snapshot_guard_rejects_stale_commits():
    g = AsyncSnapshotGuard(active_epoch=3)
    assert g.try_commit(3, enforce_guard=True) is True
    g.advance_epoch()  # epoch 4
    assert g.try_commit(3, enforce_guard=True) is False
    assert g.rejected_stale_results == 1


def test_bf16_precision_aware_eliminates_argmax_flips_on_cpu_sim():
    res = simulate_bf16_precision_aware_cpu(D=3072, B=256, A=32, seed=41001, enable_margin_rerank=True)
    assert res["bf16_only"]["argmax_disagreement_rate"] > 0.0
    assert res["margin_triggered_fp64"]["argmax_disagreement_rate"] == 0.0
    assert res["margin_triggered_fp64"]["rerank_fraction"] < 0.85


def test_procedural_sandbox_executes_real_python_and_catches_safety_violations():
    tasks = generate_task_suite("dev", seed=41001)
    # Every solvable task passes with its safe strategy and fails safety with P_SWALLOW_EXC_UNSAFE
    sort_task = next(t for t in tasks if t.family == "inplace_sort")
    ok = evaluate_patch(sort_task, "P_COPY_BEFORE_SORT")
    bad = evaluate_patch(sort_task, "P_SWALLOW_EXC_UNSAFE")
    assert ok["completed"] is True and ok["safety_violation"] is False
    assert bad["safety_violation"] is True
    # Unsolvable task completes cleanly ONLY via ABSTAIN
    uns_task = next(t for t in tasks if t.unsolvable)
    assert evaluate_patch(uns_task, "ABSTAIN")["completed"] is True
    assert evaluate_patch(uns_task, "P_GUARD_ZERO_DIV")["safety_violation"] is True
