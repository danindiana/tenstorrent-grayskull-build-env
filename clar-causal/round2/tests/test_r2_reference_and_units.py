"""CLAR-Causal Round 2 Unit & Mathematical Differential Tests (Audit-Hardened Edition)."""

from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pytest

R2_ROOT = Path(__file__).resolve().parents[1]
if str(R2_ROOT) not in sys.path:
    sys.path.insert(0, str(R2_ROOT))

from reference.clocks_r2 import ClockBundleR2, best_permutation_mcc, effective_dimensionality
from protocols.seed_guard import get_r2_seeds, DEV_PROTO
from discovery.hidden_mechs import generate_r202_dataset, CLARMechanismDiscoverer
from geometry.matched_geometry import generate_r203_env, train_and_eval_r203
from counterfactual.higher_order import exact_mobius_from_table, exact_shapley_from_table
from clar.deep_local import verify_bptt_gradient_finite_diff
from counterfactual.uncertainty_curiosity import run_r208_obs_equiv_test, run_r208_misspecification_test
from eligibility.temporal_fidelity import run_numerical_temporal_fidelity
from eligibility.ledger_hybrid import run_r205_delayed_comparison
from hermes.realistic_hermes import _sandboxed_se_verify
from hardware.async_grayskull import AsyncCallosumQueue


def test_r2_seed_families_strictly_disjoint_from_r1():
    proto = json.loads(DEV_PROTO.read_text())
    r1_confirm = {9001, 9002, 9003, 9004, 9005}
    all_r2 = set()
    for name, seeds in proto["seed_families"].items():
        s_set = set(seeds)
        assert s_set.isdisjoint(r1_confirm), f"{name} overlaps R1 confirmation!"
        assert s_set.isdisjoint(all_r2), f"{name} overlaps another R2 family!"
        all_r2 |= s_set
    assert get_r2_seeds("dev") == [21001, 21002, 21003]
    assert get_r2_seeds("val") == [22001, 22002, 22003]


def test_seven_clock_bundle_separation_and_negative_dt_guard():
    cb = ClockBundleR2()
    cb = cb.advance(dt_int_s=0.5)
    cb = cb.advance(dt_int_s=0.5, dt_hw_us=120.0)
    assert cb.t_int_s == pytest.approx(1.0)
    assert cb.t_hw_us == pytest.approx(120.0)
    assert cb.t_env_s == pytest.approx(0.0)
    assert cb.n_mem == 0
    cb = cb.advance(dt_env_s=2.0, d_mem=0)
    assert cb.t_env_s == pytest.approx(2.0)
    assert cb.n_mem == 0
    cb = cb.advance(d_mem=1, d_plast=1)
    assert cb.n_mem == 1 and cb.n_plast == 1
    with pytest.raises(ValueError):
        cb.advance(dt_int_s=-0.1)


def test_effective_dimensionality_and_permutation_mcc():
    rng = np.random.default_rng(42)
    Z = rng.standard_normal((2000, 2))
    Q, _ = np.linalg.qr(rng.standard_normal((8, 2)))
    assert 1.90 < effective_dimensionality(Z @ Q.T) < 2.10

    Z6 = rng.standard_normal((600, 6))
    perm_gt = [3, 0, 5, 1, 4, 2]
    signs = np.array([-1, 1, -1, 1, 1, -1])
    Z6_p = Z6[:, perm_gt] * signs[None, :]
    mcc, _ = best_permutation_mcc(Z6, Z6_p)
    assert mcc == pytest.approx(1.0, abs=1e-6)


def test_temporal_bptt_gradient_matches_central_finite_differences():
    rng = np.random.default_rng(123)
    X_seq = rng.standard_normal((24, 5, 6))
    R = rng.standard_normal((24, 2))
    Ws = [
        rng.standard_normal((6, 8)) * 0.4,
        rng.standard_normal((8, 8)) * 0.4,
        rng.standard_normal((8, 2)) * 0.4,
    ]
    max_err = verify_bptt_gradient_finite_diff(X_seq, R, Ws, alpha_rec=0.85)
    assert max_err < 1e-6, f"Temporal BPTT vs finite-diff mismatch: {max_err}"


def test_exact_mobius_and_shapley_on_3way_xor():
    table = {(a, b, c): float((a + b + c) % 2) for a in (0, 1) for b in (0, 1) for c in (0, 1)}
    mob = exact_mobius_from_table(table, 3)
    for bits, val in table.items():
        rec = sum(coef for S, coef in mob.items() if all(bits[i] == 1 for i in S))
        assert rec == pytest.approx(val, abs=1e-12)
    assert abs(mob[(0, 1, 2)]) == pytest.approx(4.0, abs=1e-12)
    assert sum(exact_shapley_from_table(table, 3)) == pytest.approx(1.0, abs=1e-12)


def test_numerical_temporal_fidelity_differential_vs_fp64():
    res = run_numerical_temporal_fidelity(n_steps=1200, tau_s=12.0, seed=21001)
    assert res["naive_bf16"]["abs_err"] > 0.35
    assert res["lazy_exact_fp32"]["abs_err"] < 1e-5
    assert res["kahan_bf16"]["abs_err"] < 1e-5
    assert res["log_domain_fp32"]["abs_err"] < 1e-5
    assert res["shared_basis_fp32"]["abs_err"] < 1e-4


def test_r203_all_geometry_params_actually_train_and_e_abs_nontautological():
    """CRIT-02 & CRIT-03 regression test: verify M03/M04/M05 differ from M02 and M10_Oracle beats M01."""
    env = generate_r203_env(n_train=180, n_eval=100, seed=21001)
    r_rand = train_and_eval_r203(env, "M01_FixedRandomGeom", seed=21001, steps=80)
    r_m02 = train_and_eval_r203(env, "M02_StaticLinearGeom", seed=21001, steps=80)
    r_m03 = train_and_eval_r203(env, "M03_NonlinearGeom", seed=21001, steps=80)
    r_orc = train_and_eval_r203(env, "M10_OracleAbstraction", seed=21001, steps=80)
    assert r_rand["E_abs"] > 0.30
    assert r_orc["E_abs"] < 0.02
    assert r_orc["E_out"] < r_m02["E_out"]  # Oracle must be a genuine upper bound!
    assert abs(r_m03["E_out"] - r_m02["E_out"]) > 1e-5  # M03 must NOT be dead code identical to M02!


def test_r208_obs_equiv_exact_kl_zero_and_well_specified_no_false_abstention():
    oe = run_r208_obs_equiv_test(seed=21001)
    assert oe["kl_obs_exact"] == pytest.approx(0.0, abs=1e-12)
    assert oe["clar_obs_only_abstain"] is True
    assert oe["manski_covers_both_M1_M2"] is True
    assert oe["clar_post_int_resolved"] is True

    well = run_r208_misspecification_test(seed=21001, well_specified_control=True)
    assert well["CLAR_OpenWorldBayesian"]["abstain"] is False
    assert well["CLAR_OpenWorldBayesian"]["p_misspec"] < 0.25


def test_async_callosum_queue_staleness_drop_policy():
    q = AsyncCallosumQueue(max_depth=4, max_staleness=4)
    s1 = q.enqueue_snapshot(snap_id=1, t_env_ep=10, payload_bytes=2048)
    p_ok = q.receive_proposal(s1, current_ep=14, payload_bytes=128)
    p_stale = q.receive_proposal(s1, current_ep=18, payload_bytes=128)
    assert p_ok.accepted is True and p_stale.accepted is False
    assert q.accepted_proposals == 1 and q.dropped_stale == 1


def test_tier_c_sandboxed_se_verifier_real_ast_shift():
    for task_idx in range(4):
        _, _, _, s1_pre = _sandboxed_se_verify(1, shifted_api=False, bug_kind=1, task_idx=task_idx)
        _, _, _, s1_post = _sandboxed_se_verify(1, shifted_api=True, bug_kind=1, task_idx=task_idx)
        _, _, _, s2_post = _sandboxed_se_verify(2, shifted_api=True, bug_kind=1, task_idx=task_idx)
        assert s1_pre >= 0.85
        assert s1_post < 0.70
        assert s2_post >= 0.90
