"""Stage B Verification Tests: Analytical SCM ground truth, observational equivalence,
clock/decay BF16 quantization hazard, and strict online/oracle separation."""

from __future__ import annotations
import sys
from pathlib import Path
import math
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.clocks import ClockBundle, exact_decay, simulate_decay_precision
from reference.exact_credit import (
    exact_interaction_2x2,
    exact_manski_bounds_binary,
    exact_obs_equiv_pair_spec,
    exact_posterior_obs_equiv_pair,
    exact_discrete_eig_binary,
)
from environments.scms import (
    generate_cc01,
    generate_cc02,
    generate_cc03_confounded,
    generate_cc03_obs_equiv,
    generate_cc04,
    generate_cc05,
    generate_cc06,
    generate_cc07,
    generate_cc08,
    generate_nonconvex_pareto_env,
)


def test_clocks_five_distinct_and_monotonic():
    c0 = ClockBundle()
    c1 = c0.advance(dt_hw_us=120.5, dt_sim_s=0.01, dt_env_s=2.5, mem_writes=0, learn_updates=0)
    assert c1.t_env_s == pytest.approx(2.5)
    assert c1.t_sim_s == pytest.approx(0.01)
    assert c1.n_mem == 0  # active tick without memory write!
    assert c1.n_learn == 0
    with pytest.raises(ValueError):
        c1.advance(dt_env_s=-0.1)


def test_bf16_slow_decay_stall_and_lazy_guard():
    # dt / tau = 0.01 / 10.0 = 1e-3 < 2^-9 (~1.95e-3) -> BF16 rounds exp(-dt/tau) to 1.0!
    res_bf16 = simulate_decay_precision(n_steps=1000, dt_step_s=0.01, tau_s=10.0, precision="bf16", lazy_guard=False)
    res_lazy = simulate_decay_precision(n_steps=1000, dt_step_s=0.01, tau_s=10.0, precision="bf16", lazy_guard=True)
    res_q12 = simulate_decay_precision(n_steps=1000, dt_step_s=0.01, tau_s=10.0, precision="q12_rne", lazy_guard=False)

    assert res_bf16["stalled_steps"] == 1000
    assert res_bf16["simulated_final"] == pytest.approx(1.0)
    assert res_bf16["abs_error"] > 0.60  # exact is exp(-1) ~ 0.3679!
    assert res_lazy["abs_error"] < 0.02  # lazy guard restores accurate decay!
    assert res_q12["abs_error"] < 0.05   # Q12 RNE has finer ULP (2^-13) so does not stall here


def test_obs_equiv_pair_exact_identical_joint_and_opposite_causal():
    spec = exact_obs_equiv_pair_spec()
    m1, m2 = spec["M1"], spec["M2"]
    for key in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        assert abs(m1["obs_joint"][key] - m2["obs_joint"][key]) < 1e-15
    assert m1["true_credit"] == pytest.approx(+0.70, abs=1e-12)
    assert m2["true_credit"] == pytest.approx(-0.15, abs=1e-12)

    # Sharp Manski bounds match exact endpoints [-0.15, +0.85]
    j = m1["obs_joint"]
    lo, hi = exact_manski_bounds_binary(j[(1, 1)], j[(1, 0)], j[(0, 1)], j[(0, 0)])
    assert lo == pytest.approx(-0.15, abs=1e-12)
    assert hi == pytest.approx(+0.85, abs=1e-12)

    # Purely observational dataset of 5000 points MUST leave posterior 50/50 and abstain!
    env = generate_cc03_obs_equiv(true_model="M2", n_obs=5000, n_int=0, seed=1001)
    post_obs = exact_posterior_obs_equiv_pair(
        env["learner_data"]["obs_a"],
        env["learner_data"]["obs_r"],
        np.array([]),
        np.array([]),
    )
    assert post_obs["post_m1"] == pytest.approx(0.5, abs=1e-12)
    assert post_obs["abstain"] == 1.0
    assert post_obs["epistemic_std"] > 0.40

    # Adding 40 interventions collapses posterior onto true model M2
    env_int = generate_cc03_obs_equiv(true_model="M2", n_obs=500, n_int=40, seed=1001)
    post_int = exact_posterior_obs_equiv_pair(
        env_int["learner_data"]["obs_a"],
        env_int["learner_data"]["obs_r"],
        env_int["learner_data"]["int_a"],
        env_int["learner_data"]["int_r"],
    )
    assert post_int["post_m2"] > 0.99
    assert post_int["abstain"] == 0.0
    assert abs(post_int["credit_mean"] - (-0.15)) < 0.02


def test_cc03_simpson_sign_reversal():
    env = generate_cc03_confounded(n_obs=4000, n_int=1000, seed=1001)
    ld = env["learner_data"]
    obs_mask = ld["intervention_flag"] == 0
    int_mask = ld["intervention_flag"] == 1
    a_obs, r_obs = ld["actions"][obs_mask, 0], ld["rewards"][obs_mask, 0]
    a_int, r_int = ld["actions"][int_mask, 0], ld["rewards"][int_mask, 0]

    naive_diff = r_obs[a_obs == 1].mean() - r_obs[a_obs == 0].mean()
    int_diff = r_int[a_int == 1].mean() - r_int[a_int == 0].mean()
    assert naive_diff > +0.9  # analytical +1.10 (wrong sign!)
    assert int_diff < -0.8    # analytical -1.00 (true causal sign!)


def test_cc04_interaction_classifications():
    d_and = exact_interaction_2x2(0, 0, 0, 1)
    d_or = exact_interaction_2x2(0, 1, 1, 1)
    d_xor = exact_interaction_2x2(0, 1, 1, 0)
    d_inh = exact_interaction_2x2(0, 1, 0, 0)
    assert d_and.interaction_iab == pytest.approx(+1.0) and d_and.classification == "synergistic"
    assert d_or.interaction_iab == pytest.approx(-1.0) and d_or.classification == "redundant"
    assert d_xor.interaction_iab == pytest.approx(-2.0) and d_xor.classification == "pure_synergy_xor"
    assert d_xor.marginal_ate_a == pytest.approx(0.0) and d_xor.marginal_ate_b == pytest.approx(0.0)
    assert d_inh.interaction_iab == pytest.approx(-1.0) and d_inh.classification == "inhibitory"


def test_nonconvex_pareto_unreachable_by_linear_scalarization():
    env = generate_nonconvex_pareto_env()
    R = env["action_means"][:, :2]  # (R_accuracy, R_completion)
    # Sweep 1000 positive linear weights w1 in [0,1], w2 = 1-w1: A2 (index 2) is NEVER optimal!
    for w1 in np.linspace(0.0, 1.0, 1001):
        scores = w1 * R[:3, 0] + (1.0 - w1) * R[:3, 1]
        assert int(np.argmax(scores)) != 2
    # Yet A2 is strictly feasible under constraints and Pareto-dominates A3
    assert np.all(env["action_means"][2] >= env["action_means"][3])
    assert np.any(env["action_means"][2] > env["action_means"][3])


def test_all_environments_strict_boundary():
    for fn in [generate_cc01, generate_cc02, generate_cc03_confounded, generate_cc04,
               generate_cc05, generate_cc06, generate_cc07, generate_cc08]:
        out = fn(seed=1001)
        assert "learner_data" in out and "oracle_truth" in out
        # Verify hidden_u or oracle DAG never leaks into learner_data keys
        for k in out["learner_data"].keys():
            assert "hidden" not in k and "oracle" not in k and "true_" not in k


def test_eig_prefers_informative_over_noisy_tv():
    # Consequential hypothesis separates M1 vs M2 under do(A=1): P(R=1|do(1)) = 0.85 vs 0.425
    eig_conseq = exact_discrete_eig_binary(np.array([0.5, 0.5]), np.array([0.85, 0.425]))
    # Noisy TV distractor has identical P(R=1) = 0.5 under both hypotheses -> 0 EIG for R!
    eig_distractor = exact_discrete_eig_binary(np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    assert eig_conseq > 0.08
    assert eig_distractor == pytest.approx(0.0, abs=1e-12)
