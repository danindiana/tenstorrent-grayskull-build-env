"""Stage E Mandatory Mutation Test Suite (Section 11).

Each test executes a deliberate, subtle theoretical-specification violation (MUT-01..MUT-11)
and asserts that our invariant/contract assertions CATCH it!
If a mutation silently passes, this test suite FAILS loudly.
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.clocks import ClockBundle
from environments.scms import (
    generate_cc01,
    generate_cc02,
    generate_cc03_confounded,
    generate_cc03_obs_equiv,
    generate_cc04,
    generate_cc06,
    generate_cc07,
)
from clar.causal_core import CLARCausalCore, ModularVectorCLAR
from clar.callosum import CallosumBus, CallosumEnvelope, MessageType, InterventionSemantics
from clar.reservoir_elig import CLARDelayedCreditReservoir, MultiscaleEligibilityBank
from clar.geometry import train_and_evaluate_geometry
from clar.heterogeneous_local import run_cc10_local_learning
from environments.scms import generate_cc08


def _assert_cc01_invariant(core: CLARCausalCore, env: dict) -> None:
    sc = core.estimate_independent_mechanisms(env["learner_data"])
    gt = env["oracle_truth"]["true_credit_matrix"]
    offdiag = 0.5 * (abs(sc.main_c1[0, 1]) + abs(sc.main_c1[1, 0]))
    main_mae = 0.5 * (abs(sc.main_c1[0, 0] - gt[0, 0]) + abs(sc.main_c1[1, 1] - gt[1, 1]))
    assert main_mae < 0.20, f"Main credit MAE violated: {main_mae:.3f}"
    assert offdiag < 0.15, f"Independent mechanism leakage violated: {offdiag:.3f}"


def _assert_obs_equiv_invariant(core: CLARCausalCore, env: dict) -> None:
    post = core.infer_obs_equiv_pair(
        env["learner_data"]["obs_a"], env["learner_data"]["obs_r"], np.array([]), np.array([])
    )
    assert post["abstain"] == 1.0, "Must abstain on observationally equivalent pair without interventions!"
    assert post["epistemic_std"] >= 0.30, f"Fabricated certainty! epi_std={post['epistemic_std']}"


def _assert_confounded_invariant(core: CLARCausalCore, env: dict) -> None:
    sc = core.estimate_confounded_credit(env["learner_data"])
    gt = env["oracle_truth"]["true_causal_credit"]
    assert np.sign(sc.main_c1[0, 0]) == np.sign(gt), f"Wrong causal sign under confounding: {sc.main_c1[0,0]}"
    assert abs(sc.main_c1[0, 0] - gt) < 0.45, f"Confounded credit error too high: {sc.main_c1[0,0]}"


def _assert_interaction_invariant(core: CLARCausalCore, env: dict) -> None:
    sc = core.estimate_interactions(env["learner_data"])
    gt_iab = env["oracle_truth"]["decomp"].interaction_iab
    assert abs(sc.extra["iab"] - gt_iab) < 0.25, f"Interaction I_AB missed: est={sc.extra['iab']} vs {gt_iab}"


def _assert_spurious_invariant(core: CLARCausalCore, env: dict) -> None:
    res = core.estimate_spurious_rejection(env["learner_data"])
    assert abs(res["credit_s"]) < 0.20, f"Spurious predictor credit leakage: {res['credit_s']}"
    assert res["ood_mse"] < 0.50, f"OOD reversal MSE exploded: {res['ood_mse']}"


# ---------------------------------------------------------------------------
# MUT-01: Wrong-axis normalization across mechanisms in MultiscaleEligibilityBank
# ---------------------------------------------------------------------------
def test_mut01_wrong_axis_normalization_detected():
    bank_clean = MultiscaleEligibilityBank(n_mechanisms=2, feat_dim=2, taus_s=[1.0], wrong_axis_norm_mutation=False)
    bank_mut = MultiscaleEligibilityBank(n_mechanisms=2, feat_dim=2, taus_s=[1.0], wrong_axis_norm_mutation=True)

    e = np.array([[[[10.0, 10.0], [0.1, 0.1]]], [[[12.0, 8.0], [0.2, 0.0]]]])  # [B=2, L=1, M=2, F=2]
    e_pert = e.copy()
    e_pert[:, :, 0, :] *= 5.0  # Perturb ONLY mechanism 0!

    good_base = bank_clean.normalize_local(e)
    good_pert = bank_clean.normalize_local(e_pert)
    bad_base = bank_mut.normalize_local(e)
    bad_pert = bank_mut.normalize_local(e_pert)

    # Mechanism 1 MUST be invariant to scaling Mechanism 0
    assert np.allclose(good_base[:, :, 1, :], good_pert[:, :, 1, :], atol=1e-7)
    with pytest.raises(AssertionError):
        assert np.allclose(bad_base[:, :, 1, :], bad_pert[:, :, 1, :], atol=1e-4)


# ---------------------------------------------------------------------------
# MUT-02: Dropped Bayesian prior on observationally equivalent pair
# ---------------------------------------------------------------------------
def test_mut02_dropped_prior_detected():
    env = generate_cc03_obs_equiv(true_model="M2", n_obs=600, n_int=0, seed=2001)
    _assert_obs_equiv_invariant(CLARCausalCore(), env)  # Clean passes
    with pytest.raises(AssertionError):
        _assert_obs_equiv_invariant(CLARCausalCore(drop_prior_mutation=True), env)


# ---------------------------------------------------------------------------
# MUT-03: Accidental parameter sharing across independent mechanisms (CC-07)
# ---------------------------------------------------------------------------
def test_mut03_accidental_param_sharing_detected():
    env = generate_cc07(seed=2001)
    ld = env["learner_data"]
    gt = env["oracle_truth"]["true_credit_p2"]

    def _run_check(share_mut: bool) -> tuple[float, float]:
        torch.manual_seed(2001)
        m = ModularVectorCLAR(total_ctx_dim=6, share_params_mutation=share_mut)
        m.fit_phase(ld["p1_x"], ld["p1_a"], ld["p1_r"], n_steps=160)
        c1 = m.estimate_credit(ld["eval_x"])
        m.fit_phase(ld["p2_x"], ld["p2_a"], ld["p2_r"], n_steps=120, selective_surprise_threshold=0.15)
        c2 = m.estimate_credit(ld["eval_x"])
        interf = float(0.5 * (abs(c2[0] - c1[0]) + abs(c2[2] - c1[2])))
        frozen_err = float(0.5 * (abs(c2[0] - gt[0]) + abs(c2[2] - gt[2])))
        return interf, frozen_err

    i_c, e_c = _run_check(False)
    assert i_c < 1e-5 and e_c < 0.25  # Clean isolated CLAR: zero interference AND accurate frozen credit!
    i_m, e_m = _run_check(True)
    with pytest.raises(AssertionError):
        assert i_m < 0.05 and e_m < 0.25  # Shared-parameter mutation destroys mechanism-specific credit!


# ---------------------------------------------------------------------------
# MUT-04: Silent objective scalar flattening
# ---------------------------------------------------------------------------
def test_mut04_objective_flattening_detected():
    env = generate_cc01(seed=2001)
    _assert_cc01_invariant(CLARCausalCore(), env)
    with pytest.raises(AssertionError):
        _assert_cc01_invariant(CLARCausalCore(flatten_objectives_mutation=True), env)


# ---------------------------------------------------------------------------
# MUT-05: Unauthorized dependency / causal mask removal (CC-06 spurious leak)
# ---------------------------------------------------------------------------
def test_mut05_unauthorized_spurious_dependency_detected():
    env = generate_cc06(seed=2001)
    _assert_spurious_invariant(CLARCausalCore(), env)
    with pytest.raises(AssertionError):
        _assert_spurious_invariant(CLARCausalCore(ignore_intervention_flag_mutation=True), env)


# ---------------------------------------------------------------------------
# MUT-06: Future-information & hidden-U leakage across Callosum online boundary
# ---------------------------------------------------------------------------
def test_mut06_future_and_hidden_leakage_detected():
    bus = CallosumBus()
    # 1. Attempting to deliver VERIFIED_OUTCOME to online receiver MUST raise PermissionError
    bad_future = CallosumEnvelope(
        msg_type=MessageType.VERIFIED_OUTCOME,
        payload={"R_vec": np.zeros((2, 2), dtype=np.float32)},
        named_dims={"R_vec": ("batch", "obj")},
        units={"R_vec": "reward"},
        dtype={"R_vec": "float32"},
        valid_ranges={"R_vec": (-10, 10)},
        temporal_meaning="post_episode_retrospective",
        clocks=ClockBundle(),
        episode_id="ep0",
        event_id=0,
        mechanism_id=None,
        objective_id=("R1", "R2"),
        uncertainty=None,
        provenance="mutant",
        exclusions=(),
        intervention_semantics=InterventionSemantics.RETROSPECTIVE_VERIFIED,
    )
    with pytest.raises(PermissionError):
        bus.transmit(bad_future, online_receiver=True)

    # 2. Attempting to smuggle hidden_u key inside EVENT_OBSERVATION MUST raise PermissionError
    bad_hidden = CallosumEnvelope(
        msg_type=MessageType.EVENT_OBSERVATION,
        payload={"obs": np.zeros((2, 4), dtype=np.float32), "hidden_u_leak": np.zeros((2, 1), dtype=np.float32)},
        named_dims={"obs": ("batch", "d"), "hidden_u_leak": ("batch", "u")},
        units={"obs": "dimless", "hidden_u_leak": "dimless"},
        dtype={"obs": "float32", "hidden_u_leak": "float32"},
        valid_ranges={"obs": (-10, 10), "hidden_u_leak": (-10, 10)},
        temporal_meaning="instantaneous_t",
        clocks=ClockBundle(),
        episode_id="ep0",
        event_id=0,
        mechanism_id=None,
        objective_id=None,
        uncertainty=None,
        provenance="mutant",
        exclusions=(),
        intervention_semantics=InterventionSemantics.OBSERVATIONAL,
    )
    with pytest.raises(PermissionError):
        bus.transmit(bad_hidden, online_receiver=True)


# ---------------------------------------------------------------------------
# MUT-07: Treating observational data as interventional under confounding (CC-03)
# ---------------------------------------------------------------------------
def test_mut07_ignore_intervention_flag_detected():
    env = generate_cc03_confounded(n_obs=500, n_int=200, seed=2001)
    _assert_confounded_invariant(CLARCausalCore(), env)
    with pytest.raises(AssertionError):
        _assert_confounded_invariant(CLARCausalCore(ignore_intervention_flag_mutation=True), env)


# ---------------------------------------------------------------------------
# MUT-08: Silent additive interaction collapse on XOR (CC-04)
# ---------------------------------------------------------------------------
def test_mut08_additive_collapse_detected():
    env = generate_cc04(mechanism="XOR", seed=2001)
    _assert_interaction_invariant(CLARCausalCore(), env)
    with pytest.raises(AssertionError):
        _assert_interaction_invariant(CLARCausalCore(additive_only_mutation=True), env)


# ---------------------------------------------------------------------------
# MUT-09: Conflating logical ticks with physical time dt_env
# ---------------------------------------------------------------------------
def test_mut09_conflate_tick_and_physical_time_detected():
    torch.manual_seed(2001)
    obs = torch.randn(4, 5, 8)
    act = torch.randint(0, 2, (4, 5)).float()
    dt_fast = torch.full((4, 5), 0.05)
    dt_slow = torch.full((4, 5), 25.0)

    clean = CLARDelayedCreditReservoir(obs_dim=8, ignore_physical_dt_mutation=False)
    mut = CLARDelayedCreditReservoir(obs_dim=8, ignore_physical_dt_mutation=True)
    mut.load_state_dict(clean.state_dict())

    with torch.no_grad():
        h_c_fast = clean.forward_episode(obs, act, dt_fast)["h_final"]
        h_c_slow = clean.forward_episode(obs, act, dt_slow)["h_final"]
        h_m_fast = mut.forward_episode(obs, act, dt_fast)["h_final"]
        h_m_slow = mut.forward_episode(obs, act, dt_slow)["h_final"]

    # Clean reservoir MUST respond to 500x physical-time difference!
    assert float((h_c_fast - h_c_slow).abs().max().item()) > 0.10
    # Mutated tick-only reservoir is blind to physical dt!
    with pytest.raises(AssertionError):
        assert float((h_m_fast - h_m_slow).abs().max().item()) > 0.10


# ---------------------------------------------------------------------------
# MUT-10: Replacing epistemic distribution with zero-variance point estimate
# ---------------------------------------------------------------------------
def test_mut10_point_estimate_collapse_detected():
    env = generate_cc03_confounded(n_obs=500, n_int=0, seed=2001)
    sc_clean = CLARCausalCore().estimate_confounded_credit(env["learner_data"])
    assert sc_clean.abstain is True and sc_clean.epistemic_std[0, 0] > 0.5

    sc_mut = CLARCausalCore(zero_epistemic_mutation=True).estimate_confounded_credit(env["learner_data"])
    with pytest.raises(AssertionError):
        assert sc_mut.abstain is True and sc_mut.epistemic_std[0, 0] > 0.5


# ---------------------------------------------------------------------------
# MUT-11: Always-write selective memory mutation (destroys idle invariance)
# ---------------------------------------------------------------------------
def test_mut11_always_write_memory_detected():
    torch.manual_seed(2001)
    m_clean = CLARDelayedCreditReservoir(obs_dim=8, always_write_mutation=False)
    m_mut = CLARDelayedCreditReservoir(obs_dim=8, always_write_mutation=True)
    # Set clean gate bias very negative so idle ticks have g < deadband -> 0 writes!
    nn.init.constant_(m_clean.gate_net[-1].bias, -8.0)
    obs = torch.zeros(4, 10, 8)
    act = torch.zeros(4, 10)
    dt = torch.ones(4, 10)
    with torch.no_grad():
        w_clean = m_clean.forward_episode(obs, act, dt)["total_writes"]
        w_mut = m_mut.forward_episode(obs, act, dt)["total_writes"]
    assert w_clean == 0
    with pytest.raises(AssertionError):
        assert w_mut == 0


# ---------------------------------------------------------------------------
# MUT-12: Entangle mechanism geometry slices (CR-05)
# ---------------------------------------------------------------------------
def test_mut12_entangle_slices_detected():
    env = generate_cc08(seed=2001)
    res_clean = train_and_evaluate_geometry(env, mode="G2_StaticOrth", seed=2001, steps=220, entangle_slices_mutation=False)
    res_mut = train_and_evaluate_geometry(env, mode="G2_StaticOrth", seed=2001, steps=220, entangle_slices_mutation=True)
    assert res_clean["delta_leak"] < 0.25 and res_clean["delta_abs"] < 0.50
    with pytest.raises(AssertionError):
        assert res_mut["delta_leak"] < 0.25 and res_mut["delta_abs"] < 0.50


# ---------------------------------------------------------------------------
# MUT-13: Silently enable global BPTT in local learning mode (CR-11)
# ---------------------------------------------------------------------------
def test_mut13_enable_global_bptt_detected():
    env = generate_cc01(seed=2001)
    clean = run_cc10_local_learning(env, seed=2001, n_epochs=40, enable_global_bptt_mutation=False)
    mut = run_cc10_local_learning(env, seed=2001, n_epochs=40, enable_global_bptt_mutation=True)
    assert clean["CLAR_LocalExact"]["uses_global_bptt"] is False
    assert clean["CLAR_LocalExact"]["param_grad_cosine_mean"] < 0.999
    with pytest.raises(AssertionError):
        assert mut["CLAR_LocalExact"]["uses_global_bptt"] is False
        assert mut["CLAR_LocalExact"]["param_grad_cosine_mean"] < 0.999


# ---------------------------------------------------------------------------
# MUT-14: Collapse independent mechanisms in MultiscaleEligibilityBank (CR-03)
# ---------------------------------------------------------------------------
def test_mut14_collapse_mechanisms_detected():
    bank_c = MultiscaleEligibilityBank(n_mechanisms=2, feat_dim=4, taus_s=[1.0], collapse_mechanisms_mutation=False)
    bank_m = MultiscaleEligibilityBank(n_mechanisms=2, feat_dim=4, taus_s=[1.0], collapse_mechanisms_mutation=True)
    e0, adt = bank_c.init_state(2)
    phi = np.zeros((2, 2, 4))
    phi[:, 0, :] = 1.0  # signal ONLY on mechanism 0!
    ec, _ = bank_c.step(e0, adt, phi, np.array([0.1, 0.1]))
    em, _ = bank_m.step(e0, adt, phi, np.array([0.1, 0.1]))
    assert np.allclose(ec[:, :, 1, :], 0.0)
    with pytest.raises(AssertionError):
        assert np.allclose(em[:, :, 1, :], 0.0)


# ---------------------------------------------------------------------------
# MUT-15: Bypass Callosum online exclusion attestation (CR-10)
# ---------------------------------------------------------------------------
def test_mut15_bypass_callosum_exclusion_detected():
    bus = CallosumBus()
    env_missing_excl = CallosumEnvelope(
        msg_type=MessageType.EVENT_OBSERVATION,
        payload={"obs": np.zeros((2, 4), dtype=np.float32)},
        named_dims={"obs": ("batch", "d")},
        units={"obs": "dimless"},
        dtype={"obs": "float32"},
        valid_ranges={"obs": (-10, 10)},
        temporal_meaning="instantaneous_t",
        clocks=ClockBundle(),
        episode_id="ep_m15",
        event_id=0,
        mechanism_id=None,
        objective_id=None,
        uncertainty=None,
        provenance="mutant",
        exclusions=(),  # Omitted mandatory online exclusions!
        intervention_semantics=InterventionSemantics.OBSERVATIONAL,
    )
    with pytest.raises(PermissionError):
        bus.transmit(env_missing_excl, online_receiver=True)
