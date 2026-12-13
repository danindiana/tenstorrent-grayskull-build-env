"""Stage E Differential Tests: Optimized/CLAR implementations vs Transparent Reference."""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference.exact_credit import exact_posterior_obs_equiv_pair, exact_interaction_2x2
from environments.scms import generate_cc03_obs_equiv, generate_cc04, generate_nonconvex_pareto_env
from clar.causal_core import CLARCausalCore, select_action_decision_boundary
from clar.memory import SoftSelectiveSlotMemory, DeltaMatrixMemory
from clar.reservoir_elig import MultiscaleEligibilityBank


def test_differential_clar_vs_reference_obs_equiv():
    env = generate_cc03_obs_equiv(true_model="M1", n_obs=300, n_int=25, seed=2002)
    ld = env["learner_data"]
    ref = exact_posterior_obs_equiv_pair(ld["obs_a"], ld["obs_r"], ld["int_a"], ld["int_r"])
    clar = CLARCausalCore().infer_obs_equiv_pair(ld["obs_a"], ld["obs_r"], ld["int_a"], ld["int_r"])
    for k in ("post_m1", "post_m2", "credit_mean", "epistemic_std", "abstain"):
        assert clar[k] == pytest.approx(ref[k], abs=1e-12)


def test_differential_clar_interaction_vs_exact_2x2():
    # Noise-free synthetic check against exact analytical 2x2 interaction
    for mech, expected_iab in [("AND", 1.0), ("OR", -1.0), ("XOR", -2.0), ("INHIBITION", -1.0)]:
        env = generate_cc04(mechanism=mech, n_samples=1200, seed=2002, noise_std=1e-5)
        sc = CLARCausalCore().estimate_interactions(env["learner_data"])
        assert sc.extra["iab"] == pytest.approx(expected_iab, abs=1e-3)


def test_soft_slot_memory_idle_exact_invariance_and_d48_no_dilution():
    mem = SoftSelectiveSlotMemory(n_slots=48, key_dim=8, val_dim=8, use_occupancy_mask=True, gate_deadband=0.05)
    k, v, occ = mem.init_state(batch_size=2)
    # Write 1 consequential item into 48-slot memory
    k_item = torch.tensor([[1.0, 0, 0, 0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0, 0, 0, 0]])
    v_item = torch.tensor([[2.0, -1.0, 0, 0, 0, 0, 0, 0], [-2.0, 1.0, 0, 0, 0, 0, 0, 0]])
    k, v, occ, nw = mem.write(k, v, occ, k_item, v_item, torch.ones(2, 1))
    assert nw == 2

    # Run 60 active distractor ticks with g = 0.03 (< deadband) -> MUST leave state bit-identical!
    k_before, v_before, occ_before = k.clone(), v.clone(), occ.clone()
    for _ in range(60):
        k, v, occ, nw_d = mem.write(k, v, occ, torch.randn(2, 8), torch.randn(2, 8), torch.full((2, 1), 0.03))
        assert nw_d == 0
    assert torch.equal(k, k_before)
    assert torch.equal(v, v_before)
    assert torch.equal(occ, occ_before)

    # Retrieval from 48 slots with 47 empty slots must recover exact v_item with zero dilution!
    ret, attn = mem.read(k, v, occ, k_item)
    assert torch.allclose(ret, v_item, atol=1e-4)
    assert float(attn[:, 0].min().item()) > 0.9999


def test_delta_memory_idle_invariance():
    dm = DeltaMatrixMemory(key_dim=8, val_dim=8, decay=0.95)
    M = dm.init_state(2)
    M = dm.write(M, np.eye(8)[:2], np.ones((2, 8)), gate=np.array([1.0, 1.0]))
    M_after = dm.write(M, np.random.randn(2, 8), np.random.randn(2, 8), gate=np.array([0.0, 0.0]))
    assert np.array_equal(M, M_after)


def test_eligibility_bank_mechanism_isolation():
    bank = MultiscaleEligibilityBank(n_mechanisms=2, feat_dim=4, taus_s=[1.0, 10.0])
    e, adt = bank.init_state(3)
    phi = np.zeros((3, 2, 4))
    phi[:, 0, :] = 1.0  # signal ONLY on mechanism 0!
    e1, _ = bank.step(e, adt, phi, dt_env_s=np.array([0.5, 2.0, 5.0]))
    assert np.allclose(e1[:, :, 1, :], 0.0)  # mechanism 1 MUST stay strictly 0!
    # Verify physical decay differential across dt=[0.5, 2.0, 5.0] on next zero-input step
    e2, _ = bank.step(e1, adt, np.zeros_like(phi), dt_env_s=np.array([0.5, 2.0, 5.0]))
    assert e2[0, 0, 0, 0] > e2[1, 0, 0, 0] > e2[2, 0, 0, 0]


def test_pareto_decision_boundary_reaches_nonconvex_solution():
    env = generate_nonconvex_pareto_env()
    res = select_action_decision_boundary(
        env["action_means"], env["objective_names"],
        mode="constrained_chebyshev", constraints=env["constraint_thresholds"],
    )
    assert res["action"] == env["nonconvex_balanced_action"]
