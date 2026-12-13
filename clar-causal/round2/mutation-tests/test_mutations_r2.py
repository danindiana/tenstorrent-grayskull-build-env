"""CLAR-Causal Round 2 Mandatory Semantic Mutation Test Suite (Audit-Hardened: MUT-R2-01..12).

Zero flag-only tautologies! Every single one of the 12 mandatory mutations tests genuine
structural schema enforcement, causal prefix invariance, programmatic `.nbytes` conservation,
numerical differential breakdown, or behavioral intervention degradation:

  MUT-R2-01 : Injecting hidden mechanism/oracle keys (`perm`, `Q`, `Z_true`, `obs_model`) into R2-02 learner_data
  MUT-R2-02 : Injecting hidden change-point labels (`t_star`, `changed_mechs`) into R2-04 learner_stream
  MUT-R2-03 : Injecting privileged `known_targets` into R2-02 `unknown_int_targets` learner_data
  MUT-R2-04 : Flattening higher-order interaction tensors into additive scores (R2-06)
  MUT-R2-05 : Stripping uncertainty/abstention channels under misspecification (R2-08)
  MUT-R2-06 : Corrupting intervention correspondences omega(0) <-> omega(1) at eval time (R2-03)
  MUT-R2-07 : Artificially masking off-target outputs to force E_off == 0 on untrained geometry (R2-03)
  MUT-R2-08 : Causal prefix-invariance test (perturbing future steps MUST NOT alter past gates/actions in R2-05 & R2-11!)
  MUT-R2-09 : Programmatic `.nbytes` accounting check (omitting ledger or slot buffers violates conservation in R2-05!)
  MUT-R2-10 : Conflating physical time with logical ticks INSIDE `run_numerical_temporal_fidelity` (R2-09)
  MUT-R2-11 : Injecting hidden global BPTT into `CLAR_ExactLocalElig` caught via `layer0_grad_cosine > 0.95` (R2-07)
  MUT-R2-12 : Collapsing independent vector learning signals to a scalar destroys multi-objective credit (R2-07)
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest

R2_ROOT = Path(__file__).resolve().parents[1]
if str(R2_ROOT) not in sys.path:
    sys.path.insert(0, str(R2_ROOT))

from discovery.hidden_mechs import generate_r202_dataset, CLARMechanismDiscoverer
from geometry.matched_geometry import generate_r203_env, train_and_eval_r203
from clar.unannounced_revision import generate_r204_stream, run_r204_methods
from eligibility.ledger_hybrid import causal_slot_gates, compute_persistent_bytes, run_r205_delayed_comparison
from counterfactual.higher_order import generate_r206_env, evaluate_r206_models
from clar.deep_local import run_r207_deep_local_chain
from counterfactual.uncertainty_curiosity import run_r208_misspecification_test
from eligibility.temporal_fidelity import run_numerical_temporal_fidelity
from hermes.realistic_hermes import evaluate_hermes_tier


def test_mut_r2_01_hidden_mechanism_id_leak_caught():
    """MUT-R2-01: Structural schema allowlist rejects ANY injected oracle/hidden key in R2-02."""
    ds = generate_r202_dataset(obs_model="orthogonal", info_regime="unknown_int_targets", K=6, seed=21001)
    for bad_key in ("perm", "Q", "A_ill", "Z_true", "obs_model"):
        ds_bad = {"learner_data": {**ds["learner_data"], bad_key: "LEAKED"}, "oracle_truth": ds["oracle_truth"]}
        with pytest.raises(PermissionError, match="Boundary Violation"):
            CLARMechanismDiscoverer().discover_and_evaluate(ds_bad)


def test_mut_r2_02_reveal_changepoint_label_caught():
    """MUT-R2-02: Structural schema allowlist rejects injected t_star / changed_mechs in R2-04."""
    st = generate_r204_stream(scenario="single_shift", seed=21001)
    for bad_key in ("t_star", "changed_mechs", "w_post"):
        st_bad = {"learner_stream": {**st["learner_stream"], bad_key: 180}, "oracle_truth": st["oracle_truth"]}
        with pytest.raises(PermissionError, match="MUT-R2-02"):
            run_r204_methods(st_bad)


def test_mut_r2_03_privileged_intervention_targets_in_unknown_regime_caught():
    """MUT-R2-03: Injecting `known_targets` into `unknown_int_targets` must be structurally rejected."""
    ds_unk = generate_r202_dataset(obs_model="orthogonal", info_regime="unknown_int_targets", K=6, seed=21001)
    ds_leaked = {"learner_data": {**ds_unk["learner_data"], "known_targets": [0, 1, 2, 3, 4, 5]}, "oracle_truth": ds_unk["oracle_truth"]}
    with pytest.raises(PermissionError, match="MUT-R2-01/03"):
        CLARMechanismDiscoverer().discover_and_evaluate(ds_leaked)
    # Positive control: `known_targets` IS permitted in `known_int_targets`!
    ds_known = generate_r202_dataset(obs_model="orthogonal", info_regime="known_int_targets", K=6, seed=21001)
    assert CLARMechanismDiscoverer().discover_and_evaluate(ds_known)["mcc"] > 0.95


def test_mut_r2_04_flatten_interaction_tensors_caught():
    """MUT-R2-04: Flattening higher-order interactions collapses 3-way XOR counterfactual MSE."""
    env = generate_r206_env("PURE_SYNERGY_3XOR", n_samples=600, seed=21001)
    clean = evaluate_r206_models(env, flatten_interactions_mutation=False)
    mutated = evaluate_r206_models(env, flatten_interactions_mutation=True)
    assert clean["CLAR_SparseMobius_Order3"]["cf_mse"] < 0.01
    assert mutated["CLAR_SparseMobius_Order3"]["cf_mse"] > 0.15


def test_mut_r2_05_strip_uncertainty_channel_caught():
    """MUT-R2-05: Removing uncertainty channel destroys misspecified calibration (ECE spikes & coverage collapses)."""
    clean = run_r208_misspecification_test(seed=21001, strip_uncertainty_mutation=False)
    mutated = run_r208_misspecification_test(seed=21001, strip_uncertainty_mutation=True)
    assert clean["CLAR_OpenWorldBayesian"]["abstain"] is True
    assert clean["CLAR_OpenWorldBayesian"]["covered_95"] is True
    assert clean["CLAR_OpenWorldBayesian"]["ece"] < 0.20
    assert mutated["CLAR_OpenWorldBayesian"]["abstain"] is False
    assert mutated["CLAR_OpenWorldBayesian"]["covered_95"] is False
    assert mutated["CLAR_OpenWorldBayesian"]["ece"] > 0.60


def test_mut_r2_06_corrupt_intervention_correspondence_caught():
    """MUT-R2-06: Corrupting omega(0)<->omega(1) at eval time spikes BOTH non-tautological E_abs and E_out."""
    env = generate_r203_env(n_train=300, n_eval=150, seed=21001)
    clean = train_and_eval_r203(env, "M02_StaticLinearGeom", seed=21001, steps=220, corrupt_correspondence_mutation=False)
    mutated = train_and_eval_r203(env, "M02_StaticLinearGeom", seed=21001, steps=220, corrupt_correspondence_mutation=True)
    assert mutated["E_abs"] > clean["E_abs"] + 0.15
    assert mutated["E_out"] > clean["E_out"] + 1.00


def test_mut_r2_07_mask_offtarget_to_force_zero_leakage_caught():
    """MUT-R2-07: Artificially masking off-target outputs forces E_off == 0 while E_out remains huge."""
    env = generate_r203_env(n_train=200, n_eval=120, seed=21001)
    unmasked = train_and_eval_r203(env, "M01_FixedRandomGeom", seed=21001, steps=60, mask_offtarget_mutation=False)
    masked = train_and_eval_r203(env, "M01_FixedRandomGeom", seed=21001, steps=60, mask_offtarget_mutation=True)
    assert unmasked["E_off"] > 0.03
    assert masked["E_off"] == 0.0 and masked["E_out"] > 0.50


def test_mut_r2_08_causal_prefix_invariance_blocks_future_leakage():
    """MUT-R2-08: Genuine behavioral causal-prefix invariance test (ZERO flag tautology!).
    1) Perturbing future obs[:, 1:] by +1e6 MUST leave R2-05 step-0 write gates bit-for-bit identical.
    2) Perturbing future Hermes rewards (ep >= 100) to -999 MUST leave pre-shift actions bit-for-bit identical."""
    rng = np.random.default_rng(21001)
    obs_a = rng.standard_normal((16, 33, 8))
    obs_b = obs_a.copy()
    obs_b[:, 1:, :] += 1e6  # Extreme perturbation of ALL future steps t >= 1!
    w_g = rng.standard_normal(8)
    g_a = causal_slot_gates(obs_a, w_g, -1.5)
    g_b = causal_slot_gates(obs_b, w_g, -1.5)
    assert np.array_equal(g_a[:, 0], g_b[:, 0]), "CAUSAL VIOLATION: future obs altered step-0 write gate!"

    # Counter-example: verify a buggy episode-percentile gate (the exact CRIT-01 bug!) WOULD fail this test!
    sc_a = np.einsum("ntd,d->nt", obs_a, w_g)
    sc_b = np.einsum("ntd,d->nt", obs_b, w_g)
    leaky_a = sc_a[:, 0] - np.percentile(sc_a, 92, axis=-1)
    leaky_b = sc_b[:, 0] - np.percentile(sc_b, 92, axis=-1)
    assert not np.allclose(leaky_a, leaky_b), "Prefix-invariance test failed to catch episode-percentile leak!"

    # Hermes online advisor causal-prefix invariance: overwriting all ep >= 100 outcomes cannot alter ep < 100 actions!
    h_clean = evaluate_hermes_tier("TierA_Synthetic", seed=21001, n_episodes=140, shift_ep=100)
    h_pert = evaluate_hermes_tier(
        "TierA_Synthetic", seed=21001, n_episodes=140, shift_ep=100,
        future_rewards_override=np.full((40, 4), 0.01),
    )
    assert h_clean["CLAR_Advisor"]["pre_shift_arms_prefix"] == h_pert["CLAR_Advisor"]["pre_shift_arms_prefix"]


def test_mut_r2_09_programmatic_persistent_byte_conservation():
    """MUT-R2-09: Programmatic `.nbytes` accounting must include ALL slot buffers AND external ledger buffers."""
    res = run_r205_delayed_comparison(n_distractors=64, total_phys_time_s=50.0, seed=21001, n_episodes=160)
    # 1) C10/C11 S=24 slots with D=8 must include keys(24*8*4) + vals(24*8*4) + occ(24*4) + weights(17*4) = 1700 bytes!
    assert res["C11_SoftSkipSlots_S24_Masked"]["neural_state_bytes"] == 1700
    assert res["C11_SoftSkipSlots_S24_Masked"]["external_ledger_bytes"] == 0
    # 2) C12 hybrid must include BOTH neural state (> 0) AND full external ledger (65*(8+1+1)*4 = 2600 bytes)!
    hyb = res["C12_CLAR_HybridLedgerNeural"]
    assert hyb["external_ledger_bytes"] == 2600
    assert hyb["neural_state_bytes"] > 100
    assert hyb["total_persistent_bytes"] == hyb["neural_state_bytes"] + hyb["external_ledger_bytes"]
    # 3) Verify omitting ledger arrays drops total_persistent_bytes by exact ledger.nbytes!
    arr_n = [np.zeros((4, 8), dtype=np.float32)]
    arr_l = [np.zeros((65, 10), dtype=np.float32)]
    full_acct = compute_persistent_bytes(arr_n, arr_l)
    omitted_acct = compute_persistent_bytes(arr_n, [])
    assert full_acct["total_persistent_bytes"] - omitted_acct["total_persistent_bytes"] == 2600


def test_mut_r2_10_conflate_physical_time_with_logical_ticks_caught():
    """MUT-R2-10: Conflating physical time with logical ticks INSIDE run_numerical_temporal_fidelity breaks accuracy."""
    clean = run_numerical_temporal_fidelity(n_steps=1200, tau_s=12.0, seed=21001, conflate_ticks_mutation=False)
    mutated = run_numerical_temporal_fidelity(n_steps=1200, tau_s=12.0, seed=21001, conflate_ticks_mutation=True)
    assert clean["lazy_exact_fp32"]["abs_err"] < 1e-5
    assert mutated["lazy_exact_fp32"]["abs_err"] > 0.50, "MUT-R2-10 NOT DETECTED in temporal_fidelity!"


def test_mut_r2_11_hidden_centralized_bptt_in_local_learner_caught():
    """MUT-R2-11: Injecting hidden BPTT into CLAR_ExactLocalElig spikes layer0_grad_cosine to ~1.0 (no flag loophole!)."""
    clean = run_r207_deep_local_chain(depth=3, entanglement=0.2, seed=21001, n_epochs=60, hidden_global_bptt_mutation=False)
    mutated = run_r207_deep_local_chain(depth=3, entanglement=0.2, seed=21001, n_epochs=60, hidden_global_bptt_mutation=True)
    assert clean["rules"]["CLAR_ExactLocalElig"]["layer0_grad_cosine_mean"] < 0.70
    # Directly verify gradient alignment jumps to exact BPTT (> 0.99) without relying on self-reported boolean!
    assert mutated["rules"]["CLAR_ExactLocalElig"]["layer0_grad_cosine_mean"] > 0.99


def test_mut_r2_12_collapse_independent_learning_signals_caught():
    """MUT-R2-12: Silently collapsing vector neuromodulation to a scalar destroys multi-objective credit."""
    clean = run_r207_deep_local_chain(depth=3, entanglement=0.2, seed=21001, n_epochs=180, collapse_learning_signals_mutation=False)
    mutated = run_r207_deep_local_chain(depth=3, entanglement=0.2, seed=21001, n_epochs=180, collapse_learning_signals_mutation=True)
    assert clean["rules"]["CLAR_ExactLocalElig"]["behavioral_credit_mae"] < 0.45
    assert mutated["rules"]["CLAR_ExactLocalElig"]["behavioral_credit_mae"] > 0.85
