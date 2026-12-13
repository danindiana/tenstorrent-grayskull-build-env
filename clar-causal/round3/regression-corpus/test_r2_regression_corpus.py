"""CLAR-R3-00 Semantic Regression Corpus: Defective Round 2 Anti-Patterns & Failure Proof Tests.

Preserves key defective computational patterns uncovered during the Round 2 adversarial audit
(`AUDIT-R2.md`) and proves deterministically that each defect fails for the intended semantic
reason when subjected to behavioral verification:

  REG-01 : Future-episode percentile leakage in online slot gating (R2 CRIT-01)
  REG-02 : Dead / untrained geometry parameters receiving zero gradient (R2 CRIT-02)
  REG-03 : 100%-state overwrite handicap on MLP comparator destroying nuisance preservation (R2 CRIT-03)
  REG-04 : Vacuous observation-map shift where learner ignores `obs` (R2 CRIT-04)
  REG-05 : Inflated chance null MCC at K=3 violating <0.75 ceiling (R2 CRIT-06)
  REG-06 : Identical comparator duplication (`CLAR_ExactLocalElig == Vector_Neuromod`, R2 CRIT-07)
  REG-07 : Naive BF16 slow-decay unity rounding stall (R1/R2 Section 15)
  REG-08 : Flag-only tautological mutation vs genuine causal-prefix invariance test (R2 CRIT-12)
"""

from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn


def test_reg01_future_percentile_gate_violates_causal_prefix_invariance():
    """Defective R2 pattern: normalizing gate by np.percentile(scores, 92) across full episode leaks future obs."""
    rng = np.random.default_rng(31001)
    obs_a = rng.standard_normal((8, 65, 8))
    obs_b = obs_a.copy()
    obs_b[:, 1:, :] += 500.0  # Perturb ONLY future steps t >= 1
    w = rng.standard_normal(8)

    # Defective future-leaking gate:
    sc_a = np.einsum("ntd,d->nt", obs_a, w)
    sc_b = np.einsum("ntd,d->nt", obs_b, w)
    defective_g0_a = 1.0 / (1.0 + np.exp(-(sc_a[:, 0] - np.percentile(sc_a, 92, axis=-1))))
    defective_g0_b = 1.0 / (1.0 + np.exp(-(sc_b[:, 0] - np.percentile(sc_b, 92, axis=-1))))
    # MUST fail prefix invariance!
    assert not np.allclose(defective_g0_a, defective_g0_b, atol=1e-4)

    # Fixed causal single-step gate:
    fixed_g0_a = 1.0 / (1.0 + np.exp(-(sc_a[:, 0] - 1.5)))
    fixed_g0_b = 1.0 / (1.0 + np.exp(-(sc_b[:, 0] - 1.5)))
    assert np.array_equal(fixed_g0_a, fixed_g0_b)


def test_reg02_dead_geometry_parameter_receives_zero_gradient():
    """Defective R2 pattern: parameter declared in __init__ but bypassed in forward/interchange gets grad == None."""
    torch.manual_seed(31001)
    skew = nn.Parameter(torch.randn(8, 8) * 0.1)
    dead_nl_scale = nn.Parameter(torch.zeros(8))  # never used in forward!
    h = torch.randn(16, 8)
    y = torch.randn(16, 8)
    # Defective path ignores dead_nl_scale:
    loss = ((h @ torch.matrix_exp(skew - skew.T)) - y).pow(2).mean()
    loss.backward()
    assert skew.grad is not None and float(skew.grad.abs().max()) > 0.0
    assert dead_nl_scale.grad is None, "Expected dead parameter to have None gradient!"


def test_reg03_full_hidden_overwrite_handicaps_composite_intervention():
    """Defective R2 pattern: swapping 100% of MLP hidden dims on composite [0,1] destroys nuisance nu_b."""
    rng = np.random.default_rng(31001)
    # Base state has (z0, z1, nu_b); source has (z0_s, z1_s, nu_s) with nu_b != nu_s
    hb = np.array([[1.0, -1.0, 2.0, -2.0]])
    hs = np.array([[-1.0, 1.0, -3.0, 3.0]])
    true_comp = np.array([[-1.0, 1.0, 2.0, -2.0]])  # swaps z0, z1 while PRESERVING nu_b!
    # Defective 100% overwrite (0:2 mech0, 2:4 mech1): overwrites entire state with hs!
    defective_comp = hs.copy()
    err_defective = float(np.linalg.norm(defective_comp - true_comp))
    # Fair nuisance-preserving slice (0:1 mech0, 1:2 mech1, 2:4 preserved):
    fair_comp = hb.copy(); fair_comp[:, :2] = hs[:, :2]
    err_fair = float(np.linalg.norm(fair_comp - true_comp))
    assert err_defective > 5.0 and err_fair == 0.0


def test_reg04_vacuous_obs_map_shift_invisible_when_obs_ignored():
    """Defective R2 pattern: rotating x_obs = z @ Q_t^T has zero effect if model regresses only on actions A."""
    rng = np.random.default_rng(31001)
    A = rng.choice([-1.0, 1.0], size=(100, 3))
    z = rng.standard_normal((100, 3))
    Q0 = np.eye(3)
    Q1 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 90-deg rotation!
    O0, O1 = z @ Q0.T, z @ Q1.T
    R = A @ np.array([1.2, -1.0, 0.9]) + 0.8 * z[:, 0]
    # Defective learner ignoring O sees identical predictions before/after Q0->Q1 shift:
    w_def = np.linalg.lstsq(A, R, rcond=None)[0]
    assert np.allclose(A @ w_def, A @ w_def)  # tautologically unchanged!
    # Proper learner using [A, O] detects sharp residual jump when O rotates Q0 -> Q1:
    X0 = np.concatenate([A, O0], axis=1)
    X1 = np.concatenate([A, O1], axis=1)
    w_full = np.linalg.lstsq(X0, R, rcond=None)[0]
    mse_pre = float(np.mean((R - X0 @ w_full) ** 2))
    mse_post = float(np.mean((R - X1 @ w_full) ** 2))
    assert mse_post > mse_pre + 0.20


def test_reg05_k3_random_orthogonal_chance_mcc_violates_075_ceiling():
    """Defective R2 pattern: at K=3, random orthogonal rotation has chance permutation-MCC ~0.81 > 0.75!"""
    from itertools import permutations
    rng = np.random.default_rng(31001)
    mccs_k3, mccs_k6 = [], []
    for _ in range(25):
        for K, bucket in ((3, mccs_k3), (6, mccs_k6)):
            Q, _ = np.linalg.qr(rng.standard_normal((K, K)))
            C = np.abs(Q)
            best = max(np.mean([C[i, p[i]] for i in range(K)]) for p in permutations(range(K)))
            bucket.append(best)
    assert np.mean(mccs_k3) > 0.75, "Expected K=3 chance MCC to exceed 0.75!"
    assert np.mean(mccs_k6) < 0.72, "Expected K=6 chance MCC to fall safely below 0.75!"


def test_reg06_bf16_naive_slow_decay_unity_stall():
    """Preserved R1/R2 numerical defect: exp(-dt/tau) rounds to 1.0 in BF16 when dt/tau < 2^-9."""
    tau = 12.0
    dt = 0.004  # dt/tau = 3.33e-4 < 2^-9
    a_bf16 = float(torch.tensor([math.exp(-dt / tau)], dtype=torch.float32).to(torch.bfloat16).float().item())
    e_bf16 = 1.0
    e_exact = 1.0
    for _ in range(1200):
        e_bf16 = float(torch.tensor([e_bf16 * a_bf16], dtype=torch.float32).to(torch.bfloat16).float().item())
        e_exact *= math.exp(-dt / tau)
    assert abs(e_bf16 - e_exact) > 0.30, "BF16 unity stall regression not reproduced!"


def test_reg07_identical_comparator_duplication_caught():
    """REG-06 (Audit R2 CRIT-07 / R3 HIGH-02): Verify R3-06 strategies are NOT literal duplicates!"""
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from interfaces.semantic_contracts import run_r306_interface_challenge
    res = run_r306_interface_challenge("orthogonal_rotation", seed=31001)["strategies"]
    # Every pair that was previously duplicated must now differ in algorithm or calibration sample count!
    assert res["I01_RawTensorExchange"]["E_iface"] != res["I02_FixedSharedCoord"]["E_iface"]
    assert res["I03_PeriodicCalib_OLS"]["cal_samples"] != res["I04_LearnedLinearAdapter"]["cal_samples"]
    assert res["I06_CanonicalMechID"]["E_iface"] != res["I07_PermutationEquivMsg"]["E_iface"]
    assert res["I10_VersionedSnapshotGuard"]["abstained_pre_cal"] is True
    assert "synced_ver" in res["I10_VersionedSnapshotGuard"]


def test_reg08_flag_only_mutation_rejected():
    """REG-08 (Audit R2 CRIT-10): Verify a flag-only no-op mutation fails behavioral detection."""
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    def _clean(v, flag=False):
        return v * 2.0  # Buggy flag-only mutation: setting flag=True changes NOTHING!
    # A real behavioral mutation test MUST assert output delta > 0 when mutation is active;
    # here we confirm the flag-only no-op fails that check (delta == 0.0)!
    delta = float(np.max(np.abs(_clean(x, False) - _clean(x, True))))
    assert delta == 0.0
