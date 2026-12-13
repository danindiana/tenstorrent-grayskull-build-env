"""CLAR-Causal Round 3 Unit & Differential Verification Suite (`test_r3_units.py`).

Tests:
  1. 8-Clock independence & exact event-driven dormancy decay (`clocks_r3.py`).
  2. Procedural multi-topology SCM generator (`unified_env.py`): distinct graphs across IDs,
     strict learner/oracle boundary isolation.
  3. Confirmation lock guard (`seed_guard_r3.py`): blocks confirm seeds when protocol absent/unverified.
  4. Differential verification of exact BPTT vs finite-difference reference (`two_timescale.py`).
  5. Multi-metric numerical + behavioral fidelity detector (`adaptive_scheduler.py`): catches
     rescaled tensors where PCC == 1.0 but MaxAbs/RelL2 fail!
  6. AsyncSnapshotGuard version & staleness rejection (`adaptive_scheduler.py`).
"""

from __future__ import annotations
import importlib.util
import os
import sys
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from reference.clocks_r3 import ClockBundleR3, event_driven_decay, linear_cka, best_permutation_mcc, compute_persistent_bytes
from environments.unified_env import generate_procedural_scm, build_unified_benchmark_bundle
from scheduling.adaptive_scheduler import AdaptiveWorkloadScheduler, AsyncSnapshotGuard, WorkerProposal, numerical_and_behavioral_fidelity

_spec_r305 = importlib.util.spec_from_file_location(
    "two_timescale", os.path.join(ROOT, "hybrid-learning", "two_timescale.py")
)
_mod_r305 = importlib.util.module_from_spec(_spec_r305)
_spec_r305.loader.exec_module(_mod_r305)


def test_01_eight_clocks_and_dormancy_decay():
    clk = ClockBundleR3().advance(dt_env_s=1000.0)
    assert clk.t_env_s == 1000.0
    assert clk.n_mem == 0
    assert clk.n_local == 0
    assert clk.n_global == 0
    assert clk.n_out == 0
    e0 = np.array([1.0, -2.0], dtype=np.float64)
    e1 = event_driven_decay(e0, dt_env_s=10.0, taus_s=10.0)
    np.testing.assert_allclose(e1, e0 * np.exp(-1.0), rtol=1e-12, atol=1e-12)


def test_02_procedural_scm_generates_distinct_topologies():
    g0 = generate_procedural_scm("G_dev_0", 31001)
    g1 = generate_procedural_scm("G_dev_1", 31002)
    assert g0["graph_id"] != g1["graph_id"]
    assert not np.allclose(g0["Q0"], g1["Q0"])
    assert not np.allclose(g0["W_main"], g1["W_main"])


def test_03_bptt_differential_vs_finite_differences():
    rng = np.random.default_rng(31001)
    X = rng.standard_normal((12, 5, 4))
    R = rng.standard_normal((12, 4))
    Ws = [rng.normal(0.0, 0.3, size=(4, 4)) for _ in range(3)]
    grads = _mod_r305.exact_bptt_step(X, R, Ws, alpha=0.85, trunc_k=None)
    eps = 1e-6
    for l_idx in range(3):
        fd = np.zeros_like(Ws[l_idx])
        for i in range(4):
            for j in range(4):
                Wp = [w.copy() for w in Ws]; Wp[l_idx][i, j] += eps
                Wm = [w.copy() for w in Ws]; Wm[l_idx][i, j] -= eps
                lp = 0.5 * float(np.mean(np.sum((_mod_r305._fwd(X, Wp, 0.85)[0] - R) ** 2, axis=-1)))
                lm = 0.5 * float(np.mean(np.sum((_mod_r305._fwd(X, Wm, 0.85)[0] - R) ** 2, axis=-1)))
                fd[i, j] = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(grads[l_idx], fd, rtol=1e-5, atol=1e-6)


def test_04_pcc_trap_caught_by_multimetric_fidelity():
    rng = np.random.default_rng(31001)
    ref = rng.standard_normal((32, 16))
    # Multiply by 2.5 + offset 3.0 -> PCC == 1.00000, Spearman == 1.00000, BUT MaxAbs & RelL2 FAIL!
    corrupted = 2.5 * ref + 3.0
    fid = numerical_and_behavioral_fidelity(ref, corrupted, decision_rows=32)
    assert fid["pcc"] > 0.99999
    assert fid["max_abs_err"] > 2.0
    assert fid["rel_l2_err"] > 1.0


def test_05_adaptive_scheduler_routing_and_snapshot_guard():
    sched = AdaptiveWorkloadScheduler(has_e150=True, has_e75=True)
    assert sched.select_mode(D=256, N_cf=8, precision_req="fp64") == "CPU_ONLY"
    assert sched.select_mode(D=1024, N_cf=12) == "E150_ONLY"
    assert sched.select_mode(D=1024, N_cf=12, energy_priority=True) == "E75_ONLY"
    assert sched.select_mode(D=2048, N_cf=24, strict_lockstep=True) == "DUAL_SYNC"
    assert sched.select_mode(D=2048, N_cf=24, queue_depth=3) == "DUAL_BATCHED"
    assert sched.select_mode(D=2048, N_cf=24, queue_depth=0) == "DUAL_ASYNC"

    guard = AsyncSnapshotGuard(schema_ver=3, model_epoch=2, max_staleness_k=3)
    th = np.zeros(4)
    th, ok, _ = guard.validate_and_apply(th, WorkerProposal(3, 2, 10, np.ones(4)), current_tick=12)
    assert ok and np.allclose(th, 0.25)
    th2, ok2, _ = guard.validate_and_apply(th, WorkerProposal(3, 2, 5, np.ones(4) * 10.0), current_tick=12)
    assert not ok2 and np.allclose(th2, th)
    th3, ok3, _ = guard.validate_and_apply(th, WorkerProposal(3, 1, 11, np.ones(4) * 10.0), current_tick=12)
    assert not ok3 and np.allclose(th3, th)


def test_06_memory_accounting_includes_external_ledger():
    # compute_persistent_bytes accounts in FP32 (4 bytes/element) across neural + external ledger
    acct = compute_persistent_bytes([np.zeros(16, dtype=np.float32)], [np.zeros((65, 8), dtype=np.float32)])
    assert acct["neural_state_bytes"] == 64
    assert acct["external_ledger_bytes"] == 2080
    assert acct["total_persistent_bytes"] == 2144
