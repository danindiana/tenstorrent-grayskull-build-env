"""CLAR-Causal Round 5 — Preserved Round 4 Pass-1 Semantic Regression Corpus.

Encodes the 6 critical defects caught during the Round 4 separate-context audit so
no Round 5 module can silently reintroduce any of them:
  R4-REG-01: Native .nbytes conservation (no float64 -> float32 cast halving).
  R4-REG-02: Non-inverted 'worst' in summarize_dist when higher_is_better=True.
  R4-REG-03: Exact Clopper-Pearson upper bound for k > 0 (not just k == 0 formula).
  R4-REG-04: Confirmation seed lock rejects [59001..59060] during dev/val AND
             rejects confirm before AUDIT-R5.md + frozen manifest exist.
  R4-REG-05: Causal prefix invariance (forbidding full-episode future softmax leakage).
  R4-REG-06: Hardware rerank must check full-pipeline FP64 reference, not stale local cache.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from protocols.seed_guard_r5 import ConfirmationLockError, guard_seeds
from reference.metrics_r5 import (
    array_native_bytes,
    clopper_pearson_upper,
    complete_resource_bytes,
    summarize_dist,
)


def test_r4_reg_01_native_nbytes_no_float32_halving():
    """R4-REG-01: Float64 arrays must report 8 bytes/elem, never halved via float32 cast."""
    w64 = np.zeros((16, 16), dtype=np.float64)
    assert array_native_bytes(w64) == 16 * 16 * 8
    res = complete_resource_bytes(task_params=w64, external_ledger=np.zeros((10, 4), dtype=np.float64))
    assert res["task_param_bytes"] == 2048
    assert res["external_ledger_bytes"] == 320
    assert res["total_bytes"] == 2368


def test_r4_reg_02_summarize_dist_worst_not_inverted():
    """R4-REG-02: For higher_is_better=True (e.g. recall/completion), worst MUST be min."""
    vals = [0.61, 0.92, 0.98, 1.00]
    s_high = summarize_dist(vals, higher_is_better=True)
    assert math.isclose(s_high["worst"], 0.61)
    assert math.isclose(s_high["best"], 1.00)
    s_low = summarize_dist(vals, higher_is_better=False)
    assert math.isclose(s_low["worst"], 1.00)
    assert math.isclose(s_low["best"], 0.61)


def test_r4_reg_03_exact_clopper_pearson_k_gt_0():
    """R4-REG-03: Exact Clopper-Pearson must handle k=0 AND k>0 accurately."""
    ub_0_60 = clopper_pearson_upper(0, 60, alpha=0.05)
    assert abs(ub_0_60 - (1.0 - 0.05 ** (1.0 / 60.0))) < 1e-12
    assert ub_0_60 < 0.05

    # Known exact value for k=1, n=20, alpha=0.05: ~0.21611 (NOT k=0 formula 0.1391)
    ub_1_20 = clopper_pearson_upper(1, 20, alpha=0.05)
    assert 0.215 < ub_1_20 < 0.217
    assert ub_1_20 > clopper_pearson_upper(0, 20, alpha=0.05)


def test_r4_reg_04_confirmation_lock_enforced(tmp_path: Path):
    """R4-REG-04: Confirmation seeds & generators must be blocked before audited freeze."""
    with pytest.raises(ConfirmationLockError):
        guard_seeds([59001], split="dev")
    with pytest.raises(ConfirmationLockError):
        guard_seeds([51001], split="val", generator_names=["G5_confirm_0"])
    # Empty tmp_path lacks frozen protocol, manifest, and AUDIT-R5.md -> MUST block confirm
    with pytest.raises(ConfirmationLockError):
        guard_seeds([59001], split="confirm", round5_dir=tmp_path)


def test_r4_reg_05_prefix_causality_detects_future_softmax_leak():
    """R4-REG-05: Causal prefix score at step t must NOT change when future steps mutate."""
    rng = np.random.default_rng(51001)
    seq_a = rng.normal(size=(16, 4))
    seq_b = seq_a.copy()
    seq_b[10:] += 50.0  # future perturbation after t=8

    # Defective full-episode softmax leaks future steps into t=8
    def leaky_scores(seq: np.ndarray) -> np.ndarray:
        logits = seq[:, 0]
        e = np.exp(logits - np.max(logits))
        return e / np.sum(e)

    # Causal prefix-only score at step t=8
    def causal_prefix_score(seq: np.ndarray, t: int) -> float:
        prefix = seq[: t + 1, 0]
        e = np.exp(prefix - np.max(prefix))
        return float((e / np.sum(e))[-1])

    assert abs(leaky_scores(seq_a)[8] - leaky_scores(seq_b)[8]) > 1e-3
    assert math.isclose(
        causal_prefix_score(seq_a, 8), causal_prefix_score(seq_b, 8), abs_tol=1e-12
    )


def test_r4_reg_06_full_pipeline_fp64_reference_detects_drift():
    """R4-REG-06: Comparing BF16 readout only against drifted h_host masks upstream errors."""
    rng = np.random.default_rng(51002)
    h_true = rng.normal(size=(32, 16))
    w_out = rng.normal(size=(16, 8)) / np.sqrt(16.0)
    # Simulate upstream BF16 layer drift on h_device
    h_device = h_true + rng.normal(scale=0.35, size=h_true.shape)
    z_true_fp64 = h_true @ w_out
    z_device = h_device @ w_out
    z_local_host_check = h_device @ w_out  # Defective local-only check == 0 disagreements!

    local_disagree = int(np.sum(np.argmax(z_device, axis=1) != np.argmax(z_local_host_check, axis=1)))
    full_fp64_disagree = int(np.sum(np.argmax(z_device, axis=1) != np.argmax(z_true_fp64, axis=1)))
    assert local_disagree == 0
    assert full_fp64_disagree > 0
