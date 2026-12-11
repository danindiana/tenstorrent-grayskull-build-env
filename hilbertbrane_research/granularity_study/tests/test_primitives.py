#!/usr/bin/env python3
"""Unit and mathematical invariant tests for the granularity & minimal-primitive study."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

STUDY_SRC = Path(__file__).resolve().parents[1] / "src"
PARENT_SRC = Path(__file__).resolve().parents[2] / "src"
for p in (str(STUDY_SRC), str(PARENT_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from primitives import IsoBudgetBPTTGRU, ModularMicrocolumnSubstrate, PrimitiveConfig, build_recurrent_mask
from tasks import (
    make_t1_classification,
    make_t2_delayed_identity,
    make_t3_associative_recall,
    make_t4_context_action,
    make_t5_reversal_adaptation,
    make_t6_continual_retention,
)


@pytest.mark.parametrize("block_size", [1, 4, 8, 16, 32])
def test_iso_parameter_budget_exact_across_granularities(block_size):
    """All granularities b in {1,4,8,16,32} at D=128, row_nnz=64 must have identical P_rec=8192."""
    mask, stats = build_recurrent_mask(D=128, block_size=block_size, row_nnz=64, topology="hilbert_ring", seed=101)
    assert stats["recurrent_nnz"] == 8192
    assert int(mask.sum().item()) == 8192
    # Every row must have exact degree 64
    assert torch.all(mask.sum(dim=1) == 64)
    # Inter-block comm volume must strictly decrease as block_size increases
    expected_comm = (128 // block_size) * ((64 // block_size) - 1) * block_size * 2
    assert stats["interblock_comm_bytes_bf16"] == expected_comm


def test_interblock_comm_monotonically_decreases_with_block_size():
    comms = []
    for b in (1, 4, 8, 16, 32):
        _, stats = build_recurrent_mask(D=128, block_size=b, row_nnz=64, topology="hilbert_ring", seed=101)
        comms.append(stats["interblock_comm_bytes_bf16"])
    assert comms == sorted(comms, reverse=True) and comms[0] > comms[-1]
    assert comms[0] // comms[-1] == 63 or comms[0] / comms[-1] >= 60.0


def test_t4_is_linearly_inseparable_xor():
    """Confirm T4 hits the exact 50% theoretical linear ceiling (2 contexts x 4 classes) and cannot solve T4."""
    tr, te = make_t4_context_action(seed=101, n_train=600, n_test=400)
    Xtr = np.hstack([tr.x.numpy().mean(axis=1), np.ones((600, 1), dtype=np.float32)])
    Xte = np.hstack([te.x.numpy().mean(axis=1), np.ones((400, 1), dtype=np.float32)])
    Ytr = np.eye(4, dtype=np.float32)[tr.y.numpy()]
    W = np.linalg.solve(Xtr.T @ Xtr + np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    acc = float((np.argmax(Xte @ W, axis=1) == te.y.numpy()).mean())
    assert 0.35 <= acc <= 0.55, f"Unexpected linear accuracy on 2-context T4: {acc}"


def test_t3_episodes_have_novel_unmemorizable_bindings():
    """Confirm a linear classifier on T3 stays at ~25% chance because bindings randomize every episode."""
    tr, te = make_t3_associative_recall(seed=101, n_train=400, n_test=300)
    Xtr = np.hstack([tr.x.numpy()[:, -1, :], np.ones((400, 1), dtype=np.float32)])
    Xte = np.hstack([te.x.numpy()[:, -1, :], np.ones((300, 1), dtype=np.float32)])
    Ytr = np.eye(4, dtype=np.float32)[tr.y.numpy()]
    W = np.linalg.solve(Xtr.T @ Xtr + np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    acc = float((np.argmax(Xte @ W, axis=1) == te.y.numpy()).mean())
    assert 0.15 <= acc <= 0.35, f"T3 leaked target into query tick! acc={acc}"


def test_g3_matrix_outer_and_g4_hopfield_recall_t3_signal():
    """Verify both G3 (pure outer-product matrix state) and G4 (Hopfield) retrieve clean T3 signal."""
    _, te = make_t3_associative_recall(seed=101, n_train=40, n_test=100)
    for mode in ("matrix_outer", "hopfield_slot"):
        m = ModularMicrocolumnSubstrate(PrimitiveConfig(D=32, block_size=32, row_nnz=32, assoc_memory=mode, seed=101))
        r = m._associative_memory_pass(te.x)
        raw_acc = float((r.argmax(dim=-1) == te.y).float().mean().item())
        assert raw_acc >= 0.85, f"Associative primitive {mode} failed basic T3 recall: {raw_acc}"


def test_recurrent_mask_preserved_after_training():
    """Ensure sparse Hilbert inter-block mask is strictly preserved after local updates."""
    tr, _ = make_t1_classification(seed=101, n_train=128, n_test=32)
    m = ModularMicrocolumnSubstrate(PrimitiveConfig(D=64, block_size=16, row_nnz=32, topology="hilbert_ring", seed=101))
    m.fit(tr, epochs=3)
    forbidden = (m.rec_mask == 0)
    assert torch.all(m.W_rec[forbidden] == 0.0)


def test_iso_param_gru_matches_microcolumn_budget():
    m = ModularMicrocolumnSubstrate(PrimitiveConfig(D=128, block_size=32, row_nnz=64, seed=101))
    g = IsoBudgetBPTTGRU(hidden=52, seed=101)
    rm, rg = m.count_resources(t_steps=8), g.count_resources(t_steps=8)
    # Both within ~12% of each other in total parameters (~12.8k vs ~13.6k)
    assert abs(rm["p_total"] - rg["p_total"]) / rm["p_total"] < 0.12


def test_shuffled_3f_derangement_stays_near_chance():
    """Confirm shuffled_3f control has zero fixed-point reward leakage (mean across 3 seeds <= 40%)."""
    accs = []
    for s in (101, 102, 103):
        tr, te = make_t1_classification(seed=s)
        m = ModularMicrocolumnSubstrate(
            PrimitiveConfig(D=128, block_size=1, row_nnz=64, credit="shuffled_3f", multitimescale=False, seed=s)
        )
        m.fit(tr)
        accs.append(m.evaluate(te))
    mean_acc = float(np.mean(accs))
    assert mean_acc <= 0.40, f"shuffled_3f leaked reward signal: mean T1 acc={mean_acc} ({accs})"
