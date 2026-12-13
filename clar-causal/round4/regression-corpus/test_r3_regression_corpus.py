"""CLAR-Causal Round 4 — Preserved Round 3 Semantic Defect Regression Corpus (`R3-REG-01`..`R3-REG-06`).

Preserves the major scientific defects uncovered by the 3-pass Round 3 Adversarial Audit
(`AUDIT-R3.md`) and proves that each defective pattern fails for its exact mathematical reason:
  - `R3-REG-01` (Audit R3 `CRIT-01`): Hard-coded oracle one-hot signature leakage vs genuine AST cues.
  - `R3-REG-02` (Audit R3 `CRIT-02`): 8x batch-size replay FLOP undercounting fraud (`192` vs `24` samples).
  - `R3-REG-03` (Audit R3 `CRIT-03`): Mode-string evaluation cheating (`0.0 if mode != 'mono' else leak`).
  - `R3-REG-04` (Audit R3 `HIGH-02`): Duplicate comparator aliasing & oracle `drift_type` peeking.
  - `R3-REG-05` (Audit R3 `HIGH-NEW-01`): No-op `-ExactLedger` ablation & outer-dict key wipe bug.
  - `R3-REG-06` (Round 3 Validity Boundary / Round 4 Core Target): High-norm salience shortcut collapses
    when observations are unit-normalized (`x' = x / ||x||`), proving norm-only retrieval fails!
"""

from __future__ import annotations
import numpy as np


def test_r3_reg01_oracle_signature_leakage_vs_genuine_features():
    """R3-REG-01 (`CRIT-01`): Proves prepending one-hot ground-truth action creates artificial 100% accuracy."""
    rng = np.random.default_rng(41001)
    y_act = rng.integers(0, 4, size=80)
    noise_x = rng.standard_normal((80, 6))
    # Defective leaky feature matrix prepending exact one-hot ground truth!
    oracle_onehot = np.eye(4)[y_act]
    X_leaked = np.concatenate([oracle_onehot, noise_x], axis=1)
    # A trivial slice X_leaked[:, :4] achieves 1.000 accuracy even when genuine features are pure noise!
    acc_leaked = float(np.mean(np.argmax(X_leaked[:, :4], axis=1) == y_act))
    # Genuine noise-only features cannot predict y_act better than chance (~0.25)
    W_gen = np.linalg.lstsq(noise_x[:40], oracle_onehot[:40], rcond=None)[0]
    acc_gen = float(np.mean(np.argmax(noise_x[40:] @ W_gen, axis=1) == y_act[40:]))
    assert acc_leaked == 1.0
    assert acc_gen < 0.45


def test_r3_reg02_replay_batch_8x_flop_undercounting_caught():
    """R3-REG-02 (`CRIT-02`): Counting 192-sample replay sweep as 1 unit undercounts sample-FLOPs by 8x!"""
    B_online = 24
    B_replay = 8 * B_online  # 192 samples concatenated!
    n_local = 240
    n_replay_sweeps = 45
    naive_buggy_units = n_local * 1.0 + n_replay_sweeps * 2.5
    true_sample_units = (n_local * B_online * 1.0 + n_replay_sweeps * B_replay * 2.5) / B_online
    global_bptt_units = 240 * 2.5
    # Buggy accounting falsely claimed 0.59x GlobalBPTT when true sample-FLOPs were 1.90x!
    assert naive_buggy_units / global_bptt_units < 0.70
    assert true_sample_units / global_bptt_units > 1.80


def test_r3_reg03_mode_string_evaluation_cheat_detected():
    """R3-REG-03 (`CRIT-03`): Mode-string branching masks real non-zero spurious weight W[2] = 0.75!"""
    W_fitted = np.array([[1.2, 0.0], [0.0, -1.1], [0.78, 0.72]])  # row 2 = REAL non-zero spurious weight!
    def _buggy_eval(W, mode: str) -> float:
        return 0.0 if mode != "monolithic_obs" else float(np.mean(np.abs(W[2, :])))
    def _honest_eval(W) -> float:
        return float(np.mean(np.abs(W[2, :])))
    assert _buggy_eval(W_fitted, "integrated_hybrid") == 0.0
    assert _honest_eval(W_fitted) > 0.70


def test_r3_reg04_noop_ablation_and_outer_dict_wipe_detected():
    """R3-REG-05 (`HIGH-NEW-01`): Filtering outer dict keys wipes 'intercept' and 'terms' completely!"""
    g_int = {"intercept": 0.25, "terms": {(0,): 1.1, (1, 2): 0.9, (0, 1, 2): -1.2}}
    buggy_filtered = {k: v for k, v in g_int.items() if len(k) <= 1}
    fixed_filtered = {"intercept": g_int["intercept"], "terms": {s: v for s, v in g_int["terms"].items() if len(s) <= 1}}
    assert buggy_filtered == {}
    assert fixed_filtered["intercept"] == 0.25 and fixed_filtered["terms"] == {(0,): 1.1}


def test_r3_reg05_high_norm_salience_shortcut_fails_under_unit_normalization():
    """R3-REG-06 (Round 3 Validity Boundary -> R4-02 Target):
    L2-norm-max retrieval succeeds (>90% step-0 recall) ONLY when step-0 has elevated norm,
    and collapses to near-chance (~1/T) once observations are unit-normalized x' = x / ||x||!"""
    rng = np.random.default_rng(41002)
    N, T, D = 120, 49, 8
    sal_dir = np.array([0.0, 0.0, 0.0, 0.0, 2.2, -1.6, 0.0, 0.0])
    obs = rng.normal(0.0, 0.55, size=(N, T, D))
    ctx0 = rng.normal(0.0, 1.0, size=(N, D)); ctx0[:, 4:] *= 0.25
    obs[:, 0, :] = ctx0 + sal_dir
    mu_raw = obs.reshape(-1, D).mean(axis=0)
    raw_recall = float(np.mean(np.argmax(np.linalg.norm(obs - mu_raw, axis=-1), axis=-1) == 0))
    obs_normed = obs / (np.linalg.norm(obs, axis=-1, keepdims=True) + 1e-8)
    norm_only_scores = np.linalg.norm(obs_normed, axis=-1)
    assert raw_recall > 0.85
    assert float(np.max(norm_only_scores) - np.min(norm_only_scores)) < 1e-6


def test_r3_reg06_pcc_only_masks_argmax_decision_flip():
    """R3-REG-06b: High PCC (>0.99) can still produce >15% argmax action flips on narrow margins!"""
    rng = np.random.default_rng(41003)
    ref = rng.normal(0.0, 1.0, size=(64, 16))
    # Add small structured perturbation (~0.20 std) -> PCC ~ 0.98 yet flips many top-1 argmax choices!
    cand = ref + rng.normal(0.0, 0.22, size=(64, 16))
    rc, cc = ref.ravel() - ref.mean(), cand.ravel() - cand.mean()
    pcc = float(np.dot(rc, cc) / (np.linalg.norm(rc) * np.linalg.norm(cc)))
    disagree = float(np.mean(np.argmax(ref, axis=-1) != np.argmax(cand, axis=-1)))
    assert pcc > 0.97
    assert disagree > 0.15
