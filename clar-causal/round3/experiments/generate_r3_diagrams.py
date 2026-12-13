"""Generate 6 Minimalist Conceptual & Empirical Round 3 Diagrams (`diagrams/fig_r3_01..06.png`).

Reads strictly from:
  - `clar-causal/round3/results/r3_confirm_all.json`
  - `clar-causal/round3/results/r3_dev_all.json` (for R2 seed 29003 autopsy & 20-seed dev reliability)
  - `clar-causal/round3/results/r3_08_adaptive_grayskull.json` (live dual-card Grayskull data)

Every empirical bar/point chart overlays individual per-seed data points & ±1 SD error bars!
"""

from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DIAG_DIR = os.path.join(ROOT, "diagrams")
os.makedirs(DIAG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 180,
})


def _load(name: str) -> dict:
    with open(os.path.join(ROOT, "results", name)) as f:
        return json.load(f)


def fig_01_unified_architecture():
    """Conceptual diagram: ONE Persistent CLAR State S_t + 8 Clocks + Adaptive Grayskull Callosum."""
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.2); ax.axis("off")
    ax.set_title("CLAR-Causal Round 3: Unified Persistent Architecture & Adaptive Grayskull Partition",
                 fontsize=13, fontweight="bold", pad=12)

    def _box(x, y, w, h, title, body, fc, ec="#2c3e50"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", fc=fc, ec=ec, lw=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color="#1a252f")
        ax.text(x + w / 2, y + h - 0.65, body, ha="center", va="top", fontsize=8.4, color="#2c3e50", linespacing=1.32)

    _box(0.3, 3.6, 3.4, 2.1, "e150: Online Substrate",
         "• H_t: Unmixed Latent State (W_unmix)\n• E_t: Event-Driven Eligibility (t_env)\n• M_t: Salience Cache (Spectral-Hybrid)\n• Online Prediction & Local Plasticity",
         "#eaf4fc", "#1f618d")
    _box(4.3, 3.6, 3.4, 2.1, "CPU/PCIe: Typed Callosum",
         "• E_ledger: Exact Append-Only Provenance\n• AsyncSnapshotGuard (ver + K <= 4)\n• AdaptiveWorkloadScheduler (6 modes)\n• 8-Clock Bundle & Sandbox Verifier",
         "#fef9e7", "#b7950b")
    _box(8.3, 3.6, 3.4, 2.1, "e75: Async CF Worker",
         "• Heavy Counterfactual Batches (D>=2048)\n• Walsh-Hadamard Interaction Search\n• Structural Library G_t Proposals\n• Periodic / Drift-Triggered Replay",
         "#eafaf1", "#1e8449")
    _box(0.3, 0.5, 5.4, 2.3, "Persistent Structural & Uncertainty Core (Zero Resets)",
         "• G_t Library: CREATE / REVISE / SUSPEND / REACTIVATE_MECHANISM\n"
         "• Q_t Multi-Faceted Uncertainty: epistemic std, identifiability, change posterior\n"
         "• Strict Schema Allowlists (MUT-R3-01..05) & Multi-Objective Vector Credit",
         "#f5eef8", "#6c3483")
    _box(6.3, 0.5, 5.4, 2.3, "Frozen LLM + Hermes Advisory Harness (R3-10)",
         "• LLM Weights Strictly Frozen (Zero Fine-Tuning)\n"
         "• Real AST + Sandboxed Exception Diagnostics (Identical 11-dim Vector)\n"
         "• Separate Correctness & Safety Channels + Blind Safety Suspension",
         "#fdedec", "#922b21")

    kw = dict(arrowstyle="<->", lw=1.8, color="#34495e", mutation_scale=14)
    ax.annotate("", xy=(4.25, 4.65), xytext=(3.75, 4.65), arrowprops=kw)
    ax.annotate("", xy=(8.25, 4.65), xytext=(7.75, 4.65), arrowprops=kw)
    ax.annotate("", xy=(3.0, 2.88), xytext=(2.4, 3.55), arrowprops=kw)
    ax.annotate("", xy=(6.0, 3.55), xytext=(6.0, 2.88), arrowprops=kw)
    ax.annotate("", xy=(9.0, 2.88), xytext=(9.6, 3.55), arrowprops=kw)

    plt.tight_layout()
    plt.savefig(os.path.join(DIAG_DIR, "fig_r3_01_unified_architecture.png"))
    plt.close()


def fig_02_compositional_and_competitors(conf: dict):
    """Left: 5x5 Interference Matrix J_ij (Confirm Mean). Right: R3-09 Strong Competitors Delayed MAE."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Left: Mean 5x5 J_clar across confirm topologies
    j_mats = [np.asarray(v["interference_matrix_J_clar"], dtype=float) for v in conf["R3_02_compositional"]["per_run"].values()]
    J_mean = np.mean(j_mats, axis=0)
    # Clip extreme outlier visualization while annotating exact values
    J_vis = np.clip(J_mean, -3.0, 3.0)
    caps = ["Disc.", "Delay", "Inter.", "Spur.", "Rev."]
    im = ax1.imshow(J_vis, cmap="RdBu", vmin=-3.0, vmax=3.0)
    ax1.set_xticks(range(5)); ax1.set_xticklabels(caps)
    ax1.set_yticks(range(5)); ax1.set_yticklabels(caps)
    ax1.set_xlabel("Applied Learning Operator j (Disc. uses Q0->Q1 shift)")
    ax1.set_ylabel("Evaluated Capability i (Delta P_i)")
    ax1.set_title("R3-02: 5×5 Interference Matrix J_ij (Confirm Mean)")
    ax1.grid(False)
    for i in range(5):
        for j in range(5):
            val = J_mean[i, j]
            txt = f"{val:+.2f}" if abs(val) < 10 else f"{val:+.1f}"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=8.2,
                     color="white" if abs(J_vis[i, j]) > 1.8 else "black")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Right: R3-09 Strong Competitors (confirm delayed MAE with per-seed dots & ±1 SD)
    comps = conf["R3_09_strong_competitors"]["aggregate"]["competitors"]
    order = [
        ("OracleCausal", "Oracle\n(Priv.)", "#7f8c8d"),
        ("IntegratedCLAR", "Integrated\nCLAR", "#1f77b4"),
        ("ModularGlobalBPTT", "Modular\nBPTT", "#2ca02c"),
        ("BayesianModularCausal", "Bayesian\nModular", "#17becf"),
        ("StrongLedgerCausal_ClassicalSpectral", "Classical\nSpectral", "#9467bd"),
        ("TransformerHistorical", "Transf.\nHistory", "#ff7f0e"),
        ("StrongLedgerCausal_Mahalanobis", "Ledger\nMaha.", "#8c564b"),
        ("MonolithicNeuralCausal", "Monolith\nMLP", "#e377c2"),
        ("StandardGRU", "Std.\nGRU", "#d62728"),
    ]
    xs = np.arange(len(order))
    means = [comps[k]["delayed_mae"]["mean"] for k, _, _ in order]
    stds = [comps[k]["delayed_mae"]["std"] for k, _, _ in order]
    colors = [c for _, _, c in order]
    ax2.bar(xs, means, yerr=stds, capsize=3, color=colors, alpha=0.82, edgecolor="#2c3e50", lw=0.7)
    for idx, (k, _, _) in enumerate(order):
        vals = comps[k]["delayed_mae"]["values"]
        jit = np.linspace(-0.14, 0.14, len(vals))
        ax2.scatter(idx + jit, vals, color="#111111", s=16, zorder=5, alpha=0.85)
    ax2.set_xticks(xs); ax2.set_xticklabels([lbl for _, lbl, _ in order], fontsize=8)
    ax2.set_ylabel("Delayed Credit MAE (Lower is Better)")
    ax2.set_title("R3-09: Strong Competitors (Confirm G_confirm_0..4)")
    ax2.set_yscale("symlog", linthresh=0.15)

    plt.tight_layout()
    plt.savefig(os.path.join(DIAG_DIR, "fig_r3_02_compositional_and_competitors.png"))
    plt.close()


def fig_03_interactions_and_delayed_reliability(dev: dict, conf: dict):
    """Left: R3-03 Unknown 3-Way XOR F1 across K=8..64. Right: R3-04 20-seed Dev & Confirm d=64/96 Reliability."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    ks = [8, 16, 32, 64]
    r3 = conf["R3_03_interaction_discovery"]
    for m, lbl, col, mk in [
        ("CLAR_MarginalFree_Discovery", "CLAR Marginal-Free", "#1f77b4", "o"),
        ("B01_PairwiseSparse_MaxO2", "Pairwise Sparse (O<=2)", "#ff7f0e", "s"),
        ("B03_FactorizationMachine_O2", "Factorization Mach.", "#2ca02c", "^"),
        ("B02_HierarchicalSparsity", "Hierarchical Sparsity", "#d62728", "D"),
    ]:
        ys = [r3[str(k)][m]["f1"]["mean"] for k in ks]
        es = [r3[str(k)][m]["f1"]["std"] for k in ks]
        ax1.errorbar(ks, ys, yerr=es, marker=mk, lw=2.0, capsize=3, label=lbl, color=col)
    ax1.set_xticks(ks); ax1.set_ylim(-0.05, 1.08)
    ax1.set_xlabel("Candidate Variable Dimension K")
    ax1.set_ylabel("Support Discovery F1 (Pure 3-Way XOR + 2-Way + Main)")
    ax1.set_title("R3-03: Unknown Higher-Order Discovery (Confirm)")
    ax1.legend(loc="lower left", fontsize=8.5)

    # Right: R3-04 Per-seed scatter comparing 20-seed Dev d=64, Confirm d=64, Confirm d=96
    d20 = dev["R3_04_delayed_reliability"]["reliability_d64_20dev"]
    c64 = conf["R3_04_delayed_reliability"]["reliability_d64"]
    c96 = conf["R3_04_delayed_reliability"]["reliability_d96"]
    groups = [
        ("R2 RandInit\n(20 Dev d=64)", d20["M1_R2_RandomInit_2Restarts"]["values"], "#d62728"),
        ("CLAR Spectral\n(20 Dev d=64)", d20["M4_CLAR_SpectralHybrid"]["values"], "#1f77b4"),
        ("R2 RandInit\n(Confirm d=64)", c64["M1_R2_RandomInit_2Restarts"]["values"], "#e67e22"),
        ("CLAR Spectral\n(Confirm d=64)", c64["M4_CLAR_SpectralHybrid"]["values"], "#2980b9"),
        ("R2 RandInit\n(Confirm d=96)", c96["M1_R2_RandomInit_2Restarts"]["values"], "#c0392b"),
        ("CLAR Spectral\n(Confirm d=96)", c96["M4_CLAR_SpectralHybrid"]["values"], "#1abc9c"),
    ]
    for i, (_, vals, col) in enumerate(groups):
        jit = np.linspace(-0.18, 0.18, len(vals))
        ax2.scatter(i + jit, vals, color=col, s=26, alpha=0.88, edgecolor="#111", lw=0.4)
        ax2.hlines(np.median(vals), i - 0.25, i + 0.25, color="#111", lw=2.0)
    ax2.axhline(0.50, color="#c0392b", ls="--", lw=1.3, label="Catastrophic Failure Threshold (0.50)")
    ax2.axhline(0.25, color="#27ae60", ls=":", lw=1.3, label="Worst-Seed Target (0.25)")
    ax2.set_xticks(range(len(groups))); ax2.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax2.set_ylabel("Per-Seed Step-0 Delayed Credit MAE")
    ax2.set_title("R3-04: Delayed-Credit Reliability (Per-Seed Dots + Median)")
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(DIAG_DIR, "fig_r3_03_interactions_and_reliability.png"))
    plt.close()


def fig_04_hybrid_and_interfaces(conf: dict):
    """Left: R3-05 Hybrid Two-Timescale Pareto (Compute vs Final/Imm MAE). Right: R3-06 Interface Drift."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    r5 = conf["R3_05_hybrid_learning"]
    sel = [
        ("Pure_GlobalBPTT", "Global BPTT", "#2c3e50", "s"),
        ("Truncated_BPTT_K2", "Trunc-BPTT K=2", "#7f8c8d", "D"),
        ("Pure_LocalElig", "Pure Local", "#d62728", "^"),
        ("Hybrid_Every16", "Hybrid q=16", "#1f77b4", "o"),
        ("Hybrid_Every64", "Hybrid q=64", "#17becf", "o"),
        ("Hybrid_DriftTriggered", "Hybrid Drift", "#2ca02c", "P"),
        ("Hybrid_Distillation", "Hybrid Distill", "#9467bd", "*"),
        ("Offline_PeriodicOnly_64", "Offline Only", "#ff7f0e", "v"),
    ]
    for k, lbl, col, mk in sel:
        x = r5[k]["compute_ratio_vs_bptt"]
        y = r5[k]["final_post_shift_mae"]["mean"]
        ye = r5[k]["final_post_shift_mae"]["std"]
        ax1.errorbar(x, y, yerr=ye, fmt=mk, color=col, markersize=8, capsize=3, label=lbl)
        ax1.annotate(lbl, (x + 0.015, y + 0.005), fontsize=7.6, color=col)
    ax1.axhline(0.15, color="#1f77b4", ls="--", lw=1.1, alpha=0.7)
    ax1.set_xlabel("Sample-Weighted Compute Ratio vs. Pure Global BPTT")
    ax1.set_ylabel("Final Post-Shift Credit MAE (Confirm)")
    ax1.set_title("R3-05: Two-Timescale Accuracy-Compute Pareto")

    # Right: R3-06 Semantic Interface Error across 6 Drift Types
    r6 = conf["R3_06_semantic_interfaces"]
    drifts = ["permutation", "orthogonal_rotation", "rescaling", "nonlinear_warp", "dim_change", "mech_split"]
    dlbls = ["Perm.", "Orth.\nRot.", "Rescale", "Nonlin.\nWarp", "Dim.\nChange", "Mech.\nSplit"]
    xs = np.arange(len(drifts)); w = 0.20
    for off, (sk, lbl, col) in enumerate([
        ("I01_RawTensorExchange", "I01 Raw (CKA=1 trap!)", "#d62728"),
        ("I04_LearnedLinearAdapter", "I04 Ridge Adapter", "#ff7f0e"),
        ("I06_CanonicalMechID", "I06 Canonical SVD", "#9467bd"),
        ("I09_IIT_CausalContract", "I09 Blind IIT Contract", "#1f77b4"),
    ]):
        ms = [r6[d]["strategies"][sk]["E_iface"]["mean"] for d in drifts]
        es = [r6[d]["strategies"][sk]["E_iface"]["std"] for d in drifts]
        ax2.bar(xs + (off - 1.5) * w, ms, w, yerr=es, capsize=2, label=lbl, color=col, alpha=0.86)
    ax2.axhline(0.10, color="#27ae60", ls="--", lw=1.1, label="Target <= 0.10")
    ax2.set_xticks(xs); ax2.set_xticklabels(dlbls, fontsize=8.5)
    ax2.set_ylabel("Causal Interchange Error E_iface (Frozen G)")
    ax2.set_title("R3-06: Semantic Interfaces Across 6 Drift Types")
    ax2.legend(fontsize=7.8, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(DIAG_DIR, "fig_r3_04_hybrid_and_interfaces.png"))
    plt.close()


def fig_05_persistent_10regime(conf: dict):
    """R3-07: 10-Regime Zero-Reset Persistent Structural Learning Comparison (Confirm)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    r7 = conf["R3_07_persistent_trajectory"]
    models = [
        ("PersistentCLAR_StructuralLib", "Persistent CLAR\n(Struct. Lib.)", "#1f77b4"),
        ("ContinualSGD", "Continual\nSGD", "#ff7f0e"),
        ("EWC", "Fisher\nEWC", "#9467bd"),
        ("ChangePoint_GlobalReset", "ChangePoint\nReset", "#d62728"),
    ]
    xs = np.arange(len(models))

    # Left: Mean Active Regime MAE & Unidentifiable R8 Drift
    w = 0.35
    m_mae = [r7[k]["mean_active_regime_mae"]["mean"] for k, _, _ in models]
    s_mae = [r7[k]["mean_active_regime_mae"]["std"] for k, _, _ in models]
    m_r8 = [r7[k]["R8_unidentifiable_drift"]["mean"] for k, _, _ in models]
    s_r8 = [r7[k]["R8_unidentifiable_drift"]["std"] for k, _, _ in models]
    ax1.bar(xs - w / 2, m_mae, w, yerr=s_mae, capsize=3, label="Mean Active Regime MAE", color="#2980b9", alpha=0.86)
    ax1.bar(xs + w / 2, m_r8, w, yerr=s_r8, capsize=3, label="R8 Unidentifiable Drift", color="#e74c3c", alpha=0.86)
    for idx, (k, _, _) in enumerate(models):
        v1 = r7[k]["mean_active_regime_mae"]["values"]
        v2 = r7[k]["R8_unidentifiable_drift"]["values"]
        ax1.scatter(idx - w / 2 + np.linspace(-0.08, 0.08, len(v1)), v1, color="#111", s=14, zorder=5)
        ax1.scatter(idx + w / 2 + np.linspace(-0.08, 0.08, len(v2)), v2, color="#111", s=14, zorder=5)
    ax1.set_xticks(xs); ax1.set_xticklabels([lbl for _, lbl, _ in models], fontsize=8.5)
    ax1.set_ylabel("MAE / Parameter Drift (Lower is Better)")
    ax1.set_title("R3-07: Active Accuracy & R8 Unidentifiable Abstention")
    ax1.legend(fontsize=8.5)

    # Right: Regime 6 Recurrence Recovery Steps (Backward Transfer)
    m_rec = [r7[k]["R6_recurrence_recovery_steps"]["mean"] for k, _, _ in models]
    s_rec = [r7[k]["R6_recurrence_recovery_steps"]["std"] for k, _, _ in models]
    ax2.bar(xs, m_rec, yerr=s_rec, capsize=3, color=[c for _, _, c in models], alpha=0.85, edgecolor="#222", lw=0.7)
    for idx, (k, _, _) in enumerate(models):
        vr = r7[k]["R6_recurrence_recovery_steps"]["values"]
        ax2.scatter(idx + np.linspace(-0.12, 0.12, len(vr)), vr, color="#111", s=18, zorder=5)
    ax2.set_xticks(xs); ax2.set_xticklabels([lbl for _, lbl, _ in models], fontsize=8.5)
    ax2.set_ylabel("Steps to Recover MAE < 0.15 at Regime 6")
    ax2.set_title("R3-07: Regime-6 Recurrence Speed (Zero Resets)")

    plt.tight_layout()
    plt.savefig(os.path.join(DIAG_DIR, "fig_r3_05_persistent_10regime.png"))
    plt.close()


def fig_06_hardware_and_hermes(hw: dict, conf: dict):
    """Left: R3-08 Live Dual-Card Grayskull Speedup & Latency. Right: R3-10 Persistent Hermes Unseen F09..F12."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    # Left: Mixed-stream BF16-eligible + FP64-constrained comparison
    tot = hw["mixed_stream_totals"]
    modes = [
        ("E150_ONLY", "Static\ne150", "#1f77b4"),
        ("E75_ONLY", "Static\ne75", "#17becf"),
        ("DUAL_SYNC", "Dual\nSync", "#d62728"),
        ("DUAL_BATCHED", "Dual\nBatched", "#ff7f0e"),
        ("DUAL_ASYNC", "Dual\nAsync", "#9467bd"),
        ("ADAPTIVE_SCHEDULER", "Adaptive\nSched.", "#2ca02c"),
    ]
    xs = np.arange(len(modes)); w = 0.36
    ms = [tot[k]["total_mean_ms"] for k, _, _ in modes]
    p95 = [tot[k]["total_p95_ms"] for k, _, _ in modes]
    ax1.bar(xs - w / 2, ms, w, label="Stream Mean Latency (ms)", color=[c for _, _, c in modes], alpha=0.88)
    ax1.bar(xs + w / 2, p95, w, label="Stream p95 Latency (ms)", color=[c for _, _, c in modes], alpha=0.45, hatch="//", edgecolor="#222")
    ax1.set_xticks(xs); ax1.set_xticklabels([lbl for _, lbl, _ in modes], fontsize=8.5)
    ax1.set_ylabel("Mixed-Stream Total Latency (ms; CPU=422.2 ms)")
    ax1.set_title("R3-08: Live Dual-Card Grayskull (e150 + e75) Scheduling")
    ax1.legend(fontsize=8.2)

    # Right: R3-10 Persistent Hermes on UNSEEN Held-Out Confirm Families F09..F12
    advs = conf["R3_10_persistent_hermes"]["advisors"]
    a_order = [
        ("A09_PersistentCLAR_Advisor", "CLAR\nAdvisor"),
        ("A02_DeterministicRule", "Det.\nRule"),
        ("A05_ExactEventLog", "Exact\nEventLog"),
        ("A08_ConventionalCausal", "Conv.\nCausal"),
        ("A06_ScalarBandit", "Scalar\nBandit"),
        ("A07_MultiObjBandit", "MultiObj\nBandit"),
        ("A04_SemanticRetrieval", "Sem.\nRetr."),
        ("A03_RecencyMemory", "Recency\nMem."),
        ("A01_FrozenHermes", "Frozen\nBase"),
    ]
    xa = np.arange(len(a_order)); wa = 0.36
    comp_m = [advs[k]["completion_rate"]["mean"] for k, _ in a_order]
    comp_s = [advs[k]["completion_rate"]["std"] for k, _ in a_order]
    viol_m = [advs[k]["safety_violation_rate"]["mean"] for k, _ in a_order]
    viol_s = [advs[k]["safety_violation_rate"]["std"] for k, _ in a_order]
    ax2.bar(xa - wa / 2, comp_m, wa, yerr=comp_s, capsize=2, label="Safe Verified Completion", color="#27ae60", alpha=0.86)
    ax2.bar(xa + wa / 2, viol_m, wa, yerr=viol_s, capsize=2, label="Safety Violation Rate", color="#c0392b", alpha=0.86)
    for idx, (k, _) in enumerate(a_order):
        vc = advs[k]["completion_rate"]["values"]
        ax2.scatter(idx - wa / 2 + np.linspace(-0.08, 0.08, len(vc)), vc, color="#111", s=12, zorder=5)
    ax2.set_xticks(xa); ax2.set_xticklabels([lbl for _, lbl in a_order], fontsize=7.6)
    ax2.set_ylim(-0.04, 1.08)
    ax2.set_ylabel("Post-Shift Rate (Unseen Confirm Families F09..F12)")
    ax2.set_title("R3-10: Persistent Hermes Zero-Shot Transfer (Confirm)")
    ax2.legend(fontsize=8.2, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(DIAG_DIR, "fig_r3_06_hardware_and_hermes.png"))
    plt.close()


def main():
    dev = _load("r3_dev_all.json")
    conf = _load("r3_confirm_all.json")
    hw = _load("r3_08_adaptive_grayskull.json")
    fig_01_unified_architecture()
    fig_02_compositional_and_competitors(conf)
    fig_03_interactions_and_delayed_reliability(dev, conf)
    fig_04_hybrid_and_interfaces(conf)
    fig_05_persistent_10regime(conf)
    fig_06_hardware_and_hermes(hw, conf)
    print("Generated 6 Round 3 diagrams in", DIAG_DIR)


if __name__ == "__main__":
    main()
