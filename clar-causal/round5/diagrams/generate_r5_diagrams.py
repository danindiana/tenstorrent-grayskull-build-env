"""CLAR-Causal Round 5 — Generate 6 Publication-Grade Empirical Diagrams from Confirmation JSONs.

Figures generated (all strictly from `results/r5_suite_confirm.json` and `results/r5_08_resident_grayskull.json`):
  1. `fig_r5_01_cooperation_synergy.png`: Higher-order synergy I_{M0,M2->M3}, negative transfer
     without M0, and context-gated communication vs controls (n=20).
  2. `fig_r5_02_retrospective_n60_reliability.png`: n=60 per-seed MAE strip + boxplot across all
     5 adversarial regimes + Clopper-Pearson 95% UB & ambiguous entropy ratio.
  3. `fig_r5_03_minimal_pareto_and_meta_isolation.png`: 2-panel (Left: CLAR-Minimal FLOP vs MAE
     Pareto across 7 architectures; Right: R5-04 Factorial Isolation A..H MAE with CI).
  4. `fig_r5_04_compute_matched_lifecycle_and_transplant.png`: 2-panel (Left: R5-05 lifecycle
     MAE vs Total FLOPs across N=1..40; Right: R5-06 4x4 Meta-Policy Transplant Matrix T_ij).
  5. `fig_r5_05_live_llm_hermes_and_operators.png`: 2-panel (Left: R5-07 Typed Operator
     Composition overall vs unseen family; Right: R5-09/R5-10 Live Ollama qwen3:4b-q4_K_M
     completion rate & exact token billing).
  6. `fig_r5_06_grayskull_resident_hardware.png`: 2-panel live Grayskull e150+e75 (Left: latency
     vs CPU FP32/FP64 across D=512..3072 showing raw vs strict-0% rerank frontier; Right:
     measured loaded board wattage & energy mJ/op).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROUND5_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROUND5_DIR / "results"
DIAG_DIR = ROUND5_DIR / "diagrams"


def generate_all_diagrams() -> list[str]:
    cfm = json.loads((RESULTS_DIR / "r5_suite_confirm.json").read_text(encoding="utf-8"))
    hw = json.loads((RESULTS_DIR / "r5_08_resident_grayskull.json").read_text(encoding="utf-8"))
    out_files: list[str] = []

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.28})

    # --- FIG 1: R5-01 Higher-Order Cooperation ---
    r1 = cfm["R5-01"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    terms = ["T(M2->M3 | ∅)", "T(M2->M3 | M0)", "Synergy I(M0,M2->M3)"]
    vals = [
        r1["T_M2_to_M3_given_empty"]["mean"],
        r1["T_M2_to_M3_given_M0"]["mean"],
        r1["I_M0_M2_to_M3_synergy"]["mean"],
    ]
    stds = [
        r1["T_M2_to_M3_given_empty"]["std"],
        r1["T_M2_to_M3_given_M0"]["std"],
        r1["I_M0_M2_to_M3_synergy"]["std"],
    ]
    colors = ["#c0392b", "#2980b9", "#27ae60"]
    ax1.bar(terms, vals, yerr=stds, capsize=5, color=colors, edgecolor="black", alpha=0.88)
    ax1.axhline(0.0, color="black", linewidth=0.9)
    ax1.set_ylabel("Behavioral Score Change (-MAE, higher better)")
    ax1.set_title("R5-01: Nonadditive Cooperative Interaction (Blind M0, n=20)")

    pol_order = [
        ("isolated", "Isolated"),
        ("fixed_m2_without_m0", "M2 No-M0"),
        ("shuffled_messages", "Shuffled"),
        ("delayed_messages", "Delayed"),
        ("fully_connected", "Full Conn."),
        ("context_gated_pi_comm", "Context-Gated"),
        ("oracle_comm", "Oracle"),
    ]
    p_means = [r1["policies_score"][k]["mean"] for k, _ in pol_order]
    p_stds = [r1["policies_score"][k]["std"] for k, _ in pol_order]
    p_labels = [lbl for _, lbl in pol_order]
    p_cols = ["#7f8c8d", "#c0392b", "#d35400", "#e67e22", "#3498db", "#27ae60", "#2c3e50"]
    ax2.barh(p_labels, p_means, xerr=p_stds, capsize=4, color=p_cols, edgecolor="black", alpha=0.88)
    ax2.set_xlabel("Net Behavioral Score (-MAE - c_comm)")
    ax2.set_title("R5-01: Context-Gated π_comm vs Controls (n=20)")
    fig.tight_layout()
    f1 = DIAG_DIR / "fig_r5_01_cooperation_synergy.png"
    fig.savefig(f1, dpi=160)
    plt.close(fig)
    out_files.append(f1.name)

    # --- FIG 2: R5-02 n=60 Retrospective Reliability ---
    r2 = cfm["R5-02"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [2.2, 1.0]})
    regimes = ["equal_norm", "low_norm_signal", "rotated_reflected", "ill_conditioned", "nonlinear_obs"]
    reg_labels = ["Equal-Norm", "Low-Norm\n(0.35x)", "Rotated/\nReflected", "Ill-Cond.\n(κ=10)", "Nonlinear\n(tanh)"]
    rng_j = np.random.default_rng(42)
    data_lists = [list(r2["identifiable_regimes"][rg]["seed_maes"].values()) for rg in regimes]
    ax1.boxplot(data_lists, positions=range(len(regimes)), widths=0.45, showfliers=False)
    for i, dl in enumerate(data_lists):
        xj = i + rng_j.uniform(-0.14, 0.14, size=len(dl))
        ax1.scatter(xj, dl, s=14, alpha=0.65, color="#1f77b4", zorder=3)
    ax1.axhline(0.35, color="#c0392b", linestyle="--", linewidth=1.2, label="Failure Threshold (0.35)")
    ax1.axhline(0.15, color="#27ae60", linestyle=":", linewidth=1.2, label="Primary Mean Target (0.15)")
    ax1.set_xticks(range(len(regimes)))
    ax1.set_xticklabels(reg_labels)
    ax1.set_ylabel("Test MAE (lower better)")
    cp_ub = r2["primary_equal_norm_cp95_ub"]
    n_s = r2["n_seeds"]
    eq_f = r2["primary_equal_norm_failures"]
    ax1.set_title(f"R5-02: Per-Seed MAE Across 5 Adversarial Regimes (n={n_s}; eq fail={eq_f}/{n_s}, CP95 UB={cp_ub:.4f})")
    ax1.legend(loc="upper right", fontsize=8.5)

    amb = r2["ambiguous_nonidentifiable"]
    id_ent = float(np.mean([r2["identifiable_regimes"][rg]["entropy_mean"] for rg in regimes]))
    id_abs = float(np.mean([r2["identifiable_regimes"][rg]["abstain_rate_mean"] for rg in regimes]))
    x_pos = np.arange(2)
    ax2.bar(x_pos - 0.18, [id_ent, amb["entropy_mean"]], width=0.34, label="Posterior Entropy", color="#2980b9", edgecolor="black")
    ax2.bar(x_pos + 0.18, [id_abs, amb["abstain_rate_mean"]], width=0.34, label="Abstain Rate", color="#e67e22", edgecolor="black")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["Identifiable\n(5 regimes)", "Ambiguous\n(Non-ID)"])
    ax2.set_title(f"Uncertainty Preservation\n(Entropy Ratio = {amb['entropy_ratio_vs_identifiable']:.2f}x)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    f2 = DIAG_DIR / "fig_r5_02_retrospective_n60_reliability.png"
    fig.savefig(f2, dpi=160)
    plt.close(fig)
    out_files.append(f2.name)

    # --- FIG 3: R5-03 Minimal Pareto + R5-04 Factorial Isolation ---
    r3 = cfm["R5-03"]
    r4 = cfm["R5-04"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    arch_map = [
        ("classical_only", "Classical RLS", "#7f8c8d"),
        ("minimal_hybrid_no_ledger", "Minimal No-Ledg", "#95a5a6"),
        ("clar_minimal", "CLAR-Minimal", "#27ae60"),
        ("reservoir_hybrid", "Reservoir-64", "#e67e22"),
        ("r3_proxy_reservoir_96", "R3 Proxy (Res-96)", "#c0392b"),
        ("r4_proxy_modular_48", "R4 Proxy (Mod-48)", "#8e44ad"),
        ("modular_neural", "Modular NN-64", "#2980b9"),
    ]
    for key, lbl, col in arch_map:
        a = r3["architectures"][key]
        fl = a["mean_flops"]
        m = a["mae"]["mean"]
        s = a["mae"]["std"]
        ax1.errorbar(fl, m, yerr=s, fmt="o", markersize=8 if key == "clar_minimal" else 6, color=col, capsize=4, label=lbl)
        ax1.annotate(lbl, (fl, m), textcoords="offset points", xytext=(5, 4), fontsize=7.8)
    ax1.set_xscale("log")
    ax1.set_xlabel("Total Compute FLOPs (log scale)")
    ax1.set_ylabel("Nonstationary Nonlinear MAE (lower better)")
    red_x = r3["flop_reduction_clar_minimal_vs_modular_neural"]
    ax1.set_title(f"R5-03: 7-Arch Pareto (CLAR-Minimal {red_x:.0f}x fewer FLOPs vs NN)")

    conds = ["A", "B", "C", "D", "E", "F", "G", "H"]
    c_lbls = ["A\n(θ0,ψ0)", "B\n(θtr,ψ0)", "C\n(θ0,ψtr)", "D\n(θtr,ψtr)", "E\nTuned", "F\nMism.", "G\nReset", "H\nHedge"]
    c_means = [r4["conditions_mae"][c]["mean"] for c in conds]
    c_stds = [r4["conditions_mae"][c]["std"] for c in conds]
    c_cols = ["#7f8c8d", "#e67e22", "#27ae60", "#16a085", "#2980b9", "#c0392b", "#7f8c8d", "#8e44ad"]
    ax2.bar(c_lbls, c_means, yerr=c_stds, capsize=4, color=c_cols, edgecolor="black", alpha=0.88)
    ax2.set_ylabel("Unseen Rotated Task MAE (lower better)")
    ax2.set_title("R5-04: 8-Condition Factorial Isolation (n=20)")
    fig.tight_layout()
    f3 = DIAG_DIR / "fig_r5_03_minimal_pareto_and_meta_isolation.png"
    fig.savefig(f3, dpi=160)
    plt.close(fig)
    out_files.append(f3.name)

    # --- FIG 4: R5-05 Compute-Matched Lifecycle + R5-06 Transplant Matrix ---
    r5 = cfm["R5-05"]
    r6 = cfm["R5-06"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    horizons = [1, 2, 5, 10, 20, 40]
    m_styles = [
        ("default_frozen", "Default Frozen", "#7f8c8d", "--"),
        ("strong_tuned_frozen", "Strong Tuned (Billed)", "#2980b9", "-."),
        ("contextual_bandit", "Contextual Bandit (0.94x)", "#16a085", "-"),
        ("multistart_portfolio_matched", "Matched Portfolio (~3x)", "#e67e22", "-"),
        ("clar_level_iii_meta", "CLAR Level-III (Billed)", "#c0392b", "-"),
    ]
    for mkey, mlbl, mcol, mls in m_styles:
        xs = [r5["horizon_curves"][mkey][str(h)]["mean_total_flops"] / 1e6 for h in horizons]
        ys = [r5["horizon_curves"][mkey][str(h)]["mean_mae"] for h in horizons]
        ax1.plot(xs, ys, marker="o", color=mcol, linestyle=mls, linewidth=2.0, label=mlbl)
    ax1.set_xlabel("Total Cumulative Lifecycle FLOPs (Millions, incl. C_meta)")
    ax1.set_ylabel("Cumulative Mean MAE (lower better)")
    ax1.set_title("R5-05: Compute-Matched Lifecycle Efficiency (N=1..40, n=20)")
    ax1.legend(fontsize=8)

    doms = r6["domains"]
    short_doms = ["D0:Rapid", "D1:ModNL", "D2:Noisy", "D3:Rot12D"]
    mat = np.array([[r6["transplant_matrix_mae_reduction"][di][dj] for dj in doms] for di in doms])
    im = ax2.imshow(mat, cmap="RdYlGn", vmin=-0.04, vmax=0.06)
    ax2.set_xticks(range(len(doms)))
    ax2.set_yticks(range(len(doms)))
    ax2.set_xticklabels(short_doms, rotation=20)
    ax2.set_yticklabels(short_doms)
    for i in range(len(doms)):
        for j in range(len(doms)):
            ax2.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=8.5, color="black")
    ax2.set_xlabel("Destination Domain (Fresh θ0, E∅, O0)")
    ax2.set_ylabel("Source Meta-Policy ψ_i")
    ax2.set_title("R5-06: Meta-Policy Transplant Matrix T_ij (+MAE Red.)")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    f4 = DIAG_DIR / "fig_r5_04_compute_matched_lifecycle_and_transplant.png"
    fig.savefig(f4, dpi=160)
    plt.close(fig)
    out_files.append(f4.name)

    # --- FIG 5: R5-07 Operator Composition + R5-09/10 Live Ollama LLM ---
    r7 = cfm["R5-07"]
    r9 = cfm["R5-09-10"]["r5_09_advisors"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    m7 = [
        ("fixed_default", "Fixed"),
        ("bandit_online", "Bandit"),
        ("random_valid_b2", "Rand-B2"),
        ("learned_composer_b2", "Learned-B2"),
        ("beam_b2", "Beam-B2"),
        ("enumerative_all", "Enum-All"),
        ("oracle_best", "Oracle"),
    ]
    x7 = np.arange(len(m7))
    ov_m = [r7["methods_mae"][k]["overall"]["mean"] for k, _ in m7]
    un_m = [r7["methods_mae"][k]["unseen_compositional_family"]["mean"] for k, _ in m7]
    ax1.bar(x7 - 0.18, ov_m, width=0.35, label="All Test Families", color="#2980b9", edgecolor="black")
    ax1.bar(x7 + 0.18, un_m, width=0.35, label="Unseen Combo Family", color="#e67e22", edgecolor="black")
    ax1.set_xticks(x7)
    ax1.set_xticklabels([lbl for _, lbl in m7], rotation=20)
    ax1.set_ylabel("Test MAE (lower better)")
    ax1.set_title("R5-07: Typed Operator Composition (n=20)")
    ax1.legend(fontsize=8.5)

    m9 = [
        ("unmodified_llm", "Unmod.\nLLM"),
        ("exact_ledger_advisor", "Exact\nLedger"),
        ("semantic_rag_advisor", "Semantic\nRAG"),
        ("handwritten_rule_advisor", "Static\nRule"),
        ("clar_frozen", "CLAR\nFrozen"),
        ("clar_minimal_adaptive", "CLAR\nMinimal"),
    ]
    comp_rates = [100.0 * r9[k]["completion_rate"] for k, _ in m9]
    tok_k = [r9[k]["total_tokens"] / 1000.0 for k, _ in m9]
    x9 = np.arange(len(m9))
    bars = ax2.bar(x9, comp_rates, color=["#7f8c8d", "#c0392b", "#e67e22", "#8e44ad", "#2980b9", "#27ae60"], edgecolor="black", alpha=0.88)
    for b, tk in zip(bars, tok_k):
        ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.5, f"{tk:.2f}k tok", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x9)
    ax2.set_xticklabels([lbl for _, lbl in m9])
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Verified Task Completion (%)")
    ax2.set_title("R5-09: Live Frozen Ollama qwen3:4b (18 Confirm Tasks)")
    fig.tight_layout()
    f5 = DIAG_DIR / "fig_r5_05_live_llm_hermes_and_operators.png"
    fig.savefig(f5, dpi=160)
    plt.close(fig)
    out_files.append(f5.name)

    # --- FIG 6: R5-08 Live Grayskull Resident Hardware ---
    dims_s = ["512", "1024", "2048", "3072"]
    dims_i = [int(d) for d in dims_s]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    ax1.plot(dims_i, [hw["dims"][d]["cpu_fp32_ms"] for d in dims_s], "o-", label="CPU FP32 (BLAS)", color="#2980b9", linewidth=2)
    ax1.plot(dims_i, [hw["dims"][d]["cpu_fp64_ms"] for d in dims_s], "s--", label="CPU FP64 (Ref)", color="#7f8c8d", linewidth=1.8)
    ax1.plot(dims_i, [hw["dims"][d]["readback_nonresident_device_ms"] for d in dims_s], "^-.", label="e150 Non-Resident Readback", color="#e67e22", linewidth=1.8)
    ax1.plot(dims_i, [hw["dims"][d]["resident_raw_e2e_ms"] for d in dims_s], "D-", label="e150 Resident HiFi4 (Raw E2E)", color="#27ae60", linewidth=2.2)
    ax1.plot(dims_i, [hw["dims"][d]["resident_strict_0pct_rerank_e2e_ms"] for d in dims_s], "x:", label="e150 + Strict 0% FP64 Rerank", color="#c0392b", linewidth=2.0)
    ax1.set_xlabel("Hidden Dimension D (4 Layers, B=128)")
    ax1.set_ylabel("End-to-End Latency (ms, lower better)")
    ax1.set_title("R5-08: Live Grayskull e150 Latency vs Precision Frontier")
    ax1.legend(fontsize=7.8)

    loaded_w = [hw["dims"][d]["loaded_e150_power_w"] for d in dims_s]
    e_raw = [hw["dims"][d]["energy_mJ_per_op_raw"] for d in dims_s]
    x_hw = np.arange(len(dims_s))
    ax2_r = ax2.twinx()
    b1 = ax2.bar(x_hw - 0.18, loaded_w, width=0.35, color="#e67e22", edgecolor="black", label="Measured Loaded Power (W)")
    b2 = ax2_r.bar(x_hw + 0.18, e_raw, width=0.35, color="#2980b9", edgecolor="black", label="Raw E2E Energy (mJ/op)")
    ax2.set_xticks(x_hw)
    ax2.set_xticklabels([f"D={d}" for d in dims_s])
    ax2.set_ylabel("Live tt-smi Loaded Power (W)", color="#d35400")
    ax2_r.set_ylabel("Energy per 4-Layer Op (mJ)", color="#2980b9")
    ax2.set_title("R5-08: Measured Loaded e150 Power & Energy (Idle=16W)")
    ax2.grid(False)
    lines_l = [b1, b2]
    ax2.legend(lines_l, [l.get_label() for l in lines_l], loc="upper left", fontsize=8)
    fig.tight_layout()
    f6 = DIAG_DIR / "fig_r5_06_grayskull_resident_hardware.png"
    fig.savefig(f6, dpi=160)
    plt.close(fig)
    out_files.append(f6.name)

    return out_files


if __name__ == "__main__":
    print("Generated diagrams:", generate_all_diagrams())
