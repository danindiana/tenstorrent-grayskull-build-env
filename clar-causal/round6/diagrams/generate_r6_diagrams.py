"""CLAR-Causal Round 6 — Publication-Grade Empirical Diagram Generator.

Generates 6 high-DPI figures directly from the untouched confirmation JSONs:
  1. fig_r6_01_paired_help_harm_matrix.png       — R6-01 10-condition Help vs Harm & Cognitive Interference
  2. fig_r6_02_selective_silence_pareto.png      — R6-02/09 12 Gating Policies: Completion vs Harm vs Tokens
  3. fig_r6_03_encoding_budgets_and_timing.png   — R6-03 10 Formats + Token Budget Pareto + 8 Timing Points
  4. fig_r6_04_recipient_transfer_and_retrieval.png — R6-05 4x4 Cross-Recipient Matrix + R6-04 Retrieval Policies
  5. fig_r6_05_cooperation_meta_persistent.png   — R6-06 Non-FastICA Cooperation + Bounded Meta + R6-10 Persistent
  6. fig_r6_06_behavioral_numerical_fidelity.png — R6-07 Live Grayskull Speedup vs Behavioral Decision Regret
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROUND6_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROUND6_DIR / "results"
DIAG_DIR = ROUND6_DIR / "diagrams"


def generate_all(split: str = "confirm") -> None:
    suite_path = RESULTS_DIR / f"r6_suite_{split}.json"
    hw_path = RESULTS_DIR / f"r6_07_behavioral_fidelity_{split}.json"
    suite = json.loads(suite_path.read_text())
    hw = json.loads(hw_path.read_text())

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # -------------------------------------------------------------------------
    # Fig 1: R6-01 Paired Help vs Harm Matrix (10 Conditions A..J)
    # -------------------------------------------------------------------------
    r01 = suite["R6-01_paired_interventions"]
    labels = list(r01.keys())
    p_help = [r01[k]["p_help"] * 100.0 for k in labels]
    p_harm = [-r01[k]["p_harm"] * 100.0 for k in labels]
    delta = [r01[k]["delta_p"] * 100.0 for k in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    y = np.arange(len(labels))
    ax1.barh(y, p_help, color="#2a9d8f", label="Helped p_help (%)")
    ax1.barh(y, p_harm, color="#e76f51", label="Harmed -p_harm (%)")
    ax1.axvline(0, color="black", lw=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("Paired Rate (% of tasks)")
    ax1.set_title(f"R6-01: Paired Help vs Harm ({split}, n={suite['n_eval_tasks']})")
    ax1.legend(loc="lower right")
    ax1.invert_yaxis()

    colors = ["#264653" if d >= 0 else "#d62828" for d in delta]
    ax2.barh(y, delta, color=colors)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in labels])
    ax2.set_xlabel("Net Paired Lift delta_p = p_help - p_harm (%)")
    ax2.set_title("Net Completion Lift vs Unmodified Baseline")
    ax2.invert_yaxis()
    for i, d in enumerate(delta):
        ax2.text(d + (0.6 if d >= 0 else -0.6), i, f"{d:+.1f}%", va="center", ha="left" if d >= 0 else "right", fontsize=8)
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "fig_r6_01_paired_help_harm_matrix.png", dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 2: R6-02 Selective Silence Pareto (Completion vs Harm vs Tokens)
    # -------------------------------------------------------------------------
    r02 = suite["R6-02_selective_silence"]
    p_names = list(r02.keys())
    comp = [r02[k]["cond_completion_rate"] * 100.0 for k in p_names]
    harm = [r02[k]["p_harm"] * 100.0 for k in p_names]
    toks = [r02[k]["total_tokens"] / max(1, r02[k]["n_tasks"]) for k in p_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for i, k in enumerate(p_names):
        mk = "*" if r02[k].get("is_privileged_oracle_bound") else ("s" if "clar" in k else "o")
        c = "#e63946" if r02[k].get("is_privileged_oracle_bound") else ("#2a9d8f" if "clar" in k else "#457b9d")
        ax1.scatter(toks[i], comp[i], s=90, marker=mk, color=c)
        ax1.annotate(k, (toks[i], comp[i]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    ax1.set_xlabel("Mean Total Tokens / Task (incl. extra turns)")
    ax1.set_ylabel("Verified Completion Rate (%)")
    ax1.set_title("R6-02: Completion vs Full Token Cost Frontier")

    y2 = np.arange(len(p_names))
    ax2.barh(y2, [r02[k]["harm_penalized_utility"] for k in p_names], color=["#e63946" if "oracle" in k else ("#2a9d8f" if "clar" in k else "#457b9d") for k in p_names])
    ax2.set_yticks(y2)
    ax2.set_yticklabels(p_names)
    ax2.set_xlabel("Harm-Penalized Utility (p_help - 2*p_harm - tok_pen)")
    ax2.set_title("R6-02: Harm-Penalized Utility Across Gating Policies")
    ax2.invert_yaxis()
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "fig_r6_02_selective_silence_pareto.png", dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 3: R6-03 10 Formats + Budget Compression + 8 Timing Points
    # -------------------------------------------------------------------------
    r03 = suite["R6-03_encoding_and_timing"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    fmts = list(r03["formats"].keys())
    f_dp = [r03["formats"][f]["delta_p"] * 100.0 for f in fmts]
    f_tok = [r03["formats"][f]["mean_advisor_tokens_measured"] for f in fmts]
    axes[0].barh(np.arange(len(fmts)), f_dp, color="#2a9d8f")
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_yticks(np.arange(len(fmts)))
    axes[0].set_yticklabels(fmts, fontsize=8)
    axes[0].set_xlabel("Net Paired Lift delta_p (%)")
    axes[0].set_title("10 Audited Equivalent Formats")
    axes[0].invert_yaxis()

    buds = [int(b) for b in r03["token_budgets"].keys()]
    b_dp = [r03["token_budgets"][str(b)]["delta_p"] * 100.0 for b in buds]
    b_mtok = [r03["token_budgets"][str(b)]["mean_advisor_tokens_measured"] for b in buds]
    axes[1].plot(b_mtok, b_dp, marker="o", lw=2, color="#1d3557")
    for bt, mt, dp in zip(buds, b_mtok, b_dp):
        axes[1].annotate(f"B={bt}", (mt, dp), fontsize=8, xytext=(4, 4), textcoords="offset points")
    axes[1].axhline(0, color="black", lw=0.8, ls="--")
    axes[1].set_xlabel("Measured Mean Advisor Tokens (Ollama API)")
    axes[1].set_ylabel("Net Paired Lift delta_p (%)")
    axes[1].set_title("Token Budget Compression Frontier")

    tms = list(r03["timing_points"].keys())
    t_help = [r03["timing_points"][t]["p_help"] * 100.0 for t in tms]
    t_harm = [-r03["timing_points"][t]["p_harm"] * 100.0 for t in tms]
    axes[2].barh(np.arange(len(tms)), t_help, color="#2a9d8f", label="p_help")
    axes[2].barh(np.arange(len(tms)), t_harm, color="#e76f51", label="-p_harm")
    axes[2].axvline(0, color="black", lw=0.8)
    axes[2].set_yticks(np.arange(len(tms)))
    axes[2].set_yticklabels(tms, fontsize=8)
    axes[2].set_xlabel("Paired Rate (%)")
    axes[2].set_title("8 Intervention Timing Points")
    axes[2].legend(fontsize=8)
    axes[2].invert_yaxis()

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "fig_r6_03_encoding_budgets_and_timing.png", dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 4: R6-05 Cross-Recipient 4x4 Transfer Matrix + R6-04 Retrieval
    # -------------------------------------------------------------------------
    r05 = suite["R6-05_multi_recipient_transfer"]
    r04 = suite["R6-04_historical_vs_comm_value"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    models = r05["models"]
    short_m = [m.split(":")[0] + ":" + m.split(":")[1].split("-")[0] for m in models]
    mat = np.array([[r05["transfer_matrix_harm_penalized_utility"][s][d] for d in models] for s in models])
    im = ax1.imshow(mat, cmap="RdYlGn", vmin=-0.25, vmax=0.35)
    ax1.set_xticks(range(len(models)))
    ax1.set_yticks(range(len(models)))
    ax1.set_xticklabels(short_m, rotation=25, ha="right", fontsize=8)
    ax1.set_yticklabels(short_m, fontsize=8)
    ax1.set_xlabel("Target Recipient m_j")
    ax1.set_ylabel("Source Policy Recipient m_i")
    ax1.set_title("R6-05: Cross-Recipient Transfer T_{m_i -> m_j}")
    for i in range(len(models)):
        for j in range(len(models)):
            ax1.text(j, i, f"{mat[i,j]:+.3f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax1, shrink=0.8)

    r_pols = list(r04["retrieval_policies"].keys())
    r_dp = [r04["retrieval_policies"][p]["delta_p"] * 100.0 for p in r_pols]
    r_hm = [r04["retrieval_policies"][p]["p_harm"] * 100.0 for p in r_pols]
    x4 = np.arange(len(r_pols))
    ax2.barh(x4 - 0.18, r_dp, height=0.35, color="#2a9d8f", label="delta_p (%)")
    ax2.barh(x4 + 0.18, r_hm, height=0.35, color="#e76f51", label="p_harm (%)")
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_yticks(x4)
    ax2.set_yticklabels(r_pols, fontsize=8)
    ax2.set_xlabel("Rate (%)")
    ax2.set_title(f"R6-04: Retrieval Policies (corr C_hist vs V_comm = {r04['corr_c_historical_vs_v_comm']:.2f})")
    ax2.legend()
    ax2.invert_yaxis()
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "fig_r6_04_recipient_transfer_and_retrieval.png", dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 5: R6-06 Non-FastICA Cooperation + Bounded Meta + R6-10 Persistent
    # -------------------------------------------------------------------------
    coop = suite["R6-06_generalized_cooperation"]
    meta = suite["R6-06_bounded_meta_learning"]
    r10 = suite["R6-10_persistent_learning"]["controls"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel A: Non-FastICA Synergy
    ma = coop["mechanism_a_retrieval_regime_alignment"]
    mb = coop["mechanism_b_precond_nonlinear_residual"]
    x_c = np.arange(2)
    axes[0].bar(x_c - 0.22, [ma["T_without_enabler_mean"], mb["T_without_enabler_mean"]], width=0.22, color="#e76f51", label="T without enabler")
    axes[0].bar(x_c, [ma["T_with_enabler_mean"], mb["T_with_enabler_mean"]], width=0.22, color="#2a9d8f", label="T with enabler")
    axes[0].bar(x_c + 0.22, [ma["I_synergy_mean"], mb["I_synergy_mean"]], width=0.22, color="#1d3557", label="Nonadditive Synergy I")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(x_c)
    axes[0].set_xticklabels(["Mech A:\nRetrieval+Align", "Mech B:\nPrecond+Nonlin"])
    axes[0].set_title("R6-06: Non-FastICA Higher-Order Cooperation")
    axes[0].legend(fontsize=7.5)

    # Panel B: Bounded Meta vs Conventional
    m_keys = list(meta["summary"].keys())
    m_u = [meta["summary"][k]["mean_utility"] for k in m_keys]
    m_ops = [meta["summary"][k]["total_lifecycle_ops"] / 1e3 for k in m_keys]
    axes[1].barh(np.arange(len(m_keys)), m_u, color=["#2a9d8f" if "meta" in k else "#457b9d" for k in m_keys])
    axes[1].set_yticks(np.arange(len(m_keys)))
    axes[1].set_yticklabels(m_keys, fontsize=8)
    axes[1].set_xlabel("Mean Utility (Lifecycle-Matched)")
    axes[1].set_title("R6-06: Bounded Advisory Meta vs Conventional")
    for i, (u_v, op_v) in enumerate(zip(m_u, m_ops)):
        axes[1].text(u_v + 0.005, i, f"{u_v:.3f} ({op_v:.0f}k ops)", va="center", fontsize=7.5)
    axes[1].set_xlim(min(m_u) - 0.05, max(m_u) + 0.14)
    axes[1].invert_yaxis()

    # Panel C: R6-10 Persistent Learning Early vs Late
    c_keys = list(r10.keys())
    early = [r10[k]["early_half_delta_p"] * 100.0 for k in c_keys]
    late = [r10[k]["late_half_delta_p"] * 100.0 for k in c_keys]
    y10 = np.arange(len(c_keys))
    axes[2].barh(y10 - 0.18, early, height=0.35, color="#a8dadc", label="Early half delta_p")
    axes[2].barh(y10 + 0.18, late, height=0.35, color="#1d3557", label="Late half delta_p")
    axes[2].axvline(0, color="black", lw=0.8)
    axes[2].set_yticks(y10)
    axes[2].set_yticklabels([k.split("_", 1)[0] + "_" + k.split("_", 1)[1][:14] for k in c_keys], fontsize=7.5)
    axes[2].set_xlabel("Net Lift delta_p (%)")
    axes[2].set_title("R6-10: Persistent Controls (Early vs Late)")
    axes[2].legend(fontsize=7.5)
    axes[2].invert_yaxis()

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "fig_r6_05_cooperation_meta_persistent.png", dpi=180)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Fig 6: R6-07 Live Grayskull Behavioral Numerical Fidelity
    # -------------------------------------------------------------------------
    dims = [512, 1024, 2048, 3072]
    sp_c = [hw["dims"][str(d)]["speedup_class_c_vs_cpu_fp32"] for d in dims]
    sp_b = [hw["dims"][str(d)]["speedup_class_b_mixed_vs_cpu_fp32"] for d in dims]
    reg_c = [hw["dims"][str(d)]["fidelity_e150_class_c"]["mean_decision_regret"] for d in dims]
    flips = [hw["dims"][str(d)]["fidelity_e150_class_c"]["argmax_disagreement_rate"] * 100.0 for d in dims]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    x_d = np.arange(len(dims))
    ax1.bar(x_d - 0.18, sp_c, width=0.35, color="#2a9d8f", label="Class C Resident e150 (BF16/HiFi4)")
    ax1.bar(x_d + 0.18, sp_b, width=0.35, color="#e76f51", label="Class B Selective Rerank")
    ax1.axhline(1.0, color="black", ls="--", lw=1.0, label="CPU FP32 Baseline (1.0x)")
    ax1.axhline(1.5, color="#264653", ls=":", lw=1.0, label="Preregistered 1.5x Bar")
    ax1.set_xticks(x_d)
    ax1.set_xticklabels([f"D={d}" for d in dims])
    ax1.set_ylabel("E2E Speedup vs Optimized CPU FP32")
    ax1.set_title("R6-07: Live Tenstorrent Grayskull e150 Speedup")
    ax1.legend(fontsize=8)

    ax2_t = ax2.twinx()
    l1 = ax2.bar(x_d - 0.18, reg_c, width=0.35, color="#1d3557", label="External Decision Regret D_regret")
    ax2.axhline(0.015, color="#d62828", ls="--", lw=1.2, label="Preregistered Regret Tol (0.015)")
    l2 = ax2_t.plot(x_d + 0.18, flips, color="#f4a261", marker="s", lw=2, label="Argmax Flip Rate (%)")
    ax2.set_xticks(x_d)
    ax2.set_xticklabels([f"D={d}" for d in dims])
    ax2.set_ylabel("Mean External Decision Regret (0..1)")
    ax2_t.set_ylabel("Raw Argmax Flip Rate (%)")
    ax2.set_title("Numerical Argmax Flips vs Actual Behavioral Regret")
    ax2.legend(loc="upper left", fontsize=7.5)
    ax2_t.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "fig_r6_06_behavioral_numerical_fidelity.png", dpi=180)
    plt.close(fig)
    print(f"Generated all 6 Round 6 figures in {DIAG_DIR}")


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "confirm"
    generate_all(sp)
