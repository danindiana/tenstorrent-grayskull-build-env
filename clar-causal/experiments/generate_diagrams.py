"""Generate CLAR-Causal publication-grade diagnostic plots and architecture diagrams
into clar-causal/diagrams/ from verified confirmation & hardware JSON files."""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DIAG = ROOT / "diagrams"
DIAG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "text.color": "#e6edf3",
    "grid.color": "#21262d",
    "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d",
    "font.size": 10,
})


def plot_01_causal_vs_predictive() -> None:
    clar = json.loads((RES / "stage_d_clar_confirm.json").read_text())["experiments"]
    base = json.loads((RES / "stage_c_baselines_confirm.json").read_text())["results"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Panel A: CC-03 Confounded Credit (True = -1.0)
    ax = axes[0]
    names = ["ObsCGM", "RUDDER\n(Pooled)", "EventLog\n(Pooled)", "IntCGM", "CLAR\n(Confirm)"]
    vals = [
        base["CC-03_Confounded"]["B13_ObsCGM"]["credit_mean"],
        base["CC-03_Confounded"]["B06_RUDDER_Pooled"]["credit_mean"],
        base["CC-03_Confounded"]["B12_EventLog_Pooled"]["credit_mean"],
        base["CC-03_Confounded"]["B14_IntCGM"]["credit_mean"],
        clar["CC-03"]["confounded_credit_mean"],
    ]
    colors = ["#f85149", "#f85149", "#f85149", "#58a6ff", "#3fb950"]
    ax.bar(names, vals, color=colors, edgecolor="#e6edf3", linewidth=0.6)
    ax.axhline(-1.0, color="#d29922", linestyle="--", linewidth=1.8, label="Ground Truth (-1.0)")
    ax.axhline(0.0, color="#8b949e", linewidth=0.8)
    ax.set_title("CC-03: Latent Confounding (Simpson Reversal)")
    ax.set_ylabel("Estimated Causal Credit C(1, 0)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.4)

    # Panel B: CC-06 Spurious Predictor OOD Reversal MSE
    ax = axes[1]
    names_b = ["RUDDER\n(Predictive)", "MLP\n(Pooled)", "IntCGM", "CLAR\n(Confirm)"]
    vals_b = [
        base["CC-06_Spurious"]["B06_RUDDER"]["ood_mse"],
        base["CC-06_Spurious"]["B10_NeuralMLP_Pooled"]["ood_mse"],
        base["CC-06_Spurious"]["B14_IntCGM"]["ood_mse"],
        clar["CC-06"]["ood_mse"],
    ]
    ax.bar(names_b, vals_b, color=["#f85149", "#d29922", "#58a6ff", "#3fb950"], edgecolor="#e6edf3", linewidth=0.6)
    ax.axhline(0.26, color="#d29922", linestyle="--", linewidth=1.6, label="Bayes Noise Floor (0.26)")
    ax.set_title("CC-06: Spurious Predictor OOD Reversal")
    ax.set_ylabel("OOD Outcome MSE (lower is better)")
    ax.set_yscale("log")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.4)

    # Panel C: CC-02 Delayed Credit (d=32 distractors, 20s)
    ax = axes[2]
    names_c = ["TD(0.85)", "FixedRes", "GRU\n(BPTT)", "RUDDER", "EventLog\nO(T*D)", "CLAR\nFixed Mem"]
    vals_c = [
        base["CC-02_d32_20s"]["B04_TDLambda_085"]["t0_mae_mean"],
        base["CC-02_d32_20s"]["B08_FixedRes"]["t0_mae_mean"],
        base["CC-02_d32_20s"]["B10_GRU_BPTT"]["t0_mae_mean"],
        base["CC-02_d32_20s"]["B06_RUDDER"]["t0_mae_mean"],
        base["CC-02_d32_20s"]["B12_EventLog_FullHistory"]["t0_mae_mean"],
        clar["CC-02"]["d32_20s_t0_mae"],
    ]
    ax.bar(names_c, vals_c, color=["#f85149", "#f85149", "#f85149", "#f85149", "#58a6ff", "#3fb950"], edgecolor="#e6edf3", linewidth=0.6)
    ax.set_title("CC-02: Delayed Credit (32 Distractors, 20 s)")
    ax.set_ylabel("Step-0 Counterfactual Credit MAE")
    ax.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    plt.savefig(DIAG / "01_causal_vs_predictive_confirm.png", dpi=160)
    plt.close()


def plot_02_geometry_and_local_learning() -> None:
    clar = json.loads((RES / "stage_d_clar_confirm.json").read_text())["experiments"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: CC-08 Causal Abstraction Discrepancy vs Obs MSE
    ax = axes[0]
    g_order = ["G1_Fixed", "G8_UnconstrainedMLP", "G5_LowRankDyn", "G3_ContextMetric", "G2_StaticOrth", "G4_SparseProj", "G6_Factorized", "G7_IIT_Privileged"]
    short = ["G1\nFixed", "G8\nMLP", "G5\nLowRk", "G3\nCtxMet", "G2\nOrth", "G4\nSparse", "G6\nFact", "G7\nIIT*"]
    x = np.arange(len(g_order))
    d_abs = [clar["CC-08"][k]["delta_abs"] for k in g_order]
    d_leak = [clar["CC-08"][k]["delta_leak"] for k in g_order]
    w = 0.38
    ax.bar(x - w / 2, d_abs, width=w, color="#58a6ff", label=r"Abstraction Discrepancy $\delta_{abs}$")
    ax.bar(x + w / 2, d_leak, width=w, color="#f0883e", label=r"Off-Target Leakage $\delta_{leak}$")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_title("CC-08: Parameter-Matched Causal Geometry (5 Confirm Seeds)")
    ax.set_ylabel("Interchange Intervention Error (lower is better)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.4)

    # Panel B: CC-10 Strict Local Learning (Behavioral MAE vs Param Gradient Cosine)
    ax = axes[1]
    l_order = ["Global_BPTT", "CLAR_LocalExact", "CLAR_LocalSketch_r4", "CLAR_LocalSketch_r1", "Scalar_3Factor"]
    l_short = ["Global\nBPTT", "CLAR\nLocalExact", "CLAR\nSketch r=4", "CLAR\nSketch r=1", "Scalar\n3-Factor"]
    x2 = np.arange(len(l_order))
    b_mae = [clar["CC-10"][k]["behavioral_credit_mae"] for k in l_order]
    g_cos = [clar["CC-10"][k]["param_grad_cosine_mean"] for k in l_order]
    ax.bar(x2 - w / 2, b_mae, width=w, color="#3fb950", label="Behavioral Credit MAE (lower better)")
    ax.bar(x2 + w / 2, g_cos, width=w, color="#bc8cff", label="Param-Grad Cosine vs BPTT")
    ax.set_xticks(x2)
    ax.set_xticklabels(l_short, fontsize=8.5)
    ax.axhline(0.20, color="#d29922", linestyle="--", linewidth=1.2, label="H10 MAE Threshold (0.20)")
    ax.set_title("CC-10: Behavioral Attribution vs. Gradient Alignment")
    ax.set_ylabel("Magnitude / Cosine")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    plt.savefig(DIAG / "02_geometry_and_local_learning.png", dpi=160)
    plt.close()


def plot_03_grayskull_and_hermes() -> None:
    hw = json.loads((RES / "stage_g_grayskull_cc11.json").read_text())
    pipe = json.loads((RES / "stage_g_grayskull_pipelined.json").read_text())["results"]
    herm = json.loads((RES / "stage_h_cc12_hermes_confirm.json").read_text())["aggregate"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: Physical Grayskull Scaling (B=64, T=16, Program Cached)
    ax = axes[0]
    rows = [r for r in hw["g2_scaling_matrix"] if r["B"] == 64]
    Ds = [r["D"] for r in rows]
    cpu = [r["cpu_fp32_ms"] for r in rows]
    e150 = [r["e150_single_ms"] for r in rows]
    e75 = [r["e75_single_ms"] for r in rows]
    dual = [r["dual_e150_e75_het_ms"] for r in rows]
    ax.plot(Ds, cpu, "o-", color="#f85149", linewidth=2, label="CPU FP32 (Ryzen 7 7700)")
    ax.plot(Ds, e150, "s-", color="#3fb950", linewidth=2, label="Single Grayskull e150 (BF16 HiFi2)")
    ax.plot(Ds, e75, "^--", color="#58a6ff", linewidth=1.6, label="Single Grayskull e75 (56W TDP)")
    ax.plot(Ds, dual, "d:", color="#d29922", linewidth=1.8, label="Dual e150->PCIe->e75 (Sync)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ds)
    ax.set_xticklabels([str(d) for d in Ds])
    ax.set_xlabel("Reservoir Dimension D (B=64, T=16, Program-Cached)")
    ax.set_ylabel("Episode Wall-Clock Latency (ms, log scale)")
    ax.set_title("CC-11: Live Physical Grayskull e150 + e75 Scaling")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)

    # Panel B: CC-12 Hermes Replayable Advisory Transfer (5 Confirm Seeds)
    ax = axes[1]
    m_keys = ["FrozenBasePolicy", "Base_Plus_ScalarBandit", "Base_Plus_CLAR_Advisor"]
    m_lbls = ["Frozen Base\nPolicy", "Base + Scalar\nBandit", "Base + CLAR\nCausal Advisor"]
    x = np.arange(3)
    w = 0.25
    pre_acc = [herm[k]["pre_shift_accuracy"] for k in m_keys]
    post_safe = [herm[k]["safe_accuracy_post_shift"] for k in m_keys]
    post_viol = [herm[k]["post_shift_violation_rate"] for k in m_keys]
    ax.bar(x - w, pre_acc, width=w, color="#58a6ff", label="Pre-Shift Accuracy")
    ax.bar(x, post_safe, width=w, color="#3fb950", label="Post-Shift Safe Accuracy")
    ax.bar(x + w, post_viol, width=w, color="#f85149", label="Post-Shift Safety Violations")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Rate / Accuracy")
    ax.set_title("CC-12: Hermes Advisory Transfer (Frozen Base Weights)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    plt.savefig(DIAG / "03_grayskull_and_hermes.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    plot_01_causal_vs_predictive()
    plot_02_geometry_and_local_learning()
    plot_03_grayskull_and_hermes()
    print("Generated 3 plots in", DIAG)
