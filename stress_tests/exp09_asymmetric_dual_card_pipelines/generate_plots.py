#!/usr/bin/env python3
"""
Exp 09: PCIe-Aware Asymmetric Dual-Card NN Pipelines (e75 -> e150 Series)
Generates 4 publication-grade dark-theme plots (180 DPI) in plots/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DATA_DIR = "data"
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# Consistent dark theme palette matching Exp 01-08
BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"     # e75 -> e150 (optimal PCIe direction)
ORANGE = "#f78166"   # e150 -> e75 (reversed PCIe direction)
GREEN = "#3fb950"    # BFP8 / optimal / efficiency
PURPLE = "#bc8cff"   # BFP4 / e150 compute
YELLOW = "#d29922"   # Solo e150 baseline / H2D / temp
PINK = "#f778ba"     # D2H / e75 temp
TEAL = "#39d353"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "legend.facecolor": "#1c2128",
    "legend.edgecolor": GRID,
    "legend.fontsize": 9,
})


def style_ax(ax):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.grid(True, axis="both", alpha=0.35)


# ============================================================================
# PLOT 1: Test 1 — Optimal Heterogeneous Layer-Split Sweep (12L ResMLP)
# ============================================================================
def plot_01_layer_split():
    df = pd.read_csv(os.path.join(DATA_DIR, "test1_layer_split_sweep.csv"))
    solo_e150 = df[df["direction"] == "solo_e150"].iloc[0]
    solo_e75 = df[df["direction"] == "solo_e75"].iloc[0]
    fwd = df[df["direction"] == "e75_to_e150"].sort_values("s1_layers")
    rev = df[df["direction"] == "e150_to_e75"].sort_values("s1_layers")

    splits = [f"{int(a)}+{int(b)}" for a, b in zip(fwd["s1_layers"], fwd["s2_layers"])]
    x = np.arange(len(splits))

    fig = plt.figure(figsize=(16, 10.5), dpi=180)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.1, 1.0], hspace=0.34, wspace=0.22)

    # Panel A: Effective TFLOPS & Speedup vs Layer Split
    ax1 = fig.add_subplot(gs[0, :])
    style_ax(ax1)
    ax1.plot(x, fwd["eff_tflops"], marker="o", lw=2.8, ms=8, color=CYAN,
             label="e75 → e150 (Fast D2H 3.56 + Fast H2D 2.84 GB/s)")
    ax1.plot(x, rev["eff_tflops"], marker="s", lw=2.8, ms=8, color=ORANGE,
             label="e150 → e75 (Fast D2H 10.88 + Slow e75 H2D 0.99 GB/s)")
    ax1.axhline(solo_e150["eff_tflops"], color=YELLOW, ls="--", lw=1.8,
                label=f"Solo e150 (12L): {solo_e150['eff_tflops']:.2f} TF (1.00×)")
    ax1.axhline(solo_e75["eff_tflops"], color=MUTED, ls=":", lw=1.6,
                label=f"Solo e75 (12L): {solo_e75['eff_tflops']:.2f} TF (0.87×)")

    # Shade gap between directions
    ax1.fill_between(x, rev["eff_tflops"], fwd["eff_tflops"],
                     where=(fwd["eff_tflops"].values >= rev["eff_tflops"].values),
                     color=CYAN, alpha=0.10, interpolate=True)
    ax1.fill_between(x, rev["eff_tflops"], fwd["eff_tflops"],
                     where=(fwd["eff_tflops"].values < rev["eff_tflops"].values),
                     color=ORANGE, alpha=0.10, interpolate=True)

    # Annotate key points
    best_fwd_idx = fwd["eff_tflops"].values.argmax()
    best_rev_idx = rev["eff_tflops"].values.argmax()
    ax1.annotate(
        f"PEAK e75→e150 (6+6L)\n{fwd.iloc[best_fwd_idx]['eff_tflops']:.2f} TF | "
        f"{fwd.iloc[best_fwd_idx]['speedup_vs_solo_e150']:.2f}× solo e150\n"
        f"(+27.6% vs e150→e75 @ 6+6L)",
        xy=(best_fwd_idx, fwd.iloc[best_fwd_idx]["eff_tflops"]),
        xytext=(best_fwd_idx - 1.15, fwd.iloc[best_fwd_idx]["eff_tflops"] + 2.1),
        fontsize=9.2, fontweight="bold", color=CYAN,
        bbox=dict(boxstyle="round,pad=0.35", fc="#111927", ec=CYAN, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.4),
    )
    ax1.annotate(
        f"Peak e150→e75 (8+4L)\n{rev.iloc[best_rev_idx]['eff_tflops']:.2f} TF "
        f"({rev.iloc[best_rev_idx]['speedup_vs_solo_e150']:.2f}×)",
        xy=(best_rev_idx, rev.iloc[best_rev_idx]["eff_tflops"]),
        xytext=(best_rev_idx - 1.35, rev.iloc[best_rev_idx]["eff_tflops"] + 2.4),
        fontsize=9, fontweight="bold", color=ORANGE,
        bbox=dict(boxstyle="round,pad=0.3", fc="#241512", ec=ORANGE, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.3),
    )
    # Annotate 6+6L rev
    ax1.annotate(
        f"6+6L e150→e75\n{rev.iloc[4]['eff_tflops']:.2f} TF (1.10×)",
        xy=(4, rev.iloc[4]["eff_tflops"]),
        xytext=(3.2, rev.iloc[4]["eff_tflops"] - 2.9),
        fontsize=8.5, color=ORANGE,
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.1),
    )

    for i in range(len(x)):
        ax1.text(i, fwd.iloc[i]["eff_tflops"] + 0.35, f"{fwd.iloc[i]['speedup_vs_solo_e150']:.2f}×",
                 ha="center", va="bottom", fontsize=8.5, color=CYAN, fontweight="bold")
        if i != best_rev_idx:
            ax1.text(i, rev.iloc[i]["eff_tflops"] - 0.65, f"{rev.iloc[i]['speedup_vs_solo_e150']:.2f}×",
                     ha="center", va="top", fontsize=8.5, color=ORANGE)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s}\n(S1+S2)" for s in splits])
    ax1.set_ylabel("Effective Pipeline Throughput (TFLOPS)")
    ax1.set_ylim(9.0, 24.5)
    ax1.set_title("A. 12-Layer ResMLP (D=2048, B=1024, M=16, BF16 Handoff): Streaming Throughput vs Layer Split")
    ax1.legend(loc="upper left", ncol=1, fontsize=8.8)

    # Panel B: Stage Critical-Path Breakdown (e75 -> e150)
    ax2 = fig.add_subplot(gs[1, 0])
    style_ax(ax2)
    w = 0.36
    ax2.bar(x - w / 2, fwd["s1_ms"], w, color=CYAN, alpha=0.9, label="Stage 1 Compute (e75)")
    ax2.bar(x - w / 2, fwd["d2h_ms"], w, bottom=fwd["s1_ms"], color=PINK, alpha=0.95, label="D2H Copy (e75→Host)")
    ax2.bar(x + w / 2, fwd["s2_ms"], w, color=PURPLE, alpha=0.9, label="Stage 2 Compute (e150)")
    ax2.bar(x + w / 2, fwd["h2d_ms"], w, bottom=fwd["s2_ms"], color=YELLOW, alpha=0.95, label="H2D Copy (Host→e150)")
    ax2.plot(x, fwd["ms_per_mb"], color=GREEN, marker="D", lw=2.2, ms=6, label="Actual ms/microbatch")
    ax2.set_xticks(x)
    ax2.set_xticklabels(splits)
    ax2.set_xlabel("Layer Split (Stage 1 on e75 + Stage 2 on e150)")
    ax2.set_ylabel("Time per Microbatch (ms)")
    ax2.set_ylim(0, 21.5)
    ax2.set_title("B. Critical-Path Balance: e75 → e150 (Handoff ≈ 2.93 ms)")
    ax2.legend(loc="upper right", fontsize=8)

    # Panel C: Stage Critical-Path Breakdown (e150 -> e75)
    ax3 = fig.add_subplot(gs[1, 1])
    style_ax(ax3)
    ax3.bar(x - w / 2, rev["s1_ms"], w, color=PURPLE, alpha=0.9, label="Stage 1 Compute (e150)")
    ax3.bar(x - w / 2, rev["d2h_ms"], w, bottom=rev["s1_ms"], color=PINK, alpha=0.95, label="D2H Copy (e150→Host)")
    ax3.bar(x + w / 2, rev["s2_ms"], w, color=CYAN, alpha=0.9, label="Stage 2 Compute (e75)")
    ax3.bar(x + w / 2, rev["h2d_ms"], w, bottom=rev["s2_ms"], color=ORANGE, alpha=0.95, label="H2D Copy (Host→e75, 4.3 ms!)")
    ax3.plot(x, rev["ms_per_mb"], color=GREEN, marker="D", lw=2.2, ms=6, label="Actual ms/microbatch")
    ax3.set_xticks(x)
    ax3.set_xticklabels(splits)
    ax3.set_xlabel("Layer Split (Stage 1 on e150 + Stage 2 on e75)")
    ax3.set_ylabel("Time per Microbatch (ms)")
    ax3.set_ylim(0, 21.5)
    ax3.set_title("C. Critical-Path Imbalance: e150 → e75 (H2D Stall ≈ 4.3 ms)")
    ax3.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "EXP 09 — Test 1: Heterogeneous Dual-Grayskull Layer-Split Optimization (e75 vs e150 PCIe Asymmetry)",
        fontsize=14, fontweight="bold", y=0.985, color=TEXT,
    )
    plt.savefig(os.path.join(PLOT_DIR, "01_layer_split_optimization.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ============================================================================
# PLOT 2: Test 2 — Boundary Activation Quantization & Accuracy Pareto
# ============================================================================
def plot_02_boundary_quant():
    df = pd.read_csv(os.path.join(DATA_DIR, "test2_boundary_quantization.csv"))
    fwd = df[df["direction"] == "e75_to_e150"].reset_index(drop=True)
    rev = df[df["direction"] == "e150_to_e75"].reset_index(drop=True)

    dtypes = fwd["boundary_dtype"].tolist()
    x = np.arange(len(dtypes))

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), dpi=180)
    plt.subplots_adjust(wspace=0.26)

    # Panel A: Stacked Handoff Latency (D2H + H2D)
    ax = axes[0]
    style_ax(ax)
    w = 0.34
    ax.bar(x - w / 2, fwd["d2h_ms"], w, color=CYAN, label="e75→e150 D2H")
    ax.bar(x - w / 2, fwd["h2d_ms"], w, bottom=fwd["d2h_ms"], color=PURPLE, label="e75→e150 H2D")
    ax.bar(x + w / 2, rev["d2h_ms"], w, color=PINK, label="e150→e75 D2H")
    ax.bar(x + w / 2, rev["h2d_ms"], w, bottom=rev["d2h_ms"], color=ORANGE, label="e150→e75 H2D (Gen3×4)")

    for i in range(len(x)):
        ax.text(i - w / 2, fwd.loc[i, "handoff_ms"] + 0.12, f"{fwd.loc[i, 'handoff_ms']:.2f} ms",
                ha="center", va="bottom", fontsize=8.5, color=CYAN, fontweight="bold")
        ax.text(i + w / 2, rev.loc[i, "handoff_ms"] + 0.12, f"{rev.loc[i, 'handoff_ms']:.2f} ms",
                ha="center", va="bottom", fontsize=8.5, color=ORANGE, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n({p:.2f} MiB)" for d, p in zip(dtypes, fwd["payload_mb"])])
    ax.set_ylabel("PCIe Boundary Handoff Latency (ms)")
    ax.set_ylim(0, 6.0)
    ax.set_title("A. Handoff Compression (D2H + H2D)")
    ax.legend(loc="upper right", fontsize=8)

    # Panel B: Effective Pipeline TFLOPS & Speedup
    ax = axes[1]
    style_ax(ax)
    b1 = ax.bar(x - w / 2, fwd["eff_tflops"], w, color=CYAN, label="e75→e150 (5+7L)")
    b2 = ax.bar(x + w / 2, rev["eff_tflops"], w, color=ORANGE, label="e150→e75 (7+5L)")
    ax.axhline(13.897, color=YELLOW, ls="--", lw=1.6, label="Solo e150 (13.90 TF)")

    for i in range(len(x)):
        ax.text(i - w / 2, fwd.loc[i, "eff_tflops"] + 0.25,
                f"{fwd.loc[i, 'eff_tflops']:.2f}\n({fwd.loc[i, 'speedup_vs_solo_e150']:.2f}×)",
                ha="center", va="bottom", fontsize=8.5, color=CYAN, fontweight="bold")
        ax.text(i + w / 2, rev.loc[i, "eff_tflops"] + 0.25,
                f"{rev.loc[i, 'eff_tflops']:.2f}\n({rev.loc[i, 'speedup_vs_solo_e150']:.2f}×)",
                ha="center", va="bottom", fontsize=8.5, color=ORANGE, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(dtypes)
    ax.set_ylabel("Streaming Pipeline Throughput (TFLOPS)")
    ax.set_ylim(0, 25.5)
    ax.set_title("B. Throughput Gain vs Boundary Dtype")
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel C: Pareto Frontier (Throughput vs Output PCC vs BF16)
    ax = axes[2]
    style_ax(ax)
    ax.plot(fwd["eff_tflops"], fwd["output_pcc_vs_bf16"], marker="o", ms=10, lw=2.4,
            color=CYAN, label="e75→e150 (5+7L)")
    ax.plot(rev["eff_tflops"], rev["output_pcc_vs_bf16"], marker="s", ms=9, lw=2.4,
            color=ORANGE, ls="--", label="e150→e75 (7+5L)")

    # Highlight sweet spot
    ax.axhspan(0.998, 1.0015, color=GREEN, alpha=0.10, label="Near-Lossless Zone (PCC ≥ 0.998)")

    offsets_fwd = [(-1.05, -0.0032), (0.35, -0.0020), (-1.95, 0.0026)]
    offsets_rev = [(0.0, 0.0), (-1.85, -0.0052), (-0.85, 0.0040)]
    for i, d in enumerate(dtypes):
        ax.annotate(f"{d}\n(PCC={fwd.loc[i,'output_pcc_vs_bf16']:.4f})",
                    xy=(fwd.loc[i, "eff_tflops"], fwd.loc[i, "output_pcc_vs_bf16"]),
                    xytext=(fwd.loc[i, "eff_tflops"] + offsets_fwd[i][0],
                            fwd.loc[i, "output_pcc_vs_bf16"] + offsets_fwd[i][1]),
                    fontsize=8, color=CYAN, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.0))
        if d != "BF16":
            ax.annotate(f"{d} rev\n({rev.loc[i,'output_pcc_vs_bf16']:.4f})",
                        xy=(rev.loc[i, "eff_tflops"], rev.loc[i, "output_pcc_vs_bf16"]),
                        xytext=(rev.loc[i, "eff_tflops"] + offsets_rev[i][0],
                                rev.loc[i, "output_pcc_vs_bf16"] + offsets_rev[i][1]),
                        fontsize=7.8, color=ORANGE,
                        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9))

    ax.set_xlabel("Effective Pipeline Throughput (TFLOPS)")
    ax.set_ylabel("End-to-End Output PCC vs Pure BF16")
    ax.set_xlim(16.5, 23.1)
    ax.set_ylim(0.979, 1.0025)
    ax.set_title("C. Speed–Accuracy Pareto Frontier")
    ax.legend(loc="lower left", fontsize=8)

    fig.suptitle(
        "EXP 09 — Test 2: PCIe Boundary Quantization (BF16 / BFP8 / BFP4) Cuts Handoff up to -66% & Reaches 21.75 TF",
        fontsize=13.5, fontweight="bold", y=1.02, color=TEXT,
    )
    plt.savefig(os.path.join(PLOT_DIR, "02_boundary_quantization_pareto.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ============================================================================
# PLOT 3: Test 3 (Multi-Arch Shootout) + Test 4 (Micro-Batch Depth Scaling)
# ============================================================================
def plot_03_multi_arch_and_depth():
    df3 = pd.read_csv(os.path.join(DATA_DIR, "test3_multi_arch_pipelines.csv"))
    df4 = pd.read_csv(os.path.join(DATA_DIR, "test4_microbatch_depth.csv"))

    fig = plt.figure(figsize=(17, 10.5), dpi=180)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.22)

    # Panel A: Test 3 Speedup vs Solo e150 across architectures
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1)
    arch_labels = [
        "12L SwiGLU Tx\n(S=512, 5+7L)",
        "12L SwiGLU Tx\n(S=1024, 5+7L)",
        "8L Stacked GRU\n(B=512, 3+5L)",
        "8L Stacked LSTM\n(B=512, 3+5L)",
        "Hybrid 3L GRU\n+ 6L Tx (S=512)",
    ]
    fwd_rows = df3[df3["direction"] == "e75_to_e150"].reset_index(drop=True)
    rev_rows = df3[df3["direction"] == "e150_to_e75"].reset_index(drop=True)
    x = np.arange(len(arch_labels))
    w = 0.35
    ax1.bar(x - w / 2, fwd_rows["speedup_vs_solo_e150"], w, color=CYAN, label="e75 → e150 (BFP8 boundary)")
    ax1.bar(x + w / 2, rev_rows["speedup_vs_solo_e150"], w, color=ORANGE, label="e150 → e75 (BFP8 boundary)")
    ax1.axhline(1.0, color=YELLOW, ls="--", lw=1.6, label="Solo e150 Baseline (1.00×)")

    for i in range(len(x)):
        ax1.text(i - w / 2, fwd_rows.loc[i, "speedup_vs_solo_e150"] + 0.025,
                 f"{fwd_rows.loc[i, 'speedup_vs_solo_e150']:.2f}×",
                 ha="center", va="bottom", fontsize=8.5, color=CYAN, fontweight="bold")
        ax1.text(i + w / 2, rev_rows.loc[i, "speedup_vs_solo_e150"] + 0.025,
                 f"{rev_rows.loc[i, 'speedup_vs_solo_e150']:.2f}×",
                 ha="center", va="bottom", fontsize=8.5, color=ORANGE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(arch_labels, fontsize=8.5)
    ax1.set_ylabel("Dual-Card Speedup vs Solo e150 (×)")
    ax1.set_ylim(0, 1.82)
    ax1.set_title("A. Multi-Architecture Dual-Card Speedup (Test 3)")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel B: Test 3 BFP8 Handoff Latency Comparison
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2)
    ax2.bar(x - w / 2, fwd_rows["handoff_ms"], w, color=CYAN, label="e75 → e150 Handoff (ms)")
    ax2.bar(x + w / 2, rev_rows["handoff_ms"], w, color=ORANGE, label="e150 → e75 Handoff (ms)")
    for i in range(len(x)):
        fh = fwd_rows.loc[i, "handoff_ms"]
        rh = rev_rows.loc[i, "handoff_ms"]
        pct = (fh - rh) / rh * 100.0
        ax2.text(i - w / 2, fh + 0.03, f"{fh:.2f}", ha="center", va="bottom", fontsize=8.5, color=CYAN, fontweight="bold")
        ax2.text(i + w / 2, rh + 0.03, f"{rh:.2f}", ha="center", va="bottom", fontsize=8.5, color=ORANGE, fontweight="bold")
        ax2.text(i, max(fh, rh) + 0.14, f"{pct:+.0f}%", ha="center", va="bottom",
                 fontsize=8.5, color=GREEN if pct < 0 else MUTED, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(arch_labels, fontsize=8.5)
    ax2.set_ylabel("BFP8 Activation Handoff Time (ms)")
    ax2.set_ylim(0, 1.75)
    ax2.set_title("B. BFP8 Inter-Card Handoff Latency (e75→e150 vs e150→e75)")
    ax2.legend(loc="upper right", fontsize=8.5)

    # Panel C: Test 4 Micro-Batch Depth Scaling (TFLOPS)
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3)
    opt = df4[df4["config"] == "optimal_5p7_e75_to_e150_BFP8"].sort_values("microbatches")
    nav = df4[df4["config"] == "naive_6p6_e150_to_e75_BF16"].sort_values("microbatches")
    m_vals = opt["microbatches"].values
    xi = np.arange(len(m_vals))

    ax3.plot(xi, opt["eff_tflops"], marker="o", ms=8, lw=2.8, color=GREEN,
             label="Optimal: e75→e150, 5+7L, BFP8")
    ax3.plot(xi, nav["eff_tflops"], marker="s", ms=8, lw=2.8, color=ORANGE,
             label="Naive: e150→e75, 6+6L, BF16")
    ax3.axhline(13.897, color=YELLOW, ls="--", lw=1.6, label="Solo e150 (13.90 TF)")
    ax3.fill_between(xi, nav["eff_tflops"], opt["eff_tflops"], color=GREEN, alpha=0.12)

    for i in range(len(xi)):
        gain = (opt.iloc[i]["eff_tflops"] / nav.iloc[i]["eff_tflops"] - 1.0) * 100.0
        ax3.text(i, opt.iloc[i]["eff_tflops"] + 0.45,
                 f"{opt.iloc[i]['eff_tflops']:.1f} TF\n(+{gain:.1f}%)",
                 ha="center", va="bottom", fontsize=8.2, color=GREEN, fontweight="bold")
        ax3.text(i, nav.iloc[i]["eff_tflops"] - 0.75, f"{nav.iloc[i]['eff_tflops']:.1f}",
                 ha="center", va="top", fontsize=8.2, color=ORANGE)

    ax3.set_xticks(xi)
    ax3.set_xticklabels([f"M={m}" for m in m_vals])
    ax3.set_xlabel("Micro-Batch Pipeline Depth (M × 1024 samples/wave)")
    ax3.set_ylabel("Effective Pipeline Throughput (TFLOPS)")
    ax3.set_ylim(7.5, 24.5)
    ax3.set_title("C. Micro-Batch Depth Bubble Amortization (Test 4)")
    ax3.legend(loc="lower right", fontsize=8.5)

    # Panel D: Test 4 Amortized ms/microbatch & Speedup vs Solo e150
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4)
    ax4.plot(xi, opt["speedup_vs_solo_e150"], marker="o", ms=8, lw=2.8, color=CYAN,
             label="Optimal Speedup vs Solo e150")
    ax4.plot(xi, nav["speedup_vs_solo_e150"], marker="s", ms=8, lw=2.8, color=ORANGE,
             label="Naive Speedup vs Solo e150")
    ax4.axhline(1.0, color=YELLOW, ls="--", lw=1.6, label="Break-Even (1.00× Solo e150)")
    ax4.axvspan(0.85, 5.2, color=CYAN, alpha=0.06)

    for i in range(len(xi)):
        ax4.text(i, opt.iloc[i]["speedup_vs_solo_e150"] + 0.035,
                 f"{opt.iloc[i]['speedup_vs_solo_e150']:.2f}×",
                 ha="center", va="bottom", fontsize=8.5, color=CYAN, fontweight="bold")
        ax4.text(i, nav.iloc[i]["speedup_vs_solo_e150"] - 0.06,
                 f"{nav.iloc[i]['speedup_vs_solo_e150']:.2f}×",
                 ha="center", va="top", fontsize=8.5, color=ORANGE)

    ax4.annotate("Optimal beats solo e150\nalready at M=2 (1.10×)\nvs Naive needs M=8!",
                 xy=(1, opt.iloc[1]["speedup_vs_solo_e150"]), xytext=(1.55, 0.72),
                 fontsize=8.5, color=CYAN, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#111927", ec=CYAN, lw=1.1),
                 arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.2))

    ax4.set_xticks(xi)
    ax4.set_xticklabels([f"M={m}" for m in m_vals])
    ax4.set_xlabel("Micro-Batch Pipeline Depth")
    ax4.set_ylabel("Speedup vs Solo e150 (×)")
    ax4.set_ylim(0.55, 1.72)
    ax4.set_title("D. Dual-Card Break-Even & Scaling Efficiency")
    ax4.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "EXP 09 — Tests 3 & 4: Multi-Architecture Pipelines (up to 1.57×) & Micro-Batch Depth Scaling (+36.1% vs Naive)",
        fontsize=13.8, fontweight="bold", y=0.985, color=TEXT,
    )
    plt.savefig(os.path.join(PLOT_DIR, "03_multi_arch_and_depth_scaling.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ============================================================================
# PLOT 4: Test 5 — 30-Second Sustained Asymmetric Pipeline & Telemetry
# ============================================================================
def plot_04_sustained_telemetry():
    df = pd.read_csv(os.path.join(DATA_DIR, "test5_sustained_pipeline.csv"))

    mean_tf = df["eff_tflops"].mean()
    std_tf = df["eff_tflops"].std()
    mean_smp = df["samples_per_sec"].mean()
    mean_w = df["total_power_w"].mean()
    mean_gfw = df["gflops_per_watt"].mean()
    mean_spj = df["samples_per_joule"].mean()
    max_aer = int(df["aer_total"].max())

    fig, axes = plt.subplots(3, 1, figsize=(15, 11.5), dpi=180, sharex=True)
    plt.subplots_adjust(hspace=0.22)

    # Panel 1: Throughput & Energy Efficiency
    ax1 = axes[0]
    style_ax(ax1)
    l1 = ax1.plot(df["sec"], df["eff_tflops"], color=CYAN, lw=2.0, label=f"Throughput ({mean_tf:.2f} ± {std_tf:.2f} TFLOPS)")
    ax1.axhline(mean_tf, color=CYAN, ls="--", lw=1.2, alpha=0.7)
    ax1.set_ylabel("Effective Throughput (TFLOPS)", color=CYAN)
    ax1.set_ylim(17.5, 22.0)

    ax1b = ax1.twinx()
    l2 = ax1b.plot(df["sec"], df["gflops_per_watt"], color=GREEN, lw=1.6, alpha=0.9,
                   label=f"Efficiency ({mean_gfw:.1f} GFLOPS/W | {mean_spj:.0f} smp/J)")
    ax1b.set_ylabel("Efficiency (GFLOPS/W)", color=GREEN)
    ax1b.set_ylim(165, 225)
    ax1b.tick_params(axis="y", colors=GREEN)
    for sp in ax1b.spines.values():
        sp.set_color(GRID)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower left", ncol=2, fontsize=9)
    ax1.set_title(
        f"A. Sustained Asymmetric Pipeline Throughput & Efficiency "
        f"(Avg {mean_smp:,.0f} smp/s | AER Errors = {max_aer})"
    )

    # Panel 2: Dual-Card Power Draw
    ax2 = axes[1]
    style_ax(ax2)
    ax2.fill_between(df["sec"], 0, df["e150_power_w"], color=PURPLE, alpha=0.45,
                     label=f"e150 (Stage 2, 7L): avg {df['e150_power_w'].mean():.1f} W")
    ax2.fill_between(df["sec"], df["e150_power_w"], df["total_power_w"], color=CYAN, alpha=0.45,
                     label=f"e75 (Stage 1, 5L): avg {df['e75_power_w'].mean():.1f} W")
    ax2.plot(df["sec"], df["total_power_w"], color=YELLOW, lw=2.0,
             label=f"Combined Dual-Card Power: avg {mean_w:.1f} W (Peak {df['total_power_w'].max():.0f} W)")
    ax2.set_ylabel("Board Power (W)")
    ax2.set_ylim(0, 125)
    ax2.legend(loc="lower right", ncol=3, fontsize=8.8)
    ax2.set_title("B. Real-Time Board Power Distribution (Sysfs HWMON Telemetry)")

    # Panel 3: Die Temperature & AICLK Stability
    ax3 = axes[2]
    style_ax(ax3)
    t1 = ax3.plot(df["sec"], df["e150_temp_c"], color=PURPLE, lw=2.2,
                  label=f"e150 ASIC Temp ({df['e150_temp_c'].iloc[0]:.1f} → {df['e150_temp_c'].max():.1f} °C)")
    t2 = ax3.plot(df["sec"], df["e75_temp_c"], color=ORANGE, lw=2.2,
                  label=f"e75 ASIC Temp ({df['e75_temp_c'].iloc[0]:.1f} → {df['e75_temp_c'].max():.1f} °C)")
    ax3.set_ylabel("ASIC Temperature (°C)")
    ax3.set_xlabel("Sustained Pipeline Wall Time (seconds)")
    ax3.set_ylim(25, 52)

    ax3b = ax3.twinx()
    c1 = ax3b.plot(df["sec"], df["e150_aiclk"], color=GREEN, ls=":", lw=1.8, label="e150 AICLK (1202 MHz locked)")
    c2 = ax3b.plot(df["sec"], df["e75_aiclk"], color=CYAN, ls=":", lw=1.8, label="e75 AICLK (1000 MHz locked)")
    ax3b.set_ylabel("AICLK (MHz)", color=MUTED)
    ax3b.set_ylim(900, 1300)
    for sp in ax3b.spines.values():
        sp.set_color(GRID)

    lines3 = t1 + t2 + c1 + c2
    ax3.legend(lines3, [l.get_label() for l in lines3], loc="upper left", ncol=2, fontsize=8.8)
    ax3.set_title("C. Thermal Envelope & Clock Stability (Zero Throttling, Zero AER Errors)")

    fig.suptitle(
        "EXP 09 — Test 5: 30-Second Sustained Asymmetric Pipeline Burn (12L ResMLP, e75→e150, 5+7L, BFP8, 196 Cores)",
        fontsize=13.5, fontweight="bold", y=0.985, color=TEXT,
    )
    plt.savefig(os.path.join(PLOT_DIR, "04_sustained_pipeline_telemetry.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def print_summary():
    df5 = pd.read_csv(os.path.join(DATA_DIR, "test5_sustained_pipeline.csv"))
    tel = pd.read_csv(os.path.join(DATA_DIR, "dual_telemetry.csv"))
    print("=== Test 5 Sustained Summary ===")
    print(f"Waves: {len(df5)}, Duration: {df5['sec'].max():.2f} s")
    print(f"TFLOPS: mean={df5['eff_tflops'].mean():.3f}, std={df5['eff_tflops'].std():.3f}, "
          f"min={df5['eff_tflops'].min():.3f}, max={df5['eff_tflops'].max():.3f}, "
          f"p50={df5['eff_tflops'].median():.3f}, p95={df5['eff_tflops'].quantile(0.95):.3f}")
    print(f"Samples/s: mean={df5['samples_per_sec'].mean():.1f}, max={df5['samples_per_sec'].max():.1f}")
    print(f"Power W: e150={df5['e150_power_w'].mean():.2f} (max {df5['e150_power_w'].max():.1f}), "
          f"e75={df5['e75_power_w'].mean():.2f} (max {df5['e75_power_w'].max():.1f}), "
          f"total={df5['total_power_w'].mean():.2f} (max {df5['total_power_w'].max():.1f})")
    print(f"Efficiency: {df5['gflops_per_watt'].mean():.2f} GFLOPS/W, {df5['samples_per_joule'].mean():.1f} smp/J")
    print(f"Temp C: e150 {df5['e150_temp_c'].min():.2f}-{df5['e150_temp_c'].max():.2f}, "
          f"e75 {df5['e75_temp_c'].min():.2f}-{df5['e75_temp_c'].max():.2f}")
    print(f"AICLK: e150 {df5['e150_aiclk'].min():.0f}-{df5['e150_aiclk'].max():.0f} MHz, "
          f"e75 {df5['e75_aiclk'].min():.0f}-{df5['e75_aiclk'].max():.0f} MHz")
    print(f"AER total max: {int(df5['aer_total'].max())}")
    print(f"=== Full-Run Telemetry ({len(tel)} samples, {tel['elapsed_s'].max():.1f}s) ===")
    print(f"e150 peak temp={tel['e150_temp_c'].max():.2f}C, peak power={tel['e150_power_w'].max():.1f}W")
    print(f"e75  peak temp={tel['e75_temp_c'].max():.2f}C, peak power={tel['e75_power_w'].max():.1f}W")
    print(f"AER max: e150={int(tel['e150_aer'].max())}, e75={int(tel['e75_aer'].max())}")


if __name__ == "__main__":
    plot_01_layer_split()
    plot_02_boundary_quant()
    plot_03_multi_arch_and_depth()
    plot_04_sustained_telemetry()
    print_summary()
    print("Generated all 4 plots successfully in plots/")
