#!/usr/bin/env python3
"""Generate publication-grade plots for Exp 05: Async Pipelined PCIe Overlap & Hugepage Audit."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
PLOTS = BASE / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0d1117", "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d", "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3", "xtick.color": "#c9d1d9", "ytick.color": "#c9d1d9",
    "grid.color": "#21262d", "grid.linestyle": "--", "grid.alpha": 0.7,
    "legend.facecolor": "#161b22", "legend.edgecolor": "#30363d",
    "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "savefig.dpi": 180, "savefig.bbox": "tight",
})
C150, C75, CGRN, CYEL = "#58a6ff", "#f78166", "#3fb950", "#d29922"


def plot_01_async_overlap():
    e150 = pd.read_csv(DATA / "async_overlap_e150.csv")
    e75 = pd.read_csv(DATA / "async_overlap_e75.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5))
    fig.suptitle(
        "Exp 05: Single-CQ Non-Blocking Pipelining Reality Check (Serial vs Async vs Ideal Overlap — e150 vs e75)",
        fontsize=13, fontweight="bold", y=1.02
    )

    # A: 4 MiB step time breakdown (Serial vs Async vs Ideal)
    ax = axes[0]
    s150 = e150[e150["payload_kib"] == 4096].sort_values("comp_only_ms")
    s75 = e75[e75["payload_kib"] == 4096].sort_values("comp_only_ms")
    ax.plot(s150["comp_only_ms"], s150["serial_step_ms"], "--o", color="#79c0ff", lw=1.8, ms=4.5, label="e150 Serial (4 MiB)")
    ax.plot(s150["comp_only_ms"], s150["async_step_ms"], "-o", color=C150, lw=2.3, ms=5.5, label="e150 Async CQ (4 MiB)")
    ax.plot(s150["comp_only_ms"], s150["ideal_overlap_ms"], ":^", color=CGRN, lw=1.6, ms=4, label="e150 Ideal max(C,P)")
    ax.plot(s75["comp_only_ms"], s75["serial_step_ms"], "--s", color="#ffa657", lw=1.8, ms=4.5, label="e75 Serial (4 MiB)")
    ax.plot(s75["comp_only_ms"], s75["async_step_ms"], "-s", color=C75, lw=2.3, ms=5.5, label="e75 Async CQ (4 MiB)")
    ax.plot(s75["comp_only_ms"], s75["ideal_overlap_ms"], ":v", color=CYEL, lw=1.6, ms=4, label="e75 Ideal max(C,P)")
    ax.set_title("A. Step Time @ 4 MiB Payload vs Compute Time")
    ax.set_xlabel("Compute-Only Time per Step (ms)")
    ax.set_ylabel("Total Time per Step (ms)")
    ax.grid(True); ax.legend(fontsize=7.8)

    # B: Speedup across payloads at balanced compute (outer=128)
    ax = axes[1]
    b150 = e150[e150["outer_iters"] == 128].sort_values("payload_kib")
    b75 = e75[e75["outer_iters"] == 128].sort_values("payload_kib")
    x = np.arange(len(b150))
    w = 0.35
    ax.bar(x - w/2, b150["speedup_x"], w, color=C150, label="e150 Async Speedup (outer=128)")
    ax.bar(x + w/2, b75["speedup_x"], w, color=C75, label="e75 Async Speedup (outer=128)")
    ax.axhline(1.0, color="#8b949e", ls=":", lw=1.2)
    for i, (v1, v2) in enumerate(zip(b150["speedup_x"], b75["speedup_x"])):
        ax.text(i - w/2, v1 + 0.015, f"{v1:.2f}x", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + w/2, v2 + 0.015, f"{v2:.2f}x", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(k)}K" if k < 1024 else f"{int(k//1024)}M" for k in b150["payload_kib"]])
    ax.set_ylim(0.9, 1.35)
    ax.set_title("B. Single-CQ Async Speedup (Limited by In-Order Dispatch)")
    ax.set_xlabel("Payload Size per Step")
    ax.set_ylabel("Speedup (Serial / Async)")
    ax.grid(True, axis="y"); ax.legend(fontsize=8.5)

    # C: Overlap Efficiency Heatmap-style lines across payload sizes
    ax = axes[2]
    for df, card, ls, mk, col in [(e150, "e150", "-", "o", C150), (e75, "e75", "--", "s", C75)]:
        for sz, alpha in [(256, 0.5), (1024, 0.75), (4096, 1.0)]:
            sub = df[df["payload_kib"] == sz].sort_values("comp_only_ms")
            lbl = f"{card} {sz//1024}M" if sz >= 1024 else f"{card} {sz}K"
            ax.plot(sub["comp_only_ms"], sub["overlap_efficiency_pct"], ls + mk, color=col, alpha=alpha, lw=1.9, ms=4.5, label=lbl)
    ax.set_title("C. Measured PCIe-Hiding Efficiency (%) on 1 HW CQ")
    ax.set_xlabel("Compute-Only Time per Step (ms)")
    ax.set_ylabel("Overlap Efficiency (%)")
    ax.set_ylim(0, 105)
    ax.grid(True); ax.legend(fontsize=7.8, ncol=2)

    fig.savefig(PLOTS / "01_async_pcie_overlap_analysis.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_01_async_overlap()
    print("Exp 05 plots generated.")
