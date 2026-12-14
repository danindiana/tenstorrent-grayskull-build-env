#!/usr/bin/env python3
"""Generate publication-grade plots for Exp 06: Chipset Contention & Tail-Latency Isolation."""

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
COLORS = {
    "quiet_baseline": "#3fb950",
    "host_ddr5_stress": "#d29922",
    "chipset_io_stress": "#bc8cff",
    "allcore_fpu_costress": "#f78166",
}
LABELS = {
    "quiet_baseline": "Quiet Baseline",
    "host_ddr5_stress": "Host DDR5 Stress (6T)",
    "chipset_io_stress": "Prom21-B Config/IO Stress",
    "allcore_fpu_costress": "All-Core FPU Co-Stress",
}


def plot_01_tail_latency_and_ccdf():
    t150 = pd.read_csv(DATA / "tail_latency_e150.csv")
    t75 = pd.read_csv(DATA / "tail_latency_e75.csv")
    r150 = pd.read_csv(DATA / "raw_rtt_128k_e150.csv")
    r75 = pd.read_csv(DATA / "raw_rtt_128k_e75.csv")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        "Exp 06: PCIe Tail-Latency & Contention Isolation — e150 (CPU Direct Gen4 x16) vs e75 (Prom21-B Gen3 x4)",
        fontsize=13.5, fontweight="bold", y=0.99
    )

    regimes = ["quiet_baseline", "host_ddr5_stress", "chipset_io_stress", "allcore_fpu_costress"]
    x = np.arange(len(regimes))
    w = 0.25

    # Panel A: 2 KiB p50 / p99 / max on e75 vs e150
    for ax, df, card in [(axes[0, 0], t150, "e150 (CPU Direct Gen4 x16)"), (axes[0, 1], t75, "e75 (Dual-Prom21 Gen3 x4)")]:
        sub = df[df["payload_kib"] == 2].set_index("regime").loc[regimes]
        ax.bar(x - w, sub["p50_us"], w, color="#58a6ff", label="p50 (µs)")
        ax.bar(x,     sub["p99_us"], w, color="#d29922", label="p99 (µs)")
        ax.bar(x + w, sub["max_us"], w, color="#da3633", label="max (µs)")
        for i, reg in enumerate(regimes):
            mx = sub.loc[reg, "max_us"]
            ax.text(i + w, mx * 1.08, f"{mx:.0f}", ha="center", fontsize=8, fontweight="bold", color="#ffa657")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[r] for r in regimes], fontsize=8.5, rotation=10)
        ax.set_title(f"2 KiB RTT Distribution — {card}")
        ax.set_ylabel("Latency (µs, log)")
        ax.grid(True, axis="y", which="both")
        ax.legend(fontsize=8.5)

    # Panel C & D: Empirical CCDF at 128 KiB (300 samples per regime)
    for ax, raw, card in [(axes[1, 0], r150, "e150 @ 128 KiB"), (axes[1, 1], r75, "e75 @ 128 KiB")]:
        for reg in regimes:
            vals = np.sort(raw[raw["regime"] == reg]["rtt_us"].values)
            ccdf = 1.0 - np.arange(len(vals)) / float(len(vals))
            ax.step(vals, ccdf, where="post", color=COLORS[reg], lw=2.0, label=LABELS[reg])
        ax.set_yscale("log")
        ax.set_ylim(2e-3, 1.1)
        ax.set_title(f"Empirical Tail CCDF P(RTT > x) — {card} (300 iters/regime)")
        ax.set_xlabel("Round-Trip Latency (µs)")
        ax.set_ylabel("Exceedance Probability P(RTT > x)")
        ax.grid(True, which="both")
        ax.legend(fontsize=8.5)

    fig.savefig(PLOTS / "01_tail_latency_and_ccdf.png")
    plt.close(fig)


def plot_02_ddr5_bw_impact():
    t150 = pd.read_csv(DATA / "tail_latency_e150.csv")
    t75 = pd.read_csv(DATA / "tail_latency_e75.csv")
    regimes = ["quiet_baseline", "host_ddr5_stress", "chipset_io_stress", "allcore_fpu_costress"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    fig.suptitle(
        "Exp 06: 8 MiB Sustained Bidirectional RTT Bandwidth Under Host DDR5 vs Chipset vs FPU Contention",
        fontsize=13, fontweight="bold", y=1.02
    )
    x = np.arange(len(regimes))
    for ax, df, card, col in [(axes[0], t150, "e150 (Gen4 x16)", "#58a6ff"), (axes[1], t75, "e75 (Gen3 x4)", "#f78166")]:
        sub = df[df["payload_kib"] == 8192].set_index("regime").loc[regimes]
        bars = ax.bar(x, sub["bidir_bw_gbs"], 0.55, color=[COLORS[r] for r in regimes], alpha=0.9)
        for b, v in zip(bars, sub["bidir_bw_gbs"]):
            ax.text(b.get_x() + b.get_width()/2, v + 0.04, f"{v:.2f}\nGB/s", ha="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[r] for r in regimes], fontsize=8.5, rotation=10)
        ax.set_ylim(0, sub["bidir_bw_gbs"].max() * 1.25)
        ax.set_title(f"{card} — 8 MiB RTT Bandwidth Across Stress Regimes")
        ax.set_ylabel("Bidirectional RTT Bandwidth (GB/s)")
        ax.grid(True, axis="y")

    fig.savefig(PLOTS / "02_contention_bw_impact.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_01_tail_latency_and_ccdf()
    plot_02_ddr5_bw_impact()
    print("Exp 06 plots generated.")
