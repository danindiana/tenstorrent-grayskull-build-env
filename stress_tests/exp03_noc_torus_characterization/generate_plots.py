#!/usr/bin/env python3
"""Generate publication-grade plots for Exp 03: 2D Torus NoC Characterization."""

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
C150, C75, CGRN, CPUR = "#58a6ff", "#f78166", "#3fb950", "#bc8cff"


def plot_01_torus_hop_maps():
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        "Exp 03: On-Chip 2D Torus L1-to-L1 Unicast Read Latency Heatmaps from Core (0,0) — NOC0 (+X/+Y) vs NOC1 (-X/-Y)",
        fontsize=13.5, fontweight="bold", y=0.99
    )

    configs = [
        ("e150", 12, 9, "noc0_read_lat_ns", axes[0, 0], "e150 — NOC0 (+X/+Y Wrap) Read Latency (ns)"),
        ("e150", 12, 9, "noc1_read_lat_ns", axes[0, 1], "e150 — NOC1 (-X/-Y Wrap) Read Latency (ns)"),
        ("e75",  11, 8, "noc0_read_lat_ns", axes[1, 0], "e75 — NOC0 (+X/+Y Wrap) Read Latency (ns)"),
        ("e75",  11, 8, "noc1_read_lat_ns", axes[1, 1], "e75 — NOC1 (-X/-Y Wrap) Read Latency (ns)"),
    ]
    for card, nx, ny, col, ax, title in configs:
        df = pd.read_csv(DATA / f"noc_hop_map_{card}.csv")
        grid = np.zeros((ny, nx))
        for _, r in df.iterrows():
            grid[int(r["dst_y"]), int(r["dst_x"])] = float(r[col])
        vmin, vmax = np.percentile(grid, 2), np.percentile(grid, 98)
        im = ax.imshow(grid, cmap="magma", aspect="auto", vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
        cbar.set_label("Latency (ns)")
        ax.set_title(f"{title}\nMin={grid.min():.0f} ns | Max={grid.max():.0f} ns", fontsize=10.5)
        ax.set_xlabel("Logical Core X"); ax.set_ylabel("Logical Core Y")
        ax.set_xticks(range(nx)); ax.set_yticks(range(ny))
        for y in range(ny):
            for x in range(nx):
                v = grid[y, x]
                tc = "#0d1117" if v > (vmin + 0.55*(vmax - vmin)) else "#f0f6fc"
                ax.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=7.2, color=tc, fontweight="bold")

    fig.savefig(PLOTS / "01_torus_hop_latency_heatmaps.png")
    plt.close(fig)


def plot_02_fabric_and_multicast():
    f150 = pd.read_csv(DATA / "noc_fabric_e150.csv")
    f75 = pd.read_csv(DATA / "noc_fabric_e75.csv")
    m150 = pd.read_csv(DATA / "noc_multicast_e150.csv")
    m75 = pd.read_csv(DATA / "noc_multicast_e75.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5))
    fig.suptitle(
        "Exp 03: Aggregate On-Chip 2D Torus Fabric Throughput (Up to 6.70 TB/s!) & Hardware Multicast Fan-Out",
        fontsize=13.5, fontweight="bold", y=1.02
    )

    # A: Ring 1-Hop vs Dual-NoC (TB/s)
    ax = axes[0]
    modes = ["NOC0_only", "NOC1_only", "Dual_NOC0+1"]
    x = np.arange(len(modes))
    w = 0.36
    r150 = [f150[(f150["pattern"] == "ring_1hop") & (f150["noc_mode"] == m)]["agg_bw_gbs"].values[0] / 1000.0 for m in modes]
    r75 = [f75[(f75["pattern"] == "ring_1hop") & (f75["noc_mode"] == m)]["agg_bw_gbs"].values[0] / 1000.0 for m in modes]
    b1 = ax.bar(x - w/2, r150, w, color=C150, label="e150 (108 cores @ 1202 MHz)")
    b2 = ax.bar(x + w/2, r75, w, color=C75, label="e75 (88 cores @ 1000 MHz)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.12, f"{b.get_height():.2f}\nTB/s", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["NOC0 Only", "NOC1 Only", "Dual NOC0+1"])
    ax.set_ylim(0, 7.8)
    ax.set_title("A. All-Core 1-Hop Ring Aggregate Bandwidth")
    ax.set_ylabel("Aggregate L1-to-L1 Throughput (TB/s)")
    ax.grid(True, axis="y"); ax.legend(fontsize=8.5)

    # B: Bisection Bandwidth (GB/s)
    ax = axes[1]
    bi150 = [f150[(f150["pattern"] == "bisection") & (f150["noc_mode"] == m)]["agg_bw_gbs"].values[0] for m in modes]
    bi75 = [f75[(f75["pattern"] == "bisection") & (f75["noc_mode"] == m)]["agg_bw_gbs"].values[0] for m in modes]
    b1 = ax.bar(x - w/2, bi150, w, color=C150, label="e150 Bisection")
    b2 = ax.bar(x + w/2, bi75, w, color=C75, label="e75 Bisection")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 12, f"{b.get_height():.0f}\nGB/s", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["NOC0 Only", "NOC1 Only", "Dual NOC0+1"])
    ax.set_ylim(0, max(bi150) * 1.2)
    ax.set_title("B. All-Core Half-Grid Bisection Bandwidth")
    ax.set_ylabel("Aggregate Bisection BW (GB/s)")
    ax.grid(True, axis="y"); ax.legend(fontsize=8.5)

    # C: Hardware Multicast Effective Fan-Out
    ax = axes[2]
    m150u = m150.drop_duplicates(subset=["num_dests"]).sort_values("num_dests")
    m75u = m75.drop_duplicates(subset=["num_dests"]).sort_values("num_dests")
    ax.plot(m150u["num_dests"], m150u["effective_fanout_bw_gbs"], "-o", color=C150, lw=2.3, ms=5.5, label="e150 Effective Fan-Out (GB/s)")
    ax.plot(m75u["num_dests"], m75u["effective_fanout_bw_gbs"], "-s", color=C75, lw=2.3, ms=5.5, label="e75 Effective Fan-Out (GB/s)")
    ax.set_title("C. Hardware Multicast Effective Bandwidth (1 -> N Cores)")
    ax.set_xlabel("Multicast Receiver Core Count (N)")
    ax.set_ylabel("Effective Fan-Out Bandwidth (GB/s)")
    ax.grid(True); ax.legend(fontsize=8.5)

    fig.savefig(PLOTS / "02_fabric_bisection_and_multicast.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_01_torus_hop_maps()
    plot_02_fabric_and_multicast()
    print("Exp 03 plots generated.")
