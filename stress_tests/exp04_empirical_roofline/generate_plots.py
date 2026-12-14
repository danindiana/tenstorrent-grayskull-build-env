#!/usr/bin/env python3
"""Generate publication-grade Empirical Roofline plots for Exp 04 (e150 vs e75)."""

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
C150, C75, CGRN, CYEL, CPUR = "#58a6ff", "#f78166", "#3fb950", "#d29922", "#bc8cff"


def plot_01_empirical_roofline():
    r150 = pd.read_csv(DATA / "roofline_e150.csv")
    r75 = pd.read_csv(DATA / "roofline_e75.csv")

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), sharey=True)
    fig.suptitle(
        "Exp 04: Empirical Hardware Roofline — Grayskull e150 (108c / 102.4 GB/s) vs e75 (88c / 85 GB/s)",
        fontsize=13.5, fontweight="bold", y=1.01
    )

    oi_x = np.logspace(1, 3.6, 300)
    specs = [
        (r150, axes[0], "Grayskull e150 (108 cores, 1202 MHz)", 102.4, 125.0, 56.7),
        (r75,  axes[1], "Grayskull e75 (88 cores, 1000 MHz)",    85.0,  84.1, 37.8),
    ]
    colors = {"BFP4": CGRN, "BFP8": C150, "BF16": C75}

    for df, ax, title, bw_peak, lofi_peak, hifi4_peak in specs:
        # Theoretical roofline envelopes (from our measured bare-metal FPU ceilings + LPDDR4 spec)
        roof_lo = np.minimum(lofi_peak, (bw_peak * oi_x) / 1000.0)
        roof_hi = np.minimum(hifi4_peak, (bw_peak * oi_x) / 1000.0)
        ax.plot(oi_x, roof_lo, "-", color="#8b949e", lw=1.8, alpha=0.85, label=f"Ceiling: {bw_peak:.0f} GB/s & {lofi_peak:.0f} TF (LoFi)")
        ax.plot(oi_x, roof_hi, "--", color="#6e7681", lw=1.4, alpha=0.85, label=f"Ceiling: {hifi4_peak:.0f} TF (HiFi4)")

        inter = df[df["layout_mode"] == "interleaved_dram"]
        shard = df[df["layout_mode"] == "dram_width_sharded"]

        for dt in ["BFP4", "BFP8", "BF16"]:
            sub_lo = inter[(inter["dtype"] == dt) & (inter["fidelity"] == "LoFi")].sort_values("arith_intensity_fpb")
            sub_hi = inter[(inter["dtype"] == dt) & (inter["fidelity"] == "HiFi4")].sort_values("arith_intensity_fpb")
            ax.plot(sub_lo["arith_intensity_fpb"], sub_lo["achieved_tflops"], "-o", color=colors[dt], lw=2.0, ms=5, label=f"Interleaved {dt} LoFi")
            ax.plot(sub_hi["arith_intensity_fpb"], sub_hi["achieved_tflops"], ":x", color=colors[dt], lw=1.5, ms=5, label=f"Interleaved {dt} HiFi4")

        # Highlight 8-Bank DRAM WIDTH_SHARDED points (hugs the LPDDR4 roofline!)
        ax.scatter(shard["arith_intensity_fpb"], shard["achieved_tflops"], s=140, marker="*",
                   color=CYEL, edgecolor="#0d1117", zorder=10, label="8-Bank DRAM WIDTH_SHARDED (M=32)")
        for _, r in shard.iterrows():
            ax.annotate(f"{r['dtype']}\n{r['achieved_dram_gbs']:.0f} GB/s",
                        (r["arith_intensity_fpb"], r["achieved_tflops"]),
                        textcoords="offset points", xytext=(8, -14), fontsize=8, color=CYEL, fontweight="bold")

        ridge_lo = (lofi_peak * 1000.0) / bw_peak
        ax.axvline(ridge_lo, color=CPUR, ls=":", lw=1.3, alpha=0.8)
        ax.text(ridge_lo * 0.92, 1.3, f"Ridge\n{ridge_lo:.0f} F/B", color=CPUR, ha="right", fontsize=8.5, fontweight="bold")

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(20, 4000); ax.set_ylim(1.0, 170)
        ax.set_title(title)
        ax.set_xlabel("Operational Intensity (FLOPs / Byte, log)")
        ax.grid(True, which="both")
        ax.legend(loc="lower right", fontsize=7.6, ncol=2)

    axes[0].set_ylabel("Achieved Throughput (TFLOPS, log)")
    fig.savefig(PLOTS / "01_empirical_roofline_e150_vs_e75.png")
    plt.close(fig)


def plot_02_sharded_vs_interleaved_and_fidelity():
    r150 = pd.read_csv(DATA / "roofline_e150.csv")
    r75 = pd.read_csv(DATA / "roofline_e75.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    fig.suptitle(
        "Exp 04: 8-Bank DRAM WIDTH_SHARDED Bandwidth Unlock & Math-Fidelity Throughput Scaling (M=4096)",
        fontsize=13, fontweight="bold", y=1.02
    )

    # A: Sharded vs Interleaved DRAM BW at M=32
    ax = axes[0]
    dts = ["BFP4", "BFP8", "BF16"]
    x = np.arange(len(dts))
    w = 0.20
    sh150 = [r150[(r150["layout_mode"]=="dram_width_sharded") & (r150["dtype"]==d)]["achieved_dram_gbs"].values[0] for d in dts]
    in150 = [r150[(r150["layout_mode"]=="interleaved_dram") & (r150["dtype"]==d) & (r150["M"]==32) & (r150["fidelity"]=="LoFi")]["achieved_dram_gbs"].values[0] for d in dts]
    sh75  = [r75[(r75["layout_mode"]=="dram_width_sharded") & (r75["dtype"]==d)]["achieved_dram_gbs"].values[0] for d in dts]
    in75  = [r75[(r75["layout_mode"]=="interleaved_dram") & (r75["dtype"]==d) & (r75["M"]==32) & (r75["fidelity"]=="LoFi")]["achieved_dram_gbs"].values[0] for d in dts]

    ax.bar(x - 1.5*w, sh150, w, color=C150, label="e150 DRAM WIDTH_SHARDED")
    ax.bar(x - 0.5*w, in150, w, color="#1f6feb", alpha=0.65, label="e150 Interleaved DRAM")
    ax.bar(x + 0.5*w, sh75,  w, color=C75, label="e75 DRAM WIDTH_SHARDED")
    ax.bar(x + 1.5*w, in75,  w, color="#da3633", alpha=0.65, label="e75 Interleaved DRAM")
    ax.axhline(102.4, color=C150, ls=":", lw=1.2, alpha=0.7)
    ax.axhline(85.0,  color=C75,  ls=":", lw=1.2, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(dts)
    ax.set_title("A. Decode (M=32) Effective DRAM Bandwidth: Sharded vs Interleaved")
    ax.set_ylabel("Effective DRAM Bandwidth (GB/s)")
    ax.grid(True, axis="y"); ax.legend(fontsize=8)

    # B: Fidelity sweep at M=4096 across dtypes
    ax = axes[1]
    fids = ["LoFi", "HiFi2", "HiFi3", "HiFi4"]
    x2 = np.arange(len(fids))
    for df, card, ls, mk in [(r150, "e150", "-", "o"), (r75, "e75", "--", "s")]:
        for dt, col in [("BFP4", CGRN), ("BFP8", C150), ("BF16", C75)]:
            sub = df[(df["layout_mode"]=="interleaved_dram") & (df["M"]==4096) & (df["dtype"]==dt)].set_index("fidelity").loc[fids]
            ax.plot(x2, sub["achieved_tflops"], ls + mk, color=col, lw=2.0, ms=5, label=f"{card} {dt}")
    ax.set_xticks(x2); ax.set_xticklabels(fids)
    ax.set_title("B. Large-GEMM (4096×2048×2048) Throughput vs Math Fidelity")
    ax.set_ylabel("Achieved Throughput (TFLOPS)")
    ax.grid(True); ax.legend(fontsize=8, ncol=2)

    fig.savefig(PLOTS / "02_sharded_dram_and_fidelity.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_01_empirical_roofline()
    plot_02_sharded_vs_interleaved_and_fidelity()
    print("Exp 04 plots generated.")
