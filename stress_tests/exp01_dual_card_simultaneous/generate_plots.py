#!/usr/bin/env python3
"""Generate publication-grade plots for Exp 01: Simultaneous 196-Core Saturation,
Chassis Thermal Cross-Coupling, and Directional Host-Routed P2P."""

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
C150, C75, CSUM, CYEL = "#58a6ff", "#f78166", "#3fb950", "#d29922"


def plot_01_simultaneous_timeline():
    tel = pd.read_csv(DATA / "dual_telemetry.csv")
    burn = pd.read_csv(DATA / "burn_windows.csv")

    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=False)
    fig.suptitle(
        "Exp 01: Simultaneous 196-Core Dual-Card Saturation (Solo vs Dual Burn — Thermal Cross-Coupling & Power)",
        fontsize=13.5, fontweight="bold", y=0.99
    )

    # Phase spans on telemetry
    phases = [
        ("solo_e150_lofi", "Solo e150\n(15s)", "#1f6feb"),
        ("solo_e75_lofi", "Solo e75\n(15s)", "#da3633"),
        ("dual_196c_lofi", "Dual 196c LoFi\n(30s | ~210 TF)", "#238636"),
        ("dual_196c_hifi4", "Dual 196c HiFi4\n(20s | ~95 TF)", "#8957e5"),
    ]

    # Panel 1: Power
    ax = axes[0]
    ax.plot(tel["elapsed_s"], tel["total_power_w"], color=CSUM, lw=2.2, label="Combined Dual-Card Power (W)")
    ax.plot(tel["elapsed_s"], tel["e150_power_w"], color=C150, lw=1.7, label="e150 Power (W)")
    ax.plot(tel["elapsed_s"], tel["e75_power_w"], color=C75, lw=1.7, label="e75 Power (W)")
    for ph, lbl, col in phases:
        sub = tel[tel["phase"] == ph]
        if len(sub):
            x0, x1 = sub["elapsed_s"].min(), sub["elapsed_s"].max()
            ax.axvspan(x0, x1, color=col, alpha=0.12)
            ax.text(0.5*(x0+x1), 156, lbl, ha="center", va="top", fontsize=8.5, fontweight="bold", color="#e6edf3")
    ax.set_ylabel("Power (W)")
    ax.set_ylim(0, 165)
    ax.set_title("A. Real-Time Dual-Card & Combined Board Power (Peak ~149 W Combined)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Temperature (Chassis Thermal Cross-Coupling)
    ax = axes[1]
    ax.plot(tel["elapsed_s"], tel["e150_temp_c"], color=C150, lw=2.0, label="e150 ASIC Temp (°C)")
    ax.plot(tel["elapsed_s"], tel["e75_temp_c"], color=C75, lw=2.0, label="e75 ASIC Temp (°C)")
    for ph, _, col in phases:
        sub = tel[tel["phase"] == ph]
        if len(sub):
            ax.axvspan(sub["elapsed_s"].min(), sub["elapsed_s"].max(), color=col, alpha=0.10)
    ax.set_ylabel("ASIC Temp (°C)")
    ax.set_title("B. Chassis Thermal Cross-Coupling (Idle e75 Heats +2.3°C During Solo e150 Burn; Reaches 53.9°C Dual)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel 3: AICLK + Combined TFLOPS bar comparison
    ax = axes[2]
    ax.plot(tel["elapsed_s"], tel["e150_aiclk"], color=C150, lw=1.9, label="e150 AICLK (Locked 1202 MHz)")
    ax.plot(tel["elapsed_s"], tel["e75_aiclk"], color=C75, lw=1.9, label="e75 AICLK (962–1000 MHz TDP Governor)")
    for ph, _, col in phases:
        sub = tel[tel["phase"] == ph]
        if len(sub):
            ax.axvspan(sub["elapsed_s"].min(), sub["elapsed_s"].max(), color=col, alpha=0.10)
    ax.set_xlabel("Experiment Elapsed Time (s)")
    ax.set_ylabel("AICLK (MHz)")
    ax.set_ylim(930, 1240)
    ax.set_title("C. Dual-Card Clock Stability Under 196-Core Simultaneous Burn")
    ax.grid(True)
    ax.legend(loc="center right", fontsize=8.5)

    fig.savefig(PLOTS / "01_simultaneous_196core_thermal_power.png")
    plt.close(fig)


def plot_02_p2p_asymmetry():
    df = pd.read_csv(DATA / "p2p_sweep.csv")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    fig.suptitle(
        "Exp 01: Host-Routed Card-to-Card P2P Asymmetry (e150 [Gen4 x16] <-> Host <-> e75 [Dual-Prom21 Gen3 x4])",
        fontsize=13, fontweight="bold", y=1.02
    )

    # A: Directional Bandwidth
    ax = axes[0]
    ax.plot(df["payload_kib"], df["e75_to_e150_bw_gbs"], "-o", color=CSUM, lw=2.3, ms=5.5, label="e75 -> Host -> e150 (Faster!)")
    ax.plot(df["payload_kib"], df["e150_to_e75_bw_gbs"], "-s", color=C75, lw=2.3, ms=5.5, label="e150 -> Host -> e75 (H2D-Capped)")
    ax.plot(df["payload_kib"], df["roundtrip_bidir_gbs"], "--^", color=C150, lw=1.8, ms=4.5, label="Ping-Pong Aggregate BW")
    ax.set_xscale("log", base=2)
    ax.set_title("A. Directional P2P Bandwidth (GB/s)")
    ax.set_xlabel("Payload Size (KiB, log2)")
    ax.set_ylabel("Effective Bandwidth (GB/s)")
    ax.grid(True, which="both")
    ax.legend(fontsize=8.5)

    # B: Asymmetry Ratio
    ax = axes[1]
    x = np.arange(len(df))
    bars = ax.bar(x, df["dir_ratio_e75to150_over_150to75"], color=CYEL, alpha=0.9)
    ax.axhline(1.0, color="#8b949e", ls=":", lw=1.2)
    for b, v in zip(bars, df["dir_ratio_e75to150_over_150to75"]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.04, f"{v:.2f}x", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(k)}K" if k < 1024 else f"{int(k//1024)}M" for k in df["payload_kib"]])
    ax.set_ylim(0, 2.05)
    ax.set_title("B. Directional Speedup: (e75->e150) / (e150->e75)")
    ax.set_xlabel("Payload Size")
    ax.set_ylabel("Speedup Factor (x)")
    ax.grid(True, axis="y")

    # C: Directional Latency (log-log)
    ax = axes[2]
    ax.plot(df["payload_kib"], df["e150_to_e75_p50_us"], "-s", color=C75, lw=2.2, ms=5, label="e150 -> e75 p50 (µs)")
    ax.plot(df["payload_kib"], df["e75_to_e150_p50_us"], "-o", color=CSUM, lw=2.2, ms=5, label="e75 -> e150 p50 (µs)")
    ax.plot(df["payload_kib"], df["roundtrip_p50_us"], "--^", color=C150, lw=1.8, ms=4.5, label="Full Round-Trip p50 (µs)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("C. Inter-Card Transfer Latency (log-log)")
    ax.set_xlabel("Payload Size (KiB, log2)")
    ax.set_ylabel("Latency (µs, log)")
    ax.grid(True, which="both")
    ax.legend(fontsize=8.5)

    fig.savefig(PLOTS / "02_directional_p2p_asymmetry.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_01_simultaneous_timeline()
    plot_02_p2p_asymmetry()
    print("Exp 01 plots generated.")
