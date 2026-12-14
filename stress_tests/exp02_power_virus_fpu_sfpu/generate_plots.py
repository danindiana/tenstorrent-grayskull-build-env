#!/usr/bin/env python3
"""Generate publication-grade plots for Exp 02: Dual-Engine Power Virus & 20 Hz dI/dt Transient."""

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
C150, C75, CYEL = "#58a6ff", "#f78166", "#d29922"


def plot_01_profile_comparison():
    p150 = pd.read_csv(DATA / "profiles_e150.csv")
    p75 = pd.read_csv(DATA / "profiles_e75.csv")
    profs = ["mxu_lofi", "mxu_hifi4", "sfpu_vector", "power_virus_full"]
    labels = ["Pure MXU\n(LoFi)", "Pure MXU\n(HiFi4)", "Pure SFPU\n(exp+gelu+sqrt)", "Interleaved\nMXU+SFPU+NoC"]

    p150 = p150.set_index("profile").loc[profs]
    p75 = p75.set_index("profile").loc[profs]
    x = np.arange(len(profs))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(
        "Exp 02: Engine-Level Power, Current & Voltage Droop Characterization (Why Pure MXU Beats Interleaved MXU+SFPU)",
        fontsize=13, fontweight="bold", y=1.02
    )

    # A: Peak Power
    ax = axes[0]
    b1 = ax.bar(x - w/2, p150["peak_power_w"], w, color=C150, label="e150 (108c, 170W TDP)")
    b2 = ax.bar(x + w/2, p75["peak_power_w"], w, color=C75, label="e75 (88c, 56W TDP)")
    ax.axhline(56.0, color="#da3633", ls=":", lw=1.5, label="e75 56W TDP Wall")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.0f}W", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_title("A. Peak Board Power by Execution Engine")
    ax.set_ylabel("Peak Power (W)")
    ax.grid(True, axis="y"); ax.legend(fontsize=8)

    # B: Peak Current (Amps)
    ax = axes[1]
    b1 = ax.bar(x - w/2, p150["peak_curr_a"], w, color=C150, label="e150 Peak Current (A)")
    b2 = ax.bar(x + w/2, p75["peak_curr_a"], w, color=C75, label="e75 Peak Current (A)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.8, f"{b.get_height():.0f}A", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 120)
    ax.set_title("B. Peak Silicon Rail Current (TDC)")
    ax.set_ylabel("Peak Current (A)")
    ax.grid(True, axis="y"); ax.legend(fontsize=8)

    # C: Vcore Droop (mV) & dI/dt
    ax = axes[2]
    b1 = ax.bar(x - w/2, p150["vcore_droop_mv"], w, color=C150, label="e150 Vcore Span (mV)")
    b2 = ax.bar(x + w/2, p75["vcore_droop_mv"], w, color=C75, label="e75 Vcore Span (mV)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, f"{b.get_height():.0f}mV", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 25)
    ax.set_title("C. Vcore Dynamic Voltage Excursion (mV)")
    ax.set_ylabel("Vcore Span (mV)")
    ax.grid(True, axis="y"); ax.legend(fontsize=8)

    fig.savefig(PLOTS / "01_engine_power_and_droop.png")
    plt.close(fig)


def plot_02_20hz_transients():
    t150 = pd.read_csv(DATA / "telemetry_20hz_e150.csv")
    t75 = pd.read_csv(DATA / "telemetry_20hz_e75.csv")

    fig, axes = plt.subplots(3, 1, figsize=(15, 9.5), sharex=False)
    fig.suptitle(
        "Exp 02: 20 Hz High-Resolution Current, Vcore & AICLK Transient Trace (All 4 Regimes + 6x dI/dt Steps)",
        fontsize=13.5, fontweight="bold", y=0.99
    )

    ax = axes[0]
    ax.plot(t150["elapsed_s"], t150["curr_a"], color=C150, lw=1.4, label="e150 Current (A) — Peak 104 A (418 A/s)")
    ax.plot(t75["elapsed_s"], t75["curr_a"], color=C75, lw=1.4, label="e75 Current (A) — Peak 74 A (159 A/s)")
    ax.set_ylabel("Current (A)")
    ax.set_title("A. 20 Hz Rail Current Trace (Showing 6x 2s Idle <-> Load Steps at Right)")
    ax.grid(True); ax.legend(loc="upper right", fontsize=8.5)

    ax = axes[1]
    ax.plot(t150["elapsed_s"], t150["vcore_v"], color=C150, lw=1.5, label="e150 Vcore (0.858–0.862 V, Tight Regulation)")
    ax.plot(t75["elapsed_s"], t75["vcore_v"], color=C75, lw=1.5, label="e75 Vcore (0.744–0.764 V, Active ARC V/F Droop)")
    ax.set_ylabel("Vcore (V)")
    ax.set_title("B. Core Voltage (Vcore) Transient Response")
    ax.grid(True); ax.legend(loc="center right", fontsize=8.5)

    ax = axes[2]
    ax.plot(t150["elapsed_s"], t150["aiclk_mhz"], color=C150, lw=1.5, label="e150 AICLK (Locked 1202 MHz)")
    ax.plot(t75["elapsed_s"], t75["aiclk_mhz"], color=C75, lw=1.5, label="e75 AICLK (964–1000 MHz)")
    ax.set_xlabel("Elapsed Time (s)")
    ax.set_ylabel("AICLK (MHz)")
    ax.set_ylim(930, 1240)
    ax.set_title("C. AICLK Response Across Engine Regimes & Load Steps (AER = 0 Throughout)")
    ax.grid(True); ax.legend(loc="center right", fontsize=8.5)

    fig.savefig(PLOTS / "02_20hz_didt_transients.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_01_profile_comparison()
    plot_02_20hz_transients()
    print("Exp 02 plots generated.")
