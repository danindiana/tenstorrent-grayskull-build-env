#!/usr/bin/env python3
"""Generate publication-grade diagrams and plots for the Grayskull Per-Core Saturation
& PCIe Telemetry Stress Suite (e150 vs e75)."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
PLOTS = BASE / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "grid.color": "#21262d",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
})

C_E150 = "#58a6ff"
C_E150_ALT = "#1f6feb"
C_E75 = "#f78166"
C_E75_ALT = "#da3633"
C_GREEN = "#3fb950"
C_YELLOW = "#d29922"
C_PURPLE = "#bc8cff"


def plot_01_die_heatmaps():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [12, 11]})
    fig.suptitle(
        "Phase 1: Per-Core Tensix Die Uniformity Heatmap (Custom TT-Metalium L1 FPU Kernel, LoFi)",
        fontsize=14, fontweight="bold", y=1.01
    )

    specs = [
        ("e150", 12, 9, "Grayskull e150 (12x9 = 108/108 Cores Verified | 1202 MHz | PCIe Gen4 x16)", "viridis"),
        ("e75", 11, 8, "Grayskull e75 (11x8 = 88/88 Cores Verified | 1000 MHz | PCIe Gen3 x4)", "plasma"),
    ]
    for ax, (card, nx, ny, title, cmap) in zip(axes, specs):
        df = pd.read_csv(DATA / f"per_core_{card}.csv")
        grid = np.zeros((ny, nx))
        for _, r in df.iterrows():
            grid[int(r["y"]), int(r["x"])] = float(r["gflops"])

        vmin, vmax = np.percentile(grid, 2), np.percentile(grid, 98)
        im = ax.imshow(grid, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
        cbar.set_label("Single-Core Throughput (GFLOPS)")

        mean_v, std_v = grid.mean(), grid.std()
        cv = 100.0 * std_v / mean_v
        ax.set_title(f"{title}\nMean={mean_v:.1f} GF | Std={std_v:.2f} GF (CV={cv:.2f}%) | Min={grid.min():.1f} | Max={grid.max():.1f}", fontsize=10.5)
        ax.set_xlabel("Tensix Grid Column (X)")
        ax.set_ylabel("Tensix Grid Row (Y)")
        ax.set_xticks(range(nx))
        ax.set_yticks(range(ny))

        for y in range(ny):
            for x in range(nx):
                val = grid[y, x]
                txt_col = "#0d1117" if val > (vmin + 0.55 * (vmax - vmin)) else "#f0f6fc"
                ax.text(x, y, f"{val:.0f}", ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold")

    fig.savefig(PLOTS / "01_per_core_die_heatmaps.png")
    plt.close(fig)


def plot_02_core_scaling():
    e150 = pd.read_csv(DATA / "core_scaling_e150.csv")
    e75 = pd.read_csv(DATA / "core_scaling_e75.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    fig.suptitle(
        "Phase 2: Multi-Core Scaling Sweep (1 -> 108 Cores on e150 vs 1 -> 88 Cores on e75)",
        fontsize=14, fontweight="bold", y=1.02
    )

    # Panel A: Aggregate TFLOPS
    ax = axes[0]
    for df, card, c_lo, c_hi in [(e150, "e150 (108c)", C_E150, "#79c0ff"), (e75, "e75 (88c)", C_E75, "#ffa657")]:
        lo = df[df["fidelity"] == "LoFi"]
        hi = df[df["fidelity"] == "HiFi4"]
        ax.plot(lo["active_cores"], lo["agg_tflops"], "-o", color=c_lo, lw=2.3, ms=5, label=f"{card} LoFi")
        ax.plot(hi["active_cores"], hi["agg_tflops"], "--s", color=c_hi, lw=2.0, ms=4.5, label=f"{card} HiFi4")
    ax.set_title("A. Aggregate Compute Throughput")
    ax.set_xlabel("Active Tensix Cores")
    ax.set_ylabel("Aggregate Throughput (TFLOPS)")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    # Panel B: Parallel Scaling Efficiency
    ax = axes[1]
    for df, card, c_lo, c_hi in [(e150, "e150", C_E150, "#79c0ff"), (e75, "e75", C_E75, "#ffa657")]:
        lo = df[df["fidelity"] == "LoFi"]
        hi = df[df["fidelity"] == "HiFi4"]
        ax.plot(lo["active_cores"], lo["scaling_eff_pct"], "-o", color=c_lo, lw=2.2, ms=5, label=f"{card} LoFi")
        ax.plot(hi["active_cores"], hi["scaling_eff_pct"], "--s", color=c_hi, lw=2.0, ms=4.5, label=f"{card} HiFi4")
    ax.axhline(100.0, color="#8b949e", ls=":", lw=1.2)
    ax.set_ylim(88, 102)
    ax.set_title("B. Parallel Scaling Efficiency (vs 1 Core)")
    ax.set_xlabel("Active Tensix Cores")
    ax.set_ylabel("Scaling Efficiency (%)")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    # Panel C: GFLOPS/W Efficiency
    ax = axes[2]
    for df, card, c_lo, c_hi in [(e150, "e150", C_E150, "#79c0ff"), (e75, "e75", C_E75, "#ffa657")]:
        lo = df[df["fidelity"] == "LoFi"]
        hi = df[df["fidelity"] == "HiFi4"]
        ax.plot(lo["active_cores"], lo["gflops_per_watt"], "-o", color=c_lo, lw=2.2, ms=5, label=f"{card} LoFi (GF/W)")
        ax.plot(hi["active_cores"], hi["gflops_per_watt"], "--s", color=c_hi, lw=2.0, ms=4.5, label=f"{card} HiFi4 (GF/W)")
    ax.set_title("C. Compute Energy Efficiency (GFLOPS / Watt)")
    ax.set_xlabel("Active Tensix Cores")
    ax.set_ylabel("Efficiency (GFLOPS / W)")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    fig.savefig(PLOTS / "02_core_count_scaling_and_efficiency.png")
    plt.close(fig)


def plot_03_sustained_burn():
    e150 = pd.read_csv(DATA / "sustained_e150.csv")
    e75 = pd.read_csv(DATA / "sustained_e75.csv")

    # Concatenate LoFi (0-20s) + HiFi4 (20-40s) timeline per card
    def stitch(df):
        lo = df[df["fidelity"] == "LoFi"].copy()
        hi = df[df["fidelity"] == "HiFi4"].copy()
        offset = lo["elapsed_s"].max() if len(lo) else 0.0
        hi["t_abs"] = hi["elapsed_s"] + offset
        lo["t_abs"] = lo["elapsed_s"]
        return pd.concat([lo, hi], ignore_index=True), offset

    s150, split150 = stitch(e150)
    s75, split75 = stitch(e75)
    split_x = 0.5 * (split150 + split75)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
    fig.suptitle(
        "Phase 3: Sustained 100% All-Core Saturation Burn (20s LoFi + 20s HiFi4 — e150 vs e75)",
        fontsize=14, fontweight="bold", y=0.99
    )

    # A: Sustained TFLOPS
    ax = axes[0, 0]
    ax.plot(s150["t_abs"], s150["agg_tflops"], "-o", color=C_E150, lw=2.2, ms=3.5, label="e150 (108 cores)")
    ax.plot(s75["t_abs"], s75["agg_tflops"], "-s", color=C_E75, lw=2.2, ms=3.5, label="e75 (88 cores)")
    ax.axvline(split_x, color=C_YELLOW, ls="--", lw=1.3, alpha=0.8)
    ax.text(split_x - 10, 110, "LoFi Burn", color=C_YELLOW, ha="center", fontweight="bold")
    ax.text(split_x + 10, 110, "HiFi4 Burn", color=C_YELLOW, ha="center", fontweight="bold")
    ax.set_title("A. Sustained Aggregate Throughput (TFLOPS)")
    ax.set_ylabel("Throughput (TFLOPS)")
    ax.grid(True)
    ax.legend()

    # B: Board Power vs TDP Ceiling
    ax = axes[0, 1]
    ax.plot(s150["t_abs"], s150["power_w"], "-o", color=C_E150, lw=2.2, ms=3.5, label="e150 Power (TDP limit = 170 W)")
    ax.plot(s75["t_abs"], s75["power_w"], "-s", color=C_E75, lw=2.2, ms=3.5, label="e75 Power (TDP limit = 56 W)")
    ax.axhline(56.0, color=C_E75_ALT, ls=":", lw=1.8, label="e75 56 W TDP Wall (ARC Governor Active)")
    ax.axvline(split_x, color=C_YELLOW, ls="--", lw=1.3, alpha=0.8)
    ax.set_title("B. ASIC Power Draw vs TDP Limit")
    ax.set_ylabel("Power (Watts)")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    # C: AICLK Modulation
    ax = axes[1, 0]
    ax.plot(s150["t_abs"], s150["aiclk_mhz"], "-o", color=C_E150, lw=2.2, ms=3.5, label="e150 AICLK (Locked 1202 MHz)")
    ax.plot(s75["t_abs"], s75["aiclk_mhz"], "-s", color=C_E75, lw=2.2, ms=3.5, label="e75 AICLK (TDP-modulated 962–1000 MHz)")
    ax.axvline(split_x, color=C_YELLOW, ls="--", lw=1.3, alpha=0.8)
    ax.set_title("C. Dynamic Clock Behavior (AICLK MHz)")
    ax.set_xlabel("Burn Elapsed Time (s)")
    ax.set_ylabel("AICLK (MHz)")
    ax.set_ylim(930, 1240)
    ax.grid(True)
    ax.legend(fontsize=8.5)

    # D: ASIC Temp & Vcore
    ax = axes[1, 1]
    l1, = ax.plot(s150["t_abs"], s150["temp_c"], "-o", color=C_E150, lw=2.2, ms=3.5, label="e150 Temp (°C)")
    l2, = ax.plot(s75["t_abs"], s75["temp_c"], "-s", color=C_E75, lw=2.2, ms=3.5, label="e75 Temp (°C)")
    ax.axhline(75.0, color="#ff7b72", ls=":", lw=1.4, label="Thermal Throttle Limit (75 °C)")
    ax.axvline(split_x, color=C_YELLOW, ls="--", lw=1.3, alpha=0.8)
    ax.set_title("D. ASIC Thermal Ramp & Core Voltage")
    ax.set_xlabel("Burn Elapsed Time (s)")
    ax.set_ylabel("ASIC Temperature (°C)")
    ax.set_ylim(20, 80)
    ax.grid(True)
    ax2 = ax.twinx()
    l3, = ax2.plot(s150["t_abs"], s150["vcore_v"], ":", color="#79c0ff", lw=1.8, label="e150 Vcore (0.860 V)")
    l4, = ax2.plot(s75["t_abs"], s75["vcore_v"], ":", color="#ffa657", lw=1.8, label="e75 Vcore (~0.755 V)")
    ax2.set_ylabel("Vcore (V)")
    ax2.set_ylim(0.70, 0.92)
    lines = [l1, l2, l3, l4]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8)

    fig.savefig(PLOTS / "03_sustained_burn_telemetry.png")
    plt.close(fig)


def plot_04_pcie_asymmetry():
    e150 = pd.read_csv(DATA / "pcie_sweep_e150.csv")
    e75 = pd.read_csv(DATA / "pcie_sweep_e75.csv")

    b150 = e150[e150["mode"] == "baseline_idle"]
    c150 = e150[e150["mode"] == "costress_allcore_fpu"]
    b75 = e75[e75["mode"] == "baseline_idle"]
    c75 = e75[e75["mode"] == "costress_allcore_fpu"]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6))
    fig.suptitle(
        "Phase 5: PCIe Gen4 x16 (e150 Direct CPU) vs Gen3 x4 (e75 Dual-Prom21 Chipset) — BW & RTT Asymmetry",
        fontsize=13.5, fontweight="bold", y=1.02
    )

    # Panel A: H2D and D2H Bandwidth
    ax = axes[0]
    ax.plot(b150["payload_kib"], b150["d2h_bw_gbs"], "-o", color=C_E150, lw=2.3, ms=5, label="e150 D2H (Gen4 x16)")
    ax.plot(b150["payload_kib"], b150["h2d_bw_gbs"], "--o", color="#79c0ff", lw=2.0, ms=4.5, label="e150 H2D (Gen4 x16)")
    ax.plot(b75["payload_kib"], b75["d2h_bw_gbs"], "-s", color=C_E75, lw=2.3, ms=5, label="e75 D2H (Gen3 x4)")
    ax.plot(b75["payload_kib"], b75["h2d_bw_gbs"], "--s", color="#ffa657", lw=2.0, ms=4.5, label="e75 H2D (Gen3 x4)")
    ax.axhline(3.94, color=C_E75_ALT, ls=":", lw=1.6, label="PCIe 3.0 x4 Wire Ceiling (3.94 GB/s)")
    ax.set_xscale("log", base=2)
    ax.set_title("A. DMA Bandwidth vs Payload Size")
    ax.set_xlabel("Transfer Payload Size (KiB, log2)")
    ax.set_ylabel("Bandwidth (GB/s)")
    ax.grid(True, which="both")
    ax.legend(fontsize=8)

    # Panel B: Full RTT Latency (log-log)
    ax = axes[1]
    ax.plot(b150["payload_kib"], b150["rtt_p50_us"], "-o", color=C_E150, lw=2.2, ms=5, label="e150 Baseline p50")
    ax.plot(c150["payload_kib"], c150["rtt_p99_us"], ":^", color="#79c0ff", lw=1.6, ms=4, label="e150 Co-Stress p99")
    ax.plot(b75["payload_kib"], b75["rtt_p50_us"], "-s", color=C_E75, lw=2.2, ms=5, label="e75 Baseline p50")
    ax.plot(c75["payload_kib"], c75["rtt_p99_us"], ":v", color="#ffa657", lw=1.6, ms=4, label="e75 Co-Stress p99")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("B. Round-Trip Latency (H2D + D2H RTT, log-log)")
    ax.set_xlabel("Transfer Payload Size (KiB, log2)")
    ax.set_ylabel("Round-Trip Latency (µs, log)")
    ax.grid(True, which="both")
    ax.legend(fontsize=8)

    # Panel C: Small-Payload RTT Zoom (2 - 128 KiB) highlighting Prom21 Daisy-Chain Tax
    ax = axes[2]
    sizes = [2, 8, 32, 128]
    x = np.arange(len(sizes))
    w = 0.20
    v_b150 = [b150[b150["payload_kib"] == s]["rtt_p50_us"].values[0] for s in sizes]
    v_c150 = [c150[c150["payload_kib"] == s]["rtt_p50_us"].values[0] for s in sizes]
    v_b75 = [b75[b75["payload_kib"] == s]["rtt_p50_us"].values[0] for s in sizes]
    v_c75 = [c75[c75["payload_kib"] == s]["rtt_p50_us"].values[0] for s in sizes]

    ax.bar(x - 1.5*w, v_b150, w, color=C_E150, label="e150 Idle")
    ax.bar(x - 0.5*w, v_c150, w, color="#79c0ff", label="e150 Co-Stress")
    ax.bar(x + 0.5*w, v_b75, w, color=C_E75, label="e75 Idle")
    ax.bar(x + 1.5*w, v_c75, w, color=C_E75_ALT, label="e75 Co-Stress")

    for i in range(len(sizes)):
        delta = v_b75[i] - v_b150[i]
        ax.text(x[i] + 1.0*w, max(v_b75[i], v_c75[i]) + 4, f"+{delta:.0f}µs", ha="center",
                fontsize=8, color="#ffa657", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} KiB" for s in sizes])
    ax.set_title("C. Small-Payload RTT (Prom21 2-Hop Penalty)")
    ax.set_xlabel("Payload Size")
    ax.set_ylabel("Median Round-Trip Time (µs)")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8)

    fig.savefig(PLOTS / "04_pcie_bandwidth_and_rtt_asymmetry.png")
    plt.close(fig)


def plot_05_dram_noc_streaming():
    e150 = pd.read_csv(DATA / "dram_stream_e150.csv")
    e75 = pd.read_csv(DATA / "dram_stream_e75.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    fig.suptitle(
        "Phase 4: All-Core Interleaved DRAM + 2D Torus NoC Streaming Saturation (e150 vs e75)",
        fontsize=13.5, fontweight="bold", y=1.02
    )

    ax = axes[0]
    ax.plot(e150["active_cores"], e150["dram_bw_gbs"], "-o", color=C_E150, lw=2.3, ms=5.5,
            label="e150 (3700 MT/s LPDDR4, 108 cores max)")
    ax.plot(e75["active_cores"], e75["dram_bw_gbs"], "-s", color=C_E75, lw=2.3, ms=5.5,
            label="e75 (3200 MT/s LPDDR4, 88 cores max)")
    ax.set_title("A. Sustained Aggregate DRAM + NoC Streaming Bandwidth")
    ax.set_xlabel("Active Tensix Cores")
    ax.set_ylabel("Aggregate Read+Write Bandwidth (GB/s)")
    ax.grid(True)
    ax.legend()

    ax = axes[1]
    ax.plot(e150["active_cores"], e150["avg_power_w"], "-o", color=C_E150, lw=2.3, ms=5.5, label="e150 Power (W)")
    ax.plot(e75["active_cores"], e75["avg_power_w"], "-s", color=C_E75, lw=2.3, ms=5.5, label="e75 Power (W)")
    ax.set_title("B. Power Draw Under DRAM + NoC Streaming Stress")
    ax.set_xlabel("Active Tensix Cores")
    ax.set_ylabel("Board Power (W)")
    ax.grid(True)
    ax.legend()

    fig.savefig(PLOTS / "05_dram_noc_streaming_saturation.png")
    plt.close(fig)


def plot_06_full_timeline():
    t150 = pd.read_csv(DATA / "telemetry_e150.csv")
    t75 = pd.read_csv(DATA / "telemetry_e75.csv")

    fig, axes = plt.subplots(3, 1, figsize=(15, 9.5), sharex=False)
    fig.suptitle(
        "Complete 10 Hz Lock-Free Sysfs/Hwmon Telemetry Across All 5 Stress Phases (AER = 0/0/0 Throughout)",
        fontsize=13.5, fontweight="bold", y=0.99
    )

    # Panel 1: Power
    ax = axes[0]
    ax.plot(t150["elapsed_s"], t150["power_w"], color=C_E150, lw=1.8, label="e150 Power (W) | 16.0 GT/s x16 locked")
    ax.plot(t75["elapsed_s"], t75["power_w"], color=C_E75, lw=1.8, label="e75 Power (W) | 8.0 GT/s x4 locked")
    ax.axhline(56.0, color=C_E75_ALT, ls=":", lw=1.3, label="e75 56 W TDP Ceiling")
    ax.set_ylabel("Power (W)")
    ax.set_title("A. Real-Time Board Power Profile")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Temperature
    ax = axes[1]
    ax.plot(t150["elapsed_s"], t150["temp_c"], color=C_E150, lw=1.8, label="e150 ASIC Temp (°C)")
    ax.plot(t75["elapsed_s"], t75["temp_c"], color=C_E75, lw=1.8, label="e75 ASIC Temp (°C)")
    ax.axhline(75.0, color="#ff7b72", ls=":", lw=1.3, label="75 °C Thermal Limit")
    ax.set_ylabel("Temp (°C)")
    ax.set_title("B. Real-Time ASIC Thermal Trajectory")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel 3: AICLK + PCIe Link Stability
    ax = axes[2]
    ax.plot(t150["elapsed_s"], t150["aiclk_mhz"], color=C_E150, lw=1.8, label="e150 AICLK (MHz) — Constant 1202 MHz")
    ax.plot(t75["elapsed_s"], t75["aiclk_mhz"], color=C_E75, lw=1.8, label="e75 AICLK (MHz) — TDP Governor 962–1000 MHz")
    ax.set_ylabel("AICLK (MHz)")
    ax.set_xlabel("Sweep Elapsed Time (s)")
    ax.set_title("C. AICLK Frequency & PCIe Link Integrity (Zero Link Retrains, Zero AER Errors)")
    ax.set_ylim(920, 1250)
    ax.grid(True)
    ax.legend(loc="center right", fontsize=8.5)

    fig.savefig(PLOTS / "06_full_session_telemetry_timeline.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_01_die_heatmaps()
    plot_02_core_scaling()
    plot_03_sustained_burn()
    plot_04_pcie_asymmetry()
    plot_05_dram_noc_streaming()
    plot_06_full_timeline()
    print("Generated 6 plots in", PLOTS)
