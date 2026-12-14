#!/usr/bin/env python3
"""Generate publication-grade plots for Exp 08: Pure C++20 Off-the-Shelf NN Saturation Suite
(GRU, LSTM, 6-Layer SwiGLU Transformer, 8-Layer GELU ResMLP, 4D Tensor BMM, & Dual-Card 196c)."""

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


def plot_01_gru_lstm():
    d150 = pd.read_csv(DATA / "nn_benchmarks_e150.csv")
    d75 = pd.read_csv(DATA / "nn_benchmarks_e75.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5))
    fig.suptitle(
        "Exp 08: Pure C++20 Multi-Layer GRU & LSTM Saturation (4 Layers, H=1024, 100% On-Device Unrolling)",
        fontsize=13.5, fontweight="bold", y=1.02
    )

    # Panel A: B=32 Sharded+L1 vs Interleaved Decode Throughput (k tok/s)
    ax = axes[0]
    cats = ["GRU\nSharded+L1", "GRU\nInterleaved", "LSTM\nSharded+L1", "LSTM\nInterleaved"]
    def get_b32(df, arch, var):
        sub = df[(df["architecture"] == arch) & (df["variant"] == var) & (df["dtype"] == "BFP8") & (df["batch_or_seq"] == 32)]
        return float(sub["throughput_val"].values[0]) / 1000.0 if len(sub) else 0.0

    v150 = [get_b32(d150, "GRU", "dram_sharded_L1"), get_b32(d150, "GRU", "interleaved"),
            get_b32(d150, "LSTM", "dram_sharded_L1"), get_b32(d150, "LSTM", "interleaved")]
    v75 = [get_b32(d75, "GRU", "dram_sharded_L1"), get_b32(d75, "GRU", "interleaved"),
           get_b32(d75, "LSTM", "dram_sharded_L1"), get_b32(d75, "LSTM", "interleaved")]
    x = np.arange(len(cats)); w = 0.36
    b1 = ax.bar(x - w/2, v150, w, color=C150, label="e150 (108c, BFP8)")
    b2 = ax.bar(x + w/2, v75, w, color=C75, label="e75 (88c, BFP8)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, f"{b.get_height():.1f}k", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_title("A. B=32 Decode: Sharded+L1 vs Interleaved")
    ax.set_ylabel("Throughput (k tokens / sec)")
    ax.grid(True, axis="y"); ax.legend(fontsize=8.5)

    # Panel B: Batch Scaling (B=32..1024) Achieved TFLOPS
    ax = axes[1]
    for df, card, c_g, c_l in [(d150, "e150", C150, "#79c0ff"), (d75, "e75", C75, "#ffa657")]:
        g = df[(df["architecture"] == "GRU") & (df["variant"] == "interleaved")].sort_values("batch_or_seq")
        l = df[(df["architecture"] == "LSTM") & (df["variant"] == "interleaved")].sort_values("batch_or_seq")
        ax.plot(g["batch_or_seq"], g["achieved_tflops"], "-o", color=c_g, lw=2.2, ms=5, label=f"{card} GRU (3 gates)")
        ax.plot(l["batch_or_seq"], l["achieved_tflops"], "--s", color=c_l, lw=2.0, ms=4.5, label=f"{card} LSTM (4 gates)")
    ax.set_xscale("log", base=2)
    ax.set_title("B. RNN Compute Scaling Across Batch Size (BFP8)")
    ax.set_xlabel("Batch Size (B, log2)")
    ax.set_ylabel("End-to-End Throughput (TFLOPS)")
    ax.grid(True, which="both"); ax.legend(fontsize=8.2)

    # Panel C: Energy Efficiency (GFLOPS/W)
    ax = axes[2]
    for df, card, c_g, c_l in [(d150, "e150", C150, "#79c0ff"), (d75, "e75", C75, "#ffa657")]:
        g = df[(df["architecture"] == "GRU") & (df["variant"] == "interleaved")].sort_values("batch_or_seq")
        l = df[(df["architecture"] == "LSTM") & (df["variant"] == "interleaved")].sort_values("batch_or_seq")
        ax.plot(g["batch_or_seq"], g["gflops_per_watt"], "-o", color=c_g, lw=2.2, ms=5, label=f"{card} GRU GF/W")
        ax.plot(l["batch_or_seq"], l["gflops_per_watt"], "--s", color=c_l, lw=2.0, ms=4.5, label=f"{card} LSTM GF/W")
    ax.set_xscale("log", base=2)
    ax.set_title("C. RNN Energy Efficiency (GFLOPS / Watt)")
    ax.set_xlabel("Batch Size (B, log2)")
    ax.set_ylabel("Efficiency (GFLOPS / W)")
    ax.grid(True, which="both"); ax.legend(fontsize=8.2)

    fig.savefig(PLOTS / "01_gru_vs_lstm_scaling_and_sharding.png")
    plt.close(fig)


def plot_02_transformer_resmlp_tensor4d():
    d150 = pd.read_csv(DATA / "nn_benchmarks_e150.csv")
    d75 = pd.read_csv(DATA / "nn_benchmarks_e75.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5))
    fig.suptitle(
        "Exp 08: 6-Layer SwiGLU Transformer, 8-Layer GELU ResMLP & 4D Batched Tensor Contractions (Pure C++20)",
        fontsize=13, fontweight="bold", y=1.02
    )

    # Panel A: 6L Transformer vs SeqLen
    ax = axes[0]
    for df, card, c1, c2 in [(d150, "e150", C150, "#79c0ff"), (d75, "e75", C75, "#ffa657")]:
        b8 = df[(df["architecture"] == "Transformer") & (df["dtype"] == "BFP8")].sort_values("batch_or_seq")
        b16 = df[(df["architecture"] == "Transformer") & (df["dtype"] == "BF16")].sort_values("batch_or_seq")
        ax.plot(b8["batch_or_seq"], b8["achieved_tflops"], "-o", color=c1, lw=2.2, ms=5, label=f"{card} Tx BFP8")
        ax.plot(b16["batch_or_seq"], b16["achieved_tflops"], "--s", color=c2, lw=1.9, ms=4.5, label=f"{card} Tx BF16")
    ax.set_xscale("log", base=2)
    ax.set_title("A. 6-Layer Pre-RMSNorm SwiGLU Transformer (D=1024)")
    ax.set_xlabel("Sequence Length (S, log2)")
    ax.set_ylabel("End-to-End Throughput (TFLOPS)")
    ax.grid(True, which="both"); ax.legend(fontsize=8.2)

    # Panel B: 8L ResMLP (D=2048) vs Batch Size
    ax = axes[1]
    for df, card, c1, c2 in [(d150, "e150", C150, CGRN), (d75, "e75", C75, CYEL)]:
        b4 = df[(df["architecture"] == "ResMLP") & (df["dtype"] == "BFP4")].sort_values("batch_or_seq")
        b8 = df[(df["architecture"] == "ResMLP") & (df["dtype"] == "BFP8")].sort_values("batch_or_seq")
        ax.plot(b4["batch_or_seq"], b4["achieved_tflops"], "-o", color=c2, lw=2.2, ms=5, label=f"{card} ResMLP BFP4")
        ax.plot(b8["batch_or_seq"], b8["achieved_tflops"], "--s", color=c1, lw=2.0, ms=4.5, label=f"{card} ResMLP BFP8")
    ax.set_xscale("log", base=2)
    ax.set_title("B. 8-Layer GELU+LayerNorm ResMLP (D=2048)")
    ax.set_xlabel("Batch Size (B, log2)")
    ax.set_ylabel("End-to-End Throughput (TFLOPS)")
    ax.grid(True, which="both"); ax.legend(fontsize=8.2)

    # Panel C: 4D Tensor Contraction [8, 16, 512, 512]
    ax = axes[2]
    dts = ["BFP4", "BFP8", "BF16"]
    t150 = [d150[(d150["architecture"] == "Tensor4D") & (d150["dtype"] == d)]["achieved_tflops"].values[0] for d in dts]
    t75 = [d75[(d75["architecture"] == "Tensor4D") & (d75["dtype"] == d)]["achieved_tflops"].values[0] for d in dts]
    x = np.arange(len(dts)); w = 0.36
    b1 = ax.bar(x - w/2, t150, w, color=C150, label="e150 (108c)")
    b2 = ax.bar(x + w/2, t75, w, color=C75, label="e75 (88c)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(dts)
    ax.set_ylim(0, max(t150) * 1.2)
    ax.set_title("C. 4D Batched Tensor Contraction [8,16,512,512]")
    ax.set_xlabel("Data Format")
    ax.set_ylabel("Achieved Throughput (TFLOPS)")
    ax.grid(True, axis="y"); ax.legend(fontsize=8.5)

    fig.savefig(PLOTS / "02_transformer_resmlp_tensor4d.png")
    plt.close(fig)


def plot_03_dual_card_and_leaderboard():
    d150 = pd.read_csv(DATA / "nn_benchmarks_e150.csv")
    d75 = pd.read_csv(DATA / "nn_benchmarks_e75.csv")
    dual = pd.read_csv(DATA / "dual_card_nn.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5))
    fig.suptitle(
        "Exp 08: Dual-Card 196-Core Data-Parallel, Pipeline-Direction Validation & Architecture Leaderboard",
        fontsize=13, fontweight="bold", y=1.02
    )

    # Panel A: Dual-Card 196c Data-Parallel ResMLP
    ax = axes[0]
    dp = dual[dual["mode"] == "data_parallel_196c"].iloc[0]
    vals = [dp["e150_tflops"], dp["e75_tflops"], dp["combined_tflops"]]
    cols = [C150, C75, CGRN]
    bars = ax.bar(["e150\n(108c)", "e75\n(88c)", "Combined\n(196c DP)"], vals, 0.55, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.1f} TF", ha="center", fontsize=9, fontweight="bold")
    speedup = dp["combined_tflops"] / max(dp["e150_tflops"], 1e-6)
    ax.set_ylim(0, dp["combined_tflops"] * 1.22)
    ax.set_title(f"A. 196-Core Data-Parallel ResMLP ({speedup:.2f}x vs e150)")
    ax.set_ylabel("Sustained Throughput (TFLOPS)")
    ax.grid(True, axis="y")

    # Panel B: 2-Stage Pipeline Direction (e75->e150 vs e150->e75)
    ax = axes[1]
    p75_150 = dual[dual["mode"] == "pipeline_e75_to_e150"].iloc[0]
    p150_75 = dual[dual["mode"] == "pipeline_e150_to_e75"].iloc[0]
    labs = ["e75 -> e150\n(Recommended)", "e150 -> e75\n(e75 H2D Bottleneck)"]
    comp_ms = [p75_150["total_step_ms"] - p75_150["handoff_ms"], p150_75["total_step_ms"] - p150_75["handoff_ms"]]
    ho_ms = [p75_150["handoff_ms"], p150_75["handoff_ms"]]
    x = np.arange(2)
    ax.bar(x, comp_ms, 0.48, color=C150, label="Stage 1 + Stage 2 Compute (ms)")
    ax.bar(x, ho_ms, 0.48, bottom=comp_ms, color=CYEL, label="4 MiB PCIe Handoff (ms)")
    for i in range(2):
        ax.text(i, comp_ms[i] + ho_ms[i]/2, f"Handoff\n{ho_ms[i]:.2f}ms", ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="#0d1117")
        ax.text(i, comp_ms[i] + ho_ms[i] + 0.3, f"Total: {comp_ms[i]+ho_ms[i]:.2f}ms", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylim(0, max(comp_ms[0]+ho_ms[0], comp_ms[1]+ho_ms[1]) * 1.22)
    ax.set_title("B. 4+4L Pipeline Direction: 4 MiB Handoff Cost")
    ax.set_ylabel("End-to-End Step Latency (ms)")
    ax.grid(True, axis="y"); ax.legend(fontsize=8)

    # Panel C: Peak End-to-End TFLOPS Across All 5 Architectures
    ax = axes[2]
    archs = ["GRU", "LSTM", "Transformer", "ResMLP", "Tensor4D"]
    pk150 = [d150[d150["architecture"] == a]["achieved_tflops"].max() for a in archs]
    pk75 = [d75[d75["architecture"] == a]["achieved_tflops"].max() for a in archs]
    x = np.arange(len(archs)); w = 0.36
    b1 = ax.bar(x - w/2, pk150, w, color=C150, label="e150 Peak (TFLOPS)")
    b2 = ax.bar(x + w/2, pk75, w, color=C75, label="e75 Peak (TFLOPS)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(archs, fontsize=9)
    ax.set_ylim(0, max(pk150) * 1.2)
    ax.set_title("C. Peak End-to-End NN TFLOPS Leaderboard")
    ax.set_ylabel("Peak Achieved TFLOPS")
    ax.grid(True, axis="y"); ax.legend(fontsize=8.5)

    fig.savefig(PLOTS / "03_dual_card_196c_and_leaderboard.png")
    plt.close(fig)


def plot_04_nn_telemetry_timeline():
    t150 = pd.read_csv(DATA / "telemetry_e150.csv")
    t75 = pd.read_csv(DATA / "telemetry_e75.csv")

    fig, axes = plt.subplots(2, 1, figsize=(15, 7.2), sharex=False)
    fig.suptitle(
        "Exp 08: Real-Time 10 Hz Power, Thermal & Clock Telemetry Across All C++20 NN Workloads (AER = 0)",
        fontsize=13, fontweight="bold", y=0.99
    )

    ax = axes[0]
    ax.plot(t150["elapsed_s"], t150["power_w"], color=C150, lw=1.7, label=f"e150 Power (Peak {t150['power_w'].max():.0f} W)")
    ax.plot(t75["elapsed_s"], t75["power_w"], color=C75, lw=1.7, label=f"e75 Power (Peak {t75['power_w'].max():.0f} W / 56 W TDP)")
    ax.axhline(56.0, color="#da3633", ls=":", lw=1.3, label="e75 56 W TDP Limit")
    ax.set_ylabel("Board Power (W)")
    ax.set_title("A. High-Entropy Neural Network Power Draw Profile (GRU -> LSTM -> Transformer -> ResMLP -> Tensor4D)")
    ax.grid(True); ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.plot(t150["elapsed_s"], t150["temp_c"], color=C150, lw=1.8, label=f"e150 Temp (Peak {t150['temp_c'].max():.1f} °C)")
    ax.plot(t75["elapsed_s"], t75["temp_c"], color=C75, lw=1.8, label=f"e75 Temp (Peak {t75['temp_c'].max():.1f} °C)")
    ax.set_xlabel("Sweep Elapsed Time (s)")
    ax.set_ylabel("ASIC Temp (°C)")
    ax.set_title("B. ASIC Temperature Trajectory (Zero Thermal Throttling, Zero AER Errors)")
    ax.grid(True); ax.legend(fontsize=8.5)

    fig.savefig(PLOTS / "04_nn_telemetry_timeline.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_01_gru_lstm()
    plot_02_transformer_resmlp_tensor4d()
    plot_03_dual_card_and_leaderboard()
    plot_04_nn_telemetry_timeline()
    print("Exp 08 plots generated.")
