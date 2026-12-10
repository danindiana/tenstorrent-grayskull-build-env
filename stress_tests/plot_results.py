#!/usr/bin/env python3
"""Generate publication-grade PNG charts from Tenstorrent Grayskull stress-test datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PLOTS_DIR = BASE_DIR / "plots"

# Clean modern style with colorblind-friendly palette
plt.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#e2e8f0",
        "axes.titlecolor": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#e2e8f0",
        "grid.color": "#334155",
        "grid.alpha": 0.6,
        "legend.facecolor": "#0f172a",
        "legend.edgecolor": "#475569",
        "font.size": 10,
    }
)

C_E150 = "#38bdf8"   # Sky blue
C_E75 = "#fb923c"    # Warm orange
C_DUAL = "#a78bfa"   # Violet
C_GOOD = "#34d399"   # Emerald
C_WARN = "#facc15"   # Amber
C_DANGER = "#f87171" # Rose


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def phase_spans(rows: List[Dict[str, str]]) -> List[tuple[str, float, float]]:
    spans: List[tuple[str, float, float]] = []
    seen = set()
    order: List[str] = []
    times: Dict[str, List[float]] = {}
    for r in rows:
        ph = r["phase"]
        t = float(r["elapsed_s"])
        if ph not in seen:
            seen.add(ph)
            order.append(ph)
        times.setdefault(ph, []).append(t)
    for ph in order:
        spans.append((ph, min(times[ph]), max(times[ph])))
    return spans


def plot_01_thermal_stress() -> None:
    tel_path = DATA_DIR / "01_thermal_stress_telemetry.csv"
    perf_path = DATA_DIR / "01_thermal_stress_throughput.csv"
    if not tel_path.exists():
        print("Skipping plot 01 (data missing)")
        return

    tel = load_csv(tel_path)
    perf = load_csv(perf_path) if perf_path.exists() else []
    spans = phase_spans(tel)

    e150 = [r for r in tel if r["card_type"] == "e150"]
    e75 = [r for r in tel if r["card_type"] == "e75"]

    t0 = [float(r["elapsed_s"]) for r in e150]
    temp0 = [float(r["temp_c"]) for r in e150]
    pwr0 = [float(r["power_w"]) for r in e150]
    clk0 = [float(r["aiclk_mhz"]) for r in e150]

    t1 = [float(r["elapsed_s"]) for r in e75]
    temp1 = [float(r["temp_c"]) for r in e75]
    pwr1 = [float(r["power_w"]) for r in e75]
    clk1 = [float(r["aiclk_mhz"]) for r in e75]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0, 1.0]})
    fig.suptitle(
        "Tenstorrent Grayskull e150 & e75 — Sustained Thermal, Power & Compute Stress Timeline\n"
        "(2048×2048 bfloat16 HiFi4 GEMM | 4 Hz Kernel hwmon Telemetry)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    phase_colors = {
        "e150_solo_stress": ("#0284c7", 0.14, "e150 Solo"),
        "e75_solo_stress": ("#ea580c", 0.14, "e75 Solo"),
        "dual_simultaneous": ("#7c3aed", 0.16, "Dual Simultaneous"),
    }

    for ax in axes:
        ax.grid(True, linestyle="--", linewidth=0.6)
        for ph, x0, x1 in spans:
            if ph in phase_colors:
                col, alpha, _ = phase_colors[ph]
                ax.axvspan(x0, x1, color=col, alpha=alpha)

    # Panel 1: Temperature
    ax = axes[0]
    ax.plot(t0, temp0, color=C_E150, lw=2.0, label=f"Grayskull e150 (peak {max(temp0):.1f} °C)")
    ax.plot(t1, temp1, color=C_E75, lw=2.0, label=f"Grayskull e75 (peak {max(temp1):.1f} °C)")
    ax.axhline(72.0, color=C_WARN, ls="--", lw=1.2, alpha=0.85, label="Software Guard (72 °C)")
    ax.axhline(75.0, color=C_DANGER, ls=":", lw=1.2, alpha=0.85, label="HW Throttle Limit (75 °C)")
    ax.set_ylabel("ASIC Temp (°C)")
    ax.set_ylim(20, 84)
    ax.legend(loc="lower right", ncol=2, fontsize=9)
    ax.set_title("ASIC Temperature Ramp, Thermal Coupling & Cooldown", loc="left", fontsize=11)

    for ph, x0, x1 in spans:
        if ph in phase_colors:
            _, _, lbl = phase_colors[ph]
            ax.text((x0 + x1) / 2, 81.8, lbl, ha="center", va="top", fontsize=9.5, fontweight="bold", color="#f8fafc")

    # Panel 2: Power + AICLK
    ax = axes[1]
    ax.plot(t0, pwr0, color=C_E150, lw=1.8, label=f"e150 Power (peak {max(pwr0):.1f} W)")
    ax.plot(t1, pwr1, color=C_E75, lw=1.8, label=f"e75 Power (peak {max(pwr1):.1f} W)")
    ax.set_ylabel("Board Power (W)")
    ax.set_title("Board Power Draw (W) & AICLK P-State Transitions (MHz)", loc="left", fontsize=11)
    ax2 = ax.twinx()
    ax2.plot(t0, clk0, color=C_E150, lw=1.0, ls=":", alpha=0.7, label="e150 AICLK")
    ax2.plot(t1, clk1, color=C_E75, lw=1.0, ls=":", alpha=0.7, label="e75 AICLK")
    ax2.set_ylabel("AICLK (MHz)", color="#94a3b8")
    ax2.tick_params(axis="y", colors="#94a3b8")
    ax2.set_ylim(0, 1400)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=2, fontsize=8.5)

    # Panel 3: Throughput (plot each active phase separately so idle gaps don't draw flat bridges)
    ax = axes[2]
    labeled_cards = set()
    for ph in ("e150_solo_stress", "e75_solo_stress", "dual_simultaneous"):
        for ct, col, mk in [("e150", C_E150, "o-"), ("e75", C_E75, "s-")]:
            seg = [r for r in perf if r["phase"] == ph and r["card_type"] == ct]
            if seg:
                lbl = f"{ct} Throughput (TFLOP/s)" if ct not in labeled_cards else None
                labeled_cards.add(ct)
                ax.plot([float(r["elapsed_s"]) for r in seg], [float(r["window_tflops"]) for r in seg], mk, ms=3.5, color=col, lw=1.7, label=lbl)
    # Combined dual-card rolling sum
    dual_p0 = [r for r in perf if r["phase"] == "dual_simultaneous" and r["card_type"] == "e150"]
    dual_p1 = [r for r in perf if r["phase"] == "dual_simultaneous" and r["card_type"] == "e75"]
    if dual_p0 and dual_p1:
        n = min(len(dual_p0), len(dual_p1))
        dt_comb = [float(dual_p0[i]["elapsed_s"]) for i in range(n)]
        tf_comb = [float(dual_p0[i]["window_tflops"]) + float(dual_p1[i]["window_tflops"]) for i in range(n)]
        ax.plot(dt_comb, tf_comb, "^-", ms=4, color=C_DUAL, lw=2.0, label="Dual Combined (TFLOP/s)")

    ax.set_ylabel("Sustained TFLOP/s")
    ax.set_xlabel("Elapsed Time (seconds)")
    ax.set_ylim(10, 38)
    ax.set_title("Rolling Sustained GEMM Throughput (2-second windows)", loc="left", fontsize=11)
    ax.legend(loc="upper left", ncol=3, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = PLOTS_DIR / "01_thermal_power_throughput_timeline.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_02_pcie_roofline() -> None:
    p = DATA_DIR / "02_pcie_roofline_results.json"
    if not p.exists():
        print("Skipping plot 02 (data missing)")
        return
    d = json.loads(p.read_text())
    c0, c1 = d["cards"][0]["points"], d["cards"][1]["points"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.suptitle(
        "Novel Experiment 02: Asymmetric PCIe Roofline — Grayskull e150 (Gen4 ×16) vs e75 (Gen3 ×4)",
        fontsize=12.5,
        fontweight="bold",
    )

    mb0 = [x["tensor_mb"] for x in c0]
    mb1 = [x["tensor_mb"] for x in c1]
    ax1.plot(mb0, [x["h2d_gbps"] for x in c0], "o-", color=C_E150, lw=2, label="e150 H2D (Gen4 ×16)")
    ax1.plot(mb0, [x["d2h_gbps"] for x in c0], "o--", color=C_E150, lw=1.6, alpha=0.75, label="e150 D2H (Gen4 ×16)")
    ax1.plot(mb1, [x["h2d_gbps"] for x in c1], "s-", color=C_E75, lw=2, label="e75 H2D (Gen3 ×4)")
    ax1.plot(mb1, [x["d2h_gbps"] for x in c1], "s--", color=C_E75, lw=1.6, alpha=0.75, label="e75 D2H (Gen3 ×4)")
    ax1.set_xscale("log")
    ax1.set_xlabel("Tensor Size (MB, log scale)")
    ax1.set_ylabel("Effective Host-Device Bandwidth (GB/s)")
    ax1.set_title("H2D & D2H PCIe Transfer Bandwidth", loc="left")
    ax1.grid(True, which="both", ls="--", lw=0.5)
    ax1.legend(fontsize=8.5)

    n0 = [x["matrix_n"] for x in c0]
    n1 = [x["matrix_n"] for x in c1]
    ax2.plot(n0, [x["compute_tflops"] for x in c0], "o-", color=C_E150, lw=2, label="e150 On-Device Compute")
    ax2.plot(n0, [x["e2e_tflops"] for x in c0], "o--", color=C_E150, lw=1.6, alpha=0.75, label="e150 End-to-End (H2D+GEMM+D2H)")
    ax2.plot(n1, [x["compute_tflops"] for x in c1], "s-", color=C_E75, lw=2, label="e75 On-Device Compute")
    ax2.plot(n1, [x["e2e_tflops"] for x in c1], "s--", color=C_E75, lw=1.6, alpha=0.75, label="e75 End-to-End (H2D+GEMM+D2H)")
    ax2.set_xlabel("Square GEMM Dimension N (N × N bfloat16)")
    ax2.set_ylabel("Throughput (TFLOP/s)")
    ax2.set_title("Compute-Bound vs PCIe-Bound Crossover", loc="left")
    ax2.grid(True, ls="--", lw=0.5)
    ax2.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "02_pcie_roofline_asymmetry.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_03_precision_pareto() -> None:
    p = DATA_DIR / "03_precision_pareto_results.json"
    if not p.exists():
        print("Skipping plot 03 (data missing)")
        return
    d = json.loads(p.read_text())
    e0, e1 = d["cards"][0]["entries"], d["cards"][1]["entries"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))
    fig.suptitle(
        "Novel Experiment 03: Grayskull Precision × Math-Fidelity Pareto Frontier (2048×2048 GEMM)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: Throughput vs Relative L2 Error (log x)
    ax1.scatter([x["rel_l2_error"] for x in e0], [x["tflops"] for x in e0], s=85, color=C_E150, marker="o", label="Grayskull e150", zorder=4)
    ax1.scatter([x["rel_l2_error"] for x in e1], [x["tflops"] for x in e1], s=85, color=C_E75, marker="s", label="Grayskull e75", zorder=4)
    offsets_e0 = {
        "bf16/LoFi": (6, 6),
        "bf16/HiFi2": (6, -9),
        "bf16/HiFi4": (6, 4),
        "bf8_b/HiFi4": (6, 4),
        "bf8_b/HiFi2": (6, 4),
        "bf8_b/LoFi": (6, 4),
        "bf4_b/HiFi2": (-58, -10),
        "bf4_b/LoFi": (-54, 6),
    }
    offsets_e1 = {
        "bf16/LoFi": (6, 5),
        "bf16/HiFi2": (6, -10),
        "bf16/HiFi4": (6, -6),
        "bf8_b/HiFi4": (6, -6),
        "bf8_b/HiFi2": (6, -6),
        "bf8_b/LoFi": (6, -8),
        "bf4_b/HiFi2": (-58, -10),
        "bf4_b/LoFi": (-54, 5),
    }
    for x in e0:
        lbl = x["label"].replace("bfloat", "bf")
        ax1.annotate(lbl, (x["rel_l2_error"], x["tflops"]), textcoords="offset points", xytext=offsets_e0.get(lbl, (5, 4)), fontsize=7.5, color=C_E150)
    for x in e1:
        lbl = x["label"].replace("bfloat", "bf")
        ax1.annotate(lbl, (x["rel_l2_error"], x["tflops"]), textcoords="offset points", xytext=offsets_e1.get(lbl, (5, -10)), fontsize=7.5, color=C_E75)
    ax1.set_xscale("log")
    ax1.set_xlim(0.025, 1.35)
    ax1.set_ylim(12, 39)
    ax1.set_xlabel("Relative L2 Error vs FP32 Reference (lower = more accurate)")
    ax1.set_ylabel("Sustained Throughput (TFLOP/s)")
    ax1.set_title("Speed vs Accuracy Pareto Frontier", loc="left")
    ax1.grid(True, which="both", ls="--", lw=0.5)
    ax1.legend(loc="upper left")

    # Panel 2: Grouped bar chart of TFLOP/s per Watt
    labels = [x["label"].replace("bfloat", "bf") for x in e0]
    idx = np.arange(len(labels))
    w = 0.36
    tfw0 = [x["tflops_per_watt"] for x in e0]
    tfw1 = [x["tflops_per_watt"] for x in e1]
    b0 = ax2.bar(idx - w / 2, tfw0, w, color=C_E150, label="e150 (TFLOP/s / W)")
    b1 = ax2.bar(idx + w / 2, tfw1, w, color=C_E75, label="e75 (TFLOP/s / W)")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Energy Efficiency (TFLOP/s per Watt)")
    ax2.set_title("Compute Energy Efficiency by Format & Fidelity", loc="left")
    ax2.grid(True, axis="y", ls="--", lw=0.5)
    ax2.legend()
    for bars in (b0, b1):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "03_precision_fidelity_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_04_sdc_determinism() -> None:
    p = DATA_DIR / "04_sdc_determinism_results.json"
    if not p.exists():
        print("Skipping plot 04 (data missing)")
        return
    d = json.loads(p.read_text())
    c0, c1 = d["cards"][0], d["cards"][1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        "Novel Experiment 04: Silent Data Corruption (SDC) & Thermal Drift Determinism Torture\n"
        "(SHA-256 Bit-Exact Raw bfloat16 Verification across FPU+SFPU Chain Under Load)",
        fontsize=12,
        fontweight="bold",
    )

    for card, col, marker in [(c0, C_E150, "o"), (c1, C_E75, "s")]:
        cps = card["checkpoints"]
        ts = [x["elapsed_s"] for x in cps]
        temps = [x["temp_c"] for x in cps]
        ok = [x["bit_exact_match"] for x in cps]
        ax1.plot(ts, temps, color=col, lw=1.8, alpha=0.95, zorder=4, label=f"{card['card_type']} ({card['total_checkpoints']} checks, {card['bit_mismatches']} SDCs)")
        step = max(1, len(ts) // 45)
        ax1.scatter([ts[i] for i in range(0, len(ts), step) if ok[i]], [temps[i] for i in range(0, len(ts), step) if ok[i]], color=C_GOOD, edgecolor="#0f172a", lw=0.4, s=26, marker=marker, zorder=5)
        bad_t = [ts[i] for i in range(len(ts)) if not ok[i]]
        if bad_t:
            ax1.scatter(bad_t, [temps[i] for i in range(len(ts)) if not ok[i]], color=C_DANGER, s=60, marker="x", zorder=6)

        ax2.plot(temps[::step], [x["pcc_vs_fp32"] for x in cps][::step], marker=marker, ms=4, lw=1.8, color=col, label=f"{card['card_type']} PCC vs FP32 (SHA256={card['golden_sha256_prefix'][:8]}...)")

    ax1.axhline(72.0, color=C_WARN, ls="--", lw=1.1, label="72 °C Guard")
    ax1.set_xlabel("Torture Elapsed Time (s)")
    ax1.set_ylabel("ASIC Temperature (°C)")
    ax1.set_title("Silicon Thermal Ramp & Bit-Exact Checkpoints (Green = Exact)", loc="left")
    ax1.grid(True, ls="--", lw=0.5)
    ax1.legend(fontsize=8.5)

    ax2.set_xlabel("ASIC Temperature at Checkpoint (°C)")
    ax2.set_ylabel("PCC vs FP32 Golden Reference")
    ax2.set_ylim(0.998, 1.0002)
    ax2.set_title("Numerical Stability vs Silicon Temperature", loc="left")
    ax2.grid(True, ls="--", lw=0.5)
    ax2.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = PLOTS_DIR / "04_thermal_sdc_determinism.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_05_dual_pipeline() -> None:
    p = DATA_DIR / "05_dual_pipeline_results.json"
    if not p.exists():
        print("Skipping plot 05 (data missing)")
        return
    d = json.loads(p.read_text())
    pipes = d["pipelines"]
    dps = d["data_parallel_splits"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    fig.suptitle(
        "Novel Experiment 05: Heterogeneous Dual-Card Pipeline & Asymmetric Load Balancing (e150 + e75)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: Stacked latency bar for 2-stage pipeline
    p_labels = ["e150 (6L) → e75 (4L)\n(Matched)", "e75 (6L) → e150 (4L)\n(Inverted)"]
    s1 = [x["avg_stage1_ms"] for x in pipes]
    ho = [x["avg_handoff_ms"] for x in pipes]
    s2 = [x["avg_stage2_ms"] for x in pipes]
    idx = np.arange(len(p_labels))
    ax1.bar(idx, s1, 0.45, color=C_E150, label="Stage 1 (6 layers)")
    ax1.bar(idx, ho, 0.45, bottom=s1, color=C_WARN, label="Host PCIe Handoff")
    ax1.bar(idx, s2, 0.45, bottom=[a + b for a, b in zip(s1, ho)], color=C_E75, label="Stage 2 (4 layers)")
    for i, x in enumerate(pipes):
        tot = s1[i] + ho[i] + s2[i]
        ax1.text(i, tot + 1.2, f"{tot:.1f} ms\n({x['effective_tflops']:.2f} TF)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(idx)
    ax1.set_xticklabels(p_labels)
    ax1.set_ylabel("Step Latency (ms)")
    ax1.set_ylim(0, max([a + b + c for a, b, c in zip(s1, ho, s2)]) * 1.42)
    ax1.set_title("10-Layer MLP Pipeline Placement & Handoff Overhead", loc="left")
    ax1.grid(True, axis="y", ls="--", lw=0.5)
    ax1.legend(loc="upper center", ncol=3, fontsize=8.0)

    # Panel 2: Data-parallel asymmetric split throughput
    dp_labels = ["e150 only\n(10:0)", "e75 only\n(0:10)", "Naive\n(5:5)", "Matched\n(6:4)", "Skewed\n(7:3)"]
    dp_tf = [x["combined_tflops"] for x in dps]
    dp_cols = [C_E150, C_E75, "#94a3b8", C_GOOD, C_DUAL]
    bars = ax2.bar(np.arange(len(dp_labels)), dp_tf, 0.55, color=dp_cols)
    for bar, val in zip(bars, dp_tf):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.2f}\nTF/s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(dp_labels)))
    ax2.set_xticklabels(dp_labels)
    ax2.set_ylabel("Combined Sustained Throughput (TFLOP/s)")
    ax2.set_ylim(0, max(dp_tf) * 1.22)
    ax2.set_title("Heterogeneous Data-Parallel Batch Split Scaling (2048×2048)", loc="left")
    ax2.grid(True, axis="y", ls="--", lw=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "05_dual_card_pipeline_coupling.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def main() -> int:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_01_thermal_stress()
    plot_02_pcie_roofline()
    plot_03_precision_pareto()
    plot_04_sdc_determinism()
    plot_05_dual_pipeline()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
