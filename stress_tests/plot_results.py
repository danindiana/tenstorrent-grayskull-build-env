#!/usr/bin/env python3
"""Generate publication-grade 180-DPI PNG charts for Experiments 01-10.

Hardened per audit (#24, #25):
  - Safely filters empty/None CSV cells instead of crashing on float("")
  - Derives axis limits dynamically from data so outliers/failures are never silently clipped
  - Includes explicit legend markers for SDC mismatch events in Plot 04
  - Adds five new charts covering audit experiments 06-10
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PLOTS_DIR = BASE_DIR / "plots"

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
C_MUTED = "#94a3b8"  # Slate


def _f(val: object) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def xy_series(rows: List[Dict[str, str]], xk: str, yk: str) -> Tuple[List[float], List[float]]:
    xs, ys = [], []
    for r in rows:
        x, y = _f(r.get(xk)), _f(r.get(yk))
        if x is not None and y is not None:
            xs.append(x)
            ys.append(y)
    return xs, ys


def phase_spans(rows: List[Dict[str, str]]) -> List[Tuple[str, float, float]]:
    seen = set()
    order: List[str] = []
    times: Dict[str, List[float]] = {}
    for r in rows:
        t = _f(r.get("elapsed_s"))
        if t is None:
            continue
        ph = r.get("phase", "")
        if ph not in seen:
            seen.add(ph)
            order.append(ph)
        times.setdefault(ph, []).append(t)
    return [(ph, min(times[ph]), max(times[ph])) for ph in order if times.get(ph)]


def plot_01_thermal_stress() -> None:
    tel_path = DATA_DIR / "01_thermal_stress_telemetry.csv"
    perf_path = DATA_DIR / "01_thermal_stress_throughput.csv"
    if not tel_path.exists():
        print("Skipping plot 01 (data missing)")
        return

    tel = load_csv(tel_path)
    perf = load_csv(perf_path) if perf_path.exists() else []
    spans = phase_spans(tel)

    e150 = [r for r in tel if r.get("card_type") == "e150"]
    e75 = [r for r in tel if r.get("card_type") == "e75"]

    t0, temp0 = xy_series(e150, "elapsed_s", "temp_c")
    tp0, pwr0 = xy_series(e150, "elapsed_s", "power_w")
    tc0, clk0 = xy_series(e150, "elapsed_s", "aiclk_mhz")

    t1, temp1 = xy_series(e75, "elapsed_s", "temp_c")
    tp1, pwr1 = xy_series(e75, "elapsed_s", "power_w")
    tc1, clk1 = xy_series(e75, "elapsed_s", "aiclk_mhz")

    fig, axes = plt.subplots(3, 1, figsize=(13.2, 10.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0, 1.0]})
    fig.suptitle(
        "Experiment 01 (Audited): Grayskull e150 & e75 Sustained Thermal, Power & Compute Timeline\n"
        "(2048×2048 bfloat16 HiFi4 GEMM | Separated Pre/Post-Open Idle | 4 Hz Kernel hwmon Telemetry)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    phase_colors = {
        "e150_solo_stress": ("#0284c7", 0.14, "e150 Solo"),
        "e75_solo_stress": ("#ea580c", 0.14, "e75 Solo"),
        "dual_simultaneous": ("#7c3aed", 0.16, "Dual Lockstep (3:2)"),
    }

    for ax in axes:
        ax.grid(True, linestyle="--", linewidth=0.6)
        for ph, x0, x1 in spans:
            if ph in phase_colors:
                col, alpha, _ = phase_colors[ph]
                ax.axvspan(x0, x1, color=col, alpha=alpha)

    ax = axes[0]
    all_temps = temp0 + temp1
    y_hi = max(84.0, (max(all_temps) + 10.0) if all_temps else 84.0)
    y_lo = min(20.0, (min(all_temps) - 5.0) if all_temps else 20.0)
    if temp0:
        ax.plot(t0, temp0, color=C_E150, lw=2.0, label=f"Grayskull e150 (peak {max(temp0):.1f} °C)")
    if temp1:
        ax.plot(t1, temp1, color=C_E75, lw=2.0, label=f"Grayskull e75 (peak {max(temp1):.1f} °C)")
    ax.axhline(72.0, color=C_WARN, ls="--", lw=1.2, alpha=0.85, label="Software Guard (72 °C)")
    ax.axhline(75.0, color=C_DANGER, ls=":", lw=1.2, alpha=0.85, label="HW Throttle Limit (75 °C)")
    ax.set_ylabel("ASIC Temp (°C)")
    ax.set_ylim(y_lo, y_hi)
    ax.legend(loc="lower right", ncol=2, fontsize=9)
    ax.set_title("ASIC Temperature Ramp & Cooldown", loc="left", fontsize=11)
    for ph, x0, x1 in spans:
        if ph in phase_colors:
            _, _, lbl = phase_colors[ph]
            ax.text((x0 + x1) / 2, y_hi - 2.0, lbl, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#f8fafc")

    ax = axes[1]
    if pwr0:
        ax.plot(tp0, pwr0, color=C_E150, lw=1.8, label=f"e150 Power (peak {max(pwr0):.1f} W)")
    if pwr1:
        ax.plot(tp1, pwr1, color=C_E75, lw=1.8, label=f"e75 Power (peak {max(pwr1):.1f} W)")
    ax.set_ylabel("Board Power (W)")
    ax.set_title("Board Power Draw (W) & AICLK P-State Transitions (MHz)", loc="left", fontsize=11)
    ax2 = ax.twinx()
    if clk0:
        ax2.plot(tc0, clk0, color=C_E150, lw=1.0, ls=":", alpha=0.75, label="e150 AICLK")
    if clk1:
        ax2.plot(tc1, clk1, color=C_E75, lw=1.0, ls=":", alpha=0.75, label="e75 AICLK")
    ax2.set_ylabel("AICLK (MHz)", color=C_MUTED)
    ax2.tick_params(axis="y", colors=C_MUTED)
    max_clk = max((clk0 + clk1) or [1202.0])
    ax2.set_ylim(0, max(1400.0, max_clk * 1.15))
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=2, fontsize=8.5)

    ax = axes[2]
    labeled = set()
    all_tf: List[float] = []
    for ph in ("e150_solo_stress", "e75_solo_stress", "dual_simultaneous"):
        for ct, col, mk in [("e150", C_E150, "o-"), ("e75", C_E75, "s-")]:
            seg = [r for r in perf if r.get("phase") == ph and r.get("card_type") == ct]
            xs, ys = xy_series(seg, "elapsed_s", "window_tflops")
            if xs:
                all_tf.extend(ys)
                lbl = f"{ct} Throughput (TFLOP/s)" if ct not in labeled else None
                labeled.add(ct)
                ax.plot(xs, ys, mk, ms=3.5, color=col, lw=1.7, label=lbl)
    dp0 = [r for r in perf if r.get("phase") == "dual_simultaneous" and r.get("card_type") == "e150"]
    dp1 = [r for r in perf if r.get("phase") == "dual_simultaneous" and r.get("card_type") == "e75"]
    x0s, y0s = xy_series(dp0, "elapsed_s", "window_tflops")
    _, y1s = xy_series(dp1, "elapsed_s", "window_tflops")
    n = min(len(x0s), len(y1s))
    if n > 0:
        comb = [y0s[i] + y1s[i] for i in range(n)]
        all_tf.extend(comb)
        ax.plot(x0s[:n], comb, "^-", ms=4, color=C_DUAL, lw=2.0, label="Dual Combined (TFLOP/s)")

    if all_tf:
        ax.set_ylim(max(0.0, min(all_tf) * 0.75), max(all_tf) * 1.18)
    ax.set_ylabel("Sustained TFLOP/s")
    ax.set_xlabel("Elapsed Time (seconds)")
    ax.set_title("Rolling Sustained GEMM Throughput (≥2 s windows)", loc="left", fontsize=11)
    ax.legend(loc="upper left", ncol=3, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = PLOTS_DIR / "01_thermal_power_throughput_timeline.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_02_pcie_roofline() -> None:
    p = DATA_DIR / "02_pcie_roofline_results.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    if len(d.get("cards", [])) < 2:
        return
    c0, c1 = d["cards"][0]["points"], d["cards"][1]["points"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5))
    fig.suptitle(
        "Experiment 02 (Audited): PCIe Roofline — Batched vs Single-Shot Compute vs E2E Transfer\n"
        "(Verified Sysfs Links: e150 Gen4 ×16 vs e75 Gen3 ×4 | No Crossover up to N=4096)",
        fontsize=12,
        fontweight="bold",
    )

    mb0 = [x["tensor_mb"] for x in c0]
    mb1 = [x["tensor_mb"] for x in c1]
    ax1.plot(mb0, [x["h2d_gbps"] for x in c0], "o-", color=C_E150, lw=2, label="e150 TILE H2D (Gen4 ×16)")
    ax1.plot(mb0, [x["d2h_gbps"] for x in c0], "o--", color=C_E150, lw=1.5, alpha=0.75, label="e150 TILE D2H (Gen4 ×16)")
    ax1.plot(mb1, [x["h2d_gbps"] for x in c1], "s-", color=C_E75, lw=2, label="e75 TILE H2D (Gen3 ×4)")
    ax1.plot(mb1, [x["d2h_gbps"] for x in c1], "s--", color=C_E75, lw=1.5, alpha=0.75, label="e75 TILE D2H (Gen3 ×4)")
    ax1.set_xscale("log")
    ax1.set_xlabel("Tensor Size (MB, log scale)")
    ax1.set_ylabel("Median Bandwidth (GB/s)")
    ax1.set_title("TILE Layout H2D & D2H Transfer Bandwidth", loc="left")
    ax1.grid(True, which="both", ls="--", lw=0.5)
    ax1.legend(fontsize=8.5)

    n0 = [x["matrix_n"] for x in c0]
    n1 = [x["matrix_n"] for x in c1]
    ax2.plot(n0, [x["compute_tflops"] for x in c0], "o-", color=C_E150, lw=2.2, label="e150 Batched Compute (16×)")
    if "single_shot_tflops" in c0[0]:
        ax2.plot(n0, [x["single_shot_tflops"] for x in c0], "o:", color=C_E150, lw=1.4, alpha=0.8, label="e150 Single-Shot (sync-bound)")
    ax2.plot(n0, [x["e2e_tflops"] for x in c0], "o--", color=C_E150, lw=1.3, alpha=0.55, label="e150 E2E (2×H2D+GEMM+D2H)")
    ax2.plot(n1, [x["compute_tflops"] for x in c1], "s-", color=C_E75, lw=2.2, label="e75 Batched Compute (16×)")
    if "single_shot_tflops" in c1[0]:
        ax2.plot(n1, [x["single_shot_tflops"] for x in c1], "s:", color=C_E75, lw=1.4, alpha=0.8, label="e75 Single-Shot (sync-bound)")
    ax2.plot(n1, [x["e2e_tflops"] for x in c1], "s--", color=C_E75, lw=1.3, alpha=0.55, label="e75 E2E (2×H2D+GEMM+D2H)")
    ax2.set_xlabel("Square GEMM Dimension N (N × N bfloat16)")
    ax2.set_ylabel("Throughput (TFLOP/s)")
    ax2.set_title("Batched vs Single-Shot Compute vs E2E Roofline", loc="left")
    ax2.grid(True, ls="--", lw=0.5)
    ax2.legend(fontsize=8.0, loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = PLOTS_DIR / "02_pcie_roofline_asymmetry.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_03_precision_pareto() -> None:
    p = DATA_DIR / "03_precision_pareto_results.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    if len(d.get("cards", [])) < 2:
        return
    e0, e1 = d["cards"][0]["entries"], d["cards"][1]["entries"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8))
    fig.suptitle(
        "Experiment 03 (Audited): Precision × Fidelity Pareto (math_approx_mode=False, Randomized, 3 Repeats)\n"
        "(Board vs Marginal Power Efficiency & Clock-Aware Metrics)",
        fontsize=12,
        fontweight="bold",
    )

    x0 = [x["rel_l2_error"] for x in e0]
    y0 = [x["tflops"] for x in e0]
    x1 = [x["rel_l2_error"] for x in e1]
    y1 = [x["tflops"] for x in e1]
    ax1.scatter(x0, y0, s=85, color=C_E150, marker="o", label="Grayskull e150", zorder=4)
    ax1.scatter(x1, y1, s=85, color=C_E75, marker="s", label="Grayskull e75", zorder=4)
    for x in e0:
        lbl = x["label"].replace("bfloat", "bf")
        dx = -54 if x["rel_l2_error"] > 0.5 else 6
        ax1.annotate(lbl, (x["rel_l2_error"], x["tflops"]), textcoords="offset points", xytext=(dx, 5), fontsize=7.5, color=C_E150)
    for x in e1:
        lbl = x["label"].replace("bfloat", "bf")
        dx = -54 if x["rel_l2_error"] > 0.5 else 6
        ax1.annotate(lbl, (x["rel_l2_error"], x["tflops"]), textcoords="offset points", xytext=(dx, -10), fontsize=7.5, color=C_E75)
    ax1.set_xscale("log")
    all_x = [v for v in x0 + x1 if v > 0]
    all_y = y0 + y1
    ax1.set_xlim(min(all_x) * 0.7, max(all_x) * 1.45)
    ax1.set_ylim(min(all_y) * 0.85, max(all_y) * 1.12)
    ax1.set_xlabel("Relative L2 Error vs FP64 Reference (lower = more accurate)")
    ax1.set_ylabel("Median Sustained Throughput (TFLOP/s)")
    ax1.set_title("Speed vs Accuracy Pareto Frontier", loc="left")
    ax1.grid(True, which="both", ls="--", lw=0.5)
    ax1.legend(loc="upper left")

    labels = [x["label"].replace("bfloat", "bf") for x in e0]
    idx = np.arange(len(labels))
    w = 0.2
    bw0 = [x["tflops_per_watt"] for x in e0]
    bw1 = [x["tflops_per_watt"] for x in e1]
    mw0 = [x.get("tflops_per_marginal_watt", 0.0) for x in e0]
    mw1 = [x.get("tflops_per_marginal_watt", 0.0) for x in e1]
    ax2.bar(idx - 1.5 * w, bw0, w, color=C_E150, alpha=0.55, label="e150 Board TF/W")
    ax2.bar(idx - 0.5 * w, mw0, w, color=C_E150, label="e150 Marginal TF/W")
    ax2.bar(idx + 0.5 * w, bw1, w, color=C_E75, alpha=0.55, label="e75 Board TF/W")
    ax2.bar(idx + 1.5 * w, mw1, w, color=C_E75, label="e75 Marginal TF/W")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Energy Efficiency (TFLOP/s per Watt)")
    ax2.set_title("Total Board vs Marginal (Active − Idle Floor) Efficiency", loc="left")
    ax2.grid(True, axis="y", ls="--", lw=0.5)
    ax2.legend(fontsize=8.0, ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = PLOTS_DIR / "03_precision_fidelity_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_04_sdc_determinism() -> None:
    p = DATA_DIR / "04_sdc_determinism_results.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    if len(d.get("cards", [])) < 2:
        return
    c0, c1 = d["cards"][0], d["cards"][1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.suptitle(
        "Experiment 04 (Audited): Thermal Self-Consistency & Bit-Exact SHA-256 Torture\n"
        "(Exact FP32 Reference Match + Multi-Pattern Checks + Continuous FPU/SFPU Chain)",
        fontsize=12,
        fontweight="bold",
    )

    all_pcc: List[float] = []
    any_bad = False
    for card, col, marker in [(c0, C_E150, "o"), (c1, C_E75, "s")]:
        cps = card.get("checkpoints", [])
        if not cps:
            continue
        ts = [x["elapsed_s"] for x in cps if x.get("temp_c") is not None]
        temps = [x["temp_c"] for x in cps if x.get("temp_c") is not None]
        ok = [x["bit_exact_match"] for x in cps if x.get("temp_c") is not None]
        pccs = [x["pcc_vs_fp32"] for x in cps if x.get("temp_c") is not None]
        all_pcc.extend(pccs)

        ax1.plot(ts, temps, color=col, lw=1.8, alpha=0.95, zorder=4, label=f"{card['card_type']} ({card['total_checkpoints']} checks, {card['bit_mismatches']} SDCs)")
        step = max(1, len(ts) // 45)
        ax1.scatter([ts[i] for i in range(0, len(ts), step) if ok[i]], [temps[i] for i in range(0, len(ts), step) if ok[i]], color=C_GOOD, edgecolor="#0f172a", lw=0.4, s=26, marker=marker, zorder=5)
        bad_idx = [i for i in range(len(ts)) if not ok[i]]
        if bad_idx:
            any_bad = True
            ax1.scatter([ts[i] for i in bad_idx], [temps[i] for i in bad_idx], color=C_DANGER, s=65, marker="x", zorder=6)

        ax2.plot(temps[::step], pccs[::step], marker=marker, ms=4, lw=1.8, color=col, label=f"{card['card_type']} PCC vs FP32 (SHA256={card['golden_sha256_prefix'][:8]}...)")

    # Always include explicit legend entries for pass & fail markers (audit #25)
    ax1.scatter([], [], color=C_GOOD, s=30, marker="o", label="Bit-Exact Match (sampled)")
    ax1.scatter([], [], color=C_DANGER, s=55, marker="x", label="SDC Mismatch" + (" (observed)" if any_bad else " (0 observed)"))
    ax1.axhline(72.0, color=C_WARN, ls="--", lw=1.1, label="72 °C Guard")
    ax1.set_xlabel("Torture Elapsed Time (s)")
    ax1.set_ylabel("ASIC Temperature (°C)")
    ax1.set_title("Silicon Thermal Ramp & SHA-256 Checkpoints", loc="left")
    ax1.grid(True, ls="--", lw=0.5)
    ax1.legend(fontsize=8.0, loc="center right")

    ax2.set_xlabel("ASIC Temperature at Checkpoint (°C)")
    ax2.set_ylabel("PCC vs FP32 Golden Reference")
    if all_pcc:
        lo = min(0.998, min(all_pcc) - 0.005)
        ax2.set_ylim(lo, 1.0003)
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
        return
    d = json.loads(p.read_text())
    pipes = d.get("pipelines", [])
    dps = d.get("data_parallel_splits", [])
    if not pipes or not dps:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6))
    fig.suptitle(
        "Experiment 05 (Audited): Serial Two-Stage Breakdown & Multi-Repeat DP Split Scaling\n"
        "(Separated H2D/Compute/Handoff/D2H Timers | 3 × 4s Sustained DP Windows)",
        fontsize=12,
        fontweight="bold",
    )

    p_labels = ["e150 (6L) → e75 (4L)\n(Serial)", "e75 (6L) → e150 (4L)\n(Serial Inverted)"]
    idx = np.arange(len(p_labels))
    h2d = [x.get("input_h2d_ms", 0.0) for x in pipes]
    s1 = [x.get("stage1_compute_ms", 0.0) for x in pipes]
    ho = [x.get("handoff_ms", 0.0) for x in pipes]
    s2 = [x.get("stage2_compute_ms", 0.0) for x in pipes]
    d2h = [x.get("output_d2h_ms", 0.0) for x in pipes]

    b = np.zeros(len(pipes))
    for vals, col, lbl in [
        (h2d, "#64748b", "Input H2D"),
        (s1, C_E150, "Stage 1 Compute"),
        (ho, C_WARN, "Host PCIe Handoff"),
        (s2, C_E75, "Stage 2 Compute"),
        (d2h, "#94a3b8", "Output D2H"),
    ]:
        ax1.bar(idx, vals, 0.45, bottom=b, color=col, label=lbl)
        b = b + np.array(vals)
    for i, x in enumerate(pipes):
        ax1.text(i, b[i] + 0.6, f"{b[i]:.1f} ms\n({x['effective_tflops']:.2f} TF)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(idx)
    ax1.set_xticklabels(p_labels)
    ax1.set_ylabel("Median Step Latency (ms)")
    ax1.set_ylim(0, max(b) * 1.42)
    ax1.set_title("Serial Two-Stage Latency Decomposition (No Overlap)", loc="left")
    ax1.grid(True, axis="y", ls="--", lw=0.5)
    ax1.legend(loc="upper center", ncol=3, fontsize=7.8)

    dp_labels = ["e150 only\n(10:0)", "e75 only\n(0:10)", "Naive\n(5:5)", "Matched\n(6:4)", "Skewed\n(7:3)"]
    dp_tf = [x["combined_tflops"] for x in dps]
    err_lo = [max(0.0, x["combined_tflops"] - x.get("tflops_stats", {}).get("min", x["combined_tflops"])) for x in dps]
    err_hi = [max(0.0, x.get("tflops_stats", {}).get("max", x["combined_tflops"]) - x["combined_tflops"]) for x in dps]
    dp_cols = [C_E150, C_E75, C_MUTED, C_GOOD, C_DUAL]
    bars = ax2.bar(np.arange(len(dp_labels)), dp_tf, 0.55, color=dp_cols, yerr=[err_lo, err_hi], capsize=4, error_kw={"ecolor": "#f8fafc", "lw": 1.2})
    for bar, val, eh in zip(bars, dp_tf, err_hi):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + eh + 0.7, f"{val:.2f}\nTF/s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(dp_labels)))
    ax2.set_xticklabels(dp_labels)
    ax2.set_ylabel("Median Combined Throughput (TFLOP/s)")
    ax2.set_ylim(0, max(dp_tf) * 1.25)
    ax2.set_title("Data-Parallel Split Scaling (3 × 4s Windows, Min-Max Bars)", loc="left")
    ax2.grid(True, axis="y", ls="--", lw=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = PLOTS_DIR / "05_dual_card_pipeline_coupling.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_06_pcie_layout_isolation() -> None:
    p = DATA_DIR / "06_pcie_layout_results.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    if len(d.get("cards", [])) < 2:
        return
    c0, c1 = d["cards"][0]["points"], d["cards"][1]["points"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5))
    fig.suptitle(
        "Experiment 06: PCIe Layout Isolation — ROW_MAJOR vs TILE Transfer Bandwidth & Crossover Ratio\n"
        "(Direct Test of Audit #8 & #9: Is Host Tilization the Bottleneck?)",
        fontsize=12,
        fontweight="bold",
    )

    mb0 = [x["tensor_mb"] for x in c0]
    mb1 = [x["tensor_mb"] for x in c1]
    ax1.plot(mb0, [x["ROW_MAJOR_bfloat16_h2d_gbps"]["median"] for x in c0], "o-", color=C_E150, lw=2.2, label="e150 ROW_MAJOR H2D")
    ax1.plot(mb0, [x["TILE_bfloat16_h2d_gbps"]["median"] for x in c0], "o--", color=C_E150, lw=1.6, alpha=0.75, label="e150 TILE H2D")
    ax1.plot(mb0, [x["ROW_MAJOR_bfloat16_d2h_gbps"]["median"] for x in c0], "o:", color=C_GOOD, lw=1.6, label="e150 ROW_MAJOR D2H")
    ax1.plot(mb1, [x["ROW_MAJOR_bfloat16_h2d_gbps"]["median"] for x in c1], "s-", color=C_E75, lw=2.2, label="e75 ROW_MAJOR H2D")
    ax1.plot(mb1, [x["TILE_bfloat16_h2d_gbps"]["median"] for x in c1], "s--", color=C_E75, lw=1.6, alpha=0.75, label="e75 TILE H2D")
    ax1.plot(mb1, [x["ROW_MAJOR_bfloat16_d2h_gbps"]["median"] for x in c1], "s:", color=C_WARN, lw=1.6, label="e75 ROW_MAJOR D2H")
    ax1.set_xscale("log")
    ax1.set_xlabel("Tensor Size (MB, log scale)")
    ax1.set_ylabel("Median Bandwidth (GB/s)")
    ax1.set_title("ROW_MAJOR vs TILE Layout Bandwidth (7 Repeats)", loc="left")
    ax1.grid(True, which="both", ls="--", lw=0.5)
    ax1.legend(fontsize=8.0, ncol=2)

    n0 = [x["matrix_n"] for x in c0]
    r0 = [x["xfer_over_compute_ratio"] for x in c0]
    r1 = [x["xfer_over_compute_ratio"] for x in c1]
    ax2.plot(n0, r0, "o-", color=C_E150, lw=2.2, label="e150 (Best Layout Xfer / Batched Compute)")
    ax2.plot(n0, r1, "s-", color=C_E75, lw=2.2, label="e75 (Best Layout Xfer / Batched Compute)")
    ax2.axhline(1.0, color=C_GOOD, ls="--", lw=1.3, label="Crossover = 1.0 (below = compute-bound)")
    ax2.set_yscale("log")
    ax2.set_xlabel("Square GEMM Dimension N")
    ax2.set_ylabel("Transfer Time / Batched Compute Time (log)")
    ax2.set_title("Transfer-to-Compute Ratio (>1 = Host/PCIe-Bound)", loc="left")
    ax2.grid(True, which="both", ls="--", lw=0.5)
    ax2.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = PLOTS_DIR / "06_pcie_layout_isolation.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_07_accuracy_confound_isolation() -> None:
    p = DATA_DIR / "07_accuracy_isolation_results.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    if not d.get("cards"):
        return
    pts = d["cards"][0]["points"]  # e150 (deterministic across both SKUs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6))
    fig.suptitle(
        "Experiment 07: Decoupling the bf16/HiFi4 vs LoFi Accuracy Confounds (Audit #6)\n"
        "(Single-Factor Sweep: Fidelity × Approx Mode, Input vs Output Dtype, Original vs Quantized-Input FP64 Ref)",
        fontsize=11.8,
        fontweight="bold",
    )

    # Panel 1: Factor A (fidelity x approx_mode) — prefer N=2048 if present, else all
    target_n = 2048 if any(x.get("matrix_n") == 2048 for x in pts) else (pts[0].get("matrix_n") if pts else None)
    sub = [x for x in pts if target_n is None or x.get("matrix_n") == target_n]
    fa = [x for x in sub if x.get("factor") == "A"]
    fids = ["HiFi4", "HiFi2", "LoFi"]
    idx = np.arange(len(fids))
    w = 0.2
    for j, (dist, approx, col, lbl) in enumerate([
        ("normal_0.05", False, C_E150, "N(0,0.05) approx=False"),
        ("normal_0.05", True, "#0284c7", "N(0,0.05) approx=True"),
        ("uniform_pm1", False, C_E75, "U(-1,1) approx=False"),
        ("uniform_pm1", True, "#c2410c", "U(-1,1) approx=True"),
    ]):
        vals = []
        for fn in fids:
            m = [x["vs_quantized_inputs"]["rel_l2"]["median"] for x in fa if x["dist"] == dist and x["approx_mode"] == approx and x["fidelity"] == fn]
            vals.append(m[0] if m else 0.0)
        bars = ax1.bar(idx + (j - 1.5) * w, vals, w, color=col, label=lbl)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.001, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=45)
    ax1.set_xticks(idx)
    ax1.set_xticklabels(fids)
    ax1.set_ylabel("Median Relative L2 Error vs Quantized-Input FP64")
    ax1.set_title("Factor A: Math Fidelity × Approx Mode (bf16 in/out)", loc="left")
    ax1.set_ylim(0, max([x["vs_quantized_inputs"]["rel_l2"]["median"] for x in fa] or [0.05]) * 1.35)
    ax1.grid(True, axis="y", ls="--", lw=0.5)
    ax1.legend(fontsize=8.0, ncol=2)

    # Panel 2: Factors B (input dtype) & C (output dtype) on normal_0.05
    fb = [x for x in sub if x.get("factor") == "B" and x.get("dist") == "normal_0.05"]
    fc = [x for x in sub if x.get("factor") == "C" and x.get("dist") == "normal_0.05"]
    labels = [f"in={x['in_dtype']}\nout=bf16" for x in fb] + [f"in=bf16\nout={x['out_dtype']}" for x in fc]
    orig_v = [x["vs_original_inputs"]["rel_l2"]["median"] for x in fb + fc]
    quant_v = [x["vs_quantized_inputs"]["rel_l2"]["median"] for x in fb + fc]
    x2 = np.arange(len(labels))
    ax2.bar(x2 - 0.18, orig_v, 0.36, color=C_DUAL, label="vs Original Host Inputs (FP64)")
    ax2.bar(x2 + 0.18, quant_v, 0.36, color=C_GOOD, label="vs Device-Quantized Inputs (FP64)")
    ax2.set_yscale("log")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Relative L2 Error (log scale)")
    ax2.set_title("Factors B & C: Input Quantization vs Output Quantization (N(0,0.05))", loc="left")
    ax2.grid(True, which="both", axis="y", ls="--", lw=0.5)
    ax2.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = PLOTS_DIR / "07_accuracy_confound_isolation.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_08_free_running_scaling() -> None:
    p = DATA_DIR / "08_free_running_scaling_results.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    amort = d.get("amortization", {})
    summ = d.get("summary", {})
    if not amort:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5))
    fig.suptitle(
        "Experiment 08: Dispatch Amortization & Free-Running Threaded vs Lockstep Dual Scaling (Audit #3, #4)",
        fontsize=12.2,
        fontweight="bold",
    )

    batches = sorted([int(k) for k in amort.get("e150", {}).keys()])
    for ct, col, mk in [("e150", C_E150, "o-"), ("e75", C_E75, "s-")]:
        ys = [amort[ct][str(b)]["median"] for b in batches]
        lo = [max(0.0, ys[i] - amort[ct][str(b)]["min"]) for i, b in enumerate(batches)]
        hi = [max(0.0, amort[ct][str(b)]["max"] - ys[i]) for i, b in enumerate(batches)]
        ax1.errorbar(batches, ys, yerr=[lo, hi], fmt=mk, color=col, lw=2.0, capsize=3, label=f"Grayskull {ct}")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(batches)
    ax1.set_xticklabels([str(b) for b in batches])
    ax1.set_xlabel("GEMMs Dispatched per synchronize_device() (log2)")
    ax1.set_ylabel("Median Throughput (TFLOP/s)")
    ax1.set_title("Part 1: Host Launch/Sync Amortization Curve (N=2048)", loc="left")
    ax1.grid(True, ls="--", lw=0.5)
    ax1.legend()

    # Panel 2: Solo Sum vs Free-Running Dual vs Lockstep Dual
    cats, v_e150, v_e75, notes = [], [], [], []
    if "solo_sum_tflops" in summ:
        # Derive solo medians from runs
        runs = d.get("runs", {})
        s0 = np.median([r["e150"] for r in runs.get("solo_e150", []) if isinstance(r.get("e150"), (int, float))])
        s1 = np.median([r["e75"] for r in runs.get("solo_e75", []) if isinstance(r.get("e75"), (int, float))])
        cats.append("Solo Sum\n(Ideal 100%)")
        v_e150.append(float(s0))
        v_e75.append(float(s1))
        notes.append(f"{s0 + s1:.2f} TF\n(100.0%)")
    for key, label in [("free_dual", "Free-Running\n(Per-Card Threads)"), ("lockstep_dual", "Lockstep\n(3:2 Sync)")]:
        if key in summ:
            m0 = summ[key]["e150_tflops"]["median"]
            m1 = summ[key]["e75_tflops"]["median"]
            sc = summ[key]["scaling_vs_solo_sum"] * 100.0
            cats.append(label)
            v_e150.append(m0)
            v_e75.append(m1)
            notes.append(f"{m0 + m1:.2f} TF\n({sc:.1f}%)")
    if cats:
        idx = np.arange(len(cats))
        ax2.bar(idx, v_e150, 0.5, color=C_E150, label="e150 contribution")
        ax2.bar(idx, v_e75, 0.5, bottom=v_e150, color=C_E75, label="e75 contribution")
        for i, note in enumerate(notes):
            ax2.text(i, v_e150[i] + v_e75[i] + 0.8, note, ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax2.set_xticks(idx)
        ax2.set_xticklabels(cats)
        ax2.set_ylim(0, max([a + b for a, b in zip(v_e150, v_e75)]) * 1.36)
        ax2.set_ylabel("Combined Throughput (TFLOP/s)")
        ax2.set_title("Part 2 & 3: Free-Running vs Lockstep Dual Scaling", loc="left")
        ax2.grid(True, axis="y", ls="--", lw=0.5)
        ax2.legend(loc="upper center", ncol=2, fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "08_free_running_dual_scaling.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_09_overlapped_pipeline() -> None:
    p = DATA_DIR / "09_overlapped_pipeline_results.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    dec = d.get("decomposition", {})
    runs = d.get("runs", {})
    if not dec or not runs:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6))
    fig.suptitle(
        "Experiment 09: Clean Compute vs I/O Decomposition & True Overlapped Micro-Batch Pipeline (Audit #1, #2)",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: Pure resident compute (4L, 5L, 6L) vs H2D & D2H I/O
    metrics_k = ["compute_ms_4L", "compute_ms_5L", "compute_ms_6L", "h2d_ms", "d2h_ms"]
    m_lbls = ["4L Compute\n(resident)", "5L Compute\n(resident)", "6L Compute\n(resident)", "Input H2D\n(1024×1536)", "Output D2H\n(1024×1536)"]
    def get_m(card_name: str, k: str) -> float:
        if k in ("h2d_ms", "d2h_ms"):
            return float(dec[card_name]["io"][k])
        return float(dec[card_name][k])
    v0 = [get_m("e150", k) for k in metrics_k]
    v1 = [get_m("e75", k) for k in metrics_k]
    idx = np.arange(len(metrics_k))
    w = 0.36
    b0 = ax1.bar(idx - w / 2, v0, w, color=C_E150, label="Grayskull e150")
    b1 = ax1.bar(idx + w / 2, v1, w, color=C_E75, label="Grayskull e75")
    for bars in (b0, b1):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(idx)
    ax1.set_xticklabels(m_lbls, fontsize=8.5)
    ax1.set_ylabel("Median Time (ms)")
    ax1.set_ylim(0, max(v0 + v1) * 1.22)
    ax1.set_title("Part 1: Pure Resident Stage Compute vs Host I/O", loc="left")
    ax1.grid(True, axis="y", ls="--", lw=0.5)
    ax1.legend()

    # Panel 2: Serial vs Overlapped micro-batches/sec across all 6 configs
    keys = [
        "e150_6L->e75_4L", "e150_5L->e75_5L", "e150_4L->e75_6L",
        "e75_6L->e150_4L", "e75_5L->e150_5L", "e75_4L->e150_6L",
    ]
    keys = [k for k in keys if k in runs]
    ser = [runs[k]["serial"].get("median", 0.0) for k in keys]
    ovl = [runs[k]["overlapped"].get("median", 0.0) for k in keys]
    idx2 = np.arange(len(keys))
    ax2.bar(idx2 - w / 2, ser, w, color=C_MUTED, label="Serial (non-overlapped)")
    ax2.bar(idx2 + w / 2, ovl, w, color=C_GOOD, label="Overlapped (2-thread, 1/device)")
    for i, (sv, ov) in enumerate(zip(ser, ovl)):
        if ov > 0 and sv > 0:
            ax2.text(i + w / 2, ov + 1.5, f"{ov:.1f}\n({ov/sv:.2f}×)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_GOOD)
    ax2.set_xticks(idx2)
    ax2.set_xticklabels([k.replace("->", "\n→ ") for k in keys], fontsize=8.0)
    ax2.set_ylabel("Throughput (micro-batches / sec)")
    ax2.set_ylim(0, max(ser + ovl) * 1.28)
    ax2.set_title("Part 2: Serial vs Overlapped Pipeline Throughput (24 micro-batches)", loc="left")
    ax2.grid(True, axis="y", ls="--", lw=0.5)
    ax2.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "09_overlapped_pipeline.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_10_marginal_efficiency() -> None:
    p = DATA_DIR / "10_marginal_efficiency_results.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    summ = d.get("summary", {})
    if not summ:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6))
    fig.suptitle(
        "Experiment 10: True 3-State Idle Floor, Marginal Power & Clock-Normalized Efficiency (Audit #5, #7)\n"
        "(math_approx_mode=False, Randomized Config Order, 3 × 10s Windows, Common Thermal Start)",
        fontsize=11.8,
        fontweight="bold",
    )

    # Panel 1: 3-state idle floors
    states = [("idle_a_before_open", "Before Open\n(250 MHz)"), ("idle_b_after_open", "After Open\n(Settled 30s)"), ("idle_c_after_stress", "After Stress\n(Cooldown 20s)")]
    w = 0.35
    idx = np.arange(len(states))
    p0 = [float((d.get(k, {}).get("0", {}) or {}).get("power_w") or 0.0) for k, _ in states]
    p1 = [float((d.get(k, {}).get("1", {}) or {}).get("power_w") or 0.0) for k, _ in states]
    b0 = ax1.bar(idx - w / 2, p0, w, color=C_E150, label="Grayskull e150")
    b1 = ax1.bar(idx + w / 2, p1, w, color=C_E75, label="Grayskull e75")
    for bars in (b0, b1):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f} W", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(idx)
    ax1.set_xticklabels([lbl for _, lbl in states])
    ax1.set_ylabel("Mean Idle Board Power (W)")
    ax1.set_ylim(0, max(p0 + p1) * 1.25)
    ax1.set_title("Part 1: 3-State Idle Power Floor Characterization", loc="left")
    ax1.grid(True, axis="y", ls="--", lw=0.5)
    ax1.legend()

    # Panel 2: Clock-normalized TFLOP/s per GHz and Marginal TFLOP/s per Watt
    cfgs = list(summ.get("0", {}).keys())
    idx2 = np.arange(len(cfgs))
    w2 = 0.2
    tfw0 = [summ["0"][c]["tflops_per_board_w"]["median"] for c in cfgs]
    tmw0 = [summ["0"][c]["tflops_per_marginal_w"]["median"] for c in cfgs]
    tfw1 = [summ["1"][c]["tflops_per_board_w"]["median"] for c in cfgs]
    tmw1 = [summ["1"][c]["tflops_per_marginal_w"]["median"] for c in cfgs]
    ax2.bar(idx2 - 1.5 * w2, tfw0, w2, color=C_E150, alpha=0.5, label="e150 Board TF/W")
    ax2.bar(idx2 - 0.5 * w2, tmw0, w2, color=C_E150, label="e150 Marginal TF/W")
    ax2.bar(idx2 + 0.5 * w2, tfw1, w2, color=C_E75, alpha=0.5, label="e75 Board TF/W")
    ax2.bar(idx2 + 1.5 * w2, tmw1, w2, color=C_E75, label="e75 Marginal TF/W")
    ax2.set_xticks(idx2)
    ax2.set_xticklabels([c.replace("bfloat", "bf") for c in cfgs], rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylabel("TFLOP/s per Watt")
    ax2.set_ylim(0, max(tfw0 + tmw0 + tfw1 + tmw1) * 1.25)
    ax2.set_title("Part 2: Board vs Marginal Power Efficiency (Active − Idle Floor)", loc="left")
    ax2.grid(True, axis="y", ls="--", lw=0.5)
    ax2.legend(fontsize=8.0, ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = PLOTS_DIR / "10_idle_floor_and_marginal_efficiency.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_11_gemm_timing_validation() -> None:
    p = DATA_DIR / "11_gemm_timing_validation_results.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    cards = d.get("cards", [])
    if len(cards) < 2:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6))
    fig.suptitle(
        "Experiment 11: Large-N GEMM Timing Validation (Audit2 #1)\n"
        "(Slope vs Batch-16 vs Dependent Chain vs Readback Fence across N = 2048, 3072, 4096)",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: HiFi4 & LoFi dependent-chain vs batch-16 TFLOP/s on e150 and e75
    dims = sorted({x["matrix_n"] for x in cards[0]["points"]})
    x = np.arange(len(dims))
    w = 0.18
    for ci, (card, col) in enumerate([(cards[0], C_E150), (cards[1], C_E75)]):
        h4 = {r["matrix_n"]: r for r in card["points"] if r["fidelity"] == "HiFi4"}
        lf = {r["matrix_n"]: r for r in card["points"] if r["fidelity"] == "LoFi"}
        b16_h4 = [h4[n]["tflops_batch16_as_exp02"] for n in dims]
        chn_h4 = [h4[n]["tflops_dependent_chain"] for n in dims]
        chn_lf = [lf[n]["tflops_dependent_chain"] for n in dims]
        off = (-1.5 if ci == 0 else 0.5) * w
        ax1.bar(x + off, b16_h4, w, color=col, alpha=0.45, label=f"{card['card_type']} HiFi4 Batch-16")
        ax1.bar(x + off + w, chn_h4, w, color=col, label=f"{card['card_type']} HiFi4 Dep. Chain")
        ax1.plot(x + off + w, chn_lf, "D--", ms=5, color=C_GOOD if ci == 0 else C_WARN, lw=1.6, label=f"{card['card_type']} LoFi Dep. Chain")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"N={n}" for n in dims])
    ax1.set_ylabel("Validated Throughput (TFLOP/s)")
    ax1.set_title("Independent Batch-16 vs Dependent Chain Throughput", loc="left")
    ax1.grid(True, axis="y", ls="--", lw=0.5)
    ax1.legend(fontsize=7.8, ncol=2)

    # Panel 2: Time vs GEMM count linearity for e150 HiFi4 (sync vs readback)
    h4_e150 = [r for r in cards[0]["points"] if r["fidelity"] == "HiFi4"]
    cols = [C_E150, C_DUAL, C_GOOD]
    for r, col in zip(h4_e150, cols):
        ks = sorted(int(k) for k in r["sync_times_s"].keys())
        ts_sync = [r["sync_times_s"][str(k)] * 1e3 for k in ks]
        ts_rb = [r["readback_times_s"][str(k)] * 1e3 for k in ks]
        ax2.plot(ks, ts_sync, "o-", color=col, lw=2.0, label=f"e150 N={r['matrix_n']} sync (R²={r['linear_fit_r2']:.5f}, PCC={r['output_pcc_vs_fp32']:.4f})")
        ax2.plot(ks, ts_rb, "x:", color=col, lw=1.4, alpha=0.8)
    ax2.set_xlabel("Number of GEMMs Dispatched (k)")
    ax2.set_ylabel("Total Wall Time (ms)")
    ax2.set_title("e150 HiFi4 Count Linearity (solid=sync, dotted=readback)", loc="left")
    ax2.grid(True, ls="--", lw=0.5)
    ax2.legend(fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out = PLOTS_DIR / "11_gemm_timing_validation.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_12_telemetry_starvation() -> None:
    p = DATA_DIR / "12_telemetry_starvation_results.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    acts = d.get("activities", {})
    guards = d.get("guard_latency", [])
    if not acts:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6))
    fig.suptitle(
        "Experiment 12: Python-Thread Telemetry GIL Starvation & Thermal-Guard Latency (Audit2 #2, #15)",
        fontsize=12.2,
        fontweight="bold",
    )

    names = list(acts.keys())
    hz = [acts[k]["effective_hz"] for k in names]
    gaps = [acts[k]["max_gap_s"] or 0.0 for k in names]
    idx = np.arange(len(names))
    ax1.bar(idx - 0.18, hz, 0.36, color=C_E150, label="Effective Sample Rate (Hz)")
    ax1.axhline(4.0, color=C_GOOD, ls="--", lw=1.2, label="Nominal 4.0 Hz")
    ax1.set_xticks(idx)
    ax1.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7.8)
    ax1.set_ylabel("Effective Sample Rate (Hz)")
    ax1.set_title("Sampler Rate & Worst Blind Gap by Main-Thread Activity", loc="left")
    ax1.grid(True, axis="y", ls="--", lw=0.5)
    ax1b = ax1.twinx()
    ax1b.bar(idx + 0.18, gaps, 0.36, color=C_DANGER, alpha=0.8, label="Max Blind Gap (s)")
    ax1b.set_ylabel("Max Inter-Sample Blind Gap (s)", color=C_DANGER)
    ax1b.tick_params(axis="y", colors=C_DANGER)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1b.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.0)

    if guards:
        g_lbls = [g["activity"] for g in guards]
        det = [g.get("detection_latency_s") or 0.0 for g in guards]
        rct = [g.get("reaction_latency_s") or 0.0 for g in guards]
        ix2 = np.arange(len(g_lbls))
        ax2.bar(ix2, det, 0.45, color=C_WARN, label="Detection Latency (sampler blind time)")
        ax2.bar(ix2, rct, 0.45, bottom=det, color=C_DANGER, label="Reaction Latency (cooperative check)")
        for i, (a, b) in enumerate(zip(det, rct)):
            ax2.text(i, a + b + 0.05, f"{a + b:.2f} s", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax2.set_xticks(ix2)
        ax2.set_xticklabels(g_lbls)
        ax2.set_ylabel("Guard Latency (seconds)")
        ax2.set_ylim(0, max([a + b for a, b in zip(det, rct)] or [1.0]) * 1.3)
        ax2.set_title("Induced Thermal-Trip Detection & Reaction Latency", loc="left")
        ax2.grid(True, axis="y", ls="--", lw=0.5)
        ax2.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "12_telemetry_gil_starvation.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_13_idle_floor_hysteresis() -> None:
    p = DATA_DIR / "13_idle_floor_hysteresis_results.json"
    tel_p = DATA_DIR / "13_idle_floor_hysteresis_telemetry.csv"
    if not p.exists() or not tel_p.exists():
        return
    d = json.loads(p.read_text())
    tel = load_csv(tel_p)
    cards = d.get("cards", [])
    if len(cards) < 2:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6))
    fig.suptitle(
        "Experiment 13: Idle Power Floor vs Silicon Temperature — Leakage vs State Hysteresis (Audit2 #3)",
        fontsize=12.2,
        fontweight="bold",
    )

    for ax, card, col in [(ax1, cards[0], C_E150), (ax2, cards[1], C_E75)]:
        ct = card["card_type"]
        pre = [r for r in tel if r["card_type"] == ct and r["phase"] == f"t13_{ct}_pre_idle"]
        post = [r for r in tel if r["card_type"] == ct and r["phase"] == f"t13_{ct}_post_idle"]
        tx0, px0 = xy_series(pre, "temp_c", "power_w")
        tx1, px1 = xy_series(post, "temp_c", "power_w")
        if tx0:
            ax.scatter(tx0, px0, s=18, color=C_GOOD, alpha=0.8, label=f"Pre-stress idle (mean {card.get('pre_power_mean_w')} W)")
        if tx1:
            ax.scatter(tx1, px1, s=14, color=col, alpha=0.65, label=f"Post-stress cooldown (mean {card.get('post_power_mean_w')} W)")
        fit = card.get("leakage_fit", {})
        if fit and fit.get("temp_range_c"):
            xs = np.linspace(fit["temp_range_c"][0], fit["temp_range_c"][1], 50)
            ys = fit["p_at_40c_w"] + fit["w_per_c"] * (xs - 40.0)
            ax.plot(xs, ys, "--", color=C_WARN, lw=1.8, label=f"Fit: {fit['p_at_40c_w']:.1f}W@40C + {fit['w_per_c']:.2f}W/°C (R²={fit['r2']})")
        verdict = card.get("verdict", "")
        delta = card.get("mean_post_minus_pre_at_equal_t_w")
        sub = f"Verdict: {verdict}" + (f" (equal-T Δ = {delta:+.2f} W)" if delta is not None else "")
        ax.set_title(f"Grayskull {ct} — {sub}", loc="left", fontsize=10.2)
        ax.set_xlabel("ASIC Temperature (°C)")
        ax.set_ylabel("Idle Board Power (W)")
        ax.grid(True, ls="--", lw=0.5)
        ax.legend(fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "13_idle_floor_hysteresis.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("Wrote", out)


def plot_14_multiprocess_scaling() -> None:
    p14 = DATA_DIR / "14_multiprocess_scaling_results.json"
    p08 = DATA_DIR / "08_free_running_scaling_results.json"
    if not p14.exists():
        return
    d14 = json.loads(p14.read_text())
    s14 = d14.get("summary", {})
    if not s14:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5))
    fig.suptitle(
        "Experiment 14: Multi-Process Dual-Card Scaling (No Shared GIL) vs Threads & Lockstep (Audit2 #4)",
        fontsize=12.2,
        fontweight="bold",
    )

    cats, v0, v1, notes = [], [], [], []
    if s14.get("solo_e150", {}).get("n") and s14.get("solo_e75", {}).get("n"):
        a, b = s14["solo_e150"]["median"], s14["solo_e75"]["median"]
        cats.append("Solo Sum\n(Exp 14 Ideal)")
        v0.append(a)
        v1.append(b)
        notes.append(f"{a + b:.2f} TF\n(100.0%)")
    if s14.get("dual_e150", {}).get("n") and s14.get("dual_e75", {}).get("n"):
        a, b = s14["dual_e150"]["median"], s14["dual_e75"]["median"]
        sc = s14.get("scaling_vs_solo_sum", 0.0) * 100.0
        cats.append("Multi-Process\n(1 Proc / Card)")
        v0.append(a)
        v1.append(b)
        notes.append(f"{a + b:.2f} TF\n({sc:.1f}%)")
    elif s14.get("dual_e150", {}).get("n"):
        a = s14["dual_e150"]["median"]
        n0 = s14["dual_e150"]["n"]
        cats.append("Multi-Process\n(Exp 14: e75 timeout)")
        v0.append(a)
        v1.append(0.0)
        notes.append(f"{a:.2f} TF (n={n0}/3)\n(e75 0/3 timeout)")
    if p08.exists():
        s08 = json.loads(p08.read_text()).get("summary", {})
        for key, lbl in [("lockstep_dual", "Lockstep 3:2\n(Exp 08)"), ("free_dual", "2 Python Threads\n(Exp 08 GIL)")]:
            if key in s08:
                a, b = s08[key]["e150_tflops"]["median"], s08[key]["e75_tflops"]["median"]
                sc = s08[key]["scaling_vs_solo_sum"] * 100.0
                cats.append(lbl)
                v0.append(a)
                v1.append(b)
                notes.append(f"{a + b:.2f} TF\n({sc:.1f}%)")

    if cats:
        idx = np.arange(len(cats))
        ax1.bar(idx, v0, 0.5, color=C_E150, label="e150 TFLOP/s")
        ax1.bar(idx, v1, 0.5, bottom=v0, color=C_E75, label="e75 TFLOP/s")
        for i, note in enumerate(notes):
            ax1.text(i, v0[i] + v1[i] + 0.7, note, ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax1.set_xticks(idx)
        ax1.set_xticklabels(cats, fontsize=8.5)
        ax1.set_ylim(0, max([a + b for a, b in zip(v0, v1)]) * 1.32)
        ax1.set_ylabel("Combined Throughput (TFLOP/s)")
        ax1.set_title("Dual-Card Scaling Across Dispatch Architectures", loc="left")
        ax1.grid(True, axis="y", ls="--", lw=0.5)
        ax1.legend(loc="upper center", ncol=2, fontsize=8.5)

    # Panel 2: Per-card retention comparison
    ret_lbls, r_e150, r_e75 = [], [], []
    if "e150_retention" in s14:
        ret_lbls.append("Multi-Process\n(Exp 14)")
        r_e150.append(s14["e150_retention"] * 100.0)
        r_e75.append(s14["e75_retention"] * 100.0)
    if p08.exists():
        s08 = json.loads(p08.read_text()).get("summary", {})
        for key, lbl in [("lockstep_dual", "Lockstep 3:2\n(Exp 08)"), ("free_dual", "2 Threads\n(Exp 08)")]:
            if key in s08:
                ret_lbls.append(lbl)
                r_e150.append(s08[key]["e150_retention"] * 100.0)
                r_e75.append(s08[key]["e75_retention"] * 100.0)
    if ret_lbls:
        idx2 = np.arange(len(ret_lbls))
        w = 0.35
        b0 = ax2.bar(idx2 - w / 2, r_e150, w, color=C_E150, label="e150 retention (%)")
        b1 = ax2.bar(idx2 + w / 2, r_e75, w, color=C_E75, label="e75 retention (%)")
        for bars in (b0, b1):
            for bar in bars:
                h = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.axhline(100.0, color=C_GOOD, ls="--", lw=1.1, alpha=0.8)
        ax2.set_xticks(idx2)
        ax2.set_xticklabels(ret_lbls)
        ax2.set_ylim(0, 120)
        ax2.set_ylabel("Per-Card Throughput Retention (% of Solo)")
        ax2.set_title("Per-Card Retention: Host GIL vs True Multi-Process", loc="left")
        ax2.grid(True, axis="y", ls="--", lw=0.5)
        ax2.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = PLOTS_DIR / "14_multiprocess_dual_scaling.png"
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
    plot_06_pcie_layout_isolation()
    plot_07_accuracy_confound_isolation()
    plot_08_free_running_scaling()
    plot_09_overlapped_pipeline()
    plot_10_marginal_efficiency()
    plot_11_gemm_timing_validation()
    plot_12_telemetry_starvation()
    plot_13_idle_floor_hysteresis()
    plot_14_multiprocess_scaling()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
