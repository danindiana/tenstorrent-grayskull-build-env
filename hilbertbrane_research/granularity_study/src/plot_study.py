#!/usr/bin/env python3
"""Generate 4 publication-grade 180-DPI plots from raw JSON outputs of Suites 1-4."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_DIR = Path(__file__).resolve().parents[1]
RES_DIR = STUDY_DIR / "results"
PLOTS_DIR = STUDY_DIR / "plots"

plt.rcParams.update({
    "figure.facecolor": "#0D1321",
    "axes.facecolor": "#151E30",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#E2E8F0",
    "text.color": "#F1F5F9",
    "xtick.color": "#CBD5E1",
    "ytick.color": "#CBD5E1",
    "grid.color": "#334155",
    "legend.facecolor": "#1E293B",
    "legend.edgecolor": "#475569",
})

C_CYAN = "#00E5FF"
C_AMBER = "#FF7A18"
C_GREEN = "#22C55E"
C_PURPLE = "#A855F7"
C_RED = "#EF4444"
C_MUTED = "#94A3B8"


def plot_01_mechanism_isolation() -> None:
    d = json.loads((RES_DIR / "suite1_mechanism_isolation.json").read_text())["results"]
    keys = [
        ("S1_Shuffled3f_control", "Shuffled 3-Factor"),
        ("S1_Base0_scalar3f_b1", "Base-0 (Scalar 3F, b=1)"),
        ("S1_plus_M1_dense_local_only", "+M1 Dense b=32 (3F)"),
        ("S1_plus_M3_multitimescale_only", "+M3 Multi-λ (3F)"),
        ("S1_plus_M4a_matrix_mem_only", "+M4a Matrix-Outer (3F)"),
        ("S1_plus_M4b_hopfield_only", "+M4b Hopfield (3F)"),
        ("S1_plus_M2_vector_credit_only", "+M2 Vector DFA Only"),
        ("S1_M2_plus_M1_dense_b32", "+M2 + M1 (Dense b=32)"),
        ("S1_M2_plus_M3_multitimescale", "+M2 + M3 (Multi-λ)"),
        ("S1_M2_plus_M4a_matrix_outer", "+M2 + M4a (Matrix-Outer)"),
        ("S1_M2_plus_M4b_hopfield_slot", "+M2 + M4b (Hopfield)"),
        ("S1_M2M3_plus_M5a_cons_only", "+M2+M3 + M5a Cons Only"),
        ("S1_M2M3_plus_XdG_only", "+M2+M3 + XdG Only"),
        ("S1_M2M3_plus_M5b_cons_and_XdG", "+M2+M3 + M5a + XdG"),
    ]
    tasks = [("T1_acc", "T1\nClass"), ("T2_acc", "T2\nDelay16"), ("T3_acc", "T3\nAssoc"), ("T4_acc", "T4\nCtx-XOR"), ("T5_adapt_B", "T5\nReversal"), ("T6_B_acc", "T6B\nNew Ctx"), ("T6_A_after", "T6A\nRetain")]
    mat = np.array([[d[k]["summary"][tk]["mean"] * 100.0 for tk, _ in tasks] for k, _ in keys])

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([lbl for _, lbl in tasks], fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([lbl for _, lbl in keys], fontsize=9.0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0F172A" if v > 62 else "#F8FAFC")
    ax.axhline(5.5, color=C_CYAN, lw=1.6, ls="--")
    ax.axhline(10.5, color=C_AMBER, lw=1.4, ls="--")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Held-Out Accuracy (%)", fontsize=9.5)
    ax.set_title("Suite 1: Independent Mechanism Isolation Before Combining (Validation Seeds [201, 202, 203])", fontsize=11.8, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_mechanism_isolation_matrix.png", dpi=180)
    plt.close(fig)


def plot_02_granularity_sweep() -> None:
    d = json.loads((RES_DIR / "suite2_granularity_sweep.json").read_text())["results"]
    gran = [
        ("G1_Scalar_b1", "G1\nb=1"),
        ("G2a_Vector_b4", "G2a\nb=4"),
        ("G2b_Vector_b8", "G2b\nb=8"),
        ("G2c_Vector_b16", "G2c\nb=16"),
        ("G2d_TileMicrocol_b32", "G2d\nb=32"),
        ("G3_MatrixRecurrent_b32", "G3\nMatRec"),
        ("G4_HopfieldMicrocol_b32", "G4\nHopf"),
        ("PosCtrl_BPTT_GRU_EWC_H52", "GRU+EWC\nH=52"),
    ]
    x = np.arange(len(gran))
    t3 = [d[k]["summary"]["T3_acc"]["mean"] * 100.0 for k, _ in gran]
    t6a = [d[k]["summary"]["T6_A_after"]["mean"] * 100.0 for k, _ in gran]
    mean6 = [np.mean([d[k]["summary"][m]["mean"] * 100.0 for m in ("T1_acc", "T2_acc", "T3_acc", "T4_acc", "T5_adapt_B", "T6_B_acc", "T6_A_after")]) for k, _ in gran]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))
    w = 0.26
    ax1.bar(x - w, t3, w, color=C_CYAN, label="T3 Partial-Cue Associative Recall")
    ax1.bar(x, t6a, w, color=C_GREEN, label="T6A Continual Retention (No Replay)")
    ax1.bar(x + w, mean6, w, color=C_AMBER, label="7-Metric Mean Across T1–T6")
    ax1.axhline(85.0, color="#F8FAFC", ls="--", lw=1.0, alpha=0.6, label="Frozen 85% Bar")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in gran], fontsize=8.5)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Iso-Budget Granularity Sweep (P ≈ 12.8k Params)", loc="left", fontweight="bold")
    ax1.grid(True, axis="y", ls="--", lw=0.5)
    ax1.legend(fontsize=8.0, loc="lower right")

    # Right panel: Inter-block communication bytes/tick across b=1..32 at EXACT iso-param P_rec=8,192
    bs = ["G1_Scalar_b1", "G2a_Vector_b4", "G2b_Vector_b8", "G2c_Vector_b16", "G2d_TileMicrocol_b32"]
    b_lbls = ["b=1\n(128 scalar)", "b=4\n(32 blks)", "b=8\n(16 blks)", "b=16\n(8 blks)", "b=32\n(4 tiles)"]
    comm = [d[k]["resources"]["interblock_comm_bytes_bf16_per_tick"] for k in bs]
    bars = ax2.bar(range(len(bs)), comm, 0.55, color=[C_RED, C_AMBER, C_AMBER, C_CYAN, C_GREEN])
    for i, v in enumerate(comm):
        ax2.text(i, v * 1.12, f"{v:,} B", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_ylim(100, 50000)
    ax2.set_xticks(range(len(bs)))
    ax2.set_xticklabels(b_lbls, fontsize=8.8)
    ax2.set_ylabel("Inter-Block Comm (BF16 Bytes / Tick / Sample, log)")
    ax2.set_title("63× Inter-Block Comm Collapse at Exact Iso-Param Budget", loc="left", fontweight="bold")
    ax2.grid(True, axis="y", ls="--", lw=0.5)

    fig.suptitle("Suite 2: Computational Granularity as an Independent Variable (Validation Seeds [201, 202, 203])", fontsize=12.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(PLOTS_DIR / "02_granularity_comm_vs_accuracy.png", dpi=180)
    plt.close(fig)


def plot_03_minimal_primitive_confirmation() -> None:
    s3 = json.loads((RES_DIR / "suite3_minimal_primitive_confirmation.json").read_text())["results"]
    s4 = json.loads((RES_DIR / "suite4_grayskull_results.json").read_text())["part_4c_live_learning"]

    rows = [
        ("Hilbertbrane-Mini\n(8.4k, LIF+Q12+3F)", s3["Baseline_Hilbertbrane_Mini"]["summary"]),
        ("LinearRidge\n(260 params)", s3["Baseline_LinearRidge"]["summary"]),
        ("MLP-2Layer\n(4.4k params)", s3["Baseline_MLP2Layer_H64"]["summary"]),
        ("BPTT-GRU H=16\n(2.5k params)", s3["PosCtrl_BPTT_GRU_H16"]["summary"]),
        ("BPTT-GRU+EWC H=52\n(13.6k params)", s3["PosCtrl_BPTT_GRU_EWC_H52"]["summary"]),
        ("BPTT-GRU+EWC H=128\n(62.7k params)", s3["PosCtrl_BPTT_GRU_EWC_H128"]["summary"]),
        ("TileMin M=1 G3 (CPU)\n(2.2k, 1 tile)", s3["TileMin_M1_D32_G3_MatrixOuter"]["summary"]),
        ("TileMin M=1 G4 (CPU)\n(2.2k, 1 tile)", s3["TileMin_M1_D32_G4_HopfieldSlot"]["summary"]),
        ("TileMin M=1 G3 (e150)\n(LIVE bf16 silicon)", s4["Grayskull_e150_TileMin_M1_D32_G3"]["summary"]),
        ("TileMin M=2 G3 (e150)\n(LIVE bf16 silicon)", s4["Grayskull_e150_TileMin_M2_D64_G3"]["summary"]),
    ]
    tasks = [("T1_acc", "T1\nClass"), ("T2_acc", "T2\nDelay16"), ("T3_acc", "T3\nAssoc"), ("T4_acc", "T4\nCtx-XOR"), ("T5_adapt_B", "T5\nReversal"), ("T6_B_acc", "T6B\nNew Ctx"), ("T6_A_after", "T6A\nRetain")]
    mat = np.array([[summ[tk]["mean"] * 100.0 for tk, _ in tasks] for _, summ in rows])

    fig, ax = plt.subplots(figsize=(12.0, 6.2))
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([lbl for _, lbl in tasks], fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lbl for lbl, _ in rows], fontsize=8.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A" if v > 62 else "#F8FAFC")
    ax.axhline(5.5, color=C_CYAN, lw=1.8, ls="--")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Held-Out Accuracy (%)", fontsize=9.5)
    ax.set_title("Suite 3 & 4C: Minimal Hardware-Native Primitive vs. Baselines & BPTT-GRU (Untouched Confirmation Seeds [301, 302, 303])", fontsize=11.3, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_minimal_primitive_vs_gru_confirmation.png", dpi=180)
    plt.close(fig)


def plot_04_grayskull_utilization() -> None:
    s4 = json.loads((RES_DIR / "suite4_grayskull_results.json").read_text())
    util = [r for r in s4["part_4a_utilization"] if r.get("resident") and r.get("B") == 256]
    dual = s4["part_4d_dual_card"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5))
    ms = [f"M={r['M']}\nD={r['D']}" for r in util]
    tfs = [r["measured_tflops"] for r in util]
    spds = [r["speedup_vs_cpu"] for r in util]
    x = np.arange(len(util))

    b1 = ax1.bar(x - 0.18, tfs, 0.36, color=C_CYAN, label="Measured e150 TFLOP/s (bf16/HiFi2)")
    for i, (tf, r) in enumerate(zip(tfs, util)):
        ax1.text(i - 0.18, tf + 0.14, f"{tf:.2f}\n({r['pct_of_theoretical_hifi2_peak']:.1f}%)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ms, fontsize=8.5)
    ax1.set_ylabel("Measured Throughput (TFLOP/s)", color=C_CYAN)
    ax1.set_ylim(0, max(tfs) * 1.32)
    ax1.set_title("Measured Utilization (% of 132.9 TF/s HiFi2 Peak) & CPU Speedup", loc="left", fontweight="bold")
    ax1.grid(True, axis="y", ls="--", lw=0.5)

    ax1b = ax1.twinx()
    ax1b.plot(x + 0.18, spds, "o-", color=C_AMBER, lw=2.2, ms=6.5, label="Speedup vs. Host CPU FP32")
    ax1b.axhline(1.0, color=C_RED, ls=":", lw=1.2, label="1.0× CPU Parity")
    for i, sp in enumerate(spds):
        ax1b.text(i + 0.18, sp + 0.35, f"{sp:.2f}×", ha="center", va="bottom", fontsize=8.0, color=C_AMBER, fontweight="bold")
    ax1b.set_ylabel("Speedup vs. Ryzen 7 7700 CPU (×)", color=C_AMBER)
    ax1b.set_ylim(0, max(spds) * 1.25)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1b.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.8)

    # Panel 2: Dual-card lockstep scaling + host-stepped vs resident comparison
    cats = ["Solo e150\n(M=64, D=2048)", "Solo e75\n(M=64, D=2048)", "Dual 3:2 Lockstep\n(e150 + e75)"]
    v0 = [dual["solo_e150"]["tflops"], 0.0, dual["dual_lockstep_3_2"]["e150_tflops"]]
    v1 = [0.0, dual["solo_e75"]["tflops"], dual["dual_lockstep_3_2"]["e75_tflops"]]
    idx = np.arange(len(cats))
    ax2.bar(idx, v0, 0.48, color=C_CYAN, label="Grayskull e150")
    ax2.bar(idx, v1, 0.48, bottom=v0, color=C_AMBER, label="Grayskull e75")
    totals = [v0[i] + v1[i] for i in range(len(cats))]
    notes = [f"{totals[0]:.2f} TF/s", f"{totals[1]:.2f} TF/s", f"{totals[2]:.2f} TF/s\n({dual['dual_lockstep_3_2']['scaling_vs_solo_sum']*100:.1f}% scaling)"]
    for i, note in enumerate(notes):
        ax2.text(i, totals[i] + 0.25, note, ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylim(0, max(totals) * 1.28)
    ax2.set_ylabel("Measured End-to-End Rollout + Local Update TFLOP/s")
    ax2.set_title("Dual-Card Resident Microcolumn Rollout + Local DFA-eprop Scaling", loc="left", fontweight="bold")
    ax2.grid(True, axis="y", ls="--", lw=0.5)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Suite 4: Physical Tenstorrent Grayskull (e150 + e75) Utilization, Speedup & Dual-Card Scaling", fontsize=12.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(PLOTS_DIR / "04_grayskull_utilization_and_scaling.png", dpi=180)
    plt.close(fig)


def main() -> int:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_01_mechanism_isolation()
    plot_02_granularity_sweep()
    plot_03_minimal_primitive_confirmation()
    plot_04_grayskull_utilization()
    print("Wrote 4 plots to", PLOTS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
