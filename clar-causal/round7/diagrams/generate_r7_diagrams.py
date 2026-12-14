"""Minimalist pedagogical 300-DPI diagram generator for CLAR-Causal Round 7."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROUND7_ROOT = Path(__file__).resolve().parent.parent


def generate_r7_diagrams(split: str = "confirm") -> None:
    core = json.loads((ROUND7_ROOT / f"results/r7_core_{split}.json").read_text(encoding="utf-8"))
    live_path = ROUND7_ROOT / f"results/r7_live_e150_{split}.json"
    hw_path = ROUND7_ROOT / f"results/r7_hardware_topologies_{split}.json"
    live = json.loads(live_path.read_text(encoding="utf-8")) if live_path.exists() else None
    hw = json.loads(hw_path.read_text(encoding="utf-8")) if hw_path.exists() else None

    diag_dir = ROUND7_ROOT / "diagrams"
    diag_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.28})

    # Fig 1: World Model Horizon Scaling (R7-02) + Hierarchical Depth Scaling (R7-03)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    wm = core["R7-02_world_models"]
    hs = wm["horizons"]
    for m, label, col in [
        ("empirical_table", "Empirical Table", "#d62728"),
        ("recurrent_mlp", "Recurrent MLP", "#ff7f0e"),
        ("dynamic_bayesian_network", "DBN", "#9467bd"),
        ("learned_scm", "Learned SCM (CLAR)", "#1f77b4"),
        ("analytical_neural_residual", "Analytical-Residual (CLAR)", "#2ca02c"),
    ]:
        ys = [wm["interventional_mae_by_horizon"][m][str(h)] for h in hs]
        ax1.plot(hs, ys, marker="o", linewidth=2, label=label, color=col)
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Rollout Horizon H (steps)")
    ax1.set_ylabel("Causal Target MAE (s0..s3)")
    ax1.set_title(f"R7-02: Prospective World Model Error vs Horizon ({split})")
    ax1.legend(fontsize=8)

    dh = core["R7-03_hierarchical_depth"]["rows"]
    ds = [r["depth"] for r in dh]
    ax2.plot(ds, [r["flat_astar"]["expansions"] for r in dh], "o--", color="#d62728", label="Flat A* (capped 15k)")
    ax2.plot(ds, [r["goap_backward"]["expansions"] for r in dh], "s-", color="#ff7f0e", label="GOAP Backward")
    ax2.plot(ds, [r["htn_hierarchical"]["expansions"] for r in dh], "^-", color="#1f77b4", label="Conventional HTN")
    ax2.plot(ds, [r["clar_hierarchical"]["expansions"] for r in dh], "D-", color="#2ca02c", label="CLAR Hierarchical")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("Meaningful Dependency Depth D (zero filler)")
    ax2.set_ylabel("Search Nodes Expanded (log)")
    ax2.set_title(f"R7-03: Hierarchical Search Scaling ({split})")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(diag_dir / "fig_r7_01_world_models_and_depth.png", dpi=240)
    plt.close(fig)

    # Fig 2: Executive Supervision (R7-05) & Dynamic Plan Repair (R7-06)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    pols = core["R7-05_executive_supervision"]["policies"]
    pnames = list(pols.keys())
    x = np.arange(len(pnames))
    ax1.bar(x - 0.18, [100 * pols[p]["completion_rate"] for p in pnames], width=0.36, color="#2ca02c", label="Verified Completion %")
    ax1.bar(x + 0.18, [100 * pols[p]["irreversible_failure_rate"] for p in pnames], width=0.36, color="#d62728", label="Irreversible Hazard Fail %")
    ax1.set_xticks(x)
    ax1.set_xticklabels([p.replace("_", "\n") for p in pnames], fontsize=7.5)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("R7-05: Reactive vs Proactive Executive Supervision")
    ax1.legend(fontsize=8)

    rep = core["R7-06_plan_repair"]["strategies"]
    rnames = list(rep.keys())
    xr = np.arange(len(rnames))
    ax2.bar(xr - 0.18, [100 * rep[r]["feasible_rate"] for r in rnames], width=0.36, color="#1f77b4", label="Feasible Repair %")
    ax2.bar(xr + 0.18, [100 * rep[r]["mean_preserved_verified_ratio"] for r in rnames], width=0.36, color="#17becf", label="Verified Progress Preserved %")
    ax2.set_xticks(xr)
    ax2.set_xticklabels([r.replace("_", "\n") for r in rnames], fontsize=7.5)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("R7-06: Dynamic Plan Repair (10 Disruption Classes)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(diag_dir / "fig_r7_02_executive_and_repair.png", dpi=240)
    plt.close(fig)

    # Fig 3: Decisive Integrated Benchmark A..I (R7-08) & Cross-Family Transfer (R7-10)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ic = core["R7-08_decisive_integrated"]["conditions"]
    cnames = list(ic.keys())
    xc = np.arange(len(cnames))
    cols = ["#7f7f7f", "#8c564b", "#d62728", "#ff7f0e", "#1f77b4", "#9467bd", "#2ca02c", "#1b7837", "#17becf"]
    ax1.barh(xc, [100 * ic[c]["completion_rate"] for c in cnames], color=cols)
    ax1.set_yticks(xc)
    ax1.set_yticklabels(cnames, fontsize=8)
    ax1.set_xlabel("Verified Long-Horizon Completion (%)")
    ax1.set_title(f"R7-08: Decisive Integrated Benchmark (A-I, {split})")
    ax1.invert_yaxis()

    tc = core["R7-10_cross_family_transfer"]["controls"]
    tnames = list(tc.keys())
    xt = np.arange(len(tnames))
    ax2.barh(xt, [100 * tc[t]["completion_rate"] for t in tnames], color="#2b8cbe")
    ax2.set_yticks(xt)
    ax2.set_yticklabels(tnames, fontsize=8)
    ax2.set_xlabel("Held-Out Novel Family Completion (%)")
    ax2.set_title(f"R7-10: Cross-Family Strategic Transfer ({split})")
    ax2.invert_yaxis()
    fig.tight_layout()
    fig.savefig(diag_dir / "fig_r7_03_integrated_and_transfer.png", dpi=240)
    plt.close(fig)

    # Fig 4: Live Grayskull e150 4K-40K Long-Context vs CLAR-Plan + Heterogeneous Topologies (Section 23 & 25)
    if live and hw:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
        rows = live["long_context_vs_clar_plan"]
        labels = [r["condition"].replace("long_ctx_", "").replace("_", "\n") for r in rows]
        lat_s = [r["total_ms"] / 1000.0 for r in rows]
        bar_c = ["#2ca02c" if r["correct"] else "#d62728" for r in rows]
        xl = np.arange(len(rows))
        ax1.bar(xl, lat_s, color=bar_c)
        for i, r in enumerate(rows):
            tag = "PASS" if r["correct"] else "FAIL"
            ax1.text(i, lat_s[i] + max(lat_s) * 0.02, f"{tag}\n{r['prompt_tokens']}t", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax1.set_xticks(xl)
        ax1.set_xticklabels(labels, fontsize=7.5)
        ax1.set_ylabel("Live Grayskull e150 Turn Latency (s)")
        ax1.set_title("Sec 23: Live e150 4K-40K Long-Context vs CLAR-Plan")

        topos = hw["topologies_e2e_ms"]
        tn = list(topos.keys())
        xtp = np.arange(len(tn))
        e2e = [topos[t]["e2e_turn_ms"] / 1000.0 for t in tn]
        pw = [topos[t]["approx_board_power_w"] for t in tn]
        ax2.bar(xtp, e2e, color=["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"])
        for i, (e, p) in enumerate(zip(e2e, pw)):
            ax2.text(i, e + 0.15, f"{e:.2f}s\n({p:.0f}W)", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax2.set_xticks(xtp)
        ax2.set_xticklabels(["Topo A\n(e150+e75)", "Topo B\n(e75+e150)", "Topo C\n(CPU+Dual)", "Topo D\n(CPU+e150)*"], fontsize=8)
        ax2.set_ylabel("End-to-End Turn Latency (s)")
        ax2.set_title("Sec 25: Live Heterogeneous Grayskull Topologies")
        fig.tight_layout()
        fig.savefig(diag_dir / "fig_r7_04_live_e150_longctx_and_hw.png", dpi=240)
        plt.close(fig)

    print(f"Generated Round 7 empirical diagrams in {diag_dir}")


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "confirm"
    generate_r7_diagrams(sp)
