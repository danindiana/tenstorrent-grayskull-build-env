"""Generate 4 crisp dark-theme Graphviz architectural & causal diagrams in clar-causal/diagrams/."""

from __future__ import annotations
import subprocess
from pathlib import Path

DIAG = Path(__file__).resolve().parents[1] / "diagrams"
DIAG.mkdir(parents=True, exist_ok=True)

COMMON_HEADER = r"""
  graph [bgcolor="#0d1117", fontname="DejaVu Sans", fontcolor="#e6edf3", pad="0.35", nodesep="0.45", ranksep="0.55", dpi="200"];
  node  [shape=box, style="rounded,filled", fontname="DejaVu Sans", fontsize=10, color="#30363d", fillcolor="#161b22", fontcolor="#e6edf3", margin="0.16,0.10", penwidth=1.4];
  edge  [fontname="DejaVu Sans", fontsize=9, color="#8b949e", fontcolor="#c9d1d9", penwidth=1.4, arrowsize=0.8];
"""

DIAGRAMS = {
    "04_architecture_callosum": r"""digraph CLAR_Arch {
__HEADER__
  rankdir=LR;
  label="CLAR-Causal: Operator Decomposition, Callosum Boundary & Hardware Mapping";
  labelloc="t"; fontsize=13;

  subgraph cluster_env {
    label="Environment / Hermes Harness (Host CPU)";
    style="rounded,dashed"; color="#388bfd"; fontcolor="#58a6ff";
    OBS [label="Observations x_t\nAction a_t · Physical dt_env\n(5 Distinct Clocks CR-01)", fillcolor="#0d2238", color="#388bfd"];
    VER [label="Deterministic Verifier\nVerified Vector Outcome R_t in R^K\n(Retrospective Only!)", fillcolor="#2b1b0e", color="#d29922"];
  }

  subgraph cluster_s1 {
    label="Substrate S1 — Persistent Reservoir & Memory (e150 Optimal)";
    style="rounded,filled"; fillcolor="#111923"; color="#2ea043"; fontcolor="#3fb950";
    F [label="F: Diagonal Multiscale Reservoir\nh_(t+1) = alpha(dt) h_t + gamma tanh(...)\n(CR-02 · Lazy BF16 Guard)", color="#3fb950"];
    E [label="E: Multiscale Eligibility Bank\ne_(t+1,l) = alpha_l(dt) e_(t,l) + phi_l\n(CR-03 · Mechanism-Isolated)", color="#3fb950"];
    P [label="P: Occupancy-Masked Soft Memory\nM_(t+1) = (1-g_t) M_t + g_t M_hat_t\n(CR-04 · 0.0 Idle Drift)", color="#3fb950"];
  }

  subgraph cluster_callosum {
    label="THE CALLOSUM (Typed Contract v1.0.0 · CR-10)";
    style="rounded,filled"; fillcolor="#1c1910"; color="#d29922"; fontcolor="#e3b341";
    CAL_ON [label="Online Channel\nELIGIBILITY_STATE\nASSOCIATIVE_RESULT\n[BLOCKS R_>t, hidden U, oracle DAG]", color="#d29922"];
    CAL_RET [label="Retrospective Channel\nVERIFIED_OUTCOME\nSTRUCTURED_CREDIT\nLEARNING_SIGNAL (Zero BPTT)", color="#f0883e"];
  }

  subgraph cluster_s2 {
    label="Substrate S2 — Causal Credit & Valuation (Logical Split on e150 > Dual e75)";
    style="rounded,filled"; fillcolor="#181326"; color="#a371f7"; fontcolor="#bc8cff";
    V [label="V: Vector Outcome Predictor\nR_hat_t(do(a)) in R^K\n(CR-06 · Zero Scalar Collapse)", color="#a371f7"];
    POST [label="Structural Posterior P(G, theta | D)\nMutilated do-Likelihood\nAbstains on Non-Identifiable (CR-07)", color="#a371f7"];
    C [label="C: Non-Additive Credit Tensor\n(C^(1), C^(2)=I_AB, C^med, Sigma^epi, Sigma^alea)\n(CR-08)", color="#a371f7"];
    PI [label="pi: Executive Decision Boundary\nConstrained Pareto / Chebyshev / C-EIG\n(CR-09 · Scalarization ONLY Here)", fillcolor="#1b2618", color="#3fb950"];
  }

  OBS -> F [label="EVENT_OBS"];
  OBS -> E;
  F -> P [label="g_t"];
  E -> CAL_ON [color="#3fb950"];
  P -> CAL_ON [color="#3fb950"];
  CAL_ON -> V [color="#e3b341", label="Leakage R^2=0.0003"];
  CAL_ON -> PI [color="#e3b341"];
  V -> PI [label="R_hat, Sigma_epi"];
  VER -> CAL_RET [color="#f0883e"];
  CAL_RET -> POST [color="#f0883e"];
  POST -> C [color="#a371f7"];
  V -> C [style=dashed];
  C -> CAL_RET [color="#f0883e", label="L_(t,m,k)"];
  CAL_RET -> E [color="#f0883e", style=dashed, label="Local 3-Factor\n(No BPTT)"];
  PI -> OBS [color="#58a6ff", label="do(a_(t+1))"];
}""",

    "05_causal_abstraction_diagram": r"""digraph Causal_Abstraction {
__HEADER__
  rankdir=TB;
  label="CC-08: Commuting Causal Abstraction Diagram & Matched-Parameter Results (5 Confirm Seeds)";
  labelloc="t"; fontsize=12;

  subgraph cluster_comm {
    label="Approximate Commuting Diagram:  T o F^(I_i)  ~=  G^(do(Z_i=z)) o T";
    style="rounded,dashed"; color="#58a6ff"; fontcolor="#58a6ff";
    H_BASE [label="Concrete Entangled Reservoir\nh_base = tanh(Q [Z1, Z2, nuis])", fillcolor="#0d2238", color="#58a6ff"];
    H_INT  [label="Concrete Subspace Interchange\nh_int = h_base + T_i^+(T_i(h_src) - T_i(h_base))", fillcolor="#181326", color="#a371f7"];
    Z_BASE [label="Abstract SCM State\n(Z1_base, Z2_base)", fillcolor="#112419", color="#3fb950"];
    Z_INT  [label="Abstract Atomic Intervention\ndo(Z_i = Z_i_src) -> R*(do(Z_i))", fillcolor="#112419", color="#3fb950"];
    {rank=same; H_BASE; H_INT;}
    {rank=same; Z_BASE; Z_INT;}
    H_BASE -> H_INT [label="Concrete Swap I_i(h_src)", color="#a371f7"];
    H_BASE -> Z_BASE [label="Abstraction Map T(h)", color="#e3b341"];
    H_INT  -> Z_INT  [label="Shared Readout V(h_int)\nvs R*(do(Z_i))", color="#e3b341"];
    Z_BASE -> Z_INT  [label="Abstract Intervention do(Z_i)", color="#3fb950"];
  }

  subgraph cluster_res {
    label="5-Seed Confirmation Outcomes (Parameter-Matched ~256-370 Params)";
    style="rounded"; color="#30363d"; fontcolor="#c9d1d9";
    RES_BAD [label="Anti-Failure Proof (306 Params)\nG8 Unconstrained MLP: Obs MSE = 0.0074\nBUT delta_abs = 1.789 · delta_leak = 1.113 (FAIL!)", fillcolor="#2c1215", color="#f85149"];
    RES_FIX [label="G1 Fixed Identity (306 Params)\nObs MSE = 0.0074\ndelta_abs = 1.629 · delta_leak = 0.375 (FAIL!)", fillcolor="#2c1d12", color="#f0883e"];
    RES_GOOD [label="Deployable Causal Geometries (256-370 Params)\nG4 SparseProj: delta_abs = 0.131 (-92%)\nG6 Factorized: delta_abs = 0.143 · delta_leak = 0.0068 (-99%)\nG2 StaticOrth: delta_abs = 0.134 · delta_leak = 0.0346\n(Approaches Privileged G7 IIT: delta_abs = 0.123)", fillcolor="#112419", color="#3fb950"];
    {rank=same; RES_BAD; RES_FIX; RES_GOOD;}
  }

  Z_BASE -> RES_BAD [style=invis];
  Z_INT -> RES_GOOD [style=invis];
}""",

    "06_identifiability_obs_equiv": r"""digraph Obs_Equiv {
__HEADER__
  rankdir=TB;
  label="CC-03 & Identifiability: Exact Observationally Equivalent Pair (KL = 0) & Consequential EIG";
  labelloc="t"; fontsize=12;

  subgraph cluster_m1 {
    label="Model M1: Unconfounded Positive";
    style="rounded"; color="#3fb950"; fontcolor="#3fb950";
    U1 [label="U ~ Bern(0.5)"];
    A1 [label="A ~ Bern(0.5)"];
    R1 [label="R | A\nC^(M1)(1,0) = +0.70", fillcolor="#112419", color="#3fb950"];
    A1 -> R1 [color="#3fb950", label="+0.70"];
  }

  subgraph cluster_m2 {
    label="Model M2: Confounded Negative";
    style="rounded"; color="#f85149"; fontcolor="#f85149";
    U2 [label="Unobserved U ~ Bern(0.5)", fillcolor="#2c1215", color="#f85149"];
    A2 [label="A = U (Confounded)"];
    R2 [label="R | A, U\nC^(M2)(1,0) = -0.15", fillcolor="#2c1215", color="#f85149"];
    U2 -> A2 [color="#f85149", style=dashed];
    U2 -> R2 [color="#f85149", style=dashed];
    A2 -> R2 [color="#f85149", label="-0.15"];
  }

  OBS_EQ [label="IDENTICAL Observational Joint P(A, R) to 1e-15\nP(1,1)=0.425 · P(1,0)=0.075 · P(0,1)=0.075 · P(0,0)=0.425\nSharp Manski Bounds: [-0.15, +0.85] (Spans Zero!)\nCLAR Obs-Only: P(M1)=0.50 · epi_std=0.425 · ABSTAIN = 100%", fillcolor="#1c1910", color="#d29922"];
  CEIG [label="Consequential Active Curiosity (C-EIG)\n100% Interventions Allocated to do(A) vs 0% Noisy-TV\n40 Interventions -> P(M2 | D_int) = 0.99999999 · Abstain = 0%", fillcolor="#112419", color="#3fb950"];

  R1 -> OBS_EQ [color="#d29922"];
  R2 -> OBS_EQ [color="#d29922"];
  OBS_EQ -> CEIG [color="#3fb950", label="Randomized do(A) Cuts U -> A"];
}""",

    "07_research_pipeline_audit": r"""digraph Pipeline_Audit {
__HEADER__
  rankdir=LR;
  label="CLAR-Causal Falsification Pipeline: Stages A-H, Adversarial Audit & 5-Seed Confirmation";
  labelloc="t"; fontsize=12;

  SA [label="Stage A\nPrior Audit (Hilbertbrane,\nTilebrane, Minicolumn R2)\n33 Verified Papers\nSpecs & Registry CR-01..11", color="#58a6ff"];
  SB [label="Stage B-C\nExact SCM Reference\n18 Matched Baselines\n8/8 Analytical Tests", color="#58a6ff"];
  SD [label="Stage D\nCLAR Mechanisms\ndev [1001..1003]\nExplore & Ablate", color="#a371f7"];
  SE [label="Stage E: Hostile Audit\n6 CRITICAL, 9 HIGH Caught\n& Remediated Pre-Freeze\n15/15 Mutations Caught\n(29/29 Pytest Pass)", fillcolor="#2b1b0e", color="#f0883e"];
  SF [label="Stage F: Frozen Confirm\nProtocol v2.0 SHA-256\nSeeds [9001..9005]\n10/12 Confirmed\nH2 Partially Falsified!", fillcolor="#112419", color="#3fb950"];
  SG [label="Stage G: Live Silicon\nGrayskull e150 + e75\ne150 7.96x @ D=4096\nDual Sync 1.13-1.41x Slower\nBF16 Lazy Guard Proven", fillcolor="#0d2238", color="#388bfd"];
  SH [label="Stage H: Hermes CC-12\nFrozen Base Policy\nSafety Violations:\n4.8% CLAR vs 53.8% Bandit", fillcolor="#112419", color="#3fb950"];

  SA -> SB -> SD -> SE -> SF -> SG -> SH;
}""",
}


def main() -> None:
    for name, tmpl in DIAGRAMS.items():
        src = tmpl.replace("__HEADER__", COMMON_HEADER)
        dot_path = DIAG / f"{name}.dot"
        png_path = DIAG / f"{name}.png"
        dot_path.write_text(src.strip() + "\n")
        subprocess.run(["dot", "-Tpng", str(dot_path), "-o", str(png_path)], check=True)
        print(f"Rendered {png_path} ({png_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
