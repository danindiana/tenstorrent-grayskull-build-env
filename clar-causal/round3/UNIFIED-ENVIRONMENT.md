# CLAR-Causal Round 3 — Unified Procedural Nonstationary Causal Environment (`UNIFIED-ENVIRONMENT`)

## 1. Procedural Multi-Topology Design (`environments/unified_env.py`)

Round 3 Section 5 requires that confirmation generalize across **independently generated graphs, mechanism functions, observation mappings, interaction structures, and change schedules**—not merely fresh random seeds on one fixed DAG.

Each procedural environment instance is keyed by `(graph_id, tier, seed)`:
- **Development graphs:** `G_dev_0 .. G_dev_4` (`seeds [31001..31005]`)
- **Validation graphs:** `G_val_0 .. G_val_4` (`seeds [32001..32005]`)
- **Confirmation graphs (HARD-LOCKED & UNSEEN during dev/val):** `G_confirm_0 .. G_confirm_4` (`seeds [39001..39005]`) — each samples a fresh random DAG parent structure, random mechanism signs/magnitudes, random orthogonal/nonlinear mixing matrix $\phi_t$, random unknown sparse interaction subset $S^* \subset \{0, \ldots, K-1\}$, random spurious confounder coupling, and randomized shift schedule $t^* \in [140, 210]$.

## 2. Six Difficulty Tiers (Tiers 0–5)

| Tier | Capabilities Simultaneously Active | Exact Analytical Oracle Available? |
|---|---|---|
| **Tier 0** | Analytically tractable, fully enumerable 4-variable SCM with exact ground-truth interventional table | Yes (exact enumeration `< 1e-12`) |
| **Tier 1** | Orthogonal/ill-conditioned mixed observations + delayed credit ($d=48/64$) with irregular $\Delta t_{\mathrm{env}}$ | Yes (exact closed-form $do(A_0)$) |
| **Tier 2** | Unknown sparse higher-order interactions (2-way/3-way XOR + AND) + spurious non-causal predictors | Yes (exact Möbius table) |
| **Tier 3** | Unannounced mechanism replacement + observation-map rotation + partial/non-identifiable shift | Yes (exact pre/post interventional weights) |
| **Tier 4** | Extended nonstationary 10-regime trajectory combining ALL challenges simultaneously with regime recurrence & idle gaps | Yes (exact per-regime interventional truth) |
| **Tier 5** | Brand-new procedural graph topologies (`G_confirm_0..4`) reserved strictly for untouched confirmation | Yes (generated on-the-fly from `confirm` seed) |
