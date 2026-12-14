# CLAR-Causal Round 7 Experimental Protocol (`EXPERIMENTS-R7`)

## 1. Strict Partitioning (`protocols/seed_guard_r7.py`)
- **`dev`:** Development & tuning (`seeds 71001..71020`, `dev` task/graph generators).
- **`val`:** Intermediate screening & hyperparameter freeze (`seeds 72001..72020`).
- **`confirm`:** Strictly untouched confirmation (`seeds 79001..79030`, held-out graph topologies, novel procedural compositions, untouched live workflows), gated by `CONFIRM_UNLOCKED = False` on disk until Pass-2 adversarial audit issues `PASS` or `PASS_WITH_LIMITATIONS` and `protocols/implementation_manifest_r7.json` is SHA-256 frozen.

## 2. Experimental Matrix (`R7-01` through `R7-10` + Hardware & Long-Context)

| Experiment | Section | Units / Horizons | Principal Comparisons |
|---|---|---|---|
| `R7-01` Persistent Strategic Continuity | §7 | 9 failure/interruption modes (incl. real OS `SIGKILL` + SQLite restart) | CLAR-Plan SQLite transactional store vs stateless vs naive JSON dump vs unguarded retry |
| `R7-02` Prospective World Models | §8–9 | $H \in \{1, 4, 8, 16, 32, 64, 128, 256\}$; 6 dynamics regimes | All 9 world models (`EmpiricalTable`, `FactoredMarkov`, `DBN`, `LinearSSM`, `RecurrentMLP`, `Retrieval`, `LearnedSCM`, `AnalyticalResidual`, `Oracle`) + VoI diagnostic planning |
| `R7-03` Hierarchical Depth Scaling | §10, §19 | Meaningful dependency depths $D \in \{4, 8, 16, 32, 64, 128, 256\}$ (zero filler inflation) | Flat A*, Classical STRIPS, HTN, GOAP, MCTS, Beam/MPC, CLAR-Plan Hierarchical |
| `R7-04` Resource-Constrained Counterfactual Planning | §12, §18 | 6D resource vector (planning overhead explicitly billed) | Resource-blind vs greedy vs critical-path scheduler vs CLAR-Plan resource-aware receding-horizon |
| `R7-05` Event-Driven Executive Supervision | §13 | 8 supervisory policies including **irreversible-hazard** workflows | `Unmodified`, `Continuous`, `Periodic`, `RecipientRequested`, `FailureTriggered` (reactive), `FailurePlusProspective`, `LearnedExecutive`, `OracleExecutive` |
| `R7-06` Dynamic Plan Repair | §15 | 10 unannounced environmental change classes | `Continue`, `FullRestart`, `LLMOnlyReplan`, `DependencyRepair`, `MPCReplan`, `CLARCausalRepair`, `OracleRepair` |
| `R7-07` Plan-Level Credit & Cooperation | §16–17 | Multi-procedure plans + 13 restricted compositional ops | Action/procedure/subgoal/strategy credit + valid-policy $I_{AB}$ + procedure composition vs flat scalar & handwritten/case-based/beam |
| `R7-08` Decisive Integrated Benchmark (Tiers A–G) | §19–20 | 9 conditions `A..I` matched on world-model data, procedures, budgets | `G` vs `D` (prospective vs task graph), `G` vs `E` (CLAR vs HTN), `H` vs `G` (learning vs frozen), `H` vs `A/B/C` |
| `R7-09` Live Grayskull `e150` Agent Workflows & `4K–40K` Long-Context Comparison | §21–23 | Native `e150` `qwen3:4b-q4_K_M` (`4K, 8K, 16K, 32K, 40K`) on real interrupted executable workflows (SWE, Scientific, Systems, Interrupted Research) | Short-context no planner, Long-context (`4K–40K`) full history, Long-context + RAG, Short-context + CLAR-Plan, Long-context + CLAR-Plan, CLAR-Plan concise strategic briefing |
| `R7-10` Cross-Family Strategic Transfer | §24 | Held-out task families & unseen compositions; 7 isolated controls | Frozen fixed history, Frozen growing history, Adaptive world model, Adaptive procedures, Adaptive planning policy, Transplanted fresh-history policy, Conventional continual planner |
| `R7-HW` Heterogeneous Grayskull Topologies | §25 | Live `e150` (`device_id=0`) + `e75` (`device_id=1`) + CPU | Topology A (`CPU exec + e150 LLM + e75 traj`), Topology B (`e75 LLM + e150 traj`), Topology C (`CPU LLM + e150/e75 async`), Topology D (`CPU CLAR-Minimal exec + e150 LLM`) — complete end-to-end latency, interference, power, energy |

## 3. Focused Planning Literature Synthesis (Section 11 — Driving Implementation Decisions)
- **STRIPS/PDDL (Fikes & Nilsson 1971; Ghallab et al. 2016) & HTN (Erol et al. 1994; Georgievski & Aiello 2015):** Sound/complete symbolic & hierarchical decomposition solves deterministic known-dynamics planning cleanly — adopted directly as conventional baselines (`ClassicalSTRIPS`, `HTNPlanner`) so CLAR-Plan claims zero novelty for symbolic decomposition itself.
- **Options & SMDPs (Sutton, Precup & Singh 1999) & MAXQ (Dietterich 2000):** Formalize temporally extended procedures $o = (I_o, \pi_o, \beta_o)$ and hierarchical value decomposition — adopted directly in `procedures/procedure_library.py`.
- **MPC / Receding-Horizon Control (Mayne et al. 2000), Dyna (Sutton 1991), & MCTS (Kocsis & Szepesvári 2006):** Provide theoretical stability and sample-efficient online replanning under model error — implemented as `RecedingHorizonMPC` and `MCTSPlanner`.
- **Belief-Space / POMDP Planning & VoI (Kaelbling et al. 1998; Silver & Veness 2010; Howard 1966):** Establish exact Bayes filtering and diagnostic value-of-information — adopted in `world_models/prospective_models.py` for Tier D partial observability.
- **Continual Planning & Plan Repair (Nebel & Koehler 1995; Fox et al. 2006; Brenner & Nebel 2009):** Show plan stability vs plan quality trade-offs (modifying fewer nodes is NOT automatically better if feasibility breaks) — directly motivates our feasibility-first `repair/plan_repair.py` metrics.
- **Supervisory Control Theory (Ramadge & Wonham 1987) & LLM Neuro-Symbolic Planning (Valmeekam et al. 2023; Kambhampati et al. 2024):** Show pure LLMs struggle with self-verification and long-horizon plan soundness while external symbolic verifiers & modulo-LLM critics reliably catch invalid transitions — directly motivates our event-driven executive + `ImmutableVerifierR7` design.
