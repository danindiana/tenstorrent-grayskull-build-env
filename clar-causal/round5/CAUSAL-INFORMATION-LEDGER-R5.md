# CLAR-Causal Round 5 — Causal Information Provenance Ledger

Every Round 5 experiment is classified under the 5-level causal information hierarchy (**L0** Supplied SCM, **L1** Partially supplied structure, **L2** Unknown structural correspondence, **L3** Structural discovery, **L4** Structural revision) with an explicit ledger separating learner-visible inputs from evaluator-only ground truth.

| Exp | Title | Regime | Learner-Visible Inputs | Strictly Excluded (Evaluator-Only) | Leakage Guard / Mutation |
|---|---|---|---|---|---|
| **R5-00** | Evidence Consolidation & R4 Reproduction | Audit / L2–L4 | Frozen R4 JSONs, fresh seed `51001` obs/outcomes | Confirmation seeds `[59001..59060]` | `REPRODUCTION-R5.md` |
| **R5-01** | Higher-Order Cooperative Interactions | **L2–L3** | Module observations, local residuals, upstream calibration stats, message cost | True mechanism graph, oracle optimal topology, latent unmixing matrix $A$ | `MUT-R5-23` (shuffled/lesioned/negative-transfer checks) |
| **R5-02** | Reliable Retrospective Inference | **L2–L3** | Equal-norm / rotated / reflected / ill-conditioned episode $X_{0:T-1}$, late cue $x_{T-1}$, terminal scalar $Y_T$ | Ground-truth consequential index $t_a^*$, true rotation/mixing $Q, A$, true rank $r^*$ | `MUT-R5-11`, `MUT-R5-12` |
| **R5-03** | `CLAR-Minimal` 7-Architecture Benchmark | **L2–L4** | Raw streaming observations, outcomes, drift residuals, budget counters | Ground-truth regime/shift timestamps, true data-generating family | `MUT-R5-04`, `MUT-R5-06`, `MUT-R5-24` |
| **R5-04** | Factorial Isolation ($\theta$ vs $\psi$ vs $\mathcal E$ vs $O$) | **L3–L4** | Source tasks $\mathcal T_{\mathrm{src}}$ during meta-train; ONLY eval task $\mathcal T_{\mathrm{eval}}$ + permitted component(s) per condition A–H | Future tasks, target task weights $\theta^*$, hidden task-family ID, source $\theta_{\mathrm{tr}} / O_{\mathrm{tr}} / \mathcal E_{\mathrm{src}}$ in Condition C | `MUT-R5-01`, `02`, `03`, `04`, `05`, `09`, `10` |
| **R5-05** | Compute-Matched Meta-Learning | **L3–L4** | Strictly equal total FLOP budget $B$ across all comparators (including $C_{\mathrm{meta}}$ & failed attempts) | Unbilled tuning/search runs, hidden task-family labels | `MUT-R5-06`, `07`, `08` |
| **R5-06** | Meta-Policy Transplantation | **L3–L4** | Transplanted $\psi_i$ ONLY (after `RESET_TASK_STATE`, `CLEAR_LEDGER`, `RESET_OPTIMIZER`) + compatibility contract | Source task weights $\theta_i$, source ledger $\mathcal E_i$, destination generator internals | `MUT-R5-01`, `02`, `14` |
| **R5-07** | Typed Operator Composition & Procedure Library | **L3** | Typed operator catalog, observable data stats, external binary pass/fail verifier $V^*$ | Ground-truth solver label, true pipeline sequence, evaluator source code | `MUT-R5-13`, `14`, `15`, `25` |
| **R5-08** | Resident Grayskull Hardware Pipelines | Hardware Systems | Input tensors $X$, layer weights $W^{(1..L)}$, `tt-smi` loaded power, host/device wall timers | Simulated/cached latencies, idle-only power masks | `MUT-R5-20`, `21`, `22` |
| **R5-09** | Live-LLM Hermes-Compatible Advisor | **L2–L4** (Operational) | Task prompt, failing code/problem text, sandbox stderr/test result, advisor historical ledger $\mathcal E_t$ | Ground-truth patch, held-out confirmation task suite, direct tool-execution handle | `MUT-R5-16`, `17`, `18` |
| **R5-10** | Persistent Multi-Task Agent Learning Efficiency | **L4** (Meta-Operational) | Chronological task stream (matched history controls: Frozen / Growing / Task-adapt / Meta-adapt / Transplanted-meta) | Unseen future tasks, oracle hints, hidden family shift schedule | `MUT-R5-05`, `09`, `10`, `18` |

## Information-Boundary Enforcement Rules
1. **Zero privilege parity:** Every baseline and CLAR variant in a given experiment receives the exact same observation dict `obs` and verifier feedback `outcome`.
2. **Prefix causality:** No decision at step $t$ or task $m$ may read observations, quantiles, normalization statistics, or outcomes from step $t' > t$ or task $m' > m$.
3. **Explicit ledger separation:** Whenever exact historical storage $\mathcal E_t$ is used, its native byte count (`nbytes`) is reported separately from persistent parameter memory AND included in total memory bytes (`complete_resource_bytes`).
