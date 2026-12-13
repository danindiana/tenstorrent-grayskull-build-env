# CLAR-Causal Round 2: Master Specification (`SPEC-R2`)

**Version:** `2.0.0-r2-spec`  
**Theme:** *From Supplied Causal Structure (`L0`/`L1`) to Learned Causal Decomposition (`L2`/`L3`/`L4`)*

---

## 1. Scientific Scope & Core Transition from Round 1

Round 1 demonstrated that once causal graph templates, mechanism-to-objective pairings, and phase boundaries are supplied (`L0`/`L1`), CLAR preserves uncertainty, avoids scalar/additive collapse, and runs up to `7.96×` faster than CPU on a single Grayskull `e150`. However, our `CLAR-R2-00` and `CLAR-R2-01` audits established that Round 1:
1. Never operated in `L2` (hidden mechanism correspondence), `L3` (structural discovery), or `L4` (unannounced structural revision).
2. Confounded architecture with supervision in `CC-08` (`a_train` given to `G2..G6` but withheld from `G8_UnconstrainedMLP`).
3. Failed its `H2` delayed-credit confirmation threshold (`0.71` vs. `< 0.15`) while losing to an explicit $O(T\cdot D)$ event log (`0.178`).
4. Showed synchronous dual-card `e150+e75` execution is `1.13–1.41×` slower than logical modularity on a single `e150`.
5. Evaluated Hermes only on a synthetic 4-arm bandit (`Tier A`).

Round 2 systematically removes supplied structural scaffolds across **10 falsifiable hypotheses (`H-R2-01` through `H-R2-10`)** spanning `CLAR-R2-02` through `CLAR-R2-11`:

| Experiment | Target Level | Central Scientific Test |
|---|---|---|
| `R2-02` | `L2` / `L3` | Hidden causal mechanism discovery across 7 observation models × 6 information regimes (evaluated up to equivalence classes) |
| `R2-03` | `L2` | Matched-supervision causal geometry across 10 architectures (identical observations, interventions, counterfactuals, labels, budgets; non-trivial off-target & novel-composition tests) |
| `R2-04` | `L4` | Unannounced mechanism replacement at unknown $t^*$ on unknown mechanism $j$ (plus simultaneous, observation-map, and unidentifiable shifts) |
| `R2-05` | `L2` | Three-part long-horizon architecture $\mathcal{S}_t=(\mathcal{E}_t, M_t, C_t)$ accounting for **both** external ledger & neural state across 13 comparators + inference-only diagnostic autopsy of R1 `H2` & R2-08 `d=48` dilution |
| `R2-06` | `L2` / `L3` | Higher-order & non-additive causal credit (2-way AND/OR/XOR/Redundant/Inhibitory/Necessary/Sufficient/Threshold/Continuous + 3-way Möbius synergy) |
| `R2-07` | `L2` | Deep multi-module local learning (`Obs -> Repr -> Mem -> Query -> Decision -> Outcome`), 11 learning rules, finite-diff gradient verification, diagnosing low gradient cosine |
| `R2-08` | `L3` | Structured causal uncertainty, 10 uncertainty/curiosity methods, observationally equivalent SCMs, and **misspecified hypothesis classes** |
| `R2-09` | `L2` | Independent scaling across 7 distinct clocks, effective dimensionality $D_{\mathrm{eff}}$, population vs. retention vs. plasticity, plus 9 numerical temporal fidelity schemes |
| `R2-10` | Hardware | Asynchronous hardware specialization: `e150` online substrate + `e75` asynchronous counterfactual/replay worker + CPU Callosum across 8 execution modes (with staleness & energy/update) |
| `R2-11` | Agent | Realistic multi-tier Hermes advisory evaluation (Tiers A–D: synthetic, recorded real workspace/tool trajectories with verified outcomes, sandboxed software-engineering bug-fix verification, and reproducible research workflow selection) |

---

## 2. Non-Negotiable Round 2 Anti-Failure Guards

1. **Programmatic Confirmation Lock:** Reserved confirmation seeds `[29001..29005]` are blocked by `protocols/seed_guard.py` until after Stage E independent audit + critical remediations + machine-timestamped `protocol_r2_confirm.json` freeze.
2. **Full Resource Accounting:** Every hybrid event-ledger model reports `neural_state_bytes` AND `external_ledger_bytes` AND `total_persistent_bytes` separately; never hides ledger memory.
3. **Zero Trivially Zero Metrics:** Off-target leakage $\delta_{\mathrm{leak}}$ is always measured through a **non-masked downstream readout** on reconstructed representations; masking prohibited dimensions by construction is forbidden and caught by `MUT-R2-07`.
4. **Distinguish Equal Budget from Equal Convergence:** Neural baselines and CLAR variants report both fixed-budget and convergence diagnostics.
5. **12 New Semantic Mutation Tests (`MUT-R2-01`..`MUT-R2-12`)** targeting every new Round 2 failure mode (hidden mechanism ID leak, change-point label leak, privileged intervention target leak, interaction flattening, uncertainty stripping, corrupted intervention map, trivial zero-leak masking, future leakage, omitted ledger accounting, tick/time mixing, hidden centralized BPTT, collapsed learning signals).
