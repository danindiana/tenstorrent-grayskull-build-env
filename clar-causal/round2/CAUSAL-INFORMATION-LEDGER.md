# CLAR-R2-01: Causal Information Provenance Audit (Round 1 Ledger)

**Objective:** Determine with forensic precision which causal information was **explicitly supplied** to each Round 1 learner versus **genuinely discovered**, and classify every Round 1 experiment strictly into `L0`–`L4`.

### Causal Autonomy Taxonomy
- **L0 — Supplied structural model:** Graph, mechanism identities, and intervention semantics are supplied; only parameters are learned.
- **L1 — Partially supplied structure:** Some mechanism identities, objective-to-mechanism pairings, or candidate graph structures are supplied.
- **L2 — Unknown structural correspondence:** Mechanism identities are hidden behind mixing/permutations, but observations + interventions permit recovery up to equivalence.
- **L3 — Structural discovery:** Learner must discover competing causal decompositions and infer their intervention semantics without pre-supplied graph templates.
- **L4 — Structural revision:** Learner must detect unannounced changes to previously inferred mechanisms and localize revision without reset flags or mechanism labels.

---

## 1. Experiment-by-Experiment Causal Information Ledger (Round 1)

| R1 Exp | Obs Vars | Action IDs | Mech IDs | Int Targets | Int Values | Env Graph $\mathcal{G}$ | Causal Parents | Obj IDs | GT Effect Labels | Mech Replace Notice | Counterfactual Samples | Privileged Supervision | Evaluator-Only Info | **True Level** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **CC-01** | Rotated `X[4]` | Supplied `A1,A2` | Supplied (`A1,A2` cols) | Supplied (`iflag=1` all) | Supplied | Linear additive assumed | Screened via BIC PIP | Supplied `R1,R2` | Hidden | N/A | None | None | `Q`, `hidden_u`, `true_credit` | **L1** |
| **CC-02** | Rotated `X_t[8]` + `dt` | Supplied `A_t` | Implicit (time index) | Supplied (`iflag=1`) | Supplied | Delayed single-cause form | Learned via BPTT gate | Supplied `R` | Hidden | N/A | None | None *(uses bilinear `[o, o*a]` feat!)* | `Q`, `cues`, `true_step_credit` | **L1** |
| **CC-03 (Conf)** | Constant `[1]` | Supplied `A` | Supplied (1 mech) | Supplied (`iflag`) | Supplied | Binary conf/unconf template | Supplied (`A -> R`) | Supplied `R` | Hidden | N/A | None | None | `hidden_u`, `theta_causal` | **L0** |
| **CC-03 (Obs-Equiv & EIG)** | None | Supplied `A` | Supplied (`M1,M2`!) | Supplied (`int_a`) | Supplied | **Exact `(M1,M2)` CPTs supplied!** | **Exact `(M1,M2)` supplied!** | Supplied `R` | Hidden | N/A | None | **Exact `(M1,M2)` CPTs given to posterior & EIG!** | True model index `M1/M2` | **L0** *(Template-supplied!)* |
| **CC-04** | Constant `[1]` | Supplied `A,B` | Supplied (`A,B`) | Supplied (`iflag=1`) | Supplied | Saturated 2×2 / 2D RBF | Supplied (`A,B -> R`) | Supplied `R` | Hidden | N/A | None | None *(post-audit)* | Exact `decomp`, `hidden_u` | **L0** |
| **CC-05** | `Z` mediator | Supplied `A` | Supplied (`A,Z`) | Supplied (`do_z_flag`) | Supplied | Fixed 3-node `A->Z->R, A->R` | Supplied | Supplied `R` | Hidden | N/A | None | Protocol assumption `assume_unconfounded_mediator` | `hidden_u_zr`, `TE/CDE/NIE` | **L0** |
| **CC-06** | Spurious `S` | Supplied `A` | Supplied (`A,S`) | Supplied (`probe` = `do(S)`) | Supplied | 2-hyp `{A->R, A->R<-S}` | Screened via `do(S)` | Supplied `R` | Hidden | N/A | None | Separate `train` vs `probe` split labeled! | `Y*`, OOD reversal sign | **L1** |
| **CC-07** | Rotated `X[6]` | Supplied `A[3]` | **Supplied `M=3` modules mapped 1-to-1 to `R[3]`!** | Supplied | Supplied | `R_m` isolated per module | Learned per module | Supplied `R[3]` | Hidden | **Phase 1 / Phase 2 boundary supplied!** *(threshold detected which `m`)* | None | Separate `p1` vs `p2` data splits! | `Q`, `beta_p1/p2` | **L1** *(NOT L4!)* |
| **CC-08** | Entangled `h[16]` | **Supplied `a_train` (`Z1,Z2` signs!)** | **Supplied (`a_train` cols 0,1!)** | None for G2–G6; pairs for G7 | Supplied via `a_train` | 2-mech subspace assumption | Supplied via `a_train`! | Supplied `R[2]` | Hidden | N/A | G7 IIT only | **G2–G6 got `a_train` supervision while `G8_MLP` did NOT!** | `Q`, `r_cf_do_z1/z2` | **L1** *(UNMATCHED supervision vs G8!)* |
| **CC-09** | Rotated `X[4]` | Supplied `A[2]` | **Supplied 1-to-1 `M0->R0, M1->R1` in S2!** | Supplied (`iflag`) | Supplied | 2-slot isolated S1→S2 | **Hardcoded `k -> slot k` in S2!** | Supplied `R[2]` | Hidden | N/A | None | **S2 knew slot `k` maps to `R_k`!** | `hidden_u`, `true_credit` | **L0/L1** |
| **CC-10** | Rotated `X[4]` | Supplied `A[2]` | **Supplied 2-pool `B_local` split!** | Supplied (`iflag=1`) | Supplied | 1-hidden-layer MLP + 5-step decay | Supplied | Supplied `R[2]` | Hidden | N/A | None | `B_local` pre-partitioned hidden units `[0..7]` vs `[8..15]` | `true_credit` | **L1** |
| **CC-12 (Hermes)** | None (4 plans) | Supplied 4 plans | Supplied (plan IDs) | Supplied (online vs log) | Supplied | Independent 4-arm bandit | Supplied | Supplied 4 channels | Hidden | Detected online via residual surprise `> 0.35` | None | Synthetic 4-arm benchmark | True shift ep 120, `u_hard` | **L1** *(synthetic)* |

---

## 2. Sober Re-Interpretation of Round 1 Results (Mandatory Corrections)

This provenance audit exposes **four critical over-interpretations** that Round 2 MUST directly confront and test:

1. **Round 1 NEVER achieved `L2`, `L3`, or `L4`:** Every single Round 1 experiment operated in **`L0` (supplied structural template)** or **`L1` (partially supplied mechanism/objective/phase identities)**. Round 1 proved that CLAR can *estimate parameters, preserve uncertainty, and avoid destructive collapse once a structural scaffold is supplied*—it did **NOT** yet prove CLAR can **discover** hidden causal mechanisms (`L2`/`L3`) or detect **unannounced** changes in continuous streams (`L4`).
2. **CRITICAL SUPERVISION CONFOUND IN ROUND 1 CC-08 (`clar/geometry.py`):**
   - Look closely at Round 1's celebrated CC-08 result (`G2..G6` cut `delta_abs` by 92% vs `G8_UnconstrainedMLP`): in Round 1 `clar/geometry.py`, `G2..G6` received auxiliary supervision from **`a_train` (the exact latent signs of `Z1, Z2`!)**, whereas **`G8_UnconstrainedMLP` and `G1_Fixed` trained ONLY on `F.mse_loss(pred, r_tr)` without `a_train`!!**
   - Therefore, Round 1's CC-08 result **confounded architecture with supervision!** `CLAR-R2-03` MUST fix this completely by giving ALL 10 comparators—including the unconstrained MLP and GRU—**100% identical supervision, counterfactuals, and tuning budgets**!
3. **CC-07 Had a Supplied Phase Boundary & 1-to-1 Objective Mapping:** Round 1 CC-07 gave CLAR separate `p1` and `p2` batches AND a 1-to-1 module-to-objective split (`M=3` modules for `R_1, R_2, R_3`), so zero interference came from explicitly freezing un-triggered modules once `p2` arrived. `CLAR-R2-04` must remove the phase boundary, hide which mechanism changed, hide $t^*$, and test single-objective or mixed-objective streams where **learned localization** (not designer-given freezing) is tested!
4. **CC-03 Obs-Equiv & C-EIG Had Supplied Exact `(M1, M2)` CPTs:** Round 1 knew the exact two parameter tables of `M1` and `M2`. `CLAR-R2-08` must test learned Bayesian structural posteriors, misspecified hypothesis classes (where the true SCM is NOT inside the hypothesis library!), and learned uncertainty calibration!
5. **CC-09 Hardcoded `slot k -> R_k` in `S2`:** Round 1's `0.000` off-target Callosum interchange leak in `CC-09` resulted partly from `DownstreamSubstrateS2` fitting `R_k` exclusively from slot `k`. `CLAR-R2-02` and `CLAR-R2-07` must test whether mechanism-to-module correspondence can be **discovered** rather than hardcoded!
