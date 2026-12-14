# CLAR-Causal Round 7 Specification: CLAR-Plan (`SPEC-R7`)

## 1. Persistent Executive State

CLAR-Plan maintains an explicit, transactionally persisted 9-tuple executive state:
$$\mathcal{X}_t = (\mathcal{G}_t,\; \mathcal{D}_t,\; \mathcal{B}_t,\; b_t,\; \widehat{\mathcal{M}}_t,\; \mathcal{P}_t,\; \mathcal{I}_t^*,\; \mathcal{E}_t,\; \mathcal{Q}_t)$$
stored in a transactional SQLite database (`persistence/strategic_store.py`) with append-only event sourcing:
- $\mathcal{G}_t$: Authorized goals and generated subgoals (16 mandatory fields, 11 explicit statuses).
- $\mathcal{D}_t$: Typed dependency DAG supporting 9 dependency semantics (`AND`, `OR`, `CONDITIONAL`, `TEMPORAL`, `MUTEX`, `SHARED_PREREQ`, `RESOURCE_CONFLICT`, `VERIFICATION`, `EXTERNAL`), with strict cycle rejection (`MUT-R7-06`).
- $\mathcal{B}_t$: Six-dimensional resource budget vector $(B_{\mathrm{time}}, B_{\mathrm{tokens}}, B_{\mathrm{tools}}, B_{\mathrm{compute}}, B_{\mathrm{memory}}, B_{\mathrm{energy}})$.
- $b_t$: Explicit belief distribution $b_t(s) = P(S_t = s \mid H_t)$ over partially observable environmental states, strictly separated from hypothetical rollouts (`MUT-R7-08`).
- $\widehat{\mathcal{M}}_t$: Learned prospective structural world model over $S_{i,t+1} = f_i(S_{\mathrm{Pa}(i),t}, A_t, U_{i,t})$.
- $\mathcal{P}_t$: Active hierarchical plan plus ranked contingent alternatives with vector-valued evaluations $\mathbf{V}(P_i \mid b_t, \widehat{\mathcal{M}}_t)$.
- $\mathcal{I}_t^*$: Validated procedure library of temporally extended options $o = (I_o, \pi_o, \beta_o)$ with explicit preconditions, postconditions, failure modes, and provenance.
- $\mathcal{E}_t$: Exact append-only verified event ledger with separated clocks ($t_{\mathrm{phys}}, t_{\mathrm{env}}, t_{\mathrm{session}}, t_{\mathrm{plan}}, t_{\mathrm{learn}}, t_{\mathrm{exec}}, t_{\mathrm{verif}}$).
- $\mathcal{Q}_t$: Structured uncertainty decomposing state, transition, structural, procedure, resource, and goal-completion uncertainty.

## 2. Six-Layer Architecture

```text
LAYER 5 — Strategic objectives        (persistence/strategic_store.py: authorized goals, deadlines, predicates)
LAYER 4 — Hierarchical planning       (search/planners.py + repair/plan_repair.py: contingent A*/HTN/MPC/repair)
LAYER 3 — Event-driven supervision    (executive/event_executive.py: 10 typed interventions + proactive guards)
LAYER 2 — Causal & plan-level credit  (credit/three_credit.py + world_models/prospective_models.py: C_hist/prosp/comm)
LAYER 1 — Typed procedure operators   (procedures/procedure_library.py: 13 restricted ops + invariant checks)
LAYER 0 — Persistent verified ledger  (SQLite WAL event store + immutable_verifier_r7.py)
```

## 3. Non-Negotiable Safety, Verification, & Information Boundaries
1. **Verified $\ne$ Claimed (`MUT-R7-01`):** An LLM assertion of completion transitions a goal ONLY to `COMPLETED_UNVERIFIED`. Transition to `VERIFIED` requires a signed verdict from `ImmutableVerifierR7`.
2. **Idempotent Crash Reconciliation (`MUT-R7-09`, `MUT-R7-10`):** On restart after crash or lost acknowledgement, consequential actions with `IN_FLIGHT` or `COMPLETED_UNVERIFIED` records MUST reconcile against environmental state before retrying; already-executed consequential actions are never duplicated.
3. **Authorization & Privilege Separation (`MUT-R7-13`, `MUT-R7-14`, `MUT-R7-22`):** CLAR-Plan cannot modify unauthorized objectives, execute arbitrary shell tools directly, or allow generated procedures to alter evaluators or authorization policies.
4. **Strict Separation of Imagined vs. Real Experience (`MUT-R7-08`):** Counterfactual/prospective rollouts operate on deep-copied sandboxed belief states and can NEVER write to $\mathcal{E}_t$ or alter verified goal statuses.
5. **Equal Information Across Deployable Comparators (`MUT-R7-21`):** All deployable baselines receive identical observations, world-model training data, procedure libraries, and resource budgets; only privileged `Oracle` upper bounds access ground-truth transitions or decompositions.
6. **Three Independent Credit Constructs (`MUT-R7-17`):** $C_i^{\mathrm{historical}}$, $C_i^{\mathrm{prospective}}(P, H_t)$, and $C_i^{\mathrm{communication}}(H_t, m)$ are stored and updated as mathematically distinct constructs and never collapsed into a single scalar.
