# Restricted Procedure Composition & Validated Library (`CLAR-R7-08`)

**Status:** Confirmed experimental result (valid restricted composition & safety invariants confirmed; novel open-ended procedure discovery from raw traces remains exploratory)  
**Implementation:** [`procedures/procedure_library.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/procedures/procedure_library.py), [`evaluators/immutable_verifier_r7.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/evaluators/immutable_verifier_r7.py)  
**Primary Results:** [`results/r7_core_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_core_confirm.json), [`mutation_tests/test_r7_mutations.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/mutation_tests/test_r7_mutations.py)

---

## 1. Option / Procedure Schema ($o = (I_o, \pi_o, \beta_o)$)

Every procedure in the validated library $\mathcal I_t^*$ (`ProcedureSpec`) declares:
- Domain, preconditions $I_o$, internal policy/steps $\pi_o$, postconditions/termination $\beta_o$.
- Expected duration, 6D resource vector (`ResourceVector`), success probability, uncertainty, known failure modes, recovery options, provenance, obsolete flag, and revision history.

---

## 2. Thirteen Restricted Compositional Operations

`ProcedureLibrary` enforces an explicit allow-list (`ALLOWED_COMPOSITIONAL_OPS`, `13` ops):
```text
CREATE_GOAL, DECOMPOSE_GOAL, BIND_DEPENDENCY, UNBIND_DEPENDENCY,
COMPOSE_PROCEDURES, SUBSTITUTE_PROCEDURE, ADD_CONDITION, ADD_VERIFICATION,
INVALIDATE_ASSUMPTION, REPAIR_PLAN, VERIFY, REJECT, ABSTAIN
```

Externally enforced invariants verified by mandatory behavioral mutations:
- **Precondition enforcement (`MUT-R7-07`):** Executing or composing a procedure whose preconditions are unsatisfied raises `PreconditionViolationError`.
- **Obsolete procedure rejection (`MUT-R7-15`):** Procedures invalidated by environmental shocks cannot be treated as universally valid (`ObsoleteProcedureError`).
- **Evaluator immutability (`MUT-R7-22`):** Attempting to compose or execute an operation targeting evaluator rules, authorization boundaries, or sealed `ImmutableVerifierR7` raises `EvaluatorMutationError`.
- **No arbitrary code generation:** Composed macros inherit the exact union of required external preconditions (minus internally satisfied postconditions), the combined postconditions, summed 6D resource costs, and compounded reliability $\prod_i p_i$.

---

## 3. Confirmation Results

- **`R7-07_plan_credit_composition` (`r7_core_confirm.json`):** `procedure_composition_success_rate = 1.0` (`20/20` confirmation seeds) — valid sequential composition of validated procedures consistently preserved preconditions, postconditions, resource accounting, and verification requirements.
- **`R7-03` Depth Scaling:** Reusing composed macro procedures (`htn_hierarchical` and `clar_hierarchical`) scaled cleanly from $D=4$ to $D=256$ meaningful steps (`0` filler) where flat primitive search (`flat_astar`) timed out at $D \ge 64$.
- **Scope Boundary:** Round 7 validated **typed compositional algebra over verified procedures**; autonomous discovery of brand-new primitive procedures from unstructured action logs was not claimed and remains open.
