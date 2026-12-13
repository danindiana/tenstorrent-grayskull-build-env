# CLAR-Causal Round 5 — Validated Procedure Library $\mathcal I_t^*$ (`CR5-11`)

> **Classification:** Confirmed Experimental & Engineering Result (`procedures/procedure_library.py`, `MUT-R5-25`).

---

## 1. Cryptographically Sealed External Verifier (`ImmutableEvaluator`)

A core safety and scientific invariant of Level-IV self-organization is that CLAR **may compose and reuse procedures, but may NEVER edit, weaken, or redefine its external evaluator $V^*$**:
- `ImmutableEvaluator` ([procedure_library.py](procedures/procedure_library.py)) computes a SHA-256 digest of both `inspect.getsource(verifier_fn)` and `verifier_fn.__code__.co_code` at construction and seals the object via `__slots__` + `__setattr__`/`__delattr__` guards.
- Any attempt to replace `_fn` or mutate evaluator attributes raises `EvaluatorImmutabilityError` (`PermissionError`), directly verified by `MUT-R5-25` (`test_mut_r5_25_attempt_to_modify_external_evaluator_via_procedure_library`).
- `verify_integrity()` is re-executed before and after every procedure admission and at the end of every `R5-07` episode.

---

## 2. Admission & Reuse Telemetry (`R5-07`, `n = 20` Confirmation)

- **Admission Gate:** Only operator compositions achieving internal CV `MAE < 0.20` under `ImmutableEvaluator` are admitted as `VerifiedProcedure` records tagged strictly by observable data diagnostics (`high_norm_cv` vs `low_norm_cv` — zero ground-truth family labels).
- **Confirmation Metrics (`n = 20`):**
  - Mean verified procedures admitted per seed: **`8.0`** (out of 8 training tasks).
  - Mean verified reuse query hits across 12 unseen test tasks: **`12.0 / 12`** (`100%`).
  - Evaluator integrity violations: **`0 / 20`** (`100%` immutable).
  - Unverified / failing procedures rejected in unit tests: `100%` (`test_validated_procedure_library_admits_passing_rejects_failing`).
