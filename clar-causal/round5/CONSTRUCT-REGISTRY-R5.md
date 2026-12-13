# CLAR-Causal Round 5 — Construct Registry (`CR5-01`..`CR5-16`) & 25 Behavioral Mutations

| ID | Construct | Mathematical Definition | Type / Dims / Units | Isolation & Intervention Semantics | Code Location | Mutations |
|---|---|---|---|---|---|---|
| **CR5-01** | Task Knowledge State $\theta_t$ | $\theta_{t+1} = L_{\psi_t}(\theta_t, \mathcal D_t)$ | Independent dataclass (`weights`, `resid_net`) | Modifiable ONLY by `RESET_TASK_STATE`, `TRANSPLANT_TASK_STATE`, `L_psi` | `minimal/clar_minimal.py` | `MUT-R5-01, 03, 10` |
| **CR5-02** | Meta-Learning Policy $\psi_t$ | $\psi_{t+1} = M(\psi_t, \mathcal H_t)$ | Independent dataclass (`gamma, lam, drift_tau, solver_w`) | Modifiable ONLY by `RESET_META_STATE`, `TRANSPLANT_META_STATE`, `M` | `minimal/clar_minimal.py` | `MUT-R5-01, 04, 05, 09` |
| **CR5-03** | Exact Event Ledger $\mathcal E_t$ | Append-only sequence `[(id, t, ctx, act, out, prov)]` | Native-`.nbytes` list/buffer | `CLEAR_LEDGER`, `RESTORE_LEDGER`; accounted separately from $\theta_t$ | `minimal/clar_minimal.py` | `MUT-R5-09, 24` |
| **CR5-04** | Optimizer State $O_t$ | Covariance $P_t$, Adam $(m_t, v_t)$ | Independent arrays | `RESET_OPTIMIZER`, `TRANSPLANT_OPTIMIZER`; never hidden inside $\psi_t$ | `minimal/clar_minimal.py` | `MUT-R5-02` |
| **CR5-05** | Conditional Transfer & Interaction | $T_{i\to j\mid S}$, $I_{ik\to j} = P_j(\{i,k\}) - P_j(\{i\}) - P_j(\{k\}) + P_j(\varnothing)$ | `float64` sparse dict / tensor | Must survive shuffled, delayed, and lesioned controls | `cooperation/higher_order_cooperation.py` | `MUT-R5-23` |
| **CR5-06** | Context Communication Gate | $g_{ij,t} = \pi_{\mathrm{comm}}(i, j, S_t) \in \{0, 1\}$ | Learned/threshold binary gate | Suppresses antagonistic `M2->M3` when `M0` unmixing is absent/uncalibrated | `cooperation/higher_order_cooperation.py` | `MUT-R5-23` |
| **CR5-07** | Posterior Retrospective Attribution | $P(C_t \mid H_T)$ via CV-shrunk weighted multi-hypothesis EM | Probability vector `[N, T-1]` + entropy | Preserves ambiguity when correspondences tie; zero hardcoded dims | `retrospective/reliable_retrospective.py` | `MUT-R5-11, 12` |
| **CR5-08** | Lifecycle Cost Accounting | $C_{\mathrm{total}}(N) = C_{\mathrm{meta}} + \sum_{i=1}^N C_{\mathrm{adapt},i}$ | True FLOPs, bytes, ms, tokens | Includes meta-training, validation, failed attempts, replay, verifier | `meta-learning/compute_matched_meta.py` | `MUT-R5-06, 07, 08` |
| **CR5-09** | Typed Meta-Policy Contract | `(schema_ver, compatible_solvers, dim_invariance)` | Frozen contract dataclass | Blocks incompatible cross-architecture $\psi$ transplants | `transplantation/policy_transplant.py` | `MUT-R5-01, 02, 14` |
| **CR5-10** | Typed Operator Composition | $P = O_{i_k} \circ \dots \circ O_{i_1}$ with NOVA Tier-0 ops | `TypedOperator` pipeline | Rejects semantic kind mismatches despite identical tensor shapes | `operators/operator_composition.py` | `MUT-R5-14, 15` |
| **CR5-11** | Validated Procedure Library $\mathcal I_t^*$ | Verified reusable subprocedures | Immutable-evaluator registry | Admits procedure ONLY after independent verification; cannot edit evaluator | `procedures/procedure_library.py` | `MUT-R5-25` |
| **CR5-12** | Multidimensional Action Credit | $(A_t^{\mathrm{env}}, A_t^{\mathrm{solver}}, A_t^{\mathrm{learn}}, A_t^{\mathrm{comm}})$ | Vector credit `[M, K_obj]` | Preserves Pareto front without silent scalar flattening | `operators/operator_composition.py` | `MUT-R5-13` |
| **CR5-13** | Resident Hardware Pipeline | Device-resident Grayskull `e150` + async `e75` + margin FP64 | Live TTNN + `AsyncSnapshotGuard` | Times full H2D/compute/D2H + CPU FP32 baseline; reports real rerank% | `hardware/resident_grayskull_r5.py` | `MUT-R5-20, 21, 22` |
| **CR5-14** | Detachable Hermes Advisor API | `record_event..restore_state` + structured `Advice` | Zero execution authority | All advisor prompt tokens billed to Ollama `prompt_eval_count` | `hermes/live_hermes_agent.py` | `MUT-R5-16, 17, 18` |
| **CR5-15** | Live-LLM Verified Benchmark | Frozen `qwen3:4b-q4_K_M` (`/no_think`, `temp=0`) + sandbox | Real HTTP calls + unit tests | Zero fabricated trajectories; deterministic sandbox verification | `benchmarks/live_llm_benchmark.py` | `MUT-R5-16, 17, 18` |
| **CR5-16** | Confirmation & Manifest Lock | `protocol_r5_confirm.json` + `AUDIT-R5.md` + manifest SHA-256 | 5-condition cryptographic lock | Blocks `[59001..59060]` & `G5_confirm_0..9` until audited freeze | `protocols/seed_guard_r5.py` | `MUT-R5-19` |

---

## 25 Mandatory Production-Boundary Behavioral Mutations (`mutation-tests/test_mutations_r5.py`)

Every mutation directly exercises a production module, validator, or state operator — **ZERO flag-only assertions and ZERO local toy helpers**:
1. `MUT-R5-01`: Leak source-task weights $\theta_{\mathrm{trained}}$ through `TRANSPLANT_META_STATE` -> blocked/detected by state-isolation check.
2. `MUT-R5-02`: Preserve source optimizer state $O_{\mathrm{trained}}$ during fresh transplant -> detected by `RESET_OPTIMIZER` bit-exact check.
3. `MUT-R5-03`: Retain cached task representations after `RESET_TASK_STATE` -> detected by fresh-state invariance test.
4. `MUT-R5-04`: Leak hidden task-family identifier into learner/selector boundary -> rejected by production schema validator.
5. `MUT-R5-05`: Provide future-task data to learning policy $\psi$ -> detected by causal prefix-invariance test.
6. `MUT-R5-06`: Increase compute for one comparator without accounting for it -> detected by budget-conservation audit.
7. `MUT-R5-07`: Exclude meta-training expenditure $C_{\mathrm{meta}}$ from `C_total(N)` -> caught by lifecycle-cost conservation test.
8. `MUT-R5-08`: Exclude failed optimization attempts from resource accounting -> caught by attempt-budget conservation check.
9. `MUT-R5-09`: Substitute memory accumulation (`B: (theta_tr, psi_0)`) for meta-learning (`C: (theta_0, psi_tr)`) -> detected by factorial separation test.
10. `MUT-R5-10`: Silently reset persistent state between chronological tasks -> destroys cross-task improvement.
11. `MUT-R5-11`: Leak ground-truth event importance `t_a_gt` into retrospective learner -> blocked by production boundary validator.
12. `MUT-R5-12`: Conceal retrospective inference failures (dropping high-MAE seeds) -> caught by complete-seed count & worst-seed audit.
13. `MUT-R5-13`: Flatten independent multidimensional objective channels into scalar -> destroys non-convex Pareto solution / inflates cost.
14. `MUT-R5-14`: Accept semantically incompatible operator composition (`OBSERVATIONAL_CORR -> INTERVENTIONAL_EFFECT`) -> rejected by `compose_operators`.
15. `MUT-R5-15`: Supply privileged solver labels into operator composer -> blocked by production boundary validator.
16. `MUT-R5-16`: Fabricate Hermes outcomes without executing Python patches -> caught by mutating code and verifying sandbox pass->fail flip.
17. `MUT-R5-17`: Give CLAR advisor direct tool-execution privilege -> blocked by read-only `Advice` boundary contract (`PermissionError`).
18. `MUT-R5-18`: Omit advisor prompt tokens from total token accounting -> caught by strict `total_tokens == base_tokens + advice_tokens + eval_tokens` check.
19. `MUT-R5-19`: Reuse confirmation seeds `[59001..59060]` during development/validation -> blocked by `seed_guard_r5.py`.
20. `MUT-R5-20`: Omit hardware PCIe D2H/H2D transfer overhead -> detected by E2E timing consistency check (`e2e_ms >= kernel_ms`).
21. `MUT-R5-21`: Permit stale asynchronous hardware updates -> caught by `AsyncSnapshotGuard` (`enforce_guard=True` vs `False`).
22. `MUT-R5-22`: Mask precision-dependent BF16 argmax decision disagreements -> caught by disabling margin rerank and observing flips.
23. `MUT-R5-23`: Force positive cooperative-transfer metrics by hiding negative `M2->M3` without `M0` or shuffling messages -> caught by interaction & shuffled checks.
24. `MUT-R5-24`: Omit external ledger storage from total memory bytes -> caught by `complete_resource_bytes` conservation equation.
25. `MUT-R5-25`: Attempt to modify the external evaluator through the learned procedure library $\mathcal I_t^*$ -> blocked by frozen evaluator SHA-256 / immutability guard.
