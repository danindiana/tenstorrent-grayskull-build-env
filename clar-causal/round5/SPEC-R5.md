# CLAR-Causal Round 5 — Formal Architecture & Experimental Specification (`SPEC-R5.md`)

## 1. Central Scientific & Engineering Objectives
1. **Scientific Objective (`R5-04`, `R5-05`, `R5-06`):** Establish whether transferable improvement of a learning mechanism ($\psi_{t+1} = M(\psi_t, \mathcal H_t)$) can be experimentally isolated from accumulated task knowledge ($\theta_t$), historical ledger access ($\mathcal E_t$), and optimizer state ($O_t$), and whether it survives **strictly matched total compute budgets** and **cross-learner transplantation** onto unseen task generators.
2. **Engineering Objective (`R5-03`, `R5-09`, `R5-10`):** Build **`CLAR-Minimal`** (5-layer operational architecture pruning all rejected neural/reservoir overhead) and test it as a detachable, zero-execution-authority advisor for a **live, frozen-weight local LLM (`qwen3:4b-q4_K_M` via Ollama)** on real executable software debugging, mathematical verification, and systems-diagnosis tasks — billing **exact LLM prompt + completion tokens**.

---

## 2. Explicit Separable State & 10 Executable Intervention Operators

The persistent state of `CLAR-Minimal` is strictly partitioned into 7 independent, serializable constructs (NEVER merged into one shared hidden vector):
$$\mathcal S_t = (\theta_t,\ \psi_t,\ \mathcal E_t,\ O_t,\ \mathcal G_t,\ \mathcal I_t^*,\ B_t)$$
where $\theta_t$ = task knowledge, $\psi_t$ = meta-learning policy, $\mathcal E_t$ = exact append-only ledger, $O_t$ = optimizer state (e.g., RLS covariance $P_t$, Adam moments), $\mathcal G_t$ = structural/uncertainty hypotheses, $\mathcal I_t^*$ = validated procedure library, and $B_t$ = resource budget accounting.

All 10 mandatory state-intervention operators are implemented in `minimal/clar_minimal.py` with bit-exact isolation tests verifying unrelated constructs remain unchanged:
`FREEZE_TASK_STATE`, `FREEZE_META_STATE`, `RESET_TASK_STATE`, `RESET_META_STATE`, `TRANSPLANT_META_STATE`, `TRANSPLANT_TASK_STATE`, `CLEAR_LEDGER`, `RESTORE_LEDGER`, `RESET_OPTIMIZER`, `TRANSPLANT_OPTIMIZER`.

---

## 3. Five-Layer `CLAR-Minimal` Architecture (`R5-03`)
- **Layer 0 (Exact Experience):** Append-only ledger $\mathcal E_t$ with event IDs, timestamps, action/outcome provenance, intervention tags, and full native-`.nbytes` accounting.
- **Layer 1 (Analytical Operators):** Exact FP64 lazy decay, statistical drift detection (`P06`), norm-free SVD retrieval, orthogonal polynomial + OLS `|t|>3.5` sparse interaction discovery, and calibrated uncertainty.
- **Layer 2 (Learned Residuals):** Internal-holdout-guarded compact nonlinear residual MLP, CV-shrunk multi-hypothesis retrospective retrieval (`R5-02`), and verified procedural credit tables.
- **Layer 3 (Adaptive Computation):** Typed semantic operator composition (`R5-07`, inspired by NOVA's Tier-0 restricted structural ops `ALLOCATE..REJECT`), context-gated conditional communication (`R5-01`), and `P06` drift-triggered scheduling.
- **Layer 4 (Transferable Meta-Learning):** Explicit $\psi_t$ policy separated from $\theta_t$/$\mathcal E_t$/$O_t$ with typed meta-policy compatibility contracts (`R5-04`, `R5-05`, `R5-06`).

---

## 4. Ten Round 5 Experiments (`R5-01`..`R5-10`)
- **`R5-01`** (`cooperation/higher_order_cooperation.py`): Conditional transfer $T_{i\to j \mid S}$, cooperative interaction $I_{ik\to j} = P_j(\{i,k\}) - P_j(\{i\}) - P_j(\{k\}) + P_j(\varnothing)$, and learned context-gated communication $\pi_{\mathrm{comm}}$ vs static/shuffled/lesioned controls.
- **`R5-02`** (`retrospective/reliable_retrospective.py`): Forensically fixes seed `49012` via CV-shrunk weighted multi-hypothesis EM + posterior uncertainty $P(C_t \mid H_T)$ across adversarial rotations/reflections/ill-conditioning/nonlinearities; confirmed on **`n = 60` untouched independent seeds `[59001..59060]`** (exact Clopper-Pearson 95% UB `0.0487 < 0.05` at `0/60` failures!).
- **`R5-03`** (`minimal/clar_minimal.py` + `minimal/benchmark_minimal.py`): Full runnable `CLAR-Minimal` reference implementation (9-step local demo + 10 state-intervention ops + 7-architecture resource-matched benchmark).
- **`R5-04`** (`meta-learning/factorial_isolation.py`): 8-condition factorial intervention (`A..H`: $(\theta_0,\psi_0)$, $(\theta_{\mathrm{tr}},\psi_0)$, $(\theta_0,\psi_{\mathrm{tr}})$, $(\theta_{\mathrm{tr}},\psi_{\mathrm{tr}})$, $(\theta_0,\psi_{\mathrm{tuned}})$, mismatched $\psi$, reset $\psi$, conventional MAML/FOMAML baseline) proving whether Condition C beats A & E with $\mathcal E$ cleared and $O_t$ reset!
- **`R5-05`** (`meta-learning/compute_matched_meta.py`): Strictly compute-matched meta-learning across budgets $B \in \{0.5B_0, B_0, 2B_0, 2.86B_0, 4B_0\}$, comparing CLAR Level-III against compute-matched multi-start ensembles, drift triggers, bandits, and online portfolios + computing exact lifecycle break-even task count $N^*$!
- **`R5-06`** (`transplantation/policy_transplant.py`): Source-to-destination transplant matrix $T_{ij} = P(\mathcal B_j, \psi_i) - P(\mathcal B_j, \psi_0)$ across seeds, unseen generators, observation rotations, and different module architectures with typed meta-policy contracts!
- **`R5-07`** (`operators/operator_composition.py` + `procedures/procedure_library.py`): Restricted typed operator composition discovery ($P = O_{i_k}\circ\dots\circ O_{i_1}$) using NOVA-inspired Tier-0 structural ops (`ALLOCATE`, `BIND`, `UNBIND`, `COMPOSE`, `SUBSTITUTE`, `CLONE`, `REWRITE`, `GUARD`, `VERIFY`, `REJECT`) and validated procedure library $\mathcal I_t^*$ vs random/enumerative/beam/bandit/oracle search under matched budgets!
- **`R5-08`** (`hardware/resident_grayskull_r5.py`): Live physical dual-card Grayskull (`e150` + `e75`) persistent device-resident pipeline comparing CPU FP32 (appropriately optimized!) & CPU FP64 vs individual readback vs fused device-resident vs dual-card async, AND **diagnosing & fixing Round 4's `99.6%` rerank rate** via layer-wise RMS/FP32-scale stabilization & tight margin calibration!
- **`R5-09` & `R5-10`** (`hermes/live_hermes_agent.py` + `benchmarks/live_llm_benchmark.py`): Authentic **live frozen-weight Ollama LLM (`qwen3:4b-q4_K_M`, `/no_think`, `temp=0.0`)** executing real Python debugging, math verification, and systems diagnosis tasks across chronological shift sequences, comparing unmodified LLM vs exact ledger vs semantic RAG vs handwritten advice vs `CLAR-Minimal` vs transplanted-meta CLAR — with **exact Ollama `prompt_eval_count` + `eval_count` token billing** and deterministic sandbox verification!
