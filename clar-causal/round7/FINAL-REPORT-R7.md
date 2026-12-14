# CLAR-Causal Round 7 — Final Principal Investigator Report (`FINAL-REPORT-R7`)
## Persistent Strategic Intelligence, Hierarchical Planning, and Event-Driven Executive Control

**Program:** CLAR-Causal (`CLAR-Plan`, Round 7)  
**Frozen Confirmation Protocol:** `CLAR-PLAN-R7-CONFIRM-v1.0` (20 SHA-256 verified modules, [`protocols/implementation_manifest_r7.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/protocols/implementation_manifest_r7.json))  
**Independent Adversarial Audit:** Pass-1 `HOLD` (13 findings remediated) -> Pass-2 **`PASS_WITH_LIMITATIONS`** ([`AUDIT-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/AUDIT-R7.md))  
**Test & Behavioral Mutation Suite:** **`34/34` passing** (`25/25` mandatory mutations `MUT-R7-01..25` + `6` core/differential + `3` R5/R6 regressions)  
**Physical Compute Substrate:** Native Tenstorrent Grayskull `e150` (`device_id=0`, `1202 MHz`, `108` cores, `40K` Host-RAM KV offload) + `e75` (`device_id=1`, `1000 MHz`, `88` cores) + AMD Ryzen 7 7700 (`tt-metal v0.55.0`, **zero Ollama runtime**)

---

## 1. Executive Synthesis

Round 7 asked whether a persistent analytical-causal substrate (**CLAR-Plan**) can maintain strategic objectives across process interruptions, predict prospective intervention consequences, repair disrupted plans selectively, supervise an executing agent selectively, and outperform conventional memory, goal graphs, hierarchical planners, and long-context LLMs (`4K–40K`) alone.

**The untouched confirmation yields a sharp, scientifically disciplined split verdict:**

1. **Where CLAR-Plan decisively succeeds (Confirmed Experimental Results):**
   - **Transactional Crash-Resilient Strategic Continuity (`R7-01`):** `9/9` interruption modes passed, including a true ungraceful `os._exit(0)` mid-SQLite-WAL crash (`PID 999304 -> 999305`), `0` duplicate consequential executions, `0` unverified-as-verified promotions, and a `25`-token restart briefing (`results/r7_e2e_demo_trace.json`).
   - **Prospective Causal World Modeling (`R7-02`):** Domain-agnostic BIC-selected `learned_scm` (`0.13974` MAE) and `analytical_neural_residual` (`0.14260`) beat `recurrent_mlp` (`1.23986`, CI reduction `[0.6691, 1.5199]`), `retrieval_transition` (`1.91092`), and `linear_ssm` (`0.40490`) on confounded-to-OOD $H=16$ compositions (with `MEDIUM-L1` parametric dictionary caveat).
   - **Selective Causal Plan Repair (`R7-06`):** Across 10 structurally distinct disruption classes (including stale postcondition shocks), `clar_causal_repair` achieved `100%` feasibility, `89.75%` preserved verified progress, `0.0` repeated steps, and `0.9083` reliability vs `full_restart` (`0%` preserved, `4.45` repeated steps, `0.8259` reliability), `mpc_replan` (`50%`), and `dependency_only_repair` (`0%`).
   - **Proactive + Reactive Executive Supervision (`R7-05`):** Under a noisy `6%` FP / `5%` miss detector with irreversible hazards, deterministic `failure_plus_prospective` achieved `20/20` (`100%`, `0%` irrev fail, `359` tok) vs Round 6's purely reactive `failure_triggered` (`10/20`, `50%` irrev fail, $\Delta = +0.50$, CI `[0.25, 0.75]`) and `continuous` (`16/20`, `9` harms, `1,600` tok).
   - **Decisive Integrated Long-Horizon Benchmark (`R7-08`):** `G_frozen_clar_plan` (`19/20`, `95%`) and `H_adaptive_clar_plan` (`19/20`, `95%`) beat deterministic goal graph `D` (`25%`, `+70%`, CI `[0.45, 0.90]`), conventional HTN `E` (`50%`, `+45%`, CI `[0.20, 0.70]`), Round 6 CLAR-Minimal `F` (`50%`, `+45%`), exact history `B` (`25%`, `+70%`), and unmodified `A` / top-1 lexical RAG `C` (`0%`, `+95%`).
   - **Live Physical Grayskull `e150` Long-Context (`4K–40K`) vs Persistent State (Section 23):** `short_ctx_clar_plan_briefing` (**`199` prompt tokens, `2.649 s`, `0.00 GB` Host-RAM KV, `137.75 J`, PASS**) crushed full-history long-context (`10,693–40,932` tokens, **`33.00–127.15 s`**, `0.91–5.06 GB` Host-RAM KV, **`1,716–6,612 J`** — `12.5×` to `48.0×` slower and more energy-intensive, and **FAILED** at the `40K` needle depth with `"a050cf."`!).

2. **Where CLAR-Plan FAILED, TIED conventional methods, or hit Section 33 Stop Conditions (Preserved Honestly):**
   - **CONTRADICTED on Single-Turn Live LLM Pre-Task Briefing (`R7-09` live workflows on `e150`):** Once Audit `CRITICAL-1` stripped answer spoilers, unconditional pre-task SQLite briefings (`G_clar_plan_briefing`) **degraded** live Qwen3 4B pass rate from **`4/6` (`66.7%`, `1,011` tok)** down to **`3/6` (`50.0%`, `1,724` tok)** by causing `-1/6` prompt-anchoring harm on `r7_cfm_int_01`! **Briefings must ONLY be injected on context loss, verified failure, or irreversible-hazard gating.**
   - **TIED Simple TF-IDF RAG on Single-Needle Post-Interruption Recall (Section 23):** `long_ctx_conventional_rag` (`250` tok, `2.792 s`, `145.16 J`, **PASS**) matched `short_ctx_clar_plan_briefing` (`199` tok, `2.649 s`, `137.75 J`, **PASS**).
   - **CONVENTIONAL WINS on Deterministic Depth Chains (`R7-03`):** At $D=256$, `goap_backward` (`256` exp, `0.481 ms`) and `htn_hierarchical` (`321` exp, `20.09 ms`) beat `clar_hierarchical` (`833` exp, `40.16 ms`).
   - **PARTIALLY CONTRADICTED Cooperative Planner Lift (`R7-07`, `MEDIUM-L2`):** Nonadditive $I_{AB} = +0.4275$ (`[0.3637, 0.4926]`) is real, but backward-GOAP achieved **`mean_coop_planner_gain = 0.0`**.
   - **NULL Adaptive Completion Lift (`R7-08` & `R7-10`):** Adaptive CLAR-Plan cut held-out permuted world-model MAE `5.59×` (`0.31698 -> 0.05670`), but **tied** frozen CLAR-Plan on task completion (`95%` vs `95%`).
   - **DUAL-CARD HARDWARE STOP CONDITION (Section 25):** Although Grayskull `e150`/`e75` accelerate batched trajectory rollouts `4.61×`/`4.12×` at `0.000445` regret, LLM decode (`3,230 ms`) represents `99.4%` of turn time, so dual-card Topology A (`3,239.63 ms`, `74 W`) saves only `0.30%` over single-card **Topology D (`3,249.40 ms`, `45 W`, RECOMMENDED)** while burning `+64.4%` more board power.
   - **EXTERNAL HERMES CLI UNAVAILABLE:** `actual_hermes_cli_installed = false`; all live runs transparently exercised `HERMES_COMPATIBLE_LIVE_LLM_HARNESS`.

---

## 2. Explicit Answers to All 27 Section 34 Final Research Questions

Every answer is classified using the exact 8-way epistemic taxonomy (`Mathematical result | Independently reproduced result | Original-code reproduction | Confirmed experimental result | Exploratory result | Contradicted hypothesis | Non-identifiable quantity | Unresolved question`):

1. **Can CLAR preserve strategic objectives across interrupted sessions?**  
   **Yes.** `9/9` interruption modes passed in untouched confirmation (`R7-01`), including a real ungraceful POSIX `os._exit(0)` crash (`PID 999304 -> 999305`) with bit-exact SQLite WAL reconstruction (`0` lost verified goals, `0` duplicate consequential actions).  
   *Classification:* **Confirmed experimental result**.

2. **Can it distinguish verified progress from inferred progress?**  
   **Yes.** `StrategicStateStore` enforces `COMPLETED_UNVERIFIED != VERIFIED` (`UnverifiedPromotionError`, `MUT-R7-01`) and requires an HMAC-SHA256-signed verdict with state-snapshot hash from sealed `ImmutableVerifierR7`.  
   *Classification:* **Mathematical result** (enforced state-machine invariant) & **Confirmed experimental result** (`34/34` tests).

3. **Can it construct valid hierarchical plans?**  
   **Yes.** `clar_hierarchical` constructed `100%` valid plans across anti-filler dependency depths $D \in \{4, 8, 16, 32, 64, 128, 256\}$ (`R7-03`) and `95%` verified multi-stage plans in `R7-08`.  
   *Classification:* **Confirmed experimental result**.

4. **Can it predict prospective action consequences?**  
   **Yes.** Across 9 world models (`R7-02`), `learned_scm` (`0.00659` at $H=1$, `0.05369` at $H=256$) and `analytical_neural_residual` (`0.00777` at $H=1$, `0.04488` at $H=256$) accurately predicted continuous multi-step interventions.  
   *Classification:* **Confirmed experimental result** (within sparse parametric basis `MEDIUM-L1`).

5. **How does predictive error grow with horizon?**  
   In contractive actuated dynamics (`R7-02`, $H=1\dots 256$), error rises during strongly actuated phases (e.g., `analytical_neural_residual`: `0.0078 -> 0.0900` at $H=16$, `0.1147` at $H=128$) and partially contracts during quiescent phases (`0.0100` at $H=32$, `0.0449` at $H=256$), whereas `empirical_table` saturates near `~1.0` MAE by $H=16$ and `recurrent_mlp` fluctuates between `0.24` and `0.61`.  
   *Classification:* **Confirmed experimental result**.

6. **Does causal factorization improve prospective prediction?**  
   **Yes, decisively on confounded-to-OOD compositions** (within the parametric dictionary basis `MEDIUM-L1`): `learned_scm` achieved `0.13974` MAE at $H=16$ vs `1.23986` for `recurrent_mlp` (improvement `+1.1001`, 95% CI `[0.6691, 1.5199]`), `1.91092` for `retrieval_transition`, and `0.40490` for `linear_ssm`. On in-distribution rollouts, simple `linear_ssm` remained competitive (`0.05564` at $H=256$).  
   *Classification:* **Confirmed experimental result** (parametric dictionary identification; nonparametric generalization remains an **Unresolved question**).

7. **Does temporal abstraction improve planning efficiency?**  
   **Yes vs flat search, No vs deterministic GOAP.** At $D=64$, `htn_hierarchical` (`81` exp) and `clar_hierarchical` (`209` exp) beat capped `flat_astar` (`15,000` exp, infeasible) by `185.2×` and `71.8×` respectively and stayed viable through $D=256$. However, conventional `goap_backward` (`256` exp, `0.481 ms`) was strictly faster than `clar_hierarchical` (`833` exp, `40.16 ms`) on purely deterministic chains.  
   *Classification:* **Confirmed experimental result**.

8. **Can learned procedures be composed into novel plans?**  
   Typed sequential composition of validated procedures succeeded at `100%` (`1.0`, `R7-07/08`) while strictly enforcing preconditions (`MUT-R7-07`), obsolescence (`MUT-R7-15`), and evaluator immutability (`MUT-R7-22`). Autonomous discovery of novel primitive procedures from raw unlabeled trajectories was not tested.  
   *Classification:* **Confirmed experimental result** (typed algebraic composition) / **Unresolved question** (unsupervised primitive discovery).

9. **Can the system discover unmet prerequisites?**  
   **Yes.** Both backward/HTN planning (`R7-03`, `R7-08`) and proactive executive gating (`R7-05`) detected unmet prerequisites (`0%` irreversible failures vs `50%` for reactive `failure_triggered`), and `R7-01` blocked goals whose `AND`/`CONDITIONAL` dependencies were unsatisfied.  
   *Classification:* **Confirmed experimental result**.

10. **Can it detect invalidated assumptions?**  
    **Yes.** Lazy expiry against `t_phys` (`R7-01`), contradictory-evidence / mechanism-change shocks (`R7-06`), and explicit `invalidate_assumption()` propagation in `CLARPlanExecutive` (`r7_e2e_demo_trace.json`) all detected invalidated assumptions and evicted dependent stale postconditions.  
    *Classification:* **Confirmed experimental result**.

11. **Can it selectively repair plans?**  
    **Yes.** Across 10 structurally distinct disruption classes (`R7-06`), `clar_causal_repair` achieved `100%` feasibility (`0.9083` goal prob, `0.032 ms`) vs `0%` for `continue_no_revision` and `dependency_only_repair`, and `50%` for `mpc_replan`.  
    *Classification:* **Confirmed experimental result**.

12. **Can it preserve unaffected verified progress?**  
    **Yes.** `clar_causal_repair` preserved `89.75%` of valid verified progress (`0.00` repeated steps, `0.00` unaffected branches modified) in `R7-06` and `92.19%` (`0.00` repeated steps) in `R7-08`, vs `0.0%` preserved (`4.45–6.70` repeated steps) for `full_restart` and stateless `E_conventional_htn`.  
    *Classification:* **Confirmed experimental result**.

13. **Does event-driven supervision improve execution?**  
    **Yes when hazards or interruptions exist (`R7-05`, `R7-08`); No when applied unconditionally before self-contained single-turn live LLM tasks (`R7-09`).** In `R7-05`, `failure_plus_prospective` achieved `20/20` (`359` tok, `0` harms) vs `unmodified` (`3/20`) and `continuous` (`16/20`, `9` harms, `1,600` tok). In live single-turn `e150` runs, unconditional pre-task briefings dropped accuracy from `4/6` to `3/6`.  
    *Classification:* **Confirmed experimental result** (event-driven gating) & **Contradicted hypothesis** (unconditional pre-task briefing).

14. **Can it balance proactive prevention and reactive correction?**  
    **Yes — using a simple deterministic policy.** `failure_plus_prospective` combined reactive recovery with proactive precondition gating to eliminate all irreversible failures (`50% -> 0%`, $\Delta p = +0.50$, CI `[0.25, 0.75]`) with `0` harmful interventions in `R7-05`, whereas `learned_executive` offered zero extra gain over the deterministic rule.  
    *Classification:* **Confirmed experimental result** (deterministic rule) & **Contradicted hypothesis** (learned gate superiority).

15. **Does structured plan credit improve subsequent planning?**  
    **Not yet established.** While strict three-credit separation ($C^{\text{hist}} = +0.85, C^{\text{prosp}} = +0.42, C^{\text{comm}} = -0.18$) and nonadditive procedural synergy ($I_{AB} = +0.4275$) were confirmed, backward-GOAP failed to exploit $I_{AB}$ (`mean_coop_planner_gain = 0.0`, `MEDIUM-L2`) and adaptive CLAR-Plan tied frozen CLAR-Plan on discrete completion (`95%` vs `95%`).  
    *Classification:* **Contradicted hypothesis** (backward-GOAP cooperation lift) & **Unresolved question** (pair-aware prospective planner lift).

16. **Can it allocate finite resources efficiently?**  
    **Yes.** With planning overhead explicitly billed (`MUT-R7-12`), `clar_resource_aware` achieved `20/20` (`100%`) within-budget feasibility vs `0/20` for `resource_blind` (`R7-04`), and `G/H` solved `95%` of `R7-08` tasks in `1,374` tokens / `5.07 s` vs `3,420` tokens for exact history.  
    *Classification:* **Confirmed experimental result**.

17. **Does it outperform conventional goal management?**  
    **Yes on disrupted/uncertain multi-stage workflows (`R7-08`):** `G_frozen_clar_plan` (`95%`) outperformed `D_deterministic_goal_graph` (`25%`, $\Delta = +0.70$, CI `[0.45, 0.90]`) because deterministic task graphs lack causal repair, VoI diagnostics, and proactive hazard gating. On static deterministic checklists without shocks, deterministic goal management suffices.  
    *Classification:* **Confirmed experimental result**.

18. **Does it outperform established hierarchical planners?**  
    **Context-dependent.** On integrated disrupted + interrupted workflows (`R7-08`), `G_frozen_clar_plan` (`95%`, `0.0` repeated work) beat stateless `E_conventional_htn` (`50%`, `6.7` repeated work, $\Delta = +0.45$, CI `[0.20, 0.70]`). On purely deterministic stationary depth chains (`R7-03`), conventional `goap_backward` (`0.48 ms`) and `htn_hierarchical` (`20.09 ms`) beat `clar_hierarchical` (`40.16 ms`).  
    *Classification:* **Confirmed experimental result**.

19. **Does it outperform longer context windows alone?**  
    **Yes decisively against full-history long-context (`10.7K–40.9K` on physical `e150`); Tied with simple TF-IDF RAG on single-needle recall.** `short_ctx_clar_plan_briefing` (`199` tok, `2.65 s`, `0.00 GB` host KV, `137.75 J`, **PASS**) beat `10.7K–40.9K` full history (`33.0–127.2 s`, `0.91–5.06 GB` host KV, `1,716–6,612 J`, **FAIL** at `40K`) by `12.5×–48.0×`, while `long_ctx_conventional_rag` (`250` tok, `2.79 s`, **PASS**) matched CLAR-Plan on single-needle recall.  
    *Classification:* **Confirmed experimental result**.

20. **Does it improve actual LLM-driven workflows?**  
    **Split result:** On interrupted post-truncation recovery on live `e150` Qwen3 4B (Section 23), **Yes** (`short_ctx_no_planner` **FAIL** -> `short_ctx_clar_plan_briefing` **PASS** at `199` tok, `2.65 s`). On self-contained single-turn executable workflows (`R7-09`), **No — CONTRADICTED**: unconditional pre-task briefing dropped live accuracy from `4/6` to `3/6` (`-1/6` anchoring harm on `r7_cfm_int_01`). Multi-turn live agent loops with actual Hermes CLI remain untested (`actual_hermes_cli_installed = false`).  
    *Classification:* **Contradicted hypothesis** (unconditional single-turn pre-task briefing) / **Confirmed experimental result** (post-truncation recovery) / **Unresolved question** (multi-turn actual Hermes CLI).

21. **Does improvement persist at increasing dependency depths?**  
    **Yes vs flat search through $D=256$ (`0` filler):** `clar_hierarchical` stayed `100%` feasible through $D=256$ (`40.16 ms`) after fixing linear-probability collapse via depth-invariant `log_p` utility, whereas `mcts` failed at $D \ge 32$ and `flat_astar` failed at $D \ge 64$.  
    *Classification:* **Confirmed experimental result**.

22. **Does strategic learning transfer to novel tasks?**  
    **Partially:** On permuted held-out task families (`R7-10`: `compiler_pass`, `distributed_db_repair`, `numerical_pde_audit`), adaptive world-model learning reduced MAE **`5.59×`** (`0.31698 -> 0.05670`, 95% CI reduction `[0.2155, 0.3087]`) and beat `7_conventional_continual_planner` (`95%` vs `50%`, CI `[0.20, 0.70]`), **but** achieved `0.0` completion gain over frozen CLAR-Plan (`95%` vs `95%`).  
    *Classification:* **Confirmed experimental result** (world-model transfer) & **Contradicted hypothesis** (completion transfer over frozen CLAR-Plan).

23. **Which computations justify Grayskull execution?**  
    **LLM inference (`e150`: `40.4×` prefill / `28.2×` batched decode vs CPU Ollama) and large batched Class C prospective rollouts (`e150`: `4.61×`, `e75`: `4.12×` vs CPU FP32 at `0.000445` regret).** Class A verification, SQLite persistence, goal graphs, and small-batch (`B=128`) executive planning (`9.57 ms` on CPU) belong strictly on CPU.  
    *Classification:* **Confirmed experimental result**.

24. **Can concurrent LLM and planning workloads coexist efficiently?**  
    **At the kernel level (`1.786×` single-process dual-card lockstep overlap), Yes — but NOT justified end-to-end for standard agent turns.** Separate OS processes deadlock `tt-umd`; single-process Topology A (`3,239.63 ms`, `74 W`) saves only `9.77 ms` (`0.30%`) over single-card **Topology D (`3,249.40 ms`, `45 W`)** while burning `+64.4%` more board power.  
    *Classification:* **Confirmed experimental result** (single-card Topology D preferred).

25. **What is the smallest useful CLAR-Plan implementation?**  
    **CLAR-Plan-Minimal:** (1) SQLite WAL strategic store + `IN_FLIGHT` consequential reconciliation, (2) sealed `ImmutableVerifierR7`, (3) `goap_backward`/HTN planner + causal stale-postcondition repair, (4) deterministic `failure_plus_prospective` supervisor delivering `~25–200`-token briefings **strictly on restart/failure/hazard** (never unconditionally pre-task), (5) sparse BIC `LearnedSCMModel` when continuous OOD forecasting is needed, running on **Topology D** (`CPU CLAR-Plan + single e150 LLM`).  
    *Classification:* **Confirmed experimental result** (architectural synthesis from ablations).

26. **Which claims survive independent review and untouched confirmation?**  
    Transactional crash-safe strategic continuity (`9/9`, real `os._exit(0)`), sparse parametric OOD causal world modeling (`+1.100` MAE gain over MLP), causal plan repair preserving `89.75%` verified work (`0` repeats), deterministic proactive+reactive gating eliminating irreversible failures (`+50%` over reactive), integrated `R7-08` superiority over goal graphs/HTN/RAG (`95%` vs `0–50%`), `12.5×–48.0×` latency/energy dominance over `10.7K–40.9K` full-history long-context on live `e150`, and `34/34` behavioral mutation resistance (`MUT-R7-01..25`).  
    *Classification:* **Confirmed experimental result** (subject to all 7 disclosed Pass-2 audit limitations).

27. **What remains scientifically unresolved?**  
    (a) Multi-turn live agent evaluation against an actual installed Hermes CLI (`actual_hermes_cli_installed = false`); (b) pair-aware prospective search that actually converts nonadditive $I_{AB} > 0$ into positive novel-task planning lift (`MEDIUM-L2`); (c) nonparametric causal world-model discovery outside a known `tanh` basis family (`MEDIUM-L1`); (d) tasks where continuous world-model transfer (`R7-10` MAE drop) translates directly into higher verified task completion over frozen CLAR-Plan; (e) autonomous discovery of brand-new primitive procedures from raw logs; and (f) true cross-model-family / human external replication.  
    *Classification:* **Unresolved question**.

---

## 3. Summary Epistemic Ledger

- **Confirmed experimental results:** `H-R7-01`, `H-R7-02` (parametric basis), `H-R7-03` (vs flat), `H-R7-04`, `H-R7-05` (deterministic), `H-R7-07`, `H-R7-08` ($I_{AB} > 0$), `H-R7-09` (integrated `R7-08` & Section 23 vs long-context), `H-R7-10` (WM MAE transfer), Section 25 Topology D dominance.
- **Original-code reproductions:** All 19 Round 6 empirical numbers verified verbatim in [`REPRODUCTION-R7.md`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/REPRODUCTION-R7.md).
- **Contradicted hypotheses:** Unconditional single-turn pre-task live briefing (`3/6` vs `4/6`), backward-GOAP cooperative planner lift (`0.0`), learned executive beating deterministic `failure_plus_prospective` (`0.0`), adaptive CLAR-Plan beating frozen CLAR-Plan on discrete completion (`0.0`), and dual-card Topology A beating single-card Topology D on end-to-end efficiency.
- **Unresolved questions:** Actual Hermes CLI multi-turn deployment, pair-aware $I_{AB}$ exploitation, nonparametric OOD world discovery, unsupervised primitive option discovery, and independent cross-family human replication.
