# Counterevidence, Contradicted Hypotheses, Stop Conditions & Disclosed Limitations (`COUNTEREVIDENCE-R7`)

Round 7 explicitly preserves every negative result, contradicted hypothesis, null contrast, Section 33 stop condition, and Pass-2 independent audit limitation. Nothing is buried or post-hoc reinterpreted.

---

## 1. Contradicted Hypotheses & Negative Empirical Findings

| ID / Domain | Observed Confirmation Result | Why It Matters / Scientific Disposition |
|---|---|---|
| **Live Single-Turn Workflows (`H-R7-09` live arm, `R7-09`)** | **`G_clar_plan_briefing`: `3/6` (`50.0%`, `1,724` tok) vs `A_unmodified`, `B_exact_history`, `C_selective_rag`: `4/6` (`66.7%`, `1,011–1,378` tok)** | **CONTRADICTED.** Unconditional pre-task injection of a spoiler-free SQLite briefing (`+116` tok) induced prompt anchoring on `r7_cfm_int_01`, flipping a baseline PASS (`RECONCILE_ENV_FOR_S2_FIRST`) into FAIL (`BLINDLY_RETRY_S2`, `-1/6` net harm). Pre-task briefings must **never** be injected unconditionally on self-contained tasks. |
| **Long-Context vs Simple TF-IDF RAG (`R7-09` Section 23)** | `short_ctx_clar_plan_briefing` (`199` tok, `2.65s`, **PASS**) **tied** `long_ctx_conventional_rag` (`250` tok, `2.79s`, **PASS**) | **PARTIAL NULL vs RAG.** While CLAR-Plan crushed full-history `10.7K–40.9K` long-context (`12.5×–48.0×` faster/cheaper, avoiding `40K` failure), simple TF-IDF RAG matched CLAR-Plan on single-needle post-interruption fact retrieval. |
| **Cooperative Planner Exploitation (`H-R7-08`, `R7-07`)** | Nonadditive $I_{AB} = +0.4275$ (`[0.3637, 0.4926]`) confirmed, **BUT `mean_coop_planner_gain = 0.0` (`[0.0, 0.0]`)** | **PARTIALLY CONTRADICTED (`MEDIUM-L2`).** Backward-GOAP scores `proc_B_verif` before `proc_A_diag` enters `chosen_set`, so pairwise cooperation bonuses never fired. Discovering $I_{AB} > 0$ does not automatically yield planning lift without pair-aware search. |
| **Adaptive vs Frozen Completion (`H-R7-10`, `R7-08` & `R7-10`)** | `H_adaptive_clar_plan` (`95%`) **tied** `G_frozen_clar_plan` (`95%`, $\Delta = 0.0$, CI `[0.0, 0.0]`) despite cutting permuted held-out `wm_mae` by `5.59×` (`0.31698 -> 0.05670`, CI `[0.2155, 0.3087]`) | **PARTIAL NULL ON COMPLETION (`MEDIUM-L3`).** World-model learning genuinely transferred (`-0.2603` MAE), but did not improve discrete task completion because `G_frozen` already achieved `95%` via discrete repair + proactive gating. |
| **Deterministic Depth Scaling (`H-R7-03`, `R7-03`)** | At $D=256$, **`goap_backward` (`256` exp, `0.481 ms`) and `htn_hierarchical` (`321` exp, `20.09 ms`) beat `clar_hierarchical` (`833` exp, `40.16 ms`)** | **CONVENTIONAL WINS ON DETERMINISTIC CHAINS.** CLAR's contingent scoring adds `2.6×–3.3×` expansion overhead when deterministic regression suffices. |
| **Learned vs Deterministic Executive (`H-R7-05`, `R7-05`)** | `learned_executive` (`20/20`, `32` int, `359` tok) **tied** deterministic `failure_plus_prospective` (`20/20`, `32` int, `359` tok) | **NULL LEARNING LIFT.** Retain deterministic `failure_plus_prospective` per Section 13 & 33. |
| **Dual-Card Concurrency (`Section 25`, `R7-HW`)** | Topology A (`e150` LLM + `e75` traj: `3,239.63 ms`, `74 W`) saved only **`9.77 ms` (`0.30%`)** over Topology D (`CPU+e150`: `3,249.40 ms`, `45 W`) at **`+64.4%` board power** | **DUAL-CARD NOT JUSTIFIED FOR STANDARD AGENT TURNS.** Retain single-card Topology D (`CPU CLAR-Plan + e150 LLM`). |
| **Round 6 Skeptical Audit (`REPRODUCTION-R7.md`)** | Round 6 `H_correct_novel` (`86/100`) used privileged task principles; `failure_triggered` (`+17/-0`) had zero harm **by construction** (`run_r6_suite.py:372–380` skipped Turn 2 on Turn-1 passes); meta-learning `0.5039` vs `0.5052` contradicted superiority | Round 7 eliminated zero-harm-by-construction and audited every baseline for information parity (`MUT-R7-21`). |

---

## 2. Section 33 Scientific Stop Conditions Honored

1. **Conventional hierarchical planning dominates on deterministic graphs ->** Adopted `goap_backward`/`htn` for deterministic stationary DAGs; reserve `clar_hierarchical` for contingent/stochastic/repaired workflows.
2. **Learned executive ties deterministic policy ->** Retained deterministic `failure_plus_prospective`; did not deploy unnecessary learned gate.
3. **Plan-level credit (`I_AB`) failed to lift backward-GOAP ->** Did NOT claim cooperative planning lift (`mean_coop_planner_gain = 0.0`).
4. **Actual Hermes CLI unavailable (`actual_hermes_cli_installed = false`) ->** Disclosed blocker explicitly as `HERMES_COMPATIBLE_LIVE_LLM_HARNESS` (`MUT-R7-24`).
5. **Concurrent dual-card accelerator workloads gave only `0.30%` end-to-end gain at `+29 W` ->** Retained simpler single-card **Topology D** (`CPU CLAR-Plan + e150 LLM`).
6. **Unconditional pre-task live briefing harmed Qwen3 4B (`3/6` vs `4/6`) ->** Rejected unconditional pre-task briefing injection; restricted briefings to post-interruption/failure/hazard contexts.
7. **Simple TF-IDF RAG matched CLAR-Plan on single-needle post-interruption recall ->** Reported tie transparently without overclaiming.

---

## 3. All 7 Pass-2 Independent Adversarial Audit Limitations (Preserved Verbatim from `AUDIT-R7.md`)

1. **`MEDIUM-L1` (Parametric Basis Family in `LearnedSCMModel`):** Domain-agnostic BIC-penalized stepwise discovery uses a candidate dictionary containing `tanh(S_j * A_k)` across all `(j, k)` pairs, matching the true simulator's activation family. Classified as sparse parametric dictionary identification rather than nonparametric function discovery.
2. **`MEDIUM-L2` (`R7-07` Backward-GOAP Cooperation Blind Spot):** `plan_goap_backward` scores `proc_B_verif` before `proc_A_diag` enters `chosen_set`, yielding `mean_coop_planner_gain = 0.0`.
3. **`MEDIUM-L3` (Integrated Benchmark Scope in `R7-08`/`R7-10`):**
   - `verified_complete` depends on discrete repair, proactive hazard gating, and VoI regime selection rather than continuous `wm_mae`, causing `H` to tie `G` on completion (`95%` vs `95%`) while cutting `wm_mae` substantially.
   - `C_llm_selective_rag` tests top-1 lexical TF-IDF under obsolete-term overlap (`"B_1_v1"`), not semantic or larger-$k$ RAG.
   - `R7-08`/`R7-10` token totals are analytical accounting formulas, whereas live `R7-09` runs on `e150` measure exact tokenizer counts.
4. **`LOW-L1` (Analytical Overlap Projections in `R7-HW`):** Single/dual kernels, CPU executive latency, and `tt-smi` power are measured live; Topologies A/B/C end-to-end times combine live measurements with verified `e150`/`e75`/`CPU` benchmark JSON LLM timings (`projection_type` explicitly tagged).
5. **`LOW-L2` (MCTS Naming):** `plan_mcts_procedures` performs stochastic rollout sampling rather than full tree-stored UCB1 expansion.
6. **Correlated Same-Model-Family Auditor Limitation:** Separate read-only context audit (`63b75786`) shares the same underlying LLM model family as the authoring agent; not independent human replication.
7. **External Hermes CLI Unavailable:** `actual_hermes_cli_installed = false`; all live integrations exercise `HERMES_COMPATIBLE_LIVE_LLM_HARNESS` natively on Grayskull `e150`.
8. **Live Long-Context Tokenization Saturation (Post-Confirm Observation):** In Section 23 live runs, Qwen3 tokenized hex-checksum telemetry lines at `~46` tok/line rather than the estimated `~18` tok/line, so the `4K`, `8K`, and `16K/32K/40K` tiers actually measured `10,693`, `21,299`, and `40,932` (cap-saturated) prompt tokens respectively (exact tokenizer counts reported verbatim in `LONG-CONTEXT-COMPARISON.md`).
