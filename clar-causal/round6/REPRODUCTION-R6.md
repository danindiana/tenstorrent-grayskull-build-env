# CLAR-Causal Round 6 — Round 5 Reproduction & Verification (`REPRODUCTION-R6.md`)

> **Classification:** Original-Code Reproduction & Artifact Integrity Audit (`CLAR-R6-00`).
> **Methodological Note:** Per Section 2, rerunning existing Round 5 code is classified strictly as **`Original-code reproduction`**, NOT independent clean-room reproduction. All raw figures were verified directly against `clar-causal/round5/results/r5_suite_confirm.json`, `r5_08_resident_grayskull.json`, and `r5_00_r4_reproduction.json`.

---

## 1. Complete Verification of Round 5 Reported Claims Against Raw Artifacts

Every single reported Round 5 metric in the Round 6 mandate was verified verbatim against the untouched Round 5 JSON artifacts (`results/r6_00_reproduction.json`):

| Investigation | Mandate Reported Value | Raw R5 Artifact Value | Status |
|---|---:|---:|---|
| `R5-01`: $M_2 \to M_3$ without $M_0$ | `−0.5058` | `-0.5058` | **EXACT MATCH** |
| `R5-01`: $M_2 \to M_3$ with $M_0$ | `+1.0430` | `+1.0430` | **EXACT MATCH** |
| `R5-01`: Cooperative interaction $I$ | `+1.5488` | `+1.5488` | **EXACT MATCH** |
| `R5-01`: Cooperative interaction 95% CI | `[1.278, 1.834]` | `[1.2783, 1.8342]` | **EXACT MATCH** |
| `R5-02`: Historical seed `49012` original MAE | `1.9317` | `1.9317` | **EXACT MATCH** |
| `R5-02`: Catastrophic MAE failures (`>=0.35`) across 300 runs | `0` | `0` (`worst equal_norm = 0.1958`) | **EXACT MATCH** |
| `R5-02`: Ambiguous retrospective abstention | `98.8%` | `98.80%` | **EXACT MATCH** |
| `R5-03`: `CLAR-Minimal` MAE / compute | `0.5895` / `252K` FLOPs | `0.5895` (`184.1x` vs modular) | **EXACT MATCH** |
| `R5-03`: Modular neural / Classical-only MAE | `0.7466` / `1.0919` | `0.7466` / `1.0919` | **EXACT MATCH** |
| `R5-05`: Tuned frozen / CLAR-L3 / Bandit | `0.6098 (2.78x)` / `0.6108 (3.08x)` / `0.6166 (0.94x)` | `0.6098 (2.78x)` / `0.6108 (3.08x)` / `0.6166 (0.94x)` | **EXACT MATCH** |
| `R5-06`: Off-diag / Cross-dim rotated transfer | `+0.0105` / `+0.0208` | `+0.0105` / `+0.0208` | **EXACT MATCH** |
| `R5-09`: Live-LLM completions (`unmod`, `frozen`, `adapt`, `meta`) | `10/18`, `11/18`, `10/18`, `9/18` | `10/18`, `11/18`, `10/18`, `9/18` | **EXACT MATCH** |
| `R5-09`: Tokens (`frozen` vs `unmodified`) | `2746` vs `2505` | `2746` vs `2505` | **EXACT MATCH** |
| `R5-08`: Raw Grayskull speedup / strict FP64 / rerank | `4.80x` / `0.35x` / `88.3%` | `4.80x` / `0.35x` / `88.3%` | **EXACT MATCH** |

---

## 2. Live Reproduction & Inference Determinism Audit (`qwen3:4b-q4_K_M`)

We re-executed Round 5's live `R5-09` pipeline (`experiments/run_r6_00_reproduction.py`) on frozen local Ollama `qwen3:4b-q4_K_M` (`temperature=0.0`, `seed=42`, `/no_think`, `num_predict=96`), instrumenting `propose_advice()` **without altering behavior** to capture every exact injected advisory message:

1. **Inference Determinism:** Running `unmodified_llm` twice independently produced **`18/18` exact text identity** and **`18/18` exact pass identity**, and matched Round 5's stored confirmation JSON **`18/18`**.
2. **Bit-Exact Live Advisor Reproduction:** Every single Round 5 comparator reproduced to the exact pass count AND exact single advisor prompt token:

| Round 5 Mode | Reproduced Pass | Helped (`F->P`) | Harmed (`P->F`) | Net $\Delta p$ | Exact McNemar $p$ | Advisor Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `unmodified_llm` | `10 / 18` | `0` | `0` | `0.000` | `1.000` | `0` |
| `clar_frozen` | `11 / 18` | `2` | `1` | `+0.056` | **`1.000`** | `+261` |
| `handwritten_rule_advisor` | `11 / 18` | `3` | `2` | `+0.056` | **`1.000`** | `+936` |
| `clar_minimal_adaptive` | `10 / 18` | `2` | `2` | `0.000` | **`1.000`** | `+299` |
| `exact_ledger_advisor` | `8 / 18` | `1` | `3` | `-0.111` | `0.625` | `+1600` |
| `semantic_rag_advisor` | `8 / 18` | `1` | `3` | `-0.111` | `0.625` | `+1564` |

3. **Original-Code Numerical Reruns (5 seeds `[59001..59005]`):**
   - `R5-01` cooperation: $T_{M_2 \to M_3 \mid \varnothing} = -0.2252$, $T_{M_2 \to M_3 \mid M_0} = +1.1156$, synergy $I = +1.3408$.
   - `R5-03` `CLAR-Minimal`: `0.6479` MAE vs `modular_neural` (`0.7654`), `classical_only` (`1.1422`), `reservoir_hybrid` (`1.4777`), `r3_proxy_reservoir_96` (`1.6609`).

---

## 3. Direct Answers to All 10 Section-4 Diagnostic Questions

1. **How frozen CLAR generated recommendations:** Ranked prior `dev` + online passing traces via `score = 0.35 * jaccard + 0.65 * max(0, lift) * (0.25 + jaccard)` with `min_support_score=0.12`, `abstain_uncertainty_thresh=0.55`, injecting raw prior verified output strings (`VERIFIED_RULE(id): Verified output '...' passed`).
2. **How adaptive CLAR changed state:** `update_learning_state()` looked at the last 6 dispositions; whenever it abstained on all 6 while failure rate exceeded `0.35`, it lowered `min_support_score` (`-0.03`) and raised `abstain_uncertainty_thresh` (`+0.08`)!
3. **Timing of advice:** Strictly **before Turn-1 reasoning** (`PRE_TASK` prefix `[ADVISOR NOTE]: ...`), never after failed actions.
4. **Prompt structure / context length:** Prepended `[ADVISOR NOTE]: <text>\n\n` directly in front of `tk.prompt`, expanding context by `+38` to `+139` tokens.
5. **Could the model reject advice?** Only implicitly through token generation; the prompt gave no explicit instruction to verify preconditions or reject mismatched notes.
6. **Paired trajectories:** Yes, identical frozen prompts & deterministic decoding (`18/18` bit-exact repeat match).
7. **Independent verification:** Yes, deterministic allow-listed Python/NumPy sandbox + regex protocol token verifier outside the advisor.
8. **Actual Hermes vs local harness:** Strictly a **Hermes-compatible local live-LLM harness** (`hermes/live_hermes_agent.py`); no external `hermes` CLI binary is installed in this environment.
9. **Did adaptive variants accumulate misleading history?** **Yes — catastrophically via opposite-polarity verified answers!** Even *correct* past answers (`cfm_math_01 -> NON_IDENTIFIABLE_ABSTAIN`) became actively misleading when injected without preconditions into opposite-polarity tasks (`cfm_math_04 -> IDENTIFIABLE_BACKDOOR`).
10. **Does `11/18` vs `10/18` reflect consistent paired improvement or noise?** **Noise / non-causal perturbation!** Exact McNemar $p = 1.000$ (`2 helped, 1 harmed`), and forensic message inspection proves even the 2 helped tasks were NOT clean causal knowledge transfer (`ROUND5-FAILURE-ANALYSIS.md`).
