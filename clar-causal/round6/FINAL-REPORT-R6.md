# CLAR-Causal Round 6 Final Report
## Causal Communication, Advisory Credit, and Heterogeneous Intelligence Augmentation

**Protocol & Integrity Status:**
- Frozen protocol: [`protocols/protocol_r6_confirm.json`](protocols/protocol_r6_confirm.json) | Implementation manifest (`17` modules, `100%` SHA-256 verified): [`protocols/implementation_manifest_r6.json`](protocols/implementation_manifest_r6.json)
- Automated verification: `35/35` passing (`pytest -q tests/ mutation-tests/ regression-corpus/`, including all 24 mandatory semantic mutation tests `MUT-R6-01..24`)
- Separate-context adversarial audit: **`PASS_WITH_LIMITATIONS`** ([`AUDIT-R6.md`](AUDIT-R6.md); all 8 disclosed limitations preserved in [`COUNTEREVIDENCE-R6.md`](COUNTEREVIDENCE-R6.md))
- Primary confirmation data: [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`N=100` unique untouched tasks across 5 families, `2,306` live LLM calls, `13,639.0s`) and [`results/r6_07_behavioral_fidelity_confirm.json`](results/r6_07_behavioral_fidelity_confirm.json) (live Grayskull `e150`/`e75` vs idle CPU FP32/FP64, fresh seeds `69021..69025`).

---

## 1. Executive Synthesis

Round 6 shifted the CLAR research program from internal credit-learning reservoirs to the **causal interface between heterogeneous intelligences**: learning *when, what, and how* a persistent computational system can communicate with an independently trained language model so that externally verified performance actually improves.

Across 100 untouched confirmation tasks spanning 5 task families, 4 frozen recipient models, 2 non-FastICA cooperation benchmarks, compute-matched meta-learning, and live Tenstorrent Grayskull `e150`/`e75` hardware runs, **five decisive truths emerged:**

1. **Communication Is a High-Leverage, Two-Edged Causal Intervention:** On `qwen3:4b-q4_K_M` (`65/100` unmodified baseline), accurate novel guidance (`H_correct_novel`) lifts verified completion to **`86/100 (+21/-0, p < 10^{-4})`**, whereas outdated procedural guidance (`I_misleading_v1`) destroys 15 solved tasks (**`53/100, +3/-15, p = 0.0075`**) and length-matched neutral text (`F`) does nothing (`66/100, p = 1.0`).
2. **External Verification Failure—Not Pre-Task Similarity—Is the Decisive Gating Lever:** Every ungated historical retriever (`R6-04`) and every pre-task deployable learned gate (`R6-02`) failed to beat silence (`65/100`) on 100 genuinely novel tasks; even the privileged pre-task `oracle_gate` reached only `69/100`. Conditioning communication on an observable verifier failure (`POST_FIRST_FAIL`) eliminated harm completely (`0/65` regressions) and drove completion to **`82/100 (+17/-0, p < 10^{-4})`** for simple **`failure_triggered`** and **`81/100 (+16/-0)`** for **`clar_selective_post_fail`**. Per Section 26, we **retain the simple failure-triggered rule as the operational default**.
3. **Encoding, Compression, and Timing Matter Independently of Factual Content:** Holding facts `100%` semantically equivalent (`25/25` audited), `minimal_procedure` matched `full_prose` (`21/25 = 84%`) with **48.4% fewer overhead tokens**, with a sharp rate-distortion knee at **`64` tokens** (`3.74` passes/1k tok). Timing shifted outcomes for the exact same message from `17/25` (`PRE_DECISION`) and `19/25 (+10/-3)` (`POST_FIRST_OBS`) to **`24/25 (96%, +12/-0, p = 0.0005)`** (`POST_FIRST_FAIL` and `ADAPTIVE_LEARNED`), while `RECIPIENT_REQUESTED` triggered **`0/25`** requests.
4. **Adaptive Pre-Task Learning and Compute-Matched Meta-Learning Remain Contradicted:** On 100 novel chronological tasks (`R6-10`), online pre-task adaptive controls collapsed to `95%` abstention (`64/100`) and lost to frozen controls (`68/100`); in `R6-06B` (strictly matched `54,400 == 54,400` ops), bounded meta-learning (`0.5039`) again failed to beat strong tuned frozen policies (`0.5052`) despite achieving the lowest harm (`0.0050`).
5. **Behavioral Numerical Fidelity Unlocks Practical Grayskull Speedup for Class C Only:** Replacing strict FP64 argmax equality with external decision regret (`R6-07`) restores **`2.15×–3.82×`** end-to-end speedup over idle AVX-512 CPU FP32 at $D \ge 2048$ (`e75`: `2.32×` at `32 W`, `104.1 mJ/op`; `e150`: `3.82×` at `50 W`) with external regret `0.0120–0.0141 ≤ 0.015` and `99.8%–100%` top-5 recall. Small dims ($D \le 1024$), Class B mixed reranking (`0.21×–0.42×`), and Class A verification (`0/131` disagreements) strictly remain on CPU.

---

## 2. Explicit Answers to All 20 Section 27 Research Questions

Every answer is tagged with its exact epistemic classification from the Section 27 8-way taxonomy:
`[Mathematical result | Independently reproduced result | Original-code reproduction | Confirmed experimental result | Exploratory result | Contradicted hypothesis | Non-identifiable quantity | Unresolved question]`.

1. **Why did adaptive CLAR fail to outperform frozen CLAR in Round 5?**
   - **Classification:** `Original-code reproduction` + `Confirmed experimental result` ([`REPRODUCTION-R6.md`](REPRODUCTION-R6.md), [`ROUND5-FAILURE-ANALYSIS.md`](ROUND5-FAILURE-ANALYSIS.md)).
   - **Answer:** Bit-exact Round 5 reproduction (`18/18` identical outputs) revealed four concrete causes: (i) raw verified answer strings injected without scope preconditions caused opposite-polarity anchoring (`cfm_math_04`); (ii) `update_learning_state()` lowered `min_support_score` after unrelated abstained failures; (iii) `clar_frozen`'s `11/18` vs `10/18` (`+2/-1`, McNemar $p=1.000$) depended on an incidental perturbation (`cfm_bug_02`) and symmetric anti-anchoring (`cfm_sys_03`/`04`), not reliable causal transfer; and (iv) pre-task historical retrieval cannot reliably identify novel unseen failure modes without post-failure diagnostics.

2. **Under what conditions does advice causally improve recipient performance?**
   - **Classification:** `Confirmed experimental result` ([`CAUSAL-COMMUNICATION.md`](CAUSAL-COMMUNICATION.md), [`SELECTIVE-COMMUNICATION.md`](SELECTIVE-COMMUNICATION.md)).
   - **Answer:** When advice supplies valid, precondition-preserving procedural principles (`H_correct_novel`: `+21/-0`, $p<10^{-4}$; `D_handwritten_procedural`: `+10/-2`, $p=0.0386$) OR is gated strictly after an observable external verification failure (`failure_triggered`: `82/100`, `+17/-0`, $p<10^{-4}$; `clar_selective_post_fail`: `81/100`, `+16/-0`, $p<10^{-4}$), and when the recipient has adequate output token budget to act on the advice (`R6-05`).

3. **Under what conditions does correct advice harm performance?**
   - **Classification:** `Confirmed experimental result` + `Exploratory result` ([`COMMUNICATION-TIMING.md`](COMMUNICATION-TIMING.md), [`RECIPIENT-ADAPTATION.md`](RECIPIENT-ADAPTATION.md)).
   - **Answer:** Even factually correct statements harm verified completion when: (i) injected mid-stream before checking whether the recipient's own draft already works (`POST_FIRST_OBS`: `3/25` harmed); (ii) formatted as raw `evidence_only` for a strong model already solving most tasks (`qwen3:8b`: `73.3% → 60.0%`, `+1/-3`, exploratory at $N=15$); (iii) over-compressed to `16` tokens so preconditions/clarity degrade (`+4/-1`); (iv) retrieved from an obsolete mechanism (`v1` $\to$ `v2`: `I_misleading_v1`, `15/100` harmed, $p=0.0075$; `semantic_rag`, `7/100` harmed); or (v) delivered to a budget-truncated reasoning model (`deepseek-r1:7b`, wasting `+748..+5,471` tokens for zero gain).

4. **Can CLAR learn when to remain silent?**
   - **Classification:** `Confirmed experimental result` (harm suppression) + `Contradicted hypothesis` (dominance over simple failure-triggered rule) ([`SELECTIVE-COMMUNICATION.md`](SELECTIVE-COMMUNICATION.md)).
   - **Answer:** CLAR *can* learn to stay silent to prevent harm: pre-task `clar_selective` abstained on `95%` of tasks (`1` harm vs `6` for `always_advise`, `+358` vs `+6,404` tokens), and `val`-selected `silent_default` protected `deepseek-r1:7b`. However, on `100` novel confirmation tasks, simple **`failure_triggered` (`82/100`, `+17/-0`)** slightly beat learned `clar_selective_post_fail` (`81/100`, `+16/-0`) and dominated all pre-task learned gates (`64–67/100`). Per Section 26, the simple failure-triggered rule is retained as default.

5. **Which communication formats preserve useful semantic content?**
   - **Classification:** `Confirmed experimental result` ([`SEMANTIC-ENCODING.md`](SEMANTIC-ENCODING.md)).
   - **Answer:** Under `25/25` audited semantic equivalence, **`minimal_procedure`** is Pareto-dominant: `21/25 (84.0%, +9/-0, p=0.0039)` at `62.5` mean advisory tokens (`3.65` passes/1k tok), matching `full_prose` (`121.5` tok) while cutting total overhead tokens by `48.4%`. `counterexample` (`95.7` tok) and `one_sentence` (`101.6` tok) tie on accuracy (`21/25, 0` harms), while `mathematical_notation` (`18/25 = 72%`) and `evidence_only` (`19/25 = 76%`) lose `8–12 pp` on `qwen3:4b`.

6. **How much advisory information is actually necessary?**
   - **Classification:** `Confirmed experimental result` ([`SEMANTIC-ENCODING.md`](SEMANTIC-ENCODING.md)).
   - **Answer:** Approximately **`64` tokens** (`58.0` measured tokens in `minimal_procedure` format). Accuracy rises `48% (0) → 60% (16) → 72% (32) → 84% (64)` and plateaus completely at `128` and `256` tokens, making `64` tokens the sharp rate-distortion knee (`3.74` passes/1k tok).

7. **When should information be communicated?**
   - **Classification:** `Confirmed experimental result` ([`COMMUNICATION-TIMING.md`](COMMUNICATION-TIMING.md)).
   - **Answer:** **After an observable external verification failure (`POST_FIRST_FAIL`: `24/25 = 96%, +12/-0, p=0.0005`)** or via **`ADAPTIVE_LEARNED`** combining high-confidence pre-task gating with post-failure fallback (`24/25 = 96%, +12/-0`, cutting overhead tokens `34.5%` vs `POST_FIRST_FAIL` when candidate quality is high). Never rely on `RECIPIENT_REQUESTED` (`0/25` requests) or unconditional two-pass `PRE_DECISION`/`VERIFICATION` (`17–19/25` at `4×` overhead).

8. **Does advisory utility differ between recipient models?**
   - **Classification:** `Exploratory result` (directionally consistent, underpowered at $N=15$ per model) ([`RECIPIENT-ADAPTATION.md`](RECIPIENT-ADAPTATION.md)).
   - **Answer:** Yes directionally: `evidence_only` helped `qwen3:4b` (`+33.3 pp`), had zero effect on `qwen3:0.6b`, and harmed `qwen3:8b` (`-13.3 pp`); `post_fail_minimal` raised all three Qwen3 scales cleanly with zero harm (`0.6b`: `66.7%`; `4b`: `80.0%`; `8b`: `93.3%`), whereas `deepseek-r1:7b` (`0/15`) derived zero benefit under a `160`-token generation budget because all tokens went into `<think>`.

9. **Can communication policies transfer between recipients?**
   - **Classification:** `Exploratory result` ([`RECIPIENT-ADAPTATION.md`](RECIPIENT-ADAPTATION.md)).
   - **Answer:** Within the Qwen3 family (`0.6B` $\leftrightarrow$ `4B` $\leftrightarrow$ `8B`), `concise_procedural` and `post_fail_minimal` transferred positively (`+0.056` to `+0.323` harm-penalized utility). Cross-family transfer from Qwen3 to reasoning-budget-constrained `deepseek-r1:7b` was **negative (`-0.010`)**, showing transfer fails across incompatible decoding regimes unless gated by recipient-conditioned silence.

10. **Can historical causal credit predict present communicative value?**
    - **Classification:** `Confirmed experimental result` (dissociation) + `Contradicted hypothesis` (ungated retrieval gain) ([`HISTORICAL-ADVISORY-VALUE.md`](HISTORICAL-ADVISORY-VALUE.md)).
    - **Answer:** **No.** Historical causal credit $C_i^{\mathrm{hist}}$ and present communicative value $V_i^{\mathrm{comm}}$ correlated at **`r = -0.868`** because high-credit obsolete `v1` records (`C_hist = +0.85`) became strongly harmful (`V_comm = -0.051..-0.607`). While `learned_advisory_utility` reduced ungated harm relative to `recency`/`semantic`/`historical_causal_credit`, all 7 ungated retrievers still lost to silence (`57–63/100` vs `65/100`).

11. **Does higher-order cooperation generalize beyond the original mechanism?**
    - **Classification:** `Confirmed experimental result` (synthetic-numerical benchmarks; zero FastICA) ([`COOPERATIVE-INTERACTIONS-R6.md`](COOPERATIVE-INTERACTIONS-R6.md)).
    - **Answer:** **Yes.** Both non-FastICA mechanisms confirmed statistically significant sign-flipping synergy across `20` untouched seeds: Mechanism A (Retrieval + Regime Alignment: `-0.3178 → +0.0544`, $I_{\mathrm{synergy}} = +0.3722$ `[+0.349, +0.395]`, beating shuffled enabler by `+0.2790`) and Mechanism B (Preconditioned Nonlinear Residual: `-0.1796 → +1.2398`, $I_{\mathrm{synergy}} = +1.4194$ `[+1.365, +1.481]`).

12. **Can bounded meta-learning improve communication under matched budgets?**
    - **Classification:** `Contradicted hypothesis` ([`BOUNDED-META-LEARNING.md`](BOUNDED-META-LEARNING.md)).
    - **Answer:** **No** on aggregate utility. Under strictly matched `54,400 == 54,400` total lifecycle ops (`20` seeds), `bounded_advisory_meta` (`0.5039`) beat online bandits (`+0.020..+0.062`) and achieved the lowest harm (`p_harm = 0.0050` vs `0.0125`), but lost to `strong_tuned_frozen` (`0.5052`, diff `-0.0013`, 95% CI `[-0.0121, +0.0106]`) and barely exceeded zero-meta-cost `frozen_default` (`0.5036` at `16,000` ops).

13. **Does numerical disagreement translate into meaningful behavioral regret?**
    - **Classification:** `Confirmed experimental result` ([`BEHAVIORAL-NUMERICAL-FIDELITY.md`](BEHAVIORAL-NUMERICAL-FIDELITY.md)).
    - **Answer:** **Not proportionally.** On live Grayskull `e150`/`e75` at $D=2048/3072$, `13.28%–17.50%` argmax disagreements produced only **`0.0120–0.0141`** external decision regret ($\le 0.015$ preregistered tolerance) because flips clustered on near-tied top candidates (`99.84%–100.0%` top-1-in-top-5 recall).

14. **Which computations benefit from Tenstorrent execution?**
    - **Classification:** `Confirmed experimental result` ([`BEHAVIORAL-NUMERICAL-FIDELITY.md`](BEHAVIORAL-NUMERICAL-FIDELITY.md)).
    - **Answer:** **Large ($D \ge 2048$) Class C approximate candidate generation** (`e150`: `2.15×–3.82×` vs idle CPU FP32; `e75`: `2.32×` at `32 W`, `104.1 mJ/op`) and **native LLM prefill / batched decode** (as independently demonstrated by our companion `grayskull-e75-qwen3` `v0.1.0`/`v0.2.0` engines: `19×–37×` vs CPU Ollama). Small dimensions ($D \le 1024$: `0.40×–0.70×`), Class B mixed reranking (`0.21×–0.42×`), and Class A exact verification (`0/131` disagreements) strictly stay on CPU.

15. **Does CLAR improve an actual Hermes agent?**
    - **Classification:** `Unresolved question` (external Hermes CLI absent) + `Confirmed experimental result` (detachable Hermes-compatible live-LLM harness) ([`HERMES-INTEGRATION-R6.md`](HERMES-INTEGRATION-R6.md), [`HERMES-BENCHMARKS-R6.md`](HERMES-BENCHMARKS-R6.md)).
    - **Answer:** Actual external `hermes` CLI is not installed on this workstation (`actual_hermes_cli_installed = false`), so production Hermes augmentation remains unresolved. On the detachable `HERMES_COMPATIBLE_LIVE_LLM_HARNESS` (`100` untouched tasks), post-failure advisory integration lifts verified completion from `65/100` to **`82/100` (`failure_triggered`)** and **`81/100` (`clar_selective_post_fail`, `+16/-0`, $p<10^{-4}$)** with zero tool privileges and zero harm.

16. **Does adaptive communication improve upon frozen advice?**
    - **Classification:** `Contradicted hypothesis` (pre-task streams) + `Confirmed experimental result` (post-failure efficiency tie) ([`PERSISTENT-ADVISORY-LEARNING.md`](PERSISTENT-ADVISORY-LEARNING.md), [`SELECTIVE-COMMUNICATION.md`](SELECTIVE-COMMUNICATION.md)).
    - **Answer:** On 100 novel pre-task chronological tasks (`R6-10`), adaptive communication (`64/100`) **underperformed** frozen controls (`68/100`) by collapsing to `95%` abstention. In post-failure mode (`R6-02`), adaptive/learned `clar_selective_post_fail` (`81/100`, `25,558` tok) essentially tied simple frozen `failure_triggered` (`82/100`, `26,142` tok).

17. **Can communication-policy improvement be separated from memory accumulation?**
    - **Classification:** `Mathematical result` (experimental identifiability design) + `Confirmed experimental result` (null lift under separation) ([`PERSISTENT-ADVISORY-LEARNING.md`](PERSISTENT-ADVISORY-LEARNING.md)).
    - **Answer:** Yes methodologically: matching seed libraries across Controls `A`–`E` and adding `A_fresh` vs `F_transferred_comm_fresh_history` cleanly disentangled history growth from policy adaptation (`MUT-R6-14`, `MUT-R6-15`). Empirically on `100` unique subtypes, **neither** growing history (`B == A == 68/100`; `E == D == 64/100`) **nor** history-free policy transfer (`F == A_fresh == 65/100`) produced lift. *(Individual latent counterfactual outcomes $Y_0, Y_a$ remain a `Non-identifiable quantity` in online single-trajectory deployment without randomized exploration.)*

18. **Does the advisor become more useful across genuinely novel tasks?**
    - **Classification:** `Contradicted hypothesis` ([`PERSISTENT-ADVISORY-LEARNING.md`](PERSISTENT-ADVISORY-LEARNING.md)).
    - **Answer:** **No** under pre-task 1-shot online adaptation (`R6-10`: `64/100` vs `65/100` unmodified baseline). Across truly novel subtypes without recurring failure-repair structure, safe bandit-only feedback drives the advisor toward silence (`95%–99%` abstention).

19. **Which findings survive independent review and untouched confirmation?**
    - **Classification:** `Confirmed experimental result` ([`AUDIT-R6.md`](AUDIT-R6.md), [`RESULTS-R6.md`](RESULTS-R6.md)).
    - **Answer:** After fixing all 23 Pass-1 Audit findings and earning Pass-2 `PASS_WITH_LIMITATIONS`, the surviving confirmed findings on untouched confirmation are: (1) conditional causal impact of advice (`H_correct_novel` `+21 pp` vs `I_misleading_v1` `-12 pp` vs `F_placebo` `+1 pp`); (2) superiority & zero-harm safety of post-failure intervention (`82/100` / `81/100` vs `65/100` baseline & `65/100` `semantic_rag`); (3) Pareto optimality of `minimal_procedure` at `64` tokens (`-48.4%` tokens, `3.74` passes/1k tok) and failure of `RECIPIENT_REQUESTED` (`0/25`); (4) strong dissociation $r=-0.868$ between $C^{\mathrm{hist}}$ and $V^{\mathrm{comm}}$; (5) two non-FastICA higher-order cooperation mechanisms; and (6) Class C Grayskull behavioral fidelity (`2.15×–3.82×` vs CPU FP32 at $D \ge 2048$ with regret $\le 0.015$).

20. **Is continued neural or neuromorphic development scientifically justified?**
    - **Classification:** `Confirmed experimental result` (negative for complex neuromorphic/meta-learning reservoirs; positive only for narrow minimal interfaces) + `Unresolved question` (future post-failure repair learning).
    - **Answer:** **Continued biologically inspired neuromorphic reservoir or general recursive meta-learning development is NOT scientifically justified** given Rounds 4–6: minimal analytical/failure-triggered interfaces decisively beat elaborate adaptive/meta-learning controllers at a fraction of the compute and harm. What *is* justified is **narrow, contract-enforced, post-failure causal repair interfaces** paired with fast native accelerator inference.

---

## 3. Updated Future Testing Methodology (Grayskull `e75`/`e150` Native Inference Policy)

Running `2,306` live CPU-only Ollama calls in Round 6 required **`3h 47m 19s`** (with `deepseek-r1:7b` averaging ~50s/call on CPU). Having now independently operationalized native `ttnn` engines for `qwen3:0.6b`, `qwen3:4b-q4_K_M`, and `deepseek-r1:7b-qwen-distill-q8_0` on Tenstorrent Grayskull `e75` (and replicating onto `e150`), **future testing methodology (Round 7+ and non-frozen benchmarks) is formally updated as follows:**

1. **Default Away from CPU Inference:** Route all supported models (`qwen3:0.6b`, `qwen3:4b-q4_K_M`, `deepseek-r1:7b`, and future `ttnn` ports) to our **standalone native `ttnn` OpenAI-compatible (`/v1/chat/completions`) server** running on Grayskull `e75`/`e150` (`19×–37×` faster prefill & batched decode at `35–37 W`). Ollama is **not** a required runtime; direct HuggingFace `safetensors` (`BF16`/`FP16`) loading into `ttnn` is preferred alongside optional GGUF blobs to avoid double-quantization loss.
2. **Single-Process Server Serialization (UMD Safety):** Because Tenstorrent UMD maps both PCI devices `[0, 1]` per process, run **one persistent server process** per benchmark session (rather than spawning concurrent `ttnn` subprocesses) and batch independent prompts (`B=8..32`) to saturate Tensix throughput.
3. **Restrict CPU Execution Strictly to:** (i) exact CPU FP64/FP32 numerical reference baselines (`R6-07` / parity audits), (ii) Class A exact verification & small dense ops ($D \le 1024$), and (iii) model families not yet ported to `ttnn` (e.g., `qwen3:8b`).
4. **Statistical Power Enabled by Hardware Speedup:** With `20–37×` faster local batched inference on Grayskull `e75`/`e150`, Round 7 can expand multi-recipient evaluations (`R6-05`) from $N=15$ to **$N \ge 100$ tasks per recipient** and increase reasoning-model generation caps (`num_predict=512–1024` for `deepseek-r1:7b`) cleanly within minutes rather than hours.
