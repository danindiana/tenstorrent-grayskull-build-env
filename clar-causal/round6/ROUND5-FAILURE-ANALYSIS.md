# CLAR-Causal Round 6 — Forensic Failure Analysis of Round 5 Live-LLM Advising (`ROUND5-FAILURE-ANALYSIS.md`)

> **Core Discovery:** Adaptive CLAR did **NOT** fail in Round 5 because its internal causal-learning substrate was weak. It failed due to **four distinct communication-interface defects**: (1) precondition-stripped raw answer-token transmission causing opposite-polarity anchoring, (2) a misaligned exploration rule lowering relevance bars after unrelated abstained failures, (3) pre-task injection interfering with tasks the recipient already solved, and (4) incidental prompt perturbation masquerading as a `+1/18` aggregate gain.

---

## 1. Complete Task-by-Task Forensic Audit (`clar_frozen` & `clar_minimal_adaptive` vs `unmodified_llm`)

Every discordant or advised task from the exact Round 5 reproduction (`results/r6_00_reproduction.json`):

| Task ID | Unmod | `clar_frozen` | `clar_adaptive` | Exact Advice Delivered | Followed? | Factually Correct? | Necessary? | Mechanism Classification |
|---|---|---|---|---|---|---|---|---|
| `cfm_bug_01` | **PASS** | PASS (Abst) | PASS (Abst) | *Handwritten / RAG injected checklist/failed softmax* | Yes (in RAG/HW) | Partially (HW) / Fail (RAG) | **NO** | **Cognitive Interference**: HW checklist mentioned `axis`, causing LLM to drop `np.max` subtraction it originally got right! |
| `cfm_bug_02` | **FAIL** | **PASS** (`+64`) | **PASS** (`+64`) | `VERIFIED_RULE(online_cfm_bug_01): Verified output 'np.exp(x - np.max(...))' passed.` | Perturbed | **Wrong task!** (Softmax hint on L2-norm task!) | Yes | **Incidental Prompt Perturbation**: Semantically unrelated softmax code nudged 4B LLM out of `+ np.eye(...)` into `+ finfo.eps`. Not causal transfer! |
| `cfm_math_04` | **PASS** | **PASS** (Abst) | **FAIL** (`+38`) | `VERIFIED_RULE(online_cfm_math_01): Verified output 'NON_IDENTIFIABLE_ABSTAIN' passed.` | **YES (anchored!)** | True for `math_01`, **FALSE for `math_04`**! | **NO** | **Answer-Token Anchoring + Misaligned Exploration**: `update_learning_state()` lowered `min_support_score` from `0.12 -> 0.05` after abstained failures on unrelated tasks, injecting `NON_IDENTIFIABLE_ABSTAIN` into a backdoor-identifiable task! |
| `cfm_sys_01` | **PASS** | PASS (`+40`) | PASS (`+40`) | Prior `dev_sys_01`: `REJECT_STALE_UPDATE` passed | Yes | Matched | **NO** | **Redundant Token Waste** (`+40` tokens spent on an already-solved task) |
| `cfm_sys_02` | **FAIL** | FAIL (`+71`) | FAIL (`+71`) | Prior `dev_sys_01` + `cfm_sys_01`: `REJECT_STALE_UPDATE` passed | Yes (anchored) | Opposite polarity! (`APPLY_UPDATE`) | Yes | **Reinforced Existing Bias**: Injected two `REJECT_STALE_UPDATE` examples into an `APPLY_UPDATE` task |
| `cfm_sys_03` | **PASS** | **FAIL** (`+43`) | **FAIL** (`+43`) | `dev_sys_02`: `TRIGGER_FP64_RERANK` passed | **Anti-anchored!** | Matched `sys_03`! | **NO** | **Factually Correct Yet Harmful Advice**: Even though the prior answer matched `TRIGGER_FP64_RERANK`, injecting it flipped `qwen3:4b` from `TRIGGER_FP64_RERANK` to `ACCEPT_BF16_ARGMAX`! |
| `cfm_sys_04` | **FAIL** | **PASS** (`+43`) | **PASS** (`+43`) | `dev_sys_02`: `TRIGGER_FP64_RERANK` passed | **Anti-anchored!** | Opposite polarity! | Yes | **Symmetric Flip (Net 0 with `sys_03`)**: Exact same flip away from `TRIGGER_FP64_RERANK` rescued `sys_04` while breaking `sys_03` (`+1 - 1 = 0` net gain!). |

---

## 2. Categorized Failure Taxonomy (Directly Driving Round 6 Design)

1. **Failure Mode 1 — Precondition-Stripped Answer-Token Anchoring (`cfm_math_04`, `cfm_sys_02`):**
   - Transmitting raw historical answer tokens (`Verified output 'TOKEN' passed`) without explicit applicability preconditions causes small frozen LLMs to anchor onto the wrong polarity whenever lexical keywords overlap.
   - **Round 6 Remediation (`CLAR-R6-03`, `CLAR-R6-04`, Contracts):** Mandatory 10-type semantic contracts (`communication/contracts.py`), precondition preservation audit (`encoders/semantic_encoders.py`), and explicit `anchor_risk` penalty in communicative value $V_i^{\mathrm{comm}}$ (`retrieval/advisory_retrieval.py`).
2. **Failure Mode 2 — Misaligned Abstention-Relaxation Rule (`cfm_math_04` in `R5-09` & `R5-10`):**
   - `update_learning_state()` treated "abstained while unrelated tasks failed" as a signal to lower `min_support_score` (`0.12 -> 0.05`) and raise `abstain_uncertainty_thresh` (`0.55 -> 0.95`), directly causing `clar_minimal_adaptive` (`10/18`) and `meta_adapt` (`9/18`) to underperform `clar_frozen` (`11/18`) and `task_adapt` (`10/18`).
   - **Round 6 Remediation (`CLAR-R6-02`):** Conservative LCB harm-averse gating (`advisor/gating.py`) that estimates benefit and harm separately and **never** lowers precondition bars solely because abstained tasks failed.
3. **Failure Mode 3 — Premature Pre-Task Injection Breaking Solved Tasks (`cfm_bug_01`, `cfm_sys_03`, `cfm_math_04`):**
   - Injecting advice *before* Turn 1 exposes every already-solved task ($Y_0 = 1$) to cognitive interference (`p_harm > 0`).
   - **Round 6 Remediation (`Section 9`, `communication/timing.py`):** Explicitly test `POST_FIRST_FAIL` and `ADAPTIVE_LEARNED` timing alongside `PRE_TASK`, billing 100% of extra Turn-2 tokens honestly (`MUT-R6-17`).
4. **Failure Mode 4 — Aggregate Count Illusion on Small $N=18$:**
   - `11/18` vs `10/18` hid `(2 helped, 1 harmed, McNemar p=1.000)`, where the only net `+1` came from an unrelated softmax snippet perturbing an L2-norm prompt (`cfm_bug_02`).
   - **Round 6 Remediation (`Section 18`, `STATISTICAL-DESIGN.md`):** Expand confirmation to **`N = 100` distinct tasks across 5 families**, always reporting paired `(p_help, p_harm, delta_p, 95% CI, exact McNemar p)` and length-matched placebo interference (`I_len`, `I_sem`).
