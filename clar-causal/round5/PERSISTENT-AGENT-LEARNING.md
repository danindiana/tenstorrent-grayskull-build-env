# CLAR-Causal Round 5 — Persistent Multi-Task Agent Learning (`R5-10`)

> **Classification:** Confirmed Live-LLM Experimental Result / **Contradicted Hypothesis** (`qwen3:4b-q4_K_M`, 18-task chronological stream, **`H-R5-10: CONTRADICTED`**).

---

## 1. Matched-History Experimental Controls

To test whether a persistent agent advisor genuinely learns *how to learn* across a chronological task stream rather than merely accumulating history, `R5-10` evaluates 5 strictly controlled conditions starting from an **EMPTY initial ledger** on the 18-task confirmation stream:
1. `frozen_history`: Empty history, no updates (identical to `unmodified_llm`).
2. `growing_history`: Exact append-only ledger grows chronologically with fixed retrieval (`exact_ledger_advisor`).
3. `task_adapt`: Causal credit updates $\theta_t$ + ledger, `meta_frozen = True`.
4. `meta_adapt`: Causal credit $\theta_t$ + ledger + online meta-policy adaptation $\psi_t$.
5. `transplanted_meta`: `CLEAR_LEDGER + RESET_TASK_STATE + TRANSPLANT_META_STATE(learned_src_meta)` where `learned_src_meta` was meta-trained offline via leave-one-out replay on live `dev` traces (`credit_weight=0.55, similarity_weight=0.45, abstain_thresh=0.65, min_support=0.06`).

---

## 2. One-Shot Confirmation Results (`18`-Task Chronological Stream)

| Control Condition | Verified Passed | Completion % | Total Tokens | Advisor Prompt Tokens | Passes / 1k Tokens | Abstain % |
|---|---:|---:|---:|---:|---:|---:|
| **`frozen_history`** | **`10 / 18`** | **`55.6%`** | **`2,505`** | `0` | **`3.99`** | `100.0%` |
| `task_adapt` | `10 / 18` | `55.6%` | `2,580` | `+75` | `3.88` | `88.9%` |
| `transplanted_meta` | `10 / 18` | `55.6%` | `2,619` | `+114` | `3.82` | `83.3%` |
| `meta_adapt` | `9 / 18` | `50.0%` | `2,619` | `+113` | `3.44` | `83.3%` |
| `growing_history` | `9 / 18` | `50.0%` | `3,807` | `+1,322` | `2.36` | `5.6%` |

---

## 3. Honest Verdict on `H-R5-10`: `CONTRADICTED`

1. **Zero learning-to-learn advantage over `frozen_history`:** Starting from an empty ledger on an 18-task live stream with a frozen 4B LLM, **neither `meta_adapt` (`9/18`) nor `transplanted_meta` (`10/18`) outperformed `frozen_history` (`10/18`, `2,505` tokens)**.
2. **Protective value vs `growing_history` only:** `task_adapt` (`10/18`, `2,580` tok) and `transplanted_meta` (`10/18`, `2,619` tok) strictly outperformed naive `growing_history` (`9/18`, `3,807` tok, `+1,322` wasted advisor tokens) by abstaining on `83%–89%` of unseen tasks and filtering failed traces.
3. **Root Cause:** Without external verified corrective hints (removed per audit `CRITICAL-02`), a self-learning 4B LLM's own successful solutions rarely generalize via short text snippets to distinct subsequent bug/math variants, while failed attempts actively distract the 4B model if injected. Per Section 25 stop conditions, `H-R5-10` is **CONTRADICTED**.
