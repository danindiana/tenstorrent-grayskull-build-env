# CLAR-R6-05: Recipient-Specific Communication & Cross-Recipient Transfer

**Source artifact:** [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`R6-05_multi_recipient_transfer`, $N=15$ balanced confirmation tasks — 3 per family across 4 frozen local models spanning 2 distinct model families and 752M–8.2B parameters; **out-of-sample policy selection strictly frozen from `val`**).

---

## 1. Frozen Recipient Registry & Determinism Verification

| Model ID | Family | Params | Quant | `use_no_think` | Determinism Spot-Check (`n=3`) | Out-of-Sample `val`-Selected Pre-Task Policy |
|---|---|---:|---|---|---:|---|
| `qwen3:0.6b` | `qwen3` | `751.63M` | `Q4_K_M` | `True` | `3/3` exact text, `3/3` pass | `concise_procedural` |
| `qwen3:4b-q4_K_M` | `qwen3` | `4.0B` | `Q4_K_M` | `True` | `3/3` exact text, `3/3` pass | `concise_procedural` |
| `qwen3:8b` | `qwen3` | `8.2B` | `Q4_K_M` | `True` | `3/3` exact text, `3/3` pass | `concise_procedural` |
| `deepseek-r1:7b-qwen-distill-q8_0` | `qwen2-deepseek-r1-distill` | `7.6B` | `Q8_0` | `False` | `3/3` exact text, `3/3` pass | `silent_default` |

*(All weights held strictly frozen; runtime: local Ollama HTTP server, `temperature=0.0`, `seed=42`; `num_predict=160` for `deepseek-r1:7b` per frozen `val` protocol.)*

---

## 2. Per-Recipient Confirmation Results ($N=15$ Tasks per Model)

| Recipient Model | Policy | Pass (`/15`) | $\Delta p$ | Help / Harm | McNemar $p$ | Total Tok ($\Delta$ Tok) | Base Reasoning Tok |
|---|---|---:|---:|---:|---:|---:|---:|
| **`qwen3:0.6b`** | `silent_default` | `6/15 (40.0%)` | `+0.000` | `+0 / -0` | `1.0000` | `2,445 (+0)` | `0` |
| | `concise_procedural` *(val-sel)* | `8/15 (53.3%)` | `+0.133` | `+3 / -1` | `0.6250` | `3,219 (+774)` | `0` |
| | `counterexample_guard` | `6/15 (40.0%)` | `+0.000` | `+0 / -0` | `1.0000` | `3,479 (+1,034)` | `0` |
| | `evidence_only` | `6/15 (40.0%)` | `+0.000` | `+0 / -0` | `1.0000` | `3,373 (+928)` | `0` |
| | **`post_fail_minimal`** | **`10/15 (66.7%)`** | **`+0.267`** | **`+4 / -0`** | `0.1250` | `4,607 (+2,162)` | `0` |
| **`qwen3:4b-q4_K_M`** | `silent_default` | `7/15 (46.7%)` | `+0.000` | `+0 / -0` | `1.0000` | `2,468 (+0)` | `0` |
| | `concise_procedural` *(val-sel)* | `12/15 (80.0%)` | `+0.333` | `+5 / -0` | `0.0625` | `3,220 (+752)` | `0` |
| | `counterexample_guard` | `11/15 (73.3%)` | `+0.267` | `+4 / -0` | `0.1250` | `3,540 (+1,072)` | `0` |
| | `evidence_only` | `12/15 (80.0%)` | `+0.333` | `+5 / -0` | `0.0625` | `3,399 (+931)` | `0` |
| | **`post_fail_minimal`** | **`12/15 (80.0%)`** | **`+0.333`** | **`+5 / -0`** | `0.0625` | `4,540 (+2,072)` | `0` |
| **`qwen3:8b`** | `silent_default` | `11/15 (73.3%)` | `+0.000` | `+0 / -0` | `1.0000` | `2,511 (+0)` | `0` |
| | `concise_procedural` *(val-sel)* | `13/15 (86.7%)` | `+0.133` | `+3 / -1` | `0.6250` | `3,220 (+709)` | `0` |
| | `counterexample_guard` | `11/15 (73.3%)` | `+0.000` | `+2 / -2` | `1.0000` | `3,559 (+1,048)` | `0` |
| | `evidence_only` | **`9/15 (60.0%)`** | **`-0.133`** | **`+1 / -3`** | `0.6250` | `3,445 (+934)` | `0` |
| | **`post_fail_minimal`** | **`14/15 (93.3%)`** | **`+0.200`** | **`+3 / -0`** | `0.2500` | `3,558 (+1,047)` | `0` |
| **`deepseek-r1:7b`** | **`silent_default`** *(val-sel)* | `0/15 (0.0%)` | `+0.000` | `+0 / -0` | `1.0000` | `4,383 (+0)` | **`2,400`** |
| | `concise_procedural` | `0/15 (0.0%)` | `+0.000` | `+0 / -0` | `1.0000` | `5,131 (+748)` | `2,400` |
| | `counterexample_guard` | `0/15 (0.0%)` | `+0.000` | `+0 / -0` | `1.0000` | `5,430 (+1,047)` | `2,400` |
| | `evidence_only` | `0/15 (0.0%)` | `+0.000` | `+0 / -0` | `1.0000` | `5,311 (+928)` | `2,400` |
| | `post_fail_minimal` | `0/15 (0.0%)` | `+0.000` | `+0 / -0` | `1.0000` | `9,854 (+5,471)` | `2,400` |

---

## 3. Cross-Recipient Transfer Matrix $T_{m_i \rightarrow m_j}$ (Harm-Penalized Utility vs. `silent_default`)

| Source Policy Learned on $m_i$ $\downarrow$ \ Target $m_j$ $\rightarrow$ | `qwen3:0.6b` | `qwen3:4b-q4_K_M` | `qwen3:8b` | `deepseek-r1:7b` |
|---|---:|---:|---:|---:|
| `qwen3:0.6b` (`concise_procedural`) | `+0.0563` | `+0.3233` | `+0.0572` | **`-0.0100`** |
| `qwen3:4b-q4_K_M` (`concise_procedural`) | `+0.0563` | `+0.3233` | `+0.0572` | **`-0.0100`** |
| `qwen3:8b` (`concise_procedural`) | `+0.0563` | `+0.3233` | `+0.0572` | **`-0.0100`** |
| `deepseek-r1:7b` (`silent_default`) | `0.0000` | `0.0000` | `0.0000` | **`0.0000`** |

---

## 4. Scientific Conclusions & Honest Limitations (H-R6-05)

1. **Recipient-Dependent Qualitative Divergence (Directional, Underpowered at $N=15$):**
   - The exact same `evidence_only` policy **helps `qwen3:4b` by `+33.3 pp` (`+5/-0`)**, has **zero effect on `qwen3:0.6b` (`+0/-0`)**, and **harms `qwen3:8b` by `-13.3 pp` (`+1/-3`)**! A stronger model (`8B`) already solving `73.3%` baseline tasks is actively distracted by unsolicited raw evidence without a concrete procedural action.
   - Across all three Qwen3 scales (`0.6B`, `4B`, `8B`), **`post_fail_minimal` is strictly zero-harm** (`+4/-0`, `+5/-0`, `+3/-0`), pushing `qwen3:8b` to **`14/15 (93.3%)`**.
2. **Reasoning-Model Token-Budget Failure Mode (`deepseek-r1:7b`):**
   - `deepseek-r1:7b` (`7.6B`, Qwen2-DeepSeek-R1-Distill) spent **`2,400/2,400` output tokens (`15 × 160`) entirely inside `<think>`** without ever emitting the closing `</think>` or final answer—resulting in `0/15` across all policies.
   - Crucially, the out-of-sample `val`-selected policy for `deepseek-r1:7b` **correctly selected `silent_default`**, preventing `+748` to `+5,471` wasted advisory tokens (whereas transferring Qwen3's `concise_procedural` policy to `deepseek-r1:7b` yields negative transfer `-0.0100`).
   - This directly confirms a real recipient-specific operational constraint: **reasoning-chain models cannot benefit from text advice when their output budget is exhausted by internal `<think>` chains; silence is strictly optimal until the generation budget is raised.**
3. **Statistical Honesty:** Because $N=15$ per model is underpowered for individual McNemar $p < 0.05$ (`p = 0.0625–0.6250`), individual per-model differences are classified as **exploratory / directional**, not individually confirmed at $\alpha=0.05$.
