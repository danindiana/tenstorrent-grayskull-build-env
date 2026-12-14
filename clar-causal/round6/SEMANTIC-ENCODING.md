# CLAR-R6-03A: Semantic Encoding & Compression of Identical Information

**Source artifact:** [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`R6-03_encoding_and_timing`, $N=25$ balanced confirmation tasks — 5 per family, baseline unmodified pass rate `12/25 = 48.0%`, `4,167` baseline tokens, frozen recipient `qwen3:4b-q4_K_M`).

---

## 1. Semantic Equivalence Audit (Zero Content Confounding)

Every candidate encoding $a_t = \mathcal{E}_f(K_t)$ was passed through [`encoders/semantic_encoders.py`](encoders/semantic_encoders.py) `audit_semantic_equivalence` before delivery to confirm that:
- All 10 formats encode the exact same underlying advisory content object $K_t$ (core rule, scope/precondition, and verified invariant).
- **Audit result:** **`25/25 (100%)`** tasks passed the semantic equivalence audit (`MUT-R6-08` verifies that mutating factual content fails the audit).
- Token budgets (`0, 16, 32, 64, 128, 256`) were measured using the actual tokenizer/audited token counter and checked for precondition preservation (`precondition_audit_pass_rate = 100.0%`).

---

## 2. Format Comparison Under Constant Factual Content ($N=25$)

| Communication Format | Pass (`/25`) | $\Delta p$ | 95% CI | Help / Harm | McNemar $p$ | Mean Adv Tok | Total Tok ($\Delta$ Tok) | Mean Lat (ms) | Passes / 1k Tok | Harm-Pen. Util |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| *Unmodified Baseline (`0` tok)* | `12/25 (48.0%)` | `+0.000` | `[+0.000, +0.000]` | `+0 / -0` | `1.0000` | `0.0` | `4,167 (+0)` | — | `2.88` | `+0.0000` |
| **`minimal_procedure`** *(Pareto winner)* | **`21/25 (84.0%)`** | **`+0.360`** | `[+0.200, +0.560]` | **`+9 / -0`** | **`0.0039`** | **`62.5`** | **`5,748 (+1,581)`** | `6,286.6` | **`3.65`** | **`+0.3474`** |
| `counterexample` | `21/25 (84.0%)` | `+0.360` | `[+0.200, +0.560]` | `+9 / -0` | `0.0039` | `95.7` | `6,580 (+2,413)` | `4,275.8` | `3.19` | `+0.3407` |
| `one_sentence` | `21/25 (84.0%)` | `+0.360` | `[+0.200, +0.560]` | `+9 / -0` | `0.0039` | `101.6` | `6,718 (+2,551)` | `4,030.0` | `3.13` | `+0.3396` |
| `action_with_rationale` | `21/25 (84.0%)` | `+0.360` | `[+0.200, +0.560]` | `+9 / -0` | `0.0039` | `118.1` | `7,127 (+2,960)` | `6,765.1` | `2.95` | `+0.3363` |
| `full_prose` | `21/25 (84.0%)` | `+0.360` | `[+0.200, +0.560]` | `+9 / -0` | `0.0039` | `121.5` | `7,229 (+3,062)` | `6,995.7` | `2.90` | `+0.3355` |
| `structured_evidence` | `21/25 (84.0%)` | `+0.360` | `[+0.120, +0.560]` | `+10 / -1` | `0.0117` | `109.1` | `6,899 (+2,732)` | `6,537.5` | `3.04` | `+0.2981` |
| `uncertainty_alternatives` | `20/25 (80.0%)` | `+0.320` | `[+0.160, +0.520]` | `+8 / -0` | `0.0078` | `121.6` | `7,215 (+3,048)` | `6,383.3` | `2.77` | `+0.2956` |
| `causal_statement` | `20/25 (80.0%)` | `+0.320` | `[+0.120, +0.520]` | `+9 / -1` | `0.0215` | `109.7` | `6,920 (+2,753)` | `5,421.8` | `2.89` | `+0.2580` |
| `evidence_only` | `19/25 (76.0%)` | `+0.280` | `[+0.120, +0.480]` | `+7 / -0` | `0.0156` | `75.3` | `6,051 (+1,884)` | `5,776.8` | `3.14` | `+0.2649` |
| `mathematical_notation` | `18/25 (72.0%)` | `+0.240` | `[+0.080, +0.400]` | `+6 / -0` | `0.0312` | `68.1` | `5,874 (+1,707)` | `3,673.9` | `3.06` | `+0.2263` |

---

## 3. Token-Budget Compression Frontier (`minimal_procedure`, $N=25$)

| Budget Cap | Measured Mean Adv Tok | Precondition Audit | Pass (`/25`) | $\Delta p$ | 95% CI | Help / Harm | McNemar $p$ | Total Tok ($\Delta$ Tok) | Passes / 1k Tok | Verdict |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `0` | `0.0` | `100.0%` | `12/25 (48.0%)` | `+0.000` | `[+0.000, +0.000]` | `+0 / -0` | `1.0000` | `4,167 (+0)` | `2.88` | `EQUIVALENT_WITHIN_MARGIN` |
| `16` | `22.7` | `100.0%` | `15/25 (60.0%)` | `+0.120` | `[-0.040, +0.280]` | `+4 / -1` | `0.3750` | `4,757 (+590)` | `3.15` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `32` | `37.4` | `100.0%` | `18/25 (72.0%)` | `+0.240` | `[+0.080, +0.400]` | `+6 / -0` | `0.0312` | `5,082 (+915)` | `3.54` | `SUPERIOR_SIGNIFICANT` |
| **`64`** *(Pareto knee)* | **`58.0`** | **`100.0%`** | **`21/25 (84.0%)`** | **`+0.360`** | **`[+0.200, +0.560]`** | **`+9 / -0`** | **`0.0039`** | **`5,621 (+1,454)`** | **`3.74`** | **`SUPERIOR_SIGNIFICANT`** |
| `128` | `62.5` | `100.0%` | `21/25 (84.0%)` | `+0.360` | `[+0.200, +0.560]` | `+9 / -0` | `0.0039` | `5,748 (+1,581)` | `3.65` | `SUPERIOR_SIGNIFICANT` |
| `256` | `62.5` | `100.0%` | `21/25 (84.0%)` | `+0.360` | `[+0.200, +0.560]` | `+9 / -0` | `0.0039` | `5,748 (+1,581)` | `3.65` | `SUPERIOR_SIGNIFICANT` |

*(Note: Measured mean advisory tokens at caps `16` and `32` are `22.7` and `37.4` because the mandatory contract envelope/precondition header is never truncated below precondition-preservation bounds.)*

---

## 4. Key Scientific Findings (H-R6-03)

1. **H-R6-03 (Semantic Communication Efficiency) is CONFIRMED:**
   - Holding underlying factual content identical (`25/25` audited), encoding format changes both **completion accuracy** (`72%` for `mathematical_notation` vs `84%` for `minimal_procedure`, `-12 pp` spread) and **harm rate** (`structured_evidence` and `causal_statement` each induce `1` harm, whereas `minimal_procedure`, `counterexample`, `one_sentence`, `action_with_rationale`, and `full_prose` induce `0` harms).
   - **`minimal_procedure` dominates the Pareto frontier:** it matches `full_prose`'s peak `21/25 (84.0%, +9/-0)` while reducing total overhead tokens by **48.4%** (`+1,581` vs `+3,062`) and mean advisory length by **48.6%** (`62.5` vs `121.5` tokens), yielding the highest `passes_per_1k_tokens = 3.65` and `harm_penalized_utility = +0.3474`.
   - Note an interesting validation-to-confirmation shift: on `val` ($N=10$), `mathematical_notation` scored `10/10`, but on the larger `confirm` split ($N=25$), `mathematical_notation` dropped to `18/25 (72.0%)`—illustrating why small-sample `val` screens must never substitute for untouched confirmation!
2. **Sharp Rate-Distortion Knee at ~64 Tokens:**
   - Accuracy climbs monotonically `48% (0) → 60% (16) → 72% (32) → 84% (64)` and then plateaus completely at `84%` for `128` and `256` tokens.
   - Aggressive truncation (`16` tokens) loses actionable specificity and induces `1` harm (`+4/-1`, nonsignificant $p=0.375$).
   - **Operational rule:** Encode advisory messages in `minimal_procedure` format capped at **`64` tokens** (`~58` measured tokens, `3.74` passes/1k tokens).
