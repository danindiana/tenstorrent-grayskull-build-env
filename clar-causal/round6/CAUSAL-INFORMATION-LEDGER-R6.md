# CLAR-Causal Round 6 — Causal Information Ledger & Provenance Boundaries (`CAUSAL-INFORMATION-LEDGER-R6.md`)

## 1. Exact Append-Only Ledger Architecture

Every interaction across Round 6 is recorded in an exact, immutable append-only ledger $\mathcal E_t$ separating **four distinct record classes**:
1. `EVENT` — Task arrival, environment observations, tool diagnostics (strictly pre-outcome).
2. `ADVICE_INTERVENTION` — Full 17-field `StructuredAdvice`, delivered `EncodedMessage`, timing point $\tau_t$, policy propensity $e(a_t \mid H_t)$, exact tokenizer length $\ell(a_t)$, and `abstain_flag`.
3. `RECIPIENT_ACTION` — Frozen recipient response text, exact Ollama API `prompt_eval_count`, `eval_count`, observable reasoning token count (from `<think>...</think>` when present), and wall-clock latency `ms`.
4. `VERIFIED_OUTCOME` — Output of the cryptographically sealed independent verifier (`passed`, diagnostic trace, safety status, verification digest).

---

## 2. Strict Information-Access Matrix (Audited by `MUT-R6-01..24`)

| Data Element | Available to Advisor at Decision Point $\tau_t$? | Available to Online Policy Update After Verification? | Available to Evaluator Only? | Enforcing Mutation Test |
|---|---|---|---|---|
| Current task prompt & observable prior turns $H_t$ | **YES** | **YES** | **YES** | Baseline |
| Prior verified episodes in $\mathcal E_{<t}$ | **YES** (filtered by split & isolation ops) | **YES** | **YES** | `MUT-R6-14, 15` |
| Observable error trace after a failed attempt (when $\tau_t = \text{POST\_FIRST\_FAIL}$) | **YES** (strictly after Turn-1 failure is actually executed & billed!) | **YES** | **YES** | `MUT-R6-01, 17` |
| Future task outcome $Y_t$ | **NO** | **YES** (realized arm only) | **YES** | `MUT-R6-01` |
| Counterfactual unmodified outcome $Y_0$ when $a_t \neq \varnothing$ | **NO** | **NO** (deployable learner sees bandit feedback only!) | **YES** (paired eval harness only) | `MUT-R6-02, 16` |
| Hidden evaluator reference solution / expected token | **NO** | **NO** | **YES** | `MUT-R6-03` |
| Oracle task-family ground-truth label | **NO** | **NO** | **YES** | `MUT-R6-09` |
| Confirmation tasks before protocol freeze | **NO** | **NO** | **NO** (locked by `seed_guard_r6.py`) | `MUT-R6-24` |

---

## 3. Retrospective Re-Valuation Protocol

Because the exact append-only ledger preserves all historical records without lossy compression:
- An observation recorded at episode $i$ does **not** need its future communicative value $V_i^{\mathrm{comm}}$ to be known at time $i$.
- Whenever an advisory intervention citing historical record $i$ results in verified failure or harm, `retrieval/advisory_retrieval.py` recalculates $V_i^{\mathrm{comm}}$ (e.g., penalizing opposite-polarity or precondition-violating retrievals) while leaving the historical record's original $C_i^{\mathrm{historical}}$ intact — preserving the exact separation between historical causal credit and present communicative value (`CR6-01` vs `CR6-05`).
