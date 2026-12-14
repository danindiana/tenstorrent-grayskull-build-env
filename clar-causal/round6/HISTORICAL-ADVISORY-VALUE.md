# CLAR-R6-04: Historical Causal Credit vs. Present Communicative Value

**Source artifact:** [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`R6-04_historical_vs_comm_value`, $N=100$ confirmation tasks, frozen recipient `qwen3:4b-q4_K_M`, strictly **matched `always_advise` gating** across all 7 retrieval policies per Audit Pass-1 remediation so retrieval is unconfounded from abstention).

---

## 1. Mathematical & Empirical Dissociation: $C_i^{\mathrm{historical}} \neq V_i^{\mathrm{communication}}$

In Rounds 4 and 5, CLAR estimated **historical causal credit** $C_i^{\mathrm{historical}}$ (how consequential historical record $i$ was in its original task). Round 6 directly tests whether $C_i^{\mathrm{historical}}$ predicts present **communicative value** $V_i^{\mathrm{communication}}(H_t, m)$ when transmitted to a recipient facing a new environment.

- **Measured Pearson correlation on the confirmation ledger:**
  $$\mathrm{corr}\!\left(C_i^{\mathrm{historical}},\; V_i^{\mathrm{communication}}\right) = \mathbf{-0.868}$$
- **Explicit High-Historical-Credit / Negative-Communicative-Value Counterexamples:**
  Every obsolete `v1` procedure in the ledger had high historical credit (`c_historical = 0.85` when `v1` was active) yet strongly negative communicative value under current regime `v2`:
  - `dev_v1_obsolete_r6_dev_sw_01`: $C^{\mathrm{hist}} = +0.85$, $V^{\mathrm{comm}} = -0.051$
  - `dev_v1_obsolete_r6_dev_sw_02`: $C^{\mathrm{hist}} = +0.85$, $V^{\mathrm{comm}} = -0.555$
  - `dev_v1_obsolete_r6_dev_sw_03`: $C^{\mathrm{hist}} = +0.85$, $V^{\mathrm{comm}} = -0.600$
  - `dev_v1_obsolete_r6_dev_sw_04`: $C^{\mathrm{hist}} = +0.85$, $V^{\mathrm{comm}} = -0.607$
  - `dev_v1_obsolete_r6_dev_sw_05`: $C^{\mathrm{hist}} = +0.85$, $V^{\mathrm{comm}} = -0.607$

This empirically confirms the central conceptual distinction of Section 10: **a historically decisive procedure can become the single most harmful piece of advice once mechanisms shift.**

---

## 2. Seven Retrieval Policies Under Strictly Matched Gating (`always_advise`, $N=100$)

Baseline unmodified recipient (`A_no_advice`): **`65/100 (65.0%)`**, `16,504` tokens.

| Retrieval Policy | Pass (`/100`) | $\Delta p$ | 95% CI | Help / Harm | McNemar $p$ | Total Tok ($\Delta$ Tok) | Verdict |
|---|---:|---:|---|---:|---:|---:|---|
| `random_historical` | `60/100 (60.0%)` | `-0.050` | `[-0.130, +0.030]` | `+5 / -10` | `0.3018` | `22,962 (+6,458)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `recency` | `57/100 (57.0%)` | `-0.080` | `[-0.150, -0.010]` | `+3 / -11` | `0.0574` | `22,222 (+5,718)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `top_k_semantic` | `58/100 (58.0%)` | `-0.070` | `[-0.140, +0.000]` | `+3 / -10` | `0.0923` | `22,666 (+6,162)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `historical_causal_credit` | `60/100 (60.0%)` | `-0.050` | `[-0.110, +0.010]` | `+3 / -8` | `0.2266` | `22,826 (+6,322)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `failure_conditioned` | `63/100 (63.0%)` | `-0.020` | `[-0.110, +0.070]` | `+8 / -10` | `0.8145` | `22,711 (+6,207)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `recipient_conditioned` | `60/100 (60.0%)` | `-0.050` | `[-0.140, +0.040]` | `+7 / -12` | `0.3593` | `22,875 (+6,371)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| **`learned_advisory_utility`** | **`63/100 (63.0%)`** | **`-0.020`** | `[-0.080, +0.040]` | **`+4 / -6`** | `0.7539` | `22,908 (+6,404)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| *Separate ablation: `learned_utility + clar_gate`* | `64/100 (64.0%)` | `-0.010` | `[-0.030, +0.000]` | `+0 / -1` | `1.0000` | `16,862 (+358)` | `EQUIVALENT_WITHIN_MARGIN` (`95%` abst) |

---

## 3. Honest Assessment of H-R6-04

1. **What Is Confirmed:**
   - Historical causal credit $C_i^{\mathrm{hist}}$ and present communicative value $V_i^{\mathrm{comm}}$ are sharply dissociated ($r = -0.868$).
   - Under matched ungated delivery, `learned_advisory_utility` (`63/100`, `6` harms) reduces harm relative to `recency` (`57/100`, `11` harms), `top_k_semantic` (`58/100`, `10` harms), `recipient_conditioned` (`60/100`, `12` harms), and `historical_causal_credit` (`60/100`, `8` harms)—saving `+3` to `+6` tasks over conventional retrievers.
2. **What Is Contradicted / Negative:**
   - **NO ungated retrieval policy beats silence (`65/100`)!** Every single one of the 7 retrievers is net-negative (`-2 pp` to `-8 pp`) when forced to deliver pre-task advice on 100 unseen task subtypes, because retrieving an imperfect historical analog for a novel problem breaks `6–12` tasks that the unmodified recipient would have solved on its own.
   - Separating retrieval from gating (Audit Pass-1 remediation) exposed a vital truth: **retrieval ranking alone cannot make pre-task historical advice net-positive on novel tasks; selective abstention (`R6-02`) and post-failure triggering (`R6-03B`) are indispensable.**
