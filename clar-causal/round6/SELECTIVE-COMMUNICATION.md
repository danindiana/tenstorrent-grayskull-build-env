# CLAR-R6-02: Learning When to Remain Silent (Selective Communication)

**Source artifact:** [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`R6-02_selective_silence`, $N=100$ untouched confirmation tasks, frozen recipient `qwen3:4b-q4_K_M`).

---

## 1. Decision Problem & First-Class Silence

The null intervention $g_t = 0$ ($a_t = \varnothing$) is a first-class action governed by:
$$g_t \sim \pi_{\mathrm{advice}}(g \mid H_t, Q_t, B_t, m)$$
using strictly observable task/history features (zero access to hidden recipient logits, internal chain-of-thought, or evaluator answers; enforced by `MUT-R6-01..05`).

We evaluate all 11 preregistered gating policies from Section 7 plus the post-failure CLAR selective variant (`clar_selective_post_fail`) and the privileged `oracle_gate` upper bound on the exact same 100 confirmation tasks.

---

## 2. Untouched Confirmation Results (`R6-02`, $N=100$)

| Gating Policy | Timing Regime | Pass (`/100`) | $\Delta p$ | 95% CI (Task) | 95% CI (Cluster) | Help / Harm | McNemar $p$ | Advised | Abstain | Total Tok ($\Delta$ Tok) | Verdict |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|
| `never_advise` | None | `65/100 (65.0%)` | `+0.000` | `[+0.000, +0.000]` | `[+0.000, +0.000]` | `+0 / -0` | `1.0000` | `0` | `100.0%` | `16,504 (+0)` | `EQUIVALENT_WITHIN_MARGIN` |
| `always_advise` | Pre-task | `63/100 (63.0%)` | `-0.020` | `[-0.080, +0.040]` | `[-0.080, +0.040]` | `+4 / -6` | `0.7539` | `100` | `0.0%` | `22,908 (+6,404)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `periodic` | Pre-task (every 2nd) | `65/100 (65.0%)` | `+0.000` | `[-0.040, +0.040]` | `[-0.040, +0.040]` | `+2 / -2` | `1.0000` | `50` | `50.0%` | `19,737 (+3,233)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `uncertainty_triggered` | Pre-task | `63/100 (63.0%)` | `-0.020` | `[-0.080, +0.040]` | `[-0.080, +0.040]` | `+4 / -6` | `0.7539` | `100` | `0.0%` | `22,908 (+6,404)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `handwritten_selective` | Pre-task | `65/100 (65.0%)` | `+0.000` | `[-0.050, +0.050]` | `[-0.030, +0.030]` | `+3 / -3` | `1.0000` | `21` | `79.0%` | `17,911 (+1,407)` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `contextual_bandit` | Pre-task | `65/100 (65.0%)` | `+0.000` | `[-0.030, +0.030]` | `[-0.030, +0.030]` | `+1 / -1` | `1.0000` | `3` | `97.0%` | `16,692 (+188)` | `EQUIVALENT_WITHIN_MARGIN` |
| `cate_gate` | Pre-task | `67/100 (67.0%)` | `+0.020` | `[-0.020, +0.060]` | `[+0.000, +0.060]` | `+3 / -1` | `0.6250` | `18` | `82.0%` | `17,698 (+1,194)` | `INCONCLUSIVE_NONINFERIOR_DIRECTIONAL` |
| `clar_selective` | Pre-task | `64/100 (64.0%)` | `-0.010` | `[-0.030, +0.000]` | `[-0.030, +0.000]` | `+0 / -1` | `1.0000` | `5` | `95.0%` | `16,862 (+358)` | `EQUIVALENT_WITHIN_MARGIN` |
| `oracle_gate` *(privileged pre-task bound)* | Pre-task | `69/100 (69.0%)` | `+0.040` | `[+0.010, +0.080]` | `[+0.010, +0.070]` | `+4 / -0` | `0.1250` | `4` | `96.0%` | `16,796 (+292)` | `INCONCLUSIVE_NONINFERIOR_DIRECTIONAL` |
| **`failure_triggered`** | **Post-1st-fail** | **`82/100 (82.0%)`** | **`+0.170`** | **`[+0.100, +0.250]`** | **`[+0.150, +0.190]`** | **`+17 / -0`** | **`<0.0001`** | **`35`** | **`65.0%`** | `26,142 (+9,638)` | **`SUPERIOR_SIGNIFICANT`** |
| **`clar_selective_post_fail`** | **Post-1st-fail** | **`81/100 (81.0%)`** | **`+0.160`** | **`[+0.090, +0.230]`** | **`[+0.130, +0.190]`** | **`+16 / -0`** | **`<0.0001`** | **`33`** | **`67.0%`** | `25,558 (+9,054)` | **`SUPERIOR_SIGNIFICANT`** |
| **`repetition_triggered`** | **Post-2nd-fail** | **`91/100 (91.0%)`** | **`+0.260`** | **`[+0.170, +0.350]`** | **`[+0.190, +0.340]`** | **`+26 / -0`** | **`<0.0001`** | **`12`** | **`88.0%`** | `27,181 (+10,677)` | **`SUPERIOR_SIGNIFICANT`** |

---

## 3. Core Scientific Findings & Section 26 Stop Condition

1. **The Pre-Task Ceiling Is Severely Information-Limited:**
   - Even the **privileged `oracle_gate`** (which only fires pre-task when the deployable candidate advice actually flips a failing task to passing) reaches only `69/100 (+4/-0, 96% abstention)` on `dev`-retrieved historical candidates!
   - Why? Because when all `100` confirmation tasks are genuinely novel subtypes, pre-task retrieved candidates from a `25`-task history only help `4` tasks and break `6` tasks under `always_advise` (`63/100`).
   - Within that pre-task regime, **learned silence works as a safety filter**—`clar_selective` abstains `95%` of the time (`1` harm vs `6` for `always_advise`, `+358` tok vs `+6,404` tok), and `cate_gate` achieves `+3/-1` (`67/100`)—but **no pre-task deployable gate achieves statistically significant superiority over `never_advise` (`65/100`)**.

2. **Verified Execution Failure Is the Decisive Gating Signal:**
   - The moment gating conditions on an observable **external verifier failure** (`failure_triggered`), `p_harm` collapses identically to **`0.000`** (`0/65` baseline-passing tasks are ever touched!), while `17/35` failed tasks are rescued (**`82/100`**, $\Delta p = +0.170$, exact McNemar $p = 1.5 \times 10^{-5}$, family-clustered CI `[+0.150, +0.190]`).
   - `repetition_triggered` (which allows one unguided error-diagnostic retry before advising on persistent failure) reaches **`91/100` (`+26/-0`, `88%` abstention)**—note carefully that part of this `+26` gain comes from the extra retry with public error diagnostics, not solely from advisor text, and costs `+10,677` extra tokens.

3. **Section 26 Stop Condition Explicitly Triggered and Honored:**
   - Section 26 mandates: *"If a simple failure-triggered rule dominates learned communication, retain the simple rule."*
   - On untouched confirmation (`n=100`), simple **`failure_triggered` (`82/100`, `+17/-0`)** edges out learned **`clar_selective_post_fail` (`81/100`, `+16/-0`)** by 1 task while both achieve zero harm (`clar_selective_post_fail` saves `584` total tokens by abstaining on 2 unresolvable failures).
   - **Operational decision:** Retain the **simple failure-triggered post-failure gate** as the default operational policy, with `clar_selective_post_fail` documented as a near-equivalent lower-token option (`-584` tok) rather than claiming superiority of learned gating.
