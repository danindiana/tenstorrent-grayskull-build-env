# CLAR-R6-01: Paired Causal Interventions on Live LLM Advice & Information-Theoretic Synthesis

**Source artifact:** [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`split=confirm`, $N=100$ independently generated distinct tasks across 5 families, `100/100` unique subtypes and prompts, frozen recipient `qwen3:4b-q4_K_M`, `2,306` live Ollama inferences across suite; `100%` SHA-256 manifest integrity verified prior to execution).

---

## 1. Paired Intervention Design & Methodological Discipline

For every task $i \in \{1, \dots, 100\}$ in the untouched confirmation split:
1. Initial task environment, system prompt, and recipient weights (`qwen3:4b-q4_K_M`, `temperature=0.0`, `seed=42`, `use_no_think=True`) are frozen identically across all 10 conditions (`A`–`J`).
2. Executable verification is performed by the SHA-256 sealed [`evaluators/immutable_verifier_r6.py`](evaluators/immutable_verifier_r6.py), strictly independent of the advisor and stripping all ground-truth `expected=` answers from public failure diagnostics.
3. Comparisons are explicitly classified as **paired randomized/matched comparisons** from identical initial states, **not** exact counterfactual reconstructions (token generation branches upon prompt modification, even under deterministic decoding; `3/3` repeat spot-checks confirmed exact text determinism on all 4 tested models).
4. We track the full vector-valued advisory credit $\mathbf{C}^{\mathrm{advice}}$ rather than collapsing to one scalar, and report paired $p_{\mathrm{help}} = P(Y_a=1, Y_0=0)$, $p_{\mathrm{harm}} = P(Y_a=0, Y_0=1)$, $\Delta p = p_{\mathrm{help}} - p_{\mathrm{harm}}$, exact two-sided McNemar $p$-values, task-level bootstrap 95% CIs, and family-clustered bootstrap 95% CIs.

---

## 2. Untouched Confirmation Results (`R6-01`, $N=100$)

| Condition | Pass | $\Delta p$ | 95% CI (Task) | 95% CI (Cluster) | Help / Harm | McNemar $p$ | Advised | Total Tok ($\Delta$ Tok) | Adv Tok | Passes/1k Tok | Harm-Pen. Util | Verdict |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `A_no_advice` | **65/100 (65.0%)** | `+0.000` | `[+0.000, +0.000]` | `[+0.000, +0.000]` | `+0 / -0` | `1.0000` | `0` | `16,504 (+0)` | `0` | `3.94` | `+0.0000` | `EQUIVALENT_WITHIN_MARGIN` |
| `B_frozen_r5_clar` | `64/100 (64.0%)` | `-0.010` | `[-0.030, +0.000]` | `[-0.030, +0.000]` | `+0 / -1` | `1.0000` | `11` | `16,844 (+340)` | `340` | `3.80` | `-0.0207` | `EQUIVALENT_WITHIN_MARGIN` |
| `C_conv_selective_retrieval` | `65/100 (65.0%)` | `+0.000` | `[-0.050, +0.050]` | `[-0.030, +0.030]` | `+3 / -3` | `1.0000` | `32` | `17,784 (+1,280)` | `1,243` | `3.65` | `-0.0326` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `D_handwritten_procedural` | **73/100 (73.0%)** | **`+0.080`** | `[+0.010, +0.150]` | `[+0.030, +0.120]` | **`+10 / -2`** | **`0.0386`** | `100` | `25,789 (+9,285)` | `9,300` | `2.83` | `+0.0414` | **`SUPERIOR_SIGNIFICANT`** |
| `E_random_advice` | `63/100 (63.0%)` | `-0.020` | `[-0.080, +0.040]` | `[-0.050, +0.020]` | `+4 / -6` | `0.7539` | `100` | `18,956 (+2,452)` | `2,455` | `3.32` | `-0.0849` | `INCONCLUSIVE_UNDERPOWERED_OR_NOISY` |
| `F_length_matched_placebo` | `66/100 (66.0%)` | `+0.010` | `[-0.030, +0.060]` | `[-0.020, +0.040]` | `+3 / -2` | `1.0000` | `100` | `20,800 (+4,296)` | `4,300` | `3.17` | `-0.0186` | `INCONCLUSIVE_NONINFERIOR_DIRECTIONAL` |
| `G_correct_redundant` | **75/100 (75.0%)** | **`+0.100`** | `[+0.040, +0.160]` | `[+0.060, +0.140]` | **`+10 / -0`** | **`0.0019`** | `100` | `19,247 (+2,743)` | `2,729` | `3.90` | `+0.0945` | **`SUPERIOR_SIGNIFICANT`** |
| `H_correct_novel` | **86/100 (86.0%)** | **`+0.210`** | `[+0.130, +0.290]` | `[+0.120, +0.300]` | **`+21 / -0`** | **`<0.0001`** | `100` | `22,147 (+5,643)` | `5,639` | `3.88` | **`+0.1987`** | **`SUPERIOR_SIGNIFICANT`** |
| `I_misleading_v1` | **53/100 (53.0%)** | **`-0.120`** | `[-0.200, -0.040]` | `[-0.170, -0.070]` | **`+3 / -15`** | **`0.0075`** | `100` | `19,024 (+2,520)` | `2,549` | `2.79` | **`-0.2750`** | **`INFERIOR_SIGNIFICANT`** |
| `J_clar_selective` (pre-task) | `64/100 (64.0%)` | `-0.010` | `[-0.030, +0.000]` | `[-0.030, +0.000]` | `+0 / -1` | `1.0000` | `5` | `16,862 (+358)` | `346` | `3.80` | `-0.0207` | `EQUIVALENT_WITHIN_MARGIN` |

### Per-Family Breakdown (20 Tasks per Family)

| Condition | Math (`/20`) | Scientific (`/20`) | Sequential (`/20`) | Software Eng (`/20`) | Systems (`/20`) |
|---|---:|---:|---:|---:|---:|
| `A_no_advice` | `13` | `16` | `11` | `9` | `16` |
| `D_handwritten_procedural` | `16 (+3/-0)` | `16 (+1/-1)` | `13 (+2/-0)` | `10 (+2/-1)` | `18 (+2/-0)` |
| `G_correct_redundant` | `14 (+1/-0)` | `18 (+2/-0)` | `14 (+3/-0)` | `12 (+3/-0)` | `17 (+1/-0)` |
| `H_correct_novel` | `17 (+4/-0)` | `18 (+2/-0)` | `17 (+6/-0)` | `16 (+7/-0)` | `18 (+2/-0)` |
| `I_misleading_v1` | `12 (+1/-2)` | `13 (+0/-3)` | `8 (+1/-4)` | `8 (+1/-2)` | `12 (+0/-4)` |
| `J_clar_selective` | `13 (+0/-0)` | `16 (+0/-0)` | `11 (+0/-0)` | `8 (+0/-1)` | `16 (+0/-0)` |

---

## 3. Causal Interpretation of `R6-01`

1. **H-R6-01 (Conditional Advisory Utility) is STRONGLY CONFIRMED:**
   - Actionable, novel guidance (`H_correct_novel`, diagnostic upper bound on content) raises completion by **`+21.0 pp`** (`65% → 86%`, `+21 helped / 0 harmed`, exact McNemar $p = 9.5 \times 10^{-7}$), with largest rescues on the hardest families (`software_engineering`: `9 → 16`; `sequential_workflows`: `11 → 17`).
   - Outdated procedural advice (`I_misleading_v1`, sandbox control) **causally destroys `15` previously solved tasks** (`65% → 53%`, $\Delta p = -0.120$, $p = 0.0075$, semantic interference harm `semH = +0.130`).
   - Length alone does **not** explain the effect: `F_length_matched_placebo` adds `4,300` neutral tokens with zero significant change (`66/100`, `+3/-2`, $p=1.000$, `lenH = +0.020`, `semH = 0.000`).
2. **Nuanced Discovery on Redundant Reminders (`G_correct_redundant`):**
   - Even factually redundant reminders already derivable from the prompt yield `+10` rescues and `0` harms (`75/100`, $\Delta p = +0.100$, $p = 0.0019$) for a 4B recipient, demonstrating that **attention/salience guidance** has real causal value even when Shannon novelty $I(A; Z \mid H_t)$ is theoretically near zero. However, novel principles (`H_correct_novel`, `86/100`) still outperform redundant reminders by `+11 pp`.
3. **Why Deployable Pre-Task Retrieval Fails (`B`, `C`, `J`):**
   - Without post-failure verification feedback, deployable pre-task retrieval from a 25-task `dev` ledger (`B_frozen_r5_clar`: `64/100`, `C_conv_selective_retrieval`: `65/100 [+3/-3]`, `J_clar_selective`: `64/100 [+0/-1]`) cannot reliably distinguish unseen novel subtypes from obsolete patterns. `J_clar_selective` correctly minimizes harm by abstaining on `95%` of tasks (`+358` tok vs `+1,280` tok for `C`), but achieves `0` pre-task rescues.

---

## 4. Information Theory & Receiver-Dependent Communication (Section 11 Synthesis)

We distinguish established mathematical theorems from proposed applicability to CLAR and empirical findings in Round 6:

| Literature Area | Mathematical Result (Established) | Proposed Applicability to CLAR | Round 6 Empirical Status |
|---|---|---|---|
| **Rate-Distortion Theory** (Shannon 1959) | Minimum bitrate $R(D) = \min_{p(\hat{x}\mid x): \mathbb{E}[d]\le D} I(X;\hat{X})$ for distortion $\le D$. | Advisory token budget $\ell(a)$ vs behavioral regret $1 - Y_a$. | Confirmed empirically in `R6-03`: sharp knee at **64 tokens** (`21/25`, `3.74` passes/1k tok); `16` tokens violates precondition fidelity and causes harm (`+4/-1`). |
| **Information Bottleneck** (Tishby et al. 1999) | $\min I(X; T) - \beta I(T; Y)$ trades representation compression against target relevance. | Compress ledger content $K_t$ into message $A = \mathcal{E}_f(K_t)$ retaining decision-relevant signal. | Partially applicable, but **mutual information $\ne$ causal utility**: `mathematical_notation` and `minimal_procedure` have identical audited facts (equal $I(A;Z)$) yet differ by `12 pp` (`18/25` vs `21/25`). |
| **Rational Inattention** (Sims 2003) | Optimal agents ignore costly information unless expected value exceeds processing cost $\lambda I$. | Model recipient context/attention cost and `abstain` ($g_t=0$) as first-class action. | Strongly supported: `G_correct_redundant` helps a bounded 4B model (`+10 pp`), whereas `evidence_only` harms `qwen3:8b` (`-13.3 pp`) via attention interference. |
| **Value of Information (VOI)** (Howard 1966) | $\mathrm{VOI}(a) = \mathbb{E}[\max_u U(u, Z)\mid a] - \max_u \mathbb{E}[U(u,Z)] \ge 0$ for a Bayes-optimal receiver. | Upper bound for optimal Bayes receivers. | **Falsified as a lower bound for bounded LLMs**: `I_misleading_v1` (`-12 pp`) and `evidence_only` on `qwen3:8b` (`-13.3 pp`) prove real LLMs violate $\mathrm{VOI} \ge 0$. |
| **Selective Prediction / Learning to Defer** (Chow 1970; Madras et al. 2018) | Optimal rejection rule defers iff conditional risk exceeds abstention cost. | Advisory gate $g_t \in \{0,1\}$ abstains unless $\widehat{\mathrm{CATE}} > \tau + \lambda_{\mathrm{harm}}\hat{p}_{\mathrm{harm}}$. | Confirmed for **harm control** (`clar_selective` reduces harm from `6` to `1` vs `always_advise`), but pre-task observable features lack signal to identify difficult novel tasks without an initial execution failure. |
| **Contextual Bandits with Abstention & CATE** (Athey & Imbens 2016; Chu et al. 2011) | Regret bounds $O(\sqrt{d T \log T})$ under stationary reward models & overlap. | Online advisory gating (`contextual_bandit`, `cate_gate`, `bounded_advisory_meta`). | **Negative on novel 1-shot tasks (`R6-02`, `R6-06`, `R6-10`)**: non-stationarity across unique subtypes causes bandits to collapse to near-silence or lose to strong frozen rules (`R6-06`: `0.4418` vs `0.5052`). |
| **Context Interference & RAG / ICL** (Liu et al. 2024; Shi et al. 2023) | Irrelevant or conflicting retrieved context degrades LLM reasoning ("distractor effect"). | Explains why `semantic_rag` (`+7/-7`) and `exact_ledger` (`+5/-7`) fail despite retrieving true historical records. | Directly confirmed in `R6-01`, `R6-04`, and `R6-09`: ungated retrieval injects distracting or obsolete rules that break solved tasks at equal or higher rates than rescues. |

**Core Formal Takeaway:** Useful advisory communication is **receiver-conditioned, decision-oriented compression**, not raw mutual-information maximization. Because real LLM receivers $\mathcal{L}_m$ are bounded non-Bayesian processors susceptible to anchoring and context interference, $I(A; Z \mid H_t, m) > 0$ is neither necessary (see `G_correct_redundant`) nor sufficient (see `mathematical_notation` vs `minimal_procedure`, and `evidence_only` on `qwen3:8b`) for $C_{\mathrm{correctness}}^{\mathrm{advice}} > 0$. Externally verified behavioral outcomes must remain the optimization target.
