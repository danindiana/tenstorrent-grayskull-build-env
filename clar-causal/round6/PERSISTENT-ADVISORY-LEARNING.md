# CLAR-R6-10: Persistent Advisory Learning Across Chronological Novel Tasks

**Source artifact:** [`results/r6_suite_confirm.json`](results/r6_suite_confirm.json) (`R6-10_persistent_learning`, $N=100$ chronological confirmation tasks with `100/100` unique subtypes, `all_controls_matched_seed_library = true`, strictly online observable deployment feedback only — zero counterfactual oracle access per `MUT-R6-16`).

---

## 1. Strictly Matched Disentanglement Controls (Knowledge vs. Policy Learning)

Per Section 19 and Audit Pass-1 remediation (which required matched initial seed libraries across Controls `A`–`E` and a matched empty-history baseline `A_fresh` for Control `F`), we compare all 8 chronological controls over the identical 100-task stream:

| Control | Initial History | History Grows? | Comm Policy Adapts? | Pass (`/100`) | $\Delta p$ | 95% CI | Help / Harm | McNemar $p$ | Advised | Abstain | Total Tok ($\Delta$ Tok) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `A_frozen_advisor_fixed_history` | Matched `dev` | No | No | **`68/100 (68.0%)`** | `+0.030` | `[-0.010, +0.070]` | `+4 / -1` | `0.3750` | `16` | `84.0%` | `17,641 (+1,137)` |
| `B_frozen_advisor_growing_history` | Matched `dev` | Yes | No | **`68/100 (68.0%)`** | `+0.030` | `[-0.010, +0.070]` | `+4 / -1` | `0.3750` | `16` | `84.0%` | `17,641 (+1,137)` |
| `C_adaptive_retrieval_frozen_comm` | Matched `dev` | Yes | Retrieval only | `64/100 (64.0%)` | `-0.010` | `[-0.030, +0.000]` | `+0 / -1` | `1.0000` | `9` | `91.0%` | `17,141 (+637)` |
| `D_adaptive_comm_matched_history` | Matched `dev` | No | Yes | `64/100 (64.0%)` | `-0.010` | `[-0.030, +0.000]` | `+0 / -1` | `1.0000` | `5` | `95.0%` | `16,862 (+358)` |
| `E_adaptive_comm_growing_history` | Matched `dev` | Yes | Yes | `64/100 (64.0%)` | `-0.010` | `[-0.030, +0.000]` | `+0 / -1` | `1.0000` | `5` | `95.0%` | `16,862 (+358)` |
| `A_fresh_frozen_empty_history` | **Empty** | Yes | No | `65/100 (65.0%)` | `+0.000` | `[+0.000, +0.000]` | `+0 / -0` | `1.0000` | `2` | `98.0%` | `16,624 (+120)` |
| `F_transferred_comm_fresh_history` | **Empty** | Yes | Transferred $\pi$ | `65/100 (65.0%)` | `+0.000` | `[+0.000, +0.000]` | `+0 / -0` | `1.0000` | `1` | `99.0%` | `16,562 (+58)` |
| `G_contextual_bandit` | Matched `dev` | Yes | Online LinUCB | `65/100 (65.0%)` | `+0.000` | `[-0.030, +0.030]` | `+1 / -1` | `1.0000` | `3` | `97.0%` | `16,692 (+188)` |

---

## 2. Honest Scientific Conclusion: H-R6-10 Is CONTRADICTED

**Hypothesis H-R6-10 (Persistent Advisory Learning Improves Communication Across Genuinely Novel Tasks) is CONTRADICTED on pre-task chronological streams:**

1. **Online Pre-Task Adaptation Performed Worse Than Frozen Controls (`-4` tasks):**
   - Frozen Controls `A` and `B` (`68/100`, `+4/-1`, `16` advised) outperformed all three adaptive CLAR variants (`C`, `D`, `E` — all `64/100`, `+0/-1`, `5–9` advised) and the online contextual bandit (`G` — `65/100`, `+1/-1`, `3` advised).
   - **Mechanism of failure (the conservative collapse trap):** Because deployable online feedback observes only realized pass/fail on advised tasks (never counterfactual $Y_0$), early noisy failures on novel tasks cause the harm-penalized adaptive policy to raise its abstention threshold until it abstains on `95%–99%` of tasks—eliminating the `+4` rescues that the frozen policy still captured while keeping `1` early harm.
2. **Growing History Added Zero Gain Over Fixed History (`A == B`, `D == E`):**
   - Because all `100` confirmation tasks are genuinely unique subtypes (`100/100`), appending newly solved tasks to the ledger (`B` vs `A`, `E` vs `D`) provided **zero** additional matches above threshold (`68/100 == 68/100`; `64/100 == 64/100`).
3. **History-Free Policy Transfer Had Zero Lift (`F == A_fresh == 65/100`):**
   - Starting from an empty ledger, transferring a learned communication policy (`F`, `1` advised) performed identically to a frozen fresh advisor (`A_fresh`, `2` advised): `65/100`, `+0/-0`.
4. **Decisive Structural Insight Linking Round 5 and Round 6:**
   - In Round 5, adaptive CLAR failed because `update_learning_state` was too aggressive and lowered thresholds after failures.
   - In Round 6, fixing that bug with a harm-penalized conservative estimator swung to the opposite pole: **under 1-shot genuinely novel task streams with bandit-only feedback, any safe online pre-task adapter rationally collapses toward near-total silence (`95–99%` abstention).**
   - Consequently, persistent advisory value in future work must be learned over **recurring failure motifs and post-failure repair trajectories (`R6-02`/`R6-03B`)**, not passive pre-task 1-shot task-similarity matching.
