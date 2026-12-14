# CLAR-Causal Round 6 — Experimental Plan (`EXPERIMENTS-R6.md`)

All experiments follow the 4-tier execution priority mandate (Priority A -> B -> C -> D), with strict `dev`/`val`/`confirm` isolation enforced by `protocols/seed_guard_r6.py`.

| Exp ID | Priority | Title | Primary Hypotheses | Splits & Scale |
|---|---|---|---|---|
| **`CLAR-R6-00`** | A | Round 5 Reproduction & Forensic Mechanism Audit | Continuity & Failure Diagnosis | Historical R5 `confirm` (`18` live tasks on `qwen3:4b-q4_K_M`, repeated for determinism) + R5-01/R5-03 5-seed rerun |
| **`CLAR-R6-01`** | A | Paired Causal Interventions on LLM Advice (10 Conditions `A..J`) | `H-R6-01` | `dev` (`25`), `val` (`25`), `confirm` (`100` live tasks on `qwen3:4b-q4_K_M`, paired frozen initial state) |
| **`CLAR-R6-02`** | A | Learning When to Remain Silent (11 Gating Policies incl. Oracle Upper Bound) | `H-R6-02` | `dev` (`25`), `val` (`25`), `confirm` (`100` live tasks; deployable policies + privileged oracle bound) |
| **`CLAR-R6-03`** | A | Semantic Encoding (10 Formats), Token Budgets (`0..256`), & Intervention Timing (`8` points) | `H-R6-03` | `val` (`10`), `confirm` (`25` stratified live tasks = `5`/family across all 10 audited formats + 6 budgets + 8 timing points) |
| **`CLAR-R6-04`** | C | Historical Causal Credit vs Present Communicative Value (7 Retrieval Policies) | `H-R6-04` | `val` (`25`), `confirm` (`100` live tasks under strictly matched gating + historical-to-comm divergence audit) |
| **`CLAR-R6-05`** | C | Recipient-Specific Adaptation & Cross-Recipient Transfer Matrix $T_{m_i \to m_j}$ | `H-R6-05` | 4 frozen local models (`qwen3:0.6b`, `qwen3:4b-q4_K_M`, `qwen3:8b`, `deepseek-r1:7b-qwen-distill-q8_0`) on stratified `15`-task confirm suite (`3`/family, with per-recipient policies frozen strictly on `val`!) |
| **`CLAR-R6-06`** | C | Generalizing Higher-Order Cooperation (Non-FastICA) & Bounded Compute-Matched Advisory Meta-Learning | `H-R6-07`, `H-R6-06` | `n = 20` independent confirmation seeds (`[69001..69020]`) across 2 novel non-FastICA cooperation mechanisms + compute-matched bounded meta-learning |
| **`CLAR-R6-07`** | D | Behavioral Numerical Fidelity (Class A/B/C) & Live Tenstorrent Grayskull Execution | `H-R6-08` | Live physical Grayskull `e150` + `e75` vs optimized CPU FP32/FP64 across `D in {512, 1024, 2048, 3072}` over `n=5` untouched seeds (`[69021..69025]`) measuring external $D_{\mathrm{regret}}$, top-1-in-top-5 recall, E2E speedup, and loaded power |
| **`CLAR-R6-08` & `R6-09`** | B | Minimal Detachable Hermes-Compatible Advisor & Expanded Operational Benchmark | `H-R6-09` | `100` untouched confirmation tasks across 5 task families (`20` each) comparing top deployable advisors + privileged oracle bound |
| **`CLAR-R6-10`** | B | Persistent Advisory Learning Across Chronological Streams (7 Matched Controls `A..G`) | `H-R6-10` | Multi-trajectory chronological streams (`100` live tasks / `5` domain-shift epochs, plus `n = 20` trajectory-level replications for policy dynamics) |
