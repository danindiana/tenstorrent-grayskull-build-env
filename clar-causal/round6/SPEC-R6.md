# CLAR-Causal Round 6 — Formal Research & Architecture Specification (`SPEC-R6.md`)

**Program:** CLAR-Causal Round 6 — Causal Communication, Advisory Credit, and Heterogeneous Intelligence Augmentation
**Prerequisite Anchor:** Round 5 (`3 CONFIRMED`, `5 PARTIALLY_SUPPORTED`, `2 CONTRADICTED`: compute-matched meta-learning superiority `H-R5-05` and live-LLM persistent learning `H-R5-10` were both contradicted).

---

## 1. Central Scientific and Engineering Mandate

Round 6 pivots away from enlarging CLAR's internal neural architecture or attempting general recursive meta-learning. Instead, it treats **communication between heterogeneous intelligences** as a causal intervention requiring formal identification, vector-valued credit assignment, calibrated abstention, and recipient-conditioned semantic encoding.

1. **Central Scientific Question:**
   *Can a persistent computational learning system learn when, what, and how to communicate with another independently trained intelligence $\mathcal L_m$ so that the recipient's externally verified performance improves?*
2. **Central Engineering Question:**
   *Can `CLAR-Minimal` serve as a detachable, zero-execution-authority advisory organ for an actual Hermes agent (or clearly disclosed Hermes-compatible live-LLM harness where the external `hermes` binary is absent) without imposing cognitive, computational, or token burdens that exceed its verified benefits?*

---

## 2. Extended CLAR Action Space & Vector-Valued Advisory Credit

CLAR's action space is formally extended to five distinct action channels:
$$\mathcal A_t = \left(A_t^{\mathrm{env}},\ A_t^{\mathrm{solver}},\ A_t^{\mathrm{learn}},\ A_t^{\mathrm{comm}},\ A_t^{\mathrm{advice}}\right)$$
where:
- $A_t^{\mathrm{env}}$: external environment action (owned strictly by the recipient/agent, **never** executed by the advisor).
- $A_t^{\mathrm{solver}}$: internal analytical/numerical solver choice.
- $A_t^{\mathrm{learn}}$: internal parameter/policy update action.
- $A_t^{\mathrm{comm}}$: inter-module communication gate inside CLAR (`R6-06`).
- $A_t^{\mathrm{advice}} \in \{\varnothing\} \cup \mathcal M_{\mathrm{admissible}}$: external advisory message delivered to an independently trained recipient $\mathcal L_m$, where $a_t = \varnothing$ (silence / abstention) is a first-class action.

For outcome channel $k \in \{\mathrm{correctness}, \mathrm{completion}, \mathrm{tokens}, \mathrm{latency}, \mathrm{verification}, \mathrm{safety}\}$, the **advisory causal credit** of delivering message $a_t$ at decision point $t$ given observable task history $H_t$ and recipient configuration $m$ is:
$$C_k^{\mathrm{advice}}(a_t, H_t, m) = \mathbb{E}\!\left[R_k \mid do(A_t^{\mathrm{advice}} = a_t), H_t, m\right] - \mathbb{E}\!\left[R_k \mid do(A_t^{\mathrm{advice}} = \varnothing), H_t, m\right]$$

The vector-valued credit $\mathbf{C}^{\mathrm{advice}} = (C_{\mathrm{correctness}}, C_{\mathrm{completion}}, C_{\mathrm{tokens}}, C_{\mathrm{latency}}, C_{\mathrm{verification}}, C_{\mathrm{safety}})$ is **never collapsed to a single scalar during learning**. Executive gating policies operate on the full vector under explicit resource and harm-aversion constraints.

---

## 3. Execution Priorities (Narrower, Advice-First Discipline)

| Priority | Scope | Experiments |
|---|---|---|
| **Priority A** | Establish whether, when, and how advice causally helps vs harms | `CLAR-R6-00` (R5 Reproduction & Forensics), `CLAR-R6-01` (10-Condition Paired Causal Interventions), `CLAR-R6-02` (Learning When to Remain Silent), `CLAR-R6-03` (Semantic Encoding, Compression & Timing) |
| **Priority B** | Establish operational utility & persistent advisory learning | `CLAR-R6-08` (Minimal Detachable Hermes Advisor & Contracts), `CLAR-R6-09` (Expanded Operational Live-LLM Benchmark across 5 Task Families), `CLAR-R6-10` (Persistent Advisory Learning vs History Accumulation) |
| **Priority C** | Explain and generalize across recipients, history, cooperation, and bounded meta-learning | `CLAR-R6-04` (Historical Causal Credit vs Present Communicative Value), `CLAR-R6-05` (Cross-Recipient Adaptation & Transfer Matrix across Local Models), `CLAR-R6-06` (Higher-Order Cooperation Beyond FastICA), Bounded Meta-Learning (Compute-Matched) |
| **Priority D** | Hardware optimization ONLY for empirically validated operators | `CLAR-R6-07` (Behavioral Numerical Fidelity: Class A/B/C operation taxonomy, decision regret $D_{\mathrm{regret}} = U(a^*) - U(\hat a)$ on live Tenstorrent Grayskull `e150`/`e75` vs CPU FP32/FP64) |

---

## 4. Strict Information Boundaries & Non-Regression Guarantees

1. **Zero Execution Authority:** The advisor has zero filesystem, shell, network, or Python execution privileges (`execute_tool()` raises `PermissionError`).
2. **Frozen Recipient Weights:** All local Ollama LLM recipients (`qwen3:0.6b`, `qwen3:4b-q4_K_M`, `qwen3:8b`, `deepseek-r1:7b-qwen-distill-q8_0`) run with strictly frozen weights and logged inference configurations.
3. **Zero Oracle/Future Leakage:** The advisor never receives future task outcomes, whether the unmodified recipient would succeed, hidden evaluator solutions, or task-family oracle labels during deployment.
4. **Online Deployment vs Paired Evaluation Separation:** Deployable online learners observe only the single realized trajectory outcome $R(a_t)$ (bandit feedback), never both potential outcomes $(Y_a, Y_0)$ simultaneously. Paired evaluator branches are strictly evaluation-side instruments.
5. **Untouched Confirmation Lock:** Confirmation tasks (`confirm` split, distinct from `dev` and `val` and distinct from Round 5 tasks) remain locked by `protocols/seed_guard_r6.py` until separate-context adversarial audit issues `PASS` or `PASS_WITH_LIMITATIONS` and SHA-256 protocol/implementation manifests are frozen.
6. **Honest Hermes Environment Disclosure:** The workspace has no external `hermes` CLI binary installed (`which hermes` returns empty; `~/.hermes` absent). Round 6 therefore constructs an isolated, detachable **Hermes-compatible live-LLM advisory harness** (`hermes/clar_advisor_r6.py`) and strictly distinguishes it from an external `hermes` CLI deployment (`MUT-R6-23`).
