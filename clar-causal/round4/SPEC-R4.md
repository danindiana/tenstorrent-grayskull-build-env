# CLAR-Causal Round 4 — Formal Architecture & Research Specification (`SPEC-R4`)

## 1. Central Scientific Mandate
Round 4 shifts CLAR from a fixed designer-specified modular system to an **adaptive, architecturally minimal, heterogeneous computational substrate** capable of choosing, composing, supervising, and revising **how it learns**.

Core research question:
> **Can a persistent learning architecture acquire the ability to choose how it learns, rather than merely learning parameters within a predetermined computational architecture?**

Every component — neural or analytical — is treated as a falsifiable hypothesis. We explicitly compare 5 architectural families (**A. Classical-only**, **B. Neural-only**, **C. Analytical-neural hybrid**, **D. Reservoir hybrid**, **E. Reproduced R3 CLAR**) under complete resource accounting (persistent state + ledger + optimizer state + FLOPs + latency + energy).

## 2. Core Formal Extensions Over Round 3
1. **Cooperative Directed Transfer ($\mathbf T = [T_{i\to j}]$) vs. Modular Coexistence (`R4-01`):** Quantifies genuine positive transfer $T_{i\to j} = P_j(\mathcal A_{\mathrm{transfer}}) - P_j(\mathcal A_{\mathrm{isolated}})$ tested against shuffled-message controls, communication-disabled lesions, and equal-information isolated baselines.
2. **Adversarial Norm-Free & Retrospective Salience (`R4-02`, `R4-03`):** Separates online prospective salience $S(t \mid H_t)$ from retrospective outcome/clue-B-conditioned salience $S(t \mid H_T)$ ($T > t$) under unit-normalized observations $x'_t = x_t / (\|x_t\| + \epsilon)$ and smaller-norm consequential events (`0.5×` distractors).
3. **Generalized Interaction Discovery (`R4-04`):** Extends sparse discovery beyond binary Walsh-Hadamard to continuous orthogonal polynomials (Hermite/Legendre), smooth nonlinearities, threshold mechanisms, and correlated/interventional designs with explicit combinatorial complexity disclosure ($\binom{K}{2}, \binom{K}{3}$).
4. **Learned Learning-Operator Allocation (`R4-05`):** Learns a contextual policy $\ell_t \sim \pi_{\mathrm{learn}}(\ell \mid S_t)$ over $\mathbb L = \{L_{\mathrm{none}}, L_{\mathrm{local}}, L_{\mathrm{replay}}, L_{\mathrm{global}}, L_{\mathrm{structural}}, L_{\mathrm{interface}}\}$ evaluated on future horizon utility under complete sample-FLOP + optimizer-state + replay accounting.
5. **Architectural Minimality (`R4-06`) & Typed Operator Contracts (`R4-07`):** Enforces formal contracts $\mathcal C_i = (D_i, R_i, P_i, Q_i, I_i)$ (`operators/semantic_contracts_r4.py`) rejecting semantically invalid compositions even when tensor shapes match (`MUT-R4-14`), and learns solver selection $O_t \sim \pi_{\mathrm{solver}}(O \mid H_t, Q_t, B_t)$ without hidden task-family labels.
6. **Precision-Aware Live Grayskull Computation (`R4-08`):** Pairs physical Grayskull BF16 `HiFi4` candidate generation (`D=3072`) with margin-triggered / top-$k$ CPU FP64 reranking to eliminate Round 3's `12.5%` BF16 argmax disagreement while retaining accelerator throughput.
7. **Learned Procedural Expertise (`R4-09`) & Genuine Level-III Learning-to-Learn (`R4-10`):** Acquires and revises typed procedural programs over real sandboxed Python debugging tasks when fixed handwritten rules (`A02`) break under structural tool/diagnostic/cost shifts, and separates **Level-III meta-learning** ($\psi_{t+1} = M(\psi_t, \mathcal H_t)$) from **Level-I knowledge accumulation** (identical history $\mathcal H_t$, frozen $\psi_0$) across unseen task generators.

## 3. Staged Scientific Gates & Confirmation Discipline
- **Priority A (Foundational):** `R4-00` (R3 repro) → `R4-01` (Cooperation) → `R4-02/03` (Norm-free & Retrospective Salience) → `R4-06` (Minimality).
- **Priority B (Adaptive Computation):** `R4-04` (Generalized Interactions) → `R4-05` (Adaptive Learning Policy) → `R4-07` (Solver Selection & Contracts) → `R4-08` (Live Precision-Aware Grayskull).
- **Priority C (Persistent Expertise):** `R4-09` (Procedural Learning & Hermes) → `R4-10` (Level-III Meta-Learning).
- **Untouched Confirmation (`[49001..49020]`, `G4_confirm_0..9`):** Hard-locked by `protocols/seed_guard_r4.py` until after separate-context adversarial audit (`AUDIT-R4.md`) clears `PASS` or `PASS_WITH_LIMITATIONS` and freezes `protocol_r4_confirm.json` + `implementation_manifest_r4.json` + `.sha256`.
