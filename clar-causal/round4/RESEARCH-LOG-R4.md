# CLAR-Causal Round 4 — Research Log (`RESEARCH-LOG-R4`)

- **Stage A (`CLAR-R4-00`):** Scaffolded all 24 subdirectories under `clar-causal/round4/`. Independently re-executed Round 3's 8 priority results (`results/r4_00_r3_reproduction.json`): exact `0.0` delta match on all reproduced results AND direct experimental falsification of Round 3's high-norm salience shortcut (`95.92%` raw top-norm recall drops to `0.00%` under unit normalization!). Built `regression-corpus/test_r3_regression_corpus.py` (`6/6` passing) and locked `protocols/protocol_r4_dev.json` (`SHA-256: e4c3f5c35561...`).
- **Stage B (Formalization & Typed Contracts):** Authored `SPEC-R4.md`, `CONSTRUCT-REGISTRY-R4.md`, `FORMAL-SEMANTICS-R4.md`, `CAUSAL-INFORMATION-LEDGER-R4.md`, `IDENTIFIABILITY-R4.md`, `HYPOTHESES-R4.md`, `EXPERIMENTS-R4.md`, `OPERATOR-CONTRACTS.md`, `LITERATURE-R4.md`, `operators/semantic_contracts_r4.py`, `reference/metrics_r4.py`, and `protocols/seed_guard_r4.py` (5-condition cryptographic confirmation & implementation-manifest lock).

---

## Chronological Completion Log (Steps 4–8)

- **Step 4 (Priority B Verification):** Verified `R4-04` (added genuine latent common cause $U \to (X_{\mathrm{spurious}}, R)$ in `G5` and 80/20 internal holdout residual guard), `R4-05`, and `R4-07`.
- **Step 5 (`R4-08` Live Physical Grayskull):** Executed live dual-card `e150` + `e75` precision-aware benchmarks (`MathFidelity.HiFi4`, non-blocking dual-queue enqueue).
- **Step 6 (Priority C `R4-09` + `R4-10`):** Implemented real sandboxed Python debugging procedural learner (`ProcOp` 9-op DSL) + 10-advisor Hermes harness and Level-III meta-learner; caught and fixed shared RNG seed correlation in `A00` and missing `reversed` builtin in `SAFE_BUILTINS`.
- **Step 7 (Tests, Dev/Val, Separate-Context Pass 1 `HOLD` -> Remediation -> Pass 2 `PASS_WITH_LIMITATIONS`):**
  - Separate-context `Round 4 Adversarial Auditor` issued Pass 1 **`HOLD`** with `8 [CRITICAL]`, `8 [HIGH]`, `3 [MEDIUM]` defects.
  - Remediated ALL 19 findings across Waves 1–4: eliminated shift-step leakage (`R4-10`), replaced static `probe_signature` with real executable runtime probes (`R4-09`), re-executed live Grayskull with unified end-to-end `matmul -> sync -> to_torch -> vectorized FP64 rerank` + 4-layer device-resident crossover (`R4-08`), added strong tuned frozen Level-I control `M1b` + multi-regime unseen generator (`R4-10`), rewrote all 20 mutation tests to hit actual production boundaries/hooks (`34/34` passing), restored causal prefix invariance (`0.0` err, `R4-02`), switched `R4-03` to full-$D$ rotation-invariant SVD EM (`15/15` dev+val), fixed `S7` branch ordering & upgraded `S8` to 1-arm online bandit (`R4-07`), fixed native `.nbytes` + full training ledger accounting (`R4-06`/`R4-03`), fixed per-stream init & dimensional FLOPs (`R4-05`), and fixed `higher_is_better=True` `"worst"` reporting (`run_r4_suite.py`).
  - Separate-context auditor verified 19/19 remediations and issued Pass 2 **`PASS_WITH_LIMITATIONS`** with 9 mandatory limitations (`LIM-01..LIM-09`).
- **Step 8 (Cryptographic Freeze, One-Shot Confirmation, Diagrams & 28 Reports):**
  - Froze `AUDIT-R4.md` (`019f62a9243b...`), `implementation_manifest_r4.json` (`2d5d68402445...`, `18` `.py` files), and `protocol_r4_confirm.json` (`d7fcf5ce2d3f...`).
  - Executed `run_r4_suite.py --split confirm` **EXACTLY ONCE** on untouched `[49001..49020]` (`n = 20`, 153.66s) saving `results/r4_confirm_all.json` and `checkpoints/r4_confirm_checkpoints.npz`.
  - Generated 6 minimalist empirical diagrams (`diagrams/fig_r4_01..06.png`) with per-seed dots & error bars, and completed all **28/28** Round 4 Markdown reports including `FINAL-REPORT-R4.md` (answering all 20 Section 25 questions with exact 7-way classifications).
