# CLAR-Causal Round 3 — Chronological Research Log (`RESEARCH-LOG-R3`)

## Entry 01 — Stage A: Round 2 Reproduction & Semantic Regression Corpus
- Created isolated directory tree `clar-causal/round3/` preserving Rounds 1 & 2 completely untouched.
- Re-executed all 8 priority Round 2 findings directly from source code (`results/r3_00_r2_reproduction.json`): exact `0.0` delta match across `R2-02`..`R2-11`, including seed `29003` (`MAE = 1.8377`, `step0_mass = 0.3256`) and Tier-D Event-Log superiority (`0.000` vs `0.040`).
- Built and verified the 6-test semantic regression corpus (`regression-corpus/test_r2_regression_corpus.py`), proving defective Round 2 patterns fail for the intended reasons (`REG-01..06`).

## Entry 02 — Formal Specifications, Construct Registry & Hard Confirmation Lock
- Authored `SPEC-R3.md`, `CONSTRUCT-REGISTRY-R3.md` (`CR3-01..12` + 18 behavioral mutations `MUT-R3-01..18`), `FORMAL-SEMANTICS-R3.md`, `CAUSAL-INFORMATION-LEDGER-R3.md`, `UNIFIED-ENVIRONMENT.md`, `IDENTIFIABILITY-R3.md`, `INTERFACE-CONTRACT-R3.md`, `HYPOTHESES-R3.md`, `EXPERIMENTS-R3.md`, `LITERATURE-R3.md`, `COUNTEREVIDENCE-R3.md`.
- Implemented `reference/clocks_r3.py` (8-clock `ClockBundleR3`) and `protocols/seed_guard_r3.py` hard-locking confirmation seeds `[39001..39005]` AND unseen procedural confirmation topologies `G_confirm_0..4` until `AUDIT-R3.md` reaches `PASS`/`PASS_WITH_LIMITATIONS` and `protocol_r3_confirm.json` is frozen.

---

## Chronological Completion Log (Audit, Freeze & One-Shot Confirmation)

- **Stage D/E (Pre-Confirmation Development, Validation & Live Grayskull Hardware):**
  - Implemented all Round 3 modules (`R3-01`..`R3-10`), `6` unit/differential tests, `18` behavioral mutation tests (`MUT-R3-01..18`), and `8` Round 2 regression corpus tests (`REG-01..08`).
  - Executed live physical dual-card Tenstorrent Grayskull `e150` + `e75` adaptive scheduling benchmark (`hardware/grayskull_r3_scheduler.py` -> `results/r3_08_adaptive_grayskull.json`), discovering and eliminating Python threading/GIL serialization via true non-blocking `ttnn` dual command-queue overlap (`1.503×`–`1.517×` heavy async speedup with real amortized PCIe transfers).
- **Stage E (3-Pass Independent Separate-Context Adversarial Audit — `AUDIT-R3.md`):**
  - **Pass 1 (`HOLD`):** Separate-context auditor caught `3` `CRITICAL` (`CRIT-01..03`), `9` `HIGH` (`HIGH-01..09`), and `6` `MEDIUM` (`MED-01..06`) defects before protocol freeze. All 18 were remediated.
  - **Pass 2 (`HOLD`):** Auditor verified all `3/3` CRITICAL and `9/9` original HIGH defects fixed and caught `1` newly introduced ablation regression (`HIGH-NEW-01` in `strong_competitors.py` / `persistent_clar.py`). Remediated immediately.
  - **Pass 3 (`PASS_WITH_LIMITATIONS`):** Auditor verified `HIGH-NEW-01` resolved (`minus_exact_ledger_delayed_mae = 3.218` dev / `2.918` val vs `0.041`/`0.037`), `0` open CRITICAL/HIGH defects, and cleared confirmation freeze.
- **Stage F (Cryptographic Freeze & One-Shot Untouched Confirmation):**
  - Froze `protocols/protocol_r3_confirm.json` (`SHA-256: 308c75aee5ab04681a4bcef532e3b410dc6751d6101b31b22370d41e6b45e414`) bound to `AUDIT-R3.md` (`SHA-256: b30704d9b636dc50a3b10d20b4deaa98be351ea82d254bfdb89e02a24f04d93e`).
  - Executed `run_r3_suite.py --split confirm` **EXACTLY ONCE** (`63.5 s`) on untouched `[39001..39005]`, unseen procedural DAGs `G_confirm_0..4`, horizons `d=64 & d=96`, and unseen Hermes bug families `F09..F12`, archiving `results/r3_confirm_all.json` and 25 trained weight tensors in `checkpoints/r3_confirm_checkpoints.npz`.
- **Stage G/H (Diagrams, Reports & Final Verification):**
  - Generated 6 minimalist conceptual & empirical diagrams (`diagrams/fig_r3_01..06.png`) with per-seed dots and ±1 SD error bars.
  - Completed all 24 required Markdown documents preserving every positive, partial, and negative confirmation outcome verbatim.
