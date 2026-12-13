# CLAR-R2-00: Confirmation Integrity & Chronology Audit

**Audit Date:** 2026-12-12  
**Audited Scope:** All Round 1 files in `clar-causal/` (commit `97deb0e`), filesystem mtimes (`stat`), protocol diffs (`protocol_v1.json` vs `protocol_v2.json`), SHA-256 hashes, seed registries, and scripts.

---

## 1. Forensic Filesystem Chronology (Exact `stat -c "%y %n"`)

| Local Time (`-0600`) | File | Event / Seed Family |
|---|---|---|
| `19:26:35.425` | `clar-causal/HYPOTHESES.md` | Initial Stage A hypotheses written |
| `19:26:35.439` | `clar-causal/protocols/protocol_v1.json` | Protocol v1 written (`confirm_reserved: [9001..9005]`) |
| `19:28:22.833` | `clar-causal/protocols/protocol_v1.sha256` | Protocol v1 hashed |
| `19:29:45.932` | `clar-causal/results/stage_c_baselines_dev.json` | Stage C baselines (`dev [1001..1003]`) |
| `19:35:14.197` | `clar-causal/results/stage_d_clar_dev.json` | Stage D CLAR exploration (`dev [1001..1003]`) |
| `19:37:11.582` | `clar-causal/results/stage_g_grayskull_cc11_uncached.json` | Stage G hardware (`hw [8001]`, uncached) — **ran before Stage F** |
| `19:37:26.434` | `clar-causal/results/stage_g_grayskull_cc11.json` | Stage G hardware (`hw [8001..8002]`, program-cached) |
| `19:37:59.835` | `clar-causal/results/stage_g_grayskull_pipelined.json` | Stage G hardware (`hw [8003]`, pipelined) |
| `19:40:00` *(log)* | Separate-context `Specification Fidelity Auditor` | Reported 6 CRITICAL + 9 HIGH findings |
| `19:43:10.867` | `clar-causal/experiments/run_stage_h_hermes.py` | Audit remediation & sharper post-shift scenario |
| `19:43:50.766` | `clar-causal/experiments/run_stage_d_explore.py` | Audit remediations applied |
| **`19:43:50.774`** | **`clar-causal/protocols/protocol_v2.json`** | **Protocol v2 written** *(note: `created_utc` rounded to `01:44:00Z`)* |
| **`19:43:55.830`** | **`clar-causal/protocols/protocol_v2.sha256`** | **Protocol v2 hashed (`3dc83429...`)** |
| `19:44:14.833` | `clar-causal/results/stage_h_cc12_hermes_dev.json` | CC-12 Hermes dev check (`dev [1001..1003]`) — **after v2 hash** |
| `19:44:26.199` | `clar-causal/experiments/run_stage_c_baselines.py` | Added `--confirm` CLI flag — **30 s after v2 hash** |
| **`19:44:49.160`** | **`clar-causal/results/stage_c_baselines_confirm.json`** | **Confirmation baselines (`[9001..9005]`) — 53 s after v2 hash** |
| **`19:44:50.213`** | **`clar-causal/results/stage_h_cc12_hermes_confirm.json`** | **Confirmation CC-12 (`[9001..9005]`) — 54 s after v2 hash** |
| **`19:46:58.859`** | **`clar-causal/results/stage_d_clar_confirm.json`** | **Confirmation CLAR (`[9001..9005]`) — 183 s after v2 hash** |

---

## 2. Forensic Verdict on Round 1 Confirmation Integrity

### What Was Clean (No Premature Confirmation-Seed Exposure)
- **Zero confirmation-seed exposure prior to `protocol_v2.sha256`:** Every `*_confirm.json` file (`[9001..9005]`) was generated strictly **after** `protocol_v2.json` (`19:43:50`) and `protocol_v2.sha256` (`19:43:55`). No exploratory script or pytest test ever referenced seeds `9001–9005`.
- **Source of apparent chronological ambiguity:** (1) `protocol_v2.json` contained a manually typed timestamp `"2026-12-13T01:44:00Z"` (`19:44:00 -0600`) rounded 9 seconds ahead of its actual filesystem write (`19:43:50.774`), and (2) Stage G hardware benchmarks (`hw [8001..8003]`, `19:37`) executed concurrently while waiting for the Stage E auditor, prior to Stage F confirmation.

### Genuine Procedural Integrity Defects Uncovered
1. **Unlogged Relaxation of `H3_cc03_post_int_mae_max` (`0.15` → `0.20`):** `diff -u protocol_v1.json protocol_v2.json` proves `H3_cc03_post_int_mae_max` was widened from `0.15` to `0.20` in `protocol_v2.json` without documenting that change in `revisions_from_v1_logged` and without updating `HYPOTHESES.md`. On confirmation seeds `[9001..9005]`, CC-03 post-intervention MAE was **`0.188`**—which passed `v2` (`0.20`) but would have **failed** `v1` (`0.15`).
   - **Reclassification:** Round 1 **H3 post-intervention MAE confirmation is downgraded to `EXPLORATORY / PROVISIONAL`**.
2. **Skipped Post-Audit Validation Gate (`val [2001..2003]`):** Although `val` seeds `2001–2002` appeared in unit/mutation tests, `run_stage_d_explore.py --val` was never executed between audit remediations (`19:43:50`) and confirmation (`19:44:49`).
3. **Post-Freeze Edit to Baseline Runner & Stage Ordering Deviation:** `run_stage_c_baselines.py` was edited 30 seconds after `protocol_v2.sha256` (CLI flag only; no algorithmic change), Stage G hardware ran before Stage F confirmation, and `clar-causal/checkpoints/` saved zero model weights.
4. **H6 Text/JSON Drift:** `HYPOTHESES.md` retained raw `ood_mse < 0.15` even after `protocol_v2.json` corrected it to `excess_ood_mse < 0.10` above the `0.260` Bayes floor.

---

## 3. Round 2 Confirmation Integrity Controls (Hard Programmatic Lock)

To eliminate every Round 1 procedural defect, Round 2 enforces:

1. **Fresh, Disjoint Round 2 Seed Families:**
   - `r2_dev`: `[21001, 21002, 21003]` (exploration & ablation)
   - `r2_val`: `[22001, 22002, 22003]` (mandatory post-audit validation gate!)
   - `r2_confirm_locked`: `[29001, 29002, 29003, 29004, 29005]` (**untouched, locked**)
   - `r2_hw`: `[28001, 28002, 28003]` (hardware characterization)
2. **Programmatic Confirmation Lock (`round2/protocols/seed_guard.py`):**
   - All Round 2 runners must obtain seeds through `get_seeds(split)`.
   - Requesting `split="confirm"` raises `PermissionError` unless `round2/protocols/protocol_r2_confirm.json` AND its matching `protocol_r2_confirm.sha256` exist, verify identically, and carry `"confirmation_unlocked": true` with an explicit audit sign-off hash and machine-generated UTC timestamp (never manually typed!).
3. **Mandatory Full-Diff Protocol Governance:** Any threshold change between `protocol_r2_dev.json` and `protocol_r2_confirm.json` must be automatically diffed and recorded before unlocking confirmation.
4. **Saved Confirmation Checkpoints & Per-Seed Raw JSONs:** All confirmation runs save per-seed results and representative model checkpoints to `round2/checkpoints/`.
