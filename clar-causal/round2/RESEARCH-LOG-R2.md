# CLAR-Causal Round 2 Research Log (`RESEARCH-LOG-R2`)

Chronological lab notebook recording all Round 2 audits, protocol locks, failures, negative results, anomalies, and confirmations without overwriting earlier entries.

---

## 2026-12-12 / Stage 0 — Confirmation Integrity (`CLAR-R2-00`) & Provenance Audit (`CLAR-R2-01`)
- Executed `stat -c "%y %n"` forensic timestamp audit over all Round 1 protocols, scripts, and JSON results.
  - Verified zero confirmation-seed `[9001..9005]` execution prior to `protocol_v2.sha256` (`19:43:55.830` vs confirm outputs `19:44:49–19:46:58`).
  - Uncovered three real Round 1 procedural flaws: (1) unlogged widening of `H3_cc03_post_int_mae_max` from `0.15` to `0.20` (reclassified R1 H3 as exploratory/provisional); (2) skipped post-audit `--val` gate; (3) Stage G hardware ran prior to Stage F confirmation & zero checkpoints saved.
- Completed `CAUSAL-INFORMATION-LEDGER.md` classifying all 12 Round 1 experiments strictly into `L0`–`L1` (zero `L2`/`L3`/`L4` achieved in R1!) and identifying the **critical Round 1 `CC-08` supervision confound** (`a_train` given to `G2..G6` but withheld from `G8_UnconstrainedMLP`).
- Verified physical PCIe topology directly from Linux `/sys/bus/pci/devices/`:
  - `0000:01:00.0` (`e150`, `1e52:0003`): `16.0 GT/s PCIe x16` (Gen4×16).
  - `0000:10:00.0` (`e75`, `1e52:0007`): `8.0 GT/s PCIe x4` negotiated on `16.0 GT/s x16` silicon (motherboard chipset slot-limited Gen3×4).
- Established fresh Round 2 seed families (`r2_dev [21001..21003]`, `r2_val [22001..22003]`, `r2_confirm_locked [29001..29005]`, `r2_hw [28001..28003]`) with hard programmatic lock in `protocols/seed_guard.py`.

---

## Entry 04 — Live Hardware Characterization, Separate-Context Audit & 36 Defect Remediations
- Executed live dual-card Grayskull (`e150` + `e75`) benchmark (`R2-10`); verified `e150` Gen4×16 vs `e75` Gen3×4 negotiated links.
- Commissioned isolated separate-context `research` subagent (`482f6ff3-b2b3-4b4b-a996-56f9d737cb81`) prior to confirmation freeze.
- Auditor placed HOLD and reported 14 CRITICAL, 12 HIGH, 7 MEDIUM, and 3 LOW defects (including future-percentile leakage in `R2-05` slots, dead params + baseline handicaps in `R2-03`, vacuous `obs_map_shift` in `R2-04`, `K=3` null MCC violation in `R2-02`, identical `CLAR_ExactLocalElig`/`Vector_Neuromod` in `R2-07`, missing obs-equiv/ECE in `R2-08`, unlearnable `R2-09` scaling, `HiFi2` `PCC < 0.99` in `R2-10`, hardcoded lookup tables in `R2-11`, and 5 flag-only mutation tests).
- Remediated ALL 36 defects systematically:
  - Removing the `M08_IIT_MLP` nuisance-overwrite handicap honestly **falsified `H-R2-02`** (`M08` beats `M02..M06`!).
  - Upgrading `R2-10` to `MathFidelity.HiFi4` multi-hypothesis rollouts + bidirectional `e75 -> e150` proposals lifted `PCC` to `0.9901` and achieved `1.44×` speedup & `-52.9%` p95 tail latency at `D=2048, N_cf=48`.
  - Replaced all flag-only mutation tests with structural allowlists, causal prefix-invariance checks, and programmatic `.nbytes` conservation (`22/22` pytest PASS).
  - Documented full audit + same-model-family blind-spot disclosure in `AUDIT-R2.md` (`SHA-256: ed545a41c93dc8a2...`).

## Entry 05 — Cryptographic Protocol Freeze & One-Shot Untouched Confirmation (`[29001..29005]`)
- Generated `protocols/protocol_r2_confirm.json` (`2026-12-13T02:38:26.628878+00:00`) & `protocol_r2_confirm.sha256` (`9a371cb2c44a6814...`) strictly BEFORE executing confirmation.
- Executed one-shot confirmation (`r2_confirm_all.json` at `20:39:43.023`, + 24 trained weight tensors in `r2_confirm_checkpoints.npz`).
- Preserved ALL outcomes untouched: 7 hypotheses confirmed (`H-R2-01, 03, 05, 07, 08 [heavy-CF], 09, 10 [Tier-D caveat]`), 2 partial/failed strict bars (`H-R2-04` 1/5 seed `29003` local min at `d=64`; `H-R2-06` beats local controls but trails temporal BPTT by 3–5×), and 1 decisive contradiction (`H-R2-02` explicit geometry beaten by matched IIT-MLP).
- Generated 5 conceptual & empirical diagrams (`diagrams/fig_r2_01..05.png`) and finalized `HARDWARE-R2.md`, `RESULTS-R2.md`, `FINAL-REPORT-R2.md`, and `README.md`.
