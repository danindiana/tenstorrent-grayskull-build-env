# CLAR-Causal Round 2: From Supplied Causal Structure to Learned Causal Decomposition

> **Status:** Complete, independently audited (`AUDIT-R2.md`), cryptographically frozen (`protocol_r2_confirm.sha256`), and evaluated one-shot on untouched confirmation seeds `[29001..29005]` plus live physical dual-card Tenstorrent Grayskull (`e150` + `e75`). All Round 1 artifacts in `../` are preserved untouched.

![CLAR-Causal Round 2 Conceptual Architecture](diagrams/fig_r2_01_conceptual_l0_to_l4.png)

---

## Core Scientific Verdict

Round 2 investigated whether CLAR can **discover, preserve, exploit, and selectively revise causal decomposition** (`L2–L4`) without designer-supplied structure (`L0–L1`), while rigorously testing against unhandicapped baselines:

- **Confirmed (`7/10`, with explicit scope boundaries):**
  - `R2-02` (`H-R2-01`): `K=6` unknown-target mechanism discovery (`MCC = 0.985–0.999`, `IDS = 0.967–0.999`) + `100%` non-identifiability flagging (`obs_only`, `partial_obs`, `non_invertible`).
  - `R2-04` (`H-R2-03`): Blind unannounced mechanism replacement (`L4`, randomized `t*`) with `1.00` ID acc, `0.00` false positives, and `0.0000` unaffected drift across single, 2-mech, obs-map, and unidentifiable shifts.
  - `R2-06` (`H-R2-05`): Sparse Order-3 Möbius credit (`4,200×` better MSE than pairwise on 3-way XOR, `F1 = 1.00`, active-support MAE `0.004–0.010`).
  - `R2-08` (`H-R2-07`): Exact `KL = 0` obs-equiv abstention (`100%`), misspecified open-world calibration (`ECE = 0.149` vs Deep Ensemble `0.775`), `0%` false abstention when well-specified (`ECE = 0.076`), and `0.00` safety violations under consequential EIG.
  - `R2-10` (`H-R2-08`, heavy-CF regime): Live dual-card Grayskull (`HiFi4`, bidirectional PCIe `2080 KB`) achieves **`1.44×` speedup**, **`52.9%` lower p95 tail latency**, and **`PCC = 0.9901`** at `D=2048, N_cf=48` (while single `e150`/`e75` wins for light CF `N_cf=12` and raw energy!).
  - `R2-09` (`H-R2-09`): 10-mode numerical temporal fidelity (`naive_bf16 = 0.440`, `lazy_bf16 = 0.0107`, `lazy_exact_fp32 < 1e-6`) + independent 4-axis scaling (`D_pop`, `tau_max`, `lr_plast`, `comm_dim`).
  - `R2-11` (`H-R2-10`, with Tier-D caveat): `0.040–0.044` post-shift violations across Tiers A–D (including real recorded Grayskull/Research JSONs & 4-bug AST sandbox), beating `ConventionalCausal` and `MultiObjectiveBandit_Windowed` on A/B/D (while `EventLogLearner` wins Tier D at `0.000`).
- **Honest Falsifications & Partial Outcomes (`3/10` — Preserved Untouched!):**
  - `R2-03` (`H-R2-02` **CONTRADICTED**): Once counterfactual supervision and nuisance-preserving slices are fairly matched, plain **`M08_IIT_UnconstrainedMLP` (`E_comp = 0.0569`) beats EVERY explicit geometry architecture (`M02..M06`: `0.0798–0.0974`)** across 5/5 confirmation seeds!
  - `R2-05` (`H-R2-04` **PARTIAL / FAILED `d=64` MEAN BAR**): Strictly causal hybrid ledger solves `d=16` (`0.045`), solves `d=48` (`0.080`), and achieves median `0.133` at `d=64`, but 1/5 seed (`29003`) hit a softmax-attention local minimum (`1.838`, mean `0.481`).
  - `R2-07` (`H-R2-06` **PARTIAL / FAILED BPTT-PARITY BAR**): On a genuine 5-step temporal recurrent chain, `CLAR_ExactLocalElig` (`0.303–0.370`) beats `Frozen_Control`, `Vector_Neuromod` (no trace), `Approx_EProp`, `Truncated_BPTT_K2`, and `Scalar_3Factor`, but lags exact temporal `Central_BPTT` (`0.057–0.132`) by `~3–5×`.

---

## Empirical Confirmation Figures

| Discovery & Geometry Falsification | Revision, Hybrid Ledger & Möbius |
|---|---|
| ![R2-02 & R2-03](diagrams/fig_r2_02_discovery_and_geometry.png) | ![R2-04, R2-05, R2-06](diagrams/fig_r2_03_revision_ledger_mobius.png) |

| Local Learning, Uncertainty & Scaling | Live Dual-Card Grayskull & Multi-Tier Hermes |
|---|---|
| ![R2-07, R2-08, R2-09](diagrams/fig_r2_04_local_uncertainty_scaling.png) | ![R2-10 & R2-11](diagrams/fig_r2_05_async_grayskull_and_hermes.png) |

---

## Repository Map & Core Documents

- **Audits & Provenance:** [CONFIRMATION-INTEGRITY.md](CONFIRMATION-INTEGRITY.md) | [CAUSAL-INFORMATION-LEDGER.md](CAUSAL-INFORMATION-LEDGER.md) | [AUDIT-R2.md](AUDIT-R2.md)
- **Specifications & Formal Theory:** [SPEC-R2.md](SPEC-R2.md) | [CONSTRUCT-REGISTRY-R2.md](CONSTRUCT-REGISTRY-R2.md) | [FORMAL-SEMANTICS-R2.md](FORMAL-SEMANTICS-R2.md) | [IDENTIFIABILITY-R2.md](IDENTIFIABILITY-R2.md) | [INTERFACE-CONTRACT-R2.md](INTERFACE-CONTRACT-R2.md)
- **Hypotheses, Literature & Counterevidence:** [HYPOTHESES-R2.md](HYPOTHESES-R2.md) | [EXPERIMENTS-R2.md](EXPERIMENTS-R2.md) | [LITERATURE-R2.md](LITERATURE-R2.md) | [COUNTEREVIDENCE-R2.md](COUNTEREVIDENCE-R2.md)
- **Hardware, Results & Final Synthesis:** [HARDWARE-R2.md](HARDWARE-R2.md) | [RESULTS-R2.md](RESULTS-R2.md) | [FINAL-REPORT-R2.md](FINAL-REPORT-R2.md) | [RESEARCH-LOG-R2.md](RESEARCH-LOG-R2.md)
- **Protocols & Seed Guard:** [protocols/protocol_r2_dev.json](protocols/protocol_r2_dev.json) | [protocols/protocol_r2_confirm.json](protocols/protocol_r2_confirm.json) | [protocols/seed_guard.py](protocols/seed_guard.py)
- **Tests & Mutation Suite:** [tests/test_r2_reference_and_units.py](tests/test_r2_reference_and_units.py) | [mutation-tests/test_mutations_r2.py](mutation-tests/test_mutations_r2.py) (`22/22` passing)

---

## Reproducing Round 2 Verification

```bash
source env.sh

# 1. Verify protocol SHA-256 hashes
sha256sum -c clar-causal/round2/protocols/protocol_r2_dev.sha256
(cd clar-causal/round2/protocols && sha256sum -c protocol_r2_confirm.sha256)

# 2. Run all 22 unit, differential, and 12 mandatory semantic mutation tests
pytest -v clar-causal/round2/tests/ clar-causal/round2/mutation-tests/

# 3. Reproduce dev / val / confirmation suites (confirmation requires valid frozen SHA-256)
python3 clar-causal/round2/experiments/run_r2_suite.py --split dev
python3 clar-causal/round2/experiments/run_r2_suite.py --split val
python3 clar-causal/round2/experiments/run_r2_suite.py --split confirm

# 4. Run live dual-card Grayskull e150 + e75 benchmark (requires physical cards)
python3 clar-causal/round2/hardware/async_grayskull.py
```
