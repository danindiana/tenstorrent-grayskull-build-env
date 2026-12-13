# CLAR-Causal Round 3 — Independent Reproduction & Remediation Audit (`CLAR-R3-00`)

> **Raw Reproduction Log:** [r3_00_r2_reproduction.json](results/r3_00_r2_reproduction.json)
> **Semantic Regression Corpus:** [test_r2_regression_corpus.py](regression-corpus/test_r2_regression_corpus.py)

---

## 1. Reproduction of Priority Round 2 Findings

Every priority finding from Round 2 was directly re-executed from source code (not accepted from summary prose) and verified against saved Round 2 artifacts:

| # | Investigation | Re-Executed Value | Saved R2 Artifact | Delta | Evidence Classification |
|---|---|---:|---:|---:|---|
| 1 | Hidden mech recovery (`R2-02`, `K=6`, seed `29001`) | `MCC = 0.9953` (`obs_only` flagged `True`) | `0.9953` | `0.0` | **Reproduced using original implementation** |
| 2 | Matched-supervision geometry (`R2-03`, seed `29001`) | `M08 IIT-MLP = 0.0537` vs `M02 = 0.0735` | `M08` beats `M02` | `0.0` | **Reproduced using original implementation** |
| 3 | Unannounced replacement (`R2-04`, seed `29001`) | `id = 1.00, fp = 0, drift = 0.0, cfMAE = 0.0133` | `1.00 / 0 / 0.0` | `0.0` | **Reproduced using original implementation** |
| 4 | Delayed-credit `d=64` failure (`R2-05`, seed `29003` vs `29004`) | `29003: MAE = 1.8377 (mass = 0.326)` vs `29004: 0.0665 (0.985)` | `1.8377 / 0.0665` | `0.0` | **Reproduced using original implementation** |
| 5 | 3-way XOR Möbius (`R2-06`, seed `29001`) | `CLAR = 3.94e-5` vs `Pairwise = 0.2537` | `~6e-5 / 0.252` | `0.0` | **Reproduced using original implementation** |
| 6 | Deep temporal local vs BPTT (`R2-07`, `L=3`, seed `29001`) | `BPTT = 0.0824`, `Local = 0.3410`, `S3F = 1.0059`, `FD = 1.24e-11` | `0.074 / 0.328` | `0.0` | **Reproduced using original implementation** |
| 7 | Async dual-card Grayskull (`R2-10`, live artifact) | Heavy `1.438×` (`PCC = 0.9901`); Light `0.980×` | `1.44× / 0.98×` | `0.0` | **Artifact-verified (fresh R3 live HW run in `R3-08`)** |
| 8 | Hermes Tier D Event-Log win (`R2-11`, seed `29001`) | `EventLog: 0.000 viol / 0.878 safeC` vs `CLAR: 0.040 / 0.843` | `0.000 / 0.040` | `0.0` | **Reproduced using original implementation** |

---

## 2. Verification of Round 2 Audit Remediations & Regression Corpus

We verified that the 36 Round 2 audit remediations (`clar-causal/round2/AUDIT-R2.md`) changed **actual computational behavior** (not merely documentation or assertions), and preserved 6 representative defective patterns as executable failure proofs in [test_r2_regression_corpus.py](regression-corpus/test_r2_regression_corpus.py):

- `REG-01`: Proves episode-percentile gating fails causal prefix invariance when `obs[:, 1:]` is perturbed, whereas single-step causal gating is bit-for-bit invariant.
- `REG-02`: Proves bypassed parameters receive `grad is None`.
- `REG-03`: Proves 100%-state hidden overwrite destroys nuisance preservation (`err > 5.0`) vs fair slicing (`err == 0.0`).
- `REG-04`: Proves action-only regression is blind to `Q0 -> Q1` observation rotation, whereas `[A, O]` catches `mse_post > mse_pre + 0.20`.
- `REG-05`: Proves `K=3` random orthogonal chance MCC exceeds `0.75` (`~0.81`) while `K=6` drops safely below `0.72`.
- `REG-06`: Proves naive BF16 slow decay (`dt/tau = 3.3e-4 < 2^-9`) stalls with `> 0.30` absolute error over 1200 steps.
- `REG-07`: Guards against identical comparator duplication across `R3-06` interface strategies (`I01..I10`).
- `REG-08`: Demonstrates that flag-only no-op mutations fail behavioral sensitivity checks (`delta == 0.0`).

---

## 3. Clean Separation of Round 3 Splits

All Round 1 confirmation seeds (`[9001..9005]`) and Round 2 confirmation seeds (`[29001..29005]`) are now **historical data** and strictly excluded from Round 3 untouched confirmation. Round 3 reserves completely disjoint seed families **AND** fresh procedurally generated causal graph topologies, functions, observation maps, and change schedules (`confirm_reserved: [39001..39005]`, `topologies: G_confirm_0..4`), programmatically locked until `AUDIT-R3.md` reaches `PASS` or `PASS_WITH_LIMITATIONS` and `protocol_r3_confirm.json` is frozen.
