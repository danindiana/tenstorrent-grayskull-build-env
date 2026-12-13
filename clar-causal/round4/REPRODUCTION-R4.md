# CLAR-Causal Round 4 — Independent Round 3 Reproduction & Integrity Audit (`REPRODUCTION-R4`)

## 1. Priority Round 3 Reproduction Matrix (`CLAR-R4-00`)

Before building any Round 4 mechanisms, we re-executed Round 3's 8 priority results directly from Round 3 source code on historical Round 3 seed `39001` / `G_confirm_0` (`results/r4_00_r3_reproduction.json`) and audited all 3 passes of `AUDIT-R3.md`.

| # | Priority Finding | Re-Executed / Inspected Value | Saved R3 Value | Delta | Classification |
|---|---|---|---|---|---|
| 1 | Compositional Sufficiency (`R3-02`) | MCC `0.9646`, Delay MAE `0.0798`, `0` resets, `kappa_disc_del=0.0` | `0.9646`, `0.0798` | `0.0` | **Original-Code Reproduced Exact** *(modular isolation confirmed)* |
| 2 | Classical Spectral vs. Neural (`R3-09`) | CLAR `0.0798`, ClassicalSpectral `0.1033`, ModularBPTT `0.0838` | `0.1033` | `0.0` | **Original-Code Reproduced Exact** |
| 3 | Delayed Credit High-Norm Shortcut (`R3-04`) | Raw top-norm step-0 recall **`95.92%`** -> Unit-normalized **`0.00%`** | `0.1228` MAE | N/A | **Independently Falsified Shortcut Confirmed!** |
| 4 | Hybrid Local/Global Learning (`R3-05`) | BPTT `0.0848`, Hybrid-16 `0.1443` (`0.65×` sample FLOPs), Local `0.2195` | Match | `0.0` | **Original-Code Reproduced Exact** |
| 5 | Binary Higher-Order Discovery (`R3-03`) | `K=64`: CLAR `F1=1.000, MSE=1.3e-5` vs HierSparsity `F1=0.500` | Match | `0.0` | **Original-Code Reproduced Exact** *(binary Walsh only)* |
| 6 | Semantic Interface Adaptation (`R3-06`) | Orth rot: `CKA=1.000`, Raw `2.780`, Blind IIT `0.0065`; NL IIT `0.0940` | Match | `0.0` | **Original-Code Reproduced Exact** |
| 7 | BF16 Argmax Disagreement (`R3-08`) | `D=3072, HiFi4`: `PCC=0.9988`, `action_agree=0.875` (`12.5%` flip) | `12.5%` | `0.0` | **Inspected From Live R3 Hardware Artifact** *(re-executed live in `R4-08`)* |
| 8 | Handwritten Rule Superiority (`R3-10`) | `A02_DeterministicRule = 1.000` > `A09_CLAR = 0.922` > `A05_EventLog = 0.906` | Match | `0.0` | **Original-Code Reproduced Exact** |

## 2. Critical Scientific Gaps Carried Directly Into Round 4
1. **Modular coexistence $\neq$ cooperation:** In Round 3 `R3-02`, capabilities 1–4 had `Delta_k == 0.0` purely via disjoint parameter blocks (`R4-01` tests genuine directed transfer $T_{i\to j}$ against shuffled-message and lesion controls!).
2. **High-norm salience shortcut exposed (`95.9% -> 0.0%`):** Removing observation norm destroys Round 3's unsupervised `argmax(||obs - mu||)` initializer (`R4-02` & `R4-03` eliminate the norm shortcut and test true retrospective clue-A + clue-B discovery!).
3. **Binary Walsh narrowness:** `R4-04` generalizes sparse interaction discovery to continuous Hermite/Legendre polynomials, smooth nonlinearities, thresholds, and correlated/interventional inputs with explicit combinatorial cost accounting.
4. **Fixed schedules & handwritten rules:** `R4-05`, `R4-07`, `R4-09`, and `R4-10` replace fixed `q=16` correction schedules, fixed solvers, and handwritten `A02` rules with learned policies, semantic operator contracts, learned procedural rules, and Level-III meta-learning controlled against Level-I memory accumulation.
5. **BF16 `12.5%` argmax flips:** `R4-08` implements live physical Grayskull BF16 candidate generation + margin-triggered FP64 reranking.

## 3. Extended Semantic Regression Corpus (`6/6` Passing)
`regression-corpus/test_r3_regression_corpus.py` preserves 6 critical Round 3 defects (`R3-REG-01..06`: oracle signature leak, 8× replay FLOP undercount, mode-string evaluation cheat, no-op ablation/dict wipe, high-norm shortcut collapse under unit normalization, and PCC masking argmax flips). All 6 pass under `pytest`.

## 4. Fresh Untouched Round 4 Confirmation Partition
All Round 1 (`[9001..9005]`), Round 2 (`[29001..29005]`), and Round 3 (`[39001..39005]`, `G_confirm_0..4`) splits are strictly historical. Round 4 reserves fresh seeds `confirm: [49001..49020]` (20 confirmation seeds on lightweight experiments -> Rule-of-3 / Clopper-Pearson 95% upper failure bound `<= 0.139` for 0/20 failures!) and unseen topologies `G4_confirm_0..9`, hard-locked by `protocols/seed_guard_r4.py` until after independent adversarial audit (`AUDIT-R4.md`) and SHA-256 freeze of `protocol_r4_confirm.json` + implementation manifest.
