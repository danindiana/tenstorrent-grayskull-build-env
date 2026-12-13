# CLAR-Causal Round 4 — Final Scientific Report (`FINAL-REPORT-R4.md`)
## Architectural Minimality, Cooperative Learning, and Adaptive Computational Allocation

**Central Round 4 Question:** *Can a persistent learning architecture acquire the ability to choose how it learns, rather than merely learning parameters within a predetermined computational architecture?*

**Short Answer:** **Partially — and with sharper boundaries than our initial neuromorphic reservoir hypothesis anticipated.** Across untouched one-shot confirmation (`n = 20`, seeds `[49001..49020]`) and live dual-card physical Tenstorrent Grayskull (`e150` + `e75`) hardware measurements:
- **What genuinely works:** Typed inter-module cooperative transfer surviving shuffled/lesion controls (`R4-01`), norm-free outcome-verified salience with `0/20` failures across all 5 adversarial regimes (`R4-02`, Clopper-Pearson 95% UB = `0.1391`), non-binary & actively deconfounded higher-order interaction discovery (`R4-04`), minimal analytical-neural hybrids matching end-to-end neural MSE at `236×` fewer FLOPs (`R4-06`), calibrated procedural abstention (`69.5%` vs `0%`) & lowest safety violations (`4.4%`) in sandboxed Python debugging (`R4-09`), and genuine Level-III continuous meta-learning beating **strong tuned frozen-$\psi$ Level-I** (`-0.1995` MAE, 20/20 seeds negative, 95% CI `[-0.228, -0.170]`) and Level-II bandits (`-0.0612`) on unseen multi-regime task generators (`R4-10`).
- **What failed or hit hard regimes (preserved verbatim):** Learned contextual bandits over learning operators (`R4-05`) are **strictly Pareto-dominated by simple observable drift triggers (`P06`, `10×–31×` cheaper FLOPs)**; correctly ordered handwritten rules (`S7`, `0.0299` regret) still outperform 1-arm online solver bandits (`S8`, `0.1279`) on stationary task mixtures (`R4-07`); fixed recurrent reservoirs collapse on unit-norm delayed credit (`2.357` MAE, `R4-06`); full-$D$ retrospective EM (`R4-03`) has `1/20` partial-convergence confirm tail (`seed 49012`, pulling mean MAE to `0.2761 > 0.20` despite median `0.1895` and `96.1%` recall); and live physical Grayskull (`R4-08`) is **PCIe-readback-bound (`0.28×–0.42×`) on single matmuls** and reaches `4.31×–4.63×` (below `5.0×`) on a 4-layer device-resident chain while requiring `99.6%` reranking (`[LIM-01]`).

---

## 1. Cryptographic Integrity & Audit Provenance

| Artifact | SHA-256 | Disposition / Role |
|---|---|---|
| `protocols/protocol_r4_dev.json` | `e4c3f5c35561...` *(verified `OK`)* | Frozen pre-dev seed & topology boundary |
| `AUDIT-R4.md` | `019f62a9243bd5df282d3dff618507c96cbf70a2864298415af1b7fb434a1c6e` | Separate-context Pass 1 (`HOLD`, 19 defects) -> Pass 2 (`PASS_WITH_LIMITATIONS`, 19/19 verified fixed) |
| `protocols/implementation_manifest_r4.json` | `2d5d68402445759addd6fb435c479b281e9705e6477c695ad9d9747ac8ebacdf` | Frozen SHA-256 manifest of all `18` Round 4 `.py` files |
| `protocols/protocol_r4_confirm.json` | `d7fcf5ce2d3f1ea971eb5bd0b85148c6bc60b5ea0b2428d422ade8801ae62d5e` | One-shot confirmation lock (`[49001..49020]`, `G4_confirm_0..9`, verified `OK`) |
| `pytest` (R4 isolated) | `34/34` passed | `6/6` R3 regression corpus + `8/8` R4 unit tests + `20/20` production-boundary behavioral mutations |

---

## 2. Explicit Answers to All 20 Final-Report Questions (Section 25)

Every answer below carries its mandatory 7-way scientific classification:
*Mathematical result* | *Independently reproduced result* | *Confirmed experimental result* | *Exploratory result* | *Contradicted hypothesis* | *Non-identifiable quantity* | *Unresolved question*.

1. **Which Round 3 results survived independent reproduction, and which shortcuts were exposed?**
   - *Classification:* **Independently reproduced result**.
   - *Evidence (`REPRODUCTION-R4.md`):* All 8 priority Round 3 numerical results reproduced with `0.0` delta match from original Round 3 code (`results/r4_00_r3_reproduction.json`). Crucially, direct testing falsified Round 3's delayed-credit salience mechanism: L2-norm-max step-0 recall collapses from `95.92%` (raw) to **`0.00%`** under unit normalization (`R3-REG-05`).
2. **Did CLAR demonstrate genuine cooperative learning beyond modular coexistence?**
   - *Classification:* **Confirmed experimental result** *(with `[LIM-05]`)*.
   - *Evidence (`R4-01`, `n=20`):* Yes on 3 of 5 tested edges: `M0->M2 (+1.3778)`, `M0->M3 (+0.5569)`, and `M3->M1 (+0.5605)`. Bidirectional cooperation (`C6`) beats `C7_ShuffledMsgControl` with 95% CIs excluding zero on all 3 downstream modules (`M1: -0.759`, `M2: -1.158`, `M3: -0.825`) and degrades sharply under post-training lesion (`C8`). Conversely, `M1->M0` is negligible (`+0.0010`) and isolated `M2->M3` without `M0` unmixing is negative (`-0.2619`).
3. **Can CLAR identify consequential historical events once the high-norm shortcut is completely eliminated?**
   - *Classification:* **Confirmed experimental result** *(with `[LIM-06]`)*.
   - *Evidence (`R4-02`, `n=20`):* Yes. `R08_CLAR_NormFreeHybrid` achieves **`0/20` failures** (exact Clopper-Pearson 95% UB = `0.1391`) across all 5 adversarial norm-free regimes (`E1/E2/E4: 0.0654`, `E3: 0.0829`, `E5_HighNormDecoy: 0.0769`, recall `0.997–0.998`), while Round 3's shortcut fails `20/20` (`2.29–2.32`) and unsupervised `R04_SemanticKNN` fails `20/20` on `E5_HighNormDecoy` (`1.886`, recall `19.8%`). Causal online salience $S(t \mid H_t)$ achieves bit-exact `0.0` future-perturbation error (`MUT-R4-02`).
4. **Can previously unremarkable events be discovered retrospectively from an exact ledger?**
   - *Classification:* **Confirmed experimental result (recall & median MAE) / Unresolved optimization tail (mean MAE)**.
   - *Evidence (`R4-03`, `n=20`):* Prospectively, Clue A is $\mathcal N(0, I_D)$ — **Non-identifiable quantity** online (`online_prospective recall = 0.0240`, chance `0.0256`, `MAE = 3.197`). Retrospectively via Clue B + exact ledger, full-$D$ rotation-invariant SVD Procrustes EM (zero hardcoded key dimensions) achieves **`mean recall = 0.9608`** (`19/20 >= 0.944`) and **`median MAE = 0.1895 <= 0.20`**, but `1/20` seed (`49012: recall = 0.611, MAE = 1.932`) raises `mean MAE = 0.2761` (`5/20` seeds `>= 0.25`, Clopper-Pearson 95% UB `0.4556`).
5. **Does higher-order interaction discovery generalize beyond binary Walsh-compatible variables?**
   - *Classification:* **Confirmed experimental result**.
   - *Evidence (`R4-04`, `n=20`, $K=16$):* Yes. Orthogonal polynomial expansion with exact OLS t-stat pruning (`|t| > 3.5`) + internal-val-guarded residual MLP solves Gaussian Hermite O3 (`F1=1.000, MSE=0.0079`), Uniform Legendre O3 (`F1=1.000, MSE=0.0094`), Smooth $\sin$ (`F1=0.980, MSE=0.1805`, `3.7×` better than poly), and Threshold Gate (`F1=1.000, MSE=0.0901`). Active `do(X)` breaks latent confounding in `G5`, dropping FDR from `0.5100` to **`0.0000`** and CF-MSE by **`153×`** (`2.264 -> 0.0148`). Combinatorial screening cost ($\binom{16}{2}=120, \binom{16}{3}=560$) is explicitly disclosed.
6. **Can CLAR learn when to apply local, replay, global, structural, or interface learning better than fixed or handwritten triggers?**
   - *Classification:* **Contradicted hypothesis** (`[LIM-02]`).
   - *Evidence (`R4-05`, `n=20`):* No on these 4-phase schedules. While `P10_CLAR` (`unseen MAE = 0.1470`) beats `P04_FixedPeriodic_16` (`0.1830`) and `P02_AlwaysLocal` (`0.2392`), simple observable triggers `P06_DriftTriggered` (`0.1293` MAE at `0.037×` global FLOPs) and `P08_HandwrittenAdaptive` (`0.1410` at `0.037×`) **strictly Pareto-dominate** `P10` (`0.373×` online / `1.157×` total FLOPs incl. pretraining).
7. **What is the truly minimal sufficient architecture after accounting for persistent state, training ledger, optimizer moments, and FLOPs?**
   - *Classification:* **Confirmed experimental result** *(with `[LIM-07]`)*.
   - *Evidence (`R4-06`, `n=20`):* **`Family C` (Analytical-Neural Minimal Hybrid)** — exact append-only ledger + closed-form norm-free spectral retrieval + analytical linear/polynomial causal solvers + compact 16-unit neural residual strictly for smooth nonlinearities (`del MAE = 0.1015, nl MSE = 0.1325, infB = 5.0 KB, fullB = 626 KB, 40.0M FLOPs`, `236×` fewer FLOPs than `Family B`). On Task 1 alone, **Classical-Only `Family A` (`0.0985`, `3.19M` FLOPs)** matches/edges `Family C` (`[LIM-07]`).
8. **Are fixed recurrent reservoirs or pure neural networks necessary for CLAR's core causal credit tasks?**
   - *Classification:* **Contradicted hypothesis** (for reservoirs & neural-only delayed credit).
   - *Evidence (`R4-06`, `n=20`):* Fixed 32-unit reservoirs (`Family D: del MAE = 2.357, nl MSE = 0.871`) and neural-only GRU (`Family B: del MAE = 2.358, 9.45B FLOPs`) both fail unit-norm delayed credit, and replacing the exact ledger with retrained delta-memory (`2.280`), GRU (`2.358`), or reservoir (`2.357`) collapses performance. Neural networks earn their cost **only** as compact nonlinear residuals (`Task 2`, `G3`, `G4`) — NOT as replacements for exact historical provenance or analytical causal solvers.
9. **Can CLAR adaptively select among heterogeneous mathematical and neural solvers without hidden task labels?**
   - *Classification:* **Confirmed experimental result (vs. fixed solvers & random) / Contradicted vs. correctly ordered fixed rule on stationary tasks (`[LIM-03]`)**.
   - *Evidence (`R4-07`, `n=20`):* Genuine 1-arm online contextual bandit `S8` achieves **`mean regret = 0.1279`** (`median = 0.0427`, passing `<= 0.15`), beating every single fixed solver (`2.46–3.60`) and `S6_RandomPortfolio (3.09)` by `> 19×`. However, correctly ordered `S7_HandwrittenRule` (`0.0299` regret, `90.0%` match) still outperforms `S8` (`73.8%`) when meta-feature thresholds are stationary.
10. **Do typed semantic operator contracts prevent invalid compositions that shape-checking misses?**
    - *Classification:* **Mathematical result** & **Confirmed experimental result**.
    - *Evidence (`operators/semantic_contracts_r4.py`, `R4-07`, `MUT-R4-08`, `MUT-R4-14`):* Yes. `SemanticTensor` and `compose_operators` statically and dynamically block `OBSERVATIONAL_CORR -> INTERVENTIONAL_EFFECT` despite identical tensor shapes (`20/20` confirm runs + unit/mutation tests), enforce explicit `uncertainty` on `POSTERIOR_DIST`, and use ordered `_PRECISION_RANK` (`int8 < bf16 < fp16 < fp32 < fp64`).
11. **Does margin-triggered CPU FP64 reranking eliminate Grayskull BF16 argmax flips, and where is the real hardware speedup crossover?**
    - *Classification:* **Confirmed experimental result (precision) / Contradicted hypothesis (`>= 5×` E2E speedup target, `[LIM-01]`)**.
    - *Evidence (`R4-08`, live physical `e150` + `e75`):* Margin-triggered FP64 reranking drives BF16 argmax flips to **`0.00%`** across all 6 single-matmul scales at **`15.6%–21.1%`** rerank fraction. However, single matmuls + D2H `to_torch` + host rerank are **PCIe-bound (`0.28×–0.42×` of CPU FP64)**. On a 4-layer device-resident chain, E2E speedup reaches **`4.31×` (e150) / `4.63×` (dual card)** — below `5.0×` — with `99.6%` rerank fraction and uncorrected upstream 4-layer BF16 hidden-state drift (`13.48%` vs full FP64).
12. **When is dual-card Grayskull (`e150` + `e75`) justified over single-card `e150` or host CPU FP64?**
    - *Classification:* **Confirmed experimental result (narrow regime)**.
    - *Evidence (`HARDWARE-R4.md`, `R4-08`):* Only for **chained, device-resident, wide-dimension (`D >= 2048, B >= 256`) multi-stream workloads** protected by `AsyncSnapshotGuard` (`+7.6%` E2E over 2× sequential e150 on 2-stream 4-layer chain; `1.43×–1.52×` on R3 pure device-resident heavy async). For small/minimal CLAR (`D <= 64`) or single readouts, **host CPU FP64 is strictly faster and exact**.
13. **Are the precision-aware reranking bounds deterministic worst-case guarantees?**
    - *Classification:* **Mathematical result (negative — probabilistic bound only)**.
    - *Evidence (`PRECISION-AWARE-COMPUTATION.md`):* No. $\hat\epsilon_{0.995}$ is an empirical quantile calibrated on a disjoint batch (`bound_type: "empirical_probabilistic_quantile_not_worst_case"`). It provides high-probability decision preservation in practice (`0.00%` observed flips) but cannot guarantee zero flips on arbitrary adversarial out-of-distribution inputs.
14. **Can CLAR learn and revise executable procedural expertise to beat Round 3's winning handwritten rule `A02` under realistic shifts?**
    - *Classification:* **Confirmed experimental result** *(with `[LIM-04]`)*.
    - *Evidence (`R4-09`, `n=20`):* Yes. On real sandboxed Python debugging tasks with Phase-1 exception masking, Phase-2 safety/unsolvable shifts, and Phase-3 unseen code families, `A02` collapses from `1.000` to `0.000` post-shift (`0.212` overall, `78.8%` safety violations) and `A03_ExactEventLog_FrozenPolicy` drops to `0.325`, while `A09_CLAR_R4` reaches **`0.895 ± 0.016`** (`+0.682` vs `A02`, `+0.569` vs `A03`, 95% CIs far above 0).
15. **How does `A09_CLAR_R4` compare against fair, non-handicapped neural and legacy CLAR advisors on Hermes?**
    - *Classification:* **Confirmed experimental result (abstention & safety) / Narrow margin on solvable completion (`[LIM-04]`)**.
    - *Evidence (`HERMES-EVALUATION-R4.md`, `n=20`):* Once `A04` and `A07` were fixed and given identical real runtime probes, `A09` (`0.895`) leads `A08` (`0.887`) and `A07` (`0.882`) narrowly on completion, ties `A08` on unseen families (`0.804`), and recovers slightly slower (`5.7` vs `4.3` episodes). Its decisive verified advantage is **calibrated `ABSTAIN` on unsolvable tasks (`69.5%` vs `0.0%` for all 9 baselines)** and **lowest safety violation rate (`4.4%` vs `6.8%–6.9%`)**. No live LLM was invoked.
16. **Did CLAR demonstrate genuine Level-III Learning-to-Learn distinct from Level-I knowledge accumulation and Level-II strategy bandits?**
    - *Classification:* **Confirmed experimental result** *(with `[LIM-08]`)*.
    - *Evidence (`R4-10`, `n=20`):* Yes — with zero shift-timestamp leakage. On unseen multi-regime held-out generators, `M3_Level3_CLAR_MetaLearner` (`0.8379` late MAE, `19.21` adapt steps) strictly outperforms `M1a_DefaultFrozen` (`-0.4655`), **strong `M1b_TunedFrozenPsi` (`-0.1995`, 20/20 seeds negative, CI `[-0.228, -0.170]`)**, and `M2_Level2_StrategyBandit` (`-0.0612`, CI `[-0.089, -0.034]`), at `2.86×` total FLOPs (`1.48M` vs `518K`).
17. **What quantities remain mathematically non-identifiable regardless of architecture?**
    - *Classification:* **Non-identifiable quantity**.
    - *Evidence (`IDENTIFIABILITY-R4.md`, `R4-03`, `R4-04 G5`, `R4-09`):* (a) Prospective online salience of Clue A when $p(X_{t_A}) \equiv p(X_{\mathrm{distractor}})$ (`R4-03`: online recall `0.024`); (b) causal interaction support from purely observational data under latent confounding $U \to (X, R)$ (`R4-04 G5`: observational `FDR = 0.510`); (c) under-specified external debugging specifications (`R4-09` unsolvable tasks -> require `ABSTAIN`); and (d) latent causal coordinates beyond permutation/sign/scale equivalence.
18. **How effective was the mandatory specification fidelity & behavioral mutation protocol?**
    - *Classification:* **Confirmed experimental result (with same-model-family caveat `[LIM-09]`)**.
    - *Evidence (`AUDIT-R4.md`):* Crucial! Our Pass 1 separate-context adversarial audit issued **`HOLD`** and caught 19 real defects — including shift-step leakage (`CRITICAL-01`), static probe shortcuts (`CRITICAL-02`), stale hardware reranking (`CRITICAL-03`), sabotaged Level-I defaults (`CRITICAL-04`), sham local-helper mutation tests (`CRITICAL-05`), and inverted `"worst"` reporting (`HIGH-05`) — that an initial 33/33 test suite missed! Remediating all 19 findings and converting all 20 mutations to production-boundary tests produced `34/34` passing tests and Pass 2 **`PASS_WITH_LIMITATIONS`**.
19. **What is the honest empirical reliability bound on our zero-failure confirmation claims?**
    - *Classification:* **Mathematical result**.
    - *Evidence (`reference/metrics_r4.py`, `R4-02`):* By exact one-sided Clopper-Pearson inversion ($1 - 0.05^{1/20}$), observing `0/20` failures (`R4-02` across all 5 adversarial regimes) bounds the true underlying failure probability at **`p <= 0.1391` (95% confidence)** — never claiming "0% failure probability" from finite seeds! Where `5/20` failures occur (`R4-03` at `MAE >= 0.25`), the exact Clopper-Pearson 95% upper bound is `0.4556`.
20. **What critical questions remain unresolved for Round 5 / real-world deployment?**
    - *Classification:* **Unresolved question**.
    - *Summary:* (1) Integrating CLAR-R4's minimal hybrid + typed procedural revision with a **live external LLM inside the real Hermes agent harness** on open-ended multi-file software engineering repositories (moving beyond synthetic/sandboxed single-function snippets); (2) scaling non-binary interaction discovery beyond $K=64$ without $\binom{K}{3}$ combinatorial blowup; (3) eliminating the `~5%` partial EM tail in `R4-03` retrospective discovery; (4) keeping multi-layer Grayskull BF16 hidden-state drift bounded (e.g., mixed FP32 accumulation on Tensix or periodic host resynchronization) to clear `>= 5×` end-to-end speedup; and (5) **independent external human peer review & cross-model-family auditing** (`[LIM-09]`).
