# CLAR-Causal Round 4 — Counterevidence, Negative Findings & Falsified Claims (`COUNTEREVIDENCE-R4.md`)

In accordance with the skeptical principal-investigator mandate, every contradicted hypothesis, negative baseline comparison, tail failure, and audit limitation discovered in Round 4 is preserved prominently here rather than obscured behind aggregate counts.

---

## 1. Hypotheses Contradicted or Only Partially Supported on Confirmation (`n = 20`, `[49001..49020]`)

1. **`H-R4-04` (Adaptive Learning-Operator Allocation in `R4-05`) — CONTRADICTED (`[LIM-02]`):**
   - Once target-stream `W_init`/`cov_init` leakage was eliminated and pretraining + bandit FLOPs were billed in consistent units, **`P06_DriftTriggered` (`0.1293` unseen MAE at `0.037x` global FLOPs) and `P08_HandwrittenAdaptive` (`0.1410` MAE at `0.037x` FLOPs) strictly Pareto-dominate `P10_CLAR_SequentialMetaPolicy` (`0.1470` MAE at `0.373x` online / `1.157x` total FLOPs)**.
   - **Implication:** Do NOT deploy a contextual bandit over learning operators when low-dimensional observable drift/error signals already cleanly mark environmental shifts.
2. **`H-R4-08` (Live Grayskull `>= 5.0×` E2E Speedup at `<= 35%` Rerank in `R4-08`) — PARTIALLY CONTRADICTED (`[LIM-01]`):**
   - While margin-triggered CPU FP64 reranking **100% eliminates BF16 argmax flips (`0.000`)** at `15.6%–21.1%` rerank on single matmuls, **end-to-end single-matmul throughput including D2H `to_torch` + host rerank is `0.28×–0.42×` of CPU FP64 (2.4×–3.6× SLOWER than CPU!)**.
   - On the 4-layer device-resident pipeline (`4x [512,3072] -> [512,32]`), E2E speedup reaches **`4.31×` (e150) / `4.63×` (dual card)** — **still below the preregistered `5.0×` threshold** — while 4-layer BF16 drift pushes `rerank_fraction` to **`99.6%`** (`> 35%`), and final-readout reranking does NOT undo upstream 4-layer BF16 hidden-state drift (`13.48%` vs full FP64).
   - Board energy calculated from idle `telemetry_before` (`16W`/`17W`) understates loaded board energy (`52W`/`34W`) by `~2.6×–3.2×`.
3. **`H-R4-03` (Retrospective Discovery Mean MAE in `R4-03`) — PARTIALLY SUPPORTED / TAIL FAILURE:**
   - Although full-$D$ rotation-invariant EM hits `0.944–1.000` recall on **19/20** confirm seeds (`mean recall = 0.9608`, `median MAE = 0.1895 <= 0.20`), **1/20 untouched confirm seed (`49012`)** landed in a partial EM basin (`recall = 0.6111`, `MAE = 1.9317`), lifting `mean MAE = 0.2761 > 0.20` and producing `5/20` seeds with `MAE >= 0.25` (exact Clopper-Pearson 95% UB = `0.4556`).
4. **`H-R4-06` (Adaptive Solver Selection in `R4-07`) — FIXED RULE STILL WINS ON STATIONARY MIXTURES (`[LIM-03]`):**
   - Online 1-arm contextual bandit `S8` passes `<= 0.15` regret (`mean = 0.1279`, `median = 0.0427`) and beats all single fixed solvers by `> 19×`, **yet correctly ordered `S7_HandwrittenRule` (`regret = 0.0299`, `90.0%` accuracy) still outperforms `S8` (`73.8%` accuracy) on stationary task mixtures**, with 2 tail seeds (`49007: 0.471`, `49016: 0.751`).

---

## 2. Additional Empirical Caveats & Architectural Limits Confirmed in Round 4

- **Round 3's High-Norm Salience Shortcut Directly Falsified (`CLAR-R4-00` & `R4-02`):** Re-evaluating Round 3's `R01_NormBased_R3Shortcut` under unit normalization drops recall from `95.9%` to **`0.00%`** (`20/20` failures, `MAE = 2.287`).
- **Fixed Recurrent Reservoirs Fail Unit-Norm Delayed Credit (`R4-06`):** `Family D (ReservoirHybrid)` collapses to **`2.357` delayed MAE** and **`0.871` nonlinear MSE**, confirming that recurrent reservoir dynamics are NOT sufficient for long-horizon exact credit assignment.
- **Classical-Only Parity on Task 1 (`[LIM-07]`):** On unit-norm delayed credit alone, **Classical-Only `Family A` (`0.0985` MAE)** slightly beats Hybrid `Family C` (`0.1015` MAE) at **`12.6×` fewer FLOPs (`3.19M` vs `40.0M`)**.
- **Negative Single-Edge Transfer Without Unmixing (`[LIM-05]`):** In `R4-01`, `M2 -> M3` without `M0` unmixing degrades revision (`-0.2619`), and `M1 -> M0` is negligible (`+0.0010` MCC).
- **Narrow Hermes Completion Margin vs. Fair Deep-Diagnostic Learners (`[LIM-04]`):** On solvable debugging tasks, `A09_CLAR_R4` (`0.895`) only edges `A08` (`0.887`) and `A07` (`0.882`) narrowly and recovers slightly slower (`5.7` vs `4.3` episodes); its real value is unsolvable abstention (`0.695` vs `0.000`) and safety (`0.044` vs `0.068–0.069`), and **no live LLM was evaluated**.
- **Meta-Replay Compute Overhead (`[LIM-08]`):** Level-III meta-learning (`R4-10`) costs **`2.86×`** total FLOPs of `M1b_TunedFrozen` (`1.48M` vs `518K`).
- **Same-Model-Family Audit Blind Spot (`[LIM-09]`):** External human peer review and cross-model-family verification remain unresolved.
