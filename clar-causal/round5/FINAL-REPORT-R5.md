# CLAR-Causal Round 5 — Final Scientific & Engineering Report

**Program:** CLAR-Causal — Operational Intelligence, Transferable Meta-Learning, and Computational Self-Organization
**Audit Verdict:** `PASS_WITH_LIMITATIONS` (2-pass separate-context audit; same-model-family disclosure)
**One-Shot Confirmation:** Executed once on untouched `[59001..59060]`, `G5_confirm_0..9`, 18 live Ollama `qwen3:4b-q4_K_M` tasks, and live physical Tenstorrent Grayskull `e150` + `e75` (`3 CONFIRMED`, `5 PARTIALLY_SUPPORTED`, `2 CONTRADICTED`).

---

## Executive Synthesis

Round 5 asked two unforgiving questions:
1. **Scientific:** *Can a persistent computational learning substrate acquire transferable knowledge about how to learn ($\psi_t$), demonstrably separable from task knowledge ($\theta_t$), historical ledger ($\mathcal E_t$), and optimizer state ($O_t$), and justified under strictly matched total computational budgets?*
   - **Answer:** **Separability and cross-domain/cross-dimension transferability are CONFIRMED (`R5-06`), but compute-matched meta-learning superiority over strong tuned frozen baselines and zero-`C_meta` online bandits is CONTRADICTED (`R5-05`).** Pure meta-policy transfer ($\theta_0, \psi_{\mathrm{tr}}$) cleanly separates from task-weight transfer (`20/20` bit-exact isolation, `320/320` zero-leakage transplants, strictly positive off-diagonal transfer `+0.0105` and cross-dimension `8->12` rotated transfer `+0.0208`), and strictly beats naive task-weight transfer on rotated environments (`+0.0454`). However, once portfolio double-billing was fixed and `strong_tuned_frozen` was given matched tuning FLOPs, `strong_tuned_frozen` (`0.6098` at `2.78×` FLOPs) tied/edged `clar_level_iii_meta` (`0.6108` at `3.08×`), and a zero-`C_meta` `contextual_bandit` (`0.6166` at `0.94×` FLOPs) dominated FLOP efficiency across horizons $N \le 40$.
2. **Engineering:** *Can `CLAR-Minimal` measurably improve an actual live frozen-weight LLM agent without modifying its weights?*
   - **Answer:** **Defensive value (causal credit filtering + calibrated abstention) is CONFIRMED, operational accuracy gain over the unmodified LLM is PARTIALLY_SUPPORTED (`+1/18` task for `clar_frozen`), and persistent multi-task learning-to-learn from an empty ledger is CONTRADICTED (`R5-10`).** On live `qwen3:4b-q4_K_M` across 18 verified tasks, naive `exact_ledger` and `semantic_rag` actively harmed the LLM (`10/18 -> 8/18`, `+62%` tokens). `clar_frozen` avoided that harm and achieved the best overall accuracy and token efficiency (`11/18`, `4.01` pass/1k tok vs `10/18`, `3.99` unmodified), whereas online self-learning `meta_adapt` (`9/18`) and `transplanted_meta` (`10/18`) did not outperform `frozen_history` (`10/18`).

Meanwhile, three architectural pillars emerged **decisively stronger** in Round 5:
- **`CLAR-Minimal` (`H-R5-03: CONFIRMED`):** An exact append-only ledger + analytical drift-triggered RLS + blind online batch-ridge sparse pair screening (`100%` discovery on randomized pairs) + tiny 8-unit conditional residual achieved **`0.5895` MAE** vs `0.7466` for a heavy 64-unit modular neural net at **`184.1×` fewer FLOPs**, while decisively rejecting fixed random neural reservoirs (`1.398`–`1.553` MAE).
- **Nonadditive Cooperative Gating (`H-R5-01: CONFIRMED`):** Strictly blind `M0` FastICA with held-out 30% kurtosis calibration proved `+1.5488` synergy with Walsh `M2` (`-0.5058` negative transfer without `M0`), with context-gated $\pi_{\mathrm{comm}}$ beating always-on, isolated, shuffled, and delayed controls.
- **Catastrophic Tail Elimination (`H-R5-02: PARTIALLY_SUPPORTED`):** Historical seed `49012` was cured (`1.9317 -> 0.1995` MAE, `61.1% -> 97.9%` recall, exact `rank=4`), and across `300` confirmation runs (`n=60 × 5` regimes) worst `equal_norm` MAE was `0.1958` (`0` catastrophic MAE failures; `0/60` on `nonlinear_obs`; `2/60` minor recall dips `< 0.90` on `equal_norm`).

---

## Complete Answers to All 20 Section-26 Questions (Exact 8-Way Classification)

Every answer below uses the mandatory 8-way epistemic taxonomy:
*(1) Mathematical result · (2) Independently reproduced result · (3) Original-code reproduction · (4) Confirmed experimental result · (5) Exploratory result · (6) Contradicted hypothesis · (7) Non-identifiable quantity · (8) Unresolved question.*

1. **Q1 — Which Round 1–4 findings survived independent reproduction and audit?**
   - *Independently reproduced result & Original-code reproduction:* Clean-room NumPy directional SVD achieved `1.000` test recall on fresh seed `51001` (`REPRODUCTION-R5.md`). Original-code reruns reproduced R4-01 (`49001`), R4-03 (`49012`), and R4-10 (`49001`) to `0.0` delta. All R4 Pass-1 defects are permanently encoded in `regression-corpus/test_r4_regression_corpus.py` (`6/6` passing).

2. **Q2 — What caused Round 4's retrospective tail failure (seed `49012`) and did Round 5 eliminate tail failures reliably?**
   - *Mathematical result & Confirmed experimental result (partially supported):* Seed `49012` failed because in-sample MSE overfit `rank=5` when true mode 4 (`0.8014`) overlapped noise mode 5 (`0.6893`), and unweighted Procrustes gave noise mode 5 unit weight `1.0`. Internal 80/20 CV + bulk singular-value shrinkage + projected-subspace multi-hypothesis EM cured seed `49012` (`MAE 1.9317 -> 0.1995`, `recall 97.9%`, `rank=4`) and produced **zero catastrophic MAE failures across all 300 confirmation runs** (`worst equal_norm MAE = 0.1958`, `nonlinear_obs = 0/60 CP 0.0487`). However, `2/60` `equal_norm` seeds dipped slightly below `0.90` recall (`CP 95% UB = 0.1012 >= 0.05`), so strict `< 5%` failure rate at 95% confidence remains *Unresolved question* for recall-tight bounds.

3. **Q3 — Does inter-module cooperation exhibit genuine higher-order nonadditive structure?**
   - *Confirmed experimental result (`H-R5-01`):* Yes. Under strictly blind `M0` FastICA with held-out 30% kurtosis calibration (`n=20`), Walsh `M2 -> M3` produces `-0.5058` negative transfer without `M0`, `+1.0430` with `M0`, and **`+1.5488` synergistic interaction** (CI `[+1.2783, +1.8342]`). Context-gated $\pi_{\mathrm{comm}}$ beats always-on (`+0.1278`), isolated (`+0.4974`), shuffled (`+0.9495`), and delayed (`+1.0807`) controls.

4. **Q4 — Can `CLAR-Minimal` match or beat heavier neural/reservoir architectures at lower resource cost?**
   - *Confirmed experimental result (`H-R5-03`):* Yes. `CLAR-Minimal` (`0.5895` MAE, `252k` FLOPs, `100%` blind randomized pair discovery) beat `modular_neural` (`0.7466`, `184.1×` more FLOPs), `r4_proxy_modular_48` (`0.7576`), `classical_only` (`1.0919`), and fixed reservoirs (`1.398`–`1.553`). Fixed random neural reservoirs are **REJECTED** from the default operational design.

5. **Q5 — Can learning policy $\psi_t$ be cleanly separated from task knowledge $\theta_t$, ledger $\mathcal E_t$, and optimizer state $O_t$?**
   - *Mathematical result & Confirmed experimental result (partially supported):* Structurally, yes: all 10 explicit state-intervention operators preserve bit-exact component SHA-256 digests (`20/20` in `R5-04`, `320/320` in `R5-06`, `max_abs_diff(G, A) = 0.0`). Empirically, pure $\psi_{\mathrm{tr}}$ (`C: 0.6091`) strictly beat task-weight transfer (`B: 0.6545`, CI `[+0.0015, +0.0909]`) and mismatched control (`F: 0.9554`), though `C_vs_A` (`+0.0201`, CI `[-0.0120, +0.0531]`) crossed zero on `n=20` and Hedge `H` (`0.6043`) edged `C`.

6. **Q6 — Does meta-learning retain an advantage under strictly matched total lifecycle compute?**
   - *Contradicted hypothesis (`H-R5-05`):* No. Under strict $C_{\mathrm{total}}(N) = C_{\mathrm{meta}} + \sum C_{\mathrm{adapt},i}$ conservation (`n=20`), matched-tuning `strong_tuned_frozen` (`0.6098` at `2.78×` FLOPs) edged `clar_level_iii_meta` (`0.6108` at `3.08×`), `contextual_bandit` achieved `0.6166` at `0.94×` FLOPs (`breakeven_vs_bandit_strict = None`), and `clar_level_iii_meta` only broke even against the 3-expert portfolio at `N* = 40`.

7. **Q7 — Can a learned meta-policy $\psi_i$ be transplanted cleanly to novel domains and different dimensions?**
   - *Confirmed experimental result (`H-R5-06`):* Yes, with regime selectivity. Across `320/320` zero-leakage transplants (`n=20`), off-diagonal novel-domain transfer was `+0.0105` (CI `[+0.0020, +0.0205]`), cross-dimension `dim=8 -> rotated dim=12` transfer was `+0.0208` (CI `[+0.0024, +0.0410]`), and `MetaPolicyContract` rejected `100%` of incompatible transplants. However, transfer into `D1_moderate_shift_d8` was mildly negative (`-0.008` to `-0.010`).

8. **Q8 — Can CLAR discover valid typed operator compositions without privileged solver labels?**
   - *Confirmed experimental result (partially supported, `H-R5-07`):* Semantic type barriers (`100%`, `MUT-R5-14`), multidimensional Pareto preservation (`3.95` non-dominated pipelines, `MUT-R5-13`), and `ValidatedProcedureLibrary` admission (`8.0` admitted, `12/12` reuse, `0` evaluator tampering) were confirmed. `learned_composer_b2` (`0.1539`) beat fixed/random/bandit baselines, but at `N=12` (`80` total lifecycle evals) `beam_b2` (`0.1592`, `67.4` evals) matched overall and beat it on the unseen combination family (`0.2993` vs `0.3660`).

9. **Q9 — Can an immutable external evaluator enforce safe procedural self-organization?**
   - *Mathematical result & Confirmed experimental result:* Yes. Cryptographic source+bytecode digest sealing (`ImmutableEvaluator`) blocked `100%` of tampering attempts (`MUT-R5-25`) with `0` violations across `20` confirmation seeds.

10. **Q10 — Where does live Tenstorrent Grayskull hardware genuinely beat optimized CPU FP32?**
    - *Confirmed experimental result (partially supported, `H-R5-08`):* Raw device-resident `HiFi4 + RMSNorm` on `e150` beats optimized CPU FP32 by **`2.65×` (`D=2048`) to `4.80×` (`D=3072`)** (`2.85×` over per-layer PCIe readback, measured loaded power `59 W` `e150` / `35 W` `e75`). Conversely, small dims ($D \le 1024$) lose to CPU FP32 (`0.28×`–`0.86×`), single-process dual-card overlap is only `1.03×`, and enforcing strict `0.0%` full-FP64 argmax equivalence across 4 BF16 layers triggers `75%–88%` CPU FP64 reranking, dropping E2E speedup to **`0.35×` vs CPU FP32**.

11. **Q11 — Does a detachable zero-execution-authority CLAR advisor improve a live frozen-weight LLM?**
    - *Confirmed experimental result (partially supported, `H-R5-09`):* On 18 live verified `qwen3:4b-q4_K_M` tasks, `clar_frozen` achieved the highest completion and token efficiency (`11/18 = 61.1%`, `2746` tok, `4.01` pass/1k) vs `unmodified_llm` (`10/18`, `2505` tok, `3.99` pass/1k), `handwritten_rule_advisor` (`11/18`, `3385` tok, `3.25` pass/1k), and naive `exact_ledger`/`semantic_rag` (`8/18`, `4032–4068` tok, `1.97–1.98` pass/1k). However, `+1/18` over unmodified is modest, and `clar_minimal_adaptive` dropped back to `10/18`.

12. **Q12 — Does CLAR improve persistent multi-task learning efficiency on a live LLM beyond history accumulation?**
    - *Contradicted hypothesis (`H-R5-10`):* No. Starting from an empty ledger on the 18-task live confirmation stream, `frozen_history` (`10/18`, `2505` tok) matched `task_adapt`/`transplanted_meta` (`10/18`) and beat `meta_adapt` (`9/18`) and `growing_history` (`9/18`, `3807` tok).

13. **Q13 — Which causal quantities remain fundamentally non-identifiable under observational/ambiguous regimes?**
    - *Non-identifiable quantity:* (a) Unobserved confounding without instruments/frontdoor (`dev_math_01`, `cfm_math_01`); (b) duplicate-event retrospective attribution (`ambiguous_nonidentifiable` in `R5-02`, where `ReliableRetrospectiveInferer` preserves `2.99×` higher entropy and abstains `98.8%`); (c) orthogonal rotation of isotropic Gaussian latents in `R5-01` (where blind `M0` held-out kurtosis correctly flags non-identifiability and suppresses `M2 -> M3`).

14. **Q14 — Did Round 5 enforce genuine specification fidelity rather than toy mutation tests?**
    - *Confirmed experimental result:* Yes. Pass-1 separate-context audit caught 4 weak mutations (`MUT-R5-02, 06, 07, 12`) and a real sandbox `KeyError: '__import__'` defect (`CRITICAL-01`). All 25 mutations now test live production validators and boundaries (`35/35` passing, verified in Pass 2).

15. **Q15 — Is a neural reservoir still justified as CLAR's core learning substrate?**
    - *Contradicted hypothesis:* No. Across Rounds 3–5, fixed random neural reservoirs consistently lost on both accuracy (`1.398`–`1.553` MAE in `R5-03`) and compute (`60×`–`184×` overhead). CLAR's empirically justified substrate is **`CLAR-Minimal`**: exact ledger + analytical operators + targeted tiny learned residuals.

16. **Q16 — When is Level-III meta-learning justified over Level-I/II methods?**
    - *Confirmed experimental result:* Only when (a) source/target task families share nonstationary learning dynamics across rotated/different-dimension feature spaces (`R5-06` cross-dim transfer `+0.0208`) AND (b) deployment horizon is sufficiently long (`N >= 40`) to amortize $C_{\mathrm{meta}}$ against ensembles — and even then, lightweight zero-`C_meta` contextual bandits (`0.94×` FLOPs) remain formidable competitors.

17. **Q17 — What are the main remaining hardware-software gaps for Tenstorrent Grayskull?**
    - *Unresolved question:* Eliminating the `75%–88%` host FP64 reranking penalty on deep BF16 chains (requires either mixed-precision FP32 accumulation not natively fast on Grayskull, shallow readout architectures, or workloads tolerant of `~10%` argmax drift) and building coarse-grained multi-process asynchronous `e75` queues without UMD device-enumeration lock contention.

18. **Q18 — What was learned from testing a real frozen local LLM instead of a synthetic agent stub?**
    - *Confirmed experimental result:* Real small frozen LLMs (`qwen3:4b-q4_K_M`) are **highly sensitive to noisy prompt injection**: naive RAG and verbatim ledgers degraded accuracy by `-11.1%` while burning `+62%` more tokens. Calibrated abstention (`72%–89%` abstain rate) is therefore MORE operationally valuable than aggressive advice generation.

19. **Q19 — What external systems or verification layers remain absent in this environment?**
    - *Unresolved question (disclosed limitation):* External `hermes` CLI binary, `Papergraph Intelligence Service`, NVIDIA GPU driver, and independent human / cross-model-family auditing were unavailable in this environment.

20. **Q20 — What is the disciplined next step for CLAR-Causal if a Round 6 is pursued?**
    - *Exploratory recommendation / Unresolved question:* (1) Freeze `CLAR-Minimal` (CPU FP64 default + exact ledger + blind sparse screening + calibrated abstention) as the canonical operational substrate; (2) test `CLARMinimalAdvisor` on **larger coding/reasoning LLMs (32B+) and multi-turn repo-level tasks** where self-verified episodic hints generalize better than 1-line expressions on a 4B model; and (3) treat meta-learning as an **amortized offline policy compiler** only when deployment horizons exceed `N > 50` tasks and strictly benchmarked against zero-`C_meta` online contextual bandits.
