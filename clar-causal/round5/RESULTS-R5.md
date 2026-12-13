# CLAR-Causal Round 5 — Complete One-Shot Confirmation Results (`RESULTS-R5.md`)

All results below are drawn verbatim from the untouched one-shot confirmation execution ([r5_suite_confirm.json](results/r5_suite_confirm.json), `578.6s`, executed ONCE after Pass-2 separate-context audit `PASS_WITH_LIMITATIONS` and SHA-256 freeze of `protocol_r5_confirm.json` + `implementation_manifest_r5.json`) and live physical Grayskull hardware measurements ([r5_08_resident_grayskull.json](results/r5_08_resident_grayskull.json)).

---

## Master Hypothesis Scorecard (`H-R5-01` through `H-R5-10`)

| ID | Experiment | Split / Sample Size | Verdict | Primary Confirmed Metric |
|---|---|---|---|---|
| **H-R5-01** | `R5-01` Cooperation | `confirm` (`n=20`, `[59001..59020]`) | **`CONFIRMED`** | Synergy $I_{M_0,M_2\to M_3} = +1.5488$ (CI `[+1.278, +1.834]`); $T_{M_2\to M_3\mid\varnothing}=-0.5058$; gated vs full `+0.1278` (CI `[+0.099, +0.163]`) |
| **H-R5-02** | `R5-02` Retrospective | `confirm` (`n=60`, `[59001..59060]`) | **`PARTIALLY_SUPPORTED`** | Zero catastrophic MAE (`worst=0.1958 < 0.35`, `mean=0.1332 < 0.15`, `nonlinear=0/60 CP 0.0487`); `2/60` recall `< 0.90` on `equal_norm` (`CP 0.1012`); ambiguous entropy `2.99×` (`abstain 98.8%`) |
| **H-R5-03** | `R5-03` `CLAR-Minimal` | `confirm` (`n=20`, `[59001..59020]`) | **`CONFIRMED`** | `CLAR-Minimal` MAE `0.5895` (`252k` FLOPs, `100%` blind pair discovery) beats `modular_neural` (`0.7466`, `184.1×` fewer FLOPs) & `classical_only` (`1.0919`) |
| **H-R5-04** | `R5-04` Factorial Isolation | `confirm` (`n=20`, `G5_confirm_*`) | **`PARTIALLY_SUPPORTED`** | `20/20` bit-exact isolation (`G == A` to `0.0`); `C` (`0.6091`) beats `B` (`0.6545`, CI `> 0`) & `F` (`0.9554`), but `C_vs_A` CI `[-0.012, +0.053]` crosses `0` and Hedge `H` (`0.6043`) edges `C` |
| **H-R5-05** | `R5-05` Compute-Matched | `confirm` (`n=20`, `G5_confirm_*`) | **`CONTRADICTED`** | `strong_tuned_frozen` (`0.6098`, `2.78×`) edges `clar_level_iii_meta` (`0.6108`, `3.08×`); `contextual_bandit` gets `0.6166` at `0.94×` (`breakeven_vs_bandit_strict = None`; `N*=40` vs portfolio) |
| **H-R5-06** | `R5-06` Transplantation | `confirm` (`n=20`, `G5_confirm_*`) | **`CONFIRMED`** | Off-diag $T_{ij} = +0.0105$ (CI `[+0.0020, +0.0205]`); cross-dim `8->12` rotated `+0.0208` (CI `[+0.0024, +0.0410]`); `320/320` zero-leakage; `100%` contract enforcement |
| **H-R5-07** | `R5-07` Typed Operators | `confirm` (`n=20`, `[59001..59020]`) | **`PARTIALLY_SUPPORTED`** | `100%` semantic type barrier; `ValidatedProcedureLibrary` `8.0` admitted / `12/12` reuse; `learned_composer_b2` (`0.1539`, `80` evals) beats fixed/random/bandit, ties `beam_b2` (`0.1592`, `67.4` evals; `beam_b2` wins unseen combo `0.2993` vs `0.3660`) |
| **H-R5-08** | `R5-08` Grayskull HW | Live `e150` + `e75` (`D=512..3072`) | **`PARTIALLY_SUPPORTED`** | Raw resident `HiFi4+RMSNorm` beats optimized CPU FP32 by `2.65×` (`D=2048`) to `4.80×` (`D=3072`) at measured loaded `59W`/`35W`; strict `0.0%` FP64 equivalence drops E2E to `0.35×` (`88.3%` rerank); single-process dual-card `1.03×` |
| **H-R5-09** | `R5-09` Live-LLM Advisor | Live `qwen3:4b-q4_K_M` (`18` tasks) | **`PARTIALLY_SUPPORTED`** | `clar_frozen`: `11/18` (`61.1%`, `2746` tok, `4.01` pass/1k) edges `unmodified_llm` (`10/18`, `2505` tok, `3.99` pass/1k) & beats RAG/ledger (`8/18`, `4032–4068` tok); `clar_minimal_adaptive` `10/18` (`55.6%`) |
| **H-R5-10** | `R5-10` Persistent Agent | Live `qwen3:4b-q4_K_M` (`18` stream) | **`CONTRADICTED`** | `frozen_history` (`10/18`, `2505` tok) matches `task_adapt`/`transplanted_meta` (`10/18`, `2580–2619` tok) and beats `meta_adapt` (`9/18`) & `growing_history` (`9/18`, `3807` tok) |

**Aggregate Tally:** **`3 CONFIRMED`**, **`5 PARTIALLY_SUPPORTED`**, **`2 CONTRADICTED`**.

---

## Verification & Integrity Artifacts
- **Frozen Confirmation Protocol:** [protocol_r5_confirm.json](protocols/protocol_r5_confirm.json) (`sha256sum -c`: `OK`)
- **Frozen Implementation Manifest:** [implementation_manifest_r5.json](protocols/implementation_manifest_r5.json) (`16` production modules hashed, `sha256sum -c`: `OK`)
- **Test Suites:** `35 / 35` Round 5 tests (`6` R4 regression corpus + `4` R5 unit tests + `25` production-boundary behavioral mutations `MUT-R5-01..25`) passing.
- **Empirical Diagrams:** `fig_r5_01..06.png` generated directly from confirmation JSONs.
