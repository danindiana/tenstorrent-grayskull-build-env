# CLAR-Causal Round 6: Causal Communication, Advisory Credit, & Heterogeneous Intelligence Augmentation

Round 6 investigates whether a persistent computational system can learn **when, what, and how** to communicate with an independently trained language model so that externally verified performance improves—treating communication itself as a causal intervention with vector-valued credit and first-class abstention.

---

## Key Confirmed Results (Untouched Confirmation, `N=100` Unique Tasks)

- **Baseline (`qwen3:4b-q4_K_M`):** `65/100 (65.0%)` across 5 independent families (`100/100` unique subtypes & prompts).
- **Conditional Causal Utility (`R6-01`):** `H_correct_novel` **`86/100 (+21/-0, p < 10^{-4})`** | `D_handwritten_procedural` `73/100 (+10/-2, p=0.0386)` | `G_correct_redundant` `75/100 (+10/-0, p=0.0019)` | `F_placebo` `66/100 (p=1.0)` | `I_misleading_v1` **`53/100 (+3/-15, p=0.0075)`**.
- **Selective Silence & Operational Benchmark (`R6-02`, `R6-08/09`):** Simple **`failure_triggered`** reached **`82/100 (+17/-0, p < 10^{-4})`** and **`clar_selective_post_fail`** reached **`81/100 (+16/-0, p < 10^{-4})`**, decisively beating `semantic_rag` (`65/100, +7/-7`), `exact_ledger` (`63/100, +5/-7`), `frozen_r5_clar` (`64/100`), and all pre-task learned gates (`64–67/100`). Per Section 26, **the simple failure-triggered rule is retained as the operational default**.
- **Encoding, Budget, & Timing (`R6-03`, `N=25`):** `minimal_procedure` matched `full_prose` (`21/25 = 84%`) with **48.4% fewer overhead tokens**; sharp compression knee at **`64` tokens** (`3.74` passes/1k tok); `POST_FIRST_FAIL` & `ADAPTIVE_LEARNED` hit **`24/25 (96%, +12/-0, p=0.0005)`** vs `RECIPIENT_REQUESTED` (`12/25`, `0` requests).
- **Historical vs. Communicative Dissociation (`R6-04`):** `corr(C_hist, V_comm) = -0.868`; all 7 ungated retrievers lost to silence (`57–63/100`).
- **Non-FastICA Cooperation (`R6-06A`, 20 seeds):** Both mechanisms confirmed sign-flipping synergy (`+0.3722` and `+1.4194`).
- **Contradicted Hypotheses (`R6-06B`, `R6-10`):** Compute-matched bounded meta-learning (`0.5039`) lost to `strong_tuned_frozen` (`0.5052`) at `54,400 == 54,400` ops; persistent online pre-task learning (`64/100`, `95%` abstention) lost to frozen controls (`68/100`) on novel 1-shot streams.
- **Behavioral Numerical Fidelity (`R6-07`, Live Grayskull `e150`/`e75`):** At $D=2048/3072$, `e150` (`2.15×–3.82×` vs idle CPU FP32) and `e75` (`2.32×`, `32 W`, `104.1 mJ/op`) keep external regret `0.0120–0.0141 ≤ 0.015` and `99.8%–100%` top-5 recall despite `13.3%–17.5%` argmax flips; Class A (`0/131` disagreements), Class B mixed rerank (`0.21×–0.42×`), and $D \le 1024$ stay on CPU.

---

## Navigation Index

### Core Summary & Governance
- [`FINAL-REPORT-R6.md`](FINAL-REPORT-R6.md) — Executive synthesis, all 20 Section 27 research questions (8-way epistemic classification), and updated Grayskull `e75`/`e150` future testing methodology
- [`RESULTS-R6.md`](RESULTS-R6.md) — Master confirmation scorecard and links to all 6 empirical figures
- [`COUNTEREVIDENCE-R6.md`](COUNTEREVIDENCE-R6.md) — All contradicted hypotheses, underpowered contrasts, and all 8 Pass-2 Audit limitations verbatim
- [`AUDIT-R6.md`](AUDIT-R6.md) — Separate-context adversarial review (`PASS_WITH_LIMITATIONS`)
- [`REPRODUCTION-R6.md`](REPRODUCTION-R6.md) & [`ROUND5-FAILURE-ANALYSIS.md`](ROUND5-FAILURE-ANALYSIS.md) — Bit-exact Round 5 reproduction (`18/18`) & forensic root causes

### Formal Specifications & Contracts
- [`SPEC-R6.md`](SPEC-R6.md) | [`HYPOTHESES-R6.md`](HYPOTHESES-R6.md) | [`ADVISORY-CREDIT.md`](ADVISORY-CREDIT.md) | [`CONSTRUCT-REGISTRY-R6.md`](CONSTRUCT-REGISTRY-R6.md) | [`FORMAL-SEMANTICS-R6.md`](FORMAL-SEMANTICS-R6.md) | [`CAUSAL-INFORMATION-LEDGER-R6.md`](CAUSAL-INFORMATION-LEDGER-R6.md) | [`INTERFACE-CONTRACT-R6.md`](INTERFACE-CONTRACT-R6.md) | [`STATISTICAL-DESIGN.md`](STATISTICAL-DESIGN.md) | [`EXPERIMENTS-R6.md`](EXPERIMENTS-R6.md)

### Experiment Reports (`R6-01` – `R6-10`)
- [`CAUSAL-COMMUNICATION.md`](CAUSAL-COMMUNICATION.md) (`R6-01` + Section 11 information-theoretic synthesis)
- [`SELECTIVE-COMMUNICATION.md`](SELECTIVE-COMMUNICATION.md) (`R6-02`)
- [`SEMANTIC-ENCODING.md`](SEMANTIC-ENCODING.md) (`R6-03A`) & [`COMMUNICATION-TIMING.md`](COMMUNICATION-TIMING.md) (`R6-03B`)
- [`HISTORICAL-ADVISORY-VALUE.md`](HISTORICAL-ADVISORY-VALUE.md) (`R6-04`)
- [`RECIPIENT-ADAPTATION.md`](RECIPIENT-ADAPTATION.md) (`R6-05`)
- [`COOPERATIVE-INTERACTIONS-R6.md`](COOPERATIVE-INTERACTIONS-R6.md) (`R6-06A`) & [`BOUNDED-META-LEARNING.md`](BOUNDED-META-LEARNING.md) (`R6-06B`)
- [`BEHAVIORAL-NUMERICAL-FIDELITY.md`](BEHAVIORAL-NUMERICAL-FIDELITY.md) (`R6-07`)
- [`HERMES-INTEGRATION-R6.md`](HERMES-INTEGRATION-R6.md) (`R6-08`) & [`HERMES-BENCHMARKS-R6.md`](HERMES-BENCHMARKS-R6.md) (`R6-09`)
- [`PERSISTENT-ADVISORY-LEARNING.md`](PERSISTENT-ADVISORY-LEARNING.md) (`R6-10`)

---

## Reproducing Tests & Integrity Checks

```bash
# Run all 35 core, differential, Round 5 regression, and 24 mandatory semantic mutation tests:
pytest -q clar-causal/round6/tests/ clar-causal/round6/mutation-tests/ clar-causal/round6/regression-corpus/

# Verify 100% SHA-256 integrity of frozen Round 6 implementation manifest:
python -c "import hashlib, json; from pathlib import Path; r=Path('clar-causal/round6'); m=json.load(open(r/'protocols/implementation_manifest_r6.json'))['files']; assert all(hashlib.sha256((r/k).read_bytes()).hexdigest()==v for k,v in m.items()); print(f'MANIFEST OK ({len(m)} files)')"

# Regenerate all 6 empirical confirmation figures:
python clar-causal/round6/diagrams/generate_r6_diagrams.py confirm
```
