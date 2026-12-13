# CLAR-Causal Round 5: Operational Intelligence, Transferable Meta-Learning, and Computational Self-Organization

Round 5 transitions the CLAR-Causal research program from isolated synthetic mechanisms toward a **minimal, empirically justified operational substrate (`CLAR-Minimal`)**, rigorous **factorial separation of task knowledge ($\theta_t$) vs learning policy ($\psi_t$) under strictly matched lifecycle compute**, **live physical Tenstorrent Grayskull (`e150` + `e75`) resident hardware pipelines**, and **100% live frozen-weight local LLM (`qwen3:4b-q4_K_M`) advisory augmentation**.

---

## Executive Scorecard (Untouched One-Shot Confirmation)

Executed **once** on cryptographically locked confirmation seeds `[59001..59060]`, `G5_confirm_0..9`, 18 live verified `qwen3:4b-q4_K_M` tasks, and physical Grayskull `e150` + `e75` after a 2-pass separate-context adversarial audit (`Pass 1: HOLD` -> 15 defects fixed -> `Pass 2: PASS_WITH_LIMITATIONS`):

- **`3 CONFIRMED`:** `H-R5-01` (Higher-Order Cooperation Synergy `+1.5488`), `H-R5-03` (`CLAR-Minimal` `184.1×` FLOP reduction + `100%` blind pair discovery), `H-R5-06` (Zero-Leakage Cross-Domain & Cross-Dimension `8->12` Meta-Policy Transplantation).
- **`5 PARTIALLY_SUPPORTED`:** `H-R5-02` (`n=60` Retrospective Reliability: zero catastrophic MAE, `0/60` on `nonlinear_obs`, `2/60` minor recall dips on `equal_norm`), `H-R5-04` (Bit-exact $\theta$/$\psi$ separation, `C` beats `B`/`F`, `C_vs_A` CI crosses 0), `H-R5-07` (Typed Operators + `ImmutableEvaluator`, `beam_b2` matches overall & wins unseen combo), `H-R5-08` (Grayskull `e150` `4.80×` raw vs CPU FP32 at `59W`, `0.35×` under strict `0.0%` FP64 rerank), `H-R5-09` (Live LLM `clar_frozen` `11/18` best & `4.01` pass/1k vs `10/18` unmodified & `8/18` RAG/ledger; adaptive `10/18`).
- **`2 CONTRADICTED`:** `H-R5-05` (Compute-Matched Meta-Learning: matched `strong_tuned_frozen` & `0.94×` `contextual_bandit` match/dominate CLAR-L3), `H-R5-10` (Persistent Live-LLM Learning-to-Learn: `frozen_history` `10/18` matches `transplanted_meta` `10/18` and beats `meta_adapt` `9/18`).

---

## Empirical Confirmation Diagrams

| Cooperation Synergy (`R5-01`) | Retrospective Reliability `n=60` (`R5-02`) |
|---|---|
| ![R5-01](diagrams/fig_r5_01_cooperation_synergy.png) | ![R5-02](diagrams/fig_r5_02_retrospective_n60_reliability.png) |

| `CLAR-Minimal` Pareto & Factorial (`R5-03`, `R5-04`) | Compute-Matched Lifecycle & Transplant (`R5-05`, `R5-06`) |
|---|---|
| ![R5-03-04](diagrams/fig_r5_03_minimal_pareto_and_meta_isolation.png) | ![R5-05-06](diagrams/fig_r5_04_compute_matched_lifecycle_and_transplant.png) |

| Typed Operators & Live Ollama LLM (`R5-07`, `R5-09`) | Live Grayskull `e150`+`e75` Resident HW (`R5-08`) |
|---|---|
| ![R5-07-09](diagrams/fig_r5_05_live_llm_hermes_and_operators.png) | ![R5-08](diagrams/fig_r5_06_grayskull_resident_hardware.png) |

---

## Quickstart & Verification

```bash
# 1. Load workspace environment
source env.sh

# 2. Run the 9-step CLAR-Minimal state-isolation demonstration
python3 clar-causal/round5/minimal/clar_minimal.py

# 3. Verify all 35 Round 5 tests (6 R4 regressions + 4 unit tests + 25 behavioral mutations)
pytest -q clar-causal/round5/regression-corpus/ clar-causal/round5/tests/ clar-causal/round5/mutation-tests/

# 4. Verify frozen cryptographic protocol & implementation manifest checksums
(cd clar-causal/round5/protocols && sha256sum -c protocol_r5_dev.json.sha256 protocol_r5_confirm.json.sha256 implementation_manifest_r5.json.sha256)
```

---

## Key Documents
- **Synthesis & Verdicts:** [FINAL-REPORT-R5.md](FINAL-REPORT-R5.md) (all 20 Section-26 questions) · [RESULTS-R5.md](RESULTS-R5.md) · [COUNTEREVIDENCE-R5.md](COUNTEREVIDENCE-R5.md) · [AUDIT-R5.md](AUDIT-R5.md)
- **Prior Consolidation:** [EVIDENCE-REGISTRY-R5.md](EVIDENCE-REGISTRY-R5.md) · [REPRODUCTION-R5.md](REPRODUCTION-R5.md) · [ARCHITECTURAL-DISPOSITIONS.md](ARCHITECTURAL-DISPOSITIONS.md)
- **Specifications:** [SPEC-R5.md](SPEC-R5.md) · [CONSTRUCT-REGISTRY-R5.md](CONSTRUCT-REGISTRY-R5.md) · [FORMAL-SEMANTICS-R5.md](FORMAL-SEMANTICS-R5.md) · [CAUSAL-INFORMATION-LEDGER-R5.md](CAUSAL-INFORMATION-LEDGER-R5.md) · [INTERFACE-CONTRACT-R5.md](INTERFACE-CONTRACT-R5.md) · [HYPOTHESES-R5.md](HYPOTHESES-R5.md) · [EXPERIMENTS-R5.md](EXPERIMENTS-R5.md) · [LEARNING-LEVELS.md](LEARNING-LEVELS.md)
- **Investigation Reports:** [CLAR-MINIMAL.md](CLAR-MINIMAL.md) · [COOPERATIVE-INTERACTIONS.md](COOPERATIVE-INTERACTIONS.md) · [RETROSPECTIVE-RELIABILITY.md](RETROSPECTIVE-RELIABILITY.md) · [META-LEARNING-IDENTIFICATION.md](META-LEARNING-IDENTIFICATION.md) · [META-POLICY-TRANSPLANT.md](META-POLICY-TRANSPLANT.md) · [COMPUTE-MATCHED-META-LEARNING.md](COMPUTE-MATCHED-META-LEARNING.md) · [OPERATOR-COMPOSITION.md](OPERATOR-COMPOSITION.md) · [PROCEDURE-LIBRARY.md](PROCEDURE-LIBRARY.md) · [RESIDENT-HARDWARE.md](RESIDENT-HARDWARE.md) · [HERMES-INTEGRATION.md](HERMES-INTEGRATION.md) · [HERMES-BENCHMARKS.md](HERMES-BENCHMARKS.md) · [PERSISTENT-AGENT-LEARNING.md](PERSISTENT-AGENT-LEARNING.md) · [RESEARCH-LOG-R5.md](RESEARCH-LOG-R5.md)
