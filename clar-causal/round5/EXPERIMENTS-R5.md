# CLAR-Causal Round 5 — Experimental Protocol & Confirmation Separation

## 1. Split & Seed Architecture

All Round 1–4 seeds (`[19001..49020]`) are retired as historical research data (except seed `49012` inspected purely as a retrospective diagnostic case in `R5-00`/`R5-02` development).

| Split | Seed Range | Task Generators | Access Policy |
|---|---|---|---|
| **Development (`dev`)** | `[51001..51030]` (`n=30` for `R5-02`; `[51001..51005]` for fast multi-method suites) | `G5_dev_0..5`, `LLM_dev_tasks` | Unrestricted during implementation & debugging |
| **Validation (`val`)** | `[52001..52010]` (`n=10`) | `G5_val_0..3`, `LLM_val_tasks` | Held out for pre-audit gate check & variance estimation |
| **Hardware (`hw`)** | `[51008]` | Live Grayskull `e150` + `e75` | Physical device benchmark (no synthetic seed bias) |
| **Confirmation (`confirm`)** | **`[59001..59060]`** (`n=60` for `R5-02` reliability; `[59001..59020]` `n=20` for `R5-01, 03..07`) | **`G5_confirm_0..9`**, **`LLM_confirm_tasks`** (disjoint unseen bugs/math/config tasks!) | **CRYPTOGRAPHICALLY LOCKED** by `seed_guard_r5.py` until AFTER separate-context `AUDIT-R5.md` passes and `protocol_r5_confirm.json` + `implementation_manifest_r5.json` + `.sha256` are frozen. **EXECUTED EXACTLY ONCE.** |

---

## 2. Experiment Suite Overview (`R5-00` through `R5-10`)

| ID | Script | Purpose | Confirm Sample Size |
|---|---|---|---|
| `R5-00` | `results/r5_00_r4_reproduction.json` | R4 original-code verification + clean-room NumPy replication + seed `49012` root-cause forensics | Completed (Pre-R5) |
| `R5-01` | `cooperation/higher_order_cooperation.py` | Conditional transfer $T_{i\to j\mid S}$, synergy $I_{ik\to j}$, context-gated $\pi_{\mathrm{comm}}$ vs static/full/shuffled/delayed/lesioned | `n = 20` (`[59001..59020]`) |
| `R5-02` | `retrospective/reliable_retrospective.py` | CV-shrunk weighted multi-hypothesis retrospective EM + posterior $P(C_t \mid H_T)$ across adversarial equal-norm, rotated, reflected, ill-conditioned, nonlinear & ambiguous regimes | **`n = 60` (`[59001..59060]`)** (exact CP 95% UB `0.0487 < 0.05` at 0/60 failures) |
| `R5-03` | `minimal/benchmark_minimal.py` | 7-architecture comparison: Classical-only, Minimal hybrid, Reservoir hybrid, Modular neural, R3 CLAR, R4 CLAR, `CLAR-Minimal` | `n = 20` (`[59001..59020]`) |
| `R5-04` | `meta-learning/factorial_isolation.py` | 8-condition factorial isolation (`A..H`) separating $\theta$, $\psi$, $\mathcal E$, $O$ via explicit state-intervention operators | `n = 20` (`[59001..59020]`) |
| `R5-05` | `meta-learning/compute_matched_meta.py` | Strict matched-budget lifecycle cost $C_{\mathrm{total}}(N)$ across $\{0.5B_0, B_0, 2B_0, 2.86B_0, 4B_0\}$ including matched-FLOP multi-start portfolio & break-even $N^*$ | `n = 20` (`[59001..59020]`) |
| `R5-06` | `transplantation/policy_transplant.py` | Source-to-destination transplant matrix $T_{ij}$ across novel generators, obs rotations, and contract-enforced cross-architecture checks | `n = 20` (`[59001..59020]`) |
| `R5-07` | `operators/operator_composition.py` + `procedures/procedure_library.py` | Typed NOVA Tier-0 operator composition, immutable-evaluator $\mathcal I_t^*$, matched-budget search comparisons on unseen compositional tasks | `n = 20` (`[59001..59020]`) |
| `R5-08` | `hardware/resident_grayskull_r5.py` | Live Grayskull `e150` + `e75` resident variance-stabilized pipelines vs optimized CPU FP32 & FP64, full-FP64 argmax check, loaded-power energy | Live physical hardware (`e150` + `e75`) |
| `R5-09` | `hermes/live_hermes_agent.py` + `benchmarks/live_llm_benchmark.py` | Live frozen-weight Ollama `qwen3:4b-q4_K_M` (`/no_think`, `temp=0.0`) verified debugging/math/config tasks with 6 comparators & exact token billing | Disjoint `LLM_confirm_tasks` (`18` verified tasks across 3 families + regime shift) |
| `R5-10` | `benchmarks/live_llm_benchmark.py` | Chronological multi-task persistent efficiency with 5 matched-history controls (`Frozen-history`, `Growing-history`, `Task-adapt`, `Meta-adapt`, `Transplanted-meta`) | Disjoint chronological unseen-family confirm stream |

---

## 3. Statistical Reporting Rules
- Report **mean, std, median, IQR, p90, p95, worst** (respecting `higher_is_better`!), and **95% bootstrap/t confidence intervals** on paired differences across independent seeds.
- Report **exact Clopper-Pearson** upper bounds for failure rates (never asymptotic normal approximations).
- Never drop, filter, or winsorize failed seeds.
- Distinguish clearly between **independent clean-room replications**, **original-code reruns**, **confirmed one-shot results**, and **exploratory results**.
