# CLAR-Causal Round 4 — Construct Registry (`CR4-01`..`CR4-15`) & 20 Behavioral Mutations

| ID | Construct | Mathematical Definition | Type / Dims / Units | Parents / Boundaries | Code Location | Falsification & Mutations |
|---|---|---|---|---|---|---|
| **CR4-01** | Directed Transfer Matrix | $T_{i\to j} = P_j(\mathcal A_{\mathrm{transfer}}) - P_j(\mathcal A_{\mathrm{isolated}})$ | `float64 [M, M]`, task units | Strictly matched data/info; survives shuffled-msg & lesion controls | `cooperation/cooperative_learning.py` | `MUT-R4-19` |
| **CR4-02** | Prospective Online Salience | $S(t \mid H_t) \in [0, 1]$ | `float64 [N, T]`, prob | Strictly causal prefix $H_t$; ZERO access to $X_{>t}$ or $R_T$ | `salience/adversarial_salience.py` | `MUT-R4-01`, `MUT-R4-02` |
| **CR4-03** | Retrospective Salience | $S(t \mid H_T),\ T > t$ | `float64 [N, T]`, prob | Replay-only; explicitly separated from online decision information | `salience/retrospective_discovery.py` | `MUT-R4-02`, `MUT-R4-12` |
| **CR4-04** | Generalized Orthogonal Basis Expansion | $f(x) = \sum_S f_S(x_S)$ (Hermite/Legendre/ANOVA/Walsh) | Sparse dict `{tuple: float}` | Discloses exact $\binom{K}{2}, \binom{K}{3}$ evaluations & measure assumptions | `interactions/generalized_discovery.py` | `MUT-R4-15` |
| **CR4-05** | Learning-Operator Policy | $\ell_t \sim \pi_{\mathrm{learn}}(\ell \mid S_t)$, $\ell \in \mathbb L$ | Contextual policy over 6 operators | Evaluated on future horizon utility + full FLOP/replay/opt-state cost | `learning-policies/adaptive_learning.py` | `MUT-R4-04`, `MUT-R4-07`, `MUT-R4-13` |
| **CR4-06** | Complete Resource Accounting Tuple | `(state_B, ledger_B, opt_B, flops, latency_ms, mJ)` | Frozen dict, bytes/FLOPs/ms/mJ | Includes optimizer moments & replay buffers, never neural state alone | `reference/metrics_r4.py`, `hybrid/minimality_benchmark.py` | `MUT-R4-05`, `MUT-R4-06`, `MUT-R4-13` |
| **CR4-07** | Semantic Tensor & Operator Contract | $\mathcal C_i = (D_i, R_i, P_i, Q_i, I_i)$ | `SemanticTensor`, `TypedOperator` | Rejects semantic kind mismatch even when array shapes are identical | `operators/semantic_contracts_r4.py` | `MUT-R4-08`, `MUT-R4-14`, `MUT-R4-15` |
| **CR4-08** | Adaptive Solver Policy | $O_t \sim \pi_{\mathrm{solver}}(O \mid H_t, Q_t, B_t)$ | Learned portfolio / bandit | Zero hidden task-family or solver-ID leakage | `solver-selection/adaptive_solver.py` | `MUT-R4-03`, `MUT-R4-10` |
| **CR4-09** | Solver Causal Credit | $C^{\mathrm{solver}}_{i,k} = \mathbb E[R_k \mid do(O_i), H_t] - \mathbb E[R_k \mid do(O_{\mathrm{ref}}), H_t]$ | `float64 [M_s, K_obj]` | Preserves multidimensional (accuracy, cost, latency) vector | `solver-selection/adaptive_solver.py` | `MUT-R4-07` |
| **CR4-10** | Learning-Operation Credit | $C^{\mathrm{learn}}_{\ell, k}(H) = \mathbb E[R_{k,t+1:t+H} \mid do(\ell_t), S_t] - \mathbb E[\cdot \mid do(L_{\mathrm{none}})]$ | `float64 [6, K_obj]` | Future-horizon utility, not immediate single-step loss only | `learning-policies/adaptive_learning.py` | `MUT-R4-07`, `MUT-R4-13` |
| **CR4-11** | Margin-Verified Precision Pipeline | $\hat s_a - \epsilon_a > \hat s_b + \epsilon_b$ (BF16 cand + FP64 rerank) | Live Grayskull + CPU FP64 | Distinguishes empirical quantile bounds from worst-case bounds | `hardware/precision_aware_grayskull.py` | `MUT-R4-16`, `MUT-R4-17` |
| **CR4-12** | Typed Procedural Knowledge | $\mathcal P_i = (\text{pre}, \text{actions}, \text{outcomes}, Q, \text{prov})$ | Restricted 9-op typed DSL | Compiled & verified on real sandboxed Python execution | `procedural/procedural_learner.py` | `MUT-R4-18` |
| **CR4-13** | Level-III Meta-Learning State | $\psi_{t+1} = M(\psi_t, \mathcal H_t)$ vs frozen $\psi_0$ (Level I) | Meta-parameters $\psi$ + history $\mathcal H_t$ | Must beat Level-I control having IDENTICAL accumulated history $\mathcal H_t$ | `meta-learning/level3_metalearner.py` | `MUT-R4-09`, `MUT-R4-11` |
| **CR4-14** | Persistent Hermes Advisory Harness | Sandboxed deterministic Python debugging harness + 10 advisors (no LLM weights modified or invoked) | 11 disaggregated KPIs | Advisory-only; chronological + unseen task families; real execution | `hermes/hermes_r4_eval.py` | `MUT-R4-10`, `MUT-R4-18` |
| **CR4-15** | Confirmation & Manifest Lock | `protocol_r4_confirm.json` + `AUDIT-R4.md` + manifest SHA-256 | Cryptographic guard | Blocks `[49001..49020]` & `G4_confirm_0..9` until signed freeze | `protocols/seed_guard_r4.py` | `MUT-R4-20` |

---

## 20 Mandatory Behavioral Mutation Tests (`mutation-tests/test_mutations_r4.py`)

Every mutation alters actual computational behavior (ZERO flag-only assertions):
1. `MUT-R4-01`: Leak high-norm causal-event labels into `R4-02` learner dict -> blocked by schema allowlist.
2. `MUT-R4-02`: Reveal future observations $X_{>t}$ during online salience $S(t \mid H_t)$ -> detected by causal prefix-invariance test.
3. `MUT-R4-03`: Supply hidden solver identity `true_solver_id` to `R4-07` solver selector -> blocked by schema allowlist.
4. `MUT-R4-04`: Supply oracle learning-operation choice `oracle_learn_op` to `R4-05` -> blocked by schema allowlist.
5. `MUT-R4-05`: Omitting analytical baselines from `R4-06` minimality suite -> caught by architectural family coverage check.
6. `MUT-R4-06`: Handicapping classical solver optimization (e.g., 100× over-regularization) -> detected by classical solver calibration check.
7. `MUT-R4-07`: Flattening multidimensional learning/solver credit vector into scalar -> collapses accuracy vs cost Pareto dominance.
8. `MUT-R4-08`: Replacing `POSTERIOR_DIST` with point estimate (`uncertainty=None`) -> rejected by `SemanticTensor` contract.
9. `MUT-R4-09`: Counting Level-I knowledge accumulation (frozen $\psi_0$) as Level-III meta-learning -> detected by Level-III vs Level-I delta test.
10. `MUT-R4-10`: Allowing hidden task-family routing key into `R4-07`/`R4-09`/`R4-10` -> rejected by strict schema allowlist.
11. `MUT-R4-11`: Silently resetting meta-learning state $\psi$ between tasks -> destroys cross-task adaptation speedup.
12. `MUT-R4-12`: Using evaluator-only oracle outcomes as learner inputs -> rejected by strict learner/oracle separation.
13. `MUT-R4-13`: Omitting replay or optimizer-state costs from `R4-05`/`R4-06` resource accounting -> detected by conservation audit.
14. `MUT-R4-14`: Composing semantically incompatible operators with identical tensor shapes (`OBSERVATIONAL_CORR` -> `INTERVENTIONAL_EFFECT`) -> rejected by `compose_operators`.
15. `MUT-R4-15`: Treating observational correlation as causal attribution under confounding -> fails interventional sign/bias check.
16. `MUT-R4-16`: Skipping FP64 precision verification on near-tied BF16 decisions -> causes measurable argmax flip rate (`> 10%`).
17. `MUT-R4-17`: Accepting stale hardware snapshots (`age > K_max` or wrong `model_epoch`) -> corrupts online state vs guarded state.
18. `MUT-R4-18`: Fabricating procedural outcomes without executing Python patches -> caught by mutating patch code and checking real unit-test pass/fail flip.
19. `MUT-R4-19`: Masking cross-module interference or shuffling inter-module messages -> collapses directed transfer $T_{i\to j}$ in `R4-01`.
20. `MUT-R4-20`: Accessing confirmation seeds `[49001..49020]` or `G4_confirm_0..9` before frozen protocol, `AUDIT-R4.md` hash, and manifest hash -> blocked by `seed_guard_r4.py`.
