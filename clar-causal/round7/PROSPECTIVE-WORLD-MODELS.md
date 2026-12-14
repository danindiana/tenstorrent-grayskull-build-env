# Prospective Causal World Models (`CLAR-R7-02`)

**Status:** Confirmed experimental result (`H-R7-02` **CONFIRMED** with disclosed parametric basis caveat `MEDIUM-L1`)  
**Implementation:** [`world_models/prospective_models.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/world_models/prospective_models.py), [`environments/planning_benchmarks.py`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/environments/planning_benchmarks.py)  
**Primary Results:** [`results/r7_core_confirm.json`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/results/r7_core_confirm.json), [`diagrams/fig_r7_01_world_models_and_depth.png`](file:///home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/clar-causal/round7/diagrams/fig_r7_01_world_models_and_depth.png)

---

## 1. Formulation & Model Suite

Prospective planning requires estimating $P(S_{t+H} \mid H_t, do(a_{t:t+H-1}))$ rather than retrospective attribution $P(C_t \mid H_T)$. Round 7 evaluated **9** world model families across `5` untouched confirmation seeds (`confirm` split) over horizons $H \in \{1, 4, 8, 16, 32, 64, 128, 256\}$ plus a **confounded-observational-to-OOD-interventional** transfer test ($H=16$):

1. `empirical_table` (discretized transition histogram)
2. `factored_markov` (per-variable factored discrete/ridge transitions)
3. `dynamic_bayesian_network` (empirical conditional Gaussian DBN)
4. `linear_ssm` (ridge linear state-space model)
5. `recurrent_mlp` (backpropagation-trained multi-layer perceptron transition model)
6. `retrieval_transition` ($k$-NN cosine transition retrieval)
7. `learned_scm` (domain-agnostic BIC-penalized forward stepwise sparse structural causal model over full candidate pool `[all S, all A, all S_j*A_k, all tanh(S_j*A_k)]` — **no hardcoded DAG indices**)
8. `analytical_neural_residual` (sparse analytical SCM backbone + bounded neural residual corrector)
9. `oracle_transition` (exact ground-truth simulator; diagnostic upper bound only)

---

## 2. Horizon Scaling Results ($H = 1 \dots 256$, Untouched Confirmation)

Mean causal-target rollout MAE across `5` confirmation seeds (`r7_core_confirm.json`):

| World Model | $H=1$ | $H=4$ | $H=8$ | $H=16$ | $H=32$ | $H=64$ | $H=128$ | $H=256$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle_transition` *(upper bound)* | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.00000` |
| **`analytical_neural_residual`** | `0.00777` | `0.02600` | **`0.04432`** | **`0.08996`** | **`0.00999`** | **`0.05643`** | **`0.11473`** | **`0.04488`** |
| **`learned_scm`** | **`0.00659`** | **`0.01877`** | `0.06952` | `0.14797` | `0.01269` | `0.07237` | `0.15413` | `0.05369` |
| `linear_ssm` | `0.02860` | `0.09072` | `0.12617` | `0.24954` | `0.03559` | `0.09848` | `0.13678` | `0.05564` |
| `factored_markov` | `0.04304` | `0.13741` | `0.24641` | `0.56117` | `0.40639` | `0.35630` | `0.75292` | `0.70472` |
| `retrieval_transition` | `0.09820` | `0.17384` | `0.25118` | `0.48625` | `0.29306` | `0.38792` | `0.53610` | `0.59399` |
| `recurrent_mlp` | `0.29701` | `0.24491` | `0.35497` | `0.60291` | `0.31448` | `0.37437` | `0.61332` | `0.37152` |
| `dynamic_bayesian_network` | `0.13211` | `0.25986` | `0.39209` | `0.55034` | `0.36948` | `0.82980` | `0.66814` | `0.55134` |
| `empirical_table` | `0.11655` | `0.21061` | `0.48589` | `0.99015` | `0.98712` | `0.83594` | `1.02362` | `0.95835` |

**Key Observations:**
- Error does **not** grow monotonically to infinity because the dynamical system has contractive state decay; instead, error peaks on strongly actuated segments ($H=16, 128$) and partially contracts during quiescent phases ($H=32, 256$).
- `analytical_neural_residual` achieves the lowest learned MAE at every horizon $H \ge 8$ (`0.04488` at $H=256$ vs `0.37152` for `recurrent_mlp`, `0.59399` for `retrieval_transition`, and `0.95835` for `empirical_table`).
- Notably, simple `linear_ssm` is a surprisingly competitive conventional baseline (`0.05564` at $H=256$, `0.13678` at $H=128$, beating `learned_scm`'s `0.15413` at $H=128$!), reinforcing the need to evaluate out-of-distribution interventions where linear approximations break down.

---

## 3. Confounded-to-OOD Compositional Intervention Transfer ($H=16$)

Models trained on confounded observational data and evaluated on novel out-of-distribution action compositions (`confounded_to_ood_h16_mae`):

| World Model | Confounded-to-OOD $H=16$ MAE |
|---|---:|
| `oracle_transition` *(upper bound)* | `0.00000` |
| **`learned_scm`** | **`0.13974`** |
| **`analytical_neural_residual`** | **`0.14260`** |
| `linear_ssm` | `0.40490` |
| `empirical_table` | `0.51588` |
| `factored_markov` | `0.52119` |
| `dynamic_bayesian_network` | `0.71671` |
| `recurrent_mlp` | `1.23986` |
| `retrieval_transition` | `1.91092` |

- **Primary Contrast (`learned_scm` vs `recurrent_mlp`):** MAE reduction = **`1.10012`**, bootstrap 95% CI = **`[0.6691, 1.5199]`** (strictly positive; `learned_scm` also beats `linear_ssm` by `2.90×` and `retrieval_transition` by `13.67×`).
- **Permuted Dynamics Verification (`MUT-R7-03` & `R7-10`):** When causal parent indices are randomly permuted across held-out families, `learned_scm` still reduces world-model MAE from `0.31698` (frozen) to `0.05670` (adaptive, 95% CI reduction `[0.2155, 0.3087]`), proving discovery is not tied to variable ordering.

---

## 4. Belief-Space Value of Information (VoI)

Exact Bayesian belief-space VoI calculation over partially observed regimes (`r7_core_confirm.json`):

| Scenario | $V(\text{no diag})$ | $V(\text{with diag, gross})$ | Gross VoI | Diag Cost | Net VoI | Optimal Decision |
|---|---:|---:|---:|---:|---:|---|
| Cheap diagnostic | `0.550` | `0.928` | `+0.378` | `0.100` | **`+0.278`** | **DIAGNOSE (`true`)** |
| Expensive diagnostic | `0.550` | `0.928` | `+0.378` | `0.500` | **`-0.122`** | **ABSTAIN (`false`)** |

This verifies decision-theoretic information gathering: CLAR does not maximize information gain indiscriminately, executing diagnostics only when expected downstream decision improvement exceeds acquisition cost.

---

## 5. Disclosed Limitation (`AUDIT-R7` `MEDIUM-L1`)

While `LearnedSCMModel` performs genuinely domain-agnostic BIC-penalized stepwise structure discovery with zero hardcoded environment indices, its candidate feature library (`[S, A, S_j*A_k, tanh(S_j*A_k)]`) includes the `tanh(S_j*A_k)` basis family present in the ground-truth simulator. Consequently, `H-R7-02` is classified strictly as **sparse parametric dictionary causal identification**, not nonparametric universal function discovery.
