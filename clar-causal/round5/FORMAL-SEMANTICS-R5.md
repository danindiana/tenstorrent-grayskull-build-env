# CLAR-Causal Round 5 — Formal Semantics & Mathematical Contracts

This document specifies the mathematical semantics of all Round 5 state transitions, causal attribution estimands, resource-accounting identities, and state-intervention operators.

---

## 1. Decomposed Persistent State Space (`CR5-01`..`CR5-04`)

A `CLAR-Minimal` instance maintains a strictly factored seven-component state:
$$
\mathcal S_t = (\theta_t, \psi_t, \mathcal E_t, O_t, \mathcal G_t, \mathcal I_t^*, \mathcal B_t)
$$
where:
- $\theta_t$: **Task knowledge state** (model weights, residual network parameters, estimated task-specific linear/polynomial parameters, cached task representations).
- $\psi_t$: **Meta-learning policy state** (learning-rate / forgetting-factor parameters $\gamma$, regularization $\lambda$, drift sensitivity $\tau_{\mathrm{drift}}$, solver/operator preference priors $w_{\mathrm{solver}}$, communication-gate parameters $\pi_{\mathrm{comm}}$, replay trigger thresholds).
- $\mathcal E_t$: **Exact append-only event ledger** $\{(e_k, t_k, c_k, a_k, y_k, p_k)\}_{k=1}^{|\mathcal E_t|}$ with immutable event IDs and provenance hashes.
- $O_t$: **Optimizer state** (RLS inverse covariance $P_t$, Adam moments $(m_t, v_t)$, step counters).
- $\mathcal G_t$: **Causal hypothesis set** (candidate causal graphs, unmixing bases, posterior probabilities $P(G \mid H_t)$).
- $\mathcal I_t^*$: **Validated procedure library** (immutable-evaluator verified executable operator compositions and advisory procedures).
- $\mathcal B_t$: **Cumulative resource budget ledger** (FLOPs, native-`.nbytes` memory, wall-clock milliseconds, LLM prompt/completion tokens, failed-attempt expenditures).

### 1.1 Fundamental Separation Laws
1. **Task update** depends on $(\theta_t, O_t, \mathcal E_t, \mathcal D_t)$ parameterized by $\psi_t$ and MUST NOT mutate $\psi_t$:
   $$(\theta_{t+1}, O_{t+1}) = L_{\psi_t}(\theta_t, O_t, \mathcal E_t, \mathcal D_t).$$
2. **Meta-policy update** operates on meta-history $\mathcal H_t$ (performance summaries, adaptation curves, drift diagnostics) without storing task-specific weights inside $\psi_t$:
   $$\psi_{t+1} = M(\psi_t, \mathcal H_t).$$
3. **Orthogonality under intervention:** Every state-intervention operator $\mathcal O \in \{\text{FREEZE\_TASK}, \text{FREEZE\_META}, \text{RESET\_TASK}, \text{RESET\_META}, \text{TRANSPLANT\_META}, \text{TRANSPLANT\_TASK}, \text{CLEAR\_LEDGER}, \text{RESTORE\_LEDGER}, \text{RESET\_OPTIMIZER}, \text{TRANSPLANT\_OPTIMIZER}\}$ mutates ONLY its target component(s) and leaves all other components bit-identical (verified by SHA-256 component digests).

---

## 2. Higher-Order Cooperative Transfer (`CR5-05`, `CR5-06`)

Let $\mathcal M = \{M_0, M_1, M_2, M_3\}$ denote computational mechanisms and $P_j(S)$ the downstream behavioral performance of mechanism $j$ when active upstream set $S \subseteq \mathcal M \setminus \{j\}$ is enabled (higher-is-better sign convention).

- **Conditional directed transfer:**
  $$T_{i \to j \mid S} = P_j(S \cup \{i\}) - P_j(S).$$
- **Pairwise cooperative interaction (synergy / antagonism):**
  $$I_{ik \to j} = P_j(\{i, k\}) - P_j(\{i\}) - P_j(\{k\}) + P_j(\varnothing).$$
  - $I_{ik \to j} > 0$: **Synergistic cooperation** (e.g., `M0` unmixing unlocks positive `M2 -> M3` transfer that is negative when `M0` is absent).
  - $I_{ik \to j} < 0$: **Redundant or antagonistic interaction**.
- **Context-dependent communication gate:**
  $$g_{ij,t} = \pi_{\mathrm{comm}}(i, j, S_t) \in \{0, 1\},$$
  which conditions message transmission on observable upstream calibration/availability diagnostics (never hidden ground truth) and deducts explicit message-encoding/adaptation cost $c_{\mathrm{comm}}$.
- **Mandatory falsification controls:** Any positive $T_{i\to j\mid S}$ or $I_{ik\to j}$ MUST strictly exceed matched-distribution **shuffled-message** and **delayed-message** controls.

---

## 3. Reliable Retrospective Inference (`CR5-07`)

Given an episode observation trajectory $X_{0:T-1} \in \mathbb R^{T \times d}$ (with arbitrary orthogonal rotation/reflection, ill-conditioning, or equal-norm normalization $\|x_t\|_2 = 1$) and terminal outcome $Y_T \in \mathbb R$ depending on latent consequential event $t_a \in \{0, \dots, T-2\}$ revealed only after a late context cue $x_{T-1}$:

1. **Cross-covariance shrinkage:** Compute empirical cross-covariance $C = \frac{1}{N} \sum_n x_{n, \mathrm{clue}} y_{n, \mathrm{cue}}^\top = U \Sigma V^\top$ on an internal training fold ($80\%$) and select rank $r^*$ plus shrinkage weight vector $w(\sigma_k)$ using an internal validation fold ($20\%$) with Gavish-Donoho / Marchenko-Pastur optimal singular-value shrinkage:
   $$w_k = \max\!\left(0, 1 - \frac{\tau_{\mathrm{MP}}^2}{\sigma_k^2}\right), \qquad \widehat U_r = U_{:, :r} \operatorname{diag}(w_{:r}).$$
   This prevents noise singular modes from receiving unit Procrustes weight (the exact root cause of Round 4 seed `49012`).
2. **Multi-hypothesis posterior:** Rather than committing to a single EM mode (which suffers sign/reflection and local-optima traps), maintain $H$ deterministic + orthogonal-restart candidate correspondences $\{\Phi^{(h)}\}_{h=1}^H$ scored by held-out predictive log-likelihood $\ell_h$, forming posterior weights:
   $$p_h = \frac{\exp(\beta \ell_h)}{\sum_{h'} \exp(\beta \ell_{h'})}, \qquad P(C_t \mid H_T) = \sum_{h=1}^H p_h P(C_t \mid H_T, \Phi^{(h)}).$$
3. **Uncertainty preservation:** Report Shannon entropy $H(P(C_\cdot \mid H_T)) = -\sum_t P(C_t \mid H_T) \log P(C_t \mid H_T)$ and explicitly abstain / flag ambiguity when two or more correspondences are non-identifiably tied.
4. **Statistical reliability bound:** Over $n$ independent confirmation seeds with $k$ failures, compute the exact Clopper-Pearson one-sided $(1-\alpha)$ upper bound $u_{\mathrm{CP}}(k, n; \alpha)$ via binomial CDF bisection:
   $$\sum_{j=0}^{k} \binom{n}{j} u^j (1 - u)^{n-j} = \alpha.$$
   At $n = 60, k = 0, \alpha = 0.05$, $u_{\mathrm{CP}}(0, 60; 0.05) = 1 - 0.05^{1/60} = 0.04870 < 0.05$.

---

## 4. Factorial Isolation, Compute-Matched Lifecycle Cost & Transplant Semantics (`CR5-08`, `CR5-09`)

### 4.1 Factorial Separation (`R5-04`)
Evaluate all 8 conditions on unseen evaluation task families $\mathcal T_{\mathrm{eval}}$:
- **A:** $(\theta_0, \psi_0)$ — fresh task + default meta-policy.
- **B:** $(\theta_{\mathrm{tr}}, \psi_0)$ — transferred task knowledge + default meta-policy (ledger optional, explicitly controlled).
- **C:** $(\theta_0, \psi_{\mathrm{tr}})$ — **pure meta-policy transfer**: `RESET_TASK_STATE` + `CLEAR_LEDGER` + `RESET_OPTIMIZER` + `TRANSPLANT_META_STATE`.
- **D:** $(\theta_{\mathrm{tr}}, \psi_{\mathrm{tr}})$ — joint task + meta transfer.
- **E:** $(\theta_0, \psi_{\mathrm{tuned}})$ — strong frozen tuned baseline with matched tuning budget.
- **F:** $(\theta_0, \psi_{\mathrm{mismatch}})$ — negative-control mismatched meta-policy.
- **G:** $(\theta_0, \psi_{\mathrm{reset}})$ — `RESET_META_STATE` verification control (must match **A** bit-identically).
- **H:** Conventional online meta-learning / multi-start comparator under matched total FLOPs.

**Separable meta-learning advantage:**
$$\Delta_{\mathrm{meta}} = P(C) - P(A), \qquad \Delta_{\mathrm{vs\_tuned}} = P(C) - P(E).$$
If $P(C) \le P(E)$ under matched compute, `H-R5-04`/`H-R5-05` are **contradicted** regardless of $P(D) > P(A)$.

### 4.2 Complete Lifecycle Cost (`R5-05`)
$$C_{\mathrm{total}}(N) = C_{\mathrm{meta}} + \sum_{i=1}^N C_{\mathrm{adapt}, i},$$
where $C_{\mathrm{meta}}$ includes ALL outer-loop training, validation, failed optimization attempts, replay, and search FLOPs, and $C_{\mathrm{adapt},i}$ includes all inner-loop updates, queries, and verifier invocations.
Break-even task horizon $N^*$ is the smallest integer $N \ge 1$ such that cumulative performance per unit total FLOPs (or cumulative regret at matched total budget $B$) of meta-learning strictly dominates the matched-budget non-meta baseline (including multi-start portfolios given the exact same $2.86\times$ FLOP budget). If no $N^* \le N_{\max}$ exists, report `N* = NONE (amortization not achieved)`.

### 4.3 Transplant Matrix (`R5-06`)
For source domains $\mathcal A_i$ and destination domains $\mathcal B_j$:
$$T_{ij} = P(\mathcal B_j, \psi_i; \theta_0, \mathcal E_\varnothing, O_0) - P(\mathcal B_j, \psi_0; \theta_0, \mathcal E_\varnothing, O_0).$$
Every transplant MUST pass `validate_transplant_contract(psi_src, dst_spec)` which checks schema version, operator-space compatibility, and dimension invariance; incompatible transplants MUST be rejected before execution.

---

## 5. Typed Operator Composition & Immutable Procedure Verification (`CR5-10`..`CR5-12`)

Every computational operator $O_m: \tau_{\mathrm{in}} \to \tau_{\mathrm{out}}$ carries a semantic type tag from:
$$\mathcal K = \{\texttt{RAW\_OBS}, \texttt{UNIT\_SPHERE}, \texttt{UNMIXED\_LATENT}, \texttt{RESIDUAL\_SIGNAL}, \texttt{OBSERVATIONAL\_CORR}, \texttt{INTERVENTIONAL\_EFFECT}, \texttt{CREDIT\_VECTOR}, \texttt{VERIFIED\_ADVICE}\}.$$
Composition $O_2 \circ O_1$ is valid iff $\tau_{\mathrm{in}}(O_2) = \tau_{\mathrm{out}}(O_1)$ and dimensional/invariance preconditions hold. Even when tensor shapes match (e.g., both $\mathbb R^d$), composing `OBSERVATIONAL_CORR -> INTERVENTIONAL_EFFECT` without an identification operator MUST raise `SemanticTypeError`.

Procedure admission into $\mathcal I_t^*$ requires passing an immutable external verifier $V^*$ whose bytecode/source SHA-256 digest is checked before and after every episode (`MUT-R5-25`).

---

## 6. Resident Hardware & Precision-Aware Decision Semantics (`CR5-13`)

For an $L$-layer device-resident pipeline $h^{(\ell)} = \operatorname{RMSNorm}(h^{(\ell-1)} W^{(\ell)})$ in BF16 followed by linear readout $z = h^{(L)} W_{\mathrm{out}}$, let $z^{\mathrm{FP64}}$ denote the exact full-pipeline FP64 output ($h^{(L),\mathrm{FP64}} W_{\mathrm{out}}$).
- **Exact decision disagreement:** $\mathbb I[\arg\max_j z_j^{\mathrm{device}} \neq \arg\max_j z_j^{\mathrm{FP64}}]$.
- **Margin-triggered rerank:** Rerank row $i$ in FP64 iff top-2 margin $m_i = z_{i,(1)} - z_{i,(2)} < \tau_{\mathrm{margin}}$.
- **End-to-end timing conservation:** $t_{\mathrm{e2e}} = t_{\mathrm{H2D}} + t_{\mathrm{kernel}} + t_{\mathrm{D2H}} + t_{\mathrm{rerank}} \ge t_{\mathrm{kernel}}$.
- **Energy accounting:** Computed strictly from measured **loaded** board power via `tt-smi` (not idle power), in $\mathrm{mJ/op} = P_{\mathrm{loaded,W}} \cdot t_{\mathrm{e2e,ms}}$.

---

## 7. Live-LLM Hermes Advisor Contract & Token Conservation (`CR5-14`, `CR5-15`)

- **Frozen LLM invariant:** Base model weights $W_{\mathrm{LLM}}$ are strictly read-only (`qwen3:4b-q4_K_M`, `/no_think`, `temperature=0.0`, deterministic seed).
- **Zero execution authority:** `CLARMinimalAdvisor` returns a structured 12-field `Advice` object; it holds NO tool-execution handles and attempting direct execution raises `PermissionError`.
- **Token conservation law:**
  $$T_{\mathrm{total}} = T_{\mathrm{base\_prompt}} + T_{\mathrm{advisor\_prompt}} + T_{\mathrm{completion}},$$
  where $T_{\mathrm{base\_prompt}} + T_{\mathrm{advisor\_prompt}} = \texttt{prompt\_eval\_count}$ and $T_{\mathrm{completion}} = \texttt{eval\_count}$ directly from Ollama API telemetry.
