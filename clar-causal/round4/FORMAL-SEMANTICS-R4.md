# CLAR-Causal Round 4 — Formal Mathematical Semantics (`FORMAL-SEMANTICS-R4`)

## 1. Directed Cooperation vs. Modular Coexistence (`R4-01`)
Let $\mathcal A_{\mathrm{isolated}}$ execute mechanism $M_j$ on its own observation budget $\mathcal D_j$, and $\mathcal A_{\mathrm{transfer}}(i \to j)$ allow mechanism $M_i$ to transmit a typed message $m_{i\to j} \in \mathcal M_{i\to j}$ derived **strictly from learner-accessible data** (no extra oracle labels) under matched total compute and samples. Define:
$$T_{i\to j} = P_j(\mathcal A_{\mathrm{transfer}}(i \to j)) - P_j(\mathcal A_{\mathrm{isolated}}), \qquad \text{(higher-is-better sign convention; reversed for error metrics)}.$$
Genuine causal cooperation requires **BOTH** $T_{i\to j} > 0$ **AND** $P_j(\mathcal A_{\mathrm{transfer}}) > P_j(\mathcal A_{\mathrm{shuffled}})$, where $\mathcal A_{\mathrm{shuffled}}$ permutes $m_{i\to j}$ across episodes/contexts (destroying causal correspondence while keeping identical tensor statistics and capacity).

## 2. Prospective vs. Retrospective Salience (`R4-02`, `R4-03`)
- **Prospective (online) salience:** $S_{\mathrm{on}}(t \mid H_t) \in [0,1]$ is measurable strictly with respect to $\mathcal F_t = \sigma(X_{0:t}, A_{0:t}, \Delta t_{0:t})$. When consequential events are norm-matched ($x'_t = x_t / (\|x_t\|+\epsilon)$) or smaller-norm, norm-based $S_{\mathrm{on}}$ is uninformative. When clue $A$ is indistinguishable from distractors until clue $B$ arrives at $t_B > t_A$, **no** $\mathcal F_{t_A}$-measurable estimator can achieve above-chance prospective recall (non-identifiable prospectively!).
- **Retrospective (replay) salience:** $S_{\mathrm{ret}}(t \mid H_T)$ ($T > t$) conditions on full episode history $H_T$ (including clue $B$ and terminal outcome $R_T$) via exact append-only ledger $\mathcal E_T$. Hindsight attribution improves future policies and credit estimation without ever violating online causality at time $t_A$.

## 3. Generalized Orthogonal Product Decomposition (`R4-04`)
For continuous inputs $X \sim P(X) = \prod_{i=1}^K P_i(X_i)$ (Gaussian or Uniform), any square-integrable $f \in L^2(P)$ admits a unique functional ANOVA / orthogonal polynomial expansion:
$$f(X) = c_0 + \sum_i \sum_{d \ge 1} \beta_{i,d} \psi_d(X_i) + \sum_{i<j} \sum_{d_1, d_2 \ge 1} \beta_{(i,j),(d_1,d_2)} \psi_{d_1}(X_i)\psi_{d_2}(X_j) + \sum_{i<j<k} \beta_{(i,j,k)} \psi_1(X_i)\psi_1(X_j)\psi_1(X_k) + \cdots$$
where $\{\psi_d\}$ are orthonormal probabilists' Hermite polynomials under $\mathcal N(0,1)$ (or Legendre under $\mathrm{Unif}[-1,1]$). **Crucial identifiability distinction:** When $P(X)$ has correlated/confounded features, statistical ANOVA orthogonality breaks and active interventions $do(X_S)$ (or orthogonalized interventional designs) are required to identify causal interaction support.

## 4. Multidimensional Computational Credit (`R4-05`, `R4-07`)
We separate three action domains: environmental $A_t^{\mathrm{env}}$, solver choice $A_t^{\mathrm{solver}} \in \mathbb O$, and learning operator $A_t^{\mathrm{learn}} \in \mathbb L = \{L_{\mathrm{none}}, L_{\mathrm{local}}, L_{\mathrm{replay}}, L_{\mathrm{global}}, L_{\mathrm{structural}}, L_{\mathrm{interface}}\}$. For objective vector $\mathbf R = (R_{\mathrm{acc}}, R_{\mathrm{cost}}, R_{\mathrm{lat}}, R_{\mathrm{adapt}})$:
$$C^{\mathrm{solver}}_{i,k} = \mathbb E[R_k \mid do(O_i), H_t] - \mathbb E[R_k \mid do(O_{\mathrm{ref}}), H_t], \qquad C^{\mathrm{learn}}_{\ell,k}(H) = \mathbb E[R_{k,t+1:t+H} \mid do(\ell_t), S_t] - \mathbb E[R_{k,t+1:t+H} \mid do(L_{\mathrm{none}}), S_t].$$

## 5. Margin-Verified Precision Reranking (`R4-08`)
Let $\hat s = f_{\mathrm{BF16}}(x) \in \mathbb R^A$ be approximate hardware scores with calibrated empirical error bound $\epsilon_\alpha$ (at quantile $1-\alpha$, explicitly distinguished from worst-case Lipschitz bounds). Define top-2 margin $\Delta_{12} = \hat s_{(1)} - \hat s_{(2)}$. If $\Delta_{12} > 2\epsilon_\alpha$, the BF16 top-1 decision is accepted immediately; otherwise top-$k$ (or full row) is verified in CPU FP64 (`y* = f_FP64(x)`).

## 6. Three Levels of Persistence (`R4-10`)
- **Level I (Knowledge Accumulation):** $\mathcal H_t$ grows; learning policy $\psi_0$ is frozen.
- **Level II (Strategy Improvement):** Policy selects better actions/procedures $\mathcal P_i$ on familiar structures.
- **Level III (Genuine Learning-to-Learn):** Meta-update $\psi_{t+1} = M(\psi_t, \mathcal H_t)$ improves learning rate, solver prior, replay cadence, or structural revision threshold so that **on newly sampled unseen task generators**, $\mathcal A(\psi_t, \mathcal H_t)$ strictly outperforms $\mathcal A(\psi_0, \mathcal H_t)$ given **identical** accumulated history $\mathcal H_t$.
