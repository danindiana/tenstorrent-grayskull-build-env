# CLAR-Causal Round 3 — Formal Semantics, Composition Algebra & Persistent State (`FORMAL-SEMANTICS-R3`)

## 1. Time-Dependent Structural Causal Environment (`CLAR-R3-01`)

The unified nonstationary environment is a sequence of structural causal models indexed by environmental event time $t$:
$$\mathcal M_t = (U_t, Z_t, F_t, P_t(U)), \qquad Z_{i,t+1} = f_{i,t}(\operatorname{Pa}_t(Z_i), A_t, U_{i,t}), \qquad X_t = \phi_t(Z_t) + \epsilon_t,$$
with vector-valued outcomes $\mathbf R_t = (R_{1,t}, \ldots, R_{K,t}) \in \mathbb R^K$ (never premixed into a scalar before the declared decision boundary). At unknown times $t^* \in \mathcal T_{\mathrm{shift}}$, one or more mechanisms may transition $f_{j,t} \to f'_{j,t}$, an observation map may rotate $\phi_t \to \phi'_t$, or an interaction term $\beta_{k,S} \prod_{i \in S} Z_i$ may activate or deactivate.

## 2. Persistent State & 8-Clock Semantics (`CR3-01`, `CR3-03`)

A single persistent CLAR instance evolves an explicitly declared state tuple:
$$\mathcal S_t = (H_t, E_t, M_t, \mathcal E_t, Q_t, \mathcal G_t, \Theta_t),$$
governed by eight strictly separated monotonic clocks:
$$\mathcal T_8 = (t_{\mathrm{hw}}\ [\mu\mathrm s],\; t_{\mathrm{int}}\ [\mathrm s],\; t_{\mathrm{env}}\ [\mathrm s],\; t_{\mathrm{comm}}\ [\mathrm s],\; n_{\mathrm{mem}},\; n_{\mathrm{local}},\; n_{\mathrm{global}},\; n_{\mathrm{out}}).$$
Passive eligibility decay between consecutive environmental events separated by $\Delta t_{\mathrm{env}} = t_{\mathrm{env}, k} - t_{\mathrm{env}, k-1} \ge 0$ satisfies exact event-driven evolution:
$$E(t_{\mathrm{env}, k}^-) = E(t_{\mathrm{env}, k-1}^+) \odot \exp(-\Delta t_{\mathrm{env}} / \boldsymbol\tau),$$
guaranteeing zero unnecessary computation during dormant intervals ($n_{\mathrm{mem}}$ and $\Theta_t$ remain invariant while $t_{\mathrm{env}}$ advances with no intervening writes).

## 3. Compositional Sufficiency, Interference Matrix & Commutativity

For each capability probe $k \in \{1, \ldots, C\}$ on evaluation distribution $\mathcal D_k$:
- For higher-is-better metrics (e.g., MCC, F1, ID accuracy): $\Delta_k = P_k(\mathcal A_{\mathrm{integrated}}, \mathcal D_k) - P_k(\mathcal A_{\mathrm{isolated}}, \mathcal D_k)$.
- For lower-is-better error metrics (e.g., MAE, MSE, drift): $\Delta_k = P_k(\mathcal A_{\mathrm{isolated}}, \mathcal D_k) - P_k(\mathcal A_{\mathrm{integrated}}, \mathcal D_k)$, so $\Delta_k < 0$ uniformly denotes **compositional degradation** and $\Delta_k \ge 0$ denotes **compositional sufficiency or synergy**.

The pairwise **learning interference matrix** is defined as:
$$J_{ij} = P_i(\mathcal L_j(\mathcal S_{\mathrm{trained}}), \mathcal D_i) - P_i(\mathcal S_{\mathrm{trained}}, \mathcal D_i),$$
measuring the exact change in capability $i$ induced by applying learning operator $\mathcal L_j$ (positive = beneficial transfer, negative = destructive interference, zero = isolation). **Approximate commutativity** is quantified by:
$$\kappa_{ij} = \big\| \mathbf P(\mathcal L_i \circ \mathcal L_j(\mathcal S_0)) - \mathbf P(\mathcal L_j \circ \mathcal L_i(\mathcal S_0)) \big\|_\infty.$$

## 4. Formal Structural Operations (`CLAR-R3-07`)

Every structural graph update on $\mathcal G_t$ is typed and requires statistical/interventional evidence exceeding threshold $\tau_{\mathrm{ev}}$ (never purely greedy predictive-loss reduction):
- `CREATE_MECHANISM(m_new, stats)`: registers a newly discovered latent causal axis or regime parameter slot.
- `REVISE_MECHANISM(m_j, theta_new)`: updates ONLY parameters belonging to implicated identifiable mechanism $m_j$; all $m_{i \ne j}$ remain bit-for-bit unchanged.
- `SUSPEND_MECHANISM(m_j)` / `REACTIVATE_MECHANISM(m_j)`: archives a superseded regime parameterization into the persistent structural library $\mathcal G_t$ and reactivates it upon posterior match when a prior regime recurs (enabling fast backward/recurrence transfer without relearning).
- `CREATE_INTERACTION(S, beta_S)` / `REMOVE_INTERACTION(S)`: adds or prunes a sparse higher-order interaction term $S \subseteq \{1, \ldots, K\}$ when conditional/Walsh residual evidence exceeds significance threshold $\tau_S$.
- `SPLIT_MECHANISM` / `MERGE_MECHANISMS`: splits an overloaded latent axis when residual covariance exhibits rank-2 interventional shift, or merges redundant collinear axes ($\lvert\rho\rvert > 0.98$).

## 5. Semantic Interface Contract (`CLAR-R3-06`)

An upstream module $F_{\theta_t}$ and downstream module $G_{\psi_t}$ communicate via a versioned contract $(\texttt{iface\_ver}, T_{\mathrm{adapt}})$ defined by **causal interchange invariance**:
$$\mathcal E_{\mathrm{iface}}(F', G, T_{\mathrm{adapt}}) = \mathbb E_{x_b, x_s, i} \Big\| G\big(T_{\mathrm{adapt}}(I_i(F'(x_b), F'(x_s)))\big) - \mathbf R^*(do(Z_i = Z_{s,i})) \Big\|_2.$$
Representational similarity (CKA / SVCCA) is reported strictly as a secondary diagnostic; only interchange consistency certifies semantic compatibility.
