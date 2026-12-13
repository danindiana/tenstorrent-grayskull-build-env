# CLAR-Causal Round 3 — Identifiability Boundaries (`IDENTIFIABILITY-R3`)

Extends Round 1 & Round 2 identifiability theorems to **composed persistent systems and sparse higher-order discovery**:

1. **Higher-Order Interaction Identifiability (`R3-03`):**
   - Under randomized/interventional binary design $A \sim \mathrm{Uniform}(\{0,1\}^K)$ (or full-rank product design), ALL Walsh-Hadamard / Möbius coefficients $\beta_S$ are uniquely identifiable; in particular, pure parity/XOR interactions ($I_S \ne 0$ while $\mathbb E[R \mid A_i=1] - \mathbb E[R \mid A_i=0] = 0$ for every $i \in S$) are **identifiable** under full joint data even though marginal-screening methods (LASSO on main effects, hierarchical strong-heredity screening) provably fail (`F1 = 0`).
   - Under observational confounding ($U \to A_i, U \to R$) or rank-deficient support (e.g., $A_1 = A_2$ collinear), higher-order causal effects are **non-identifiable** without interventions; CLAR must preserve uncertainty rather than fabricating support.
2. **Compositional Identifiability (`R3-02` & `R3-07`):**
   - Separating an observation-map rotation ($\phi_0 \to \phi_1$) from a causal action-mechanism replacement ($f_j \to f'_j$) is identifiable iff interventional actions $A$ remain excited and uncorrelated with context drift ($\operatorname{Var}(A_j) > 0$). When $A_j$ locks constant during a shift (`unidentifiable_shift`), attributing the residual jump to $f_j$ vs. an unobserved confounder is **formally non-identifiable**, requiring zero attribution (`id_acc = 1.0` for abstention).
3. **Semantic Interface Identifiability (`R3-06`):**
   - Representational similarity (`CKA = 1.0`) is invariant to orthogonal rotations $Q \in O(D)$ and therefore **cannot** certify coordinate compatibility between independently trained upstream/downstream modules. Only **causal interchange intervention consistency** identifies whether $T_{\mathrm{adapt}} \circ F'$ preserves downstream intervention semantics.
