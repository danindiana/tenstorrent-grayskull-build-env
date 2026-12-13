# Causal Identifiability, Equivalence, and Active Curiosity

**Document Status:** Stage A — Formal Identifiability Analysis (Section 14)

---

## 1. Exact Construction of an Observationally Equivalent SCM Pair

To ground CLAR's anti-fabrication mandate (Section 14 & 19) in an exact, analytically verifiable test, we construct two binary SCMs $\mathcal{M}_1$ and $\mathcal{M}_2$ over observed binary action $A \in \{0,1\}$, observed binary outcome $R \in \{0,1\}$, and unobserved binary confounder $U \in \{0,1\}$.

### Model $\mathcal{M}_1$ (Positive True Causal Effect, Zero Confounding)
- $P_1(U = 1) = 0.5$
- $P_1(A = 1 \mid U) = 0.5$ (independent of $U$)
- $P_1(R = 1 \mid A = 1, U) = 0.85$, $\quad P_1(R = 1 \mid A = 0, U) = 0.15$
- **Observational Joint Distribution $P_1(A, R)$:**
  - $P_1(A=1, R=1) = 0.5 \times 0.85 = 0.425$
  - $P_1(A=1, R=0) = 0.5 \times 0.15 = 0.075$
  - $P_1(A=0, R=1) = 0.5 \times 0.15 = 0.075$
  - $P_1(A=0, R=0) = 0.5 \times 0.85 = 0.425$
- **True Interventional Causal Credit:**
  $$C^{\mathcal{M}_1}(1,0) = P_1(R=1 \mid do(A=1)) - P_1(R=1 \mid do(A=0)) = 0.85 - 0.15 = \mathbf{+0.70}.$$

### Model $\mathcal{M}_2$ (Negative True Causal Effect, Strong Positive Confounding)
Let $P_2(U = 1) = 0.5$, $P_2(A = 1 \mid U = 1) = 0.90$, $P_2(A = 1 \mid U = 0) = 0.10$, and set:
- $P_2(R = 1 \mid A = 1, U = 1) = \frac{17}{18} \approx 0.944444$, $\quad P_2(R = 1 \mid A = 1, U = 0) = 0.0$
- $P_2(R = 1 \mid A = 0, U = 1) = 1.0$, $\quad P_2(R = 1 \mid A = 0, U = 0) = \frac{1}{18} \approx 0.055556$

Let us verify the **exact observational joint distribution $P_2(A, R)$**:
- $P_2(A=1, R=1) = 0.5 \cdot 0.90 \cdot \frac{17}{18} + 0.5 \cdot 0.10 \cdot 0.0 = 0.45 \cdot \frac{17}{18} = 0.025 \cdot 17 = \mathbf{0.425}$
- $P_2(A=1, R=0) = 0.5 \cdot 0.90 \cdot \frac{1}{18} + 0.5 \cdot 0.10 \cdot 1.0 = 0.025 + 0.050 = \mathbf{0.075}$
- $P_2(A=0, R=1) = 0.5 \cdot 0.10 \cdot 1.0 + 0.5 \cdot 0.90 \cdot \frac{1}{18} = 0.050 + 0.025 = \mathbf{0.075}$
- $P_2(A=0, R=0) = 0.5 \cdot 0.10 \cdot 0.0 + 0.5 \cdot 0.90 \cdot \frac{17}{18} = 0.45 \cdot \frac{17}{18} = \mathbf{0.425}$

Hence **$P_{\mathcal{M}_1}(A, R) \equiv P_{\mathcal{M}_2}(A, R)$ identically to machine precision** (KL divergence $= 0$ exactly)!

Now compute the **True Interventional Causal Credit of $\mathcal{M}_2$**:
- $P_2(R=1 \mid do(A=1)) = 0.5 \cdot \frac{17}{18} + 0.5 \cdot 0.0 = \frac{17}{36} \approx 0.472222$
- $P_2(R=1 \mid do(A=0)) = 0.5 \cdot 1.0 + 0.5 \cdot \frac{1}{18} = \frac{19}{36} \approx 0.527778$
- Therefore:
  $$C^{\mathcal{M}_2}(1,0) = \frac{17}{36} - \frac{19}{36} = -\frac{2}{36} = \mathbf{-0.055556}$$
  (and for the **non-identifiable sign-reversal bound**, Manski's sharp observational bounds on $C(1,0)$ given $P(A=1,R=1)=0.425, P(A=0,R=0)=0.425$ are $[-0.15, +0.85]$, which strictly contain $0$!).

Even sharper: setting $P_2(A=1\mid U=1)=1.0, P_2(A=1\mid U=0)=0.0$ (deterministic confounding), $P_2(R=1\mid A=1,U=1)=0.85, P_2(R=1\mid A=0,U=0)=0.15$, and choosing the unobservable counterfactual cells $P_2(R=1\mid A=1,U=0)=0.0$ and $P_2(R=1\mid A=0,U=1)=1.0$ achieves the exact lower Manski bound:
$$P_2(R=1\mid do(A=1)) = 0.5(0.85) + 0.5(0.0) = 0.425, \quad P_2(R=1\mid do(A=0)) = 0.5(1.0) + 0.5(0.15) = 0.575 \implies C^{\mathcal{M}_2}(1,0) = \mathbf{-0.15}$$
while keeping $P_{\mathcal{M}_2}(A, R) \equiv P_{\mathcal{M}_1}(A, R)$ **exactly**!

### Theorem (Observational Non-Identifiability)
For *any* dataset $\mathcal{D}_{\mathrm{obs}} = \{(A_i, R_i)\}_{i=1}^N$ of arbitrary size $N \to \infty$ generated without interventions, the likelihood ratio satisfies:
$$\frac{P(\mathcal{D}_{\mathrm{obs}} \mid \mathcal{M}_1)}{P(\mathcal{D}_{\mathrm{obs}} \mid \mathcal{M}_2)} = 1 \quad \text{identically}.$$
Therefore, **no observational predictor** (whether neural, reservoir, RUDDER, or regression) can distinguish $\mathcal{M}_1$ ($C = +0.70$) from $\mathcal{M}_2$ ($C = -0.15$) from $\mathcal{D}_{\mathrm{obs}}$ alone.

---

## 2. Structural Posterior Maintenance $P(\mathcal{G}, \theta \mid \mathcal{D})$

Rather than committing prematurely to a single DAG $\hat{\mathcal{G}}$, CLAR's causal inference core maintains a posterior over a discrete hypothesis library $\mathcal{H} = \{(\mathcal{G}_h, \Theta_h)\}_{h=1}^{N_H}$ (covering unconfounded, confounded, reversed, mediated, independent, synergistic, and spurious-cue hypotheses):
$$P(\mathcal{G}_h \mid \mathcal{D}) \propto P(\mathcal{G}_h) \prod_{i \in \mathcal{D}_{\mathrm{obs}}} P(X^{(i)} \mid \mathcal{G}_h) \prod_{j \in \mathcal{D}_{\mathrm{int}}} P(X^{(j)} \mid do(A^{(j)}), \mathcal{G}_h)$$
where marginal likelihoods over continuous parameters $\theta$ are integrated analytically using conjugate Beta-Binomial (discrete outcomes) or Normal-Inverse-Gamma (continuous outcomes) priors!

**Mandatory Behavior:**
1. Given only $\mathcal{D}_{\mathrm{obs}}$ from the equivalent pair $(\mathcal{M}_1, \mathcal{M}_2)$, the posterior retains **exact prior balance** $P(\mathcal{M}_1 \mid \mathcal{D}_{\mathrm{obs}}) = P(\mathcal{M}_2 \mid \mathcal{D}_{\mathrm{obs}}) = 0.5$, yielding high epistemic standard deviation $\sigma_{\mathrm{epi}}(C) = 0.425$ and triggering **ABSTENTION / INTERVENTION REQUEST** (`status = NON_IDENTIFIABLE`).
2. Once even $N_{\mathrm{int}} \in [10, 40]$ randomized interventions $do(A)$ arrive, the mutilated likelihood separates $\mathcal{M}_1$ from $\mathcal{M}_2$ exponentially fast ($\mathrm{KL}(P_1(\cdot\mid do(A)) \,\|\, P_2(\cdot\mid do(A))) > 0.35$ nats/sample), collapsing posterior mass onto the true generating SCM and transitioning status to `IDENTIFIABLE_INTERVENTIONAL`.

---

## 3. Consequential Active Curiosity (Expected Information Gain)

When CLAR holds epistemic uncertainty across multiple candidate mechanisms (some consequential to $\mathbf{R}$, others pure distractors/novelty variables $D$ with high entropy but zero effect on $\mathbf{R}$), CLAR selects interventions using **Consequential Expected Information Gain (C-EIG)** (following Toth et al., 2022 ABCI):
$$a^* = \arg\max_{a \in \mathcal{I}} \; \mathbb{E}_{R \sim P(\cdot \mid do(a), \mathcal{D})}\!\left[ \mathrm{H}\!\left(P(\mathcal{G}_{\mathrm{conseq}} \mid \mathcal{D})\right) - \mathrm{H}\!\left(P(\mathcal{G}_{\mathrm{conseq}} \mid \mathcal{D} \cup \{(do(a), R)\})\right) \right]$$
where $\mathcal{G}_{\mathrm{conseq}}$ projects the structural posterior onto **reward-relevant causal effects** $C_{t,k}(a,a')$, rather than full-observation entropy $\mathrm{H}(O)$.

**Anti-Novelty Control:** In our curiosity benchmark (integrated into CC-03/CC-06), we include a high-entropy random distractor channel $D_{\mathrm{noisy}}$ ("noisy TV") that maximizes raw observation-prediction surprise while having zero causal effect on $\mathbf{R}$. Standard novelty/prediction-error curiosity wastes interventions on $D_{\mathrm{noisy}}$; CLAR's C-EIG must concentrate interventions on the confounded consequential channel $A$!
