# CLAR-Causal Environment Structural Causal Models (CC-01 to CC-12)

**Document Status:** Stage A — Exact Ground-Truth SCM Definitions

Every synthetic environment CC-01 through CC-10 has an **exact analytical or exhaustively enumerable ground-truth causal credit oracle** implemented in `reference/exact_credit.py`. Ground-truth variables ($U$, $\mathcal{G}^*$, structural parameters) are available **only** to the evaluator—never to any non-oracle learner.

---

## CC-01: Independent Mechanisms (Vector Objectives & Action Channels)

- **Variables:** Binary actions $A_1, A_2 \in \{0,1\}$; exogenous noise $U_1, U_2 \sim \mathcal{N}(0, \sigma^2)$ independent ($\sigma = 0.2$); context $X \sim \mathcal{N}(0, I_4)$; vector outcome $\mathbf{R} = (R_1, R_2) \in \mathbb{R}^2$.
- **Structural Equations:**
  $$R_1 = \beta_1 (2A_1 - 1) + w_1^\top X_{0:2} + U_1, \qquad R_2 = \beta_2 (2A_2 - 1) + w_2^\top X_{2:4} + U_2$$
  (with $\beta_1 = 1.0, \beta_2 = 1.0$; also tested under a **random orthogonal observation rotation** $O = Q [X; A_1; A_2]$ to prevent channel-index shortcuts!).
- **Exact Ground-Truth Credit:**
  $$C_{A_1 \to R_1}(1,0) = 2\beta_1 = 2.0, \quad C_{A_1 \to R_2}(1,0) = 0.0, \quad C_{A_2 \to R_1}(1,0) = 0.0, \quad C_{A_2 \to R_2}(1,0) = 2\beta_2 = 2.0, \quad I_{A_1 A_2} = (0, 0).$$
- **Falsification Target:** Off-diagonal cross-mechanism credit $|C_{A_1 \to R_2}|, |C_{A_2 \to R_1}| \approx 0$ even when $A_1, A_2$ are correlated during observational logging ($\rho(A_1, A_2) = 0.7$).

---

## CC-02: Delayed Credit & Decoupled Clocks

- **Variables:** Consequential action $A_0 \in \{0,1\}$ at physical time $t_{\mathrm{env}}=0$ (cue/context $X_0 \in \{-1,+1\}$), followed by $N_{\mathrm{dist}} \in \{0, 4, 16, 32, 64\}$ distractor ticks and variable physical idle intervals $\Delta t_{\mathrm{env}} \in [0.05\text{ s}, 50.0\text{ s}]$ (independently varied from tick count!).
- **Structural Equation:**
  $$R = \beta \cdot X_0 \cdot (2 A_0 - 1) + U_R, \qquad U_R \sim \mathcal{N}(0, 0.15^2).$$
  Distractors $D_1, \dots, D_{N_{\mathrm{dist}}} \sim \mathcal{N}(0, I_d)$ have **zero** causal effect on $R$.
- **Exact Ground-Truth Credit:** $C_{t=0}(1,0 \mid X_0) = 2\beta X_0$; $C_{t>0} = 0$ for every distractor tick regardless of $N_{\mathrm{dist}}$ or elapsed physical time $T_{\mathrm{phys}}$.
- **Independent Experimental Factors:** (i) Physical elapsed time $T_{\mathrm{phys}}$ fixed while varying logical ticks $N_{\mathrm{dist}}$; (ii) Logical ticks fixed while varying $T_{\mathrm{phys}}$ by $100\times$ (testing physical decay $\exp(-\Delta t/\tau)$ & BF16 rounding-to-unity); (iii) Distractor count vs. meaningful writes.

---

## CC-03: Latent Confounding & Observationally Equivalent Pair

- **Structural Causal Model $\mathcal{M}_{\mathrm{conf}}$:**
  - Unobserved confounder $U_c \sim \mathrm{Bernoulli}(0.5)$ (hidden from learner!).
  - Under **observational regime** ($\mathcal{I}=\text{obs}$): $P(A=1 \mid U_c=1) = 0.85$, $P(A=1 \mid U_c=0) = 0.15$.
  - Under **interventional regime** ($\mathcal{I}=\text{do}$): $A \sim \mathrm{Bernoulli}(0.5)$ independent of $U_c$.
  - Outcome: $R = \theta_{\mathrm{causal}} A + \theta_{\mathrm{conf}} U_c + \varepsilon_R$, $\varepsilon_R \sim \mathcal{N}(0, 0.2^2)$, with **opposite signs**: $\theta_{\mathrm{causal}} = -1.0$ (action $A=1$ is *harmful*!), $\theta_{\mathrm{conf}} = +3.0$ (strong positive confounder!).
- **Exact Analytical Paradox (Simpson-type sign reversal):**
  - Observational naive difference:
    $$\mathbb{E}[R\mid A=1] - \mathbb{E}[R\mid A=0] = \theta_{\mathrm{causal}} + \theta_{\mathrm{conf}}\big(P(U_c=1\mid A=1) - P(U_c=1\mid A=0)\big) = -1.0 + 3.0(0.85 - 0.15) = +1.10$$
    (wrong **sign**!).
  - Exact interventional credit:
    $$C(1,0) = \mathbb{E}[R\mid do(A=1)] - \mathbb{E}[R\mid do(A=0)] = \theta_{\mathrm{causal}} = -1.00.$$
- **Identifiability Pair ($\mathcal{M}_1$ vs $\mathcal{M}_2$, detailed in `IDENTIFIABILITY.md`):** Constructed with **exact identical observational joint distribution** $P_{\mathcal{M}_1}(A, R) \equiv P_{\mathcal{M}_2}(A, R)$ yet $C^{\mathcal{M}_1}(1,0) = +0.70$ and $C^{\mathcal{M}_2}(1,0) = -0.30$! On purely observational data, CLAR **must** retain epistemic uncertainty covering both values and abstain rather than emit false certainty.

---

## CC-04: Synergy, Redundancy, Inhibition & Continuous Interaction

- **Variables:** Two actions $A, B \in \{0,1\}$ (plus continuous variant $A, B \in [-1,1]$), noise $U_R \sim \mathcal{N}(0, 0.1^2)$, five sub-mechanisms:
  1. **AND (Synergy):** $R = A \cdot B + U_R \implies R_{00}=0, R_{10}=0, R_{01}=0, R_{11}=1 \implies I_{AB} = +1.0$.
  2. **OR (Redundancy):** $R = \max(A, B) + U_R \implies R_{00}=0, R_{10}=1, R_{01}=1, R_{11}=1 \implies I_{AB} = -1.0$.
  3. **XOR (Pure Synergy):** $R = (A \oplus B) + U_R \implies R_{00}=0, R_{10}=1, R_{01}=1, R_{11}=0 \implies I_{AB} = -2.0$, while **marginal** single-action ATE under uniform $(A,B)$ is **identically $0.0$**!
  4. **Inhibition:** $R = A \cdot (1 - B) + U_R \implies R_{00}=0, R_{10}=1, R_{01}=0, R_{11}=0 \implies I_{AB} = -1.0$, distinct from OR because $R_{11} < R_{10}$ ($B$ actively suppresses $A$).
  5. **Continuous Threshold / Bilinear:** $R = 0.5 A + 0.5 B + 1.5 \cdot \mathbb{I}(A + B > 0.5) + U_R$.
- **Falsification Target:** Any purely additive credit estimator incurs irreducible error $|I_{AB}|$ on AND/OR/XOR/Inhibition; CLAR must recover the full $(C_A, C_B, I_{AB})$ interaction decomposition with low error.

---

## CC-05: Causal Mediation (Direct vs. Indirect Effects)

- **Variables:** Action $A \in \{0,1\}$, intermediate observable mediator $Z \in \mathbb{R}$, outcome $R \in \mathbb{R}$.
- **Structural Equations:**
  $$Z = \alpha A + U_Z, \qquad R = \gamma_d A + \gamma_m Z + \gamma_{\mathrm{int}} (A \cdot Z) + U_R$$
  with $U_Z \sim \mathcal{N}(0, 0.3^2)$, $U_R \sim \mathcal{N}(0, 0.15^2)$, $\alpha = 1.5$, $\gamma_d = 0.4$ (direct effect), $\gamma_m = 1.2$ (mediated path), and $\gamma_{\mathrm{int}} \in \{0.0, 0.8\}$ (linear vs. interactive mediation).
- **Exact Ground-Truth Quantities:**
  - **Total Effect:** $\mathrm{TE} = \gamma_d + \gamma_m \alpha + \gamma_{\mathrm{int}} \alpha = 0.4 + 1.8 + 1.5\gamma_{\mathrm{int}}$.
  - **Controlled Direct Effect at $Z=z$:** $\mathrm{CDE}(z) = \gamma_d + \gamma_{\mathrm{int}} z$.
  - **Natural Direct Effect:** $\mathrm{NDE} = \gamma_d + \gamma_{\mathrm{int}} \mathbb{E}[Z(0)] = \gamma_d = 0.4$.
  - **Natural Indirect Effect:** $\mathrm{NIE} = (\gamma_m + \gamma_{\mathrm{int}} \cdot 0) \alpha = \gamma_m \alpha = 1.8$ (for $a'=0$; total indirect $\mathrm{TIE} = (\gamma_m + \gamma_{\mathrm{int}})\alpha$).
  - Plus a **mediator-confounded variant** ($U_{ZR}$ shared between $Z$ and $R$) where $\mathrm{TE}$ remains identifiable from $do(A)$ alone, whereas $\mathrm{CDE}/\mathrm{NDE}/\mathrm{NIE}$ become **non-identifiable** without intervening on $Z$!

---

## CC-06: Spurious Predictors (Post-Causal & Confounded Distractors)

- **Variables:** Action $A \in \{0,1\}$, true latent outcome factor $Y^* = 2A - 1 + U_Y$, noisy outcome $R = Y^* + U_R$, and a **spurious predictor** $S$:
  - **Training regime:** $S = +0.95 \cdot Y^* + U_S$ ($U_S \sim \mathcal{N}(0, 0.1^2)$) observed *after* $A$ (or via a shared regime indicator), so $S$ predicts $R$ with $R^2 > 0.90$—**higher** predictive accuracy than $A$ alone!
  - **OOD Evaluation regime:** Correlation reversed ($S = -0.95 \cdot Y^* + U_S$) or eliminated ($S \sim \mathcal{N}(0,1)$).
- **Exact Ground-Truth Credit:** $C_A(1,0) = 2.0$, $C_S(s, s') \equiv 0.0$ in ALL regimes.
- **Falsification Target:** Purely predictive models (including RUDDER return decomposition $g(\tau_{0:t}) - g(\tau_{0:t-1})$ and standard regression/GRU) assign large credit to $S$ and suffer severe OOD degradation when $S$ flips. CLAR must assign near-zero causal credit to $S$ ($|C_S| \approx 0$) and maintain OOD accuracy.

---

## CC-07: Localized Mechanism Replacement (Transfer & Interference)

- **Variables:** 3 independent mechanisms $m \in \{1,2,3\}$ mapping actions $(A_1, A_2, A_3)$ to 3-channel objective vector $\mathbf{R} = (R_1, R_2, R_3)$ (with a shared context $X$).
- **Protocol:**
  1. **Phase 1 (Initial Learning):** Learn all 3 mechanisms ($R_m = \beta_m (2A_m - 1) + w_m^\top X_m + U_m$, with $\beta = (+1.0, +1.0, +1.0)$).
  2. **Phase 2 (Sparse Mechanism Shift):** Replace **only** Mechanism 2 ($\beta_2: +1.0 \to -1.5$, nonlinear sign/scale flip) while holding Mechanisms 1 and 3 strictly fixed!
  3. **Measure:** (a) Adaptation cost (samples/steps to recover Mechanism 2 accuracy); (b) **Catastrophic interference** on frozen Mechanisms 1 and 3 ($\Delta \text{err}_{1,3}$); (c) Compare scalarized objective vs. vector objective, and monolithic vs. modular CLAR!

---

## CC-08: Causal Abstraction & Geometry Deformation

- **Variables:** Ground-truth 2-mechanism (or 3-mechanism) latent SCM $(Z_1, Z_2) \mapsto \mathbf{R}$, observed through an **entangled orthogonal + mild nonlinear mixing** $h_{\mathrm{raw}} = \tanh(Q [Z_1; Z_2; \text{noise}])$ where $Q \in O(D)$ is a random dense rotation (so no single raw coordinate corresponds to $Z_1$ or $Z_2$).
- **Evaluation:** Compare all 8 geometry families (G1 Fixed, G2 Learned Static Orthogonal, G3 Context-Dependent Metric, G4 Sparse Mechanism Projections, G5 Low-Rank Dynamic Metric, G6 Factorized Latent State, G7 IIT [privileged control], G8 Unconstrained MLP Readout) at matched parameter counts using **Interchange Intervention Discrepancy** $\delta_{\mathrm{abs}}$ and **Off-Target Leakage** $\delta_{\mathrm{leak}}$.

---

## CC-09: Heterogeneous Credit Assignment & Callosum Stability

- **Architecture Split:** Partition into independently trained/updated Upstream Substrate (`S1`: reservoir $F$, eligibility $E$, memory $P$) and Downstream Substrate (`S2`: valuation $V$, credit $C$, policy $\pi$), communicating strictly via typed `CallosumEnvelope` messages with enforced exclusion checks.
- **Evaluations:**
  1. Compare Heterogeneous Split (`S1` $\leftrightarrow$ `Callosum` $\leftrightarrow$ `S2`) vs. Centralized Joint Network at matched parameters and state budget.
  2. Measure **Interface Stability** across seeds, data splits, and mechanism shifts using **linear CKA**, **SVCCA**, **Leakage Probes** (predicting forbidden $U$ or future $R$ from Callosum tensors), **Cross-Seed Model Stitching** (`S1_seedA` + linear stitcher + `S2_seedB`), and **Cross-Callosum Causal Interchange Interventions**!

---

## CC-10: Local Learning Without Global Backpropagation

- **Evaluation:** Compare (i) Global End-to-End BPTT, (ii) Modular Global Backprop, (iii) CLAR Local Eligibility + Structured Mechanism/Objective Learning Signal (exact local traces & rank-$r$ compressed sketches, strictly zero autograd across Callosum/time), and (iv) Scalar 3-Factor Local Learning (Hilbertbrane failure mode).
- **Mandatory Dual Metrics:** Report **Behavioral Attribution Accuracy** and **Parameter-Gradient Cosine Similarity** (against exact BPTT gradient) **separately**—never conflate them.

---

## CC-11: Physical Grayskull Hardware Execution

- **Target:** Port the smallest validated CLAR-Causal core (multiscale reservoir + soft-write selective memory + vectorized counterfactual valuation & structured credit) to `ttnn` on live Grayskull **e150** (Dev 0) and **e75** (Dev 1).
- **Benchmarks:**
  1. Live hardware verification & BF16 decay rounding-to-unity experiment (CPU FP64 vs CPU BF16 vs e150 BF16 vs lazy exact-time guard).
  2. Scaling matrix across $D \in \{64, 128, 256, 512, 1024, 2048\}$ comparing: **CPU (FP32)** vs. **Single-Card e150** vs. **Single-Card e75** vs. **Dual-Card e150+e75 (single-process `CreateDevices([0,1])`)**.
  3. Report wall-clock latency ($\mu$s/step), PCIe transfer volume & latency, L1/DRAM residency, numerical differential error (max abs error & PCC vs CPU reference), and thermal/power telemetry via subprocess recorder.

---

## CC-12: Minimal Replayable Agent-Harness Advisory Transfer (Hermes)

- **Scope:** Strictly gated on passing controlled validation (CC-01..CC-10).
- **Setup:** Deterministic, replayable multi-step tool-use / workflow task harness (emulating Hermes tool-selection & retry/verification episodes) with:
  - Fixed frozen base policy (simulating an unmodified LLM policy whose weights are NEVER touched).
  - Multiple verifiable objective channels: `(task_accuracy, completion, tool_cost_efficiency, safety_robustness)`.
  - Confounded tool correlations, delayed failure modes, synergistic two-step tool chains, and mid-stream tool-behavior shifts (mechanism replacement).
  - Bounded compute/memory resources and deterministic authorization guardrails.
- **Comparison:** Base frozen policy alone vs. Base + Scalar Bandits/RL Advisor vs. Base + CLAR-Causal Advisory Substrate (recommending tool interventions & flagging non-identifiable tool regressions with abstention).
