# CLAR-Causal Literature Review

**Document Status:** Stage A — Verified Evidence Base  
**Protocol Rule:** Every citation below has a verified title, author list, publication year/venue, and persistent identifier (DOI, arXiv ID, or official proceedings URL). Verified claims from the literature are explicitly separated from CLAR-specific deductions and Grayskull hardware engineering assessments.

---

## Summary Index

| Category | Count | Focus |
|---|---:|---|
| **I. Directly Relevant Papers** | 11 | Structural causal models, causal abstraction & IIT/DAS, counterfactual credit assignment (CCA, HCA, COCOA, COMA), RUDDER, causal representation learning, e-prop |
| **II. Adjacent Papers** | 11 | Invariant prediction (ICP, IRM & critique), independent causal mechanisms (RIMs, meta-transfer, neural causal models), multi-objective RL, active Bayesian causal discovery, causal mediation & causal Shapley values, attention critique |
| **III. Orthogonal Transferable Mechanisms** | 11 | Reservoir computing (ESN, LSM), temporal memory & orthogonal projections (LMU, HiPPO, LRU), synaptic consolidation (Benna-Fusi, three-factor neo-Hebbian, Backpropamine), online recurrent learning (UORO, RFLO, unified framework), fast weights & HRR, PID synergy/redundancy, representation compatibility (SVCCA, CKA, model stitching), neuromorphic hardware |
| **Total Verified Works** | **33** | (Includes counterevidence & impossibility papers cross-referenced in `COUNTEREVIDENCE.md`) |

---

## I. Directly Relevant Papers (11)

### D1. Pearl (2009) — *Causality: Models, Reasoning, and Inference* (2nd ed.)
- **Verified Metadata:** Judea Pearl, Cambridge University Press, 2009. **DOI:** `10.1017/CBO9780511803161`.
- **Mathematical Mechanism (Literature):** Formalizes Structural Causal Models $\mathcal{M} = (U, V, F, P(U))$ with structural assignments $V_i = f_i(\mathrm{Pa}(V_i), U_i)$, atomic interventions $do(X=x)$ via graph mutilation (replacing $f_X$ with constant $x$), d-separation, back-door and front-door adjustment, and the three-step counterfactual algorithm (abduction, action, prediction).
- **Assumptions:** Acyclicity (for recursive SCMs), modularity/autonomy of structural equations, faithfulness (when inferring structure from independences), and positivity/overlap for adjustment formulas.
- **Demonstrated Results:** Complete do-calculus rules for interventional identifiability given a causal DAG; formal separation between observational conditioning $P(Y\mid X=x)$ and interventional distributions $P(Y\mid do(X=x))$.
- **Known Limitations & Counterevidence:** Requires prior structural knowledge (causal graph) or interventional data for identification; counterfactuals at Layer 3 generally require functional form assumptions beyond the DAG alone.
- **Applicability to CLAR (Deduction):** Provides the exact ground-truth semantics for all CLAR environments (CC-01 to CC-10) and the definition of behavioral credit $C_{t,k}(a,a')$.
- **Grayskull Implementability (Assessment):** Exact SCM graph inference is low-dimensional control/symbolic work better suited to CPU/Callosum; vectorized interventional rollouts over batched parameter/context grids map cleanly to tiled BF16/FP32 matrix ops on Grayskull.

### D2. Bareinboim, Correa, Ibeling, & Icard (2022) — *On Pearl's Hierarchy and the Foundations of Causal Inference*
- **Verified Metadata:** Elias Bareinboim, Juan David Correa, Duligur Ibeling, Thomas F. Icard. In *Probabilistic and Causal Inference: The Works of Judea Pearl*, ACM Books, 2022. **DOI:** `10.1145/3501714.3501743`.
- **Mathematical Mechanism (Literature):** Formalizes the Pearl Causal Hierarchy (PCH): Layer 1 ($\mathcal{L}_1$, associational), Layer 2 ($\mathcal{L}_2$, interventional), Layer 3 ($\mathcal{L}_3$, counterfactual). Proves the Causal Hierarchy Theorem (CHT): in a measure-theoretic sense, almost all SCMs compatible with a given $\mathcal{L}_1$ distribution disagree on $\mathcal{L}_2$ queries, and similarly $\mathcal{L}_2$ underdetermines $\mathcal{L}_3$.
- **Assumptions:** Measure-theoretic parameterization of discrete/finite structural causal models without additional structural or parametric constraints.
- **Demonstrated Results:** Formal impossibility of collapsing interventional or counterfactual causal inference to purely observational learning without structural assumptions or experimental interventions.
- **Known Limitations & Counterevidence:** Structural inductive biases or restricted functional classes (e.g., additive noise models) can partially bypass CHT, but only by making untestable assumptions from $\mathcal{L}_1$ alone.
- **Applicability to CLAR (Deduction):** Directly motivates CLAR Section 14 (observationally equivalent SCM pair) and mandates that CLAR output explicit epistemic uncertainty / abstention when facing $\mathcal{L}_1$-unidentifiable queries (CC-03).
- **Grayskull Implementability (Assessment):** Theoretical constraint governing architecture and evaluation, not a kernel; dictates storing structural posterior weights or ensemble disagreement on e75 rather than collapsing to point estimates.

### D3. Schölkopf et al. (2021) — *Toward Causal Representation Learning*
- **Verified Metadata:** Bernhard Schölkopf, Francesco Locatello, Stefan Bauer, Nan Rosemary Ke, Nal Kalchbrenner, Anirudh Goyal, Yoshua Bengio. *Proceedings of the IEEE*, 109(5):612–634, May 2021. **DOI:** `10.1109/JPROC.2021.3058954`, **arXiv:** `2102.11107`.
- **Mathematical Mechanism (Literature):** Connects statistical ML with SCMs via the Principle of Independent Causal Mechanisms (ICM) and Sparse Mechanism Shift (SMS): a joint distribution factorizes into autonomous causal conditionals $P(X_1,\dots,X_n)=\prod_i P(X_i\mid \mathrm{Pa}_i)$ that neither inform nor influence each other, and distribution shifts typically alter only a small subset of mechanisms.
- **Assumptions:** Existence of latent causal variables linked to observations via an unknown mixing map; sparse/localized interventions across environments or time.
- **Demonstrated Results:** Synthesizes theoretical and empirical evidence showing why i.i.d. empirical risk minimization fails under mechanism shifts and how modularity accelerates adaptation.
- **Known Limitations & Counterevidence:** Unsupervised recovery of latent causal variables from purely i.i.d. observational data is provably non-identifiable without auxiliary signals (interventions, temporal structure, multi-view data).
- **Applicability to CLAR (Deduction):** Core conceptual foundation for CC-01 (independent mechanisms), CC-07 (localized mechanism replacement), and CLAR's separation of representation ($F$), memory ($P$), and causal credit ($C$).
- **Grayskull Implementability (Assessment):** Block-diagonal or core-partitioned mechanism subnetworks align naturally with Tensix core grids (108 cores on e150, 88 on e75), though small-tile overhead must be benchmarked against dense monolithic GEMMs.

### D4. Geiger, Lu, Icard, & Potts (2021) — *Causal Abstractions of Neural Networks*
- **Verified Metadata:** Atticus Geiger, Hanson Lu, Thomas Icard, Christopher Potts. *NeurIPS 2021*. **arXiv:** `2106.02997`.
- **Mathematical Mechanism (Literature):** Defines formal causal abstraction between a low-level neural network $\mathcal{L}$ and high-level causal model $\mathcal{H}$ via a surjective alignment map $\tau$ and **interchange interventions**: fixing an internal representation in $\mathcal{L}$ on base input $b$ to the value it takes on source input $s$, and checking whether the resulting output commutes with the corresponding intervention in $\mathcal{H}$.
- **Assumptions:** Existence of a hypothesized high-level causal model $\mathcal{H}$ and an alignment mapping high-level variables to disjoint subsets of low-level neural units.
- **Demonstrated Results:** Evaluated BERT on MQNLI; showed BERT implements sub-structures of a tree-structured natural logic causal model whereas LSTMs/baselines fail interchange tests despite high predictive accuracy.
- **Known Limitations & Counterevidence:** Standard neuron-aligned abstraction misses distributed representations rotated across subspaces; searching over alignments is combinatorially expensive.
- **Applicability to CLAR (Deduction):** Supplies the exact commuting-diagram criterion $T\circ F^{I_i} \approx G^{do(Z_i=z)}\circ T$ for CLAR Section 6 and CC-08 (causal abstraction verification).
- **Grayskull Implementability (Assessment):** Interchange interventions require masking and substituting slices of intermediate activation tiles; cheap elementwise `where`/blend ops on Grayskull when aligned to 32-element tile widths.

### D5. Geiger et al. (2022) — *Inducing Causal Structure for Interpretable Neural Networks* (IIT)
- **Verified Metadata:** Atticus Geiger, Zhengxuan Wu, Hanson Lu, Josh Rozner, Elisa Kreiss, Thomas Icard, Noah D. Goodman, Christopher Potts. *ICML 2022*. **arXiv:** `2112.00826`.
- **Mathematical Mechanism (Literature):** **Interchange Intervention Training (IIT)** minimizes counterfactual loss between a neural network subjected to internal interchange interventions and a target high-level causal model subjected to corresponding variable interventions. Proves that zero IIT loss guarantees exact causal abstraction.
- **Assumptions:** Known target high-level causal structure during training and access to paired base/source inputs with counterfactual labels (or simulator supervision).
- **Demonstrated Results:** Improved out-of-distribution generalization and guaranteed causal alignment on MNIST-PVR, ReaSCAN, and MQNLI compared to multi-task learning and data augmentation.
- **Known Limitations & Counterevidence:** Requires privileged causal specification during training; in CLAR, IIT must therefore be categorized carefully (privileged causal supervision vs. unsupervised/interventional discovery) to avoid violating fair baseline matching (Section 13).
- **Applicability to CLAR (Deduction):** Direct benchmark comparator for CLAR Section 6 (causal geometry comparison: fixed vs. static vs. sparse vs. IIT vs. unconstrained).
- **Grayskull Implementability (Assessment):** Forward pass of IIT-trained representations is identical to standard masked projections; training involves paired forward passes (2× batch), feasible for small models on CPU or Grayskull.

### D6. Geiger, Wu, Potts, Icard, & Goodman (2023/2024) — *Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations* (DAS)
- **Verified Metadata:** Atticus Geiger, Zhengxuan Wu, Christopher Potts, Thomas Icard, Noah D. Goodman. *CLeaR 2024* (preprint 2023). **arXiv:** `2303.02536`.
- **Mathematical Mechanism (Literature):** **Distributed Alignment Search (DAS)** learns an orthogonal matrix $R \in O(d)$ via gradient descent so that interchange interventions are performed in rotated subspaces $R^\top \mathrm{swap}(R h_b, R h_s)$ rather than axis-aligned neuron coordinates.
- **Assumptions:** High-level causal variables reside in linear subspaces of the neural representation; orthogonal transformation preserves geometry.
- **Demonstrated Results:** Uncovered high-fidelity distributed causal abstractions in neural models where axis-aligned probing/interventions failed.
- **Known Limitations & Counterevidence:** Risk of "over-fitting" an alignment rotation $R$ to small test sets or finding spurious subspaces that exploit output correlations; requires strict held-out counterfactual validation.
- **Applicability to CLAR (Deduction):** Directly formalizes CLAR's learned representation deformation $T(h) = R h$ (Section 6) and provides the test harness for CC-08 on rotated/entangled reservoirs.
- **Grayskull Implementability (Assessment):** Applying an orthogonal transform $R$ is a single tiled matmul (`[B, D] @ [D, D]`), which is Grayskull's highest-efficiency operation in BF16.

### D7. Arjona-Medina et al. (2019) — *RUDDER: Return Decomposition for Delayed Rewards*
- **Verified Metadata:** José A. Arjona-Medina, Michael Gillhofer, Michael Widrich, Thomas Unterthiner, Johannes Brandstetter, Sepp Hochreiter. *NeurIPS 2019*. **arXiv:** `1806.07857`.
- **Mathematical Mechanism (Literature):** Transforms a delayed-reward MDP into a return-equivalent MDP with redistributed step rewards $R_{t+1} = g(\tau_{0:t+1}) - g(\tau_{0:t})$ where $g$ predicts expected final return from trajectory prefix, aiming for $\mathbb{E}[\sum_{k>t} R_k \mid s_t, a_t] = 0$. Uses an LSTM (or contribution analysis) trained via supervised regression on episode return.
- **Assumptions:** Return-equivalence preserves optimal policies in MDPs; supervised sequence predictor accurately identifies reward-causing events rather than predictive-but-noncausal correlates.
- **Demonstrated Results:** Exponential speedup over $\mathrm{TD}(\lambda)$ and MCTS on synthetic delayed-reward tasks; improvements over PPO on delayed-reward Atari games.
- **Known Limitations & Counterevidence:** **Critical limitation for CLAR:** Predictive return decomposition ($g(\tau_{0:t}) - g(\tau_{0:t-1})$) assigns credit to *any* event that updates the predicted return—including **spurious non-causal predictors** (CC-06) and confounded observations (CC-03)! It measures informational surprise about return, not interventional causal effect.
- **Applicability to CLAR (Deduction):** Mandatory baseline in Section 13 (CC-02, CC-06). Expected to perform strongly on CC-02 (delayed credit) and fail catastrophically on CC-06 (spurious predictors) unless modified with interventional adjustment.
- **Grayskull Implementability (Assessment):** Standard LSTM/RNN forward sequence prediction; sequential token-by-token dependencies limit parallel tile utilization unless batched across many episodes.

### D8. Harutyunyan et al. (2019) — *Hindsight Credit Assignment* (HCA)
- **Verified Metadata:** Anna Harutyunyan, Will Dabney, Thomas Mesnard, Mohammad Gheshlaghi Azar, Bilal Piot, Nicolas Heess, Hado van Hasselt, Gregory Wayne, Satinder Singh, Doina Precup, Rémi Munos. *NeurIPS 2019*. **arXiv:** `1912.02503`.
- **Mathematical Mechanism (Literature):** Rewrites policy gradient / value estimation using a hindsight distribution $h(a \mid s_t, F)$ estimating the probability that action $a$ was taken at $s_t$ given future outcome/state $F$, weighting returns by the importance ratio $1 - \pi(a\mid s_t)/h(a\mid s_t, F)$ (or return-conditioned ratio).
- **Assumptions:** Accurate estimation of hindsight classifier $h(a\mid s_t, F)$ under behavior policy $\pi$; Markovian state or sufficient history representation.
- **Demonstrated Results:** Reduced variance and solved aliased/delayed credit assignment toy environments where standard bootstrapping failed.
- **Known Limitations & Counterevidence:** Conditioning on full future states $F$ can leak action identity even when the action did not affect reward, causing the estimator to collapse toward high-variance REINFORCE; sensitive to estimation error in $h$.
- **Applicability to CLAR (Deduction):** Connects retrospective attribution $C(e_t, M_t, \mathcal{I}_t, \mathbf{R}_t)$ with probabilistic inference over past actions given outcomes; informs why CLAR must separate online policy inputs from retrospective attribution.
- **Grayskull Implementability (Assessment):** Hindsight classifier is a small MLP/linear readout over stored eligibility/memory traces; lightweight matmul on e75.

### D9. Mesnard et al. (2021) — *Counterfactual Credit Assignment in Model-Free Reinforcement Learning* (CCA)
- **Verified Metadata:** Thomas Mesnard, Théophane Weber, Fabio Viola, Shantanu Thakoor, Alaa Saade, Anna Harutyunyan, Will Dabney, Tom Stepleton, Nicolas Heess, Arthur Guez, Éric Moulines, Marcus Hutter, Lars Buesing, Rémi Munos. *ICML 2021*. **arXiv:** `2011.09464`.
- **Mathematical Mechanism (Literature):** Introduces future-conditional value functions $V(x_t, \Phi_t)$ as baselines in policy gradients, where $\Phi_t$ is a learned summary of future trajectory events constrained to be statistically independent of action $A_t$ given history $H_t$ (so $\Phi_t$ captures exogenous "luck" / environment noise $U$, not action consequences).
- **Assumptions:** Action-independence constraint $\Phi_t \perp A_t \mid H_t$ holds approximately; if violated, the policy gradient becomes biased.
- **Demonstrated Results:** Substantially reduced policy-gradient variance in stochastic delayed-reward tasks by subtracting exogenous outcome variance.
- **Known Limitations & Counterevidence:** Enforcing exact action-independence of hindsight representations in deep networks is difficult (adversarial/MI penalty approximations can leak action info); still targets scalar expected return rather than multi-objective or synergistic mechanism decomposition.
- **Applicability to CLAR (Deduction):** Key baseline for separating exogenous noise/confounding from causal action effect; directly inspires CLAR's explicit information-exclusion contracts in Callosum (`INTERFACE-CONTRACT.md`).
- **Grayskull Implementability (Assessment):** Future-conditional baseline critic can execute asynchronously on e75 during retrospective attribution phase.

### D10. Meulemans et al. (2023) — *Would I Have Gotten That Reward? Long-Term Credit Assignment by Counterfactual Contribution Analysis* (COCOA)
- **Verified Metadata:** Alexander Meulemans, Simon Schug, Seijin Kobayashi, Nathaniel Daw, João Sacramento. *NeurIPS 2023* (preprint June 2023). **arXiv:** `2306.16803`.
- **Mathematical Mechanism (Literature):** Replaces state-conditioned HCA with **reward-conditioned** counterfactual contribution analysis: estimates $P(R_k \mid s_t, a_t)$ versus the counterfactual marginal $P(R_k \mid s_t)$ (or alternative actions $a'$) using temporal reward-prediction models, directly quantifying whether a specific future reward would still have been obtained under an alternative action.
- **Assumptions:** Future rewards are attributable to identifiable reward events/objects; sufficient exploration to estimate counterfactual reward probabilities across actions.
- **Demonstrated Results:** Eliminates the action-leakage degeneracy of state-based HCA and achieves strong long-horizon delayed credit assignment with lower variance than REINFORCE and HCA.
- **Known Limitations & Counterevidence:** Pairwise single-action counterfactuals can still under-represent higher-order multi-action synergies (e.g., XOR/AND across two actions at different times, CC-04) unless explicitly conditioned on joint action combinations or interaction terms.
- **Applicability to CLAR (Deduction):** Closest existing RL framework to CLAR's definition $C_{t,k}(a,a') = \mathbb{E}[R_k\mid do(A_t=a), H_t] - \mathbb{E}[R_k\mid do(A_t=a'), H_t]$; implemented as a primary baseline in Stage C and extended in CLAR to vector objectives and interaction tensors.
- **Grayskull Implementability (Assessment):** Counterfactual queries over finite action sets $a, a'$ batch naturally across the batch dimension (tile height 32) on Grayskull e75.

### D11. Bellec et al. (2020) — *A Solution to the Learning Dilemma for Recurrent Networks of Spiking Neurons* (e-prop)
- **Verified Metadata:** Guillaume Bellec, Franz Scherr, Anand Subramoney, Elias Hajek, Darjan Salaj, Robert Legenstein, Wolfgang Maass. *Nature Communications*, 11:3625, July 2020. **DOI:** `10.1038/s41467-020-17236-y`.
- **Mathematical Mechanism (Literature):** Factorizes the BPTT gradient $\frac{dE}{dW_{ji}} = \sum_t L_j^t e_{ji}^t$ into a strictly local forward-propagated **eligibility trace** $e_{ji}^t = \frac{\partial z_j^t}{\partial h_j^t} \epsilon_{ji}^t$ (capturing internal neuronal/synaptic dynamics such as adaptive thresholds with long time constants $\tau_a$) multiplied by a local online **learning signal** $L_j^t$ broadcast from output errors (symmetric, random/broadcast alignment, or adaptive).
- **Assumptions:** Truncates indirect cross-neuron recurrent gradient paths through future spikes (retaining only cell-local temporal dependencies in $e_{ji}^t$); requires a broadcast learning signal $L_j^t$.
- **Demonstrated Results:** Approaches BPTT accuracy on speech recognition (TIMIT) and delayed cue-accumulation RL benchmarks while operating strictly online with $O(N^2)$ memory and local updates.
- **Known Limitations & Counterevidence:** Dropping cross-neuron recurrent Jacobian terms causes gradient bias whenever credit must flow through multi-hop recurrent state interactions; random broadcast feedback (`random e-prop`) degrades on deep or complex credit routing tasks compared to symmetric feedback.
- **Applicability to CLAR (Deduction):** Primary biological/neuromorphic local-learning mechanism for CC-10 and CLAR's e150 (local eligibility traces) $\leftrightarrow$ e75 (structured causal learning signals $L_j^t$) split. Directly connects to Minicolumn R2-05 findings.
- **Grayskull Implementability (Assessment):** Highly favorable when eligibility traces are factorized (rank-1 or low-rank outer products per neuron/mechanism); full dense $N \times N$ synapse eligibility matrices quickly hit Tensix L1 SRAM limits (1 MB/core), motivating low-rank eligibility sketches.

---

## II. Adjacent Papers (11)

### A1. Peters, Bühlmann, & Meinshausen (2016) — *Causal Inference Using Invariant Prediction: Identification and Confidence Intervals* (ICP)
- **Verified Metadata:** Jonas Peters, Peter Bühlmann, Nicolai Meinshausen. *Journal of the Royal Statistical Society: Series B*, 78(5):947–1012, 2016. **DOI:** `10.1111/rssb.12167`, **arXiv:** `1501.01332`.
- **Mathematical Mechanism (Literature):** Given data from multiple environments $e \in \mathcal{E}$ (arising from interventions not directly targeting outcome $Y$), intersects all variable subsets $S$ for which the conditional distribution $P^e(Y\mid X_S)$ remains invariant across $e \in \mathcal{E}$. Proves that the intersection $\hat{S} = \bigcap_{S \text{ invariant}} S$ is a subset of the true causal parents $\mathrm{Pa}(Y)$ with controlled family-wise error rate.
- **Assumptions:** Invariant structural equation for $Y$ across all environments $e \in \mathcal{E}$ (no direct intervention on $Y$ or unobserved confounders shifting across $e$).
- **Demonstrated Results:** Conservative, statistically calibrated identification of causal parents; outputs empty set (abstention) rather than false positives when environments lack sufficient interventional diversity.
- **Known Limitations & Counterevidence:** Computationally combinatorial in feature dimension; conservative (may miss true parents if environments do not intervene on them); assumes linear/parametric residual tests in standard form.
- **Applicability to CLAR (Deduction):** Blueprint for CLAR's CC-06 (rejecting spurious predictors across environment shifts) and calibrated abstention when interventional evidence is insufficient.
- **Grayskull Implementability (Assessment):** Small-scale subset invariance tests run fast on CPU; residual projections for batched hypotheses can run on e75.

### A2. Arjovsky, Bottou, Gulrajani, & Lopez-Paz (2019) — *Invariant Risk Minimization* (IRM)
- **Verified Metadata:** Martin Arjovsky, Léon Bottou, Ishaan Gulrajani, David Lopez-Paz. *arXiv preprint*, July 2019. **arXiv:** `1907.02893`.
- **Mathematical Mechanism (Literature):** Replaces ERM with a bi-level objective seeking representation $\Phi$ such that a single classifier $w$ is simultaneously optimal across all training environments $e \in \mathcal{E}_{\mathrm{tr}}$, relaxed via the IRMv1 gradient penalty $\sum_e R^e(\Phi) + \lambda \|\nabla_{w|w=1.0} R^e(w\cdot \Phi)\|^2$.
- **Assumptions:** Causal features exist whose optimal predictor is invariant across environments; spurious features vary across environments.
- **Demonstrated Results:** Improved OOD generalization on Colored MNIST where ERM failed completely due to spurious color correlation.
- **Known Limitations & Counterevidence:** See A3 (Rosenfeld et al., 2021) — severe theoretical and empirical failure modes in nonlinear regimes and with few environments.
- **Applicability to CLAR (Deduction):** Cautionary precedent: penalty-based invariance regularizers alone do not guarantee causal credit recovery without genuine interventional variation or explicit mechanism modeling.
- **Grayskull Implementability (Assessment):** Standard gradient penalty; not needed as a hardware kernel.

### A3. Rosenfeld, Ravikumar, & Risteski (2021) — *The Risks of Invariant Risk Minimization*
- **Verified Metadata:** Elan Rosenfeld, Pradeep Ravikumar, Andrej Risteski. *ICLR 2021*. **arXiv:** `2010.05761`.
- **Mathematical Mechanism (Literature):** Proves that in linear settings IRM requires at least $E > d_s$ diverse environments (linear in spurious feature dimension $d_s$), and in nonlinear regimes there exist near-optimal solutions to the IRM objective that still exploit spurious features and fail catastrophically OOD.
- **Assumptions:** Standard latent-factor generative model with invariant and environmental (spurious) dimensions.
- **Demonstrated Results:** Formal counterexamples showing IRM can match or underperform ERM under moderate OOD shift.
- **Known Limitations & Counterevidence:** Applies specifically to IRM/v1 formulations; does not rule out active interventional identification.
- **Applicability to CLAR (Deduction):** Critical counterevidence motivating CLAR's active intervention / explicit causal discovery design rather than relying on passive regularization for CC-06.
- **Grayskull Implementability (Assessment):** Theoretical negative result; informs experimental controls.

### A4. Locatello et al. (2019) — *Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations*
- **Verified Metadata:** Francesco Locatello, Stefan Bauer, Mario Lucic, Gunnar Rätsch, Sylvain Gelly, Bernhard Schölkopf, Olivier Bachem. *ICML 2019*, PMLR 97:4114–4124. **arXiv:** `1811.12359`.
- **Mathematical Mechanism (Literature):** Proves an impossibility theorem: for any generative model $p(z,x)$, there exist infinitely many entangled latent models with identical marginal distribution $p(x)$, so unsupervised disentanglement is fundamentally impossible without inductive biases on both models and data.
- **Assumptions:** Purely observational i.i.d. data without supervision, interventions, or temporal/structural inductive biases.
- **Demonstrated Results:** Large-scale empirical study (12,000+ models across 6 VAE variants) showing random seed and hyperparameters mattered more than objective function for disentanglement, and disentanglement alone did not consistently improve downstream sample efficiency.
- **Known Limitations & Counterevidence:** Subsequent work showed weak supervision, paired interventions, or temporal sparsity can restore identifiability up to permutation/scaling.
- **Applicability to CLAR (Deduction):** Directly warns against expecting an unsupervised reservoir or geometry transform $T(h)$ to spontaneously disentangle causal mechanisms without interventional signals or explicit structural priors (Section 6 & 14).
- **Grayskull Implementability (Assessment):** Theoretical constraint on architecture claims.

### A5. Goyal et al. (2021) — *Recurrent Independent Mechanisms* (RIMs)
- **Verified Metadata:** Anirudh Goyal, Alex Lamb, Jordan Hoffmann, Shagun Sodhani, Sergey Levine, Yoshua Bengio, Bernhard Schölkopf. *ICLR 2021*. **arXiv:** `1909.10893`.
- **Mathematical Mechanism (Literature):** Partitions recurrent hidden state into $K$ modular recurrent cells with independent dynamics; at each step only top-$k$ mechanisms activate via input-key attention competition, and active modules communicate sparsely via attention.
- **Assumptions:** Environment dynamics decompose into loosely coupled dynamical subsystems that interact sparsely.
- **Demonstrated Results:** Improved OOD generalization on bouncing-ball physics, copying tasks with varying lengths, and Atari when distractor objects or dynamics changed.
- **Known Limitations & Counterevidence:** Uses end-to-end global BPTT across all modules; top-$k$ hard routing can suffer optimization instability (similar to Minicolumn R2-08 hard selective write failure); modules do not guarantee causal identifiability without interventional supervision.
- **Applicability to CLAR (Deduction):** Directly relevant architectural predecessor for CLAR's modular dynamics and CC-07 (localized mechanism replacement), though CLAR tests local learning and soft/explicit routing rather than global-BPTT top-$k$ attention.
- **Grayskull Implementability (Assessment):** $K$ small independent recurrent blocks suffer severe tile-padding waste if each module width $< 32$; requires packing modules along a batched/blocked tile dimension to utilize Tensix cores efficiently.

### A6. Bengio et al. (2020) — *A Meta-Transfer Objective for Learning to Disentangle Causal Mechanisms*
- **Verified Metadata:** Yoshua Bengio, Tristan Deleu, Nasim Rahaman, Nan Rosemary Ke, Sébastien Lachapelle, Olexa Bilaniuk, Anirudh Goyal, Christopher Pal. *ICLR 2020*. **arXiv:** `1901.10912`.
- **Mathematical Mechanism (Literature):** Exploits **adaptation speed under sparse interventional shifts** as a meta-objective: models with the correct causal factorization $P(A)P(B\mid A)$ adapt in fewer gradient steps after an intervention on $A$ than anti-causal factorizations $P(B)P(A\mid B)$, because only one factor needs updating.
- **Assumptions:** Distribution shifts are sparse (affecting single causal mechanisms); access to multiple interventional episodes.
- **Demonstrated Results:** Recovered causal direction in bivariate discrete/continuous and small multivariate settings solely from adaptation speed.
- **Known Limitations & Counterevidence:** Requires repeated interventional shifts across tasks; adaptation-speed signal can be noisy under finite samples or mismatched learning rates.
- **Applicability to CLAR (Deduction):** Directly informs CC-07 (mechanism replacement adaptation cost) as both a diagnostic metric and a potential causal-structure discovery signal.
- **Grayskull Implementability (Assessment):** Adaptation-speed comparison requires parallel evaluation of candidate factorizations; easily vectorized on CPU or e75 for small candidate graphs.

### A7. Ke et al. (2020) — *Learning Neural Causal Models from Unknown Interventions* (SDI)
- **Verified Metadata:** Nan Rosemary Ke, Olexa Bilaniuk, Anirudh Goyal, Stefan Bauer, Hugo Larochelle, Bernhard Schölkopf, Michael C. Mozer, Chris Pal, Yoshua Bengio. *ICLR 2020* (preprint 2019). **arXiv:** `1910.01075`.
- **Mathematical Mechanism (Literature):** Separates structural parameters $\gamma_{ij}$ (encoding edge probabilities in a DAG) from functional neural parameters $\theta$; alternates updating $\theta$ on observational data and updating $\gamma$ via meta-gradients on post-intervention adaptation loss without knowing which node was intervened upon.
- **Assumptions:** Single-variable (or sparse) interventions per regime; acyclicity; sufficient sample size per interventional regime.
- **Demonstrated Results:** Recovered causal graphs up to ~15 nodes under unknown interventions where purely observational methods stayed stuck in Markov equivalence classes.
- **Known Limitations & Counterevidence:** Bi-level optimization is sensitive to hyperparameters and computationally expensive; does not explicitly preserve calibrated posterior uncertainty over competing graphs (commits to point probabilities $\sigma(\gamma_{ij})$).
- **Applicability to CLAR (Deduction):** Relevant neural causal baseline for Stage C; highlights why CLAR's Bayesian posterior $P(\mathcal{G}, \theta \mid \mathcal{D})$ is safer in small, uncertain causal regimes.
- **Grayskull Implementability (Assessment):** Structural adjacency masking is small dense elementwise multiplication; straightforward on CPU/e75.

### A8. Toth et al. (2022) — *Active Bayesian Causal Inference* (ABCI)
- **Verified Metadata:** Christian Toth, Lars Lorch, Christian Knoll, Andreas Krause, Franz Pernkopf, Robert Peharz, Julius von Kügelgen. *NeurIPS 2022*. **arXiv:** `2206.02063`.
- **Mathematical Mechanism (Literature):** Maintains a joint posterior $P(\mathcal{G}, \theta \mid \mathcal{D})$ over causal graphs and mechanisms (using DiBS/GP models) and selects the next intervention $do(X_i=x)$ maximizing expected information gain (mutual information) specifically about a **target causal query** $Q$ rather than the entire graph.
- **Assumptions:** Known intervention space; tractable posterior approximation over DAGs and functional mechanisms.
- **Demonstrated Results:** Achieved lower interventional error with far fewer experiments than random interventions or full-graph active causal discovery.
- **Known Limitations & Counterevidence:** Posterior inference over DAGs scales super-exponentially in exact form and relies on variational approximations for larger graphs.
- **Applicability to CLAR (Deduction):** Direct mathematical blueprint for CLAR Section 14 (posterior over competing structural hypotheses $P(\mathcal{G}, \theta\mid \mathcal{D})$ and consequential active curiosity—selecting interventions that reduce uncertainty about reward-relevant causal mechanisms rather than irrelevant distractors).
- **Grayskull Implementability (Assessment):** For small mechanism sets ($M \le 8$), exact discrete hypothesis posteriors vectorize cleanly; larger graphs require amortized inference on e75.

### A9. Hayes et al. (2022) & Roijers et al. (2013) — *Multi-Objective Reinforcement Learning & Sequential Decision-Making*
- **Verified Metadata:**
  - Conor F. Hayes, Roxana Rădulescu, Eugenio Bargiacchi, Johan Källström, Matthew Macfarlane, Mathieu Reymond, Timothy Verstraeten, Luisa M. Zintgraf, Richard Dazeley, Fredrik Heintz, Enda Howley, Athirai A. Irissappane, Patrick Mannion, Ann Nowé, Gabriel Ramos, Marcello Restelli, Peter Vamplew, Diederik M. Roijers. *Autonomous Agents and Multi-Agent Systems*, 36:26, 2022. **DOI:** `10.1007/s10458-022-09552-y`, **arXiv:** `2103.09568`.
  - Diederik M. Roijers, Peter Vamplew, Shimon Whiteson, Richard Dazeley. *JAIR*, 48:67–113, 2013. **DOI:** `10.1613/jair.3987`.
- **Mathematical Mechanism (Literature):** Proves that linear scalarization $u(\mathbf{r}) = \mathbf{w}^\top \mathbf{r}$ can only ever recover policies on the **convex coverage set (CCS)** of the Pareto frontier; policies lying in non-convex (concave) regions of the Pareto front are provably unreachable by *any* positive linear weight vector $\mathbf{w}$ under deterministic policies, requiring vector-valued returns $\mathbf{V}^\pi \in \mathbb{R}^K$, nonlinear utility functions, lexicographic ordering, or constrained/Pareto-dominance optimization.
- **Assumptions:** Multi-objective MDP with vector reward $\mathbf{R}_t \in \mathbb{R}^K$ and possibly unknown, nonlinear, or changing user utility $u(\cdot)$.
- **Demonstrated Results:** Formal taxonomy separating Expected Scalarized Return (ESR) vs. Scalarized Expected Return (SER) and showing catastrophic loss of Pareto-optimal solutions under premature linear scalarization.
- **Known Limitations & Counterevidence:** Maintaining the full Pareto front grows exponentially with objective count $K$ in the worst case; requires bounded objective channels or structured utility boundaries.
- **Applicability to CLAR (Deduction):** Direct foundation for CLAR Section 9: keeping $\mathbf{R}_t \in \mathbb{R}^K$ vector-valued throughout valuation $V$ and credit $C$, restricting scalarization to the explicit executive decision boundary $\pi$, and demonstrating experimentally how premature linear scalarization destroys non-convex Pareto solutions and cross-objective mechanism transfer.
- **Grayskull Implementability (Assessment):** Vectorizing $K$ objective channels across the column/channel dimension of a 32-wide tile (`K <= 32`) incurs near-zero extra latency on Grayskull compared to $K=1$ scalar outputs!

### A10. Pearl (2001) — *Direct and Indirect Effects* & Heskes et al. (2020) — *Causal Shapley Values*
- **Verified Metadata:**
  - Judea Pearl, *UAI 2001*, pp. 411–420. **arXiv:** `1301.2300`.
  - Tom Heskes, Evi Sijben, Ioan Gabriel Bucur, Tom Claassen, *NeurIPS 2020*. **arXiv:** `2011.01625`.
  - (Also contrasting additive SHAP: Scott M. Lundberg & Su-In Lee, *NeurIPS 2017*, **arXiv:** `1705.07874`.)
- **Mathematical Mechanism (Literature):** Pearl (2001) defines Controlled Direct Effect $\mathrm{CDE}(m) = \mathbb{E}[Y\mid do(x,m)] - \mathbb{E}[Y\mid do(x',m)]$, Natural Direct Effect (NDE), and Natural Indirect Effect (NIE), proving non-parametric mediation decomposition (and that $\mathrm{Total} \neq \mathrm{NDE} + \mathrm{NIE}$ symmetrically under interactions unless signs are properly defined). Heskes et al. (2020) replace observational conditioning in Shapley values with interventional do-expectations to separate direct vs. indirect causal attributions.
- **Assumptions:** Mediation identification requires sequential ignorability / no confounder of mediator-outcome affected by treatment (Pearl's cross-world independence for NDE/NIE; weaker assumptions suffice for CDE).
- **Demonstrated Results:** Formal separation of mediated vs. direct causal effects; demonstrates that standard observational SHAP (Lundberg & Lee, 2017) assigns credit to correlated non-causal features and splits synergistic interactions arbitrarily into additive shares.
- **Known Limitations & Counterevidence:** NDE/NIE are Layer 3 cross-world counterfactuals (unidentifiable without strong assumptions even with randomized treatment if mediator is unrandomized); even Causal Shapley forces an additive summary that hides synergy ($I_{AB}$) and redundancy unless interaction indices are reported separately.
- **Applicability to CLAR (Deduction):** Directly governs CC-04 (synergy/redundancy: reporting $I_{AB} = R_{11}-R_{10}-R_{01}+R_{00}$ explicitly instead of flattening via additive Shapley) and CC-05 (mediation: separating identifiable total effect and CDE from unidentifiable cross-world NDE/NIE).
- **Grayskull Implementability (Assessment):** Exact factorial interventional grids for small action/mediator sets execute as small batched matmuls on e75.

### A11. Jain & Wallace (2019) — *Attention Is Not Explanation* & Foerster et al. (2018) — *COMA*
- **Verified Metadata:**
  - Sarthak Jain & Byron C. Wallace, *NAACL 2019*. **arXiv:** `1902.10186`.
  - Jakob Foerster, Gregory Farquhar, Triantafyllos Afouras, Nantas Nardelli, Shimon Whiteson, *AAAI 2018*. **arXiv:** `1705.08926`.
- **Mathematical Mechanism (Literature):** Jain & Wallace show adversarial permutation/construction of wildly different attention weight distributions $\alpha'$ that leave model output unchanged, proving attention weights are not faithful causal attributions. Foerster et al. (COMA) compute multi-agent counterfactual advantage $A^a(s, \mathbf{u}) = Q(s, \mathbf{u}) - \sum_{u'^a} \pi^a(u'^a\mid \tau^a) Q(s, (\mathbf{u}^{-a}, u'^a))$ holding other agents' actions fixed.
- **Assumptions:** COMA assumes a centralized critic with accurate counterfactual $Q(s, \mathbf{u})$ across unvisited joint action combinations.
- **Demonstrated Results:** Jain & Wallace empirically falsified attention-as-explanation across text classification/QA benchmarks. COMA improved multi-agent credit assignment in StarCraft micromanagement.
- **Known Limitations & Counterevidence:** COMA's counterfactual marginalization depends on off-support generalization of the centralized critic; attention weights remain strictly non-causal without interventional verification.
- **Applicability to CLAR (Deduction):** Enforces Anti-Failure Requirement (Section 19): never equate attention weights with causal credit; COMA provides the multi-channel counterfactual advantage baseline for CC-01 and CC-04.
- **Grayskull Implementability (Assessment):** Multi-channel advantage marginalization is a small tensor contraction over action cardinality on e75.

---

## III. Orthogonal Transferable Mechanisms (11)

### O1. Jaeger (2001) & Maass, Natschläger, & Markram (2002) — *Echo State Networks (ESN) & Liquid State Machines (LSM)*
- **Verified Metadata:**
  - Herbert Jaeger, *GMD Report 148*, 2001. **DOI:** `10.24406/publica-fhg-291111`.
  - Wolfgang Maass, Thomas Natschläger, Henry Markram, *Neural Computation*, 14(11):2531–2560, 2002. **DOI:** `10.1162/089976602760407955`.
- **Mathematical Mechanism (Literature):** Fixed random recurrent dynamical system $h_{t+1} = (1-\gamma)h_t + \gamma \tanh(W_{\mathrm{res}} h_t + W_{\mathrm{in}} x_t)$ with spectral radius $\rho(W_{\mathrm{res}}) < 1$ (Echo State Property / fading memory + separation property), paired with a linear or ridge-regression readout trained without BPTT.
- **Assumptions:** Fading memory (past inputs decay exponentially); task depends on a smooth functional of recent input history within the reservoir's memory capacity ($MC \le N$ for linear reservoirs).
- **Demonstrated Results:** Universal approximation of time-invariant fading-memory filters; fast linear training with zero vanishing-gradient BPTT cost.
- **Known Limitations & Counterevidence:** Fundamental **memory-nonlinearity tradeoff**: nonlinear dynamics needed for interaction/XOR computation reduce linear memory capacity; exponential fading memory collapses over long variable delays with distractors (CC-02) unless augmented with selective gating or persistent memory!
- **Applicability to CLAR (Deduction):** Essential baseline (Section 13) and the starting point for CLAR's e150 reservoir; directly tests whether an un-gated reservoir fails CC-02/CC-04 and whether adding multiscale eligibility + R2-08 soft selective memory fixes it.
- **Grayskull Implementability (Assessment):** Single tiled matmul + `tanh` per step; naturally fits Tensix L1 SRAM if reservoir dimension $N$ is a multiple of 32 (e.g., 128–1024), though small single-step batch=1 execution is host-dispatch bound on Grayskull (as measured in Minicolumn R2-07 and stress tests).

### O2. Voelker, Kajić, & Eliasmith (2019) — *Legendre Memory Units (LMU)* & Gu et al. (2020) — *HiPPO*
- **Verified Metadata:**
  - Aaron R. Voelker, Ivana Kajić, Chris Eliasmith, *NeurIPS 2019*. **Proceedings URL:** `https://proceedings.neurips.cc/paper/2019/hash/952285b9b7e7a1be5ff7849d44e50d68-Abstract.html`.
  - Albert Gu, Tri Dao, Stefano Ermon, Atri Rudra, Christopher Ré, *NeurIPS 2020*. **arXiv:** `2008.07669`.
- **Mathematical Mechanism (Literature):** Projects continuous-time input history $u(t)$ onto orthogonal polynomial bases (shifted Legendre polynomials in LMU; generalized measure-weighted polynomials in HiPPO) via closed-form linear ODEs $\dot{m}(t) = A m(t) + B u(t)$, achieving optimal polynomial compression of a sliding window of length $\theta$ (or exponentially/power-law discounted history).
- **Assumptions:** Continuous-time or discretized linear recurrence; fixed window length $\theta$ (LMU) or measure decay (HiPPO-LegS).
- **Demonstrated Results:** Orders-of-magnitude longer memory retention than standard LSTMs on psMNIST and Mackey-Glass with tiny state sizes and closed-form non-learned recurrent matrices.
- **Known Limitations & Counterevidence:** Purely linear temporal compression cannot selectively ignore distractors (unlike gated selective writes); window length $\theta$ limits exact retention unless scale-invariant HiPPO-LegS is used, whose matrix $A$ depends on $1/t$.
- **Applicability to CLAR (Deduction):** Transferable orthogonal primitive for Section 8 (multiscale/polynomial eligibility bank vs. exponential vs. selective writes in CC-02).
- **Grayskull Implementability (Assessment):** Discretized fixed matrix $A_d$ is a single tile matmul (`[B, d] @ [d, d]`) with zero dynamic routing, well-suited to Grayskull BF16, though high-order Legendre conditioning requires checking BF16 stability vs. diagonal exponential banks.

### O3. Orvieto et al. (2023) — *Resurrecting Recurrent Neural Networks for Long Sequences* (LRU)
- **Verified Metadata:** Antonio Orvieto, Samuel L. Smith, Albert Gu, Anushan Fernando, Caglar Gulcehre, Razvan Pascanu, Soham De. *ICML 2023*. **arXiv:** `2303.06349`.
- **Mathematical Mechanism (Literature):** Diagonal complex linear recurrence $h_t = \Lambda h_{t-1} + \gamma \odot B x_t$ with log-uniform ring initialization of eigenvalues $|\lambda_k| \in [r_{\min}, r_{\max}]$ and exponential parameterization $\lambda_k = \exp(-\exp(\nu_k) + i \exp(\theta_k))$ plus input normalization $\gamma_k = \sqrt{1 - |\lambda_k|^2}$.
- **Assumptions:** Linear recurrence interleaved with pointwise nonlinear MLPs suffices for long-range sequence modeling.
- **Demonstrated Results:** Matches deep SSMs (S4) on Long Range Arena while remaining a simple diagonal linear RNN.
- **Known Limitations & Counterevidence:** Still relies on global BPTT/parallel scan for training; very slow eigenvalues ($|\lambda_k| \to 1$) are numerically fragile in low precision (BF16).
- **Applicability to CLAR (Deduction):** Directly informs Section 8's explicit continuous-time decay $\alpha_i(\Delta t) = \exp(-\Delta t/\tau_i)$ and highlights the **BF16 rounding-to-unity hazard** when $\Delta t / \tau_i < 2^{-8} \approx 3.9\times 10^{-3}$ (since BF16 has only 7 mantissa bits, $\text{bf16}(1 - \epsilon) = 1.0$ for $\epsilon < 2^{-8}$!).
- **Grayskull Implementability (Assessment):** Diagonal elementwise multiply-add is extremely fast and L1-friendly on Grayskull, *provided* decay quantization error in BF16 is mitigated via lazy updates or exact FP32/log-space timing on Callosum.

### O4. Benna & Fusi (2016) — *Computational Principles of Synaptic Memory Consolidation*
- **Verified Metadata:** Marcus K. Benna, Stefano Fusi. *Nature Neuroscience*, 19:1697–1706, 2016. **DOI:** `10.1038/nn.4401`.
- **Mathematical Mechanism (Literature):** Bidirectional cascade of coupled biochemical variables $u_1, \dots, u_m$ with geometrically spaced timescales $\tau_k \propto 2^k$ inside each synapse, transferring fast changes into progressively slower variables to approximate power-law memory retention $t^{-1/2}$ and achieve near-linear capacity $O(N/\log N)$ without catastrophic forgetting.
- **Assumptions:** Uncorrelated random memory patterns; continuous-valued internal synaptic state variables across $m$ timescales.
- **Demonstrated Results:** Overcame the $O(\sqrt{N})$ palimpsest memory capacity bound of single-timescale synapses while maintaining fast initial learning.
- **Known Limitations & Counterevidence:** Power-law decay still gradually erases old memories under continuous noisy input unless writes are selectively gated; increases state storage by factor $m$.
- **Applicability to CLAR (Deduction):** Direct inspiration for comparing multiscale exponential / power-law eligibility cascades against R2-08 selective writes in CC-02 (Section 8).
- **Grayskull Implementability (Assessment):** Coupled cascade update is a tridiagonal linear operator across $m$ timescales (`m <= 8`), implementable as fused elementwise ops on Grayskull, subject to BF16 slow-timescale underflow/rounding.

### O5. Gerstner et al. (2018) — *Eligibility Traces and Plasticity on Behavioral Time Scales* & Sutton (1988) — *TD($\lambda$)*
- **Verified Metadata:**
  - Wulfram Gerstner, Marco Lehmann, Vasiliki Liakoni, Dane Corneil, Johanni Brea. *Frontiers in Neural Circuits*, 12:53, 2018. **DOI:** `10.3389/fncir.2018.00053`.
  - Richard S. Sutton. *Machine Learning*, 3(1):9–44, 1988. **DOI:** `10.1007/BF00115009`.
- **Mathematical Mechanism (Literature):** Neo-Hebbian three-factor rule $\dot{w}_{ij} = M(t) e_{ij}(t)$, where eligibility trace $\dot{e}_{ij} = -e_{ij}/\tau_e + H(\text{pre}_i, \text{post}_j)$ bridges millisecond neural activity and second-scale behavioral outcomes modulated by third factor $M(t)$ (reward prediction error, surprise, novelty). Sutton (1988) formalizes $\mathrm{TD}(\lambda)$ with decaying eligibility trace $e_t = \gamma\lambda e_{t-1} + \nabla V(s_t)$.
- **Assumptions:** Scalar neuromodulatory third factor $M(t)$ suffices; exponentially decaying temporal relevance matches environment delay structure.
- **Demonstrated Results:** Biologically grounded experimental evidence for synaptic tagging and delayed dopaminergic modulation; foundational temporal credit assignment in RL.
- **Known Limitations & Counterevidence:** A single global scalar third factor $M(t)$ **cannot** distinguish multiple independent causal mechanisms (CC-01) or multiple objectives (Section 9), and exponential decay conflates wall-clock/step recency with causal relevance (CC-02).
- **Applicability to CLAR (Deduction):** Defines both the $\mathrm{TD}(\lambda)$/eligibility baseline (Section 13) and the exact weakness CLAR aims to solve: replacing a scalar third factor with **structured, mechanism- and objective-indexed causal learning signals** from e75.
- **Grayskull Implementability (Assessment):** Elementwise trace decay + scaled outer-product accumulation maps cleanly to Tensix SFPU + FPU when rank-factorized.

### O6. Miconi, Rawal, Clune, & Stanley (2019) — *Backpropamine: Differentiable Neuromodulated Plasticity*
- **Verified Metadata:** Thomas Miconi, Aditya Rawal, Jeff Clune, Kenneth O. Stanley. *ICLR 2019*. **arXiv:** `2002.10585`.
- **Mathematical Mechanism (Literature):** Each weight combines a fixed structural weight $w_{ij}$ and a plastic fast weight $\mathrm{Hebb}_{ij}(t)$ updated via $\mathrm{Hebb}_{ij}(t+1) = \mathrm{clip}(\mathrm{Hebb}_{ij}(t) + M(t) x_i(t) x_j(t))$, where neuromodulator $M(t)$ is emitted by the network itself and meta-trained via outer-loop BPTT.
- **Assumptions:** Inner-loop local plasticity governed by outer-loop gradient meta-optimization across episodic tasks.
- **Demonstrated Results:** Solved cue-association and rapid within-episode adaptation tasks where standard RNNs struggled.
- **Known Limitations & Counterevidence:** Still requires outer-loop global BPTT to meta-learn the plasticity coefficients and neuromodulator network; dense $N \times N$ fast weight matrix scales quadratically in memory.
- **Applicability to CLAR (Deduction):** Shows how selective write gating $g_t$ and neuromodulated memory $M_{t+1} = (1-g_t)M_t + g_t \widehat{M}_t$ can decouple neural activity from persistent memory modification (Section 8).
- **Grayskull Implementability (Assessment):** Fast-weight state $M_t \in \mathbb{R}^{D\times D}$ fits comfortably in e150 L1 SRAM for $D \le 256$ (128 KB in BF16), enabling persistent on-device state across steps.

### O7. Schlag, Irie, & Schmidhuber (2021) — *Linear Transformers Are Secretly Fast Weight Programmers* & Plate (1995) — *Holographic Reduced Representations*
- **Verified Metadata:**
  - Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber. *ICML 2021*. **arXiv:** `2102.11174`.
  - Tony A. Plate. *IEEE Transactions on Neural Networks*, 6(3):623–641, 1995. **DOI:** `10.1109/72.377968`.
- **Mathematical Mechanism (Literature):** Schlag et al. prove linear attention is an additive fast-weight memory $W_t = W_{t-1} + v_t \otimes k_t$ and show it suffers severe interference/capacity limits; replacing additive write with the **delta rule** $W_t = W_{t-1} + \beta_t (v_t - W_{t-1} k_t) \otimes k_t$ dramatically increases associative capacity. Plate (1995) binds role-filler pairs via circular convolution into fixed-width vectors with approximate unbinding.
- **Assumptions:** Keys $k_t$ are approximately orthogonal (or delta-rule normalized); fixed memory matrix capacity bounds number of independent associations ($O(d)$ orthogonal keys).
- **Demonstrated Results:** Delta-rule fast weights vastly outperform additive linear transformers on associative retrieval and algorithmic sequence tasks.
- **Known Limitations & Counterevidence:** Delta memory has hard capacity $O(d)$ orthogonal keys and degrades when irrelevant distractor writes overwrite stored keys (the exact phenomenon Minicolumn R2-03 & R2-08 uncovered!).
- **Applicability to CLAR (Deduction):** Directly unifies Minicolumn R2-03 (delta memory recoverability 0.999) and R2-08 (soft selective write gating $g_t$ preventing distractor overwrite) with CLAR's selective memory operator $P(M_t, h_t, g_t)$.
- **Grayskull Implementability (Assessment):** Delta-rule associative lookup `M @ k` and rank-1 update `M + g * outer(v - M@k, k)` are native tiled matrix ops on Grayskull!

### O8. Tallec & Ollivier (2018) — *UORO*, Murray (2019) — *RFLO*, & Marschall, Cho, & Savin (2020) — *Unified Online RNN Learning*
- **Verified Metadata:**
  - Corentin Tallec & Yann Ollivier, *ICLR 2018*. **arXiv:** `1702.05043`.
  - James M. Murray, *eLife*, 8:e43299, 2019. **DOI:** `10.7554/eLife.43299`.
  - Owen Marschall, Kyunghyun Cho, Cristina Savin, *JMLR*, 21(135):1–34, 2020. **arXiv:** `1907.02649`.
- **Mathematical Mechanism (Literature):** Exact RTRL requires $O(N^3)$ memory and $O(N^4)$ compute per step. UORO uses a rank-1 random projection $(\tilde{h}, \tilde{\theta})$ to yield an unbiased stochastic estimate of the RTRL Jacobian in $O(N^2)$ time/memory. RFLO drops off-diagonal recurrent Jacobian terms (like e-prop) and pairs diagonal eligibility traces with random feedback alignment. Marschall et al. organize all online RNN algorithms (RTRL, UORO, KF-RTRL, RFLO, e-prop, DNI) on a unified bias-variance-cost frontier.
- **Assumptions:** Smooth recurrent dynamics; local availability of forward sensitivities.
- **Demonstrated Results:** RFLO and e-prop achieve low variance at the cost of Jacobian-truncation bias; UORO is unbiased in expectation but suffers high variance on long horizons.
- **Known Limitations & Counterevidence:** None of these local online algorithms match full BPTT on arbitrary deep chaotic recurrences; Marschall et al. quantify the exact trade-off between locality, bias, variance, and horizon length.
- **Applicability to CLAR (Deduction):** Directly shapes CC-10 (local learning): forces CLAR to evaluate **behavioral attribution accuracy** separately from **parameter-gradient cosine similarity**, and explains why R2-05 found compressed eligibility traces can still yield strong task accuracy despite imperfect gradient fidelity.
- **Grayskull Implementability (Assessment):** Rank-1/diagonal traces ($O(N)$ or $O(Nr)$) avoid $O(N^3)$ memory explosion and fit easily in Tensix SRAM.

### O9. Williams & Beer (2010) — *Nonnegative Decomposition of Multivariate Information* (PID)
- **Verified Metadata:** Paul L. Williams & Randall D. Beer. *arXiv preprint*, April 2010. **arXiv:** `1004.2515`.
- **Mathematical Mechanism (Literature):** Decomposes joint mutual information $I(Y; A, B)$ into four nonnegative atoms: **Unique**($A$), **Unique**($B$), **Redundant**($A, B$), and **Synergistic**($A, B$), resolving the sign ambiguity of classical co-information / interaction information.
- **Assumptions:** Discrete (or well-estimated) joint probability distributions; specific choice of redundancy measure $I_{\min}$ (later refined by Bertschinger et al., etc.).
- **Demonstrated Results:** Cleanly distinguishes AND (mixed synergy/redundancy), OR, and XOR (pure synergy: $I(Y;A)=I(Y;B)=0$ while $I(Y;A,B)=1$ bit).
- **Known Limitations & Counterevidence:** Observational PID measures statistical information, not interventional causation (unless applied to interventional distributions $P(Y\mid do(A,B))$); multiple competing definitions of redundancy exist.
- **Applicability to CLAR (Deduction):** Directly informs CC-04 (synergy & redundancy): motivates representing causal credit as a structured main-effect + interaction decomposition $(C_A, C_B, I_{AB}, \mathrm{Red}_{AB})$ rather than forcing additive credit shares.
- **Grayskull Implementability (Assessment):** Small interaction tensors over candidate causal mechanisms ($M \times M$) are tiny compared to neural layers and run trivially on e75 or CPU.

### O10. Raghu et al. (2017) — *SVCCA*, Kornblith et al. (2019) — *CKA*, & Bansal, Nakkiran, & Barak (2021) — *Model Stitching*
- **Verified Metadata:**
  - Maithra Raghu, Justin Gilmer, Jason Yosinski, Jascha Sohl-Dickstein, *NeurIPS 2017*. **arXiv:** `1706.05806`.
  - Simon Kornblith, Mohammad Norouzi, Honglak Lee, Geoffrey Hinton, *ICML 2019*. **arXiv:** `1905.00414`.
  - Yamini Bansal, Preetum Nakkiran, Boaz Barak, *NeurIPS 2021*. **arXiv:** `2106.07682`.
- **Mathematical Mechanism (Literature):** SVCCA denoises representations via SVD then computes canonical correlations (invariant to affine transforms). CKA computes normalized HSIC between Gram matrices $K=XX^\top, L=YY^\top$ (invariant to orthogonal transforms and isotropic scaling, avoiding CCA degeneracy when $d > n$). Model stitching freezes upstream module $A$ (seed 1) and downstream module $B$ (seed 2) and inserts a minimal linear/1x1 stitching adapter $S$ to test functional compatibility.
- **Assumptions:** Representations evaluated over a shared probe dataset; linear stitching adapter must have constrained capacity so it does not solve the task itself.
- **Demonstrated Results:** CKA robustly identifies layer correspondence across seeds; model stitching reveals functional interchangeability even when raw coordinates differ.
- **Known Limitations & Counterevidence:** **Crucial warning for CLAR Section 10 & 19:** High CKA, SVCCA, linear decoding, or even successful stitching on observational data does **not** prove causal correspondence—spurious correlates can align across seeds with CKA $\approx 1$ while failing causal intervention tests!
- **Applicability to CLAR (Deduction):** Forms the multi-pronged Callosum interface-stability diagnostic suite (CC-09): CKA + SVCCA + leakage probes + cross-seed model stitching + **causal interchange interventions** (the decisive causal criterion).
- **Grayskull Implementability (Assessment):** Offline/diagnostic evaluation on host CPU using captured Callosum tensors.

### O11. Davies et al. (2018) — *Loihi: A Neuromorphic Manycore Processor with On-Chip Learning*
- **Verified Metadata:** Mike Davies, Narayan Srinivasa, Tsung-Han Lin, Gautham Chinya, Yongqiang Cao, Sri Harsha Choday, Georgios Dimou, Prasad Joshi, Nabil Imam, Shweta Jain, Yuyun Liao, Chit-Kwan Lin, Andrew Lines, Ruokun Liu, Deepak Mathaikutty, Steven McCoy, Arnab Paul, Jonathan Tse, Guruguhanathan Venkataramanan, Yi-Hsin Weng, Andreas Wild, Yoonseok Yang, Hong Wang. *IEEE Micro*, 38(1):82–99, 2018. **DOI:** `10.1109/MM.2018.112130359`.
- **Mathematical Mechanism (Literature):** Event-driven asynchronous manycore neuromorphic processor (128 neuromorphic cores) with local programmable three-factor plasticity engines, local dendritic/synaptic eligibility traces, and fine-grained sparse spike routing across on-chip NoC.
- **Assumptions:** Sparse event-driven spiking workloads amortize NoC message costs; local SRAM stores synaptic weights and traces per core.
- **Demonstrated Results:** Orders-of-magnitude lower energy than CPUs/GPUs on sparse event-driven inference and local plasticity tasks.
- **Known Limitations & Counterevidence:** **Critical hardware contrast with Tenstorrent Grayskull (Deduction):** Grayskull is **not** an asynchronous spike-routing chip like Loihi! Grayskull is a synchronous tile-based (`32×32`) SIMD/matrix accelerator with coarse-grained host dispatch over PCIe (`~50–150 μs`/op dispatch floor) and asymmetric PCIe topology on this workstation (`e150` Gen4×16 vs. `e75` Gen3×4). Therefore, biologically inspired fine-grained spiking or step-by-step scalar routing will be *slower* on Grayskull than CPU unless batched and formulated as dense/block-sparse tiled operations with persistent on-device state!
- **Applicability to CLAR (Deduction):** Grounds Section 16 (Hardware Investigation): prohibits assuming neuromorphic = fast on Grayskull; forces an honest performance model comparing CPU vs. single-card vs. dual-card execution.
- **Grayskull Implementability (Assessment):** Direct architectural contrast guiding CC-11 kernel design (batched tiled recurrence, persistent device tensors, avoiding scalar PCIe ping-pong).

---

## IV. Cross-Cutting Synthesis: Literature Claims vs. CLAR Hypotheses

| Research Question | Verified Literature Consensus | Unresolved Gap Targeted by CLAR |
|---|---|---|
| Can passive predictive models recover causal credit? | **No** (Pearl 2009; Bareinboim et al. 2022 CHT; Locatello et al. 2019; Rosenfeld et al. 2021). | CLAR explicitly separates observational uncertainty from interventional identifiability and tests active intervention acquisition. |
| Does return decomposition solve delayed causal credit? | **Partially** — RUDDER solves delayed *predictive* credit (Arjona-Medina 2019), but conflates spurious predictors with causes; COCOA/CCA improve counterfactual attribution (Mesnard 2021; Meulemans 2023) for scalar rewards. | CLAR tests structured non-additive, multi-objective causal credit under confounding, mediation, synergy, and spurious predictors. |
| Do reservoirs + local traces preserve causal decomposition? | **Open / Skeptical** — ESN/LSM face memory-nonlinearity tradeoffs (Jaeger 2001); e-prop/RFLO have gradient truncation bias (Bellec 2020; Marschall 2020); scalar 3-factor rules collapse mechanisms (Gerstner 2018). | CLAR tests whether multiscale/soft-write memory + structured mechanism/objective-indexed learning signals overcome these known bottlenecks—and falsifies the hypothesis if simpler baselines win. |
| Does premature scalarization hurt MORL credit? | **Yes** — proven loss of non-convex Pareto solutions (Roijers 2013; Hayes 2022). | CLAR tests whether preserving vector credit channels also improves mechanism transfer (CC-07) and causal attribution fidelity. |
| Is dual-card e150+e75 physically advantageous? | **Unproven / Skeptical** — Loihi's event-driven locality does not automatically translate to tile-based PCIe accelerators (Davies 2018 vs. Grayskull architecture). | CLAR benchmarks CPU vs. single-card vs. dual-card empirically on CC-11 before making any scaling claims. |
