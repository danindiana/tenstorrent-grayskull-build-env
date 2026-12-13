# CLAR-Causal Round 2 Literature Addendum (`LITERATURE-R2`)

Builds directly upon Round 1's 33 verified citations (`../LITERATURE.md`, bringing total verified works to **39**), adding 6 verified papers governing Round 2's core transitions (`L2`/`L3`/`L4`: hidden-mechanism discovery, online changepoint localization, continual resistance, and higher-order Möbius interactions).

---

### R2-L1. Ahuja, Mahajan, Wang, & Bengio (2023) — *Interventional Causal Representation Learning*
- **Verified Metadata:** Kartik Ahuja, Divyat Mahajan, Yixin Wang, Yoshua Bengio. *ICML 2023*. **arXiv:** `2209.11924`.
- **Mathematical Mechanism (Literature):** Proves that hard (`do(Z_j=c)`) or imperfect single-node interventions expose geometric support/covariance signatures of latent factors $Z$ through unknown polynomial/invertible mixing maps $\phi(Z)$, identifying $Z$ up to permutation and scaling (or block-affine equivalence under multi-node interventions).
- **Applicability to R2-02:** Exact theoretical foundation for why CLAR's interventional covariance-shift & paired-trajectory discovery identifies hidden mechanisms up to permutation while observational Gaussian data cannot.

### R2-L2. Lachapelle et al. (2022) — *Disentanglement via Mechanism Sparsity Regularization: A New Principle for Nonlinear ICA*
- **Verified Metadata:** Sébastien Lachapelle, Pau Rodríguez López, Yash Sharma, Katie Everett, Rémi Le Priol, Alexandre Lacoste, Simon Lacoste-Julien. *CLeaR 2022*. **arXiv:** `2107.10098`.
- **Mathematical Mechanism (Literature):** Proves latent variables in temporal/interventional nonlinear ICA are identifiable up to permutation and elementwise reparameterization when causal transition/intervention graphs are sparse.
- **Applicability to R2-02:** Motivates sparse nonlinear mixing & unknown-target regime tests in `discovery/hidden_mechs.py`.

### R2-L3. Hyvärinen, Sasaki, & Turner (2019) — *Nonlinear ICA Using Auxiliary Variables and Generalized Contrastive Learning*
- **Verified Metadata:** Aapo Hyvärinen, Hiroaki Sasaki, Richard E. Turner. *AISTATS 2019*. **arXiv:** `1805.08651`.
- **Mathematical Mechanism (Literature):** Uses contrastive learning with auxiliary environment/time variables $u$ (across which latent components modulate independently) to recover latent independent components up to permutation and smooth scalar nonlinearities.
- **Applicability to R2-02:** Direct foundation for multi-environment mechanism-shift discovery (Regime 6 in `R2-02`) and clarifies why i.i.d. single-environment observations fail.

### R2-L4. Adams & MacKay (2007) — *Bayesian Online Changepoint Detection* (BOCPD)
- **Verified Metadata:** Ryan Prescott Adams, David J.C. MacKay. *arXiv preprint*, Oct 2007. **arXiv:** `0710.3742`.
- **Mathematical Mechanism (Literature):** Maintains an exact online posterior over run length $r_t$ (steps since last abrupt parameter change) via message passing combining hazard rate $H(r_{t-1})$ and conjugate predictive likelihoods $P(x_t \mid r_{t-1}, \mathcal{D})$.
- **Applicability to R2-04:** Blueprint for CLAR's unannounced mechanism-change detector (`clar/unannounced_revision.py`) detecting unknown $t^*$ and localizing $f_j \to f'_j$ without reset flags.

### R2-L5. Kirkpatrick et al. (2017) — *Overcoming Catastrophic Forgetting in Neural Networks* (EWC)
- **Verified Metadata:** James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz, Joel Veness, Guillaume Desjardins, Andrei A. Rusu, Kieran Milan, John Quan, Tiago Ramalho, Agnieszka Grabska-Barwinska, Demis Hassabis, Claudia Clopath, Dharshan Kumaran, Raia Hadsell. *PNAS*, 114(13):3521–3526, 2017. **DOI:** `10.1073/pnas.1611835114`, **arXiv:** `1612.00796`.
- **Mathematical Mechanism (Literature):** Penalizes weight drift proportional to diagonal Fisher information $F_i$ computed on prior tasks: $\mathcal{L}(\theta) = \mathcal{L}_{\mathrm{new}}(\theta) + \frac{\lambda}{2}\sum_i F_i (\theta_i - \theta_{i,\mathrm{old}})^2$.
- **Known Limitations:** Requires knowing task boundaries to snapshot $(\theta_{\mathrm{old}}, F)$; under unannounced in-stream mechanism replacement (`R2-04`), naive EWC either resists adapting the changed mechanism $j$ or forgets unaffected mechanisms if $\lambda$ is too small.
- **Applicability to R2-04:** Mandatory continual-learning baseline in `R2-04`.

### R2-L6. Grabisch & Roubens (1999) — *An Axiomatic Approach to the Concept of Interaction Among Players in Cooperative Games*
- **Verified Metadata:** Michel Grabisch, Marc Roubens. *International Journal of Game Theory*, 28:547–565, 1999. **DOI:** `10.1007/s001820050125`.
- **Mathematical Mechanism (Literature):** Formalizes the Möbius transform and Shapley/Banzhaf interaction indices $I(S)$ for arbitrary subsets $S \subseteq \{1,\dots,M\}$, proving exact uniqueness of the Möbius representation and showing why first-order Shapley values collapse higher-order synergy and redundancy.
- **Applicability to R2-06:** Exact mathematical foundation for CLAR's order-2 and order-3 Möbius causal interaction tensor vs. additive Shapley baselines (`counterfactual/higher_order.py`).
