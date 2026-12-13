# CLAR-Causal Specification Fidelity & Adversarial Audit Report

**Document Status:** Stage E — Complete Audit & Pre-Confirmation Remediation Record  
**Independence Disclosure (Mandatory per Section 11):** The construct-by-construct fidelity audit was conducted by a **separate-context automated AI auditor subagent** (`Specification Fidelity Auditor`, conversation `0b248462-c140-4abc-8ee1-1e0094475fde`) that did NOT generate the implementation and was given hostile adversarial instructions. Because this was an automated separate-context AI audit rather than an external human third-party review, we explicitly disclose this limitation and do **not** claim external human independent verification.

---

## 1. Summary of Pre-Freeze Audit Findings & Remediations

Prior to freezing Stage F confirmation seeds (`[9001..9005]`), the hostile auditor identified **6 CRITICAL** and **9 HIGH** fidelity discrepancies in the initial Stage D codebase. All critical and high findings were remediated, verified with 29/29 passing tests (including 15/15 deliberate mutation tests `MUT-01`..`MUT-15`), and locked into versioned protocol **`CLAR-CAUSAL-PROTO-v2.0-FROZEN`** (`protocols/protocol_v2.json`, preserving `protocol_v1.json` untouched).

| Severity & ID | Finding Caught by Auditor | Remediation Applied Before Stage F | Status |
|---|---|---|---|
| **CRITICAL-01** | `generate_cc05` leaked ground-truth `mediator_confounded` inside `learner_data["mediator_confounding_possible"]`, and `estimate_mediation` hardcoded `noise_var=0.1` (causing `te_mae=0.34`). | Removed key from `learner_data` completely; replaced with explicit protocol-level modeling assumption `assume_unconfounded_mediator: bool`; added empirical residual variance estimation and explicit wide mediator epistemic bounds when abstaining. | **RESOLVED** |
| **CRITICAL-02** | CC-04 continuous branch hardcoded exact oracle feature `(a + b > 0.5)`. | Replaced with generic, threshold-agnostic 2D Gaussian RBF grid (`5×5` centers over `[-1, 1]^2`) + polynomial basis; respects `intervention_flag`; separated main-effect epistemic std from `iab_epistemic_std`. | **RESOLVED** |
| **CRITICAL-03** | CC-08 (`clar/geometry.py`) had 140× parameter mismatch (`G1=6` vs `G5=838`), trivial `delta_leak==0` by construction (disjoint heads), non-compliant interchange, and unused `a_train`. | Rebuilt `clar/geometry.py` with matched trainable parameter budgets (`~290–372` params across all 8 families), **true reservoir-space interchange** $h' = h_b + T_i^\dagger(T_i(h_s)-T_i(h_b))$ through a **shared downstream predictor $V(h')$** (making `delta_leak` genuinely non-trivial!), and interventional action-channel alignment using `a_train`. | **RESOLVED** |
| **CRITICAL-04** | CC-07 (`ModularVectorCLAR`) sliced unrotated `x[:, m*2:(m+1)*2]`, handing CLAR the oracle parent graph. | Applied random Haar orthogonal rotation `Q` to `x` in `generate_cc07`; gave EVERY module in `ModularVectorCLAR` the **full rotated `x[6]` and `a[3]`** (zero column slicing!). | **RESOLVED** |
| **CRITICAL-05** | `HYPOTHESES.md` H6 required raw `ood_mse < 0.15` despite irreducible Bayes noise floor `Var(U_Y)+Var(U_R) = 0.260`. | Documented transparently and froze `protocol_v2.json` with `H6_cc06_excess_ood_mse_max = 0.10` above the `0.260` Bayes floor (raw `ood_mse < 0.360`), preserving `protocol_v1.json` untouched. | **RESOLVED** |
| **CRITICAL-06** | `infer_obs_equiv_pair` wrapped `reference/exact_credit.py` directly (tautological differential test) and used a hardcoded mock dict for mutations. | Implemented independent Bayesian log-likelihood inference directly in `CLARCausalCore` with genuine algorithmic mutations (`ignore_intervention_flag_mutation` passes `obs` through mutilated `do`-likelihood; `drop_prior_mutation` applies degenerate prior). | **RESOLVED** |
| **HIGH-01** | `MultiscaleEligibilityBank` left `lazy_bf16_guard` and `accum_dt` as dead code and was unused. | Implemented genuine FP64 `accum_dt` lazy BF16 guard inside `MultiscaleEligibilityBank.step()` and wired `MultiscaleEligibilityBank` directly into CC-10 temporal rollouts and `MUT-01`/`MUT-14`. | **RESOLVED** |
| **HIGH-02** | CC-02 `d=64, T=50s` gate collapsed (`t0_mae=0.716`) due to unscaled gate sparsity weight `0.05` across 65 steps; note CC-02 still trains `gate_net` via BPTT (explicitly disclosed below). | Scaled sparsity weight inversely with horizon (`0.04 / sqrt(T)`) to resolve gate collapse; **open limitation explicitly retained**: CC-02 gate training uses BPTT (not strictly local learning—local learning is isolated and tested cleanly in CC-10). | **PARTIALLY RESOLVED (Disclosed)** |
| **HIGH-03** | `CallosumEnvelope.validate()` omitted `dtype`, `temporal_meaning`, `exclusions`, mutability, and `LEARNING_SIGNAL` online block. | Enforced exact `dtype` verification, `ALLOWED_TEMPORAL_MEANINGS`, mandatory `REQUIRED_ONLINE_EXCLUSIONS` attestation, read-only NumPy buffers (`setflags(write=False)`), and blocked `LEARNING_SIGNAL` online. | **RESOLVED** |
| **HIGH-04** | Silent observational fallback in `estimate_independent_mechanisms` and `DownstreamSubstrateS2`. | Removed silent fallback; both now return `NON_IDENTIFIABLE` / `abstain=True` (`fitted=False`) when interventional data is absent. | **RESOLVED** |
| **HIGH-05** | `MUT-01` tested a synthetic array instead of CLAR code; 4 registry mutations missing. | Rewired `MUT-01` directly to `MultiscaleEligibilityBank.normalize_local`; added `MUT-12` (`entangle_slices`), `MUT-13` (`enable_global_bptt`), `MUT-14` (`collapse_mechanisms`), `MUT-15` (`bypass_callosum_exclusion`). | **RESOLVED** |
| **HIGH-06** | CC-09 leakage probe was Ridge-only on independent noise; stitching measured `pred_mse` not causal credit MAE; dead `e_swap_m0` code. | Added nonlinear MLP leakage probe alongside Ridge; evaluated **held-out stitched causal credit MAE**; removed dead code; isolated `S2` per-objective slots cleanly. | **RESOLVED** |
| **HIGH-07** | `select_action_decision_boundary` ignored uncertainty bounds (`R_stds`, `beta`). | Added conservative LCB `R_lcb = R_means - beta * R_stds` and abstention threshold to `select_action_decision_boundary`; evaluated linear Pareto baseline strictly on feasible actions `{A0, A1, A2}`. | **RESOLVED** |
| **HIGH-08** | CC-10 was a 1-step static MLP disconnected from Callosum `LEARNING_SIGNAL`. | Upgraded CC-10 to a multi-step temporal rollout (`T=5`, physical `dt=0.5s`, leaky retention `alpha_rec`) wired to `MultiscaleEligibilityBank` and transmitting `CallosumEnvelope(LEARNING_SIGNAL)`. | **RESOLVED** |
| **HIGH-09** | `SoftSelectiveSlotMemory.write` counted `n_writes` only for `eff_g > 0.5`. | Updated to count every non-zero memory write (`eff_g > 0.0`) and linear occupancy blend matching docstring; `ClockBundle.validate()` now enforces `math.isfinite()`. | **RESOLVED** |

---

## 2. Mutation Test Suite Verification (15 / 15 Caught)

All 15 deliberate specification-violation mutations in `mutation-tests/test_mutations.py` are verified caught by `pytest` (`29 passed in 1.54s` including 14 reference & differential tests):

| Mutation ID | Targeted Construct | Deliberate Violation | Detection Mechanism | Result |
|---|---|---|---|---|
| `MUT-01` | `CR-03` | Normalize eligibility across mechanisms (axis 2) instead of feature axis (-1) | Cross-mechanism perturbation invariance check | **CAUGHT** |
| `MUT-02` | `CR-07` | Drop uniform Bayesian prior on observationally equivalent pair | Abstention + epistemic std $\ge 0.30$ check | **CAUGHT** |
| `MUT-03` | `CR-06` | Share parameters across independent mechanism modules in CC-07 | Interference + frozen-mechanism credit error check | **CAUGHT** |
| `MUT-04` | `CR-06/08` | Silently flatten vector objectives $\mathbf{R}_t \in \mathbb{R}^K$ to scalar mean | CC-01 off-diagonal leakage & main MAE check | **CAUGHT** |
| `MUT-05` | `CR-07/08` | Remove causal parent mask / allow spurious cue $S$ into predictor | CC-06 spurious credit + OOD MSE check | **CAUGHT** |
| `MUT-06` | `CR-10` | Deliver `VERIFIED_OUTCOME` or `hidden_u` key to online Callosum receiver | `CallosumBus` `PermissionError` boundary enforcement | **CAUGHT** |
| `MUT-07` | `CR-07/08` | Ignore intervention flag $\mathcal{I}_t$ under confounding (CC-03) | Sign-reversal & credit error check | **CAUGHT** |
| `MUT-08` | `CR-08` | Drop interaction tensor $\mathbf{C}^{(2)} = I_{AB}$ (additive-only) on XOR | CC-04 interaction MAE check | **CAUGHT** |
| `MUT-09` | `CR-01/02` | Conflate logical tick $\Delta t \equiv 1$ with physical time $\Delta t_{\mathrm{env}}$ | 500× physical-dt state sensitivity check | **CAUGHT** |
| `MUT-10` | `CR-07/08` | Zero out epistemic variance $\sigma_{\mathrm{epi}} \equiv 0$ on unidentifiable query | Abstention & epistemic uncertainty check | **CAUGHT** |
| `MUT-11` | `CR-04` | Force `g_t = 1` always-write in selective memory | Active-idle zero-write invariance check | **CAUGHT** |
| `MUT-12` | `CR-05` | Entangle mechanism geometry slices by $45^\circ$ rotation at interchange | CC-08 `delta_leak` & `delta_abs` commuting check | **CAUGHT** |
| `MUT-13` | `CR-11` | Silently enable global BPTT inside `CLAR_LocalExact` | Local flag & gradient-alignment audit | **CAUGHT** |
| `MUT-14` | `CR-03` | Average eligibility signals across independent mechanisms | Mechanism-isolation zero-bleed check | **CAUGHT** |
| `MUT-15` | `CR-10` | Omit mandatory online `exclusions` attestation in Callosum envelope | `CallosumBus` `PermissionError` audit | **CAUGHT** |

---

## 3. Remaining Explicitly Disclosed Simplifications & Gaps

To uphold anti-failure integrity (Section 19), we record every remaining gap openly rather than hiding it:
1. **CC-02 Soft-Gate Optimization Uses BPTT:** While CC-10 proves strictly local three-factor learning works without global BPTT across multi-step physical decay, `CLARDelayedCreditReservoir` in CC-02 still trains its `gate_net` via end-to-end BPTT. Combining purely local learning with selective soft-write gating at $N_{\mathrm{dist}}=64$ remains an open research problem.
2. **Modular File Consolidation:** Constructs `CR-01`..`CR-11` are consolidated across 6 focused implementation modules (`reference/clocks.py`, `clar/callosum.py`, `clar/memory.py`, `clar/reservoir_elig.py`, `clar/causal_core.py`, `clar/geometry.py`, `clar/heterogeneous_local.py`) rather than 11 one-class files.
3. **Analytic vs. Amortized Structural Posterior:** `CLARCausalCore` uses exact closed-form Bayesian conjugate/mutilated updates for small mechanism counts ($M \le 3$); scaling exact discrete structural posteriors $P(\mathcal{G}, \theta \mid \mathcal{D})$ beyond $M \approx 8$ requires amortized variational graph inference (e.g., DiBS/ABCI), which is out of scope for this falsification prototype.
4. **No External Human Auditor:** Automated separate-context AI audit only.
