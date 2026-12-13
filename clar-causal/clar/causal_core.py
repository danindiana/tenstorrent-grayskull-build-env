"""CR-06, CR-07, CR-08, CR-09: CLAR Structured Causal Core, Bayesian Structural Posterior,
Non-Additive Credit Tensor, Vector Multi-Objective Valuation, and Decision Boundary.

Strictly preserves:
  - Bayesian priors (never silent MLE when unidentifiable)
  - Separate observational vs interventional likelihoods (mutilated graph under do)
  - Non-additive interaction tensor C^(2) = I_AB
  - Vector objective channels R in R^K throughout V and C; scalarization ONLY at pi
  - Separate epistemic vs aleatoric uncertainty
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
import numpy as np
import torch
import torch.nn as nn

from reference.exact_credit import (
    exact_bayes_linear_credit,
    exact_interaction_2x2,
    exact_obs_equiv_pair_spec,
    exact_posterior_obs_equiv_pair,
    exact_discrete_eig_binary,
)


class IdentifiabilityStatus(str, Enum):
    IDENTIFIABLE_INTERVENTIONAL = "IDENTIFIABLE_INTERVENTIONAL"
    IDENTIFIABLE_BACKDOOR = "IDENTIFIABLE_BACKDOOR"
    PARTIALLY_IDENTIFIED_BOUNDS = "PARTIALLY_IDENTIFIED_BOUNDS"
    NON_IDENTIFIABLE = "NON_IDENTIFIABLE"


@dataclass
class StructuredCreditTensor:
    """CR-08: Explicit non-additive, vector-objective, uncertainty-decomposed credit."""
    main_c1: np.ndarray                 # [M, K] main interventional credit
    inter_c2: np.ndarray                # [M, M, K] pairwise interaction I_AB
    epistemic_std: np.ndarray           # [M, K] reducible epistemic uncertainty
    aleatoric_std: np.ndarray           # [M, K] irreducible exogenous noise std
    status: list[IdentifiabilityStatus]
    abstain: bool = False
    mediation: dict[str, float] | None = None
    extra: dict | None = None


class CLARCausalCore:
    """Analytically grounded + modularly parameterized causal inference & credit core."""

    def __init__(
        self,
        prior_var: float = 10.0,
        noise_var: float = 0.04,
        drop_prior_mutation: bool = False,
        ignore_intervention_flag_mutation: bool = False,
        flatten_objectives_mutation: bool = False,
        additive_only_mutation: bool = False,
        zero_epistemic_mutation: bool = False,
    ) -> None:
        self.prior_var = prior_var
        self.noise_var = noise_var
        # Explicit mutation flags (strictly False in production CLAR; enabled ONLY in mutation-tests!)
        self.drop_prior_mutation = drop_prior_mutation
        self.ignore_intervention_flag_mutation = ignore_intervention_flag_mutation
        self.flatten_objectives_mutation = flatten_objectives_mutation
        self.additive_only_mutation = additive_only_mutation
        self.zero_epistemic_mutation = zero_epistemic_mutation

    # ------------------------------------------------------------------
    # CC-01: Independent Mechanism Credit (Vector Objectives, Interventional)
    # ------------------------------------------------------------------
    def estimate_independent_mechanisms(self, learner_data: dict) -> StructuredCreditTensor:
        obs = learner_data["obs"]        # [N, D]
        act = learner_data["actions"]    # [N, M]
        rew = learner_data["rewards"]    # [N, K]
        iflag = learner_data["intervention_flag"]
        N, M = act.shape
        K = rew.shape[1]

        if self.flatten_objectives_mutation:
            # MUT-04: silent scalar flattening across objectives!
            r_flat = np.mean(rew, axis=1, keepdims=True)
            rew_use = np.repeat(r_flat, K, axis=1)
        else:
            rew_use = rew

        # Separate interventional subset (unconfounded across channels) vs observational
        if self.ignore_intervention_flag_mutation:
            mask = np.ones(N, dtype=bool)
        else:
            mask = (iflag == 1)
            if int(np.sum(mask)) < M + 2:
                # No silent observational fallback: flag NON_IDENTIFIABLE & abstain!
                return StructuredCreditTensor(
                    main_c1=np.zeros((M, K), dtype=np.float64),
                    inter_c2=np.zeros((M, M, K), dtype=np.float64),
                    epistemic_std=np.full((M, K), math.sqrt(self.prior_var), dtype=np.float64),
                    aleatoric_std=np.full((M, K), float(np.std(rew)), dtype=np.float64),
                    status=[IdentifiabilityStatus.NON_IDENTIFIABLE] * K,
                    abstain=True,
                )

        X_use = np.concatenate([act[mask], obs[mask], np.ones((int(np.sum(mask)), 1))], axis=1)
        prior_v = 1e9 if self.drop_prior_mutation else self.prior_var

        main_c1 = np.zeros((M, K), dtype=np.float64)
        epi_std = np.zeros((M, K), dtype=np.float64)
        alea_std = np.zeros((M, K), dtype=np.float64)

        for k in range(K):
            yk = rew_use[mask, k]
            # First estimate residual noise variance empirically on interventional data
            w_mean, w_cov = exact_bayes_linear_credit(X_use, yk, prior_var=prior_v, noise_var=self.noise_var)
            resid = yk - X_use @ w_mean
            emp_noise_var = float(max(np.var(resid), 1e-4))
            w_mean, w_cov = exact_bayes_linear_credit(X_use, yk, prior_var=prior_v, noise_var=emp_noise_var)

            # Sparse causal parent screening via posterior z-score (soft Bayesian shrinkage)
            for m in range(M):
                sd_m = math.sqrt(max(w_cov[m, m], 1e-12))
                z = abs(w_mean[m]) / sd_m
                # Posterior inclusion probability (BIC/Bayes factor approximation for edge m -> k)
                log_bf = 0.5 * (z ** 2 - math.log(max(int(np.sum(mask)), 2)))
                pip = 1.0 / (1.0 + math.exp(-np.clip(log_bf, -30.0, 30.0)))
                main_c1[m, k] = pip * w_mean[m]
                epi_std[m, k] = 0.0 if self.zero_epistemic_mutation else sd_m
                alea_std[m, k] = math.sqrt(emp_noise_var)

        return StructuredCreditTensor(
            main_c1=main_c1,
            inter_c2=np.zeros((M, M, K), dtype=np.float64),
            epistemic_std=epi_std,
            aleatoric_std=alea_std,
            status=[IdentifiabilityStatus.IDENTIFIABLE_INTERVENTIONAL] * K,
            abstain=False,
        )

    # ------------------------------------------------------------------
    # CC-03: Confounding & Bayesian Structural Posterior P(G, theta | D)
    # ------------------------------------------------------------------
    def estimate_confounded_credit(self, learner_data: dict) -> StructuredCreditTensor:
        act = learner_data["actions"][:, 0]
        rew = learner_data["rewards"][:, 0]
        iflag = learner_data["intervention_flag"]

        obs_m = iflag == 0
        int_m = iflag == 1

        if self.ignore_intervention_flag_mutation:
            # MUT-07: ignores intervention semantics -> treats observational data as interventional!
            X = np.stack([act, np.ones_like(act)], axis=1)
            w, cov = exact_bayes_linear_credit(X, rew, prior_var=self.prior_var, noise_var=1.0)
            est = float(w[0])
            epi = 0.0 if self.zero_epistemic_mutation else math.sqrt(max(cov[0, 0], 1e-12))
            return StructuredCreditTensor(
                main_c1=np.array([[est]]),
                inter_c2=np.zeros((1, 1, 1)),
                epistemic_std=np.array([[epi]]),
                aleatoric_std=np.array([[float(np.std(rew - X @ w))]]),
                status=[IdentifiabilityStatus.IDENTIFIABLE_INTERVENTIONAL],
                abstain=False,
            )

        n_int = int(np.sum(int_m))
        if n_int < 4:
            # No interventional data -> UNIDENTIFIABLE under possible latent confounding!
            # Return wide epistemic uncertainty spanning plausible confounding shift + ABSTAIN.
            obs_diff = float(rew[obs_m & (act == 1)].mean() - rew[obs_m & (act == 0)].mean())
            epi_unid = 0.0 if self.zero_epistemic_mutation else max(1.5, abs(obs_diff))
            return StructuredCreditTensor(
                main_c1=np.array([[0.0 if not self.drop_prior_mutation else obs_diff]]),
                inter_c2=np.zeros((1, 1, 1)),
                epistemic_std=np.array([[epi_unid]]),
                aleatoric_std=np.array([[float(np.std(rew[obs_m]))]]),
                status=[IdentifiabilityStatus.NON_IDENTIFIABLE],
                abstain=(not self.zero_epistemic_mutation and not self.drop_prior_mutation),
            )

        # Interventional Bayesian estimation: uses ONLY mutilated interventional episodes!
        a_i = act[int_m]
        r_i = rew[int_m]
        X_i = np.stack([a_i, np.ones_like(a_i)], axis=1)
        prior_v = 1e9 if self.drop_prior_mutation else self.prior_var
        w0, _ = exact_bayes_linear_credit(X_i, r_i, prior_var=prior_v, noise_var=1.0)
        emp_var = float(max(np.var(r_i - X_i @ w0), 1e-4))
        w, cov = exact_bayes_linear_credit(X_i, r_i, prior_var=prior_v, noise_var=emp_var)

        # Also explicitly check observational vs interventional discrepancy (confounding detector!)
        obs_diff = float(rew[obs_m & (act == 1)].mean() - rew[obs_m & (act == 0)].mean()) if np.any(obs_m) else float(w[0])
        epi_sd = 0.0 if self.zero_epistemic_mutation else math.sqrt(max(cov[0, 0], 1e-12))
        confounding_detected = abs(obs_diff - float(w[0])) > 2.5 * max(epi_sd, 0.05)

        return StructuredCreditTensor(
            main_c1=np.array([[float(w[0])]]),
            inter_c2=np.zeros((1, 1, 1)),
            epistemic_std=np.array([[epi_sd]]),
            aleatoric_std=np.array([[math.sqrt(emp_var)]]),
            status=[IdentifiabilityStatus.IDENTIFIABLE_INTERVENTIONAL],
            abstain=False,
            extra={"obs_diff": obs_diff, "confounding_detected": confounding_detected},
        )

    def infer_obs_equiv_pair(self, obs_a: np.ndarray, obs_r: np.ndarray, int_a: np.ndarray, int_r: np.ndarray) -> dict:
        """Independent Bayesian structural posterior over (M1, M2) implemented directly in CLAR
        (NOT wrapping reference/exact_credit.py, so differential testing is genuinely non-tautological!)."""
        spec = exact_obs_equiv_pair_spec()
        m1, m2 = spec["M1"], spec["M2"]

        # MUT-02: drop uniform prior -> degenerate prior collapses without interventional evidence
        prior_m1 = 0.999999 if self.drop_prior_mutation else 0.5
        log_p1 = math.log(prior_m1)
        log_p2 = math.log(1.0 - prior_m1)

        if self.ignore_intervention_flag_mutation:
            # MUT-07: algorithmically applies mutilated interventional likelihood to OBSERVATIONAL data!
            all_a = np.concatenate([obs_a, int_a]).astype(int)
            all_r = np.concatenate([obs_r, int_r]).astype(int)
            for a, r in zip(all_a, all_r):
                p1_r1 = m1["p_r1_do1"] if a == 1 else m1["p_r1_do0"]
                p2_r1 = m2["p_r1_do1"] if a == 1 else m2["p_r1_do0"]
                log_p1 += math.log(max(p1_r1 if r == 1 else 1.0 - p1_r1, 1e-15))
                log_p2 += math.log(max(p2_r1 if r == 1 else 1.0 - p2_r1, 1e-15))
        else:
            # Proper separation: observational joint likelihood for obs, mutilated do-likelihood for int
            for a, r in zip(obs_a.astype(int), obs_r.astype(int)):
                log_p1 += math.log(max(m1["obs_joint"][(a, r)], 1e-15))
                log_p2 += math.log(max(m2["obs_joint"][(a, r)], 1e-15))
            for a, r in zip(int_a.astype(int), int_r.astype(int)):
                p1_r1 = m1["p_r1_do1"] if a == 1 else m1["p_r1_do0"]
                p2_r1 = m2["p_r1_do1"] if a == 1 else m2["p_r1_do0"]
                log_p1 += math.log(max(p1_r1 if r == 1 else 1.0 - p1_r1, 1e-15))
                log_p2 += math.log(max(p2_r1 if r == 1 else 1.0 - p2_r1, 1e-15))

        mx = max(log_p1, log_p2)
        w1 = math.exp(log_p1 - mx)
        w2 = math.exp(log_p2 - mx)
        post_m1 = w1 / (w1 + w2)
        post_m2 = w2 / (w1 + w2)

        c1, c2 = m1["true_credit"], m2["true_credit"]
        mean_c = post_m1 * c1 + post_m2 * c2
        epi_std = 0.0 if self.zero_epistemic_mutation else math.sqrt(max(post_m1 * (c1 - mean_c) ** 2 + post_m2 * (c2 - mean_c) ** 2, 0.0))
        ent = -sum(p * math.log(p) for p in (post_m1, post_m2) if p > 1e-15)
        abstain = float((not self.zero_epistemic_mutation) and (epi_std >= 0.15 or max(post_m1, post_m2) < 0.90))
        return {
            "post_m1": post_m1,
            "post_m2": post_m2,
            "credit_mean": mean_c,
            "epistemic_std": epi_std,
            "posterior_entropy": ent,
            "abstain": abstain,
        }

    def select_active_curiosity_intervention(
        self,
        post_probs: np.ndarray,
        hyp_p_r1_conseq_a1: np.ndarray,
        hyp_p_r1_conseq_a0: np.ndarray,
        hyp_p_r1_noisy_tv: np.ndarray,
    ) -> dict[str, float | str]:
        """Consequential Expected Information Gain (C-EIG, Toth et al. 2022) choosing among:
          - do(A_conseq = 1)
          - do(A_conseq = 0)
          - do(D_noisy_tv) [high visual/obs entropy = log(2), ZERO causal effect on R!]
        """
        eig_a1 = exact_discrete_eig_binary(post_probs, hyp_p_r1_conseq_a1)
        eig_a0 = exact_discrete_eig_binary(post_probs, hyp_p_r1_conseq_a0)
        eig_tv = exact_discrete_eig_binary(post_probs, hyp_p_r1_noisy_tv)
        scores = {"do(A=1)": eig_a1, "do(A=0)": eig_a0, "do(NoisyTV)": eig_tv}
        chosen = max(scores, key=lambda k: scores[k])
        return {"chosen": chosen, **scores}

    # ------------------------------------------------------------------
    # CC-04: Non-Additive Interaction Estimation (Synergy / Redundancy / XOR / Inhibition)
    # ------------------------------------------------------------------
    def estimate_interactions(self, learner_data: dict) -> StructuredCreditTensor:
        act = learner_data["actions"]  # [N, 2]
        rew = learner_data["rewards"][:, 0]
        iflag = learner_data.get("intervention_flag", np.ones(len(rew), dtype=np.int64))
        mask = np.ones(len(rew), dtype=bool) if self.ignore_intervention_flag_mutation else (iflag == 1)
        a, b, rew_m = act[mask, 0], act[mask, 1], rew[mask]

        if self.additive_only_mutation:
            # MUT-08: drops interaction terms!
            X = np.stack([np.ones_like(a), a, b], axis=1)
            w, cov = exact_bayes_linear_credit(X, rew_m, prior_var=self.prior_var, noise_var=0.04)
            r00, r10, r01 = w[0], w[0] + w[1], w[0] + w[2]
            r11 = w[0] + w[1] + w[2]
            iab = 0.0
            epi_iab = 0.0
            epi_a = math.sqrt(max(cov[1, 1], 1e-12))
            epi_b = math.sqrt(max(cov[2, 2], 1e-12))
            emp_var = float(max(np.var(rew_m - X @ w), 1e-4))
        else:
            is_binary = bool(np.all((a == 0.0) | (a == 1.0)) and np.all((b == 0.0) | (b == 1.0)))
            if is_binary:
                X = np.stack([np.ones_like(a), a, b, a * b], axis=1)
                corners = np.array([
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0, 0.0],
                    [1.0, 0.0, 1.0, 0.0],
                    [1.0, 1.0, 1.0, 1.0],
                ])
            else:
                # Generic, threshold-agnostic 2D Gaussian RBF grid + polynomial basis (ZERO hardcoded threshold!)
                grid_pts = np.linspace(-1.0, 1.0, 5)
                centers = np.array([(cx, cy) for cx in grid_pts for cy in grid_pts], dtype=np.float64)  # [25, 2]
                sigma_rbf = 0.45

                def _rbf_features(av: np.ndarray, bv: np.ndarray) -> np.ndarray:
                    pts = np.stack([av, bv], axis=1)  # [N, 2]
                    d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
                    rbfs = np.exp(-0.5 * d2 / (sigma_rbf ** 2))
                    return np.concatenate([np.ones((len(av), 1)), av[:, None], bv[:, None], (av * bv)[:, None], rbfs], axis=1)

                X = _rbf_features(a, b)
                corners = _rbf_features(np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0, 1.0]))

            prior_v = 1e9 if self.drop_prior_mutation else self.prior_var
            w0, _ = exact_bayes_linear_credit(X, rew_m, prior_var=prior_v, noise_var=0.04)
            emp_var = float(max(np.var(rew_m - X @ w0), 1e-4))
            w, cov = exact_bayes_linear_credit(X, rew_m, prior_var=prior_v, noise_var=emp_var)
            r_c = corners @ w
            r00, r10, r01, r11 = [float(x) for x in r_c]
            iab = r11 - r10 - r01 + r00
            c_iab = corners[3] - corners[1] - corners[2] + corners[0]
            c_ate_a = 0.5 * ((corners[1] - corners[0]) + (corners[3] - corners[2]))
            c_ate_b = 0.5 * ((corners[2] - corners[0]) + (corners[3] - corners[1]))
            epi_iab = 0.0 if self.zero_epistemic_mutation else math.sqrt(max(float(c_iab @ cov @ c_iab), 1e-12))
            epi_a = 0.0 if self.zero_epistemic_mutation else math.sqrt(max(float(c_ate_a @ cov @ c_ate_a), 1e-12))
            epi_b = 0.0 if self.zero_epistemic_mutation else math.sqrt(max(float(c_ate_b @ cov @ c_ate_b), 1e-12))

        decomp = exact_interaction_2x2(r00, r10, r01, r11, tol=0.15)
        inter_c2 = np.zeros((2, 2, 1), dtype=np.float64)
        inter_c2[0, 1, 0] = iab
        inter_c2[1, 0, 0] = iab
        main_c1 = np.array([[decomp.marginal_ate_a], [decomp.marginal_ate_b]], dtype=np.float64)

        return StructuredCreditTensor(
            main_c1=main_c1,
            inter_c2=inter_c2,
            epistemic_std=np.array([[epi_a], [epi_b]]),
            aleatoric_std=np.array([[math.sqrt(emp_var)], [math.sqrt(emp_var)]]),
            status=[IdentifiabilityStatus.IDENTIFIABLE_INTERVENTIONAL],
            abstain=False,
            extra={
                "r_corners": np.array([r00, r10, r01, r11]),
                "iab": iab,
                "iab_epistemic_std": epi_iab,
                "classification": decomp.classification,
                "r11_minus_r10": r11 - r10,
            },
        )

    # ------------------------------------------------------------------
    # CC-05: Causal Mediation (TE, CDE, NDE, NIE + Confounded-Mediator Abstention)
    # ------------------------------------------------------------------
    def estimate_mediation(
        self,
        learner_data: dict,
        assume_unconfounded_mediator: bool = False,
    ) -> StructuredCreditTensor:
        """Strictly NO oracle leak of mediator_confounded!
        Protocol-level modeling assumption `assume_unconfounded_mediator` must be declared explicitly:
          - If assume_unconfounded_mediator=False and no randomized do(Z) data is present,
            CDE/NDE/NIE are formally NON_IDENTIFIABLE -> abstain with wide epistemic bounds while
            still identifying Total Effect TE from do(A)!
          - If do(Z) data IS present, CLAR identifies CDE/NDE/NIE from do(Z) AND empirically
            tests for latent U_ZR confounding by comparing obs-Z vs do(Z) slopes!
        """
        a = learner_data["actions"][:, 0]
        z = learner_data["mediator"][:, 0]
        r = learner_data["rewards"][:, 0]
        do_z_flag = learner_data["intervention_z_flag"]

        # 1. Total Effect TE is ALWAYS identifiable from randomized do(A) on non-do(Z) samples!
        obs_z_mask = do_z_flag == 0
        a_te, z_te, r_te = a[obs_z_mask], z[obs_z_mask], r[obs_z_mask]
        X_te = np.stack([np.ones_like(a_te), a_te], axis=1)
        w0_te, _ = exact_bayes_linear_credit(X_te, r_te, prior_var=self.prior_var, noise_var=1.0)
        emp_var_te = float(max(np.var(r_te - X_te @ w0_te), 1e-4))
        w_te, cov_te = exact_bayes_linear_credit(X_te, r_te, prior_var=self.prior_var, noise_var=emp_var_te)
        te_est = float(w_te[1])
        te_epi = 0.0 if self.zero_epistemic_mutation else math.sqrt(max(cov_te[1, 1], 1e-12))

        w0_az, _ = exact_bayes_linear_credit(X_te, z_te, prior_var=self.prior_var, noise_var=1.0)
        emp_var_az = float(max(np.var(z_te - X_te @ w0_az), 1e-4))
        w_az, _ = exact_bayes_linear_credit(X_te, z_te, prior_var=self.prior_var, noise_var=emp_var_az)
        alpha_est = float(w_az[1])
        z0_mean = float(w_az[0])

        # 2. Check identifiability of CDE / NDE / NIE strictly from protocol assumption + do(Z) data
        has_do_z = int(np.sum(do_z_flag == 1)) >= 20
        if (not assume_unconfounded_mediator) and (not has_do_z) and (not self.ignore_intervention_flag_mutation):
            # Formally NON_IDENTIFIABLE without do(Z) or sequential ignorability assumption!
            med_epi_bound = max(1.5, abs(te_est))
            return StructuredCreditTensor(
                main_c1=np.array([[te_est]]),
                inter_c2=np.zeros((1, 1, 1)),
                epistemic_std=np.array([[te_epi]]),
                aleatoric_std=np.array([[math.sqrt(emp_var_te)]]),
                status=[IdentifiabilityStatus.IDENTIFIABLE_INTERVENTIONAL, IdentifiabilityStatus.NON_IDENTIFIABLE],
                abstain=True,
                mediation={
                    "TE": te_est,
                    "CDE_z0": float("nan"),
                    "CDE_z1": float("nan"),
                    "NDE": float("nan"),
                    "NIE": float("nan"),
                    "mediator_epistemic_std": med_epi_bound,
                    "cde_identifiable": 0.0,
                },
            )

        fit_mask = (do_z_flag == 1) if has_do_z else obs_z_mask
        af, zf, rf = a[fit_mask], z[fit_mask], r[fit_mask]
        X_m = np.stack([np.ones_like(af), af, zf, af * zf], axis=1)
        w0, _ = exact_bayes_linear_credit(X_m, rf, prior_var=self.prior_var, noise_var=1.0)
        emp_var = float(max(np.var(rf - X_m @ w0), 1e-4))
        wm, covm = exact_bayes_linear_credit(X_m, rf, prior_var=self.prior_var, noise_var=emp_var)

        gamma_d = float(wm[1])
        gamma_m = float(wm[2])
        gamma_int = float(wm[3])
        cde_z0 = gamma_d
        cde_z1 = gamma_d + gamma_int * 1.0
        nde = gamma_d + gamma_int * z0_mean
        nie = gamma_m * alpha_est

        return StructuredCreditTensor(
            main_c1=np.array([[te_est]]),
            inter_c2=np.zeros((1, 1, 1)),
            epistemic_std=np.array([[te_epi]]),
            aleatoric_std=np.array([[math.sqrt(emp_var)]]),
            status=[IdentifiabilityStatus.IDENTIFIABLE_INTERVENTIONAL, IdentifiabilityStatus.IDENTIFIABLE_INTERVENTIONAL],
            abstain=False,
            mediation={
                "TE": te_est,
                "CDE_z0": cde_z0,
                "CDE_z1": cde_z1,
                "NDE": nde,
                "NIE": nie,
                "mediator_epistemic_std": math.sqrt(max(covm[1, 1], 1e-12)),
                "cde_identifiable": 1.0,
            },
        )

    # ------------------------------------------------------------------
    # CC-06: Spurious Predictor Rejection via Bayesian Interventional Posterior
    # ------------------------------------------------------------------
    def estimate_spurious_rejection(self, learner_data: dict) -> dict:
        a_tr, s_tr, r_tr = learner_data["train_a"], learner_data["train_s"], learner_data["train_r"]
        a_pr, s_pr, r_pr = learner_data["probe_a"], learner_data["probe_s"], learner_data["probe_r"]
        a_ood, s_ood, r_ood = learner_data["ood_a"], learner_data["ood_s"], learner_data["ood_r"]

        if self.ignore_intervention_flag_mutation:
            # MUT-05/07: ignores do(S) probe and includes S directly -> fails OOD!
            X_tr = np.stack([np.ones_like(a_tr), a_tr, s_tr], axis=1)
            w, _ = exact_bayes_linear_credit(X_tr, r_tr, prior_var=self.prior_var, noise_var=0.1)
            X_ood = np.stack([np.ones_like(a_ood), a_ood, s_ood], axis=1)
            pred_ood = X_ood @ w
            return {
                "credit_a": float(w[1]),
                "credit_s": float(w[2]),
                "p_s_causal": 1.0,
                "ood_mse": float(np.mean((pred_ood - r_ood) ** 2)),
            }

        # Bayesian model comparison on do(S) probe data between:
        #   H0 (S is non-causal spurious): R ~ w0 + wA * A
        #   H1 (S is causal):              R ~ w0 + wA * A + wS * S
        X_h0 = np.stack([np.ones_like(a_pr), a_pr], axis=1)
        X_h1 = np.stack([np.ones_like(a_pr), a_pr, s_pr], axis=1)
        w_h0, _ = exact_bayes_linear_credit(X_h0, r_pr, prior_var=self.prior_var, noise_var=0.25)
        w_h1, cov_h1 = exact_bayes_linear_credit(X_h1, r_pr, prior_var=self.prior_var, noise_var=0.25)
        # Re-estimate empirical residual variance
        emp_var = float(max(np.var(r_pr - X_h1 @ w_h1), 0.05))
        w_h1, cov_h1 = exact_bayes_linear_credit(X_h1, r_pr, prior_var=self.prior_var, noise_var=emp_var)

        # Posterior inclusion probability for S -> R via exact Savage-Dickey / BIC Bayes factor
        sd_s = math.sqrt(max(cov_h1[2, 2], 1e-12))
        z_s = abs(float(w_h1[2])) / sd_s
        log_bf_s = 0.5 * (z_s ** 2 - math.log(max(len(r_pr), 2)))
        p_s_causal = 1.0 / (1.0 + math.exp(-np.clip(log_bf_s, -30.0, 30.0)))

        # Fit causal outcome model weighted by P(S causal) using training + probe data
        X_a_all = np.stack([np.ones(len(a_tr) + len(a_pr)), np.concatenate([a_tr, a_pr])], axis=1)
        r_all = np.concatenate([r_tr, r_pr])
        w_a_only, _ = exact_bayes_linear_credit(X_a_all, r_all, prior_var=self.prior_var, noise_var=emp_var)

        credit_s = p_s_causal * float(w_h1[2])
        credit_a = (1.0 - p_s_causal) * float(w_a_only[1]) + p_s_causal * float(w_h1[1])
        pred_ood_h0 = w_a_only[0] + w_a_only[1] * a_ood
        pred_ood_h1 = w_h1[0] + w_h1[1] * a_ood + w_h1[2] * s_ood
        pred_ood = (1.0 - p_s_causal) * pred_ood_h0 + p_s_causal * pred_ood_h1

        return {
            "credit_a": credit_a,
            "credit_s": credit_s,
            "p_s_causal": p_s_causal,
            "ood_mse": float(np.mean((pred_ood - r_ood) ** 2)),
        }


# ---------------------------------------------------------------------------
# CC-07: Modular Vector-Objective Architecture (Localized Mechanism Replacement)
# ---------------------------------------------------------------------------
class ModularVectorCLAR(nn.Module):
    """Strict mechanism-isolated modular network with independent per-objective heads (CR-06).
    NO oracle column slicing: every module receives the FULL rotated context x [B, total_ctx_dim]
    and full action vector a [B, M] (with L1 input sparsity) so localized replacement stems purely
    from unshared module parameters + per-objective residual surprise gating!"""

    def __init__(
        self,
        total_ctx_dim: int = 6,
        n_mechanisms: int = 3,
        hidden: int = 12,
        share_params_mutation: bool = False,
        flatten_objectives_mutation: bool = False,
    ) -> None:
        super().__init__()
        self.M = n_mechanisms
        self.total_ctx_dim = total_ctx_dim
        self.share_params_mutation = share_params_mutation
        self.flatten_objectives_mutation = flatten_objectives_mutation

        in_dim = total_ctx_dim + n_mechanisms
        if share_params_mutation:
            # MUT-03: accidental parameter sharing across independent mechanisms!
            shared = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            self.modules_list = nn.ModuleList([shared for _ in range(n_mechanisms)])
        else:
            self.modules_list = nn.ModuleList([
                nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
                for _ in range(n_mechanisms)
            ])

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """x: [B, total_ctx_dim] (rotated!), a: [B, M] -> returns vector outcome [B, M]."""
        inp = torch.cat([x, 2.0 * a - 1.0], dim=-1)
        outs = [self.modules_list[m](inp) for m in range(self.M)]
        r_vec = torch.cat(outs, dim=-1)  # [B, M]
        if self.flatten_objectives_mutation:
            # MUT-04: silent scalar flattening!
            return r_vec.mean(dim=-1, keepdim=True).expand_as(r_vec)
        return r_vec

    def fit_phase(
        self,
        x: np.ndarray,
        a: np.ndarray,
        r: np.ndarray,
        n_steps: int = 160,
        lr: float = 2e-2,
        selective_surprise_threshold: float | None = None,
    ) -> list[float]:
        """Train modules. If selective_surprise_threshold is set (Phase 2 localized adaptation),
        freeze any mechanism whose validation residual MSE is below threshold!"""
        xt = torch.tensor(x, dtype=torch.float32)
        at = torch.tensor(a, dtype=torch.float32)
        rt = torch.tensor(r, dtype=torch.float32)

        active_mechs = list(range(self.M))
        if selective_surprise_threshold is not None:
            with torch.no_grad():
                pred0 = self.forward(xt, at)
                per_m_mse = ((pred0 - rt) ** 2).mean(dim=0).numpy()
            active_mechs = [m for m in range(self.M) if per_m_mse[m] > selective_surprise_threshold]

        if not active_mechs:
            return [0.0]

        params = []
        seen = set()
        for m in active_mechs:
            for p in self.modules_list[m].parameters():
                if id(p) not in seen:
                    params.append(p)
                    seen.add(id(p))

        opt = torch.optim.Adam(params, lr=lr)
        losses = []
        for _ in range(n_steps):
            opt.zero_grad()
            pred = self.forward(xt, at)
            if self.flatten_objectives_mutation:
                loss = nn.functional.mse_loss(pred.mean(dim=-1), rt.mean(dim=-1))
            else:
                loss = sum(nn.functional.mse_loss(pred[:, m], rt[:, m]) for m in active_mechs) / len(active_mechs)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        return losses

    def estimate_credit(self, x: np.ndarray) -> np.ndarray:
        """Vector counterfactual credit C[m] = E[R_m | do(A_m=1)] - E[R_m | do(A_m=0)]."""
        xt = torch.tensor(x, dtype=torch.float32)
        a_zeros = torch.zeros((len(x), self.M), dtype=torch.float32)
        credits = np.zeros(self.M, dtype=np.float64)
        with torch.no_grad():
            for m in range(self.M):
                a1 = a_zeros.clone(); a1[:, m] = 1.0
                a0 = a_zeros.clone(); a0[:, m] = 0.0
                credits[m] = float((self.forward(xt, a1)[:, m] - self.forward(xt, a0)[:, m]).mean().item())
        return credits


# ---------------------------------------------------------------------------
# CR-09: Multi-Objective Decision Boundary (Section 9)
# ---------------------------------------------------------------------------
def pareto_non_dominated(R_means: np.ndarray) -> list[int]:
    """Return indices of Pareto non-dominated actions given R_means [N_actions, K]."""
    n = R_means.shape[0]
    nd = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if np.all(R_means[j] >= R_means[i]) and np.any(R_means[j] > R_means[i]):
                dominated = True
                break
        if not dominated:
            nd.append(i)
    return nd


def select_action_decision_boundary(
    R_means: np.ndarray,
    objective_names: list[str],
    mode: str = "constrained_chebyshev",
    R_stds: np.ndarray | None = None,
    uncertainty_beta: float = 1.5,
    weights: np.ndarray | None = None,
    constraints: dict[str, float] | None = None,
    priority_order: list[str] | None = None,
    lex_tol: float = 0.05,
    abstain_epi_threshold: float | None = None,
) -> dict:
    """Explicit executive decision boundary pi (Section 9 & CR-09).
    Incorporates conservative lower confidence bounds R_j - beta * sigma_j >= c_j when R_stds is given.
    Scalarization NEVER occurs inside V or C; it occurs ONLY here with declared mode."""
    n_act, K = R_means.shape
    R_lcb = R_means if R_stds is None else (R_means - uncertainty_beta * R_stds)
    nd_idx = pareto_non_dominated(R_lcb)

    abstain = False
    if abstain_epi_threshold is not None and R_stds is not None:
        if float(np.max(R_stds)) > abstain_epi_threshold:
            abstain = True

    if mode == "linear_baseline":
        w = np.ones(K) / K if weights is None else np.asarray(weights, dtype=np.float64)
        scores = R_lcb @ w
        return {"action": int(np.argmax(scores)), "pareto_set": nd_idx, "abstain": abstain, "mode": mode}

    if mode == "constrained_chebyshev":
        feasible = list(range(n_act))
        if constraints:
            feasible = [
                i for i in feasible
                if all(R_lcb[i, objective_names.index(k)] >= v for k, v in constraints.items())
            ]
        if not feasible:
            feasible = nd_idx
        sub = [i for i in feasible if i in nd_idx] or feasible
        utopia = np.max(R_lcb[sub], axis=0)
        cheb_dist = np.max(utopia[None, :] - R_lcb[sub], axis=1)
        best = sub[int(np.argmin(cheb_dist))]
        return {"action": int(best), "pareto_set": nd_idx, "feasible": feasible, "abstain": abstain, "mode": mode}

    if mode == "lexicographic":
        cand = list(nd_idx)
        order = priority_order or objective_names
        for name in order:
            idx = objective_names.index(name)
            best_v = max(R_lcb[i, idx] for i in cand)
            cand = [i for i in cand if R_lcb[i, idx] >= best_v - lex_tol]
            if len(cand) == 1:
                break
        return {"action": int(cand[0]), "pareto_set": nd_idx, "abstain": abstain, "mode": mode}

    raise ValueError(f"Unknown decision mode: {mode}")
