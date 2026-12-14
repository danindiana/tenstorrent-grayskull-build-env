"""CLAR-Causal Round 6 — Selective Silence & Gating Policies (`CLAR-R6-02`).

Implements all 11 Section-7 gating comparators:
  1. always_advise
  2. never_advise
  3. periodic
  4. failure_triggered
  5. repetition_triggered
  6. uncertainty_triggered
  7. handwritten_selective
  8. contextual_bandit (LinUCB / ridge bandit with abstention arm, zero C_meta)
  9. cate_gate (T-learner conditional treatment-effect estimator with separate benefit/harm models)
  10. clar_selective (conservative LCB harm-averse gate over vector advisory credit)
  11. oracle_gate (privileged diagnostic upper bound ONLY — strictly blocked in deployable mode!)

Uses ONLY observable features (zero future outcomes, zero hidden LLM logits, zero oracle labels).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


VALID_GATING_POLICIES: tuple[str, ...] = (
    "always_advise",
    "never_advise",
    "periodic",
    "failure_triggered",
    "repetition_triggered",
    "uncertainty_triggered",
    "handwritten_selective",
    "contextual_bandit",
    "cate_gate",
    "clar_selective",
    "oracle_gate",
)


@dataclass
class GateFeatures:
    """Strictly observable decision-point features (CR6-09, CR6-10, CR6-11)."""

    turn_failed: float            # 1.0 iff observable Turn-1 verifier failed
    repeat_count: float           # Observable repeated failure/tool count
    v_comm: float                 # Estimated communicative value of best candidate
    precondition_match: float     # Observable precondition overlap in [0, 1]
    semantic_sim: float           # Lexical/structural similarity in [0, 1]
    novelty: float                # 1 - redundancy in [0, 1]
    anchor_risk: float            # 1.0 if candidate contains bare answer-token risk
    stale_flag: float             # 1.0 if candidate violates version/mechanism validity
    epistemic_se: float           # Advisor epistemic uncertainty
    recipient_competence: float   # Prior observable pass rate for this recipient & cluster
    budget_ok: float              # 1.0 iff candidate token cost <= remaining budget
    prompt_code_cue: float        # Observable cue: executable expression vs binary token

    def as_vector(self) -> np.ndarray:
        return np.array(
            [
                1.0,
                self.turn_failed,
                min(1.0, self.repeat_count / 2.0),
                self.v_comm,
                self.precondition_match,
                self.semantic_sim,
                self.novelty,
                self.anchor_risk,
                self.stale_flag,
                self.epistemic_se,
                self.recipient_competence,
                self.budget_ok,
                self.prompt_code_cue,
            ],
            dtype=np.float64,
        )


@dataclass
class GateDecision:
    deliver: bool
    policy_name: str
    propensity: float
    expected_benefit: float
    expected_harm: float
    lcb_utility: float
    reason: str


@dataclass
class AdvisoryPolicyParams:
    """Separable, transplantable communication policy psi_advice."""

    harm_penalty: float = 2.0
    lcb_z: float = 1.0
    min_precond_match: float = 0.22
    min_v_comm: float = 0.14
    max_epistemic_se: float = 0.55
    max_competence_for_pretask: float = 0.78
    token_cost_weight: float = 0.0005
    preferred_format: str = "minimal_procedure"
    budget_tokens: int = 64
    exploration_eps: float = 0.0  # Safe sandbox exploration only when explicitly enabled
    version: str = "clar-r6-comm-policy-v1"


class SelectiveCommunicationGate:
    """Implements all 11 gating policies with conservative benefit/harm estimation."""

    def __init__(
        self,
        *,
        policy_name: str = "clar_selective",
        params: AdvisoryPolicyParams | None = None,
        allow_oracle_upper_bound: bool = False,
        allow_abstention: bool = True,
        seed: int = 42,
    ) -> None:
        if policy_name not in VALID_GATING_POLICIES:
            raise ValueError(f"Unknown gating policy {policy_name!r}")
        if policy_name == "oracle_gate" and not allow_oracle_upper_bound:
            raise PermissionError(
                "oracle_gate is a privileged diagnostic upper bound and cannot be used as a deployable policy!"
            )
        self.policy_name = policy_name
        self.params = params if params is not None else AdvisoryPolicyParams()
        self.allow_oracle_upper_bound = allow_oracle_upper_bound
        self.allow_abstention = allow_abstention  # Tested by MUT-R6-05 when forced False
        self._rng = np.random.default_rng(seed)
        self._step = 0

        # Online LinUCB contextual bandit (2 arms: 0=abstain, 1=advise) — zero C_meta!
        d = 13
        self.bandit_A = [np.eye(d, dtype=np.float64) * 2.0 for _ in range(2)]
        self.bandit_b = [np.zeros(d, dtype=np.float64) for _ in range(2)]

        # CATE T-learner: separate ridge models for E[Y|g=1, x] and E[Y|g=0, x]
        self.cate_A = [np.eye(d, dtype=np.float64) * 3.0 for _ in range(2)]
        self.cate_b = [np.zeros(d, dtype=np.float64) for _ in range(2)]
        self.cate_n = [0, 0]

        # Separate benefit & harm Beta-prior trackers for CLAR conservative LCB gate
        self.recent_advised_outcomes: list[float] = []
        self.recent_silent_outcomes: list[float] = []
        self.recipient_pass_counts: dict[str, list[float]] = {}

    def estimate_recipient_competence(self, recipient_id: str) -> float:
        hist = self.recipient_pass_counts.get(recipient_id, [])
        # Beta(2, 2) prior centered at 0.50
        return float((sum(hist) + 2.0) / (len(hist) + 4.0))

    def record_recipient_outcome(self, recipient_id: str, passed: bool) -> None:
        self.recipient_pass_counts.setdefault(recipient_id, []).append(1.0 if passed else 0.0)

    def decide(
        self,
        feats: GateFeatures,
        *,
        candidate_tokens: int = 32,
        oracle_would_help: bool | None = None,
    ) -> GateDecision:
        self._step += 1
        x = feats.as_vector()
        p = self.params

        # MUT-R6-05 check: if abstention is illegally disabled in CLAR, flag behavior explicitly
        if not self.allow_abstention:
            return GateDecision(True, self.policy_name, 1.0, 0.0, 0.0, 0.0, "abstention_disabled")

        if feats.budget_ok < 0.5:
            return GateDecision(False, self.policy_name, 1.0, 0.0, 0.0, -1.0, "over_token_budget")

        if self.policy_name == "never_advise":
            return GateDecision(False, self.policy_name, 1.0, 0.0, 0.0, 0.0, "never_advise_baseline")

        if self.policy_name == "always_advise":
            return GateDecision(True, self.policy_name, 1.0, max(0.0, feats.v_comm), 0.10, 0.0, "always_advise")

        if self.policy_name == "periodic":
            deliver = (self._step % 2 == 1)
            return GateDecision(deliver, self.policy_name, 0.5, max(0.0, feats.v_comm), 0.08, 0.0, "periodic_every_2")

        if self.policy_name == "failure_triggered":
            deliver = (feats.turn_failed >= 0.5) and (feats.stale_flag < 0.5)
            return GateDecision(
                deliver,
                self.policy_name,
                1.0,
                0.30 if deliver else 0.0,
                0.0,  # Zero harm on Turn-1 passes because it never intervenes on Turn-1 passes!
                0.25 if deliver else 0.0,
                "failure_triggered_post_fail" if deliver else "silent_until_failure",
            )

        if self.policy_name == "repetition_triggered":
            deliver = (feats.repeat_count >= 1.0) and (feats.stale_flag < 0.5)
            return GateDecision(
                deliver,
                self.policy_name,
                1.0,
                0.30 if deliver else 0.0,
                0.0,
                0.25 if deliver else 0.0,
                "repetition_triggered" if deliver else "silent_no_repeat",
            )

        if self.policy_name == "uncertainty_triggered":
            # Advise when recipient competence is low OR turn failed, AND advisor isn't completely uncertain
            deliver = (
                (feats.turn_failed >= 0.5 or feats.recipient_competence < 0.60)
                and feats.epistemic_se <= p.max_epistemic_se
                and feats.stale_flag < 0.5
            )
            return GateDecision(
                deliver,
                self.policy_name,
                1.0,
                max(0.0, feats.v_comm),
                0.05 if feats.turn_failed < 0.5 else 0.0,
                feats.v_comm - 0.1,
                "uncertainty_triggered" if deliver else "silent_confident",
            )

        if self.policy_name == "handwritten_selective":
            deliver = (
                feats.stale_flag < 0.5
                and feats.anchor_risk < 0.5
                and (feats.turn_failed >= 0.5 or (feats.precondition_match >= 0.25 and feats.novelty >= 0.30))
            )
            return GateDecision(
                deliver,
                self.policy_name,
                1.0,
                0.15 if deliver else 0.0,
                0.03 if (deliver and feats.turn_failed < 0.5) else 0.0,
                0.08 if deliver else 0.0,
                "handwritten_precond_guard" if deliver else "handwritten_abstain",
            )

        if self.policy_name == "contextual_bandit":
            scores = []
            for arm in (0, 1):
                A_inv = np.linalg.inv(self.bandit_A[arm])
                theta = A_inv @ self.bandit_b[arm]
                ucb = float(theta @ x + 0.35 * math.sqrt(max(1e-8, float(x @ A_inv @ x))))
                scores.append(ucb)
            # Token cost adjustment on arm 1
            scores[1] -= p.token_cost_weight * candidate_tokens
            if feats.stale_flag >= 0.5 or feats.anchor_risk >= 0.5:
                scores[1] -= 0.50
            deliver = scores[1] > scores[0]
            return GateDecision(
                deliver,
                self.policy_name,
                0.85 if p.exploration_eps == 0.0 else (1.0 - p.exploration_eps),
                max(0.0, scores[1] - scores[0]),
                max(0.0, scores[0] - scores[1]),
                scores[1] - scores[0],
                f"linucb_arm1={scores[1]:.3f}_vs_arm0={scores[0]:.3f}",
            )

        if self.policy_name == "cate_gate":
            # Separate T-learner estimates for E[Y|g=1, x] and E[Y|g=0, x]
            preds = []
            ses = []
            for arm in (0, 1):
                A_inv = np.linalg.inv(self.cate_A[arm])
                theta = A_inv @ self.cate_b[arm]
                preds.append(float(np.clip(theta @ x, 0.0, 1.0)))
                ses.append(float(math.sqrt(max(1e-6, float(x @ A_inv @ x)))))
            if min(self.cate_n) < 3:
                # Cold-start prior using observable precondition match & non-staleness
                tau_hat = feats.v_comm - 0.15 * feats.anchor_risk - 0.5 * feats.stale_flag
                tau_se = feats.epistemic_se
            else:
                tau_hat = preds[1] - preds[0]
                tau_se = math.sqrt(ses[0] ** 2 + ses[1] ** 2) * 0.25
            lcb = tau_hat - 0.5 * tau_se - p.token_cost_weight * candidate_tokens
            deliver = (lcb > 0.0) and (feats.stale_flag < 0.5) and (feats.anchor_risk < 0.5)
            return GateDecision(
                deliver,
                self.policy_name,
                0.90,
                max(0.0, tau_hat),
                max(0.0, -tau_hat),
                lcb,
                f"cate_tau={tau_hat:.3f}_lcb={lcb:.3f}",
            )

        if self.policy_name == "oracle_gate":
            if oracle_would_help is None:
                raise ValueError("oracle_gate requires privileged oracle_would_help flag from evaluator.")
            return GateDecision(
                bool(oracle_would_help),
                "oracle_gate",
                1.0,
                1.0 if oracle_would_help else 0.0,
                0.0,
                1.0 if oracle_would_help else -1.0,
                "privileged_oracle_upper_bound",
            )

        # Default: clar_selective — conservative harm-averse LCB over separate benefit & harm estimates!
        # 1. Hard safety/validity guards (never deliver stale v1 rules or bare answer-token anchors)
        if feats.stale_flag >= 0.5:
            return GateDecision(False, self.policy_name, 1.0, 0.0, 0.40, -0.80, "blocked_stale_mechanism")
        if feats.anchor_risk >= 0.5:
            return GateDecision(False, self.policy_name, 1.0, 0.0, 0.35, -0.70, "blocked_answer_token_anchor_risk")

        # 2. Separate benefit & harm estimation:
        #    - Benefit scales with (1 - recipient_competence) * precondition_match * novelty * v_comm
        #    - Harm scales with recipient_competence * (1 - precondition_match) when advising PRE_TASK;
        #      harm is 0 when Turn-1 has ALREADY observably failed (POST_FIRST_FAIL)!
        fail_prob = 1.0 if feats.turn_failed >= 0.5 else max(0.05, 1.0 - feats.recipient_competence)
        pass_prob = 0.0 if feats.turn_failed >= 0.5 else feats.recipient_competence

        # Incorporate online realized advisory precision if available
        if len(self.recent_advised_outcomes) >= 3:
            adv_emp = sum(self.recent_advised_outcomes[-10:]) / len(self.recent_advised_outcomes[-10:])
            sil_emp = (
                sum(self.recent_silent_outcomes[-10:]) / len(self.recent_silent_outcomes[-10:])
                if self.recent_silent_outcomes
                else 0.55
            )
            emp_adj = 0.20 * (adv_emp - sil_emp)
        else:
            emp_adj = 0.0

        est_help = float(
            np.clip(
                fail_prob * max(0.0, feats.v_comm) * (0.4 + 0.6 * feats.precondition_match) * (0.4 + 0.6 * feats.novelty)
                + max(0.0, emp_adj),
                0.0,
                1.0,
            )
        )
        est_harm = float(
            np.clip(
                pass_prob * (0.28 * (1.0 - feats.precondition_match) + 0.12 * (1.0 - feats.novelty))
                + max(0.0, -emp_adj),
                0.0,
                1.0,
            )
        )
        tok_pen = p.token_cost_weight * float(candidate_tokens)
        expected_u = est_help - p.harm_penalty * est_harm - tok_pen
        lcb_u = expected_u - p.lcb_z * 0.12 * feats.epistemic_se

        precond_ok = (feats.precondition_match >= p.min_precond_match) or (feats.turn_failed >= 0.5)
        support_ok = (feats.v_comm >= p.min_v_comm) or (feats.turn_failed >= 0.5 and feats.v_comm > 0.0)
        comp_ok = (feats.turn_failed >= 0.5) or (feats.recipient_competence <= p.max_competence_for_pretask)

        deliver = bool(precond_ok and support_ok and comp_ok and (lcb_u > 0.0))

        # Optional safe sandbox exploration with logged propensity
        propensity = 1.0
        if p.exploration_eps > 0.0 and precond_ok:
            propensity = 1.0 - p.exploration_eps if deliver else p.exploration_eps
            if float(self._rng.uniform()) < p.exploration_eps:
                deliver = not deliver
                propensity = p.exploration_eps

        reason = (
            f"clar_deliver(help={est_help:.3f},harm={est_harm:.3f},lcb={lcb_u:.3f})"
            if deliver
            else f"clar_abstain(help={est_help:.3f},harm={est_harm:.3f},lcb={lcb_u:.3f})"
        )
        return GateDecision(deliver, self.policy_name, propensity, est_help, est_harm, lcb_u, reason)

    def update_online(
        self,
        feats: GateFeatures,
        *,
        delivered: bool,
        passed: bool,
        candidate_tokens: int,
        recipient_id: str = "default",
    ) -> None:
        """Online update from REALIZED outcome ONLY (never counterfactual Y_0)."""
        x = feats.as_vector()
        arm = 1 if delivered else 0
        reward = (1.0 if passed else 0.0) - (self.params.token_cost_weight * candidate_tokens if delivered else 0.0)

        self.bandit_A[arm] += np.outer(x, x)
        self.bandit_b[arm] += reward * x

        self.cate_A[arm] += np.outer(x, x)
        self.cate_b[arm] += (1.0 if passed else 0.0) * x
        self.cate_n[arm] += 1

        if delivered:
            self.recent_advised_outcomes.append(1.0 if passed else 0.0)
        else:
            self.recent_silent_outcomes.append(1.0 if passed else 0.0)
            # Only record baseline competence on unadvised tasks so advice doesn't confound competence!
            self.record_recipient_outcome(recipient_id, passed)

    def export_state(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "params": asdict(self.params),
            "bandit_A": [a.tolist() for a in self.bandit_A],
            "bandit_b": [b.tolist() for b in self.bandit_b],
            "cate_A": [a.tolist() for a in self.cate_A],
            "cate_b": [b.tolist() for b in self.cate_b],
            "cate_n": list(self.cate_n),
            "recent_advised_outcomes": list(self.recent_advised_outcomes),
            "recent_silent_outcomes": list(self.recent_silent_outcomes),
            "recipient_pass_counts": {k: list(v) for k, v in self.recipient_pass_counts.items()},
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.policy_name = str(state["policy_name"])
        self.params = AdvisoryPolicyParams(**state["params"])
        self.bandit_A = [np.array(a, dtype=np.float64) for a in state["bandit_A"]]
        self.bandit_b = [np.array(b, dtype=np.float64) for b in state["bandit_b"]]
        self.cate_A = [np.array(a, dtype=np.float64) for a in state["cate_A"]]
        self.cate_b = [np.array(b, dtype=np.float64) for b in state["cate_b"]]
        self.cate_n = list(state["cate_n"])
        self.recent_advised_outcomes = list(state["recent_advised_outcomes"])
        self.recent_silent_outcomes = list(state["recent_silent_outcomes"])
        self.recipient_pass_counts = {k: list(v) for k, v in state["recipient_pass_counts"].items()}
