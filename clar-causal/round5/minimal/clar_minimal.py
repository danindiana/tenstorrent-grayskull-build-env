"""CLAR-Causal Round 5 — CLAR-Minimal Reference Architecture & 10 State Operators.

Implements the strictly factored seven-component persistent state:
    S_t = (theta_t, psi_t, E_t, O_t, G_t, I_t*, B_t)
with bit-exact state-intervention operators:
    FREEZE_TASK_STATE, FREEZE_META_STATE, RESET_TASK_STATE, RESET_META_STATE,
    TRANSPLANT_META_STATE, TRANSPLANT_TASK_STATE, CLEAR_LEDGER, RESTORE_LEDGER,
    RESET_OPTIMIZER, TRANSPLANT_OPTIMIZER.

Operational default layers (empirically grounded in Rounds 1-4):
  Layer 0: Exact append-only event ledger E_t with native-byte accounting.
  Layer 1: Analytical operators (RLS with drift-triggered forgetting/reset P06,
           exact/lazy decay, uncertainty covariance).
  Layer 2: Lightweight learned residual head (triggered only when nonlinear residual
           exceeds analytical baseline).
  Layer 3: Adaptive computation (drift-triggered local vs global update, stationary
           solver selector S7 default).
  Layer 4: Separable meta-learning policy psi_t with typed MetaPolicyContract.
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from reference.metrics_r5 import complete_resource_bytes, stable_digest


class ContractCompatibilityError(TypeError):
    """Raised when a meta-policy or task-state transplant violates its typed contract."""


class StateIsolationError(RuntimeError):
    """Raised when a forbidden cross-component state mutation is detected."""


class PrivilegeLeakageError(ValueError):
    """Raised when evaluator-only ground truth is passed into learner boundaries."""


FORBIDDEN_LEARNER_KEYS: frozenset[str] = frozenset(
    {
        "task_family_id",
        "true_family",
        "ground_truth_solver",
        "oracle_solver",
        "t_a_gt",
        "true_consequential_idx",
        "true_weights",
        "shift_step_gt",
        "future_outcomes",
        "hidden_graph",
    }
)


def assert_no_privileged_keys(payload: dict[str, Any], boundary_name: str) -> None:
    """Reject any evaluator-only ground-truth key at a production learner boundary."""
    leaked = sorted(set(payload.keys()).intersection(FORBIDDEN_LEARNER_KEYS))
    if leaked:
        raise PrivilegeLeakageError(
            f"Privileged evaluator keys {leaked} rejected at boundary '{boundary_name}'"
        )


@dataclass(frozen=True)
class MetaPolicyContract:
    """Typed compatibility contract governing meta-policy transplantation (CR5-09)."""

    schema_version: str = "clar-r5-meta-v1"
    operator_space: tuple[str, ...] = ("rls_linear", "poly_resid", "drift_reset")
    dimension_invariant: bool = True
    expected_dim: int | None = None
    learning_level: int = 3


def validate_meta_contract(dst: MetaPolicyContract, src: MetaPolicyContract) -> None:
    """Enforce strict typed compatibility before any meta-policy transplant."""
    if src.schema_version != dst.schema_version:
        raise ContractCompatibilityError(
            f"Meta-policy schema mismatch: src={src.schema_version} vs dst={dst.schema_version}"
        )
    if not set(src.operator_space).issubset(set(dst.operator_space)):
        missing = sorted(set(src.operator_space) - set(dst.operator_space))
        raise ContractCompatibilityError(
            f"Destination lacks required operators for src meta-policy: {missing}"
        )
    if (not src.dimension_invariant) and (src.expected_dim != dst.expected_dim):
        raise ContractCompatibilityError(
            f"Dimension-bound meta-policy mismatch: src={src.expected_dim} vs dst={dst.expected_dim}"
        )


@dataclass
class TaskKnowledgeState:
    """CR5-01: Task-specific learned weights and cached task representations (theta_t)."""

    dim: int
    weights: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float64))
    bias: float = 0.0
    resid_w1: np.ndarray = field(default_factory=lambda: np.zeros((1, 1), dtype=np.float64))
    resid_w2: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float64))
    cached_feature_mean: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float64))
    task_steps: int = 0

    @classmethod
    def fresh(cls, dim: int, hidden: int = 8, seed: int = 0) -> "TaskKnowledgeState":
        rng = np.random.default_rng(seed)
        return cls(
            dim=dim,
            weights=np.zeros(dim, dtype=np.float64),
            bias=0.0,
            resid_w1=rng.normal(0.0, 0.05 / np.sqrt(max(1, dim)), size=(dim, hidden)).astype(np.float64),
            resid_w2=np.zeros(hidden, dtype=np.float64),
            cached_feature_mean=np.zeros(dim, dtype=np.float64),
            task_steps=0,
        )


@dataclass
class MetaLearningPolicy:
    """CR5-02: Dimension-invariant learning policy parameters (psi_t).

    Strictly prohibits storing task-specific weight vectors or observation caches.
    """

    forgetting_gamma: float = 0.995          # Standard conservative RLS forgetting in [0.70, 0.999]
    ridge_lambda: float = 5e-2               # Initial covariance regularization
    drift_z_threshold: float = 4.2           # Conservative drift threshold (unadapted default)
    drift_reset_scale: float = 0.15          # Mild covariance inflation on drift
    resid_lr: float = 0.006                  # Conservative nonlinear residual lr
    resid_activation_ratio: float = 0.45     # Residual trigger threshold
    replay_window: int = 4                   # Minimal default replay window
    comm_confidence_thresh: float = 0.60     # Communication gate threshold
    contract: MetaPolicyContract = field(default_factory=MetaPolicyContract)

    @classmethod
    def default(cls, contract: MetaPolicyContract | None = None) -> "MetaLearningPolicy":
        return cls(contract=contract or MetaPolicyContract())

    def as_vector(self) -> np.ndarray:
        return np.array(
            [
                self.forgetting_gamma,
                np.log10(max(self.ridge_lambda, 1e-8)),
                self.drift_z_threshold,
                self.drift_reset_scale,
                np.log10(max(self.resid_lr, 1e-6)),
                self.resid_activation_ratio,
                float(self.replay_window),
                self.comm_confidence_thresh,
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(
        cls, vec: np.ndarray, contract: MetaPolicyContract | None = None
    ) -> "MetaLearningPolicy":
        v = np.asarray(vec, dtype=np.float64)
        return cls(
            forgetting_gamma=float(np.clip(v[0], 0.72, 0.999)),
            ridge_lambda=float(10.0 ** np.clip(v[1], -5.0, 1.0)),
            drift_z_threshold=float(np.clip(v[2], 1.2, 6.0)),
            drift_reset_scale=float(np.clip(v[3], 0.05, 1.0)),
            resid_lr=float(10.0 ** np.clip(v[4], -4.5, -0.7)),
            resid_activation_ratio=float(np.clip(v[5], 0.05, 1.5)),
            replay_window=int(np.clip(round(float(v[6])), 0, 48)),
            comm_confidence_thresh=float(np.clip(v[7], 0.1, 0.95)),
            contract=contract or MetaPolicyContract(),
        )


@dataclass
class OptimizerState:
    """CR5-04: Explicit optimizer & drift-detector statistics (O_t)."""

    cov_inv: np.ndarray = field(default_factory=lambda: np.eye(1, dtype=np.float64))
    err_ema: float = 0.25
    err_var_ema: float = 0.25
    step_count: int = 0
    drift_events: int = 0

    @classmethod
    def fresh(cls, dim: int, ridge_lambda: float = 1e-2) -> "OptimizerState":
        return cls(
            cov_inv=(np.eye(dim, dtype=np.float64) / max(ridge_lambda, 1e-6)),
            err_ema=0.25,
            err_var_ema=0.25,
            step_count=0,
            drift_events=0,
        )


@dataclass
class LedgerEvent:
    """CR5-03: Immutable exact provenance record in append-only ledger E_t."""

    event_id: int
    timestamp: float
    x: np.ndarray
    action: int
    outcome: float
    prediction: float
    drift_flag: bool
    provenance: str


@dataclass
class ResourceBudgetLedger:
    """CR5-08: Complete cumulative expenditure accounting (B_t)."""

    task_flops: float = 0.0
    meta_flops: float = 0.0
    failed_attempt_flops: float = 0.0
    replay_flops: float = 0.0
    verifier_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_flops(self) -> float:
        return (
            self.task_flops
            + self.meta_flops
            + self.failed_attempt_flops
            + self.replay_flops
        )


@dataclass
class CLARMinimalState:
    """Complete 7-component separable persistent state S_t."""

    theta: TaskKnowledgeState
    psi: MetaLearningPolicy
    ledger: list[LedgerEvent] = field(default_factory=list)
    optimizer: OptimizerState = field(default_factory=lambda: OptimizerState.fresh(1))
    hypotheses: dict[str, Any] = field(default_factory=dict)
    proc_lib: dict[str, Any] = field(default_factory=dict)
    budget: ResourceBudgetLedger = field(default_factory=ResourceBudgetLedger)
    task_frozen: bool = False
    meta_frozen: bool = False
    init_seed: int = 0

    @classmethod
    def create(
        cls,
        dim: int,
        *,
        hidden: int = 8,
        seed: int = 0,
        psi: MetaLearningPolicy | None = None,
    ) -> "CLARMinimalState":
        policy = copy.deepcopy(psi) if psi is not None else MetaLearningPolicy.default()
        return cls(
            theta=TaskKnowledgeState.fresh(dim=dim, hidden=hidden, seed=seed),
            psi=policy,
            ledger=[],
            optimizer=OptimizerState.fresh(dim=dim, ridge_lambda=policy.ridge_lambda),
            hypotheses={"active_regime": "stationary", "confidence": 1.0},
            proc_lib={},
            budget=ResourceBudgetLedger(),
            task_frozen=False,
            meta_frozen=False,
            init_seed=seed,
        )

    def component_digests(self) -> dict[str, str]:
        """Exact SHA-256 digest of each independent state component."""
        return {
            "theta": stable_digest(self.theta),
            "psi": stable_digest(self.psi),
            "ledger": stable_digest(self.ledger),
            "optimizer": stable_digest(self.optimizer),
            "hypotheses": stable_digest(self.hypotheses),
            "proc_lib": stable_digest(self.proc_lib),
            "budget": stable_digest(self.budget),
        }

    def memory_breakdown(self) -> dict[str, int]:
        """Exact native-.nbytes resource accounting separating persistent vs external ledger."""
        return complete_resource_bytes(
            task_params=self.theta,
            meta_params=self.psi,
            optimizer_state=self.optimizer,
            external_ledger=self.ledger,
            hypotheses_and_procs={"hypotheses": self.hypotheses, "proc_lib": self.proc_lib},
        )


# =============================================================================
# 10 MANDATORY EXPLICIT STATE-INTERVENTION OPERATORS
# =============================================================================


def FREEZE_TASK_STATE(state: CLARMinimalState) -> CLARMinimalState:
    out = copy.deepcopy(state)
    out.task_frozen = True
    return out


def FREEZE_META_STATE(state: CLARMinimalState) -> CLARMinimalState:
    out = copy.deepcopy(state)
    out.meta_frozen = True
    return out


def RESET_TASK_STATE(
    state: CLARMinimalState, *, seed: int | None = None
) -> CLARMinimalState:
    out = copy.deepcopy(state)
    hidden = out.theta.resid_w1.shape[1]
    use_seed = state.init_seed if seed is None else int(seed)
    out.theta = TaskKnowledgeState.fresh(dim=out.theta.dim, hidden=hidden, seed=use_seed)
    out.hypotheses = {"active_regime": "stationary", "confidence": 1.0}
    out.task_frozen = False
    return out


def verify_state_isolation(
    dst_before: CLARMinimalState,
    dst_after: CLARMinimalState,
    src: CLARMinimalState,
    *,
    expect_meta_transplanted: bool = True,
) -> None:
    """Production state-isolation validator (CR5-01..04 / MUT-R5-01, 02)."""
    db = dst_before.component_digests()
    da = dst_after.component_digests()
    ds = src.component_digests()
    if da["theta"] != db["theta"]:
        raise StateIsolationError("Task knowledge theta_t leaked during isolated meta transplant")
    if len(dst_after.ledger) != 0:
        raise StateIsolationError("External ledger E_t not cleared during isolated meta transplant")
    if dst_after.optimizer.step_count != 0 or da["optimizer"] == ds["optimizer"]:
        if src.optimizer.step_count > 0:
            raise StateIsolationError("Source optimizer state O_t leaked during fresh transplant")
    if expect_meta_transplanted and da["psi"] != ds["psi"]:
        raise StateIsolationError("Meta-policy psi_t was not transplanted accurately")


def verify_lifecycle_budget_conservation(
    *,
    c_meta: float,
    c_adapt_list: list[float],
    reported_total: float,
    min_expected_meta: float = 0.0,
) -> None:
    """Production lifecycle FLOP conservation validator (CR5-08 / MUT-R5-06, 07, 08)."""
    expected = float(c_meta) + float(sum(c_adapt_list))
    if c_meta < min_expected_meta - 1e-6:
        raise ValueError(
            f"Meta-training expenditure underreported: c_meta={c_meta} < min_expected={min_expected_meta}"
        )
    if abs(float(reported_total) - expected) > max(1e-3, 1e-6 * expected):
        raise ValueError(
            f"Lifecycle FLOP conservation violated: reported={reported_total} != "
            f"c_meta({c_meta}) + sum(c_adapt)({sum(c_adapt_list)}) = {expected}"
        )


def RESET_META_STATE(state: CLARMinimalState) -> CLARMinimalState:
    out = copy.deepcopy(state)
    out.psi = MetaLearningPolicy.default(contract=state.psi.contract)
    out.meta_frozen = False
    return out


def TRANSPLANT_META_STATE(
    dst: CLARMinimalState, src: CLARMinimalState
) -> CLARMinimalState:
    """Copy ONLY psi_src into dst after enforcing typed MetaPolicyContract."""
    validate_meta_contract(dst.psi.contract, src.psi.contract)
    out = copy.deepcopy(dst)
    out.psi = copy.deepcopy(src.psi)
    return out


def TRANSPLANT_TASK_STATE(
    dst: CLARMinimalState, src: CLARMinimalState
) -> CLARMinimalState:
    """Copy ONLY theta_src into dst after checking feature dimensionality."""
    if dst.theta.dim != src.theta.dim:
        raise ContractCompatibilityError(
            f"Task dimension mismatch: src={src.theta.dim} vs dst={dst.theta.dim}"
        )
    out = copy.deepcopy(dst)
    out.theta = copy.deepcopy(src.theta)
    return out


def CLEAR_LEDGER(state: CLARMinimalState) -> CLARMinimalState:
    out = copy.deepcopy(state)
    out.ledger = []
    return out


def RESTORE_LEDGER(
    state: CLARMinimalState, ledger_snapshot: list[LedgerEvent]
) -> CLARMinimalState:
    out = copy.deepcopy(state)
    out.ledger = copy.deepcopy(ledger_snapshot)
    return out


def RESET_OPTIMIZER(state: CLARMinimalState) -> CLARMinimalState:
    out = copy.deepcopy(state)
    out.optimizer = OptimizerState.fresh(
        dim=out.theta.dim, ridge_lambda=out.psi.ridge_lambda
    )
    return out


def TRANSPLANT_OPTIMIZER(
    dst: CLARMinimalState, src: CLARMinimalState
) -> CLARMinimalState:
    if dst.theta.dim != src.theta.dim:
        raise ContractCompatibilityError(
            f"Optimizer dimension mismatch: src={src.theta.dim} vs dst={dst.theta.dim}"
        )
    out = copy.deepcopy(dst)
    out.optimizer = copy.deepcopy(src.optimizer)
    return out


# =============================================================================
# OPERATIONAL CLAR-MINIMAL STEP ENGINE
# =============================================================================


class CLARMinimalLearner:
    """Operational CLAR-Minimal learner operating strictly on CLARMinimalState."""

    def __init__(self, state: CLARMinimalState) -> None:
        self.state = state

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        """Return (prediction, analytical_uncertainty_std) using only theta_t, O_t."""
        xv = np.asarray(x, dtype=np.float64).reshape(-1)
        d = self.state.theta.dim
        if xv.shape[0] != d:
            raise ValueError(f"Expected dim={d}, got {xv.shape[0]}")
        lin = float(np.dot(self.state.theta.weights, xv) + self.state.theta.bias)
        h = np.tanh(xv @ self.state.theta.resid_w1)
        resid = float(np.dot(h, self.state.theta.resid_w2))
        var_epistemic = float(max(1e-9, xv @ self.state.optimizer.cov_inv @ xv))
        self.state.budget.task_flops += float(2 * d + 2 * d * h.shape[0] + 2 * d * d)
        return lin + resid, float(np.sqrt(var_epistemic))

    def observe_and_update(
        self,
        x: np.ndarray,
        y: float,
        *,
        timestamp: float = 0.0,
        action: int = 0,
        record_ledger: bool = True,
        metadata: dict[str, Any] | None = None,
        precomputed_pred: tuple[float, float] | None = None,
        skip_update: bool = False,
    ) -> dict[str, float | bool]:
        """Online causal step: predict -> detect drift -> update theta_t, O_t (NEVER psi_t).

        Accepts optional `precomputed_pred` so ensemble methods bill `predict()` ONCE
        instead of double-billing (remediating Audit HIGH-01).
        """
        if metadata is not None:
            assert_no_privileged_keys(metadata, "CLARMinimalLearner.observe_and_update")

        xv = np.asarray(x, dtype=np.float64).reshape(-1)
        d = self.state.theta.dim
        if precomputed_pred is not None:
            pred, unc = float(precomputed_pred[0]), float(precomputed_pred[1])
        else:
            pred, unc = self.predict(xv)
        err = float(y - pred)
        abs_err = abs(err)

        # Drift detection (Level-II P06 principle parameterized by psi_t)
        opt = self.state.optimizer
        psi = self.state.psi
        sigma = float(np.sqrt(max(opt.err_var_ema, 1e-4)))
        z_score = abs(abs_err - opt.err_ema) / sigma
        drift_flag = bool(opt.step_count >= 6 and z_score > psi.drift_z_threshold)

        if (not self.state.task_frozen) and (not skip_update):
            # 1. Analytical RLS update (with drift-triggered covariance inflation)
            gamma = psi.forgetting_gamma
            if drift_flag:
                opt.drift_events += 1
                eye_d = np.eye(d, dtype=np.float64) / max(psi.ridge_lambda, 1e-6)
                opt.cov_inv = (
                    (1.0 - psi.drift_reset_scale) * opt.cov_inv
                    + psi.drift_reset_scale * eye_d
                )
                self.state.hypotheses["active_regime"] = "post_shift_adapting"
                self.state.hypotheses["confidence"] = 0.4
            else:
                self.state.hypotheses["active_regime"] = "stationary"
                self.state.hypotheses["confidence"] = min(
                    1.0, float(self.state.hypotheses.get("confidence", 0.5)) + 0.05
                )

            P = opt.cov_inv
            Px = P @ xv
            denom = gamma + float(np.dot(xv, Px))
            gain = Px / max(denom, 1e-9)
            self.state.theta.weights = self.state.theta.weights + gain * err
            self.state.theta.bias += 0.05 * err
            opt.cov_inv = (P - np.outer(gain, Px)) / gamma
            self.state.budget.task_flops += float(4 * d * d + 6 * d)

            # 2. Layer-2 lightweight nonlinear residual update (only when error warrants)
            lin_after = float(np.dot(self.state.theta.weights, xv) + self.state.theta.bias)
            lin_resid = float(y - lin_after)
            if abs(lin_resid) > psi.resid_activation_ratio * max(sigma, 0.05):
                h = np.tanh(xv @ self.state.theta.resid_w1)
                resid_pred = float(np.dot(h, self.state.theta.resid_w2))
                r_err = float(np.clip(lin_resid - resid_pred, -5.0, 5.0))
                self.state.theta.resid_w2 += psi.resid_lr * r_err * h
                dh = (r_err * self.state.theta.resid_w2) * (1.0 - h * h)
                self.state.theta.resid_w1 += (0.5 * psi.resid_lr) * np.outer(xv, dh)
                self.state.budget.task_flops += float(6 * d * h.shape[0])

            # 3. Bounded recent replay from exact ledger after drift
            if drift_flag and psi.replay_window > 0 and len(self.state.ledger) > 0:
                recent = self.state.ledger[-min(psi.replay_window, len(self.state.ledger)) :]
                for ev in recent[-4:]:
                    r_pred = float(np.dot(self.state.theta.weights, ev.x) + self.state.theta.bias)
                    r_e = float(ev.outcome - r_pred)
                    self.state.theta.weights += 0.02 * r_e * ev.x
                    self.state.budget.replay_flops += float(4 * d)

            # Update cached task representation mean (strictly inside theta_t)
            self.state.theta.task_steps += 1
            alpha_m = 1.0 / self.state.theta.task_steps
            self.state.theta.cached_feature_mean = (
                (1.0 - alpha_m) * self.state.theta.cached_feature_mean + alpha_m * xv
            )

        # Update optimizer error statistics
        opt.step_count += 1
        opt.err_ema = 0.85 * opt.err_ema + 0.15 * abs_err
        opt.err_var_ema = 0.85 * opt.err_var_ema + 0.15 * ((abs_err - opt.err_ema) ** 2)

        if record_ledger:
            self.state.ledger.append(
                LedgerEvent(
                    event_id=len(self.state.ledger),
                    timestamp=float(timestamp),
                    x=xv.copy(),
                    action=int(action),
                    outcome=float(y),
                    prediction=pred,
                    drift_flag=drift_flag,
                    provenance="clar_minimal_online",
                )
            )

        return {
            "prediction": pred,
            "abs_error": abs_err,
            "uncertainty": unc,
            "drift_flag": drift_flag,
        }


def run_nine_step_demo(seed: int = 51001) -> dict[str, Any]:
    """Runnable 9-step local demonstration exercising CLAR-Minimal & state isolation."""
    rng = np.random.default_rng(seed)
    d = 6
    s0 = CLARMinimalState.create(dim=d, seed=seed)
    learner = CLARMinimalLearner(s0)
    w_true = rng.normal(size=d)
    w_shift = rng.normal(size=d)

    # 1-3: Train on regime 1, trigger drift into regime 2, inspect memory
    errs_pre, errs_post = [], []
    for t in range(40):
        x = rng.normal(size=d)
        y = float(np.dot(w_true, x) + 0.15 * np.sin(x[0] * x[1]) + 0.05 * rng.normal())
        res = learner.observe_and_update(x, y, timestamp=float(t))
        if t >= 20:
            errs_pre.append(float(res["abs_error"]))
    for t in range(40, 80):
        x = rng.normal(size=d)
        y = float(np.dot(w_shift, x) + 0.15 * np.sin(x[0] * x[1]) + 0.05 * rng.normal())
        res = learner.observe_and_update(x, y, timestamp=float(t))
        if t >= 60:
            errs_post.append(float(res["abs_error"]))

    dig_trained = learner.state.component_digests()
    # 4-9: Exercise explicit state-intervention operators and verify bit-exact invariants
    s_reset_task = RESET_TASK_STATE(learner.state)
    s_clear_ledger = CLEAR_LEDGER(s_reset_task)
    s_reset_opt = RESET_OPTIMIZER(s_clear_ledger)
    s_fresh_dst = CLARMinimalState.create(dim=d, seed=seed + 1)
    s_transplanted = TRANSPLANT_META_STATE(s_fresh_dst, learner.state)
    s_frozen = FREEZE_TASK_STATE(s_transplanted)
    s_restored = RESTORE_LEDGER(s_clear_ledger, learner.state.ledger)

    return {
        "step1_pre_shift_mae": float(np.mean(errs_pre)),
        "step2_post_shift_mae": float(np.mean(errs_post)),
        "step3_drift_events_detected": int(learner.state.optimizer.drift_events),
        "step4_reset_task_preserves_psi": (
            s_reset_task.component_digests()["psi"] == dig_trained["psi"]
        ),
        "step5_clear_ledger_empties_E": len(s_clear_ledger.ledger) == 0,
        "step6_reset_opt_preserves_psi": (
            s_reset_opt.component_digests()["psi"] == dig_trained["psi"]
        ),
        "step7_transplant_preserves_dst_theta": (
            s_transplanted.component_digests()["theta"]
            == s_fresh_dst.component_digests()["theta"]
        ),
        "step8_restore_ledger_exact": (
            s_restored.component_digests()["ledger"] == dig_trained["ledger"]
        ),
        "step9_freeze_and_memory_bytes": {
            "task_frozen": s_frozen.task_frozen,
            **learner.state.memory_breakdown(),
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_nine_step_demo(), indent=2))
