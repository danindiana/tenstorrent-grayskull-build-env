"""CR-10: Typed Callosum Inter-Module Communication Contract & Stability Probes.

Enforces INTERFACE-CONTRACT.md (v1.0.0) on every cross-substrate message:
  - 11 declared MessageType constructs
  - Named dims, units, dtype, valid ranges, finite checks
  - 5-clock ClockBundle provenance
  - Explicit information exclusions (blocks future outcomes, hidden U, oracle DAGs)
  - Stability diagnostics: Linear CKA, SVCCA, Leakage Probe, Linear Model Stitching.
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any
import numpy as np
from reference.clocks import ClockBundle


class MessageType(str, Enum):
    EVENT_OBSERVATION = "EVENT_OBSERVATION"
    ELIGIBILITY_STATE = "ELIGIBILITY_STATE"
    ASSOCIATIVE_QUERY = "ASSOCIATIVE_QUERY"
    ASSOCIATIVE_RESULT = "ASSOCIATIVE_RESULT"
    MECHANISM_HYPOTHESIS = "MECHANISM_HYPOTHESIS"
    COUNTERFACTUAL_QUERY = "COUNTERFACTUAL_QUERY"
    COUNTERFACTUAL_ESTIMATE = "COUNTERFACTUAL_ESTIMATE"
    INTERACTION_ESTIMATE = "INTERACTION_ESTIMATE"
    STRUCTURED_CREDIT = "STRUCTURED_CREDIT"
    LEARNING_SIGNAL = "LEARNING_SIGNAL"
    VERIFIED_OUTCOME = "VERIFIED_OUTCOME"


class InterventionSemantics(str, Enum):
    OBSERVATIONAL = "OBSERVATIONAL"
    INTERVENTIONAL_DO = "INTERVENTIONAL_DO"
    COUNTERFACTUAL_QUERY = "COUNTERFACTUAL_QUERY"
    RETROSPECTIVE_VERIFIED = "RETROSPECTIVE_VERIFIED"


ONLINE_BLOCKED_TYPES = {
    MessageType.STRUCTURED_CREDIT,
    MessageType.VERIFIED_OUTCOME,
    MessageType.LEARNING_SIGNAL,
}
ALLOWED_TEMPORAL_MEANINGS = {
    "instantaneous_t",
    "cumulative_0_to_t",
    "post_episode_retrospective",
    "counterfactual_query",
}
REQUIRED_ONLINE_EXCLUSIONS = {"future_outcomes", "hidden_confounders_U", "oracle_dag"}
FORBIDDEN_PAYLOAD_SUBSTRINGS = ("hidden_u", "oracle_dag", "future_outcome", "true_credit", "global_bptt")


@dataclass(frozen=True)
class CallosumEnvelope:
    msg_type: MessageType
    payload: dict[str, np.ndarray]
    named_dims: dict[str, tuple[str, ...]]
    units: dict[str, str]
    dtype: dict[str, str]
    valid_ranges: dict[str, tuple[float, float]]
    temporal_meaning: str
    clocks: ClockBundle
    episode_id: str
    event_id: int
    mechanism_id: tuple[str, ...] | None
    objective_id: tuple[str, ...] | None
    uncertainty: dict[str, np.ndarray] | None
    provenance: str
    exclusions: tuple[str, ...]
    intervention_semantics: InterventionSemantics
    compatibility: str = "clar-causal-1.0"
    version: str = "1.0.0"

    def validate(self, online_receiver: bool = False) -> None:
        self.clocks.validate()
        if self.version != "1.0.0":
            raise ValueError(f"Unsupported Callosum contract version: {self.version}")
        if self.temporal_meaning not in ALLOWED_TEMPORAL_MEANINGS:
            raise ValueError(f"Invalid temporal_meaning: {self.temporal_meaning}")
        if online_receiver and self.msg_type in ONLINE_BLOCKED_TYPES:
            raise PermissionError(
                f"Online boundary violation: {self.msg_type.value} cannot be delivered to online policy/substrate!"
            )
        if online_receiver and self.intervention_semantics == InterventionSemantics.RETROSPECTIVE_VERIFIED:
            raise PermissionError("Online boundary violation: RETROSPECTIVE_VERIFIED message blocked online!")
        if online_receiver:
            missing_excl = REQUIRED_ONLINE_EXCLUSIONS - set(self.exclusions)
            if missing_excl:
                raise PermissionError(f"Callosum online exclusion attestation incomplete; missing {missing_excl}")

        for key, arr in self.payload.items():
            kl = key.lower()
            for bad in FORBIDDEN_PAYLOAD_SUBSTRINGS:
                if bad in kl:
                    raise PermissionError(f"Callosum exclusion violation: forbidden key '{key}' in payload!")
            if key not in self.named_dims:
                raise ValueError(f"Missing named_dims for payload key '{key}'")
            if key not in self.units:
                raise ValueError(f"Missing units for payload key '{key}'")
            if key not in self.dtype:
                raise ValueError(f"Missing dtype for payload key '{key}'")
            if key not in self.valid_ranges:
                raise ValueError(f"Missing valid_ranges for payload key '{key}'")
            a = np.asarray(arr)
            if str(a.dtype) != self.dtype[key]:
                raise TypeError(f"Dtype mismatch for '{key}': actual {a.dtype} vs declared {self.dtype[key]}")
            if a.ndim != len(self.named_dims[key]):
                raise ValueError(
                    f"Rank mismatch for '{key}': array ndim={a.ndim} vs named_dims={self.named_dims[key]}"
                )
            if not np.all(np.isfinite(a)):
                raise ValueError(f"Non-finite (NaN/Inf) value in Callosum payload '{key}'")
            lo, hi = self.valid_ranges[key]
            if float(np.min(a)) < lo - 1e-6 or float(np.max(a)) > hi + 1e-6:
                raise ValueError(
                    f"Range violation for '{key}': [{np.min(a)}, {np.max(a)}] outside [{lo}, {hi}]"
                )
            # Enforce immutability of transmitted numpy arrays
            if isinstance(arr, np.ndarray) and arr.flags.writeable:
                arr.setflags(write=False)

        if self.msg_type == MessageType.MECHANISM_HYPOTHESIS and "graph_probs" in self.payload:
            s = float(np.sum(self.payload["graph_probs"]))
            if abs(s - 1.0) > 1e-4:
                raise ValueError(f"MECHANISM_HYPOTHESIS graph_probs must sum to 1.0, got {s}")

        if self.uncertainty is not None:
            for uk, uarr in self.uncertainty.items():
                ua = np.asarray(uarr)
                if not np.all(np.isfinite(ua)):
                    raise ValueError(f"Non-finite uncertainty '{uk}'")
                if "var" in uk and float(np.min(ua)) < -1e-9:
                    raise ValueError(f"Negative variance in uncertainty '{uk}'")

    def byte_size(self) -> int:
        total = sum(np.asarray(v).nbytes for v in self.payload.values())
        if self.uncertainty is not None:
            total += sum(np.asarray(v).nbytes for v in self.uncertainty.values())
        return int(total)


class CallosumBus:
    """Validated message bus logging communication volume and auditing exclusions."""

    def __init__(self) -> None:
        self.total_bytes_transferred: int = 0
        self.message_count: int = 0
        self.history: list[CallosumEnvelope] = []

    def transmit(self, env: CallosumEnvelope, online_receiver: bool = False) -> CallosumEnvelope:
        env.validate(online_receiver=online_receiver)
        self.total_bytes_transferred += env.byte_size()
        self.message_count += 1
        self.history.append(env)
        return env


# ---------------------------------------------------------------------------
# Interface Stability & Representation Diagnostics (Section 10)
# ---------------------------------------------------------------------------
def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment (Kornblith et al., 2019).
    Invariant to orthogonal transforms and isotropic scaling."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    num = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    den = np.linalg.norm(Xc.T @ Xc, ord="fro") * np.linalg.norm(Yc.T @ Yc, ord="fro")
    return float(num / max(den, 1e-12))


def svcca(X: np.ndarray, Y: np.ndarray, var_thresh: float = 0.99) -> float:
    """Singular Vector Canonical Correlation Analysis (Raghu et al., 2017)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    def _svd_denoise(M):
        U, S, _ = np.linalg.svd(M, full_matrices=False)
        cum = np.cumsum(S ** 2) / max(np.sum(S ** 2), 1e-12)
        k = int(np.searchsorted(cum, var_thresh) + 1)
        k = max(1, min(k, U.shape[1]))
        return U[:, :k]

    Ux = _svd_denoise(Xc)
    Uy = _svd_denoise(Yc)
    # Canonical correlations are singular values of Ux^T Uy
    svs = np.linalg.svd(Ux.T @ Uy, compute_uv=False)
    svs = np.clip(svs, 0.0, 1.0)
    return float(np.mean(svs))


def leakage_probe_r2(Z_repr: np.ndarray, target_forbidden: np.ndarray, reg: float = 1e-1) -> float:
    """Train/test held-out Ridge R^2 probe testing if Callosum tensor leaks forbidden variable."""
    n = Z_repr.shape[0]
    n_tr = int(0.7 * n)
    X_tr, X_te = Z_repr[:n_tr], Z_repr[n_tr:]
    y_tr, y_te = target_forbidden[:n_tr], target_forbidden[n_tr:]
    if y_tr.ndim == 1:
        y_tr = y_tr[:, None]
        y_te = y_te[:, None]
    d = X_tr.shape[1]
    Xb_tr = np.concatenate([X_tr, np.ones((n_tr, 1))], axis=1)
    Xb_te = np.concatenate([X_te, np.ones((n - n_tr, 1))], axis=1)
    I = np.eye(d + 1); I[-1, -1] = 0.0
    W = np.linalg.solve(Xb_tr.T @ Xb_tr + reg * I, Xb_tr.T @ y_tr)
    pred = Xb_te @ W
    ss_res = float(np.sum((y_te - pred) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return float(max(0.0, r2))


def linear_model_stitch(Z_src_tr: np.ndarray, Z_dst_tr: np.ndarray, Z_src_te: np.ndarray, reg: float = 1e-2) -> np.ndarray:
    """Fit minimal linear stitching adapter S: Z_src -> Z_dst on training split, apply to test split."""
    n, d = Z_src_tr.shape
    Xb_tr = np.concatenate([Z_src_tr, np.ones((n, 1))], axis=1)
    Xb_te = np.concatenate([Z_src_te, np.ones((Z_src_te.shape[0], 1))], axis=1)
    I = np.eye(d + 1); I[-1, -1] = 0.0
    W = np.linalg.solve(Xb_tr.T @ Xb_tr + reg * I, Xb_tr.T @ Z_dst_tr)
    return Xb_te @ W
