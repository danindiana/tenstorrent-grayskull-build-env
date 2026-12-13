"""CR3-01: Eight-Clock Provenance Bundle & Exact Shared Reference Utilities for Round 3."""

from __future__ import annotations
from dataclasses import dataclass, replace
import math
import numpy as np


@dataclass(frozen=True)
class ClockBundleR3:
    """Eight strictly separated monotonic clocks (Section 15 of Round 3 mandate)."""
    t_hw_us: float = 0.0     # 1. Hardware execution time (microseconds)
    t_int_s: float = 0.0     # 2. Neural integration time (seconds)
    t_env_s: float = 0.0     # 3. Environmental event time (seconds)
    t_comm_s: float = 0.0    # 4. Inter-module communication time (seconds)
    n_mem: int = 0           # 5. Persistent memory write count
    n_local: int = 0         # 6. Online local plasticity update count
    n_global: int = 0        # 7. Periodic / triggered global correction count
    n_out: int = 0           # 8. Outcome / reward delivery count

    def validate(self) -> None:
        for val in (self.t_hw_us, self.t_int_s, self.t_env_s, self.t_comm_s):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Non-finite or negative continuous clock in {self}")
        for cnt in (self.n_mem, self.n_local, self.n_global, self.n_out):
            if cnt < 0:
                raise ValueError(f"Negative counter in {self}")

    def advance(
        self,
        dt_hw_us: float = 0.0,
        dt_int_s: float = 0.0,
        dt_env_s: float = 0.0,
        dt_comm_s: float = 0.0,
        d_mem: int = 0,
        d_local: int = 0,
        d_global: int = 0,
        d_out: int = 0,
    ) -> "ClockBundleR3":
        if min(dt_hw_us, dt_int_s, dt_env_s, dt_comm_s, d_mem, d_local, d_global, d_out) < 0:
            raise ValueError("All 8 clocks must advance monotonically.")
        nxt = replace(
            self,
            t_hw_us=self.t_hw_us + float(dt_hw_us),
            t_int_s=self.t_int_s + float(dt_int_s),
            t_env_s=self.t_env_s + float(dt_env_s),
            t_comm_s=self.t_comm_s + float(dt_comm_s),
            n_mem=self.n_mem + int(d_mem),
            n_local=self.n_local + int(d_local),
            n_global=self.n_global + int(d_global),
            n_out=self.n_out + int(d_out),
        )
        nxt.validate()
        return nxt


def event_driven_decay(state: np.ndarray, dt_env_s: float, taus_s: np.ndarray | float) -> np.ndarray:
    """Exact event-driven passive exponential decay E(t+dt) = E(t) * exp(-dt / tau) in FP64/FP32."""
    if dt_env_s < 0.0:
        raise ValueError(f"Negative elapsed environmental time: {dt_env_s}")
    if dt_env_s == 0.0:
        return state.copy()
    alpha = np.exp(-float(dt_env_s) / np.asarray(taus_s, dtype=np.float64))
    return (np.asarray(state, dtype=np.float64) * alpha).astype(state.dtype)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment (supporting diagnostic only — NOT proof of causal equivalence!)."""
    Xc = np.asarray(X, dtype=np.float64) - np.mean(X, axis=0, keepdims=True)
    Yc = np.asarray(Y, dtype=np.float64) - np.mean(Y, axis=0, keepdims=True)
    hsic = float(np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2)
    nx = float(np.linalg.norm(Xc.T @ Xc, ord="fro"))
    ny = float(np.linalg.norm(Yc.T @ Yc, ord="fro"))
    return float(hsic / max(nx * ny, 1e-12))


def best_permutation_mcc(Z_true: np.ndarray, Z_hat: np.ndarray) -> tuple[float, list[int]]:
    """Exact permutation-invariant MCC for K <= 7; greedy-refinement fallback for larger K."""
    from itertools import permutations
    K_t, K_h = Z_true.shape[1], Z_hat.shape[1]
    corr = np.zeros((K_t, K_h), dtype=np.float64)
    for i in range(K_t):
        zi = Z_true[:, i] - Z_true[:, i].mean()
        si = np.linalg.norm(zi)
        for j in range(K_h):
            zj = Z_hat[:, j] - Z_hat[:, j].mean()
            sj = np.linalg.norm(zj)
            if si > 1e-12 and sj > 1e-12:
                corr[i, j] = abs(float(np.dot(zi, zj) / (si * sj)))
    m = min(K_t, K_h)
    if K_h <= 7:
        best_v, best_p = -1.0, list(range(m))
        for p in permutations(range(K_h), m):
            v = float(np.mean([corr[i, p[i]] for i in range(m)]))
            if v > best_v:
                best_v, best_p = v, list(p)
        return best_v, best_p
    # Greedy matching for K > 7
    used = set(); best_p = []
    for i in range(m):
        cands = [(corr[i, j], j) for j in range(K_h) if j not in used]
        j_best = max(cands)[1]
        used.add(j_best); best_p.append(j_best)
    return float(np.mean([corr[i, best_p[i]] for i in range(m)])), best_p


def compute_persistent_bytes(neural_arrays: list[np.ndarray], ledger_arrays: list[np.ndarray]) -> dict:
    """Programmatic `.nbytes` conservation accounting across neural buffers & external ledger."""
    n_b = int(sum(np.asarray(a, dtype=np.float32).nbytes for a in neural_arrays))
    l_b = int(sum(np.asarray(a, dtype=np.float32).nbytes for a in ledger_arrays))
    return {
        "neural_state_bytes": n_b,
        "external_ledger_bytes": l_b,
        "total_persistent_bytes": n_b + l_b,
    }
