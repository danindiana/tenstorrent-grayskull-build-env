"""CR2-01: Seven-Clock Provenance Bundle & Exact Reference Utilities for Round 2."""

from __future__ import annotations
from dataclasses import dataclass, replace
import math
import numpy as np


@dataclass(frozen=True)
class ClockBundleR2:
    """Seven strictly separated clocks (Section 13 of Round 2 mandate)."""
    t_hw_us: float = 0.0     # 1. Hardware execution clock (microseconds)
    t_int_s: float = 0.0     # 2. Neuronal integration clock (seconds)
    t_env_s: float = 0.0     # 3. Environmental event clock (seconds)
    t_comm_s: float = 0.0    # 4. Inter-module communication clock (seconds)
    n_mem: int = 0           # 5. Persistent memory-update count
    n_plast: int = 0         # 6. Synaptic plasticity update count
    n_out: int = 0           # 7. Outcome/reward arrival count

    def validate(self) -> None:
        for val in (self.t_hw_us, self.t_int_s, self.t_env_s, self.t_comm_s):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Non-finite or negative continuous clock in {self}")
        for cnt in (self.n_mem, self.n_plast, self.n_out):
            if cnt < 0:
                raise ValueError(f"Negative counter in {self}")

    def advance(
        self,
        dt_hw_us: float = 0.0,
        dt_int_s: float = 0.0,
        dt_env_s: float = 0.0,
        dt_comm_s: float = 0.0,
        d_mem: int = 0,
        d_plast: int = 0,
        d_out: int = 0,
    ) -> "ClockBundleR2":
        if min(dt_hw_us, dt_int_s, dt_env_s, dt_comm_s, d_mem, d_plast, d_out) < 0:
            raise ValueError("All 7 clocks must advance monotonically.")
        nxt = replace(
            self,
            t_hw_us=self.t_hw_us + float(dt_hw_us),
            t_int_s=self.t_int_s + float(dt_int_s),
            t_env_s=self.t_env_s + float(dt_env_s),
            t_comm_s=self.t_comm_s + float(dt_comm_s),
            n_mem=self.n_mem + int(d_mem),
            n_plast=self.n_plast + int(d_plast),
            n_out=self.n_out + int(d_out),
        )
        nxt.validate()
        return nxt


def effective_dimensionality(Z: np.ndarray) -> float:
    """CR2-10: Participation-ratio effective dimensionality D_eff = Tr(C)^2 / Tr(C^2)."""
    Zc = np.asarray(Z, dtype=np.float64)
    Zc = Zc - Zc.mean(axis=0, keepdims=True)
    n = max(Zc.shape[0], 1)
    C = (Zc.T @ Zc) / n
    tr_c = float(np.trace(C))
    tr_c2 = float(np.sum(C * C))  # Tr(C^2) = ||C||_F^2 for symmetric C
    if tr_c2 <= 1e-18:
        return 0.0
    return float((tr_c ** 2) / tr_c2)


def best_permutation_mcc(Z_true: np.ndarray, Z_hat: np.ndarray) -> tuple[float, list[int]]:
    """Exact Mean Correlation Coefficient (MCC) up to signed permutation (exhaustive for K <= 6)."""
    from itertools import permutations
    K_t = Z_true.shape[1]
    K_h = Z_hat.shape[1]
    # Correlation matrix [K_t, K_h]
    corr = np.zeros((K_t, K_h), dtype=np.float64)
    for i in range(K_t):
        zi = Z_true[:, i] - Z_true[:, i].mean()
        si = np.linalg.norm(zi)
        for j in range(K_h):
            zj = Z_hat[:, j] - Z_hat[:, j].mean()
            sj = np.linalg.norm(zj)
            if si > 1e-12 and sj > 1e-12:
                corr[i, j] = abs(float(np.dot(zi, zj) / (si * sj)))
    best_val = -1.0
    best_perm = list(range(min(K_t, K_h)))
    for perm in permutations(range(K_h), min(K_t, K_h)):
        val = float(np.mean([corr[i, perm[i]] for i in range(len(perm))]))
        if val > best_val:
            best_val = val
            best_perm = list(perm)
    return best_val, best_perm
