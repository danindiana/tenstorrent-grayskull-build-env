"""CR-01: Five distinct physical & logical clocks + precision-aware decay reference."""

from __future__ import annotations
from dataclasses import dataclass, replace
import math
import numpy as np
import torch


@dataclass(frozen=True)
class ClockBundle:
    """Explicit separation of the 5 required notions of time (FORMAL-SEMANTICS Section 5)."""
    t_hw_us: float = 0.0        # Hardware execution time (microseconds)
    t_sim_s: float = 0.0        # Neuronal simulation time (seconds)
    t_env_s: float = 0.0        # Environmental physical event time (seconds)
    n_mem: int = 0              # Persistent memory write count (integer)
    n_learn: int = 0            # Synaptic/posterior learning update count (integer)

    def validate(self) -> None:
        for val in (self.t_hw_us, self.t_sim_s, self.t_env_s):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Non-finite or negative continuous clock in {self}")
        if self.n_mem < 0 or self.n_learn < 0:
            raise ValueError(f"Negative discrete counter in {self}")

    def advance(
        self,
        dt_hw_us: float = 0.0,
        dt_sim_s: float = 0.0,
        dt_env_s: float = 0.0,
        mem_writes: int = 0,
        learn_updates: int = 0,
    ) -> "ClockBundle":
        if dt_hw_us < 0 or dt_sim_s < 0 or dt_env_s < 0 or mem_writes < 0 or learn_updates < 0:
            raise ValueError("Clocks must advance monotonically (non-negative increments).")
        nxt = replace(
            self,
            t_hw_us=self.t_hw_us + float(dt_hw_us),
            t_sim_s=self.t_sim_s + float(dt_sim_s),
            t_env_s=self.t_env_s + float(dt_env_s),
            n_mem=self.n_mem + int(mem_writes),
            n_learn=self.n_learn + int(learn_updates),
        )
        nxt.validate()
        return nxt


def exact_decay(dt_s: np.ndarray | float, taus_s: np.ndarray) -> np.ndarray:
    """Exact FP64 physical exponential decay alpha(dt) = exp(-dt / tau)."""
    dt = np.asarray(dt_s, dtype=np.float64)
    taus = np.asarray(taus_s, dtype=np.float64)
    if np.any(dt < 0.0):
        raise ValueError("Physical dt_s must be non-negative.")
    if np.any(taus <= 0.0):
        raise ValueError("Timescales taus_s must be strictly positive.")
    return np.exp(-dt / taus)


def bf16_quantize(x: np.ndarray) -> np.ndarray:
    """Exact IEEE BF16 round-to-nearest-even simulation via PyTorch bfloat16."""
    t = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(torch.bfloat16)
    return t.to(torch.float32).numpy()


def q12_quantize(x: np.ndarray, mode: str = "rne") -> np.ndarray:
    """Exact Q12 fixed-point quantization (scale 2^12 = 4096)."""
    arr = np.asarray(x, dtype=np.float64)
    scale = 4096.0
    if mode == "rne":
        return np.round(arr * scale) / scale
    elif mode == "trunc":
        return np.trunc(arr * scale) / scale
    else:
        raise ValueError(f"Unknown Q12 mode: {mode}")


def simulate_decay_precision(
    n_steps: int,
    dt_step_s: float,
    tau_s: float,
    precision: str = "fp64",
    lazy_guard: bool = False,
) -> dict[str, float]:
    """Simulate repeated decay of initial trace e0=1.0 across n_steps of width dt_step_s.

    Demonstrates BF16/Q12 slow-decay rounding-to-unity stall when dt_step_s / tau_s < 2^-9,
    and verifies that lazy physical-time updates (accumulating dt in FP64 until active/above ULP)
    recover exact decay.
    """
    total_t = n_steps * dt_step_s
    exact_final = math.exp(-total_t / tau_s)
    e = 1.0
    accum_dt = 0.0
    stalled_steps = 0

    for _ in range(n_steps):
        if lazy_guard:
            accum_dt += dt_step_s
            # Only apply decay in low precision once delta exceeds safe BF16 threshold (4x ULP)
            if accum_dt / tau_s >= 0.02:
                alpha = math.exp(-accum_dt / tau_s)
                if precision == "bf16":
                    alpha = float(bf16_quantize(np.array([alpha]))[0])
                    e = float(bf16_quantize(np.array([e * alpha]))[0])
                elif precision == "q12_rne":
                    alpha = float(q12_quantize(np.array([alpha]), "rne")[0])
                    e = float(q12_quantize(np.array([e * alpha]), "rne")[0])
                elif precision == "q12_trunc":
                    alpha = float(q12_quantize(np.array([alpha]), "trunc")[0])
                    e = float(q12_quantize(np.array([e * alpha]), "trunc")[0])
                else:
                    e *= alpha
                accum_dt = 0.0
        else:
            alpha = math.exp(-dt_step_s / tau_s)
            if precision == "bf16":
                alpha_q = float(bf16_quantize(np.array([alpha]))[0])
                if alpha_q >= 1.0:
                    stalled_steps += 1
                e_next = float(bf16_quantize(np.array([e * alpha_q]))[0])
                e = e_next
            elif precision == "q12_rne":
                alpha_q = float(q12_quantize(np.array([alpha]), "rne")[0])
                if alpha_q >= 1.0:
                    stalled_steps += 1
                e = float(q12_quantize(np.array([e * alpha_q]), "rne")[0])
            elif precision == "q12_trunc":
                alpha_q = float(q12_quantize(np.array([alpha]), "trunc")[0])
                if alpha_q >= 1.0:
                    stalled_steps += 1
                e = float(q12_quantize(np.array([e * alpha_q]), "trunc")[0])
            elif precision == "fp32":
                e = float(np.float32(e) * np.float32(alpha))
            elif precision == "fp64":
                e *= alpha
            else:
                raise ValueError(f"Unknown precision: {precision}")

    if lazy_guard and accum_dt > 0.0:
        alpha = math.exp(-accum_dt / tau_s)
        if precision == "bf16":
            e = float(bf16_quantize(np.array([e * float(bf16_quantize(np.array([alpha]))[0])]))[0])
        elif precision == "q12_rne":
            e = float(q12_quantize(np.array([e * float(q12_quantize(np.array([alpha]), "rne")[0])]), "rne")[0])
        elif precision == "q12_trunc":
            e = float(q12_quantize(np.array([e * float(q12_quantize(np.array([alpha]), "trunc")[0])]), "trunc")[0])
        else:
            e *= alpha

    return {
        "exact_final": exact_final,
        "simulated_final": e,
        "abs_error": abs(e - exact_final),
        "rel_error": abs(e - exact_final) / max(exact_final, 1e-12),
        "stalled_steps": stalled_steps,
        "dt_over_tau": dt_step_s / tau_s,
    }
