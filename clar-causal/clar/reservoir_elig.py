"""CR-02 & CR-03: Multi-Timescale Physical-Time Reservoir & Eligibility Bank.

Explicitly compares:
  - Single-timescale exponential eligibility
  - Multiscale geometric exponential eligibility: alpha_l(dt) = exp(-dt / tau_l)
  - Power-law cascade (Benna-Fusi coupled timescales)
  - Event-gated eligibility (only decays/updates on salient events)
  - Low-rank eligibility sketch (Minicolumn R2-05)
  - Occupancy-masked soft selective write memory (CC-02 CLAR core)
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from reference.clocks import bf16_quantize
from clar.memory import SoftSelectiveSlotMemory


class MultiscaleEligibilityBank:
    """CR-03: Physical-time parameterized eligibility bank [B, L, M, D_e].
    Never collapses across independent mechanism axis M; enforces BF16 lazy exact-time guard
    when precision='bf16' and lazy_bf16_guard=True."""

    def __init__(
        self,
        n_mechanisms: int,
        feat_dim: int,
        taus_s: np.ndarray | list[float],
        mode: str = "multiscale_exp",
        precision: str = "fp64",
        lazy_bf16_guard: bool = True,
        collapse_mechanisms_mutation: bool = False,
        wrong_axis_norm_mutation: bool = False,
    ) -> None:
        self.M = n_mechanisms
        self.D_e = feat_dim
        self.taus = np.asarray(taus_s, dtype=np.float64)
        self.L = len(self.taus)
        self.mode = mode
        self.precision = precision
        self.lazy_bf16_guard = lazy_bf16_guard
        self.collapse_mechanisms_mutation = collapse_mechanisms_mutation
        self.wrong_axis_norm_mutation = wrong_axis_norm_mutation

    def init_state(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        e = np.zeros((batch_size, self.L, self.M, self.D_e), dtype=np.float64)
        accum_dt = np.zeros((batch_size, self.L), dtype=np.float64)
        return e, accum_dt

    def normalize_local(self, e: np.ndarray) -> np.ndarray:
        """Mechanism-local normalization over feature axis ONLY (axis=-1).
        Under MUT-01 (wrong_axis_norm_mutation=True), normalizes across mechanisms (axis=2)!"""
        axis = 2 if self.wrong_axis_norm_mutation else -1
        denom = np.linalg.norm(e, axis=axis, keepdims=True) + 1e-8
        return e / denom

    def step(
        self,
        e: np.ndarray,
        accum_dt: np.ndarray,
        phi: np.ndarray,
        dt_env_s: np.ndarray,
        event_gate: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update eligibility bank with explicit physical dt_env_s [B].
        phi: [B, M, D_e] mechanism-local feature vector.
        """
        dt = np.asarray(dt_env_s, dtype=np.float64)[:, None]  # [B, 1]
        if np.any(dt < 0.0):
            raise ValueError("dt_env_s must be non-negative.")

        phi_use = phi.copy()
        if self.collapse_mechanisms_mutation:
            # MUT-14: silently average phi across independent mechanisms!
            phi_use = np.repeat(np.mean(phi_use, axis=1, keepdims=True), self.M, axis=1)

        if self.precision == "bf16" and self.lazy_bf16_guard:
            # Genuine lazy physical-time guard: accumulate dt in FP64 per timescale until dt/tau >= 0.02!
            new_accum = accum_dt + dt  # [B, L]
            ready = (new_accum / self.taus[None, :]) >= 0.02
            alpha = np.where(ready, np.exp(-new_accum / self.taus[None, :]), 1.0)
            alpha_q = bf16_quantize(alpha).astype(np.float64)[:, :, None, None]
            e_next = bf16_quantize(e * alpha_q + phi_use[:, None, :, :]).astype(np.float64)
            new_accum = np.where(ready, 0.0, new_accum)
            return e_next, new_accum

        if self.mode == "event_gated":
            g = np.ones((e.shape[0], 1, 1, 1)) if event_gate is None else event_gate[:, None, None, None]
            alpha = np.exp(-dt / self.taus[None, :])[:, :, None, None]
            e_cand = alpha * e + phi_use[:, None, :, :]
            e_next = (1.0 - g) * e + g * e_cand
            return e_next, accum_dt

        elif self.mode == "powerlaw_cascade":
            alpha = np.exp(-dt / self.taus[None, :])[:, :, None, None]
            e_dec = alpha * e
            e_next = e_dec.copy()
            c_couple = 0.15
            for l in range(self.L):
                if l == 0:
                    e_next[:, 0] = e_dec[:, 0] + phi_use
                    if self.L > 1:
                        e_next[:, 0] += c_couple * (e_dec[:, 1] - e_dec[:, 0])
                elif l == self.L - 1:
                    e_next[:, l] = e_dec[:, l] + c_couple * (e_dec[:, l - 1] - e_dec[:, l])
                else:
                    e_next[:, l] = e_dec[:, l] + c_couple * (e_dec[:, l - 1] + e_dec[:, l + 1] - 2.0 * e_dec[:, l])
            return e_next, accum_dt

        else:
            alpha = np.exp(-dt / self.taus[None, :])[:, :, None, None]
            if self.precision == "bf16":
                alpha = bf16_quantize(alpha).astype(np.float64)
                e_next = bf16_quantize(alpha * e + phi_use[:, None, :, :]).astype(np.float64)
            else:
                e_next = alpha * e + phi_use[:, None, :, :]
            return e_next, accum_dt


class CLARDelayedCreditReservoir(nn.Module):
    """Compact CLAR-Causal Reservoir + Multiscale Physical Eligibility + Occupancy-Masked
    Soft Selective Memory for CC-02 (decoupled clocks & long-horizon distractors).

    Architecture strictly obeys:
      - CR-02: Diagonal physical-time leaky reservoir F(h_t, x_t; dt)
      - CR-04: Occupancy-masked soft selective write memory P(M_t, h_t, g_t)
      - CR-06: Counterfactual readout V(h_t, M_t) queryable under do(A_t=a)
    """

    def __init__(
        self,
        obs_dim: int,
        res_dim: int = 24,
        n_slots: int = 8,
        use_occupancy_mask: bool = True,
        gate_deadband: float = 0.05,
        always_write_mutation: bool = False,
        ignore_physical_dt_mutation: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.res_dim = res_dim
        self.n_slots = n_slots
        self.always_write_mutation = always_write_mutation
        self.ignore_physical_dt_mutation = ignore_physical_dt_mutation

        # Log-spaced physical timescales (0.5 s to 80 s)
        taus = torch.tensor(np.geomspace(0.5, 80.0, res_dim), dtype=torch.float32)
        self.register_buffer("taus", taus)

        # Reservoir input projection (frozen random reservoir option or light encoder)
        self.W_in = nn.Linear(obs_dim + 1, res_dim)
        # Soft selective write gate predictor g_t = sigmoid(gate_net(obs_t))
        self.gate_net = nn.Sequential(
            nn.Linear(obs_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        # Initialize gate bias slightly negative (sparse write prior CR-04!)
        nn.init.constant_(self.gate_net[-1].bias, -1.5)

        # Key/value projections for selective memory storing consequential (obs_t, action_t)
        self.key_proj = nn.Linear(obs_dim, 8)
        self.val_proj = nn.Linear(obs_dim * 2, 12)  # [obs_t, obs_t * (2a_t - 1)]
        self.mem = SoftSelectiveSlotMemory(
            n_slots=n_slots,
            key_dim=8,
            val_dim=12,
            use_occupancy_mask=use_occupancy_mask,
            gate_deadband=gate_deadband,
        )
        self.query_vec = nn.Parameter(torch.randn(1, 8) * 0.3)
        self.readout = nn.Linear(12 + res_dim, 1)

    def forward_episode(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        dt_env: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run online forward pass across T steps. Returns predicted return, gates, and memory state."""
        B, T, D = obs.shape
        device = obs.device
        h = torch.zeros((B, self.res_dim), device=device)
        keys, vals, occ = self.mem.init_state(B, device=device)

        gates_list = []
        total_writes = 0
        for t in range(T):
            o_t = obs[:, t, :]
            a_t = (2.0 * actions[:, t : t + 1] - 1.0)
            if t > 0:
                dt_t = torch.ones((B, 1), device=device) if self.ignore_physical_dt_mutation else dt_env[:, t : t + 1]
                alpha = torch.exp(-dt_t / self.taus.unsqueeze(0))
            else:
                alpha = torch.ones((B, self.res_dim), device=device)

            # Diagonal physical-time leaky reservoir (CR-02, verified R2-01 C6)
            inp = torch.cat([o_t, a_t], dim=-1)
            h = alpha * h + torch.sqrt((1.0 - alpha * alpha).clamp(min=1e-4)) * torch.tanh(self.W_in(inp))

            # Soft selective write gate g_t in [0, 1]
            if self.always_write_mutation:
                g_t = torch.ones((B, 1), device=device)
            else:
                g_t = torch.sigmoid(self.gate_net(o_t))
            gates_list.append(g_t)

            k_t = self.key_proj(o_t)
            v_feat = torch.cat([o_t, o_t * a_t], dim=-1)
            v_t = self.val_proj(v_feat)
            keys, vals, occ, nw = self.mem.write(keys, vals, occ, k_t, v_t, g_t)
            total_writes += nw

        q = self.query_vec.expand(B, -1)
        m_read, attn = self.mem.read(keys, vals, occ, q)
        pred_r = self.readout(torch.cat([m_read, h], dim=-1))
        return {
            "pred_r": pred_r,
            "gates": torch.cat(gates_list, dim=-1),  # [B, T]
            "occ": occ,
            "h_final": h,
            "m_read": m_read,
            "total_writes": total_writes,
        }

    def estimate_step_credit(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        dt_env: torch.Tensor,
        steps: list[int],
    ) -> np.ndarray:
        """Exact interventional counterfactual credit C_t(1, 0 | H_t) via do(a_t=1) - do(a_t=0)."""
        B, T, _ = obs.shape
        out = np.zeros((B, T), dtype=np.float64)
        self.eval()
        with torch.no_grad():
            for t in steps:
                a1 = actions.clone(); a1[:, t] = 1.0
                a0 = actions.clone(); a0[:, t] = 0.0
                r1 = self.forward_episode(obs, a1, dt_env)["pred_r"][:, 0]
                r0 = self.forward_episode(obs, a0, dt_env)["pred_r"][:, 0]
                out[:, t] = (r1 - r0).cpu().numpy()
        return out
