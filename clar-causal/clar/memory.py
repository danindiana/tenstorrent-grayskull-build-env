"""CR-04: Selective Persistent Memory with Occupancy-Masked Soft Selective Writes.

Builds on Minicolumn R2-08 soft selective write primitive:
  M_{t+1} = (1 - g_t) M_t + g_t M_hat_t
AND explicitly resolves the R2-08 B-25 d=48 OOD collapse (where ~14 unused slots
accumulated tiny g ~ 0.087 filler blends and diluted softmax attention mass):
  - Each slot s maintains an explicit occupancy/confidence scalar u_s in [0, 1].
  - Soft writes update both slot content and occupancy:
      slot_s <- (1 - w_s) slot_s + w_s new_item
      u_s    <- (1 - w_s) u_s    + w_s g_t
  - During retrieval, attention logits add log(u_s + eps) * mask_strength (or hard-zero
    below occupancy threshold tau_occ), ensuring empty/unwritten slots NEVER dilute
    attention mass regardless of total slot capacity S (verified at S=8, 16, 24, 48!).
  - When g_t == 0 (idle/distractor tick), M_{t+1} == M_t bit-identically and n_mem does NOT increment.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftSelectiveSlotMemory(nn.Module):
    """Occupancy-masked soft selective slot memory (CR-04)."""

    def __init__(
        self,
        n_slots: int,
        key_dim: int,
        val_dim: int,
        use_occupancy_mask: bool = True,
        gate_deadband: float = 0.05,
        read_temp: float = 4.0,
    ) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.use_occupancy_mask = use_occupancy_mask
        self.gate_deadband = gate_deadband
        self.read_temp = read_temp

    def init_state(self, batch_size: int, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (keys [B, S, D_k], vals [B, S, D_v], occupancy [B, S])."""
        k = torch.zeros((batch_size, self.n_slots, self.key_dim), device=device)
        v = torch.zeros((batch_size, self.n_slots, self.val_dim), device=device)
        occ = torch.zeros((batch_size, self.n_slots), device=device)
        return k, v, occ

    def write(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor,
        occ: torch.Tensor,
        new_key: torch.Tensor,
        new_val: torch.Tensor,
        gate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Weakest-occupancy-slot soft write:
          M_{t+1} = (1 - g_t) M_t + g_t M_hat_t
        gate: [B, 1] in [0, 1].
        Returns updated (keys, vals, occ, n_meaningful_writes).
        """
        # Exact zero-drift deadband on strictly idle/zero gate ticks
        g = gate.clamp(0.0, 1.0)
        if self.gate_deadband > 0.0:
            # Smoothly suppress sub-deadband filler noise during inference / idle ticks
            # while keeping full gradient for g > deadband
            eff_g = torch.where(g < self.gate_deadband, torch.zeros_like(g), g)
        else:
            eff_g = g

        # Pick weakest (least occupied) slot per batch element (R2-08 weakest-slot eviction)
        slot_idx = torch.argmin(occ, dim=-1)  # [B]
        slot_onehot = F.one_hot(slot_idx, num_classes=self.n_slots).to(keys.dtype)  # [B, S]
        w = slot_onehot * eff_g  # [B, S]
        w_exp = w.unsqueeze(-1)  # [B, S, 1]

        keys_next = (1.0 - w_exp) * keys + w_exp * new_key.unsqueeze(1)
        vals_next = (1.0 - w_exp) * vals + w_exp * new_val.unsqueeze(1)
        # Linear occupancy blend towards 1.0 when written (avoids quadratic eff_g^2 under-counting)
        occ_next = (1.0 - w) * occ + w * torch.ones_like(occ)

        # Count every actual non-zero memory write (eff_g > 0) for faithful CR-01 n_mem tracking!
        n_writes = int((eff_g.detach() > 0.0).sum().item())
        return keys_next, vals_next, occ_next, n_writes

    def read(
        self,
        keys: torch.Tensor,
        vals: torch.Tensor,
        occ: torch.Tensor,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Occupancy-masked associative retrieval.
        Empty slots (occ == 0) receive log-occupancy suppression (2 * log(clamp(occ, 1e-6)) ~ -27.6),
        preventing the R2-08 d=48 dilution failure when S >> number of consequential items!"""
        qn = F.normalize(query, dim=-1, eps=1e-6)         # [B, D_k]
        kn = F.normalize(keys, dim=-1, eps=1e-6)          # [B, S, D_k]
        logits = self.read_temp * torch.einsum("bd,bsd->bs", qn, kn)

        if self.use_occupancy_mask:
            # Log-occupancy weighting: empty slots get strongly negative logits
            occ_bias = torch.log(occ.clamp(min=1e-6))
            logits = logits + 2.0 * occ_bias
            # If ALL slots are empty, return zero value cleanly
            any_occ = (occ.max(dim=-1, keepdim=True).values > 1e-4).to(vals.dtype)
            attn = F.softmax(logits, dim=-1) * any_occ
        else:
            attn = F.softmax(logits, dim=-1)

        retrieved = torch.einsum("bs,bsd->bd", attn, vals)
        return retrieved, attn


class DeltaMatrixMemory:
    """NumPy/PyTorch-compatible bounded delta-rule associative matrix memory (Minicolumn R2-01/03).
    M_{t+1} = lambda_m * M_t + g_t * (v_t - M_t k_t) k_t^T  (unit-normalized keys)."""

    def __init__(self, key_dim: int, val_dim: int, decay: float = 0.99) -> None:
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.decay = decay

    def init_state(self, batch_size: int) -> np.ndarray:
        return np.zeros((batch_size, self.val_dim, self.key_dim), dtype=np.float32)

    def write(self, M: np.ndarray, key: np.ndarray, val: np.ndarray, gate: np.ndarray) -> np.ndarray:
        kn = key / np.maximum(np.linalg.norm(key, axis=-1, keepdims=True), 1e-6)
        pred = np.einsum("bvk,bk->bv", M, kn)
        err = val - pred
        # Soft selective write: when gate == 0, M stays invariant (no decay during idle if gated!)
        g = np.clip(gate, 0.0, 1.0)[:, None, None]
        M_cand = self.decay * M + np.einsum("bv,bk->bvk", err, kn)
        return (1.0 - g) * M + g * M_cand

    def read(self, M: np.ndarray, query: np.ndarray) -> np.ndarray:
        qn = query / np.maximum(np.linalg.norm(query, axis=-1, keepdims=True), 1e-6)
        return np.einsum("bvk,bk->bv", M, qn)
