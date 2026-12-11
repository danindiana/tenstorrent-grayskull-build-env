#!/usr/bin/env python3
"""Granularity-Parameterized Neuromorphic Primitives & Iso-Budget Controls.

Treats computational granularity as an independent experimental variable under matched
parameter, memory, communication, and FLOP budgets:
  - G1   : Scalar point-units (b = 1) with sparse Hilbert-local connectivity
  - G2a-d: Vector-valued microcolumn blocks (b in {4, 8, 16, 32}) with dense local recurrence
           + sparse Hilbert-ring inter-block coupling
  - G3   : Matrix-recurrent unit (fixed-SRAM fast outer-product matrix state S(t) = gamma*S + v k^T,
           zero slot buffer, zero softmax)
  - G4   : Associative-memory-bearing microcolumn (continuous Hopfield softmax(beta * q K^T) V)

Supports independent toggling of all 6 mechanisms BEFORE combining:
  M1: Dense local recurrence (block_size=32 vs scalar b=1 at matched P_rec)
  M2: Vector-valued credit assignment (DFA-eprop vs scalar 3-factor reward vs shuffled reward)
  M3: Multi-timescale state retention (log-spaced normalized lambda in [0.5, 0.992] vs single 0.78)
  M4: Fast associative memory ("none" | "matrix_outer" [G3] | "hopfield_slot" [G4])
  M5: Slow synaptic consolidation (online local importance anchor) & optional context gating (XdG)
  M6: Sparse inter-block communication topology ("hilbert_ring" | "isolated" | "random_sparse" | "dense_all")
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import frozen task generators read-only from parent research workspace
PARENT_SRC = Path(__file__).resolve().parents[2] / "src"
if str(PARENT_SRC) not in sys.path:
    sys.path.insert(0, str(PARENT_SRC))

from tasks import D_IN, N_CLASSES, TaskSplit  # noqa: E402


def build_recurrent_mask(
    D: int,
    block_size: int,
    row_nnz: int,
    topology: str,
    seed: int,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Construct exact iso-parameter recurrent adjacency mask of shape (D, D).

    Preserves 3D Hilbert/Z-order locality at the inter-block level: blocks are indexed along a
    1D Hilbert curve order 0..M-1; each block connects densely to itself (b x b) and to
    r = (row_nnz // b) - 1 neighboring blocks according to `topology`.
    """
    assert D % block_size == 0, f"D={D} must be divisible by block_size={block_size}"
    M = D // block_size
    rng = np.random.default_rng(seed + 7919)
    mask = torch.zeros((D, D), dtype=torch.float32)

    if topology == "dense_all":
        mask.fill_(1.0)
        inter_links = M * max(M - 1, 0)
        return mask, {
            "n_blocks": M,
            "block_size": block_size,
            "recurrent_nnz": int(mask.sum().item()),
            "intra_block_nnz": M * block_size * block_size,
            "inter_block_links": inter_links,
            "interblock_comm_bytes_bf16": inter_links * block_size * 2,
        }

    if topology == "isolated":
        for m in range(M):
            s = m * block_size
            mask[s : s + block_size, s : s + block_size] = 1.0
        return mask, {
            "n_blocks": M,
            "block_size": block_size,
            "recurrent_nnz": int(mask.sum().item()),
            "intra_block_nnz": M * block_size * block_size,
            "inter_block_links": 0,
            "interblock_comm_bytes_bf16": 0,
        }

    # Exact iso-parameter budget: each row has `eff_nnz` nonzeros (clamped to D)
    eff_nnz = min(row_nnz, D)
    assert eff_nnz % block_size == 0 and eff_nnz >= block_size, (
        f"eff_nnz={eff_nnz} must be a multiple of block_size={block_size}"
    )
    blocks_per_row = eff_nnz // block_size
    n_neighbors = blocks_per_row - 1

    # Always include dense local self-block (for b=1, this is self-loop / scalar state; for b>1 dense b x b)
    for m in range(M):
        r0 = m * block_size
        mask[r0 : r0 + block_size, r0 : r0 + block_size] = 1.0

    inter_links = 0
    if n_neighbors > 0 and M > 1:
        if topology == "hilbert_ring":
            # Nearest neighbors along Hilbert curve order (symmetric offsets +1, -1, +2, -2, ...)
            offsets: List[int] = []
            step = 1
            while len(offsets) < n_neighbors:
                offsets.append(step)
                if len(offsets) < n_neighbors:
                    offsets.append(-step)
                step += 1
            for m in range(M):
                r0 = m * block_size
                for off in offsets:
                    nb = (m + off) % M
                    if nb == m:
                        continue
                    c0 = nb * block_size
                    mask[r0 : r0 + block_size, c0 : c0 + block_size] = 1.0
                    inter_links += 1
        elif topology == "random_sparse":
            for m in range(M):
                r0 = m * block_size
                others = [j for j in range(M) if j != m]
                chosen = rng.choice(others, size=min(n_neighbors, len(others)), replace=False)
                for nb in chosen:
                    c0 = int(nb) * block_size
                    mask[r0 : r0 + block_size, c0 : c0 + block_size] = 1.0
                    inter_links += 1
        else:
            raise ValueError(f"Unknown topology: {topology}")

    return mask, {
        "n_blocks": M,
        "block_size": block_size,
        "recurrent_nnz": int(mask.sum().item()),
        "intra_block_nnz": M * block_size * block_size,
        "inter_block_links": inter_links,
        "interblock_comm_bytes_bf16": inter_links * block_size * 2,
    }


@dataclass
class PrimitiveConfig:
    name: str = "custom"
    D: int = 128
    block_size: int = 32                      # 1 (G1), 4/8/16/32 (G2a-d)
    row_nnz: int = 64                         # Fixed 64 nonzeros/row => P_rec = 8192 at D=128
    topology: str = "hilbert_ring"            # "hilbert_ring" | "isolated" | "random_sparse" | "dense_all"
    credit: str = "dfa_eprop"                 # "shuffled_3f" | "scalar_3f" | "dfa_eprop"
    multitimescale: bool = True               # True: log-spaced [0.50, 0.992], False: single 0.78
    assoc_memory: str = "none"                # "none" | "matrix_outer" (G3) | "hopfield_slot" (G4)
    consolidation: bool = False               # M5a: online local Fisher/importance anchor
    xdg_gating: bool = False                  # M5b complement: context-dependent block gating
    lr_out: float = 0.055
    lr_hid: float = 0.022
    lr_3f: float = 0.008
    cons_lambda: float = 14.0
    hopfield_beta: float = 8.0
    matrix_gamma: float = 0.98                # Fast matrix state retention decay (G3)
    seed: int = 201


class ModularMicrocolumnSubstrate:
    """Unified experimental substrate isolating computational granularity and mechanisms M1-M6.

    Strictly forward-in-time local learning (ZERO BPTT, ZERO weight transport).
    """

    def __init__(self, cfg: PrimitiveConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        D = cfg.D
        self.D = D

        # Build exact iso-parameter recurrent adjacency mask
        self.rec_mask, self.topo_stats = build_recurrent_mask(
            D=D,
            block_size=cfg.block_size,
            row_nnz=cfg.row_nnz,
            topology=cfg.topology,
            seed=cfg.seed,
        )
        fan_in_eff = max(int(self.rec_mask[0].sum().item()), 1)

        # Multi-timescale variance-normalized diagonal retention (Orvieto et al. 2023)
        if cfg.multitimescale:
            log_space = torch.linspace(math.log(0.008), math.log(0.50), D)
            self.lam = (1.0 - torch.exp(log_space)).clamp(0.50, 0.992)
        else:
            self.lam = torch.full((D,), 0.78)
        self.gamma = torch.sqrt(1.0 - self.lam ** 2)

        # Weights
        self.W_in = torch.randn(D, D_IN) * (0.75 / math.sqrt(D_IN))
        self.W_rec = (torch.randn(D, D) * (0.35 / math.sqrt(fan_in_eff))) * self.rec_mask
        self.b_hid = torch.zeros(D)
        self.W_out = torch.zeros(N_CLASSES, D)
        self.b_out = torch.zeros(N_CLASSES)
        self.W_mem_out = torch.zeros(N_CLASSES, N_CLASSES)  # Only active when assoc_memory != "none"

        # Fixed random DFA broadcast weights
        self.B_dfa = torch.randn(D, N_CLASSES) * (0.7 / math.sqrt(N_CLASSES))

        # Context-dependent block gating masks (splits blocks cleanly across contexts 0 and 1)
        half = D // 2
        m0 = torch.zeros(D)
        m1 = torch.zeros(D)
        m0[:half] = 1.0
        m1[half:] = 1.0
        self.xdg_masks = {0: m0, 1: m1}

        # Online local synaptic consolidation buffers
        self.omega_out = torch.zeros_like(self.W_out)
        self.omega_in = torch.zeros_like(self.W_in)
        self.omega_rec = torch.zeros_like(self.W_rec)
        self.star_out = self.W_out.clone()
        self.star_in = self.W_in.clone()
        self.star_rec = self.W_rec.clone()
        self._has_anchor = False

        # Local per-synapse RMS accumulators (strictly local elementwise)
        self.v_out = torch.zeros_like(self.W_out)
        self.v_in = torch.zeros_like(self.W_in)
        self.v_rec = torch.zeros_like(self.W_rec)
        self.v_mem = torch.zeros_like(self.W_mem_out)
        self.reward_baseline = 0.25

    def count_resources(self, t_steps: int = 8) -> Dict[str, float]:
        """Exact analytical parameter, memory, FLOP, and communication accounting."""
        D = self.D
        p_in = D * D_IN
        p_rec = self.topo_stats["recurrent_nnz"]
        p_out = N_CLASSES * D
        p_mem = (N_CLASSES * N_CLASSES) if self.cfg.assoc_memory != "none" else 0
        p_total = p_in + p_rec + p_out + p_mem

        # Per-sample recurrent state memory in BF16 bytes (s, h) + associative fast state
        state_floats = 2 * D
        if self.cfg.assoc_memory == "matrix_outer":
            state_floats += 4 * 24  # Fixed 4x24 fast outer-product matrix state S(t)
        elif self.cfg.assoc_memory == "hopfield_slot":
            state_floats += t_steps * (24 + 4)  # Slot buffer K, V

        # FLOPs per tick per sample (2 * MACs)
        flops_tick = 2 * (p_in + p_rec) + 6 * D
        if self.cfg.assoc_memory == "matrix_outer":
            flops_tick += 2 * (4 * 24) * 2  # outer write + matvec read
        elif self.cfg.assoc_memory == "hopfield_slot":
            flops_tick += 2 * t_steps * (24 + 4)

        return {
            "D": D,
            "block_size": self.cfg.block_size,
            "n_blocks": self.topo_stats["n_blocks"],
            "p_in": p_in,
            "p_rec": p_rec,
            "p_out": p_out,
            "p_mem": p_mem,
            "p_total": p_total,
            "param_bytes_bf16": p_total * 2,
            "state_bytes_bf16_per_sample": state_floats * 2,
            "flops_per_tick_per_sample": flops_tick,
            "interblock_comm_bytes_bf16_per_tick": self.topo_stats["interblock_comm_bytes_bf16"],
        }

    def _context_gate(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        if not self.cfg.xdg_gating:
            return torch.ones(B, self.D)
        c0 = x[:, :, 28].mean(dim=1) > 1.2
        c1 = x[:, :, 29].mean(dim=1) > 1.2
        gate = torch.ones(B, self.D)
        if c0.any():
            gate[c0] = self.xdg_masks[0]
        if c1.any():
            gate[c1] = self.xdg_masks[1]
        return gate

    def _associative_memory_pass(self, x: torch.Tensor) -> torch.Tensor:
        """Execute G3 (pure outer-product matrix state) or G4 (Hopfield slot memory) readout."""
        mode = self.cfg.assoc_memory
        B, T, _ = x.shape
        if mode == "none":
            return torch.zeros(B, N_CLASSES)

        # Episodic write & query flags (T3 sets ch 28 == 1.0 on write ticks, ch 29 == 1.0 on query tick)
        write_mask = ((x[:, :, 28] > 0.5) & (x[:, :, 28] < 1.15)).float()  # (B, T)
        query_mask = ((x[:, :, 29] > 0.5) & (x[:, :, 29] < 1.15)).float()  # (B, T)
        if write_mask.sum().item() == 0 or query_mask.sum().item() == 0:
            return torch.zeros(B, N_CLASSES)

        keys = F.normalize(x[:, :, :24], dim=-1, eps=1e-6)  # (B, T, 24)
        vals = x[:, :, 24:28]                                # (B, T, 4)

        if mode == "matrix_outer":
            # G3: Fixed-size fast matrix-recurrent state S(t) in R^{4 x 24} — ZERO slot buffer, ZERO softmax!
            S = torch.zeros(B, N_CLASSES, 24)
            gam = self.cfg.matrix_gamma
            for t in range(T):
                wt = write_mask[:, t].view(B, 1, 1)
                # Pure outer-product update: S <- gamma * S + w_t * (v_t @ k_t^T)
                outer = torch.bmm(vals[:, t, :].unsqueeze(2), keys[:, t, :].unsqueeze(1))  # (B, 4, 24)
                S = gam * S + wt * outer
            q = F.normalize(x[:, -1, :24], dim=-1, eps=1e-6).unsqueeze(2)  # (B, 24, 1)
            retrieved = torch.bmm(S, q).squeeze(2)  # (B, 4)
            return retrieved * query_mask[:, -1].unsqueeze(-1)

        if mode == "hopfield_slot":
            # G4: Continuous modern Hopfield single-step softmax retrieval (Ramsauer et al. 2021)
            q = F.normalize(x[:, -1:, :24], dim=-1, eps=1e-6)  # (B, 1, 24)
            scores = torch.bmm(q, keys.transpose(1, 2)) * self.cfg.hopfield_beta
            scores = scores.masked_fill(write_mask.unsqueeze(1) < 0.5, -1e4)
            attn = F.softmax(scores, dim=-1)
            retrieved = torch.bmm(attn, vals).squeeze(1)
            return retrieved * query_mask[:, -1].unsqueeze(-1)

        raise ValueError(f"Unknown assoc_memory mode: {mode}")

    def forward_rollout(self, x: torch.Tensor, return_traces: bool = False):
        B, T, _ = x.shape
        D = self.D
        gate = self._context_gate(x)
        s = torch.zeros(B, D)
        h = torch.zeros(B, D)

        e_in = torch.zeros(B, D, D_IN) if return_traces else None
        e_rec = torch.zeros(B, D, D) if return_traces else None

        lam = self.lam.unsqueeze(0)
        gam = self.gamma.unsqueeze(0)
        lam3 = self.lam.view(1, D, 1)
        gam3 = self.gamma.view(1, D, 1)

        for t in range(T):
            xt = x[:, t, :]
            u = xt @ self.W_in.T + h @ self.W_rec.T + self.b_hid
            s = lam * s + gam * u
            h_prev = h
            h = gate * torch.tanh(s)
            if return_traces:
                e_in = lam3 * e_in + gam3 * xt.unsqueeze(1)
                e_rec = lam3 * e_rec + gam3 * h_prev.unsqueeze(1)

        r_mem = self._associative_memory_pass(x)
        logits = h @ self.W_out.T + r_mem @ self.W_mem_out.T + self.b_out
        if not return_traces:
            return logits, h, r_mem
        dtanh = (1.0 - torch.tanh(s) ** 2) * gate
        return logits, h, r_mem, dtanh, e_in, e_rec

    def consolidate(self, split: TaskSplit) -> None:
        """Online local squared-gradient importance anchor (zero BPTT / zero replay)."""
        if not self.cfg.consolidation:
            return
        with torch.no_grad():
            n = split.x.shape[0]
            g_out_sq = torch.zeros_like(self.W_out)
            g_in_sq = torch.zeros_like(self.W_in)
            g_rec_sq = torch.zeros_like(self.W_rec)
            nb = 0
            for i in range(0, n, 32):
                xb, yb = split.x[i : i + 32], split.y[i : i + 32]
                logits, h, _, dtanh, e_in, e_rec = self.forward_rollout(xb, return_traces=True)
                probs = F.softmax(logits, dim=-1)
                y_oh = F.one_hot(yb, N_CLASSES).float()
                delta = (probs - y_oh) / xb.shape[0]
                g_out = delta.T @ h
                L = (delta @ self.B_dfa.T) * dtanh
                g_in = torch.einsum("bd,bdi->di", L, e_in)
                g_rec = torch.einsum("bd,bdj->dj", L, e_rec) * self.rec_mask
                active_h = (h.abs().mean(dim=0) > 1e-3).float()
                g_out_sq += g_out ** 2 + 0.05 * active_h.unsqueeze(0)
                g_in_sq += g_in ** 2 + 0.02 * active_h.unsqueeze(1)
                g_rec_sq += (g_rec ** 2 + 0.02 * active_h.unsqueeze(1)) * self.rec_mask
                nb += 1
            sc = 1.0 / max(nb, 1)
            self.omega_out += g_out_sq * sc
            self.omega_in += g_in_sq * sc
            self.omega_rec += g_rec_sq * sc
            self.star_out = self.W_out.clone()
            self.star_in = self.W_in.clone()
            self.star_rec = self.W_rec.clone()
            self._has_anchor = True

    def fit(self, split: TaskSplit, epochs: int = 26, batch_size: int = 32) -> None:
        if self.cfg.credit in ("scalar_3f", "shuffled_3f"):
            self._fit_scalar_three_factor(split, epochs=epochs)
            return

        n = split.x.shape[0]
        eps = 1e-6
        beta2 = 0.9
        c_lam = self.cfg.cons_lambda if (self.cfg.consolidation and self._has_anchor) else 0.0

        with torch.no_grad():
            for _ in range(epochs):
                perm = torch.randperm(n)
                for i in range(0, n, batch_size):
                    idx = perm[i : i + batch_size]
                    xb, yb = split.x[idx], split.y[idx]
                    logits, h, r_mem, dtanh, e_in, e_rec = self.forward_rollout(xb, return_traces=True)
                    probs = F.softmax(logits, dim=-1)
                    y_oh = F.one_hot(yb, N_CLASSES).float()
                    delta = (probs - y_oh) / xb.shape[0]

                    g_out = delta.T @ h
                    g_b = delta.sum(dim=0)
                    g_mem = delta.T @ r_mem

                    L = (delta @ self.B_dfa.T) * dtanh
                    g_in = torch.einsum("bd,bdi->di", L, e_in)
                    g_rec = torch.einsum("bd,bdj->dj", L, e_rec) * self.rec_mask

                    if c_lam > 0.0:
                        g_out = g_out + c_lam * self.omega_out * (self.W_out - self.star_out)
                        g_in = g_in + c_lam * self.omega_in * (self.W_in - self.star_in)
                        g_rec = g_rec + c_lam * self.omega_rec * (self.W_rec - self.star_rec)

                    self.v_out = beta2 * self.v_out + (1.0 - beta2) * (g_out ** 2)
                    self.v_in = beta2 * self.v_in + (1.0 - beta2) * (g_in ** 2)
                    self.v_rec = beta2 * self.v_rec + (1.0 - beta2) * (g_rec ** 2)
                    self.v_mem = beta2 * self.v_mem + (1.0 - beta2) * (g_mem ** 2)

                    self.W_out -= self.cfg.lr_out * g_out / (torch.sqrt(self.v_out) + eps)
                    self.b_out -= self.cfg.lr_out * torch.clamp(g_b, -1.0, 1.0)
                    if self.cfg.assoc_memory != "none":
                        self.W_mem_out -= (self.cfg.lr_out * 1.5) * g_mem / (torch.sqrt(self.v_mem) + eps)
                    self.W_in -= self.cfg.lr_hid * g_in / (torch.sqrt(self.v_in) + eps)
                    self.W_rec -= (self.cfg.lr_hid * 0.5) * g_rec / (torch.sqrt(self.v_rec) + eps)
                    self.W_rec *= self.rec_mask

    def _fit_scalar_three_factor(self, split: TaskSplit, epochs: int = 8) -> None:
        """Scalar reward-modulated 3-factor REINFORCE/node-perturbation baseline (for M2 isolation).

        Uses exploratory action sampling + scalar reward advantage (R - b) broadcast to all weights
        (matching the information-theoretic 1-scalar-per-trial credit structure of Hilbertbrane).
        """
        n = split.x.shape[0]
        lr = self.cfg.lr_3f
        shuffled = self.cfg.credit == "shuffled_3f"
        # Cap total scalar-3f epochs to keep runtime crisp while giving >= 2000 trials
        eff_epochs = min(epochs, 6)
        with torch.no_grad():
            for _ in range(eff_epochs):
                perm = torch.randperm(n)
                for i in range(0, n, 32):
                    idx = perm[i : i + 32]
                    xb, yb = split.x[idx], split.y[idx]
                    B = xb.shape[0]
                    logits, h, r_mem, dtanh, e_in, e_rec = self.forward_rollout(xb, return_traces=True)
                    probs = F.softmax(logits, dim=-1)
                    # Sample exploratory actions from policy
                    act = torch.multinomial(probs, num_samples=1).squeeze(1)
                    rewards = (act == yb).float()
                    if shuffled:
                        # True derangement (zero fixed points): sample i never receives its own reward
                        rewards = torch.roll(rewards, shifts=1, dims=0)
                    adv = rewards - self.reward_baseline
                    self.reward_baseline = 0.95 * self.reward_baseline + 0.05 * float(rewards.mean().item())

                    # Score function at output: (one_hot(act) - probs) weighted by scalar advantage
                    act_oh = F.one_hot(act, N_CLASSES).float()
                    score = (act_oh - probs) * adv.unsqueeze(1) / B  # (B, K)
                    # Scalar-modulated eligibility at hidden weights (global scalar adv * Hebbian trace!)
                    # Notice: hidden neurons receive ONLY scalar adv, NOT vector class error!
                    adv_b = (adv / B).view(B, 1, 1)
                    g_out = -(score.T @ h)
                    g_b = -score.sum(dim=0)
                    g_mem = -(score.T @ r_mem)
                    hebb_in = (adv_b * (h.unsqueeze(2) * e_in)).sum(dim=0)
                    hebb_rec = (adv_b * (h.unsqueeze(2) * e_rec)).sum(dim=0) * self.rec_mask

                    self.W_out -= lr * torch.clamp(g_out, -0.5, 0.5)
                    self.b_out -= lr * torch.clamp(g_b, -0.5, 0.5)
                    if self.cfg.assoc_memory != "none":
                        self.W_mem_out -= lr * torch.clamp(g_mem, -0.5, 0.5)
                    self.W_in += (lr * 0.2) * torch.clamp(hebb_in, -0.2, 0.2)
                    self.W_rec += (lr * 0.1) * torch.clamp(hebb_rec, -0.2, 0.2)
                    self.W_rec *= self.rec_mask

    def evaluate(self, split: TaskSplit) -> float:
        with torch.no_grad():
            logits, _, _ = self.forward_rollout(split.x, return_traces=False)
            preds = logits.argmax(dim=-1)
            return float((preds == split.y).float().mean().item())


class IsoBudgetBPTTGRU:
    """Conventional trained GRU positive control with exact resource accounting & optional EWC."""

    def __init__(self, hidden: int, seed: int, lr: float = 4e-3, use_ewc: bool = False, ewc_lambda: float = 400.0):
        torch.manual_seed(seed)
        self.hidden = hidden
        self.gru = nn.GRU(D_IN, hidden, batch_first=True)
        self.head = nn.Linear(hidden, N_CLASSES)
        self.params = list(self.gru.parameters()) + list(self.head.parameters())
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.use_ewc = use_ewc
        self.ewc_lambda = ewc_lambda
        self._anchors: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []

    def count_resources(self, t_steps: int = 8) -> Dict[str, float]:
        p_total = sum(p.numel() for p in self.params)
        p_rec = 3 * self.hidden * self.hidden
        p_in = 3 * self.hidden * D_IN
        p_out = N_CLASSES * self.hidden
        flops_tick = 2 * (p_in + p_rec) + 10 * self.hidden
        return {
            "D": self.hidden,
            "block_size": self.hidden,
            "n_blocks": 1,
            "p_in": p_in,
            "p_rec": p_rec,
            "p_out": p_out,
            "p_mem": 0,
            "p_total": p_total,
            "param_bytes_bf16": p_total * 2,
            "state_bytes_bf16_per_sample": self.hidden * 2,
            "flops_per_tick_per_sample": flops_tick,
            "interblock_comm_bytes_bf16_per_tick": 0,
        }

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])

    def consolidate(self, split: TaskSplit) -> None:
        if not self.use_ewc:
            return
        fisher = [torch.zeros_like(p) for p in self.params]
        self.gru.eval()
        self.head.eval()
        n = min(split.x.shape[0], 200)
        for i in range(0, n, 16):
            xb, yb = split.x[i : i + 16], split.y[i : i + 16]
            self.opt.zero_grad()
            loss = F.cross_entropy(self._forward(xb), yb)
            loss.backward()
            for f, p in zip(fisher, self.params):
                if p.grad is not None:
                    f += (p.grad.detach() ** 2) * (xb.shape[0] / n)
        self._anchors.append(([p.detach().clone() for p in self.params], fisher))

    def fit(self, split: TaskSplit, epochs: int = 28, batch_size: int = 32) -> None:
        n = split.x.shape[0]
        self.gru.train()
        self.head.train()
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                self.opt.zero_grad()
                loss = F.cross_entropy(self._forward(split.x[idx]), split.y[idx])
                if self.use_ewc and self._anchors:
                    pen = 0.0
                    for star, fisher in self._anchors:
                        for p, ps, f in zip(self.params, star, fisher):
                            pen = pen + (f * (p - ps) ** 2).sum()
                    loss = loss + 0.5 * self.ewc_lambda * pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, 2.0)
                self.opt.step()

    def evaluate(self, split: TaskSplit) -> float:
        self.gru.eval()
        self.head.eval()
        with torch.no_grad():
            preds = self._forward(split.x).argmax(dim=-1)
            return float((preds == split.y).float().mean().item())
