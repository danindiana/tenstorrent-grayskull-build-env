"""CLAR-R2-03: Causal Geometry Under STRICTLY MATCHED Supervision & Architecture Fairness (L2).

Audit-Remediated Edition addressing CRIT-02 & CRIT-03:
  1. CRIT-02 FIX: M03_NonlinearGeom, M04_ContextMetric, and M05_LowRankDynMetric now route
     `concrete_interchange()` through their ACTUAL invertible nonlinear / context-scaled /
     low-rank metric transforms and inverses so ALL geometry parameters receive genuine
     training gradients and are causally active during interchange!
  2. CRIT-03 FIX (Fairness & Non-Handicapped Baselines):
     - M07/M08_IIT_UnconstrainedMLP and M09_GRU_Readout now have EXPLICIT nuisance-preserving
       slices (0:2 mech 0, 2:4 mech 1, 4:H untouched — EXACTLY matching M02..M06's 2+2
       causal subspace + nuisance complement!) so they are NOT handicapped by 100%-state
       overwrite on novel composite interventions!
     - ALL comparators INCLUDING M10_OracleAbstraction use the EXACT same 2-layer MLP
       readout family `V` (so M10_Oracle is a genuine upper bound, not broken by linear V!).
     - ALL comparators map `abstract_T(h)` to the SAME 4-D causal subspace `[z_0(2), z_1(2)]`
       (2-D for Oracle), making `E_abs` dimensionally comparable across architectures!
     - Parameter counts are tightly matched across all non-oracle architectures (~340-390 params).
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def generate_r203_env(obs_dim: int = 16, n_train: int = 500, n_eval: int = 250, seed: int = 21001) -> dict:
    """Entangled 2-mechanism reservoir h = tanh(0.8 * Q [Z1, Z2, nuis]) with
    SINGLE-mechanism training counterfactuals and NOVEL COMPOSITE test counterfactuals."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((obs_dim, obs_dim))
    Q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r)); d[d == 0] = 1.0
    Q = Q * d

    def _emb(z1, z2, nu):
        lat = np.concatenate([z1[:, None], z2[:, None], nu], axis=1)
        return np.tanh(0.8 * (lat @ Q.T))

    def _out(z1, z2, nu):
        return np.stack([1.5 * z1 + 0.15 * nu[:, 0], 1.5 * z2 + 0.15 * nu[:, 1]], axis=-1)

    def _draw_pairs(n: int):
        z1b = rng.choice([-1.0, 1.0], size=n); z2b = rng.choice([-1.0, 1.0], size=n)
        nub = rng.normal(0.0, 0.5, size=(n, obs_dim - 2))
        z1s = rng.choice([-1.0, 1.0], size=n); z2s = rng.choice([-1.0, 1.0], size=n)
        nus = rng.normal(0.0, 0.5, size=(n, obs_dim - 2))
        return {
            "h_b": _emb(z1b, z2b, nub),
            "h_s": _emb(z1s, z2s, nus),
            "h_cf0_env": _emb(z1s, z2b, nub),
            "h_cf1_env": _emb(z1b, z2s, nub),
            "r_b": _out(z1b, z2b, nub),
            "r_cf0": _out(z1s, z2b, nub),
            "r_cf1": _out(z1b, z2s, nub),
            "r_comp": _out(z1s, z2s, nub),
            "z_b": np.stack([z1b, z2b], axis=-1),
            "z_s": np.stack([z1s, z2s], axis=-1),
        }

    tr = _draw_pairs(n_train)
    ev = _draw_pairs(n_eval)
    return {
        "obs_dim": obs_dim,
        "seed": seed,
        "train": {k: tr[k] for k in ("h_b", "h_s", "r_b", "r_cf0", "r_cf1")},
        "eval": {k: ev[k] for k in ("h_b", "h_s", "h_cf0_env", "h_cf1_env", "r_b", "r_cf0", "r_cf1", "r_comp")},
        "oracle": {"Q": Q, "z_b": ev["z_b"], "z_s": ev["z_s"]},
    }


def _invert_smooth_warp(y: torch.Tensor, scale: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """Invert z -> z + c * tanh(z) with |c| <= 0.25 via contraction fixed-point iteration."""
    c = 0.25 * torch.tanh(scale)
    z = y.clone()
    for _ in range(iters):
        z = y - c * torch.tanh(z)
    return z


class MatchedGeometryArch(nn.Module):
    """Parameter-matched (~340-390 params) & readout-matched implementation of all 10 R2-03 comparators."""

    def __init__(
        self,
        obs_dim: int,
        mode: str,
        Q_oracle: np.ndarray | None = None,
        corrupt_correspondence_mutation: bool = False,
        mask_offtarget_mutation: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.mode = mode
        self.sw = 2  # 2 dims per mechanism -> 4 causal dims, 12 nuisance dims preserved!
        self.corrupt_correspondence_mutation = corrupt_correspondence_mutation
        self.mask_offtarget_mutation = mask_offtarget_mutation

        if mode == "M01_FixedRandomGeom":
            q, _ = torch.linalg.qr(torch.randn(obs_dim, obs_dim))
            self.register_buffer("R_fixed", q)
            self.V = nn.Sequential(nn.Linear(obs_dim, 18), nn.Tanh(), nn.Linear(18, 2))  # 344 params

        elif mode == "M02_StaticLinearGeom":
            self.skew = nn.Parameter(torch.randn(obs_dim, obs_dim) * 0.1)  # 256
            self.V = nn.Sequential(nn.Linear(obs_dim, 6), nn.Tanh(), nn.Linear(6, 2))  # 116 -> 372 params

        elif mode == "M03_NonlinearGeom":
            self.skew = nn.Parameter(torch.randn(obs_dim, obs_dim) * 0.1)  # 256
            self.nl_scale = nn.Parameter(torch.randn(obs_dim) * 0.2)       # 16 (genuinely trained!)
            self.V = nn.Sequential(nn.Linear(obs_dim, 6), nn.Tanh(), nn.Linear(6, 2))  # 116 -> 388 params

        elif mode == "M04_ContextMetric":
            self.skew = nn.Parameter(torch.randn(obs_dim, obs_dim) * 0.1)  # 256
            self.ctx_w = nn.Linear(obs_dim, 2, bias=False)                 # 32 (genuinely trained!)
            self.ctx_u = nn.Linear(2, obs_dim)                             # 48
            self.V = nn.Sequential(nn.Linear(obs_dim, 3), nn.Tanh(), nn.Linear(3, 2))  # 59 -> 395 params

        elif mode == "M05_LowRankDynMetric":
            self.skew = nn.Parameter(torch.randn(obs_dim, obs_dim) * 0.1)  # 256
            self.lr_a = nn.Parameter(torch.randn(obs_dim, 2) * 0.08)       # 32 (genuinely trained!)
            self.lr_b = nn.Parameter(torch.randn(2, obs_dim) * 0.08)       # 32
            self.V = nn.Sequential(nn.Linear(obs_dim, 3), nn.Tanh(), nn.Linear(3, 2))  # 59 -> 379 params

        elif mode == "M06_SparseFactorized":
            self.P0 = nn.Linear(obs_dim, self.sw, bias=False)              # 32
            self.P1 = nn.Linear(obs_dim, self.sw, bias=False)              # 32
            self.V = nn.Sequential(nn.Linear(obs_dim, 16), nn.Tanh(), nn.Linear(16, 2))  # 306 -> 370 params

        elif mode in ("M07_UnconstrainedMLP", "M08_IIT_UnconstrainedMLP"):
            # Unconstrained 2-layer MLP (16->18->2 = 344 params): 0:2 mech0, 2:4 mech1, 4:18 nuisance preserved!
            self.enc = nn.Sequential(nn.Linear(obs_dim, 18), nn.Tanh())
            self.V = nn.Linear(18, 2)

        elif mode == "M09_GRU_Readout":
            # Compact GRU over 4 chunks of 4 dims (hidden=8 -> 354 params, strictly parameter-matched!):
            # 0:2 mech0, 2:4 mech1, 4:8 nuisance preserved!
            self.gru = nn.GRU(4, 8, batch_first=True)
            self.V = nn.Linear(8, 2)

        elif mode == "M10_OracleAbstraction":
            assert Q_oracle is not None
            self.register_buffer("R_oracle", torch.tensor(Q_oracle.T, dtype=torch.float32))
            # Same 2-layer nonlinear readout family V on oracle unmixed z (not handicapped linear V!)
            self.V = nn.Sequential(nn.Linear(obs_dim, 6), nn.Tanh(), nn.Linear(6, 2))
        else:
            raise ValueError(f"Unknown R2-03 mode: {mode}")

    def _orth(self) -> torch.Tensor:
        A = self.skew - self.skew.T
        return torch.matrix_exp(A)

    def _lowrank_mat(self) -> torch.Tensor:
        # Invertible linear map M = R + 0.15 * A B^T (bounded perturbation of orthogonal R)
        return self._orth() + 0.15 * torch.tanh(self.lr_a) @ torch.tanh(self.lr_b)

    def _encode_full(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Map h -> full latent coordinates z (plus optional context scale g for exact inverse)."""
        if self.mode == "M01_FixedRandomGeom":
            return h @ self.R_fixed.T, None
        elif self.mode == "M02_StaticLinearGeom":
            return h @ self._orth().T, None
        elif self.mode == "M03_NonlinearGeom":
            z_lin = h @ self._orth().T
            z = z_lin + 0.25 * torch.tanh(self.nl_scale) * torch.tanh(z_lin)
            return z, None
        elif self.mode == "M04_ContextMetric":
            g = 0.6 + 0.8 * torch.sigmoid(self.ctx_u(self.ctx_w(h)))
            return (h @ self._orth().T) * g, g
        elif self.mode == "M05_LowRankDynMetric":
            return h @ self._lowrank_mat().T, None
        elif self.mode == "M10_OracleAbstraction":
            return torch.atanh(h.clamp(-0.99, 0.99)) @ self.R_oracle.T, None
        raise RuntimeError(self.mode)

    def _decode_full(self, z: torch.Tensor, g: torch.Tensor | None) -> torch.Tensor:
        if self.mode == "M01_FixedRandomGeom":
            return z @ self.R_fixed
        elif self.mode == "M02_StaticLinearGeom":
            return z @ self._orth()
        elif self.mode == "M03_NonlinearGeom":
            z_lin = _invert_smooth_warp(z, self.nl_scale)
            return z_lin @ self._orth()
        elif self.mode == "M04_ContextMetric":
            assert g is not None
            return (z / g) @ self._orth()
        elif self.mode == "M05_LowRankDynMetric":
            M_inv = torch.linalg.inv(self._lowrank_mat())
            return z @ M_inv.T
        elif self.mode == "M10_OracleAbstraction":
            return torch.tanh(z @ self.R_oracle)
        raise RuntimeError(self.mode)

    def abstract_T(self, h: torch.Tensor) -> torch.Tensor:
        """Causal abstraction map T: h -> 4-D causal subspace [z_0(2), z_1(2)] (comparable across ALL models!)."""
        sw = self.sw
        if self.mode in ("M01_FixedRandomGeom", "M02_StaticLinearGeom", "M03_NonlinearGeom", "M04_ContextMetric", "M05_LowRankDynMetric"):
            z, _ = self._encode_full(h)
            return z[:, : 2 * sw]
        elif self.mode == "M06_SparseFactorized":
            return torch.cat([self.P0(h), self.P1(h)], dim=-1)
        elif self.mode in ("M07_UnconstrainedMLP", "M08_IIT_UnconstrainedMLP"):
            return self.enc(h)[:, : 2 * sw]
        elif self.mode == "M09_GRU_Readout":
            _, hn = self.gru(h.view(h.shape[0], 4, 4))
            return hn[0][:, : 2 * sw]
        elif self.mode == "M10_OracleAbstraction":
            z, _ = self._encode_full(h)
            return z[:, :2]
        raise RuntimeError

    def concrete_interchange(self, h_b: torch.Tensor, h_s: torch.Tensor, mech_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute concrete interchange I_S(h_b, h_s) for single (len=1) or composite (len=2) interventions."""
        sw = self.sw
        mapped = [(1 - i) if self.corrupt_correspondence_mutation else i for i in mech_indices]

        if self.mode in ("M01_FixedRandomGeom", "M02_StaticLinearGeom", "M03_NonlinearGeom", "M04_ContextMetric", "M05_LowRankDynMetric"):
            zb, gb = self._encode_full(h_b)
            zs, _ = self._encode_full(h_s)
            z_int = zb.clone()
            for i in mapped:
                z_int[:, i * sw : (i + 1) * sw] = zs[:, i * sw : (i + 1) * sw]
            h_int = self._decode_full(z_int, gb)
            return h_int, self.V(h_int)

        elif self.mode == "M06_SparseFactorized":
            h_int = h_b.clone()
            for i in mapped:
                P = self.P0.weight if i == 0 else self.P1.weight
                P_pinv = torch.linalg.pinv(P)
                h_int = h_int + ((h_s - h_b) @ P.T) @ P_pinv.T
            return h_int, self.V(h_int)

        elif self.mode in ("M07_UnconstrainedMLP", "M08_IIT_UnconstrainedMLP"):
            hid_b = self.enc(h_b).clone()
            hid_s = self.enc(h_s)
            for i in mapped:
                # Fair nuisance-preserving slices: 0:2 for mech 0, 2:4 for mech 1, 4:18 untouched!
                sl = slice(i * sw, (i + 1) * sw)
                hid_b[:, sl] = hid_s[:, sl]
            return hid_b[:, : 2 * sw], self.V(hid_b)

        elif self.mode == "M09_GRU_Readout":
            _, hb = self.gru(h_b.view(h_b.shape[0], 4, 4))
            _, hs = self.gru(h_s.view(h_s.shape[0], 4, 4))
            h_int = hb[0].clone()
            for i in mapped:
                # Fair nuisance-preserving slices: 0:2 for mech 0, 2:4 for mech 1, 4:8 untouched!
                sl = slice(i * sw, (i + 1) * sw)
                h_int[:, sl] = hs[0][:, sl]
            return h_int[:, : 2 * sw], self.V(h_int)

        elif self.mode == "M10_OracleAbstraction":
            zb, _ = self._encode_full(h_b)
            zs, _ = self._encode_full(h_s)
            z_int = zb.clone()
            for i in mapped:
                z_int[:, i] = zs[:, i]
            h_int = self._decode_full(z_int, None)
            return h_int, self.V(z_int)

        raise RuntimeError

    def forward_obs(self, h: torch.Tensor) -> torch.Tensor:
        if self.mode in ("M07_UnconstrainedMLP", "M08_IIT_UnconstrainedMLP"):
            return self.V(self.enc(h))
        elif self.mode == "M09_GRU_Readout":
            _, hn = self.gru(h.view(h.shape[0], 4, 4))
            return self.V(hn[0])
        elif self.mode == "M10_OracleAbstraction":
            z, _ = self._encode_full(h)
            return self.V(z)
        return self.V(h)


def train_and_eval_r203(
    env: dict,
    mode: str,
    seed: int,
    steps: int = 350,
    lr: float = 1.5e-2,
    corrupt_correspondence_mutation: bool = False,
    mask_offtarget_mutation: bool = False,
    return_state_dict: bool = False,
) -> dict:
    """Train comparator with STRICTLY MATCHED single-mechanism counterfactual supervision
    and evaluate single + novel composite interventions."""
    torch.manual_seed(seed)
    tr = env["train"]
    ev = env["eval"]
    model = MatchedGeometryArch(
        obs_dim=env["obs_dim"],
        mode=mode,
        Q_oracle=env["oracle"]["Q"] if mode == "M10_OracleAbstraction" else None,
        corrupt_correspondence_mutation=False,
        mask_offtarget_mutation=mask_offtarget_mutation,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    hb = torch.tensor(tr["h_b"], dtype=torch.float32)
    hs = torch.tensor(tr["h_s"], dtype=torch.float32)
    rb = torch.tensor(tr["r_b"], dtype=torch.float32)
    rcf0 = torch.tensor(tr["r_cf0"], dtype=torch.float32)
    rcf1 = torch.tensor(tr["r_cf1"], dtype=torch.float32)

    use_cf_supervision = (mode != "M07_UnconstrainedMLP")

    for _ in range(steps):
        opt.zero_grad()
        pred_b = model.forward_obs(hb)
        loss = F.mse_loss(pred_b, rb)
        if use_cf_supervision:
            _, p_cf0 = model.concrete_interchange(hb, hs, [0])
            _, p_cf1 = model.concrete_interchange(hb, hs, [1])
            loss = loss + F.mse_loss(p_cf0, rcf0) + F.mse_loss(p_cf1, rcf1)
            if mode == "M06_SparseFactorized":
                cross = model.P0.weight @ model.P1.weight.T
                loss = loss + 0.2 * (cross ** 2).mean()
        loss.backward()
        opt.step()

    model.eval()
    model.corrupt_correspondence_mutation = corrupt_correspondence_mutation
    with torch.no_grad():
        ehb = torch.tensor(ev["h_b"], dtype=torch.float32)
        ehs = torch.tensor(ev["h_s"], dtype=torch.float32)
        eh_cf0 = torch.tensor(ev["h_cf0_env"], dtype=torch.float32)
        eh_cf1 = torch.tensor(ev["h_cf1_env"], dtype=torch.float32)
        erb = ev["r_b"]

        pred_b = model.forward_obs(ehb).numpy()
        obs_mse = float(np.mean((pred_b - erb) ** 2))

        rep0, out0_t = model.concrete_interchange(ehb, ehs, [0])
        rep1, out1_t = model.concrete_interchange(ehb, ehs, [1])
        _, out_comp_t = model.concrete_interchange(ehb, ehs, [0, 1])

        out0 = out0_t.numpy().copy()
        out1 = out1_t.numpy().copy()
        out_comp = out_comp_t.numpy().copy()

        if mask_offtarget_mutation:
            out0[:, 1] = pred_b[:, 1]
            out1[:, 0] = pred_b[:, 0]

        # Non-tautological dimensionally-matched E_abs (all non-oracle models live in 4-D causal space!)
        t_b = model.abstract_T(ehb)
        t_s = model.abstract_T(ehs)
        t_env0 = model.abstract_T(eh_cf0)
        t_env1 = model.abstract_T(eh_cf1)
        denom = torch.norm(t_s - t_b, dim=-1).clamp(min=1e-4)
        if mode in ("M07_UnconstrainedMLP", "M08_IIT_UnconstrainedMLP", "M09_GRU_Readout"):
            t_int0 = rep0
            t_int1 = rep1
        else:
            t_int0 = model.abstract_T(rep0)
            t_int1 = model.abstract_T(rep1)
        e_abs = 0.5 * (
            float((torch.norm(t_int0 - t_env0, dim=-1) / denom).mean().item())
            + float((torch.norm(t_int1 - t_env1, dim=-1) / denom).mean().item())
        )

        e_out = 0.5 * (
            float(np.mean(np.linalg.norm(out0 - ev["r_cf0"], axis=-1)))
            + float(np.mean(np.linalg.norm(out1 - ev["r_cf1"], axis=-1)))
        )
        e_off = 0.5 * (
            float(np.mean(np.abs(out0[:, 1] - pred_b[:, 1])))
            + float(np.mean(np.abs(out1[:, 0] - pred_b[:, 0])))
        )
        e_comp = float(np.mean(np.linalg.norm(out_comp - ev["r_comp"], axis=-1)))

    res = {
        "mode": mode,
        "privileged_oracle": (mode == "M10_OracleAbstraction"),
        "matched_cf_supervision": use_cf_supervision,
        "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "obs_mse": obs_mse,
        "E_abs": e_abs,
        "E_out": e_out,
        "E_off": e_off,
        "E_comp_novel": e_comp,
    }
    if return_state_dict:
        res["state_dict_np"] = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    return res
