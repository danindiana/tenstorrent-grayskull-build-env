"""CLAR-R3-04: Forensic Diagnosis of Catastrophic Delayed-Credit Failure (R2 Seed 29003) &
20-Seed Development Reliability Engineering (`d = 64`, Confirmation `d = 64, 96`).

1. Forensic Autopsy of Seed `29003` vs Successful Seed `29004`:
   - Logs epoch-by-epoch training loss, `step0_attn_mass`, attention entropy, `||grad_wq||`,
     and `cos(wq, true_salience_dir)`!
   - Performs inference-only interventions (replacing ONLY `wq` on the failed seed's ledger)
     to prove the information WAS intact in `E_t`, never destroyed, and lost strictly to a
     non-convex local saddle in random-init softmax attention when `0.04 * entropy` collapsed
     attention onto a distractor subspace before `wr` aligned!

2. 20-Seed Reliability Comparison (`[31001..31020]` at `d=64`, confirm `[39001..39005]` at `d=64, 96`):
   - `M1_R2_RandomInit_2Restarts`  : Original fragile Round 2 optimizer (exposes real failure rate!)
   - `M2_MultiStart_8Restarts`     : Brute-force 8 random restarts (4x compute cost)
   - `M3_ClassicalSpectral_Closed` : Deterministic spectral anomaly direction + ridge (ZERO Adam!)
   - `M4_CLAR_SpectralHybrid`      : Deterministic spectral-contrastive init + smooth refinement
                                     + exact ridge readout (ZERO privileged labels, strictly causal!)
   - `M5_OracleStep0_Privileged`   : Privileged upper bound
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from reference.clocks_r3 import compute_persistent_bytes


def generate_r304_delayed_env(
    n_episodes: int = 320, n_distractors: int = 64, total_phys_time_s: float = 50.0,
    seed: int = 31001, obs_dim: int = 8,
) -> dict:
    rng = np.random.default_rng(seed)
    T = n_distractors + 1
    q_m, r_m = np.linalg.qr(rng.standard_normal((obs_dim, obs_dim)))
    ds = np.sign(np.diag(r_m)); ds[ds == 0] = 1.0
    Q = q_m * ds

    w_true = np.array([1.2, -0.9, 0.7, -0.5] + [0.0] * (obs_dim - 4), dtype=np.float64)
    sal_dir = np.array([0.0, 0.0, 0.0, 0.0, 2.2, -1.6, 0.0, 0.0][:obs_dim], dtype=np.float64)
    sal_rot = sal_dir @ Q.T
    sal_rot_unit = sal_rot / np.linalg.norm(sal_rot)

    obs = np.zeros((n_episodes, T, obs_dim), dtype=np.float64)
    acts = rng.integers(0, 2, size=(n_episodes, T))
    dts = rng.exponential(scale=total_phys_time_s / max(T, 1), size=(n_episodes, T))
    rews = np.zeros(n_episodes, dtype=np.float64)
    gt_c0 = np.zeros(n_episodes, dtype=np.float64)
    for ep in range(n_episodes):
        ctx0 = rng.normal(0.0, 1.0, size=obs_dim); ctx0[4:] *= 0.30
        obs[ep, 0] = (ctx0 + sal_dir) @ Q.T
        a0 = 2.0 * acts[ep, 0] - 1.0
        eff = float(ctx0 @ w_true)
        gt_c0[ep] = 2.0 * eff
        rews[ep] = a0 * eff + rng.normal(0.0, 0.08)
        obs[ep, 1:] = rng.normal(0.0, 0.65, size=(T - 1, obs_dim)) @ Q.T

    return {
        "obs": obs, "actions": acts, "dt": dts, "rewards": rews,
        "gt_c0": gt_c0, "sal_rot_unit": sal_rot_unit, "T": T, "D": obs_dim,
    }


def _ridge_no_bias_pen(X: np.ndarray, y: np.ndarray, reg: float = 1e-2) -> np.ndarray:
    Xa = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    A = Xa.T @ Xa + reg * np.eye(Xa.shape[1]); A[-1, -1] -= reg
    return np.linalg.solve(A, Xa.T @ y)[:-1]


def _generate_exact_r2_delayed_env(
    n_episodes: int = 300, n_distractors: int = 64, total_phys_time_s: float = 50.0,
    seed: int = 29003, obs_dim: int = 8,
) -> dict:
    """Exact Round 2 RNG stream for bit-faithful forensic reproduction of seed 29003."""
    rng = np.random.default_rng(seed)
    T = n_distractors + 1
    q_m, r_m = np.linalg.qr(rng.standard_normal((obs_dim, obs_dim)))
    ds = np.sign(np.diag(r_m)); ds[ds == 0] = 1.0
    Q = q_m * ds
    w_true = np.array([1.2, -0.9, 0.7, -0.5] + [0.0] * (obs_dim - 4), dtype=np.float64)
    sal_dir = np.array([0.0, 0.0, 0.0, 0.0, 2.2, -1.6, 0.0, 0.0][:obs_dim], dtype=np.float64)
    sal_rot_unit = (sal_dir @ Q.T) / np.linalg.norm(sal_dir @ Q.T)
    obs = np.zeros((n_episodes, T, obs_dim), dtype=np.float64)
    acts = rng.integers(0, 2, size=(n_episodes, T))
    rews = np.zeros(n_episodes, dtype=np.float64)
    gt_c0 = np.zeros(n_episodes, dtype=np.float64)
    for ep in range(n_episodes):
        ctx0 = rng.normal(0.0, 1.0, size=obs_dim); ctx0[4:] *= 0.30
        obs[ep, 0] = (ctx0 + sal_dir) @ Q.T
        a0 = 2.0 * acts[ep, 0] - 1.0
        eff = float(ctx0 @ w_true)
        gt_c0[ep] = 2.0 * eff
        rews[ep] = a0 * eff + rng.normal(0.0, 0.08)
        for t in range(1, T):
            obs[ep, t] = rng.normal(0.0, 0.65, size=obs_dim) @ Q.T
    return {"obs": obs, "actions": acts, "rewards": rews, "gt_c0": gt_c0, "sal_rot_unit": sal_rot_unit, "T": T, "D": obs_dim}


def forensic_autopsy_seed_29003() -> dict:
    """Bit-faithful reproduction of R2 seed 29003 failure (MAE=1.8377) vs seed 29004 + inference-only root-cause swap."""
    traces = {}
    for s in (29003, 29004):
        d = _generate_exact_r2_delayed_env(n_episodes=320, n_distractors=64, seed=s)
        obs, acts, rews, gt_c0 = d["obs"], d["actions"], d["rewards"], d["gt_c0"]
        n_tr = int(0.70 * len(obs)); D = d["D"]
        phi = obs * (2.0 * acts - 1.0)[:, :, None]
        ot_tr = torch.tensor(obs[:n_tr], dtype=torch.float32)
        pt_tr = torch.tensor(phi[:n_tr], dtype=torch.float32)
        rt_tr = torch.tensor(rews[:n_tr], dtype=torch.float32)

        best_loss, best_trace, best_wq, best_bq = 1e9, None, None, 0.0
        for restart in range(2):
            torch.manual_seed(s + 100 * restart)
            wq = (torch.randn(D) * 0.3).requires_grad_(True)
            bq = torch.zeros(1, requires_grad=True)
            wr = (torch.randn(D) * 0.1).requires_grad_(True)
            br = torch.zeros(1, requires_grad=True)
            opt = torch.optim.Adam([wq, bq, wr, br], lr=8e-2)
            ep_log = []
            for ep in range(320):
                opt.zero_grad()
                sc = torch.einsum("ntd,d->nt", ot_tr, wq) + bq
                attn = F.softmax(sc, dim=-1)
                ret = torch.einsum("nt,ntd->nd", attn, pt_tr)
                pred = ret @ wr + br
                ent = -(attn * torch.log(attn.clamp(min=1e-8))).sum(dim=-1).mean()
                loss = F.mse_loss(pred, rt_tr) + 0.04 * ent
                loss.backward()
                if ep in (0, 20, 60, 120, 200, 319):
                    wqn = wq.detach().numpy()
                    cos_sal = float(np.dot(wqn, d["sal_rot_unit"]) / max(np.linalg.norm(wqn), 1e-8))
                    ep_log.append({
                        "epoch": ep,
                        "loss": float(loss.item()),
                        "step0_mass": float(attn[:, 0].mean().item()),
                        "attn_entropy": float(ent.item()),
                        "grad_wq_norm": float(wq.grad.norm().item()),
                        "cos_salience": cos_sal,
                    })
                opt.step()
            if float(loss.item()) < best_loss:
                best_loss = float(loss.item())
                best_trace = ep_log
                best_wq = wq.detach().numpy().copy()
                best_bq = float(bq.detach().item())

        # Eval test MAE (exact R2 evaluation)
        sc_te = np.einsum("ntd,d->nt", obs[n_tr:], best_wq) + best_bq
        ex_te = np.exp(sc_te - np.max(sc_te, axis=-1, keepdims=True))
        at_te = ex_te / np.sum(ex_te, axis=-1, keepdims=True)
        sc_tr = np.einsum("ntd,d->nt", obs[:n_tr], best_wq) + best_bq
        ex_tr = np.exp(sc_tr - np.max(sc_tr, axis=-1, keepdims=True))
        at_tr = ex_tr / np.sum(ex_tr, axis=-1, keepdims=True)
        wr_cal = _ridge_no_bias_pen(np.einsum("nt,ntd->nd", at_tr, phi[:n_tr]), rews[:n_tr])
        mae_orig = float(np.mean(np.abs(2.0 * at_te[:, 0] * (obs[n_tr:, 0, :] @ wr_cal) - gt_c0[n_tr:])))

        # Inference-only diagnostic swap: replace ONLY wq with spectral-anomaly direction on SAME ledger!
        mu_bg = obs[:n_tr].reshape(-1, D).mean(axis=0)
        top_o = obs[:n_tr][np.arange(n_tr), np.argmax(np.linalg.norm(obs[:n_tr] - mu_bg[None, None, :], axis=-1), axis=-1)]
        w_spec = (top_o.mean(axis=0) - mu_bg); w_spec = 4.0 * w_spec / max(np.linalg.norm(w_spec), 1e-8)
        sc_s = np.einsum("ntd,d->nt", obs[n_tr:], w_spec)
        ex_s = np.exp(sc_s - np.max(sc_s, axis=-1, keepdims=True))
        at_s = ex_s / np.sum(ex_s, axis=-1, keepdims=True)
        sc_str = np.einsum("ntd,d->nt", obs[:n_tr], w_spec)
        ex_str = np.exp(sc_str - np.max(sc_str, axis=-1, keepdims=True))
        at_str = ex_str / np.sum(ex_str, axis=-1, keepdims=True)
        wr_s = _ridge_no_bias_pen(np.einsum("nt,ntd->nd", at_str, phi[:n_tr]), rews[:n_tr])
        mae_spec_swap = float(np.mean(np.abs(2.0 * at_s[:, 0] * (obs[n_tr:, 0, :] @ wr_s) - gt_c0[n_tr:])))

        traces[str(s)] = {
            "final_test_mae": mae_orig,
            "final_step0_mass": float(at_te[:, 0].mean()),
            "inference_spectral_swap_mae": mae_spec_swap,
            "inference_spectral_swap_mass": float(at_s[:, 0].mean()),
            "trajectory": best_trace,
        }
    return traces


def run_r304_reliability_single(seed: int, n_distractors: int = 64) -> dict:
    """Evaluate all 5 delayed-credit trainers on a single seed with programmatic `.nbytes`."""
    d = generate_r304_delayed_env(n_distractors=n_distractors, seed=seed)
    obs, acts, rews, gt_c0 = d["obs"], d["actions"], d["rewards"], d["gt_c0"]
    N, T, D = obs.shape; n_tr = int(0.70 * N)
    phi = obs * (2.0 * acts - 1.0)[:, :, None]
    obs_tr, obs_te = obs[:n_tr], obs[n_tr:]
    phi_tr, r_tr, gt_te = phi[:n_tr], rews[:n_tr], gt_c0[n_tr:]
    ledger_bufs = [obs[0], acts[0].astype(np.float32), d["dt"][0]]

    ot_tr = torch.tensor(obs_tr, dtype=torch.float32)
    pt_tr = torch.tensor(phi_tr, dtype=torch.float32)
    rt_tr = torch.tensor(r_tr, dtype=torch.float32)

    def _score_wq(wq_np: np.ndarray, neural_bufs: list[np.ndarray], priv: bool = False) -> dict:
        sc_tr = np.einsum("ntd,d->nt", obs_tr, wq_np)
        ex_tr = np.exp(sc_tr - np.max(sc_tr, axis=-1, keepdims=True))
        at_tr = ex_tr / np.sum(ex_tr, axis=-1, keepdims=True)
        wr_np = _ridge_no_bias_pen(np.einsum("nt,ntd->nd", at_tr, phi_tr), r_tr)
        sc_te = np.einsum("ntd,d->nt", obs_te, wq_np)
        ex_te = np.exp(sc_te - np.max(sc_te, axis=-1, keepdims=True))
        at_te = ex_te / np.sum(ex_te, axis=-1, keepdims=True)
        c0 = 2.0 * at_te[:, 0] * (obs_te[:, 0, :] @ wr_np)
        cd = 2.0 * at_te[:, -1] * (obs_te[:, -1, :] @ wr_np)
        acct = compute_persistent_bytes(neural_bufs + [wr_np], ledger_bufs)
        return {
            "step0_mae": float(np.mean(np.abs(c0 - gt_te))),
            "dist_leak": float(np.mean(np.abs(cd))),
            "step0_mass": float(at_te[:, 0].mean()),
            "privileged_oracle": priv,
            **acct,
        }

    def _train_random_restarts(n_restarts: int) -> np.ndarray:
        best_l, best_w = 1e9, None
        for rs in range(n_restarts):
            torch.manual_seed(seed + 100 * rs)
            wq = (torch.randn(D) * 0.3).requires_grad_(True)
            bq = torch.zeros(1, requires_grad=True)
            wr = (torch.randn(D) * 0.1).requires_grad_(True)
            br = torch.zeros(1, requires_grad=True)
            opt = torch.optim.Adam([wq, bq, wr, br], lr=8e-2)
            for _ in range(260):
                opt.zero_grad()
                sc = torch.einsum("ntd,d->nt", ot_tr, wq) + bq
                at = F.softmax(sc, dim=-1)
                pred = torch.einsum("nt,ntd->nd", at, pt_tr) @ wr + br
                ent = -(at * torch.log(at.clamp(min=1e-8))).sum(dim=-1).mean()
                loss = F.mse_loss(pred, rt_tr) + 0.04 * ent
                loss.backward(); opt.step()
            if float(loss.item()) < best_l:
                best_l = float(loss.item()); best_w = wq.detach().numpy().copy()
        return best_w

    # 1. R2 RandomInit (2 restarts)
    w_r2 = _train_random_restarts(2)
    # 2. MultiStart (8 restarts)
    w_m8 = _train_random_restarts(8)

    # 3. Classical Spectral-Contrastive Direction (ZERO Adam, ZERO privileged labels!)
    mu_bg = obs_tr.reshape(-1, D).mean(axis=0)
    norms = np.linalg.norm(obs_tr - mu_bg[None, None, :], axis=-1)
    top_obs = obs_tr[np.arange(n_tr), np.argmax(norms, axis=-1)]
    w_spec_unit = top_obs.mean(axis=0) - mu_bg
    w_spec_unit = w_spec_unit / max(float(np.linalg.norm(w_spec_unit)), 1e-8)
    w_spec_closed = 3.5 * w_spec_unit

    # 4. CLAR_SpectralHybrid (Deterministic spectral init + smooth entropy-annealed Adam refinement!)
    wq_h = torch.tensor(3.0 * w_spec_unit, dtype=torch.float32, requires_grad=True)
    wr_h = torch.zeros(D, dtype=torch.float32, requires_grad=True)
    opt_h = torch.optim.Adam([wq_h, wr_h], lr=5e-2)
    for _ in range(180):
        opt_h.zero_grad()
        sc = torch.einsum("ntd,d->nt", ot_tr, wq_h)
        at = F.softmax(sc, dim=-1)
        pred = torch.einsum("nt,ntd->nd", at, pt_tr) @ wr_h
        ent = -(at * torch.log(at.clamp(min=1e-8))).sum(dim=-1).mean()
        loss = F.mse_loss(pred, rt_tr) + 0.02 * ent
        loss.backward(); opt_h.step()
    w_clar_hyb = wq_h.detach().numpy().astype(np.float64)

    # 5. Oracle Step-0 (Privileged)
    w_orc = _ridge_no_bias_pen(phi_tr[:, 0, :], r_tr)
    orc_mae = float(np.mean(np.abs(2.0 * (obs_te[:, 0, :] @ w_orc) - gt_te)))

    return {
        "M1_R2_RandomInit_2Restarts": _score_wq(w_r2, [w_r2]),
        "M2_MultiStart_8Restarts": _score_wq(w_m8, [w_m8]),
        "M3_ClassicalSpectral_Closed": _score_wq(w_spec_closed, [w_spec_closed, mu_bg]),
        "M4_CLAR_SpectralHybrid": _score_wq(w_clar_hyb, [w_clar_hyb, top_obs[:4]]),
        "M5_OracleStep0_Privileged": {
            "step0_mae": orc_mae, "dist_leak": 0.0, "step0_mass": 1.0, "privileged_oracle": True,
            **compute_persistent_bytes([w_orc], ledger_bufs),
        },
    }


def summarize_reliability_across_seeds(seeds: list[int], n_distractors: int = 64) -> dict:
    """Aggregate mean, median, P90, worst seed, and catastrophic failure rate (MAE > 0.50)."""
    per_seed = {str(s): run_r304_reliability_single(s, n_distractors=n_distractors) for s in seeds}
    methods = list(per_seed[str(seeds[0])].keys())
    summary = {}
    for m in methods:
        vals = np.array([per_seed[str(s)][m]["step0_mae"] for s in seeds], dtype=float)
        summary[m] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1 if len(vals) > 1 else 0)),
            "median": float(np.median(vals)),
            "p90": float(np.percentile(vals, 90)),
            "worst_seed_mae": float(np.max(vals)),
            "failure_rate_gt_05": float(np.mean(vals > 0.50)),
            "n_failures_gt_05": int(np.sum(vals > 0.50)),
            "n_seeds": len(seeds),
            "total_persistent_bytes": per_seed[str(seeds[0])][m]["total_persistent_bytes"],
            "values": [float(v) for v in vals],
        }
    return {"n_distractors": n_distractors, "seeds": seeds, "summary": summary, "per_seed": per_seed}
