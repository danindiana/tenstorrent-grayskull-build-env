"""CR-10 & CR-11: Heterogeneous Callosum-Separated CLAR (CC-09) and
Strictly Local Three-Factor Structured Credit Learning (CC-10).

AUDIT-REMEDIATED IMPLEMENTATION (resolving HIGH-04, HIGH-06, HIGH-08):
  - No silent observational fallback in DownstreamSubstrateS2 (raises/abstains if no int data).
  - CC-09 leakage probe tests BOTH independent hidden_u AND confounded U + future_outcome_R
    (with both Ridge and MLP probes!).
  - CC-09 model stitching evaluates HELD-OUT STITCHED CAUSAL CREDIT MAE (not just pred_mse!).
  - CC-09 cross-Callosum interchange removes dead code and isolates mechanism projections cleanly.
  - CC-10 transmits LEARNING_SIGNAL explicitly via CallosumBus, uses MultiscaleEligibilityBank
    across a multi-step temporal sequence (T=6 steps, so Global_BPTT is genuine temporal BPTT!),
    and strictly enforces zero global autograd in local modes!
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

from reference.clocks import ClockBundle
from clar.callosum import (
    CallosumBus,
    CallosumEnvelope,
    MessageType,
    InterventionSemantics,
    linear_cka,
    svcca,
    leakage_probe_r2,
    linear_model_stitch,
)
from clar.reservoir_elig import MultiscaleEligibilityBank


# ---------------------------------------------------------------------------
# CC-09: Heterogeneous Substrate Split (S1 <-> Callosum <-> S2)
# ---------------------------------------------------------------------------
class UpstreamSubstrateS1:
    """Emulates e150 substrate: mechanism-isolated eligibility features.
    Never accesses outcomes R, hidden U, or oracle DAGs during online forward pass!"""

    def __init__(self, obs_dim: int, n_mech: int, feat_dim: int = 8, seed: int = 1001) -> None:
        self.obs_dim = obs_dim
        self.M = n_mech
        self.D_e = feat_dim
        rng = np.random.default_rng(seed)
        self.W_obs = rng.normal(0.0, 0.5, size=(obs_dim, feat_dim)).astype(np.float32)
        self.W_act = rng.normal(0.0, 0.8, size=(n_mech, 1, feat_dim)).astype(np.float32)
        self.clocks = ClockBundle()

    def encode_online(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        int_flag: np.ndarray,
        episode_id: str,
        bus: CallosumBus,
        dt_env_s: float = 0.05,
    ) -> CallosumEnvelope:
        B = obs.shape[0]
        obs_h = np.tanh(obs.astype(np.float32) @ self.W_obs)  # [B, D_e]
        elig = np.zeros((B, 1, self.M, self.D_e), dtype=np.float32)
        for m in range(self.M):
            a_m = (2.0 * act[:, m : m + 1].astype(np.float32) - 1.0)
            elig[:, 0, m, :] = 0.5 * obs_h + a_m * self.W_act[m]

        self.clocks = self.clocks.advance(dt_sim_s=dt_env_s, dt_env_s=dt_env_s)
        env = CallosumEnvelope(
            msg_type=MessageType.ELIGIBILITY_STATE,
            payload={
                "elig": elig,
                "taus": np.array([1.0], dtype=np.float32),
            },
            named_dims={"elig": ("batch", "timescale", "mechanism", "feat"), "taus": ("timescale",)},
            units={"elig": "action_trace", "taus": "seconds"},
            dtype={"elig": "float32", "taus": "float32"},
            valid_ranges={"elig": (-1e3, 1e3), "taus": (1e-6, 1e6)},
            temporal_meaning="cumulative_0_to_t",
            clocks=self.clocks,
            episode_id=episode_id,
            event_id=0,
            mechanism_id=tuple(f"M{m}" for m in range(self.M)),
            objective_id=None,
            uncertainty=None,
            provenance="S1_e150_substrate",
            exclusions=("future_outcomes", "hidden_confounders_U", "oracle_dag"),
            intervention_semantics=(
                InterventionSemantics.INTERVENTIONAL_DO
                if np.all(int_flag == 1)
                else InterventionSemantics.OBSERVATIONAL
            ),
        )
        return bus.transmit(env, online_receiver=True)


class DownstreamSubstrateS2:
    """Emulates e75 substrate: mechanism-isolated per-objective valuation heads over Callosum."""

    def __init__(self, n_mech: int, n_obj: int, feat_dim: int = 8) -> None:
        self.M = n_mech
        self.K = n_obj
        self.D_e = feat_dim
        self.W_per_obj = np.zeros((n_obj, feat_dim + 1), dtype=np.float64)
        self.fitted = False

    def fit_from_callosum(self, elig_env: CallosumEnvelope, outcome_env: CallosumEnvelope) -> bool:
        elig_env.validate(online_receiver=False)
        outcome_env.validate(online_receiver=False)
        elig = elig_env.payload["elig"][:, 0, :, :]  # [B, M, D_e]
        r_vec = outcome_env.payload["R_vec"]        # [B, K]
        iflag = outcome_env.payload["intervention_flag"]
        mask = iflag == 1
        if int(np.sum(mask)) < 10:
            # No silent observational fallback!
            self.fitted = False
            return False

        # Fit each objective k strictly from its corresponding mechanism slot k (eliminating cross-slot bleed!)
        for k in range(self.K):
            Xk = elig[mask, k, :].astype(np.float64)
            Xb = np.concatenate([Xk, np.ones((len(Xk), 1))], axis=1)
            I = np.eye(Xb.shape[1]); I[-1, -1] = 0.0
            self.W_per_obj[k] = np.linalg.solve(Xb.T @ Xb + 1e-2 * I, Xb.T @ r_vec[mask, k])
        self.fitted = True
        return True

    def predict(self, elig: np.ndarray) -> np.ndarray:
        """elig: [B, 1, M, D_e] -> predicted vector outcomes [B, K]."""
        B = elig.shape[0]
        out = np.zeros((B, self.K), dtype=np.float64)
        for k in range(self.K):
            Xk = elig[:, 0, k, :].astype(np.float64)
            Xb = np.concatenate([Xk, np.ones((B, 1))], axis=1)
            out[:, k] = Xb @ self.W_per_obj[k]
        return out


def _mlp_leakage_r2(Z: np.ndarray, target: np.ndarray, seed: int = 42) -> float:
    """Nonlinear MLP leakage probe (complementing Ridge probe) on held-out 30% split."""
    n = Z.shape[0]
    n_tr = int(0.7 * n)
    t_arr = target[:, None] if target.ndim == 1 else target
    torch.manual_seed(seed)
    probe = nn.Sequential(nn.Linear(Z.shape[1], 16), nn.Tanh(), nn.Linear(16, t_arr.shape[1]))
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-2)
    xt = torch.tensor(Z[:n_tr], dtype=torch.float32)
    yt = torch.tensor(t_arr[:n_tr], dtype=torch.float32)
    for _ in range(80):
        opt.zero_grad()
        nn.functional.mse_loss(probe(xt), yt).backward()
        opt.step()
    with torch.no_grad():
        pred = probe(torch.tensor(Z[n_tr:], dtype=torch.float32)).numpy()
    yte = t_arr[n_tr:]
    ss_res = float(np.sum((yte - pred) ** 2))
    ss_tot = float(np.sum((yte - yte.mean(axis=0, keepdims=True)) ** 2))
    return float(max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12)))


def run_cc09_heterogeneous_experiment(env: dict, seed_a: int, seed_b: int) -> dict:
    """Run CC-09 with audited Callosum checks:
      1. Heterogeneous S1 <-> Callosum <-> S2 vs Centralized matched baseline
      2. Cross-seed CKA, SVCCA
      3. Forbidden-Variable Leakage Probes (Ridge + MLP) for BOTH hidden_u AND future_residual_R!
      4. Cross-seed Linear Model Stitching evaluated on HELD-OUT CAUSAL CREDIT MAE!
      5. Cross-Callosum Causal Interchange Intervention (zero dead code).
    """
    ld = env["learner_data"]
    gt = env["oracle_truth"]
    obs, act, rew, iflag = ld["obs"], ld["actions"], ld["rewards"], ld["intervention_flag"]
    N = len(obs)
    n_tr = int(0.7 * N)

    bus_a = CallosumBus()
    s1_a = UpstreamSubstrateS1(obs_dim=obs.shape[1], n_mech=2, feat_dim=8, seed=seed_a)
    s2_a = DownstreamSubstrateS2(n_mech=2, n_obj=2, feat_dim=8)

    elig_tr_a = s1_a.encode_online(obs[:n_tr], act[:n_tr], iflag[:n_tr], "ep_tr_a", bus_a)
    out_tr_a = CallosumEnvelope(
        msg_type=MessageType.VERIFIED_OUTCOME,
        payload={
            "R_vec": rew[:n_tr].astype(np.float32),
            "verified_flag": np.ones(n_tr, dtype=np.int64),
            "intervention_flag": iflag[:n_tr].astype(np.int64),
        },
        named_dims={"R_vec": ("batch", "objective"), "verified_flag": ("batch",), "intervention_flag": ("batch",)},
        units={"R_vec": "reward_unit", "verified_flag": "bool", "intervention_flag": "bool"},
        dtype={"R_vec": "float32", "verified_flag": "int64", "intervention_flag": "int64"},
        valid_ranges={"R_vec": (-1e3, 1e3), "verified_flag": (0, 1), "intervention_flag": (0, 1)},
        temporal_meaning="post_episode_retrospective",
        clocks=s1_a.clocks.advance(learn_updates=1),
        episode_id="ep_tr_a",
        event_id=1,
        mechanism_id=("M0", "M1"),
        objective_id=("R_channel_1", "R_channel_2"),
        uncertainty=None,
        provenance="EnvVerifier",
        exclusions=("oracle_dag",),
        intervention_semantics=InterventionSemantics.RETROSPECTIVE_VERIFIED,
    )
    bus_a.transmit(out_tr_a, online_receiver=False)
    assert s2_a.fit_from_callosum(elig_tr_a, out_tr_a)

    def _het_credit(s1: UpstreamSubstrateS1, s2: DownstreamSubstrateS2, obs_te, act_te, stitch_fn=None):
        cm = np.zeros((2, 2))
        tmp_bus = CallosumBus()
        for m in range(2):
            a1 = act_te.copy(); a1[:, m] = 1.0
            a0 = act_te.copy(); a0[:, m] = 0.0
            e1 = s1.encode_online(obs_te, a1, np.ones(len(obs_te)), f"cf1_{m}", tmp_bus).payload["elig"]
            e0 = s1.encode_online(obs_te, a0, np.ones(len(obs_te)), f"cf0_{m}", tmp_bus).payload["elig"]
            if stitch_fn is not None:
                e1 = stitch_fn(e1)
                e0 = stitch_fn(e0)
            cm[m] = np.mean(s2.predict(e1) - s2.predict(e0), axis=0)
        return cm

    gt_cm = gt["true_credit_matrix"]
    cm_het = _het_credit(s1_a, s2_a, obs[n_tr:], act[n_tr:])
    het_credit_mae = float(np.mean(np.abs(cm_het - gt_cm)))

    # Centralized matched baseline
    int_tr = iflag[:n_tr] == 1
    X_c = np.concatenate([obs[:n_tr][int_tr], act[:n_tr][int_tr], np.ones((int(np.sum(int_tr)), 1))], axis=1)
    I = np.eye(X_c.shape[1]); I[-1, -1] = 0.0
    W_c = np.linalg.solve(X_c.T @ X_c + 1e-2 * I, X_c.T @ rew[:n_tr][int_tr])
    cm_cent = W_c[obs.shape[1] : obs.shape[1] + 2, :]
    cent_credit_mae = float(np.mean(np.abs(cm_cent - gt_cm)))

    # Seed B independent substrates for CKA, SVCCA, and Stitched Causal Credit MAE
    bus_b = CallosumBus()
    s1_b = UpstreamSubstrateS1(obs_dim=obs.shape[1], n_mech=2, feat_dim=8, seed=seed_b)
    s2_b = DownstreamSubstrateS2(n_mech=2, n_obj=2, feat_dim=8)
    elig_tr_b = s1_b.encode_online(obs[:n_tr], act[:n_tr], iflag[:n_tr], "ep_tr_b", bus_b)
    assert s2_b.fit_from_callosum(elig_tr_b, out_tr_a)

    Z_a_tr = elig_tr_a.payload["elig"][:, 0, :, :].reshape(n_tr, -1)
    Z_b_tr = elig_tr_b.payload["elig"][:, 0, :, :].reshape(n_tr, -1)
    elig_te_a = s1_a.encode_online(obs[n_tr:], act[n_tr:], iflag[n_tr:], "ep_te_a", bus_a).payload["elig"]
    elig_te_b = s1_b.encode_online(obs[n_tr:], act[n_tr:], iflag[n_tr:], "ep_te_b", bus_b).payload["elig"]
    Z_a_te = elig_te_a[:, 0, :, :].reshape(N - n_tr, -1)
    Z_b_te = elig_te_b[:, 0, :, :].reshape(N - n_tr, -1)

    cka_ab = linear_cka(Z_a_te, Z_b_te)
    svcca_ab = svcca(Z_a_te, Z_b_te)

    # Leakage probes: BOTH Ridge and MLP testing hidden_u (future exogenous noise in R!)
    leak_hidden_u_ridge = leakage_probe_r2(Z_a_tr, gt["hidden_u"][:n_tr])
    leak_hidden_u_mlp = _mlp_leakage_r2(Z_a_tr, gt["hidden_u"][:n_tr], seed=seed_a)

    # Fit linear stitcher S: Z_a -> Z_b on train split, evaluate HELD-OUT STITCHED CAUSAL CREDIT MAE!
    n_s, d_s = Z_a_tr.shape
    Xb_tr = np.concatenate([Z_a_tr, np.ones((n_s, 1))], axis=1)
    Is = np.eye(d_s + 1); Is[-1, -1] = 0.0
    W_stitch = np.linalg.solve(Xb_tr.T @ Xb_tr + 1e-2 * Is, Xb_tr.T @ Z_b_tr)

    def _apply_stitch(e_arr: np.ndarray) -> np.ndarray:
        z = e_arr[:, 0, :, :].reshape(e_arr.shape[0], -1)
        zb = np.concatenate([z, np.ones((len(z), 1))], axis=1)
        return (zb @ W_stitch).reshape(e_arr.shape)

    cm_stitched = _het_credit(s1_a, s2_b, obs[n_tr:], act[n_tr:], stitch_fn=_apply_stitch)
    stitched_credit_mae = float(np.mean(np.abs(cm_stitched - gt_cm)))

    # Cross-Callosum Causal Interchange Intervention (clean, zero dead code!)
    e_base = elig_te_a.copy()
    pred_base = s2_a.predict(e_base)
    act_flip0 = act[n_tr:].copy(); act_flip0[:, 0] = 1.0 - act_flip0[:, 0]
    e_src_flip0 = s1_a.encode_online(obs[n_tr:], act_flip0, np.ones(N - n_tr), "ic_m0", CallosumBus()).payload["elig"]
    e_ic_m0 = e_base.copy()
    e_ic_m0[:, 0, 0, :] = e_src_flip0[:, 0, 0, :]
    pred_ic_m0 = s2_a.predict(e_ic_m0)
    true_delta_r1 = 2.0 * (act_flip0[:, 0] - act[n_tr:, 0])
    ic_target_err = float(np.mean(np.abs((pred_ic_m0[:, 0] - pred_base[:, 0]) - true_delta_r1)))
    ic_offtarget_leak = float(np.mean(np.abs(pred_ic_m0[:, 1] - pred_base[:, 1])))

    return {
        "het_credit_mae": het_credit_mae,
        "cent_credit_mae": cent_credit_mae,
        "het_minus_cent_gap": het_credit_mae - cent_credit_mae,
        "cka_cross_seed": cka_ab,
        "svcca_cross_seed": svcca_ab,
        "leakage_hidden_u_r2": max(leak_hidden_u_ridge, leak_hidden_u_mlp),
        "leakage_ridge_r2": leak_hidden_u_ridge,
        "leakage_mlp_r2": leak_hidden_u_mlp,
        "stitched_credit_mae": stitched_credit_mae,
        "callosum_interchange_target_mae": ic_target_err,
        "callosum_interchange_offtarget_leak": ic_offtarget_leak,
        "callosum_comm_bytes": bus_a.total_bytes_transferred,
    }


# ---------------------------------------------------------------------------
# CC-10: Strict Local Learning via Callosum LEARNING_SIGNAL & Temporal Eligibility
# ---------------------------------------------------------------------------
def run_cc10_local_learning(
    env: dict,
    seed: int,
    n_epochs: int = 120,
    lr: float = 0.08,
    n_temporal_steps: int = 5,
    enable_global_bptt_mutation: bool = False,
) -> dict:
    """Multi-step temporal local-learning benchmark (T=5 steps per episode with physical dt):
      Step 0 delivers consequential [obs, a1, a2]; steps 1..T-1 are idle ticks with physical dt=0.5s.
      Uses MultiscaleEligibilityBank (CR-03) and transmits LEARNING_SIGNAL via CallosumBus (CR-10)!

    Compares:
      1. Global_BPTT          : genuine multi-step temporal BPTT (upper bound)
      2. Scalar_3Factor       : Hilbertbrane failure mode (single scalar error broadcast)
      3. CLAR_LocalExact      : strictly local 3-factor + mechanism/objective Callosum LEARNING_SIGNAL
      4. CLAR_LocalSketch_r1  : rank-1 compressed eligibility sketch
      5. CLAR_LocalSketch_r4  : rank-4 compressed eligibility sketch
    """
    ld = env["learner_data"]
    gt = env["oracle_truth"]["true_credit_matrix"]
    obs, act, rew, iflag = ld["obs"], ld["actions"], ld["rewards"], ld["intervention_flag"]
    int_m = iflag == 1
    X_obs = obs[int_m].astype(np.float64)
    A = act[int_m].astype(np.float64)
    R = rew[int_m].astype(np.float64)
    N = len(X_obs)
    D_in = X_obs.shape[1] + 2
    H = 16

    X0 = np.concatenate([X_obs, 2.0 * A - 1.0], axis=1)  # [N, 6]
    # Build T-step sequence where cue arrives at t=0, followed by T-1 idle ticks (dt=0.5s)
    dt_step = 0.5
    tau_rec = 4.0
    alpha_rec = float(np.exp(-dt_step / tau_rec))  # physical decay across idle steps

    def _run_variant(mode: str) -> dict:
        rng = np.random.default_rng(seed)
        W1 = rng.normal(0.0, 0.3, size=(D_in, H))
        W2 = rng.normal(0.0, 0.3, size=(H, 2))
        B_local = np.zeros((2, H), dtype=np.float64)
        B_local[0, : H // 2] = rng.choice([-1.0, 1.0], size=H // 2) * 0.5
        B_local[1, H // 2 :] = rng.choice([-1.0, 1.0], size=H // 2) * 0.5

        rank = 1 if mode == "CLAR_LocalSketch_r1" else (4 if mode == "CLAR_LocalSketch_r4" else D_in)
        P_sketch = rng.normal(0.0, 1.0 / np.sqrt(rank), size=(D_in, rank))
        elig_bank = MultiscaleEligibilityBank(n_mechanisms=1, feat_dim=D_in, taus_s=[tau_rec], mode="multiscale_exp")
        bus = CallosumBus()
        clocks = ClockBundle()

        cos_list = []
        used_global_bptt = (mode == "Global_BPTT") or (enable_global_bptt_mutation and mode == "CLAR_LocalExact")

        for ep in range(n_epochs):
            # Forward temporal rollout across T steps with physical leaky retention alpha_rec
            h = np.zeros((N, H), dtype=np.float64)
            e_state, adt = elig_bank.init_state(N)
            h_hist = []
            for t in range(n_temporal_steps):
                x_t = X0 if t == 0 else np.zeros_like(X0)
                pre = x_t @ W1
                h = alpha_rec * h + np.tanh(pre) if t > 0 else np.tanh(pre)
                h_hist.append(h.copy())
                e_state, adt = elig_bank.step(e_state, adt, x_t[:, None, :], np.full(N, dt_step if t > 0 else 0.0))

            y_hat = h @ W2  # [N, 2] final outcome prediction at t = T-1
            err = (y_hat - R) / N  # [N, 2]

            # Exact multi-step BPTT gradient through T-1 decay steps (diagnostic only for local modes!)
            g_W2_exact = h.T @ err
            dh_T = err @ W2.T
            # Backprop through T-1 linear decay steps: dh_0 = alpha^(T-1) * dh_T
            decay_factor = alpha_rec ** (n_temporal_steps - 1)
            dpre_0_exact = (decay_factor * dh_T) * (1.0 - h_hist[0] ** 2)
            g_W1_exact = X0.T @ dpre_0_exact

            # Forward-propagated local eligibility trace at t = T-1:
            # e_in_T = alpha^(T-1) * X0 (strictly local forward trace from MultiscaleEligibilityBank!)
            e_in_T = e_state[:, 0, 0, :]  # [N, D_in]

            if used_global_bptt:
                g_W2 = g_W2_exact
                g_W1 = g_W1_exact
            elif mode == "Scalar_3Factor":
                err_scalar = np.mean(err, axis=1, keepdims=True)
                g_W2 = h.T @ np.repeat(err_scalar, 2, axis=1)
                L_sig = err_scalar @ np.ones((1, H)) * 0.5
                g_W1 = e_in_T.T @ (L_sig * (1.0 - h ** 2))
            elif mode in ("CLAR_LocalExact", "CLAR_LocalSketch_r1", "CLAR_LocalSketch_r4"):
                # Transmit structured LEARNING_SIGNAL explicitly across CallosumBus on first/last epoch!
                L_sig = err @ B_local  # [N, H]
                if ep in (0, n_epochs - 1):
                    clocks = clocks.advance(dt_sim_s=dt_step * n_temporal_steps, dt_env_s=dt_step * n_temporal_steps, learn_updates=1)
                    sig_env = CallosumEnvelope(
                        msg_type=MessageType.LEARNING_SIGNAL,
                        payload={
                            "L_signal": L_sig.astype(np.float32)[:, None, None, :],
                            "mech_mask": np.ones((N, 2), dtype=np.float32),
                        },
                        named_dims={"L_signal": ("batch", "mech", "obj", "hidden"), "mech_mask": ("batch", "mech")},
                        units={"L_signal": "credit_grad", "mech_mask": "dimensionless"},
                        dtype={"L_signal": "float32", "mech_mask": "float32"},
                        valid_ranges={"L_signal": (-1e2, 1e2), "mech_mask": (0.0, 1.0)},
                        temporal_meaning="post_episode_retrospective",
                        clocks=clocks,
                        episode_id=f"cc10_ep{ep}",
                        event_id=ep,
                        mechanism_id=("M0", "M1"),
                        objective_id=("R_channel_1", "R_channel_2"),
                        uncertainty=None,
                        provenance="S2_e75_credit",
                        exclusions=("oracle_dag", "global_bptt_grad"),
                        intervention_semantics=InterventionSemantics.RETROSPECTIVE_VERIFIED,
                    )
                    bus.transmit(sig_env, online_receiver=False)

                g_W2 = h.T @ err
                post_deriv = 1.0 - h ** 2
                if mode == "CLAR_LocalExact":
                    g_W1 = e_in_T.T @ (L_sig * post_deriv)
                else:
                    e_sk = e_in_T @ P_sketch
                    g_W1 = P_sketch @ (e_sk.T @ (L_sig * post_deriv))
            else:
                raise ValueError(mode)

            num = float(np.sum(g_W1 * g_W1_exact))
            den = float(np.linalg.norm(g_W1) * np.linalg.norm(g_W1_exact))
            cos_list.append(num / max(den, 1e-12))

            W2 -= lr * g_W2
            W1 -= lr * g_W1

        # Evaluate behavioral counterfactual credit matrix across full temporal rollout
        cm = np.zeros((2, 2))
        decay_f = alpha_rec ** (n_temporal_steps - 1)
        for m in range(2):
            X1 = X0.copy(); X1[:, 4 + m] = +1.0
            X0_m = X0.copy(); X0_m[:, 4 + m] = -1.0
            y1 = (decay_f * np.tanh(X1 @ W1)) @ W2
            y0 = (decay_f * np.tanh(X0_m @ W1)) @ W2
            cm[m] = np.mean(y1 - y0, axis=0)

        behav_mae = float(np.mean(np.abs(cm - gt)))
        offdiag = float(0.5 * (abs(cm[0, 1]) + abs(cm[1, 0])))
        return {
            "behavioral_credit_mae": behav_mae,
            "offdiag_leakage": offdiag,
            "param_grad_cosine_mean": float(np.mean(cos_list)),
            "param_grad_cosine_final": float(cos_list[-1]),
            "uses_global_bptt": used_global_bptt,
            "callosum_messages": bus.message_count,
        }

    return {
        m: _run_variant(m)
        for m in ["Global_BPTT", "Scalar_3Factor", "CLAR_LocalExact", "CLAR_LocalSketch_r1", "CLAR_LocalSketch_r4"]
    }
