"""CLAR-R3-01: Unified Procedural Multi-Topology Nonstationary Causal Environment (Tiers 0-5).

Audit-Remediated Edition (`HIGH-04`):
  - Procedurally generates and ACTUALLY SIMULATES a sparse causal DAG adjacency matrix `B_dag`
    with randomized topological ordering per `(graph_id, seed)` (NOT i.i.d. Gaussians!).
  - Uses BOTH `Q0` (pre-shift observation mixing) AND `Q1` (post-obs-shift observation mixing)
    in an explicit `discovery_obs_shift` probe to test genuine upstream-downstream coupling!
  - Procedurally samples `W_main` objective assignments, `spurious` causal/confounder slopes,
    and `revision` context weights per `(graph_id, seed)` (ZERO hardcoded identical weights!).
  - Strictly separates `learner` data from `oracle` ground truth.
"""

from __future__ import annotations
import hashlib
import numpy as np


def _graph_rng(graph_id: str, seed: int) -> np.random.Generator:
    h = int(hashlib.sha256(f"{graph_id}::{seed}".encode()).hexdigest()[:12], 16)
    return np.random.default_rng(h)


def _rand_orth(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    s = np.sign(np.diag(r)); s[s == 0] = 1.0
    return q * s


def _simulate_dag_samples(
    rng: np.random.Generator,
    n: int,
    B_dag: np.ndarray,
    topo_order: np.ndarray,
    do_idx: int | None = None,
    do_vals: np.ndarray | None = None,
) -> np.ndarray:
    """Simulate structural equations Z_j = sum_{i in Pa(j)} B_dag[j, i] Z_i + U_j along `topo_order`.

    Under `do(Z_{do_idx} = do_vals)`, incoming parent edges into `do_idx` are severed while
    downstream descendants propagate the intervention faithfully!
    """
    K = B_dag.shape[0]
    Z = np.zeros((n, K), dtype=np.float64)
    U = rng.standard_normal((n, K))
    for node in topo_order:
        if do_idx is not None and int(node) == int(do_idx):
            Z[:, node] = do_vals
        else:
            Z[:, node] = Z @ B_dag[node, :] + U[:, node]
    return Z


def generate_procedural_scm(graph_id: str = "G_dev_0", seed: int = 31001, K_lat: int = 6) -> dict:
    """Create a complete procedural nonstationary DAG SCM with exact analytical oracle."""
    rng = _graph_rng(graph_id, seed)

    # 1. Procedural sparse DAG topology B_dag with randomized topological order!
    topo_order = rng.permutation(K_lat)
    B_dag = np.zeros((K_lat, K_lat), dtype=np.float64)
    # Sample 4 directed parent->child causal edges respecting topo_order (acyclic by construction)
    cand_edges = [(int(topo_order[a]), int(topo_order[b])) for a in range(K_lat) for b in range(a + 1, K_lat)]
    chosen_idx = rng.choice(len(cand_edges), size=min(4, len(cand_edges)), replace=False)
    dag_edges = []
    for ci in chosen_idx:
        src, dst = cand_edges[int(ci)]
        w_e = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.28, 0.52))
        B_dag[dst, src] = w_e
        dag_edges.append((src, dst, w_e))

    # 2. Procedural observation mixing matrices (pre-shift Q0, post-obs-shift Q1)
    Q0 = _rand_orth(K_lat, rng)
    Q1 = _rand_orth(K_lat, rng)

    # 3. Procedural 2-objective linear causal action weights [K_lat, 2] with randomized channel partition!
    signs = rng.choice([-1.0, 1.0], size=(K_lat, 2))
    mags = rng.uniform(0.75, 1.35, size=(K_lat, 2))
    obj_perm = rng.permutation(K_lat)
    W_main = np.zeros((K_lat, 2), dtype=np.float64)
    for ch in obj_perm[:3]:
        W_main[ch, 0] = signs[ch, 0] * mags[ch, 0]
    for ch in obj_perm[3:]:
        W_main[ch, 1] = signs[ch, 1] * mags[ch, 1]

    # 4. Procedural unknown sparse higher-order interaction subsets S_xor (3-way) & S_and (2-way)
    perm_idx = rng.permutation(K_lat)
    s_xor = tuple(sorted(int(x) for x in perm_idx[:3]))
    s_and = tuple(sorted(int(x) for x in perm_idx[3:5]))
    beta_xor = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.3))
    beta_and = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.2))

    # 5. Procedural shift target, timing, spurious weights & revision context weights
    shift_mech = int(rng.integers(0, 3))
    t_star = int(rng.integers(140, 200))
    w_sp_act = rng.choice([-1.0, 1.0], size=2) * rng.uniform(0.95, 1.40, size=2)
    w_sp_conf = rng.uniform(0.65, 0.95, size=2)
    w_ctx_rev = rng.choice([-1.0, 1.0], size=3) * rng.uniform(0.35, 0.75, size=3)

    # 6. Procedural delayed-credit salience & readout vectors
    w_delay = rng.choice([-1.0, 1.0], size=4) * rng.uniform(0.6, 1.2, size=4)
    sal_vec = np.zeros(8, dtype=np.float64)
    sal_vec[4:6] = rng.choice([-1.0, 1.0], size=2) * np.array([2.2, 1.7])
    Q_delay = _rand_orth(8, rng)

    return {
        "graph_id": graph_id,
        "seed": seed,
        "K_lat": K_lat,
        "topo_order": topo_order,
        "B_dag": B_dag,
        "dag_edges": dag_edges,
        "Q0": Q0,
        "Q1": Q1,
        "W_main": W_main,
        "s_xor": s_xor,
        "s_and": s_and,
        "beta_xor": beta_xor,
        "beta_and": beta_and,
        "shift_mech": shift_mech,
        "t_star": t_star,
        "w_sp_act": w_sp_act,
        "w_sp_conf": w_sp_conf,
        "w_ctx_rev": w_ctx_rev,
        "w_delay": w_delay,
        "sal_vec": sal_vec,
        "Q_delay": Q_delay,
    }


def build_unified_benchmark_bundle(
    graph_id: str = "G_dev_0",
    seed: int = 31001,
    delay_d: int = 48,
) -> dict:
    """Build a multi-capability evaluation bundle from ONE procedural DAG SCM `graph_id`."""
    scm = generate_procedural_scm(graph_id, seed, K_lat=6)
    rng = _graph_rng(f"{graph_id}_data", seed)
    K = scm["K_lat"]
    Q0, Q1 = scm["Q0"], scm["Q1"]
    B_dag, topo = scm["B_dag"], scm["topo_order"]

    # --- 1. Discovery probe (genuine DAG simulation + unknown-target do-interventions + Q1 obs-shift!) ---
    Z_obs = _simulate_dag_samples(rng, 500, B_dag, topo)
    X_obs = Z_obs @ Q0.T + rng.normal(0.0, 0.05, size=(500, K))
    Z_te = _simulate_dag_samples(rng, 300, B_dag, topo)
    X_te = Z_te @ Q0.T + rng.normal(0.0, 0.05, size=(300, K))
    reg_order = rng.permutation(K)
    regimes_X = []
    regimes_X_q1 = []
    for j in reg_order:
        do_v = rng.normal(0.9, 2.5, size=220)
        Zr = _simulate_dag_samples(rng, 220, B_dag, topo, do_idx=int(j), do_vals=do_v)
        regimes_X.append(Zr @ Q0.T + rng.normal(0.0, 0.05, size=(220, K)))
        regimes_X_q1.append(Zr @ Q1.T + rng.normal(0.0, 0.05, size=(220, K)))
    X_obs_q1 = Z_obs @ Q1.T + rng.normal(0.0, 0.05, size=(500, K))
    X_te_q1 = Z_te @ Q1.T + rng.normal(0.0, 0.05, size=(300, K))

    # --- 2. Delayed-credit probe (delay_d distractors, irregular exponential dt_env!) ---
    N_del = 280
    T_del = delay_d + 1
    D_del = 8
    obs_del = np.zeros((N_del, T_del, D_del), dtype=np.float64)
    act_del = rng.integers(0, 2, size=(N_del, T_del))
    dt_del = rng.exponential(scale=50.0 / T_del, size=(N_del, T_del))
    rew_del = np.zeros(N_del, dtype=np.float64)
    gt_c0_del = np.zeros(N_del, dtype=np.float64)
    w_d8 = np.concatenate([scm["w_delay"], np.zeros(4)])
    for ep in range(N_del):
        ctx0 = rng.normal(0.0, 1.0, size=D_del); ctx0[4:] *= 0.25
        obs_del[ep, 0] = (ctx0 + scm["sal_vec"]) @ scm["Q_delay"].T
        a0 = 2.0 * act_del[ep, 0] - 1.0
        eff = float(ctx0 @ w_d8)
        gt_c0_del[ep] = 2.0 * eff
        rew_del[ep] = a0 * eff + rng.normal(0.0, 0.08)
        obs_del[ep, 1:] = rng.normal(0.0, 0.60, size=(T_del - 1, D_del)) @ scm["Q_delay"].T

    # --- 3. Unknown sparse higher-order interaction probe (K=6 binary, pure 3-way XOR + 2-way AND) ---
    N_int = 900
    A_int = rng.integers(0, 2, size=(N_int, K)).astype(np.float64)
    s_x = scm["s_xor"]; s_a = scm["s_and"]
    y_xor = ((A_int[:, s_x[0]] + A_int[:, s_x[1]] + A_int[:, s_x[2]]) % 2) * 2.0 - 1.0
    y_and = A_int[:, s_a[0]] * A_int[:, s_a[1]]
    R_int = scm["beta_xor"] * y_xor + scm["beta_and"] * y_and + rng.normal(0.0, 0.08, size=N_int)
    grid_bits = np.array([[(idx >> b) & 1 for b in range(K)] for idx in range(1 << K)], dtype=np.float64)
    gt_grid = (
        scm["beta_xor"] * (((grid_bits[:, s_x[0]] + grid_bits[:, s_x[1]] + grid_bits[:, s_x[2]]) % 2) * 2.0 - 1.0)
        + scm["beta_and"] * (grid_bits[:, s_a[0]] * grid_bits[:, s_a[1]])
    )

    # --- 4. Procedural spurious predictor + 2-objective probe (graph-specific weights!) ---
    N_sp = 400
    w_a0, w_a1 = float(scm["w_sp_act"][0]), float(scm["w_sp_act"][1])
    w_u0, w_u1 = float(scm["w_sp_conf"][0]), float(scm["w_sp_conf"][1])
    U_sp = rng.choice([-1.0, 1.0], size=N_sp)
    A_sp_obs = np.where(rng.random((N_sp, 2)) < 0.85, U_sp[:, None], -U_sp[:, None])
    X_spur_tr = U_sp + rng.normal(0.0, 0.15, size=N_sp)
    R_sp_tr = np.stack([w_a0 * A_sp_obs[:, 0] + w_u0 * U_sp, w_a1 * A_sp_obs[:, 1] + w_u1 * U_sp], axis=1) + rng.normal(0.0, 0.08, size=(N_sp, 2))

    A_sp_do = rng.choice([-1.0, 1.0], size=(240, 2))
    U_do = rng.choice([-1.0, 1.0], size=240)
    X_spur_do = U_do + rng.normal(0.0, 0.15, size=240)
    R_sp_do = np.stack([w_a0 * A_sp_do[:, 0] + w_u0 * U_do, w_a1 * A_sp_do[:, 1] + w_u1 * U_do], axis=1) + rng.normal(0.0, 0.08, size=(240, 2))

    # --- 5. Unannounced mechanism replacement probe (uses procedural DAG context & graph-specific w_ctx!) ---
    T_rev = 340
    t_star = scm["t_star"]
    m_ch = scm["shift_mech"]
    # Pick 3 active action channels for revision from W_main non-zero entries of obj 0
    nz0 = np.where(np.abs(scm["W_main"][:, 0]) > 0.1)[0][:3]
    w_rev_pre = scm["W_main"][nz0, 0].copy()
    w_rev_post = w_rev_pre.copy(); w_rev_post[m_ch] = -w_rev_pre[m_ch]
    A_rev = rng.choice([-1.0, 1.0], size=(T_rev, 3))
    Z_ctx_full = _simulate_dag_samples(rng, T_rev, B_dag, topo)
    O_rev_full = Z_ctx_full @ Q0.T
    O_rev = O_rev_full[:, :3]
    w_ctx = scm["w_ctx_rev"]
    R_rev = np.array([
        float(A_rev[t] @ (w_rev_post if t >= t_star else w_rev_pre) + Z_ctx_full[t, :3] @ w_ctx + rng.normal(0.0, 0.08))
        for t in range(T_rev)
    ])

    return {
        "graph_id": graph_id,
        "seed": seed,
        "learner": {
            "K_lat": K,
            "discovery": {"X_obs": X_obs, "X_test": X_te, "regimes_X": regimes_X},
            "discovery_obs_shift": {"X_obs": X_obs_q1, "X_test": X_te_q1, "regimes_X": regimes_X_q1},
            "delayed": {"obs": obs_del, "actions": act_del, "dt": dt_del, "rewards": rew_del, "T": T_del, "D": D_del},
            "interaction": {"A": A_int, "R": R_int, "grid_A": grid_bits},
            "spurious": {
                "A_obs": A_sp_obs, "X_spur_obs": X_spur_tr, "R_obs": R_sp_tr,
                "A_do": A_sp_do, "X_spur_do": X_spur_do, "R_do": R_sp_do,
            },
            "revision": {"actions": A_rev, "obs": O_rev, "rewards": R_rev, "T": T_rev},
        },
        "oracle": {
            "scm": {
                "s_xor": s_x, "s_and": s_a, "beta_xor": scm["beta_xor"],
                "beta_and": scm["beta_and"], "dag_edges": scm["dag_edges"],
                "topo_order": topo.tolist(),
            },
            "discovery": {"Z_test": Z_te, "Q0": Q0, "Q1": Q1, "B_dag": B_dag, "reg_order": reg_order.tolist()},
            "delayed": {"gt_c0": gt_c0_del},
            "interaction": {"gt_grid": gt_grid, "true_terms": {s_x: scm["beta_xor"], s_a: scm["beta_and"]}},
            "spurious": {"gt_causal_eff": np.array([[2.0 * w_a0, 0.0], [0.0, 2.0 * w_a1]], dtype=np.float64)},
            "revision": {"t_star": t_star, "changed_mech": m_ch, "w_pre": w_rev_pre, "w_post": w_rev_post},
        },
    }
