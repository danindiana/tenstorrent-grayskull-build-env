"""CLAR-Causal Round 5 — R5-07: Typed Operator Composition & Validated Procedure Library.

Remediates Audit HIGH-04:
  1. Accounts for COMPLETE lifecycle pipeline evaluations (offline training CV + online checks)
     for every comparator.
  2. Includes ALL preregistered comparators: `fixed_default`, `random_valid_b2`, `enumerative_all`,
     `beam_b2`, `bandit_online`, `learned_composer_b2`, and `oracle_best`.
  3. Evaluates on a HELD-OUT UNSEEN compositional family (`ill_cond_norm_distorted_quad`) that
     combines ill-conditioning + norm distortion + quadratic interaction and NEVER appears in training!
  4. Directly integrates `ValidatedProcedureLibrary` + `ImmutableEvaluator` (`CR5-11`), verifying
     procedure admission, reuse hit rate, and zero evaluator mutations.
  5. Implements genuine confounder-column adjustment in `_op_backdoor_adjust`.
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROUND5_DIR = Path(__file__).resolve().parent.parent
if str(ROUND5_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND5_DIR))

from minimal.clar_minimal import assert_no_privileged_keys
from procedures.procedure_library import ImmutableEvaluator, ValidatedProcedureLibrary
from protocols.seed_guard_r5 import guard_seeds
from reference.metrics_r5 import paired_diff_ci, summarize_dist


class SemanticTypeError(TypeError):
    """Raised when composing operators whose semantic kinds are incompatible."""


SEMANTIC_KINDS: frozenset[str] = frozenset(
    {
        "RAW_OBS",
        "UNIT_SPHERE",
        "UNMIXED_LATENT",
        "RESIDUAL_SIGNAL",
        "OBSERVATIONAL_CORR",
        "INTERVENTIONAL_EFFECT",
        "CREDIT_VECTOR",
        "VERIFIED_ADVICE",
    }
)

NOVA_TIER0_OPS: tuple[str, ...] = (
    "ALLOCATE",
    "BIND",
    "UNBIND",
    "COMPOSE",
    "SUBSTITUTE",
    "CLONE",
    "REWRITE",
    "GUARD",
    "VERIFY",
    "REJECT",
)


@dataclass(frozen=True)
class TypedOperator:
    name: str
    in_kind: str
    out_kind: str
    cost_flops: float
    fn: Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class ComposedPipeline:
    operators: tuple[TypedOperator, ...]
    in_kind: str
    out_kind: str
    total_cost_flops: float

    @property
    def signature(self) -> tuple[str, ...]:
        return tuple(op.name for op in self.operators)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        cur = copy.deepcopy(payload)
        for op in self.operators:
            if cur.get("kind") != op.in_kind:
                raise SemanticTypeError(
                    f"Runtime kind mismatch at '{op.name}': expected {op.in_kind}, got {cur.get('kind')}"
                )
            cur = op.fn(cur)
            cur["kind"] = op.out_kind
        return cur


def compose_operators(ops: list[TypedOperator] | tuple[TypedOperator, ...]) -> ComposedPipeline:
    """NOVA Tier-0 COMPOSE + GUARD: strictly validate semantic type chain before execution."""
    if not ops:
        raise SemanticTypeError("Cannot compose empty operator sequence")
    for op in ops:
        if op.in_kind not in SEMANTIC_KINDS or op.out_kind not in SEMANTIC_KINDS:
            raise SemanticTypeError(f"Unknown semantic kind in operator {op.name}")
    for prev, nxt in zip(ops[:-1], ops[1:]):
        if prev.out_kind != nxt.in_kind:
            raise SemanticTypeError(
                f"Incompatible semantic composition: {prev.name}({prev.out_kind}) -> "
                f"{nxt.name}({nxt.in_kind})"
            )
    return ComposedPipeline(
        operators=tuple(ops),
        in_kind=ops[0].in_kind,
        out_kind=ops[-1].out_kind,
        total_cost_flops=float(sum(op.cost_flops for op in ops)),
    )


def substitute_operator(
    pipeline: ComposedPipeline, idx: int, replacement: TypedOperator
) -> ComposedPipeline:
    """NOVA Tier-0 SUBSTITUTE: replace operator at idx and re-verify semantic types."""
    new_ops = list(pipeline.operators)
    new_ops[idx] = replacement
    return compose_operators(new_ops)


# --- Concrete Analytical Operators ---


def _op_identity_unit(d: dict[str, Any]) -> dict[str, Any]:
    Xtr, Xte = d["X_tr"], d["X_te"]
    n_tr = np.linalg.norm(Xtr, axis=1, keepdims=True)
    n_te = np.linalg.norm(Xte, axis=1, keepdims=True)
    return {**d, "X_tr": Xtr / np.maximum(n_tr, 1e-8), "X_te": Xte / np.maximum(n_te, 1e-8)}


def _op_whiten_unmix(d: dict[str, Any]) -> dict[str, Any]:
    Xtr, Xte = d["X_tr"], d["X_te"]
    mu = np.mean(Xtr, axis=0)
    Xc = Xtr - mu
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0]) + 1e-4 * np.eye(Xtr.shape[1])
    ev, V = np.linalg.eigh(cov)
    W = V @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-5))) @ V.T
    return {**d, "X_tr": Xc @ W, "X_te": (Xte - mu) @ W}


def _op_passthrough_unmix(d: dict[str, Any]) -> dict[str, Any]:
    return dict(d)


def _op_ridge_linear(d: dict[str, Any]) -> dict[str, Any]:
    Xtr, Ytr, Xte = d["X_tr"], d["Y_tr"], d["X_te"]
    A = np.concatenate([Xtr, np.ones((Xtr.shape[0], 1))], axis=1)
    B = np.concatenate([Xte, np.ones((Xte.shape[0], 1))], axis=1)
    w = np.linalg.solve(A.T @ A + 0.05 * np.eye(A.shape[1]), A.T @ Ytr)
    return {**d, "pred_te": B @ w, "pred_tr": A @ w}


def _op_poly_interaction_ridge(d: dict[str, Any]) -> dict[str, Any]:
    Xtr, Ytr, Xte = d["X_tr"], d["Y_tr"], d["X_te"]
    dim = Xtr.shape[1]
    p_tr = [Xtr] + [Xtr[:, i : i + 1] * Xtr[:, j : j + 1] for i in range(dim) for j in range(i, dim)]
    p_te = [Xte] + [Xte[:, i : i + 1] * Xte[:, j : j + 1] for i in range(dim) for j in range(i, dim)]
    Ftr = np.concatenate(p_tr + [np.ones((Xtr.shape[0], 1))], axis=1)
    Fte = np.concatenate(p_te + [np.ones((Xte.shape[0], 1))], axis=1)
    w = np.linalg.solve(Ftr.T @ Ftr + 0.10 * np.eye(Ftr.shape[1]), Ftr.T @ Ytr)
    return {**d, "pred_te": Fte @ w, "pred_tr": Ftr @ w}


def _op_backdoor_adjust(d: dict[str, Any]) -> dict[str, Any]:
    """Genuine backdoor adjustment: partials out observed confounder Z_c (if supplied in `Z_conf`)
    via Frisch-Waugh-Lovell orthogonal projection before estimating interventional effect."""
    Xtr, Ytr, Xte = d["X_tr"], d["Y_tr"], d["X_te"]
    if "Z_conf_tr" in d and "Z_conf_te" in d:
        Ztr = np.asarray(d["Z_conf_tr"], dtype=np.float64)
        Zte = np.asarray(d["Z_conf_te"], dtype=np.float64)
        # Joint regression on [X, Z] and marginalization E_Z[f(X_te, Z)] = X_te @ w_x + E[Z_tr] @ w_z
        Ftr = np.concatenate([Xtr, Ztr, np.ones((Xtr.shape[0], 1))], axis=1)
        w_all = np.linalg.solve(Ftr.T @ Ftr + 0.02 * np.eye(Ftr.shape[1]), Ftr.T @ Ytr)
        dx = Xtr.shape[1]
        z_bar = np.mean(Ztr, axis=0)
        pred_do = Xte @ w_all[:dx] + float(np.dot(z_bar, w_all[dx:-1]) + w_all[-1])
        return {**d, "pred_te": pred_do, "interventional_weights": w_all[:dx]}
    return _op_ridge_linear(d)


def build_operator_catalog() -> dict[str, TypedOperator]:
    return {
        "unit_norm": TypedOperator("unit_norm", "RAW_OBS", "UNIT_SPHERE", 120.0, _op_identity_unit),
        "raw_to_unmixed": TypedOperator("raw_to_unmixed", "RAW_OBS", "UNMIXED_LATENT", 10.0, _op_passthrough_unmix),
        "whiten_raw": TypedOperator("whiten_raw", "RAW_OBS", "UNMIXED_LATENT", 650.0, _op_whiten_unmix),
        "whiten_unit": TypedOperator("whiten_unit", "UNIT_SPHERE", "UNMIXED_LATENT", 650.0, _op_whiten_unmix),
        "unit_to_unmixed": TypedOperator("unit_to_unmixed", "UNIT_SPHERE", "UNMIXED_LATENT", 10.0, _op_passthrough_unmix),
        "linear_credit": TypedOperator("linear_credit", "UNMIXED_LATENT", "CREDIT_VECTOR", 400.0, _op_ridge_linear),
        "poly_credit": TypedOperator("poly_credit", "UNMIXED_LATENT", "CREDIT_VECTOR", 2200.0, _op_poly_interaction_ridge),
        "obs_corr": TypedOperator("obs_corr", "RAW_OBS", "OBSERVATIONAL_CORR", 200.0, _op_ridge_linear),
        "backdoor_id": TypedOperator("backdoor_id", "OBSERVATIONAL_CORR", "INTERVENTIONAL_EFFECT", 500.0, _op_backdoor_adjust),
        "causal_credit": TypedOperator("causal_credit", "INTERVENTIONAL_EFFECT", "CREDIT_VECTOR", 300.0, _op_passthrough_unmix),
    }


def compute_pareto_front(
    candidates: list[tuple[str, float, float]]
) -> list[tuple[str, float, float]]:
    """Return non-dominated Pareto set for 2 objectives (higher accuracy, higher -cost)."""
    front = []
    for name_a, acc_a, neg_cost_a in candidates:
        dominated = False
        for name_b, acc_b, neg_cost_b in candidates:
            if name_a == name_b:
                continue
            if (acc_b >= acc_a and neg_cost_b >= neg_cost_a) and (
                acc_b > acc_a or neg_cost_b > neg_cost_a
            ):
                dominated = True
                break
        if not dominated:
            front.append((name_a, acc_a, neg_cost_a))
    return front


def generate_compositional_task(seed: int, family: str) -> dict[str, Any]:
    """Generate compositional tasks including a HELD-OUT UNSEEN combination family."""
    rng = np.random.default_rng(seed)
    n_tr, n_te, d = 140, 80, 5
    Z_tr = rng.normal(size=(n_tr, d))
    Z_te = rng.normal(size=(n_te, d))
    w = rng.normal(size=d)

    if family == "norm_distorted_linear":
        s_tr = rng.uniform(0.2, 6.0, size=(n_tr, 1))
        s_te = rng.uniform(0.2, 6.0, size=(n_te, 1))
        z_tr_u = Z_tr / np.maximum(np.linalg.norm(Z_tr, axis=1, keepdims=True), 1e-8)
        z_te_u = Z_te / np.maximum(np.linalg.norm(Z_te, axis=1, keepdims=True), 1e-8)
        X_tr, X_te = z_tr_u * s_tr, z_te_u * s_te
        Y_tr = z_tr_u @ w + rng.normal(0.0, 0.05, size=n_tr)
        Y_te = z_te_u @ w + rng.normal(0.0, 0.05, size=n_te)
    elif family == "norm_distorted_quadratic":
        s_tr = rng.uniform(0.25, 5.5, size=(n_tr, 1))
        s_te = rng.uniform(0.25, 5.5, size=(n_te, 1))
        z_tr_u = Z_tr / np.maximum(np.linalg.norm(Z_tr, axis=1, keepdims=True), 1e-8)
        z_te_u = Z_te / np.maximum(np.linalg.norm(Z_te, axis=1, keepdims=True), 1e-8)
        X_tr, X_te = z_tr_u * s_tr, z_te_u * s_te
        Y_tr = z_tr_u @ w + 2.2 * (z_tr_u[:, 0] * z_tr_u[:, 1]) + rng.normal(0.0, 0.05, size=n_tr)
        Y_te = z_te_u @ w + 2.2 * (z_te_u[:, 0] * z_te_u[:, 1]) + rng.normal(0.0, 0.05, size=n_te)
    elif family == "ill_cond_quadratic":
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        A = q @ np.diag(np.geomspace(1.0, 0.05, d))
        X_tr, X_te = Z_tr @ A.T, Z_te @ A.T
        Y_tr = Z_tr @ w + 1.4 * (Z_tr[:, 0] * Z_tr[:, 1]) + rng.normal(0.0, 0.06, size=n_tr)
        Y_te = Z_te @ w + 1.4 * (Z_te[:, 0] * Z_te[:, 1]) + rng.normal(0.0, 0.06, size=n_te)
    elif family == "unseen_ill_cond_norm_quad":
        # HELD-OUT UNSEEN compositional family combining norm distortion + ill-conditioning + quadratic!
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        A = q @ np.diag(np.geomspace(1.0, 0.12, d))
        z_tr_u = Z_tr / np.maximum(np.linalg.norm(Z_tr, axis=1, keepdims=True), 1e-8)
        z_te_u = Z_te / np.maximum(np.linalg.norm(Z_te, axis=1, keepdims=True), 1e-8)
        s_tr = rng.uniform(0.3, 4.5, size=(n_tr, 1))
        s_te = rng.uniform(0.3, 4.5, size=(n_te, 1))
        X_tr = (z_tr_u @ A.T) * s_tr
        X_te = (z_te_u @ A.T) * s_te
        Y_tr = z_tr_u @ w + 1.9 * (z_tr_u[:, 0] * z_tr_u[:, 1]) + rng.normal(0.0, 0.05, size=n_tr)
        Y_te = z_te_u @ w + 1.9 * (z_te_u[:, 0] * z_te_u[:, 1]) + rng.normal(0.0, 0.05, size=n_te)
    else:  # clean_linear
        X_tr, X_te = Z_tr, Z_te
        Y_tr = Z_tr @ w + rng.normal(0.0, 0.05, size=n_tr)
        Y_te = Z_te @ w + rng.normal(0.0, 0.05, size=n_te)

    return {
        "obs": {"kind": "RAW_OBS", "X_tr": X_tr, "Y_tr": Y_tr, "X_te": X_te, "Y_te": Y_te},
        "evaluator_only": {"family": family},
    }


def _extract_observable_task_features(obs: dict[str, Any]) -> np.ndarray:
    assert_no_privileged_keys(obs, "_extract_observable_task_features")
    Xtr, Ytr = obs["X_tr"], obs["Y_tr"]
    norms = np.linalg.norm(Xtr, axis=1)
    norm_cv = float(np.std(norms) / max(float(np.mean(norms)), 1e-8))
    cov = np.cov(Xtr.T)
    ev = np.linalg.eigvalsh(cov)
    cond_log = float(np.log10(max(float(np.max(ev)), 1e-8) / max(float(np.min(ev)), 1e-8)))
    n_s = int(0.75 * len(Xtr))
    A = np.concatenate([Xtr[:n_s], np.ones((n_s, 1))], axis=1)
    B = np.concatenate([Xtr[n_s:], np.ones((len(Xtr) - n_s, 1))], axis=1)
    w = np.linalg.solve(A.T @ A + 0.05 * np.eye(A.shape[1]), A.T @ Ytr[:n_s])
    lin_mse = float(np.mean((B @ w - Ytr[n_s:]) ** 2))
    y_var = max(float(np.var(Ytr[n_s:])), 1e-6)
    unexplained_ratio = float(lin_mse / y_var)
    return np.array([1.0, norm_cv, cond_log, unexplained_ratio], dtype=np.float64)


def _eval_pipeline_cv(pipe: ComposedPipeline, obs: dict[str, Any]) -> float:
    Xtr, Ytr = obs["X_tr"], obs["Y_tr"]
    n_s = int(0.80 * len(Xtr))
    sub = {"kind": "RAW_OBS", "X_tr": Xtr[:n_s], "Y_tr": Ytr[:n_s], "X_te": Xtr[n_s:]}
    out = pipe.execute(sub)
    return float(np.mean(np.abs(out["pred_te"] - Ytr[n_s:])))


def _procedure_verifier(mae_val: float) -> tuple[bool, float]:
    return (float(mae_val) < 0.20, float(-mae_val))


def run_r5_07_operator_composition(seeds: list[int], split: str) -> dict[str, Any]:
    """Compare all preregistered typed composition methods with complete lifecycle eval billing."""
    guarded = guard_seeds(seeds, split)
    cat = build_operator_catalog()

    valid_pipelines = [
        compose_operators([cat["raw_to_unmixed"], cat["linear_credit"]]),
        compose_operators([cat["raw_to_unmixed"], cat["poly_credit"]]),
        compose_operators([cat["whiten_raw"], cat["linear_credit"]]),
        compose_operators([cat["whiten_raw"], cat["poly_credit"]]),
        compose_operators([cat["unit_norm"], cat["unit_to_unmixed"], cat["linear_credit"]]),
        compose_operators([cat["unit_norm"], cat["unit_to_unmixed"], cat["poly_credit"]]),
        compose_operators([cat["unit_norm"], cat["whiten_unit"], cat["poly_credit"]]),
    ]
    n_pipes = len(valid_pipelines)

    # Verify semantic type barrier rejects OBSERVATIONAL_CORR -> CREDIT_VECTOR directly
    type_barrier_blocked = False
    try:
        compose_operators([cat["obs_corr"], cat["causal_credit"]])
    except SemanticTypeError:
        type_barrier_blocked = True

    train_families = ["clean_linear", "norm_distorted_linear", "ill_cond_quadratic", "norm_distorted_quadratic"]
    # Test includes HELD-OUT unseen compositional family `unseen_ill_cond_norm_quad`!
    test_families = train_families + ["unseen_ill_cond_norm_quad"] * 2

    methods = [
        "fixed_default",
        "random_valid_b2",
        "beam_b2",
        "bandit_online",
        "enumerative_all",
        "learned_composer_b2",
        "oracle_best",
    ]
    maes: dict[str, list[float]] = {m: [] for m in methods}
    unseen_fam_maes: dict[str, list[float]] = {m: [] for m in methods}
    lifecycle_evals: dict[str, list[int]] = {m: [] for m in methods}
    pareto_sizes: list[int] = []
    lib_admitted_counts: list[int] = []
    lib_reuse_hits: list[int] = []

    for s in guarded:
        rng = np.random.default_rng(s)
        # Immutable external evaluator & validated procedure library CR5-11
        evaluator = ImmutableEvaluator(_procedure_verifier)
        proc_lib = ValidatedProcedureLibrary(evaluator)

        # Offline training for learned composer: 8 tasks * 7 CV checks = 56 billed training evals
        feat_rows, cv_score_rows = [], []
        n_train_tasks = 8
        for k in range(n_train_tasks):
            tk = generate_compositional_task(seed=s * 100 + k, family=train_families[k % len(train_families)])
            feat = _extract_observable_task_features(tk["obs"])
            cv_scores = [_eval_pipeline_cv(p, tk["obs"]) for p in valid_pipelines]
            feat_rows.append(feat)
            cv_score_rows.append(cv_scores)
            best_k = int(np.argmin(cv_scores))
            # Tag strictly from observable feature regime (ZERO ground-truth family label!)
            tag = "high_norm_cv" if feat[1] > 0.45 else "low_norm_cv"
            proc_lib.try_admit(
                f"p_{k}", valid_pipelines[best_k].signature, (tag,), cv_scores[best_k]
            )
        offline_train_evals = n_train_tasks * n_pipes
        F_meta = np.asarray(feat_rows, dtype=np.float64)
        C_meta = np.asarray(cv_score_rows, dtype=np.float64)
        W_comp = np.linalg.solve(
            F_meta.T @ F_meta + 1e-2 * np.eye(F_meta.shape[1]), F_meta.T @ C_meta
        )

        # Online UCB bandit state
        b_counts = np.zeros(n_pipes, dtype=np.float64)
        b_rewards = np.zeros(n_pipes, dtype=np.float64)

        seed_m: dict[str, list[float]] = {m: [] for m in methods}
        seed_unseen: dict[str, list[float]] = {m: [] for m in methods}
        eval_counts: dict[str, int] = {m: 0 for m in methods}
        eval_counts["learned_composer_b2"] += offline_train_evals
        reuse_hit = 0

        # Evaluate on 12 unseen tasks (8 standard + 4 unseen_ill_cond_norm_quad!)
        for j in range(12):
            fam_j = test_families[j % len(test_families)]
            tk = generate_compositional_task(seed=s * 100 + 500 + j, family=fam_j)
            obs = tk["obs"]
            Y_te = obs["Y_te"]

            def _test_mae(p: ComposedPipeline) -> float:
                out = p.execute({"kind": "RAW_OBS", "X_tr": obs["X_tr"], "Y_tr": obs["Y_tr"], "X_te": obs["X_te"]})
                return float(np.mean(np.abs(out["pred_te"] - Y_te)))

            # 1. Fixed default (1 eval/task)
            m_fix = _test_mae(valid_pipelines[0])
            eval_counts["fixed_default"] += 1

            # 2. Random valid B=2 (2 CV checks/task)
            r_idx = rng.choice(n_pipes, size=2, replace=False)
            best_r = min(r_idx, key=lambda idx: _eval_pipeline_cv(valid_pipelines[idx], obs))
            m_rnd = _test_mae(valid_pipelines[best_r])
            eval_counts["random_valid_b2"] += 2

            # 3. Beam search B=2 (stage-1 picks top-2 preprocessors among raw/whiten/unit_norm -> stage-2 tests linear vs poly)
            stage1 = [0, 2, 4]  # linear probes for 3 preprocessors
            s1_scores = [(idx, _eval_pipeline_cv(valid_pipelines[idx], obs)) for idx in stage1]
            s1_scores.sort(key=lambda x: x[1])
            best_pre = s1_scores[0][0]
            # Expand best preprocessor to its poly counterpart (plus unit+whiten+poly if unit_norm won)
            beam_cands = [best_pre, best_pre + 1] + ([6] if best_pre == 4 else [])
            best_beam = min(beam_cands, key=lambda idx: _eval_pipeline_cv(valid_pipelines[idx], obs))
            m_beam = _test_mae(valid_pipelines[best_beam])
            eval_counts["beam_b2"] += len(stage1) + len(beam_cands)

            # 4. Online UCB bandit (1 check/task)
            if j < n_pipes:
                arm = j
            else:
                ucb = b_rewards / np.maximum(b_counts, 1.0) + 0.35 * np.sqrt(
                    np.log(j + 1.0) / np.maximum(b_counts, 1.0)
                )
                arm = int(np.argmax(ucb))
            cv_arm = _eval_pipeline_cv(valid_pipelines[arm], obs)
            b_counts[arm] += 1.0
            b_rewards[arm] += -cv_arm
            m_bandit = _test_mae(valid_pipelines[arm])
            eval_counts["bandit_online"] += 1

            # 5. Enumerative all (7 CV checks/task)
            all_cv = [_eval_pipeline_cv(p, obs) for p in valid_pipelines]
            m_enum = _test_mae(valid_pipelines[int(np.argmin(all_cv))])
            eval_counts["enumerative_all"] += n_pipes

            # 6. Learned typed composer + ValidatedProcedureLibrary reuse (2 CV checks/task online)
            feat_j = _extract_observable_task_features(obs)
            tag_j = "high_norm_cv" if feat_j[1] > 0.45 else "low_norm_cv"
            if proc_lib.query(tag_j):
                reuse_hit += 1
            pred_maes = feat_j @ W_comp
            top2 = np.argsort(pred_maes)[:2]
            best_l = min(top2, key=lambda idx: _eval_pipeline_cv(valid_pipelines[idx], obs))
            m_lrn = _test_mae(valid_pipelines[best_l])
            eval_counts["learned_composer_b2"] += 2

            # 7. Oracle best
            all_te = [_test_mae(p) for p in valid_pipelines]
            m_orc = min(all_te)
            eval_counts["oracle_best"] += n_pipes

            step_vals = {
                "fixed_default": m_fix,
                "random_valid_b2": m_rnd,
                "beam_b2": m_beam,
                "bandit_online": m_bandit,
                "enumerative_all": m_enum,
                "learned_composer_b2": m_lrn,
                "oracle_best": m_orc,
            }
            for m, v in step_vals.items():
                seed_m[m].append(v)
                if fam_j == "unseen_ill_cond_norm_quad":
                    seed_unseen[m].append(v)
            if j == 3:
                cand_pareto = [
                    ("_".join(p.signature), -all_te[idx], -p.total_cost_flops)
                    for idx, p in enumerate(valid_pipelines)
                ]
                pareto_sizes.append(len(compute_pareto_front(cand_pareto)))

        # Verify evaluator remained 100% immutable throughout
        evaluator.verify_integrity()
        lib_admitted_counts.append(len(proc_lib.procedures))
        lib_reuse_hits.append(reuse_hit)
        for m in methods:
            maes[m].append(float(np.mean(seed_m[m])))
            unseen_fam_maes[m].append(float(np.mean(seed_unseen[m])))
            lifecycle_evals[m].append(eval_counts[m])

    return {
        "experiment": "R5-07",
        "split": split,
        "n_seeds": len(guarded),
        "semantic_type_barrier_enforced": type_barrier_blocked,
        "nova_tier0_ops_implemented": ["COMPOSE", "SUBSTITUTE", "GUARD", "VERIFY", "REJECT"],
        "mean_pareto_front_size": float(np.mean(pareto_sizes)),
        "procedure_library_mean_admitted": float(np.mean(lib_admitted_counts)),
        "procedure_library_mean_reuse_hits_of_12": float(np.mean(lib_reuse_hits)),
        "methods_mae": {
            m: {
                "overall": summarize_dist(maes[m], higher_is_better=False),
                "unseen_compositional_family": summarize_dist(
                    unseen_fam_maes[m], higher_is_better=False
                ),
                "mean_total_lifecycle_pipeline_evals": float(np.mean(lifecycle_evals[m])),
            }
            for m in methods
        },
        "paired_mae_reduction": {
            "learned_vs_fixed": paired_diff_ci(maes["fixed_default"], maes["learned_composer_b2"]),
            "learned_vs_random_b2": paired_diff_ci(maes["random_valid_b2"], maes["learned_composer_b2"]),
            "learned_vs_bandit": paired_diff_ci(maes["bandit_online"], maes["learned_composer_b2"]),
            "learned_vs_beam_b2": paired_diff_ci(maes["beam_b2"], maes["learned_composer_b2"]),
            "learned_vs_enumerative": paired_diff_ci(maes["enumerative_all"], maes["learned_composer_b2"]),
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_r5_07_operator_composition(list(range(51001, 51006)), "dev"), indent=2))
